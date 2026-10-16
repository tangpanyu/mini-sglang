"""Linux functional-test subprocesses with cleanup of torchrun worker sessions."""

import os
import signal
import subprocess
import threading
import time
from pathlib import Path


def kill_process_tree(pid):
    # torchrun starts each worker in a new session. Killing only the launcher's
    # process group leaves workers holding CUDA allocations and stdout open.
    parents = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            parents[int(path.parent.name)] = int(fields[1])
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    descendants = [pid]
    for parent in descendants:
        descendants.extend(p for p, ppid in parents.items() if ppid == parent)
    for child in reversed(descendants):
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_bounded(command, timeout, cwd, log_path=None):
    if timeout <= 0:
        raise ValueError("A positive subprocess timeout is required")
    started = time.monotonic()
    expired = threading.Event()
    lines = []
    log = Path(log_path).open("w") if log_path is not None else None
    try:
        with subprocess.Popen(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process:

            def expire():
                expired.set()
                kill_process_tree(process.pid)

            timer = threading.Timer(timeout, expire)
            timer.start()
            try:
                for line in process.stdout:
                    lines.append(line)
                    print(line, end="", flush=True)
                    if log is not None:
                        log.write(line)
                        log.flush()
                returncode = process.wait()
            finally:
                timer.cancel()
                timer.join()
                if process.poll() is None:
                    kill_process_tree(process.pid)
        return {
            "command": command,
            "returncode": 124 if expired.is_set() else returncode,
            "timed_out": expired.is_set(),
            "seconds": time.monotonic() - started,
            "output": "".join(lines),
        }
    finally:
        if log is not None:
            log.close()
