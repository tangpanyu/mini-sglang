import importlib.util
import os
import signal
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "glm_subprocess", Path(__file__).resolve().parents[2] / "scripts/glm_subprocess.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_exit_status_and_log(tmp_path):
    log = tmp_path / "run.log"
    result = runner.run_bounded(
        [sys.executable, "-c", "print('before failure', flush=True); raise SystemExit(7)"],
        10,
        tmp_path,
        log,
    )
    assert result["returncode"] == 7 and not result["timed_out"]
    assert result["output"] == log.read_text() == "before failure\n"


@pytest.mark.skipif(sys.platform != "linux", reason="Modal workers run on Linux")
def test_timeout_kills_worker_in_separate_session(tmp_path):
    # Same process topology as torchrun: child owns another session/process group.
    child = tmp_path / "worker.pid"
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
        "start_new_session=True)\n"
        "Path('worker.pid').write_text(str(p.pid))\n"
        "print('worker running', flush=True)\n"
        "time.sleep(30)\n"
    )
    try:
        result = runner.run_bounded([sys.executable, str(parent)], 1, tmp_path, tmp_path / "log")
        assert result["returncode"] == 124 and result["timed_out"]
        assert result["seconds"] < 5
        assert "worker running" in result["output"]
        state = Path(f"/proc/{int(child.read_text())}/stat")
        assert not state.exists() or state.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    finally:
        if child.exists():
            try:
                os.kill(int(child.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
