"""Serial TP/EP short-window HTTP diagnostics, with a shared wall-clock cap."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
from glm_serving_bench import benchmark
from glm_subprocess import kill_process_tree


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def source_digest(root):
    digest = hashlib.sha256()
    for directory in ("python", "scripts", "tests"):
        for path in sorted((root / directory).rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def server_command(args, ep, port):
    batch = max(args.concurrency)
    length = max(128, args.input_tokens + args.output_tokens + 64)
    return [
        sys.executable,
        "-m",
        "minisgl",
        "--model-path",
        str(args.model),
        "--tp-size",
        str(args.tp_size),
        "--ep-size",
        str(ep),
        "--dtype",
        "bfloat16",
        "--attention-backend",
        args.backend,
        "--cache-type",
        "naive",
        "--graph",
        "0",
        "--disable-pynccl",
        "--max-running-requests",
        str(batch),
        "--max-seq-len-override",
        str(length),
        "--num-pages",
        str((batch + 1) * length),
        "--max-mamba-cache-size",
        str(batch + 4),
        "--max-prefill-length",
        str(args.prefill_chunk),
        "--port",
        str(port),
    ]


def measure_layout(args, ep, directory, deadline, prompts):
    directory.mkdir()
    start = time.monotonic()
    report = {"ep": ep, "tp": args.tp_size, "status": "LOADING", "cases": []}
    port = args.port
    url = f"http://127.0.0.1:{port}"
    command = server_command(args, ep, port)
    report["command"] = command
    report["telemetry_units"] = {"memory_used": "MiB", "utilization": "%", "power": "W"}
    stop = threading.Event()
    phase = "load"
    failure = []
    log_path = directory / "server.log"
    log = log_path.open("w")
    process = subprocess.Popen(
        command,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4"},
    )

    def watch():
        with (directory / "gpu_samples.jsonl").open("w") as samples:
            while not stop.wait(1):
                if time.monotonic() >= deadline:
                    failure.append("Layout deadline reached")
                elif "Traceback (most recent call last)" in log_path.read_text(errors="replace"):
                    failure.append("Server subprocess reported a traceback; see server.log")
                elif process.poll() is not None:
                    failure.append(f"Server exited {process.returncode}")
                if failure:
                    kill_process_tree(process.pid)
                    break
                try:
                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,memory.used,utilization.gpu,power.draw",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=3,
                        check=True,
                    )
                    samples.write(
                        json.dumps(
                            {
                                "seconds": time.monotonic() - start,
                                "phase": phase,
                                "csv": result.stdout,
                            }
                        )
                        + "\n"
                    )
                    samples.flush()
                except (OSError, subprocess.SubprocessError) as error:
                    samples.write(json.dumps({"error": str(error)}) + "\n")

    monitor = threading.Thread(target=watch, daemon=True)
    monitor.start()
    try:
        with httpx.Client(timeout=1, trust_env=False) as client:
            while True:
                if failure or time.monotonic() >= deadline:
                    raise RuntimeError(failure or "Server readiness deadline reached")
                try:
                    if client.get(url + "/v1").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
        report["load_seconds"] = time.monotonic() - start
        report["status"] = "MEASURING"
        write_json(directory / "report.json", report)
        print(
            json.dumps({"ep": ep, "stage": "ready", "seconds": report["load_seconds"]}), flush=True
        )
        for concurrency in args.concurrency:
            if failure or deadline - time.monotonic() < 15:
                raise TimeoutError("Insufficient time to start another case")
            case = {"concurrency": concurrency, "status": "WARMING"}
            report["cases"].append(case)
            write_json(directory / "report.json", report)
            phase = f"c{concurrency}-warmup"
            warmup = asyncio.run(
                benchmark(url, prompts[:concurrency], 4, concurrency, deadline - time.monotonic())
            )
            case["warmup_seconds"] = warmup["elapsed_seconds"]
            write_json(directory / f"warmup-c{concurrency}.json", warmup)
            phase = f"c{concurrency}-measure"
            print(json.dumps({"ep": ep, "stage": phase}), flush=True)
            with (directory / f"requests-c{concurrency}.jsonl").open("w") as raw:

                def save_request(request):
                    raw.write(json.dumps(request) + "\n")
                    raw.flush()

                measured = asyncio.run(
                    benchmark(
                        url,
                        prompts[:concurrency],
                        args.output_tokens,
                        concurrency,
                        deadline - time.monotonic(),
                        save_request,
                    )
                )
            case.update({key: value for key, value in measured.items() if key != "requests"})
            write_json(directory / f"case-c{concurrency}.json", measured)
            write_json(directory / "report.json", report)
            print(
                json.dumps(
                    {
                        "ep": ep,
                        "stage": "case_complete",
                        "c": concurrency,
                        "seconds": case["elapsed_seconds"],
                        "steady": case["steady_decode"],
                        "output_tps": case["output_tokens_per_second"],
                    }
                ),
                flush=True,
            )
        report["status"] = "COMPLETE_DIAGNOSTIC_ONLY"
    except Exception as error:
        report.update(status="STOPPED_NO_RETRY", error=repr(error), server_failure=failure)
    finally:
        stop.set()
        monitor.join(timeout=5)
        kill_process_tree(process.pid)
        process.wait(timeout=10)
        log.close()
        report["elapsed_seconds"] = time.monotonic() - start
        write_json(directory / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--ep-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--input-tokens", type=int, default=1024)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--prefill-chunk", type=int, default=1024)
    parser.add_argument("--backend", choices=["native", "reference"], default="native")
    parser.add_argument("--max-seconds", type=float, default=1180)
    parser.add_argument("--port", type=int, default=19280)
    args = parser.parse_args()
    if (
        min(
            args.input_tokens,
            args.output_tokens,
            args.prefill_chunk,
            args.max_seconds,
            args.tp_size,
            *args.concurrency,
        )
        <= 0
    ):
        raise ValueError("Positive workload and time cap required")
    if any(ep not in (1, args.tp_size) for ep in args.ep_sizes):
        raise ValueError("Only full EP is supported")
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    raw = json.loads((args.model / "config.json").read_text())
    vocabulary = raw.get("text_config", raw)["vocab_size"]
    rng = random.Random(71)
    prompts = [
        [rng.randrange(3, vocabulary) for _ in range(args.input_tokens)]
        for _ in range(max(args.concurrency))
    ]
    write_json(args.output / "inputs.json", prompts)
    started = time.monotonic()
    deadline = started + args.max_seconds
    report = {
        "status": "RUNNING_DIAGNOSTIC_ONLY",
        "args": vars(args) | {"model": str(args.model), "output": str(args.output)},
        "source_sha256": source_digest(Path.cwd()),
        "checkpoint_config_sha256": hashlib.sha256(
            (args.model / "config.json").read_bytes()
        ).hexdigest(),
        "measurement": "loopback HTTP SSE, one finite synchronized wave per concurrency",
        "numerical_acceptance": "NOT_PASSED; prior I34/I35 failures remain unresolved",
        "independent_sglang_parity": "NOT_RUN",
        "layouts": [],
    }
    write_json(args.output / "summary.json", report)
    for index, ep in enumerate(args.ep_sizes):
        # Reserve an equal remaining time slice for every layout, rather than
        # consuming the entire cap before the second model has loaded.
        layout_deadline = time.monotonic() + (deadline - time.monotonic()) / (
            len(args.ep_sizes) - index
        )
        result = measure_layout(args, ep, args.output / f"ep{ep}", layout_deadline, prompts)
        report["layouts"].append(result)
        write_json(args.output / "summary.json", report)
    complete = all(r["status"] == "COMPLETE_DIAGNOSTIC_ONLY" for r in report["layouts"])
    report.update(
        status="COMPLETE_DIAGNOSTIC_ONLY" if complete else "PARTIAL_DIAGNOSTIC_ONLY",
        elapsed_seconds=time.monotonic() - started,
    )
    write_json(args.output / "summary.json", report)
    print(
        json.dumps({"status": report["status"], "seconds": report["elapsed_seconds"]}), flush=True
    )


if __name__ == "__main__":
    main()
