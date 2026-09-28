"""Functional checks only. CPU image build/download precede GPU allocation.

Run with the mini-sglang conda Python. If gRPC fails behind the local proxy,
unset HTTP_PROXY/HTTPS_PROXY/ALL_PROXY for this command only.
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("minisgl-glm53-functional")
cache = modal.Volume.from_name("minisgl-glm53-cache", create_if_missing=True)
models = modal.Volume.from_name("minisgl-glm53-models", create_if_missing=True)
reports = modal.Volume.from_name("minisgl-glm53-reports", create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential", "ninja-build", "git")
    .pip_install(
        "torch==2.14.0",
        "transformers==5.12.1",
        "sgl-kernel==0.3.21",
        "flashinfer-python==0.7.0",
        "fla-core==0.5.0",
        "tilelang==0.1.12",
        "einops==0.8.2",
        "pytest==9.1.1",
        "accelerate",
        "msgpack",
        "pyzmq",
        "uvicorn",
        "fastapi",
        "prompt-toolkit",
        "openai",
        "safetensors",
    )
    .env(
        {
            "PYTHONPATH": "/workspace/python",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": "/models/hf",
            "TRITON_CACHE_DIR": "/cache/torch214-cu130-sm90/triton",
            "TORCH_EXTENSIONS_DIR": "/cache/torch214-cu130-sm90/torch",
            "TVM_FFI_CACHE_DIR": "/cache/torch214-cu130-sm90/tvm",
            "TILELANG_CACHE_DIR": "/cache/torch214-cu130-sm90/tilelang",
            "FLASHINFER_WORKSPACE_BASE": "/cache/torch214-cu130-sm90/flashinfer",
            "FLA_FLASH_KDA": "0",
        }
    )
    .add_local_dir(ROOT / "python", "/workspace/python", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir(ROOT / "tests", "/workspace/tests", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir(ROOT / "scripts", "/workspace/scripts", ignore=["**/__pycache__/**", "**/*.pyc"])
)
mounts = {"/cache": cache, "/models": models, "/reports": reports}


@app.function(image=image, cpu=2, memory=4096, timeout=900, volumes=mounts, retries=0)
def prepare(download: bool = False):
    import importlib.metadata as metadata
    import subprocess

    versions = {
        p: metadata.version(p)
        for p in ("torch", "triton", "tilelang", "fla-core", "flashinfer-python")
    }
    versions["dependency_lock"] = subprocess.check_output(
        ["python", "-m", "pip", "freeze"], text=True
    )
    if download:
        try:
            subprocess.run(
                ["python", "/workspace/scripts/glm_download.py"],
                check=True,
                timeout=840,
            )
            versions["checkpoint"] = json.loads(Path("/models/glm53-bf16/READY.json").read_text())
        finally:
            models.commit()
    print(json.dumps(versions))
    return versions


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes=mounts, retries=0)
def download_checkpoint():
    import subprocess

    try:
        subprocess.run(
            ["python", "/workspace/scripts/glm_download.py", "--workers", "16"],
            check=True,
            timeout=3540,
        )
        return json.loads(Path("/models/glm53-bf16/READY.json").read_text())
    finally:
        models.commit()


def _test(command, timeout=540):
    import os
    import signal
    import subprocess
    import threading

    import torch

    started = time.time()
    lines = []
    with subprocess.Popen(
        command,
        cwd="/workspace",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as process:

        def expire():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)

        timer = threading.Timer(timeout, expire)
        timer.start()
        try:
            for line in process.stdout:
                lines.append(line)
                print(line, end="", flush=True)
            returncode = process.wait()
        finally:
            timer.cancel()
    report = {
        "command": command,
        "returncode": returncode,
        "seconds": time.time() - started,
        "gpu": torch.cuda.get_device_name(),
        "output": "".join(lines),
    }
    import hashlib

    digest = hashlib.sha256()
    for directory in ("python", "scripts", "tests"):
        for path in sorted(Path("/workspace", directory).rglob("*.py")):
            digest.update(str(path.relative_to("/workspace")).encode())
            digest.update(path.read_bytes())
    report["source_sha256"] = digest.hexdigest()
    filename = f"{int(started)}-{torch.cuda.get_device_name().replace(' ', '_')}.json"
    Path("/reports", filename).write_text(json.dumps(report, indent=2))
    cache.commit()
    reports.commit()
    return report


@app.function(image=image, gpu="H100", cpu=4, memory=16384, timeout=600, volumes=mounts, retries=0)
def h100():
    return _test(["python", "scripts/glm_functional.py"])


@app.function(image=image, gpu="H200", cpu=4, memory=16384, timeout=600, volumes=mounts, retries=0)
def h200():
    return _test(["python", "scripts/glm_functional.py"])


@app.function(image=image, gpu="H100", cpu=4, memory=16384, timeout=360, volumes=mounts, retries=0)
def diagnose():
    return _test(["python", "scripts/glm_diagnose.py"], timeout=300)


@app.function(image=image, cpu=4, memory=16384, timeout=600, volumes=mounts, retries=0)
def export_prefix():
    import subprocess

    subprocess.run(
        [
            "python",
            "/workspace/scripts/glm_export_prefix.py",
            "--model",
            "/models/glm53-bf16",
            "--output",
            "/reports/trained-dense-prefix",
        ],
        check=True,
        timeout=540,
    )
    reports.commit()
    return json.loads(Path("/reports/trained-dense-prefix/diagnostic.json").read_text())


@app.function(image=image, cpu=1, memory=1024, timeout=90, volumes={"/reports": reports}, retries=0)
def hash_prefix():
    import hashlib

    hashes = {}
    for name in ("model.safetensors", "config.json", "diagnostic.json"):
        path = Path("/reports/trained-dense-prefix", name)
        with path.open("rb") as handle:
            hashes[name] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(handle, "sha256").hexdigest(),
            }
    return hashes


@app.function(
    image=image, gpu="H100:8", cpu=16, memory=32768, timeout=600, volumes=mounts, retries=0
)
def tp():
    return _test(["python", "scripts/glm_tp_check.py", "--tiny"], timeout=540)


@app.function(
    image=image, gpu="H100:8", cpu=16, memory=32768, timeout=240, volumes=mounts, retries=0
)
def tp_scheduler():
    return _test(
        ["python", "scripts/glm_tp_check.py", "--scheduler-only", "--sizes", "8"], timeout=210
    )


@app.function(
    image=image, gpu="H200:8", cpu=16, memory=32768, timeout=720, volumes=mounts, retries=0
)
def official():
    ready = Path("/models/glm53-bf16/READY.json")
    if not ready.is_file():
        raise RuntimeError(
            "Run the CPU download/header validation stage before allocating this task"
        )
    return _test(
        [
            "torchrun",
            "--standalone",
            "--nproc_per_node=8",
            "scripts/glm_checkpoint_check.py",
            "--model",
            "/models/glm53-bf16",
            "--output",
            f"/reports/official-{int(time.time())}",
        ],
        timeout=660,
    )


@app.local_entrypoint()
def main(stage: str = "prepare"):
    # Conservative reservation ledger: a failed/interrupted invocation retains
    # its full timeout charge. It cannot trigger an unbounded retry sequence.
    actions = {
        "prepare": (lambda: prepare.remote(), 0.5),
        "download": (download_checkpoint.remote, 1.0),
        "h100": (h100.remote, 2.6),
        "h200": (h200.remote, 3.0),
        "tp": (tp.remote, 6.5),
        "tp-scheduler": (tp_scheduler.remote, 3.0),
        "official": (official.remote, 9.5),
        "diagnose": (diagnose.remote, 1.0),
        "export-prefix": (export_prefix.remote, 0.5),
        "hash-prefix": (hash_prefix.remote, 0.1),
    }
    if stage not in actions:
        raise ValueError(f"Unknown stage: {stage}")
    directory = ROOT / "artifacts" / "glm"
    directory.mkdir(parents=True, exist_ok=True)
    ledger_file = directory / "modal-budget.json"
    ledger = (
        json.loads(ledger_file.read_text())
        if ledger_file.exists()
        else {"limit_usd": 30, "reserved_usd": 0, "runs": []}
    )
    call, reservation = actions[stage]
    if ledger["runs"] and "finished" not in ledger["runs"][-1]:
        raise RuntimeError("Finish or reconcile the current cloud task before starting another")
    if ledger["reserved_usd"] + reservation > min(28, ledger["limit_usd"] - 2):
        raise RuntimeError("Budget guard: insufficient reserve within $30 (including $2 margin)")
    entry = {"stage": stage, "reservation_usd": reservation, "started": time.time()}
    ledger["reserved_usd"] += reservation
    ledger["runs"].append(entry)
    ledger_file.write_text(json.dumps(ledger, indent=2) + "\n")
    try:
        result = call()
    except Exception as error:
        entry["error"] = f"{type(error).__name__}: {error}"
        entry["finished"] = time.time()
        ledger_file.write_text(json.dumps(ledger, indent=2) + "\n")
        raise
    entry["result"] = result
    entry["finished"] = time.time()
    rates = {
        "h100": 0.001097 + 4 * 0.0000131 + 16 * 0.00000222,
        "h200": 0.001261 + 4 * 0.0000131 + 16 * 0.00000222,
        "tp": 8 * 0.001097 + 16 * 0.0000131 + 32 * 0.00000222,
        "tp-scheduler": 8 * 0.001097 + 16 * 0.0000131 + 32 * 0.00000222,
        "official": 8 * 0.001261 + 16 * 0.0000131 + 32 * 0.00000222,
        "diagnose": 0.001097 + 4 * 0.0000131 + 16 * 0.00000222,
    }
    if stage in rates:
        entry["budget_charge_upper_usd"] = min(
            reservation, round((entry["finished"] - entry["started"] + 120) * rates[stage], 4)
        )
        entry["upper_bound_basis"] = (
            "Call wall time plus 120 seconds at published rates; not an invoice."
        )
    ledger["reserved_usd"] = sum(
        run.get("budget_charge_upper_usd", run["reservation_usd"]) for run in ledger["runs"]
    )
    ledger_file.write_text(json.dumps(ledger, indent=2) + "\n")
    (directory / f"{stage}-{int(entry['started'])}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    if "dependency_lock" in result:
        (directory / "modal-environment.lock").write_text(result["dependency_lock"])
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("output", "dependency_lock")}, indent=2
        )
    )
    if isinstance(result, dict) and result.get("returncode", 0):
        raise RuntimeError(f"{stage} functional checks failed; report saved")
