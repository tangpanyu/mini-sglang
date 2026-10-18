"""Capped Hopper x4 synthetic-layer diagnosis; never mount model weights.

modal run scripts/modal_glm_layer_check.py --execute
Default is plan-only. User-requested continuation after the unallocated H200
attempt; one invocation with H200/H100 scheduling alternatives, no input retries.
Prices checked at https://modal.com/pricing on 2026-10-18.
"""

import json
import sys
import time
from pathlib import Path

import modal

if not modal.is_local():
    sys.path.insert(0, "/workspace/scripts")
from modal_glm import ROOT, cache, image, reports  # noqa: E402

app = modal.App("minisgl-glm53-one-layer-diagnostic")
STAGE = "hopper-synthetic-layer-20261018-resume"
GPU_OPTIONS = ["H200:4", "H100:4"]
CAP_USD = 2.0
RESERVE_USD = 1.8
# WorkspaceBillingRates gives exact hourly values; the public per-second
# display is rounded. CPU and memory are capped at these requested limits.
RATE_PER_SECOND = (4 * 4.54 + 8 * 0.0473 + 32 * 0.008) / 3600
WORK_SECONDS = 150
FUNCTION_SECONDS = 205
STARTUP_SECONDS = 45
CLIENT_SECONDS = 600
CLEANUP_SECONDS = 45


def plan():
    estimate = RATE_PER_SECOND * (STARTUP_SECONDS + FUNCTION_SECONDS + CLEANUP_SECONDS)
    if estimate + 0.20 > RESERVE_USD or RESERVE_USD > CAP_USD:
        raise ValueError("Resource limits do not fit the new $2 diagnostic authorization")
    return {
        "status": "PLAN_ONLY",
        "scope": "one synthetic MoE, native FP8 and NCCL; no model or throughput",
        "gpu": GPU_OPTIONS,
        "cpu_limit": 8,
        "memory_limit_mib": 32768,
        "user_cap_usd": CAP_USD,
        "reservation_usd": RESERVE_USD,
        "price_source": "https://modal.com/pricing",
        "hourly_rate_usd": RATE_PER_SECOND * 3600,
        "resource_envelope_usd": estimate,
        "work_timeout_seconds": WORK_SECONDS,
        "function_timeout_seconds": FUNCTION_SECONDS,
        "startup_timeout_seconds": STARTUP_SECONDS,
        "client_deadline_seconds": CLIENT_SECONDS,
        "cleanup_allowance_seconds": CLEANUP_SECONDS,
        "retries": 0,
        "models_volume_mounted": False,
    }


@app.function(
    image=image,
    gpu=GPU_OPTIONS,
    cpu=(8, 8),
    memory=(32768, 32768),
    timeout=FUNCTION_SECONDS,
    startup_timeout=STARTUP_SECONDS,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/cache": cache, "/reports": reports},
)
def diagnose(run_name: str):
    import tarfile

    from glm_subprocess import run_bounded

    directory = Path("/reports") / run_name
    directory.mkdir(exist_ok=False)
    started = time.monotonic()
    result = {"status": "STARTED", "report_directory": str(directory), "plan": plan()}
    try:
        result["process"] = run_bounded(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=4",
                "scripts/glm_distributed_layer_check.py",
                "--device",
                "cuda",
                "--backend",
                "native",
                "--shape",
                "official-width",
                "--output",
                str(directory / "tensors"),
            ],
            WORK_SECONDS,
            "/workspace",
            directory / "worker.log",
        )
        result["process"].pop("output", None)
        report = directory / "tensors/report.json"
        if report.exists():
            result["diagnosis"] = json.loads(report.read_text())
        result["status"] = (
            result.get("diagnosis", {}).get("status", "NO_REPORT")
            if result["process"]["returncode"] == 0
            else "FAILED_OR_TIMED_OUT_NO_RETRY"
        )
        return result
    finally:
        result["seconds"] = time.monotonic() - started
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        # Retrieval happens from the persistent volume after the GPU call ends.
        with tarfile.open(directory / "evidence.tar", "w") as archive:
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path.name != "evidence.tar":
                    archive.add(path, arcname=str(path.relative_to(directory)))
        reports.commit()
        cache.commit()


def validate_ledger(ledger):
    if any("finished" not in r for r in ledger["runs"]):
        raise RuntimeError("An earlier run needs reconciliation")
    if any(r["stage"] == STAGE for r in ledger["runs"]):
        raise RuntimeError("This continuation permits no automatic retry")
    previous = sum(
        r.get("settled_upper_usd", r.get("budget_charge_upper_usd", r["reservation_usd"]))
        for r in ledger["runs"]
        if r["stage"].startswith("hopper-synthetic-layer-20261018")
    )
    if previous + RESERVE_USD > CAP_USD:
        raise RuntimeError("The combined diagnostic attempts would exceed $2")
    if ledger["reserved_usd"] + RESERVE_USD > ledger["limit_usd"]:
        raise RuntimeError("Project ledger cap would be exceeded")


@app.local_entrypoint()
def main(execute: bool = False):
    proposed = plan()
    ledger_path = ROOT / "artifacts/glm/modal-budget.json"
    ledger = json.loads(ledger_path.read_text())
    validate_ledger(ledger)
    if not execute:
        print(json.dumps(proposed, indent=2))
        return
    output = ROOT / "artifacts/glm/hopper-layer-20261018/resume/cloud"
    output.mkdir(parents=True, exist_ok=False)
    run_name = f"one-layer-{int(time.time())}"
    entry = {
        "stage": STAGE,
        "started": time.time(),
        "reservation_usd": RESERVE_USD,
        "hourly_cost_usd": RATE_PER_SECOND * 3600,
        "app_id": app.app_id,
        "report_directory": "/reports/" + run_name,
        "authorization": "User explicitly requested continuation; combined cap $2, no full model",
    }
    ledger["runs"].append(entry)
    ledger["reserved_usd"] = round(ledger["reserved_usd"] + RESERVE_USD, 4)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    (output / "plan.json").write_text(json.dumps(proposed, indent=2) + "\n")
    call = None
    try:
        call = diagnose.spawn(run_name)
        entry["function_call_id"] = call.object_id
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
        result = call.get(timeout=CLIENT_SECONDS)
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        entry["result_status"] = result["status"]
        print(json.dumps({"status": result["status"], "seconds": result["seconds"]}))
    except Exception as error:
        entry["error"] = repr(error)
        if call is not None:
            call.cancel(terminate_containers=True)
        raise
    finally:
        entry["finished"] = time.time()
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2))
