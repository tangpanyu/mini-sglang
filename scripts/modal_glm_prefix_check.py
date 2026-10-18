"""One capped trained-prefix TP4/EP4 diagnosis, within the existing $2 round."""

import json
import sys
import time
from pathlib import Path

import modal

if not modal.is_local():
    sys.path.insert(0, "/workspace/scripts")
from modal_glm import ROOT, cache, image, models, reports  # noqa: E402

app = modal.App("minisgl-glm53-trained-prefix-diagnostic")
STAGE = "hopper-synthetic-layer-20261018-trained-prefix"
RESERVE_USD = 1.50
RATE = (4 * 4.54 + 8 * 0.0473 + 32 * 0.008) / 3600
WORK_SECONDS, FUNCTION_SECONDS, STARTUP_SECONDS, CLEANUP_SECONDS = 165, 205, 40, 30


def plan():
    upper = RATE * (FUNCTION_SECONDS + STARTUP_SECONDS + CLEANUP_SECONDS)
    if upper + 0.06 > RESERVE_USD:
        raise ValueError("Resource envelope exceeds reservation")
    return {
        "scope": "official FP8 first five decoder layers, same fixed 65 tokens",
        "gpu_candidates": ["H200:4", "H100:4"],
        "reservation_usd": RESERVE_USD,
        "combined_round_cap_usd": 2,
        "resource_envelope_usd": upper,
        "function_seconds": FUNCTION_SECONDS,
        "worker_seconds": WORK_SECONDS,
        "startup_seconds": STARTUP_SECONDS,
        "cleanup_allowance_seconds": CLEANUP_SECONDS,
        "retries": 0,
        "full_model_loaded": False,
        "performance_test": False,
    }


def validate_ledger(ledger):
    if any("finished" not in r for r in ledger["runs"]):
        raise RuntimeError("An earlier run needs reconciliation")
    if any(r["stage"] == STAGE for r in ledger["runs"]):
        raise RuntimeError("No automatic prefix retry authorized")
    previous = sum(
        r.get("settled_upper_usd", r.get("budget_charge_upper_usd", r["reservation_usd"]))
        for r in ledger["runs"]
        if r["stage"].startswith("hopper-synthetic-layer-20261018")
    )
    if previous + RESERVE_USD > 2:
        raise RuntimeError("Combined diagnostic round would exceed $2")
    if ledger["reserved_usd"] + RESERVE_USD > ledger["limit_usd"]:
        raise RuntimeError("Project ledger cap would be exceeded")


@app.function(
    image=image,
    gpu=["H200:4", "H100:4"],
    cpu=(8, 8),
    memory=(32768, 32768),
    timeout=FUNCTION_SECONDS,
    startup_timeout=STARTUP_SECONDS,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/cache": cache, "/models": models, "/reports": reports},
)
def diagnose(run_name):
    import tarfile

    from glm_subprocess import run_bounded

    directory = Path("/reports") / run_name
    directory.mkdir(exist_ok=False)
    started = time.monotonic()
    result = {"status": "STARTED", "plan": plan(), "report_directory": str(directory)}
    try:
        result["process"] = run_bounded(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=4",
                "scripts/glm_prefix_parallel_check.py",
                "--model",
                "/models/glm53-fp8",
                "--layers",
                "5",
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
        with tarfile.open(directory / "evidence.tar", "w") as archive:
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path.name != "evidence.tar":
                    archive.add(path, arcname=str(path.relative_to(directory)))
        reports.commit()
        cache.commit()


@app.local_entrypoint()
def main(execute: bool = False):
    proposed = plan()
    ledger_path = ROOT / "artifacts/glm/modal-budget.json"
    ledger = json.loads(ledger_path.read_text())
    validate_ledger(ledger)
    if not execute:
        print(json.dumps(proposed, indent=2))
        return
    output = ROOT / "artifacts/glm/hopper-layer-20261018/multilayer/cloud"
    output.mkdir(parents=True, exist_ok=False)
    run_name = f"trained-prefix-{int(time.time())}"
    entry = {
        "stage": STAGE,
        "started": time.time(),
        "reservation_usd": RESERVE_USD,
        "hourly_cost_usd": RATE * 3600,
        "app_id": app.app_id,
        "report_directory": "/reports/" + run_name,
        "authorization": "User requested more layers; reuse trained prefix, combined diagnostic cap $2",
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
        result = call.get(timeout=450)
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
