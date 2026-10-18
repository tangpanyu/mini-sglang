"""One bounded EP64 continuation if the original shared sweep deadline expires."""

import json
import sys
import time
from pathlib import Path

import modal

if not modal.is_local():
    sys.path.insert(0, "/workspace/scripts")
from modal_glm import ROOT, cache, image, models, reports  # noqa: E402

app = modal.App("minisgl-glm53-finish-ep64")
RESERVE_USD = 6.5
RATE_USD = 19.4288


@app.function(
    image=image,
    gpu="H200:4",
    cpu=(16, 16),
    memory=(65536, 65536),
    timeout=1080,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/cache": cache, "/models": models, "/reports": reports},
)
def finish():
    import torch
    from glm_subprocess import run_bounded

    if torch.cuda.device_count() != 4 or torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("Four Hopper GPUs required")
    started = time.monotonic()
    directory = Path("/reports") / f"short-finish-{int(time.time())}"
    directory.mkdir()
    result = {
        "report_directory": str(directory),
        "status": "STARTED",
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(4)],
    }
    try:
        run = run_bounded(
            [
                sys.executable,
                "scripts/glm_serving_sweep.py",
                "--execute",
                "--model",
                "/models/glm53-fp8",
                "--output",
                str(directory / "comparison"),
                "--ep-sizes",
                "4",
                "--concurrency",
                "64",
                "--max-seconds",
                "1020",
            ],
            1040,
            "/workspace",
            directory / "run.log",
        )
        run.pop("output", None)
        result["run"] = run
        summary = directory / "comparison/summary.json"
        if summary.exists():
            result["comparison"] = json.loads(summary.read_text())
        result["status"] = result.get("comparison", {}).get("status", "STOPPED_NO_RETRY")
        return result
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        reports.commit()
        cache.commit()


def validate_continuation(previous, apps, ledger):
    comparison = previous["comparison"]
    if comparison["status"] != "PARTIAL_DIAGNOSTIC_ONLY":
        raise ValueError("Only an incomplete original sweep may be continued")
    completed = {
        (r["ep"], c["concurrency"])
        for r in comparison["layouts"]
        for c in r["cases"]
        if c["status"] == "COMPLETE_DIAGNOSTIC_ONLY"
    }
    expected = {(ep, c) for ep in (1, 4) for c in (1, 4, 8, 16, 32, 64)}
    if expected - completed != {(4, 64)}:
        raise ValueError("This continuation is scoped to the one unfinished EP64 point")
    if any(a["state"] != "stopped" or int(a["tasks"]) != 0 for a in apps):
        raise ValueError("Stop and reconcile prior tasks before continuing")
    if any("finished" not in r for r in ledger["runs"]):
        raise ValueError("An earlier run needs reconciliation")
    if any(r["stage"] == "short-sweep-finish" for r in ledger["runs"]):
        raise ValueError("No retry of this continuation")
    if ledger["reserved_usd"] + RESERVE_USD > ledger["limit_usd"] - 2:
        raise ValueError("Insufficient budget with $2 retained")
    if ledger.get("short_sweep_authorization", {}).get("additional_limit_usd", 0) < 20:
        raise ValueError("The separate round authorization is required")


@app.local_entrypoint()
def main(execute: bool = False):
    directory = ROOT / "artifacts/glm/short-sweep-20261018"
    previous = json.loads((directory / "result.json").read_text())
    apps = json.loads((directory / "apps-after-main.json").read_text())
    ledger_path = ROOT / "artifacts/glm/modal-budget.json"
    ledger = json.loads(ledger_path.read_text())
    validate_continuation(previous, apps, ledger)
    if not execute:
        print(
            json.dumps(
                {
                    "status": "PLAN_ONLY",
                    "ep": 4,
                    "concurrency": [64],
                    "reserve_usd": RESERVE_USD,
                    "timeout_seconds": 1080,
                }
            )
        )
        return
    output = directory / "continuation"
    output.mkdir(exist_ok=False)
    entry = {
        "stage": "short-sweep-finish",
        "started": time.time(),
        "reservation_usd": RESERVE_USD,
        "hourly_cost_usd": RATE_USD,
    }
    ledger["runs"].append(entry)
    ledger["reserved_usd"] = round(ledger["reserved_usd"] + RESERVE_USD, 4)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    try:
        result = finish.remote()
        target = output / "result.json"
        target.write_text(json.dumps(result, indent=2) + "\n")
        entry.update(result_file=str(target), result_status=result["status"])
    except Exception as error:
        entry["error"] = repr(error)
        raise
    finally:
        entry["finished"] = time.time()
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
