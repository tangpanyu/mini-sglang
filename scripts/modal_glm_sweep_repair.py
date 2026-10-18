"""Verify the unused-M compilation repair, then complete only EP64 once."""

import json
import sys
import time
from pathlib import Path

import modal

if not modal.is_local():
    sys.path.insert(0, "/workspace/scripts")
from modal_glm import ROOT, cache, image, models, reports  # noqa: E402

app = modal.App("minisgl-glm53-ep64-compile-fix")
RESERVE_USD = 3.6
RATE_USD = 19.4288


@app.function(
    image=image,
    gpu="H200:4",
    cpu=(16, 16),
    memory=(65536, 65536),
    timeout=540,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/cache": cache, "/models": models, "/reports": reports},
)
def repaired():
    import torch
    from glm_subprocess import run_bounded

    if torch.cuda.device_count() != 4 or torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("Four Hopper GPUs required")
    started = time.monotonic()
    directory = Path("/reports") / f"short-repaired-{int(time.time())}"
    directory.mkdir()
    result = {
        "report_directory": str(directory),
        "status": "STARTED",
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(4)],
    }
    try:
        precheck = run_bounded(
            [
                sys.executable,
                "scripts/glm_fp8_specialization_check.py",
                "--native",
                "--output",
                str(directory / "native-check.json"),
            ],
            45,
            "/workspace",
            directory / "native-check.log",
        )
        precheck.pop("output", None)
        result["precheck"] = precheck
        if precheck["returncode"]:
            result["status"] = "PRECHECK_FAILED_NO_MODEL_LOAD"
            return result
        result["native_check"] = json.loads((directory / "native-check.json").read_text())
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
                "430",
            ],
            450,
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


@app.local_entrypoint()
def main(execute: bool = False):
    directory = ROOT / "artifacts/glm/short-sweep-20261018"
    previous = json.loads((directory / "continuation/result.json").read_text())
    if previous["status"] != "PARTIAL_DIAGNOSTIC_ONLY":
        raise RuntimeError("Only the timed-out EP64 continuation is in scope")
    apps = json.loads((directory / "apps-after-continuation.json").read_text())
    if any(a["state"] != "stopped" or int(a["tasks"]) != 0 for a in apps):
        raise RuntimeError("Previous tasks must stop before the repair run")
    proof = json.loads((directory / "compile-probe/expanded-check.json").read_text())
    if proof["status"] != "PASS_OFFLINE_PTX_ONLY" or not all(
        r["ptx_identical"] for r in proof["rows"]
    ):
        raise RuntimeError("Offline PTX equivalence proof is required")
    ledger_path = ROOT / "artifacts/glm/modal-budget.json"
    ledger = json.loads(ledger_path.read_text())
    if any("finished" not in r for r in ledger["runs"]):
        raise RuntimeError("An earlier task needs reconciliation")
    if any(r["stage"] == "short-sweep-compile-repair" for r in ledger["runs"]):
        raise RuntimeError("This repair run has no retry")
    spent = sum(
        r.get("settled_upper_usd", r.get("budget_charge_upper_usd", r["reservation_usd"]))
        for r in ledger["runs"]
        if r["stage"].startswith("short-sweep")
    )
    if spent + RESERVE_USD > ledger["short_sweep_authorization"]["additional_limit_usd"]:
        raise RuntimeError("The additional round cap would be exceeded")
    if ledger["reserved_usd"] + RESERVE_USD > ledger["limit_usd"] - 2:
        raise RuntimeError("The project must retain $2")
    if not execute:
        print(
            json.dumps(
                {
                    "status": "PLAN_ONLY",
                    "round_accounted_usd": spent,
                    "reserve_usd": RESERVE_USD,
                    "timeout_seconds": 540,
                }
            )
        )
        return
    output = directory / "repaired"
    output.mkdir(exist_ok=False)
    entry = {
        "stage": "short-sweep-compile-repair",
        "started": time.time(),
        "reservation_usd": RESERVE_USD,
        "hourly_cost_usd": RATE_USD,
    }
    ledger["runs"].append(entry)
    ledger["reserved_usd"] = round(ledger["reserved_usd"] + RESERVE_USD, 4)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    try:
        result = repaired.remote()
        target = output / "result.json"
        target.write_text(json.dumps(result, indent=2) + "\n")
        entry.update(result_file=str(target), result_status=result["status"])
    except Exception as error:
        entry["error"] = repr(error)
        raise
    finally:
        entry["finished"] = time.time()
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
