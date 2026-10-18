"""One capped H200x4 TP/EP diagnostic comparison; never retries failed jobs.

Requires a locally reconciled project ledger. The downloaded checkpoint is
reused. GPU precheck, TP4 and EP4 all share one 1200-second work deadline.
"""

import json
import sys
import time
from pathlib import Path

import modal

if not modal.is_local():
    sys.path.insert(0, "/workspace/scripts")
from modal_glm import ROOT, cache, image, models, reports  # noqa: E402

app = modal.App("minisgl-glm53-ep-comparison")
RESERVE_USD = 7.3
WORK_SECONDS = 1200


@app.function(
    image=image,
    gpu="H200:4",
    cpu=(16, 16),
    memory=(65536, 65536),
    timeout=1320,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/cache": cache, "/models": models, "/reports": reports},
)
def compare(hourly_cost_usd: float):
    import torch
    from glm_subprocess import run_bounded

    started = time.monotonic()
    directory = Path("/reports") / f"ep-compare-{int(time.time())}"
    directory.mkdir(exist_ok=False)
    summary = {"status": "STARTED", "report_directory": str(directory), "runs": []}
    try:
        if torch.cuda.device_count() != 4 or torch.cuda.get_device_capability()[0] < 9:
            raise RuntimeError("Four Hopper-or-newer GPUs required; do not accept skipped precheck")
        summary["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(4)]
        ready = json.loads(Path("/models/glm53-fp8/DOWNLOAD_READY.json").read_text())
        if ready["status"] != "DOWNLOAD_VERIFIED":
            raise RuntimeError("Verified FP8 checkpoint is required")
        check = run_bounded(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/glm/test_ep.py::test_gpu_fp8_ep_dispatch_and_experts",
                "-q",
                "-o",
                "addopts=",
            ],
            150,
            "/workspace",
            directory / "precheck.log",
        )
        check.pop("output", None)
        summary["runs"].append(check)
        if check["returncode"]:
            summary["status"] = "GPU_PRECHECK_FAILED_NO_FULL_LOAD"
            return summary
        remaining = int(WORK_SECONDS - (time.monotonic() - started))
        if remaining < 900:
            raise RuntimeError("Insufficient time for two model loads; stop before loading")
        measured = run_bounded(
            [
                sys.executable,
                "scripts/glm_parallel_compare.py",
                "--execute",
                "--model",
                "/models/glm53-fp8",
                "--output",
                str(directory / "comparison"),
                "--max-seconds",
                str(max(1, remaining - 15)),
                "--max-cost-usd",
                str(RESERVE_USD),
                "--hourly-cost-usd",
                str(hourly_cost_usd),
                "--input-tokens",
                "64",
                "--output-tokens",
                "8",
                "--concurrency",
                "1",
                "4",
                "--repeats",
                "2",
                "--diagnostic-throughput",
            ],
            remaining,
            "/workspace",
            directory / "run.log",
        )
        measured.pop("output", None)
        summary["runs"].append(measured)
        summary["status"] = "EXECUTED" if measured["returncode"] == 0 else "STOPPED_NO_RETRY"
        path = directory / "comparison/comparison.json"
        if path.exists():
            summary["comparison"] = json.loads(path.read_text())
        return summary
    except Exception as error:
        summary.update(status="ERROR", error=str(error))
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        reports.commit()
        print(json.dumps(summary), flush=True)


@app.local_entrypoint()
def main(execute: bool = False, hourly_cost_usd: float = 19.4288):
    # Require an explicit rate covering our resource caps and a reserve that
    # covers the function timeout plus 30s startup/shutdown margin.
    if hourly_cost_usd < 19.4288 or hourly_cost_usd * 1350 / 3600 > RESERVE_USD:
        raise ValueError("Refresh rates/resource caps: $7.3 reserve does not cover this rate")
    if not execute:
        print(
            json.dumps(
                {
                    "status": "PLAN_ONLY",
                    "reserve_usd": RESERVE_USD,
                    "work_seconds": WORK_SECONDS,
                    "hourly_cost_usd": hourly_cost_usd,
                }
            )
        )
        return
    ledger_path = ROOT / "artifacts/glm/modal-budget.json"
    ledger = json.loads(ledger_path.read_text())
    if any("finished" not in run for run in ledger["runs"]):
        raise RuntimeError("An earlier task still needs reconciliation")
    if ledger["reserved_usd"] + RESERVE_USD > min(28, ledger["limit_usd"] - 2):
        raise RuntimeError("Insufficient project budget with $2 retained")
    entry = {
        "stage": "ep-comparison",
        "reservation_usd": RESERVE_USD,
        "started": time.time(),
        "hourly_cost_usd": hourly_cost_usd,
    }
    ledger["runs"].append(entry)
    ledger["reserved_usd"] += RESERVE_USD
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    try:
        result = compare.remote(hourly_cost_usd)
        target = ROOT / "artifacts/glm/ep-20261018-metrics/result.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2) + "\n")
        entry["result_file"] = str(target)
        if result["status"] != "EXECUTED":
            raise RuntimeError(f"Comparison stopped: {result['status']}; no automatic retry")
    except Exception as error:
        entry["error"] = str(error)
        raise
    finally:
        entry["finished"] = time.time()
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
