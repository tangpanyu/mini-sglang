"""One short-window H200x4 sweep, under a separately authorized round budget."""

import json
import sys
import time
from pathlib import Path

import modal

if not modal.is_local():
    sys.path.insert(0, "/workspace/scripts")
from modal_glm import ROOT, cache, image, models, reports  # noqa: E402

app = modal.App("minisgl-glm53-short-sweep")
WORK_SECONDS = 1740
TIMEOUT_SECONDS = 1800
RESERVE_USD = 10.4


@app.function(
    image=image,
    gpu="H200:4",
    cpu=(16, 16),
    memory=(65536, 65536),
    timeout=TIMEOUT_SECONDS,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/cache": cache, "/models": models, "/reports": reports},
)
def sweep():
    import subprocess

    import torch
    from glm_subprocess import run_bounded

    started = time.monotonic()
    directory = Path("/reports") / f"short-sweep-{int(time.time())}"
    directory.mkdir()
    result = {"status": "STARTED", "report_directory": str(directory)}
    try:
        if torch.cuda.device_count() != 4 or torch.cuda.get_device_capability()[0] < 9:
            raise RuntimeError("Four Hopper-or-newer GPUs required")
        ready = json.loads(Path("/models/glm53-fp8/DOWNLOAD_READY.json").read_text())
        if ready["status"] != "DOWNLOAD_VERIFIED":
            raise RuntimeError("Verified checkpoint required")
        result["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(4)]
        result["dependencies"] = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True
        )
        # Some Modal containers expose CUDA without supporting this optional
        # NVML topology query. Retain the error without blocking inference.
        try:
            topology = subprocess.run(
                ["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=5
            )
            result["gpu_topology"] = {
                "returncode": topology.returncode,
                "stdout": topology.stdout,
                "stderr": topology.stderr,
            }
        except (OSError, subprocess.SubprocessError) as error:
            result["gpu_topology"] = {"error": repr(error)}
        (directory / "environment.json").write_text(json.dumps(result, indent=2) + "\n")
        measured = run_bounded(
            [
                sys.executable,
                "scripts/glm_serving_sweep.py",
                "--execute",
                "--model",
                "/models/glm53-fp8",
                "--output",
                str(directory / "comparison"),
                "--max-seconds",
                str(WORK_SECONDS - 15),
            ],
            WORK_SECONDS,
            "/workspace",
            directory / "run.log",
        )
        measured.pop("output", None)
        result["run"] = measured
        path = directory / "comparison/summary.json"
        if path.exists():
            result["comparison"] = json.loads(path.read_text())
        result["status"] = result.get("comparison", {}).get("status", "STOPPED_NO_RETRY")
        return result
    except Exception as error:
        result.update(status="ERROR", error=repr(error))
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        reports.commit()
        cache.commit()


@app.local_entrypoint()
def main(
    execute: bool = False,
    hourly_cost_usd: float = 19.4288,
    restart_after_metadata_fix: bool = False,
):
    if hourly_cost_usd < 19.4288 or hourly_cost_usd * (TIMEOUT_SECONDS + 120) / 3600 > RESERVE_USD:
        raise ValueError("Reservation does not cover capped resources and cleanup")
    if not execute:
        print(
            json.dumps(
                {
                    "status": "PLAN_ONLY",
                    "reserve_usd": RESERVE_USD,
                    "timeout_seconds": TIMEOUT_SECONDS,
                    "output_tokens": 32,
                    "concurrency": [1, 4, 8, 16, 32, 64],
                }
            )
        )
        return
    ledger_path = ROOT / "artifacts/glm/modal-budget.json"
    ledger = json.loads(ledger_path.read_text())
    authorization = ledger.get("short_sweep_authorization", {})
    if authorization.get("additional_limit_usd", 0) < RESERVE_USD:
        raise RuntimeError("Record the user's separate round authorization before allocation")
    if ledger["reserved_usd"] + RESERVE_USD > ledger["limit_usd"] - 2:
        raise RuntimeError("Insufficient budget with the retained $2 margin")
    if any("finished" not in run for run in ledger["runs"]):
        raise RuntimeError("An earlier task needs reconciliation")
    previous = [run for run in ledger["runs"] if run["stage"] == "short-sweep"]
    if previous and not (
        restart_after_metadata_fix
        and len(previous) == 1
        and previous[0].get("result_status") == "METADATA_FAILED_NO_MODEL_LOAD"
        and "budget_charge_upper_usd" in previous[0]
    ):
        raise RuntimeError("No automatic retry; only one reconciled metadata repair is allowed")
    entry = {
        "stage": "short-sweep",
        "started": time.time(),
        "reservation_usd": RESERVE_USD,
        "hourly_cost_usd": hourly_cost_usd,
    }
    ledger["runs"].append(entry)
    ledger["reserved_usd"] = round(ledger["reserved_usd"] + RESERVE_USD, 4)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    try:
        result = sweep.remote()
        target = ROOT / "artifacts/glm/short-sweep-20261018/result.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2) + "\n")
        entry["result_file"] = str(target)
        entry["result_status"] = result["status"]
    except Exception as error:
        entry["error"] = repr(error)
        raise
    finally:
        entry["finished"] = time.time()
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
