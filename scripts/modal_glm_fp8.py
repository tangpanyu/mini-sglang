"""Bounded, serial FP8 validation; reuse prepared dependencies and model volume.

Run: python -m modal run scripts/modal_glm_fp8.py --stage official
Use --skip-precheck for one official run after the same operators were validated.
Stages: operators (H100), official (H200 x4). Does not download weights.
"""

import json
import sys
import time
from pathlib import Path

import modal

# Modal imports this entry module from /root; shared scripts live in /workspace.
if not modal.is_local():
    sys.path.insert(0, "/workspace/scripts")
from modal_glm import ROOT, _test, cache, image, models, reports  # noqa: E402

app = modal.App("minisgl-glm53-fp8-validation")


def _run(command, seconds, directory):
    path = Path("/reports") / directory
    path.mkdir(exist_ok=False)
    # The shared runner streams logs, records the source hash and kills the
    # entire process group on timeout, including torchrun workers.
    summary = _test(command, timeout=seconds, log_path=path / "run.log")
    summary["report_directory"] = str(path)
    (path / "run.log").write_text(summary["output"])
    model_report = path / "model" / "report.json"
    if model_report.exists():
        summary["model_report"] = json.loads(model_report.read_text())
    (path / "summary.json").write_text(json.dumps(summary, indent=2))
    reports.commit()
    print(json.dumps({k: v for k, v in summary.items() if k != "output"}), flush=True)
    return summary


@app.function(
    image=image,
    gpu="H100",
    cpu=(4, 4),
    memory=(16384, 16384),
    timeout=420,
    retries=0,
    max_containers=1,
    volumes={"/cache": cache, "/reports": reports},
)
def operators():
    return _run(
        ["python", "-m", "pytest", "tests/glm/test_fp8_ops.py", "-q", "-o", "addopts="],
        360,
        f"fp8-ops-{int(time.time())}",
    )


@app.function(
    image=image,
    gpu="H200:4",
    cpu=(16, 16),
    memory=(65536, 65536),
    # The measured full checkpoint load alone took about 400 seconds.
    timeout=900,
    retries=0,
    max_containers=1,
    volumes={"/cache": cache, "/reports": reports, "/models": models},
)
def official(skip_precheck: bool = False):
    ready = json.loads(Path("/models/glm53-fp8/DOWNLOAD_READY.json").read_text())
    if ready["status"] != "DOWNLOAD_VERIFIED":
        raise RuntimeError("Download and verify the FP8 checkpoint first")
    # Recheck operator output types before the expensive full-model load.
    precheck = None
    if not skip_precheck:
        precheck = _run(
            [
                "python",
                "-m",
                "pytest",
                "tests/glm/test_fp8_ops.py",
                "tests/glm/test_fp8_model.py::test_gpu_quantized_model_matches_reference",
                "-q",
                "-o",
                "addopts=",
            ],
            75,
            f"fp8-precheck-{int(time.time())}",
        )
        if precheck["returncode"]:
            return precheck
    directory = f"fp8-official-{int(time.time())}"
    result = _run(
        [
            "torchrun",
            "--standalone",
            "--nproc_per_node=4",
            "scripts/glm_fp8_check.py",
            "--model",
            "/models/glm53-fp8",
            "--output",
            f"/reports/{directory}/model",
        ],
        780,
        directory,
    )
    result["precheck"] = precheck
    result["precheck_skipped"] = skip_precheck
    return result


@app.local_entrypoint()
def main(stage: str = "operators", skip_precheck: bool = False):
    if skip_precheck and stage != "official":
        raise ValueError("--skip-precheck applies only to the official stage")
    # H200 x4 + resource caps, 900 seconds plus 120 seconds of headroom.
    call, reservation = {"operators": (operators.remote, 0.7), "official": (official.remote, 5.6)}[
        stage
    ]
    ledger_path = ROOT / "artifacts/glm/modal-budget.json"
    ledger = json.loads(ledger_path.read_text())
    if any("finished" not in r for r in ledger["runs"]):
        raise RuntimeError("Reconcile the active cloud task before another run")
    if ledger["reserved_usd"] + reservation > min(28, ledger["limit_usd"] - 2):
        raise RuntimeError("Insufficient reserve within the $30 budget")
    entry = {"stage": "fp8-" + stage, "reservation_usd": reservation, "started": time.time()}
    ledger["runs"].append(entry)
    ledger["reserved_usd"] += reservation
    ledger_path.write_text(json.dumps(ledger, indent=2))
    try:
        result = call(skip_precheck=skip_precheck) if stage == "official" else call()
        target = ROOT / "artifacts/glm" / f"fp8-{stage}-{int(entry['started'])}.json"
        target.write_text(json.dumps(result, indent=2))
        entry["result_file"] = str(target)
        if result["returncode"]:
            raise RuntimeError(f"FP8 task failed; evidence: {target}")
    except Exception as error:
        entry["error"] = str(error)
        raise
    finally:
        entry["finished"] = time.time()
        ledger_path.write_text(json.dumps(ledger, indent=2))
