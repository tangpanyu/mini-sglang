"""Serial, budgeted H200 validation/benchmark/profile of FFN ablations.

Uses the same pinned image and binary mounts as modal_run.py. Each invocation
does one bounded GPU call, records its reservation, and preserves its output.
"""
import datetime
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import modal
import modal_run as base

BUILD = base.BUILD
BASELINE = "quant-pair-specialized-v2"
if modal.is_local():
    if BUILD not in ("ffn-component-ablation-v2", "ffn-scale-pipeline-ablation-v1", "ffn-scale-pipeline-ablation-v2", "ffn-scale-pipeline-ablation-v3", "ffn-scale-pipeline-ablation-v4") or base.PREVIOUS_BUILD != BASELINE:
        raise RuntimeError("Set FFN_BUILD and FFN_PREVIOUS_BUILD to the diagnostic and baseline builds")
    image = base.image.add_local_file(base.ART / "builds" / BUILD / "ffn_ablation.cu",
                                      "/ablation-source/ffn_ablation.cu")
else:
    image = base.image


@base.app.function(image=image, cpu=1, memory=2048, timeout=90,
                   retries=0, max_containers=1, scaledown_window=2)
def check_image():
    import torch

    paths = {"source": "/ablation-source/ffn_ablation.cu", "driver": "/experiment/bench_ablation.py",
             "deepgemm_driver": "/experiment/bench_deepgemm_gemm.py",
             "pipeline_driver": "/experiment/bench_scale_pipeline.py",
             "ncu_summary": "/experiment/remote_ncu_summary.py",
             "library": os.environ["FFN_LIBRARY"], "baseline": os.environ["FFN_PREVIOUS_LIBRARY"]}
    return {"sha256": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in paths.items()},
            "gpu_visible": torch.cuda.is_available(),
            "ncu_exists": Path("/usr/local/cuda/bin/ncu").is_file(),
            "sanitizer_exists": Path(base.SANITIZER).is_file()}


@base.app.function(image=image, gpu="H200", cpu=2, memory=8192,
                   timeout=330, retries=0, max_containers=1, scaledown_window=2,
                   volumes={"/cache": base.cache})
def execute(mode, variants, label):
    import torch

    start = time.monotonic()
    os.environ["FFN_BASELINE_LIBRARY"] = os.environ["FFN_PREVIOUS_LIBRARY"]
    driver = ["python", "-u", "/experiment/bench_ablation.py"]
    if mode == "validate":
        commands = [("validation", driver + ["--mode", "validate"])]
    elif mode == "bench":
        options = ["--shapes", variants, "--rounds", "7"] if variants else []
        commands = [("benchmark", driver + ["--mode", "bench"] + options)]
    elif mode == "deepgemm-bench":
        commands = [("deepgemm_benchmark", ["python", "-u", "/experiment/bench_deepgemm_gemm.py"])]
    elif mode == "deepgemm-profile":
        commands = [("ncu_full", [
            "/usr/local/cuda/bin/ncu", "--set", "full", "--clock-control", "none",
            "--target-processes", "all", "--profile-from-start", "off", "--nvtx",
            "--import-source", "yes", "--source-folders", "/ablation-source,/opt/DeepGEMM,/cache/deepgemm",
            "--csv", "--log-file", "/tmp/ncu.csv", "--force-overwrite", "-o", "/tmp/profile",
            "python", "-u", "/experiment/bench_deepgemm_gemm.py", "--mode", "profile",
        ])]
    elif mode == "sanitize":
        commands = [(name, [base.SANITIZER, "--tool", name, "--error-exitcode", "97",
                            "--kernel-name", "kns=fused_ffn", "--kernel-name", "kns=transpose_x_scales"]
                     + driver + ["--mode", "sanity"]) for name in ("memcheck", "racecheck", "synccheck")]
    elif mode in ("pipeline-validate", "pipeline-bench"):
        options = ["--shapes", variants, "--rounds", "9"] if mode == "pipeline-bench" and variants else []
        commands = [(mode, ["python", "-u", "/experiment/bench_scale_pipeline.py",
                            "--mode", mode.removeprefix("pipeline-")] + options)]
    elif mode == "pipeline-sanitize":
        commands = [(name, [base.SANITIZER, "--tool", name, "--error-exitcode", "97",
                            "--kernel-name", "kns=fused_ffn", "--kernel-name", "kns=transpose_x_scales",
                            "python", "-u", "/experiment/bench_scale_pipeline.py", "--mode", "validate"])
                    for name in ("memcheck", "racecheck", "synccheck")]
    elif mode in ("profile", "pipeline-profile"):
        if mode == "pipeline-profile" and not variants:
            variants = "16,19,20"
        assert re.fullmatch(r"[0-9,]+", variants)
        count = len(variants.split(","))
        cmd = ["/usr/local/cuda/bin/ncu", "--set", "full", "--clock-control", "none",
               "--target-processes", "all", "--profile-from-start", "off", "--nvtx",
               "--kernel-name", "regex:fused_ffn", "--launch-count", str(count),
               "--import-source", "yes", "--source-folders", "/ablation-source",
               "--csv", "--log-file", "/tmp/ncu.csv", "--force-overwrite", "-o", "/tmp/profile"]
        profiled = (["python", "-u", "/experiment/bench_scale_pipeline.py", "--mode", "profile", "--variants", variants]
                    if mode == "pipeline-profile" else driver + ["--mode", "profile", "--variants", variants])
        commands = [("ncu_full", cmd + profiled)]
    else:
        raise ValueError(mode)
    checked, logs = [], []
    for name, command in commands:
        try:
            proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=max(1, 295 - (time.monotonic() - start)))
            code, output = proc.returncode, proc.stdout
        except subprocess.TimeoutExpired as exc:
            code, output = 124, exc.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
        logs.append("TOOL " + name + "\n" + output)
        checked.append({"tool": name, "returncode": code, "command": command})
        print("TOOL", name, "RETURN", code, flush=True)
        print(output[-8000:], flush=True)
        if code:
            break
    if mode == "deepgemm-profile" and checked[-1]["returncode"] == 0:
        # Preserve the pinned implementation and its license for local reading.
        subprocess.run([
            "git", "-C", "/opt/DeepGEMM", "archive", "--format=tar",
            "--output=/tmp/profile.deepgemm-sources.tar", base.DG_COMMIT,
            "csrc", "deep_gemm/include", "deep_gemm/__init__.py", "LICENSE",
        ], check=True, timeout=10)
    if mode in ("profile", "pipeline-profile", "deepgemm-profile") and checked[-1]["returncode"] == 0:
        try:
            command = ["python", "/experiment/remote_ncu_summary.py", "/tmp/profile.ncu-rep", "/tmp/profile.ncu-summary.json"]
            proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  timeout=max(1, 310 - (time.monotonic() - start)))
            checked.append({"tool": "ncu_summary", "returncode": proc.returncode, "command": command})
            logs.append("TOOL ncu_summary\n" + proc.stdout)
            print("TOOL ncu_summary RETURN", proc.returncode, proc.stdout[-4000:], flush=True)
        except subprocess.TimeoutExpired as exc:
            checked.append({"tool": "ncu_summary", "returncode": 124, "command": command})
            logs.append("TOOL ncu_summary timeout: " + str(exc))
    files = {}
    volume_path = None
    report_sha256 = None
    for path in list(Path("/tmp").glob("profile.*")) + [Path("/tmp/ncu.csv")]:
        if path.is_file():
            if path.name == "profile.ncu-rep":
                report_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
                volume_path = "ffn-ablation-reports/" + label + ".ncu-rep"
                dest = Path("/cache") / volume_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
                base.cache.commit()
                print("NCU REPORT COMMITTED", volume_path, flush=True)
            else:
                files[path.name] = gzip.compress(path.read_bytes(), compresslevel=3)
    return {"checked": checked, "returncode": checked[-1]["returncode"],
            "seconds": time.monotonic() - start, "log": "\n".join(logs),
            "device": str(torch.cuda.get_device_properties()), "ncu_volume_path": volume_path,
            "ncu_sha256": report_sha256, "files_gz": files}


@base.app.local_entrypoint()
def ablation_main(mode: str = "prepare", label: str = "", variants: str = ""):
    out = base.ART / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    check = check_image.remote()
    metadata = json.loads((base.ART / "builds" / BUILD / "build.json").read_text())
    expected = {
        "source": metadata["sha256"]["ffn_ablation.cu"],
        "driver": hashlib.sha256((base.HERE / "bench_ablation.py").read_bytes()).hexdigest(),
        "deepgemm_driver": hashlib.sha256((base.HERE / "bench_deepgemm_gemm.py").read_bytes()).hexdigest(),
        "pipeline_driver": hashlib.sha256((base.HERE / "bench_scale_pipeline.py").read_bytes()).hexdigest(),
        "ncu_summary": hashlib.sha256((base.HERE / "remote_ncu_summary.py").read_bytes()).hexdigest(),
        "library": metadata["sha256"]["libffn.so"],
        "baseline": hashlib.sha256((base.ART / "builds" / BASELINE / "libffn.so").read_bytes()).hexdigest(),
    }
    if check["gpu_visible"] or check["sha256"] != expected or not check["ncu_exists"] or not check["sanitizer_exists"]:
        raise RuntimeError(f"CPU preflight mismatch: {check}")
    print("CPU PREFLIGHT PASS", check, flush=True)
    if mode == "prepare":
        return
    if mode not in ("validate", "bench", "deepgemm-bench", "deepgemm-profile", "sanitize", "profile", "pipeline-validate", "pipeline-bench",
                    "pipeline-sanitize", "pipeline-profile") or not re.fullmatch(r"[a-z0-9_-]+", label):
        raise ValueError("mode or label")
    if any((out / (label + suffix)).exists() for suffix in (".json", ".log", ".ncu-rep")):
        raise RuntimeError("Refuse to overwrite existing evidence")
    ledger_path = base.ART / "budget-ledger.json"
    ledger = json.loads(ledger_path.read_text())
    held = sum(c.get("settled_held_usd", c.get("held_usd", c["reserved_usd"])) for c in ledger["calls"])
    # Prior FFN ceiling was self-imposed; this new user-requested matrix remains
    # under the session's $30 budget, including the $2 reserve.
    if ledger["ceiling_usd"] < 8.0:
        ledger.setdefault("ceiling_history", []).append({
            "at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "previous_ceiling_usd": ledger["ceiling_usd"], "new_ceiling_usd": 8.0,
            "estimated_held_before_usd": held,
            "reason": "User requested the complete FFN component ablation matrix; previous FFN ceiling was self-imposed. Preserve the $2 session reserve."})
        ledger["ceiling_usd"] = 8.0
    reservation = 0.50
    if held + reservation > ledger["ceiling_usd"] or ledger["ceiling_usd"] > 28:
        raise RuntimeError("GPU reservation budget exhausted")
    snapshot = out / (label + "-harness")
    snapshot.mkdir(exist_ok=False)
    for name in ("bench_ablation.py", "bench_deepgemm_gemm.py", "bench_scale_pipeline.py", "remote_ncu_summary.py", "modal_ablation.py", "bench.py", "modal_run.py"):
        shutil.copy2(base.HERE / name, snapshot / name)
    shutil.copy2(base.ART / "builds" / BUILD / "ffn_ablation.cu", snapshot / "ffn_ablation.cu")
    row = {"label": label, "app_id": base.app.app_id, "mode": mode, "variants": variants,
           "build": BUILD, "previous_build": BASELINE, "reserved_usd": reservation,
           "gpu_cpu_mem_rate_per_second_usd": 0.0013051666666666667, "preflight": check}
    ledger["calls"].append(row)
    ledger["all_apps_stopped"] = False
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    result = execute.remote(mode, variants, label)
    for name, compressed in result.pop("files_gz").items():
        destination = out / (label + ".ncu-rep" if name == "profile.ncu-rep" else label + "-" + name)
        destination.write_bytes(gzip.decompress(compressed))
        if name == "profile.ncu-rep":
            result["ncu_report"] = str(destination.relative_to(base.ROOT))
    (out / (label + ".log")).write_text(result["log"])
    row.update(seconds=result["seconds"], returncode=result["returncode"])
    row["held_usd"] = min(reservation, (result["seconds"] + 30) * row["gpu_cpu_mem_rate_per_second_usd"] + 0.01)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    (out / (label + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    if result.get("ncu_volume_path"):
        destination = out / (label + ".ncu-rep")
        try:
            cmd = ["modal", "volume", "get", "minisgl-ffn-h200-jit", result["ncu_volume_path"], str(destination)]
            downloaded = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=70)
            result["download"] = {"returncode": downloaded.returncode, "output": downloaded.stdout}
        except subprocess.TimeoutExpired:
            result["download"] = {"returncode": 124, "output": "volume download timed out"}
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == result["ncu_sha256"]:
            result["ncu_report"] = str(destination.relative_to(base.ROOT))
            result["download"]["sha256_verified"] = True
        else:
            if destination.exists():
                destination.rename(destination.with_suffix(".partial.ncu-rep"))
            print("NCU REPORT remains on volume", result["ncu_volume_path"], flush=True)
        (out / (label + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print("RESULT", result["returncode"], result["seconds"], "held", row["held_usd"], flush=True)
    if result["returncode"]:
        raise RuntimeError("GPU command failed; evidence preserved")
