"""Bounded single-H200 calls; image preparation and custom compilation on CPU."""

import hashlib
import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if modal.is_local() else Path("/workspace")
ART = ROOT / "artifacts/ffn-h200"
BUILD = os.environ.get("FFN_BUILD", "quant-pair-specialized-v2")
PREVIOUS_BUILD = os.environ.get("FFN_PREVIOUS_BUILD", "scale-tma-dg-v1")
SANITIZER = "/tools/compute-sanitizer/compute-sanitizer"
DG_COMMIT = "5081f8513af57e61696de4f4f04b0e707ffb503e"
if modal.is_local():
    for build_name, library in [
        (BUILD, "libffn.so"),
        ("cutlass-v1", "libcutlass_baseline.so"),
        (PREVIOUS_BUILD, "libffn.so"),
    ]:
        build_dir = ART / "builds" / build_name
        metadata = json.loads((build_dir / "build.json").read_text())
        if metadata["returncode"] or not (build_dir / library).is_file():
            raise RuntimeError(f"Build is not ready: {build_dir}")
        if (
            metadata["sha256"][library]
            != hashlib.sha256((build_dir / library).read_bytes()).hexdigest()
        ):
            raise RuntimeError(f"Build hash mismatch: {build_dir}")
app = modal.App("minisgl-ffn-h200")
cache = modal.Volume.from_name("minisgl-ffn-h200-jit", create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential")
    .pip_install("torch==2.14.0")
    .apt_install("git")
    .pip_install(
        "numpy==2.3.4", "ninja==1.11.1.4", "wheel==0.45.1", "packaging==25.0", "einops==0.8.1"
    )
    .run_commands(
        "git clone --filter=blob:none https://github.com/deepseek-ai/DeepGEMM.git /opt/DeepGEMM",
        f"git -C /opt/DeepGEMM checkout {DG_COMMIT}",
        "git -C /opt/DeepGEMM submodule update --init --recursive --depth 1",
    )
    .apt_install("libdw-dev")
    .run_commands(
        "cd /opt/DeepGEMM && CXX=g++ CC=gcc DG_FORCE_BUILD=1 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps .",
    )
    .apt_install("cuda-nsight-systems-13-0")
    .env(
        {
            "PYTHONPATH": "/packages:/experiment",
            "CUDA_HOME": "/usr/local/cuda",
            "DG_JIT_CACHE_DIR": "/cache/deepgemm",
            "DG_JIT_PRINT_COMPILER_COMMAND": "1",
            "FFN_LIBRARY": f"/builds/{BUILD}/libffn.so",
            "FFN_PREVIOUS_LIBRARY": f"/builds/{PREVIOUS_BUILD}/libffn.so",
            "CUTLASS_LIBRARY": "/builds/cutlass-v1/libcutlass_baseline.so",
        }
    )
)
if modal.is_local():
    image = (
        image.add_local_dir(HERE, "/experiment", ignore=["__pycache__", "licenses"])
        .add_local_dir(
            Path("/usr/local/cuda/compute-sanitizer").resolve(),
            "/tools/compute-sanitizer", ignore=["docs", "include", "x86"]
        )
        .add_local_dir(ART / "builds" / BUILD, f"/builds/{BUILD}", ignore=["*.txt", "*.cu", "*.h"])
        .add_local_dir(
            ART / "builds/cutlass-v1", "/builds/cutlass-v1", ignore=["*.txt", "*.cu", "*.h"]
        )
    )
    if BUILD != PREVIOUS_BUILD:
        image = image.add_local_dir(
            ART / "builds" / PREVIOUS_BUILD,
            f"/builds/{PREVIOUS_BUILD}",
            ignore=["*.txt", "*.cu", "*.h"],
        )


@app.function(
    image=image, cpu=1, memory=2048, timeout=90, retries=0, max_containers=1, scaledown_window=2
)
def preflight():
    import importlib.util
    import shutil
    import subprocess

    import torch

    dg_path = Path(next(iter(importlib.util.find_spec("deep_gemm").submodule_search_locations)))
    return {
        "gpu": torch.cuda.is_available(),
        "tools": {"nsys": shutil.which("nsys"), "ncu": shutil.which("ncu"),
                  "compute-sanitizer": SANITIZER if Path(SANITIZER).is_file() else None},
        "ncu_version": subprocess.check_output(["/usr/local/cuda/bin/ncu", "--version"], text=True),
        "ncu_sets": subprocess.check_output(["/usr/local/cuda/bin/ncu", "--list-sets"], text=True),
        "ffn_source_sha256": hashlib.sha256(Path("/experiment/ffn.cu").read_bytes()).hexdigest(),
        "sanitizer_versions": {
            "selected": subprocess.check_output([SANITIZER, "--version"], text=True),
            "image_original": subprocess.check_output(
                ["/usr/local/cuda/bin/compute-sanitizer", "--version"], text=True),
        },
        "sanitizer_binary_sha256": hashlib.sha256(Path(SANITIZER).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "deepgemm_commit": DG_COMMIT,
        "deepgemm_binary_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dg_path.glob("*.so")
        },
        "remote_nvcc": subprocess.check_output(
            ["/usr/local/cuda/bin/nvcc", "--version"], text=True
        ),
        "deepgemm_import": "GPU driver required; deferred to GPU baseline warmup",
        "sha256": {
            k: hashlib.sha256(Path(os.environ[k]).read_bytes()).hexdigest()
            for k in ("FFN_LIBRARY", "CUTLASS_LIBRARY", "FFN_PREVIOUS_LIBRARY")
        },
    }


def _run_gpu(mode: str, deepgemm: bool, tool: str, max_seconds: int):
    import subprocess

    started = time.monotonic()
    cmd = ["python", "/experiment/bench.py", "--mode", mode]
    if mode in ("sanitize", "ncu", "trace", "silu", "compare"):
        cmd = ["python", "/experiment/profile.py", "--mode", mode]
    elif mode == "bottleneck":
        cmd = ["python", "/experiment/profile_bottleneck.py"]
    elif mode == "full":
        cmd = ["python", "/experiment/profile_full.py"]
    if deepgemm:
        cmd.append("--deepgemm")
    if tool == "ncu-full":
        cmd = [
            "/usr/local/cuda/bin/ncu",
            "--set", "full",
            "--clock-control", "none",
            "--target-processes", "all",
            "--profile-from-start", "off",
            "--nvtx",
            "--kernel-name", "regex:(fused_ffn|sm90_fp8_gemm_1d2d_impl)",
            "--launch-count", "2",
            "--import-source", "yes",
            "--source-folders", "/experiment",
            "--csv",
            "--log-file", "/tmp/ncu.csv",
            "--force-overwrite",
            "-o", "/tmp/profile",
        ] + cmd
    elif tool in ("ncu-detail", "ncu-silu", "ncu-compare"):
        cmd = [
            "/usr/local/cuda/bin/ncu",
            "--clock-control",
            "none",
            "--target-processes",
            "all",
            "--profile-from-start",
            "off",
            "--nvtx",
            "--launch-count",
            # Current variants 2/3 each add a scale-transpose kernel before fused_ffn.
            {"ncu-detail": "10", "ncu-silu": "4", "ncu-compare": "2"}[tool],
            "--section",
            "SpeedOfLight",
            "--section",
            "ComputeWorkloadAnalysis",
            "--section",
            "MemoryWorkloadAnalysis",
            "--section",
            "LaunchStats",
            "--section",
            "Occupancy",
            "--section",
            "SchedulerStats",
            "--section",
            "WarpStateStats",
            "--section",
            "SourceCounters",
            "--metrics",
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
            "--csv",
            "--log-file",
            "/tmp/ncu.csv",
            "--force-overwrite",
            "-o",
            "/tmp/profile",
        ] + (["--kernel-name", "regex:fused_ffn"] if tool == "ncu-compare" else []) + cmd
    elif tool == "ncu":
        cmd = [
            "/usr/local/cuda/bin/ncu",
            "--clock-control",
            "none",
            "--target-processes",
            "all",
            "--kernel-name",
            "regex:fused_ffn.*",
            "--launch-skip",
            "3",
            "--launch-count",
            "3",
            "--metrics",
            "gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_no_instruction_per_warp_active.pct,smsp__inst_executed_pipe_xu.sum.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active",
            "--csv",
            "--log-file",
            "/tmp/ncu.csv",
            "--force-overwrite",
            "-o",
            "/tmp/profile",
        ] + cmd
    elif tool == "nsys":
        cmd = [
            "nsys",
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--force-overwrite=true",
            "-o",
            "/tmp/profile",
        ] + cmd
    elif tool not in ("none", "checks"):
        cmd = [
            SANITIZER,
            "--tool",
            tool,
            "--error-exitcode",
            "97",
            "--kernel-name",
            "kns=fused_ffn",
            "--kernel-name",
            "kns=transpose_x_scales",
        ] + cmd
    commands = [(tool, cmd)]
    if tool == "checks":
        commands = [("validation", ["python", "/experiment/bench.py", "--mode", "smoke",
                                    "--output", "/tmp/profile.validation.json"])] + [
            (
                name,
                [
                    SANITIZER,
                    "--tool",
                    name,
                    "--error-exitcode",
                    "97",
                    "--kernel-name",
                    "kns=fused_ffn",
                    "--kernel-name",
                    "kns=transpose_x_scales",
                ]
                + cmd,
            )
            for name in ("memcheck", "racecheck", "synccheck")
        ]
    code, log, checked = 0, "", []
    for name, command in commands:
        try:
            p = subprocess.run(
                command,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=max(1, max_seconds - (time.monotonic() - started)),
            )
            code, output = p.returncode, p.stdout
        except subprocess.TimeoutExpired as e:
            code, output = 124, e.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
        except OSError as e:
            code, output = 127, str(e)
        log += f"TOOL {name}\n{output}\n"
        checked.append({"tool": name, "returncode": code})
        if code:
            break
    print(log, flush=True)
    payload = (
        json.loads(Path("/tmp/result.json").read_text())
        if Path("/tmp/result.json").exists()
        else {}
    )
    cache.commit()
    files = {p.name: p.read_bytes() for p in Path("/tmp").glob("profile.*") if p.is_file()}
    if Path("/tmp/ncu.csv").exists():
        files["ncu.csv"] = Path("/tmp/ncu.csv").read_bytes()
    return {
        "returncode": code,
        "seconds": time.monotonic() - started,
        "command": cmd,
        "log": log,
        "result": payload,
        "checked": checked,
        "files": files,
    }


@app.function(
    image=image, gpu="H200", cpu=2, memory=8192, timeout=180, retries=0,
    max_containers=1, scaledown_window=2, volumes={"/cache": cache},
)
def run_gpu(mode: str, deepgemm: bool = False, tool: str = "none"):
    return _run_gpu(mode, deepgemm, tool, 150)


@app.function(
    image=image, gpu="H200", cpu=2, memory=8192, timeout=330, retries=0,
    max_containers=1, scaledown_window=2, volumes={"/cache": cache},
)
def run_gpu_full(mode: str, deepgemm: bool = False, tool: str = "ncu-full"):
    return _run_gpu(mode, deepgemm, tool, 300)


@app.local_entrypoint()
def main(
    action: str = "prepare",
    label: str = "smoke-v1",
    mode: str = "smoke",
    deepgemm: bool = False,
    tool: str = "none",
):
    if (mode == "full") != (tool == "ncu-full"):
        raise ValueError("full mode requires ncu-full and vice versa")
    out = ART / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    check = preflight.remote()
    print("CPU PREFLIGHT", check)
    if check["gpu"]:
        raise RuntimeError("CPU preflight sees GPU")
    required_tool = (
        "compute-sanitizer" if tool in ("checks", "memcheck", "racecheck", "synccheck") else tool
    )
    if tool in ("ncu-detail", "ncu-silu", "ncu-compare", "ncu-full"):
        required_tool = "ncu"
    if required_tool != "none" and not check["tools"].get(required_tool):
        raise RuntimeError(f"Missing tool in CPU image: {required_tool}")
    if tool == "ncu-full":
        build_metadata = json.loads((ART / "builds" / BUILD / "build.json").read_text())
        if check["ffn_source_sha256"] != build_metadata["sha256"]["ffn.cu"]:
            raise RuntimeError("Uploaded FFN source does not match the binary build")
        if not any(line.split() and line.split()[0] == "full" for line in check["ncu_sets"].splitlines()):
            raise RuntimeError("NCU full set is unavailable in the CPU image")
    for key, path in [
        ("FFN_LIBRARY", ART / "builds" / BUILD / "libffn.so"),
        ("CUTLASS_LIBRARY", ART / "builds/cutlass-v1/libcutlass_baseline.so"),
    ]:
        if check["sha256"][key] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError("Binary mismatch")
    if action == "prepare":
        (out / "cpu-preflight.json").write_text(json.dumps(check, indent=2) + "\n")
        return
    import re

    if not re.fullmatch(r"[a-z0-9_-]+", label):
        raise ValueError("Invalid label")
    if (out / (label + ".json")).exists():
        raise RuntimeError("Refuse to overwrite run")
    ncu_report = out / (label + ".ncu-rep")
    if tool.startswith("ncu") and (ncu_report.exists() or ncu_report.is_symlink()):
        raise RuntimeError(f"Refuse to overwrite NCU report: {ncu_report}")
    ledger_path = ART / "budget-ledger.json"
    ledger = (
        json.loads(ledger_path.read_text())
        if ledger_path.exists()
        else {
            "ceiling_usd": 3.0,
            "reserve_per_call_usd": 0.30,
            "calls": [],
            "scope": "FFN only; separate from KDA",
        }
    )
    # 180 s GPU limit + 30 s startup/tail at GPU+2 CPU+8 GiB rates < $0.28.
    # Finished calls release unused runtime reservation; keep 30 s setup/tail + CPU margin.
    for call in ledger["calls"]:
        if "settled_held_usd" in call:
            call["held_usd"] = call["settled_held_usd"]
        elif "seconds" in call:
            rate = call.get("gpu_cpu_mem_rate_per_second_usd", 0.00130496)
            call["held_usd"] = min(call["reserved_usd"], (call["seconds"] + 30) * rate + 0.01)
    held = sum(c.get("held_usd", c["reserved_usd"]) for c in ledger["calls"])
    # Full collection allows 330 s GPU time plus 30 s setup/tail and CPU margin.
    reservation = 0.50 if tool == "ncu-full" else ledger["reserve_per_call_usd"]
    if held + reservation > ledger["ceiling_usd"]:
        raise RuntimeError("GPU reservation budget exhausted")
    row = {
        "label": label,
        "app_id": app.app_id,
        "mode": mode,
        "tool": tool,
        "build": BUILD,
        "previous_build": PREVIOUS_BUILD,
        "reserved_usd": reservation,
        "preflight": check,
    }
    import shutil

    snapshot = out / (label + "-harness")
    snapshot.mkdir(exist_ok=False)
    for source in HERE.glob("*.py"):
        shutil.copy2(source, snapshot / source.name)
    row["harness_sha256"] = {
        source.name: hashlib.sha256(source.read_bytes()).hexdigest()
        for source in snapshot.glob("*.py")
    }
    ledger["calls"].append(row)
    ledger["all_apps_stopped"] = False
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    result = (run_gpu_full if tool == "ncu-full" else run_gpu).remote(mode, deepgemm, tool)
    for name, content in result.pop("files", {}).items():
        destination = ncu_report if name == "profile.ncu-rep" else out / (label + "-" + name)
        destination.write_bytes(content)
        if name == "profile.ncu-rep":
            result["ncu_report"] = str(destination.relative_to(ROOT))
            print("NCU REPORT", destination)
    (out / (label + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    (out / (label + ".log")).write_text(result["log"])
    row.update(seconds=result["seconds"], returncode=result["returncode"])
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    print("RESULT", result["returncode"], result["seconds"])
    if result["returncode"]:
        raise RuntimeError("GPU call failed; see preserved log")
