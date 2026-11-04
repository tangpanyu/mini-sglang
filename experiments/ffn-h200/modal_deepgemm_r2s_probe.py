"""Isolated CPU build and bounded, serial H200 probes using the existing image."""
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import modal
import modal_run as base

BUILD = "deepgemm-r2s-probe-v1"
BUILD_DIR = base.ART / "builds" / BUILD


@base.app.function(image=base.image, cpu=4, memory=8192, timeout=260,
                   retries=0, max_containers=1, scaledown_window=2)
def build_cpu():
    out = Path("/tmp/probe-build")
    out.mkdir()
    subprocess.run(["python", "/experiment/build_deepgemm_r2s_probe.py", "--source", "/opt/DeepGEMM",
                    "--out", str(out)], check=True, timeout=10)
    shutil.copy2("/experiment/deepgemm_r2s_probe.cu", out)
    include = Path("/opt/DeepGEMM/third-party/cutlass/include")
    if not (include / "cutlass/cutlass.h").exists():
        include = next(Path("/opt/DeepGEMM").glob("**/include/cutlass/cutlass.h")).parents[1]
    command = ["/usr/local/cuda/bin/nvcc", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", "-O3", "-lineinfo",
               "--expt-relaxed-constexpr", "--extended-lambda", "-Xcompiler=-fPIC", "-shared",
               "-Xptxas=-v", "-I/opt/DeepGEMM/deep_gemm/include", "-I"+str(include),
               "-L/usr/local/cuda/lib64/stubs", "-lcuda", str(out/"deepgemm_r2s_probe.cu"),
               "-o", str(out/"libprobe.so")]
    p = subprocess.run(command, capture_output=True, text=True, timeout=220)
    (out/"build.log").write_text(p.stdout+p.stderr)
    meta = {"command": command, "returncode": p.returncode,
            "nvcc": subprocess.check_output(["/usr/local/cuda/bin/nvcc", "--version"], text=True)}
    if p.returncode == 0:
        with (out/"probe.sass").open("w") as f:
            subprocess.run(["/usr/local/cuda/bin/cuobjdump", "--dump-sass", str(out/"libprobe.so")],
                           stdout=f, check=True, timeout=20)
    meta["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    (out/"build.json").write_text(json.dumps(meta, indent=2)+"\n")
    print((out/"build.log").read_text()[-5000:], flush=True)
    return {p.name: gzip.compress(p.read_bytes()) for p in out.iterdir()}


image = base.image
if modal.is_local() and (BUILD_DIR/"libprobe.so").exists():
    image = image.add_local_dir(BUILD_DIR, "/probe", ignore=["probe.sass", "*.log"])


@base.app.function(image=image, gpu="H200", cpu=2, memory=8192, timeout=300,
                   retries=0, max_containers=1, scaledown_window=2, volumes={"/cache": base.cache})
def run_scale_probe_gpu(mode, label):
    start = time.monotonic()
    driver = ["python", "-u", "/experiment/bench_deepgemm_r2s_probe.py", "--mode"]
    sanitizer = [base.SANITIZER, "--tool", "memcheck", "--error-exitcode", "97"]
    profiler = ["/usr/local/cuda/bin/ncu", "--set", "full", "--clock-control", "none",
               "--profile-from-start", "off", "--import-source", "yes", "--source-folders", "/probe",
               "--force-overwrite", "-o", "/tmp/probe-profile"]
    commands = {"bench": [driver+["bench"]], "sanity": [sanitizer+driver+["sanity"]],
                "profile": [profiler+driver+["profile"]],
                "verify": [sanitizer+driver+["sanity"], profiler+driver+["profile"]]}[mode]
    log, rc = "", 0
    for cmd in commands:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=max(1,265-(time.monotonic()-start)))
            rc = p.returncode
            log += p.stdout+p.stderr
        except subprocess.TimeoutExpired as exc:
            rc, log = 124, log+str(exc)
        if rc: break
    print(log[-6500:], flush=True)
    files = {p.name: gzip.compress(p.read_bytes()) for p in Path("/tmp").glob("probe-*") if p.is_file()}
    result = {"seconds": time.monotonic()-start, "returncode": rc, "commands": commands, "log": log}
    recover = Path("/cache/deepgemm-r2s-probe")/label
    recover.mkdir(parents=True, exist_ok=True)
    (recover/"result.json").write_text(json.dumps(result, indent=2))
    for name, data in files.items(): (recover/name).write_bytes(gzip.decompress(data))
    base.cache.commit()
    return dict(result, files=files)


@base.app.local_entrypoint()
def probe_main(mode: str = "build", label: str = ""):
    if mode == "build":
        BUILD_DIR.mkdir(parents=True, exist_ok=False)
        ledger_path = base.ART / "budget-ledger.json"
        ledger = json.loads(ledger_path.read_text())
        held = sum(c.get("settled_held_usd", c.get("held_usd", c["reserved_usd"])) for c in ledger["calls"])
        assert held + .03 <= ledger["ceiling_usd"] <= 28
        ledger["calls"].append({"label": BUILD+"-cpu-build", "mode": "cpu-build",
                               "app_id": base.app.app_id, "reserved_usd": .03, "held_usd": .03})
        ledger_path.write_text(json.dumps(ledger, indent=2)+"\n")
        for name, data in build_cpu.remote().items(): (BUILD_DIR/name).write_bytes(gzip.decompress(data))
        if json.loads((BUILD_DIR/"build.json").read_text())["returncode"]:
            raise RuntimeError("CPU compilation failed; build log saved")
        return
    assert mode in ("bench", "sanity", "profile", "verify") and re.fullmatch("[a-z0-9-]+", label)
    assert (BUILD_DIR/"libprobe.so").exists()
    out = base.ART/"evidence"/label
    out.mkdir(exist_ok=False)
    for name in ("deepgemm_r2s_probe.cu", "build_deepgemm_r2s_probe.py", "bench_deepgemm_r2s_probe.py",
                 "modal_deepgemm_r2s_probe.py", "summarize_deepgemm_r2s_probe.py"):
        shutil.copy2(base.HERE/name, out/name)
    ledger_path = base.ART/"budget-ledger.json"
    ledger = json.loads(ledger_path.read_text())
    held = sum(c.get("settled_held_usd", c.get("held_usd", c["reserved_usd"])) for c in ledger["calls"])
    assert held+.50 <= ledger["ceiling_usd"] <= 28
    row = {"label": label, "app_id": base.app.app_id, "mode": mode, "build": BUILD,
           "reserved_usd": .50, "library_sha256": hashlib.sha256((BUILD_DIR/"libprobe.so").read_bytes()).hexdigest()}
    ledger["calls"].append(row); ledger["all_apps_stopped"] = False
    ledger_path.write_text(json.dumps(ledger, indent=2)+"\n")
    call = run_scale_probe_gpu.spawn(mode, label)
    (out/"call.json").write_text(json.dumps({"call_id": call.object_id, "app_id": base.app.app_id}))
    result = call.get(timeout=330)
    for name, data in result.pop("files").items():
        target = label + ".ncu-rep" if name == "probe-profile.ncu-rep" else name
        (out/target).write_bytes(gzip.decompress(data))
    (out/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    (out/"run.log").write_text(result["log"])
    row.update(seconds=result["seconds"], returncode=result["returncode"],
               held_usd=min(.50, (result["seconds"]+30)*.001305166666666667+.01))
    ledger_path.write_text(json.dumps(ledger, indent=2)+"\n")
    print("RESULT", result["returncode"], "seconds", result["seconds"], "held", row["held_usd"])
    if result["returncode"]: raise RuntimeError("Probe failed; evidence preserved")
