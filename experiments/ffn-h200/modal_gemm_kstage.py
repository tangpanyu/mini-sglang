"""Serial, bounded H200 K-stage experiment with persisted reports and budget."""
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

BUILD = os.environ.get("GEMM_KSTAGE_PACKAGE", "ffn-gemm-k128-k256-tma-interleaved-v3")
PACKAGE = base.ART/"builds"/BUILD
OLD = base.ART/"builds/ffn-v10-early-barrier-query-stage5-interleaved-v1"
image = base.image
if modal.is_local():
    manifest = json.loads((PACKAGE/"patch.json").read_text())
    assert hashlib.sha256((PACKAGE/"libgemm_kstage.so").read_bytes()).hexdigest() == manifest["result_sha256"]
    assert hashlib.sha256((PACKAGE/"libgemm_kstage_original.so").read_bytes()).hexdigest() == manifest["source_sha256"]
    for name, digest in manifest.get("libraries", {}).items():
        assert hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest() == digest
    old_manifest = json.loads((OLD/"patch.json").read_text())
    assert hashlib.sha256((OLD/"libffn_interleaved.so").read_bytes()).hexdigest() == old_manifest["result_sha256"]
    image = image.add_local_dir(PACKAGE, "/kstage-build", ignore=["*.sass", "*.txt"])
    image = image.add_local_file(OLD/"libffn_interleaved.so", "/kstage-build/libffn_m128s5.so")
    image = image.add_local_dir(PACKAGE, manifest["source_compile_path"], ignore=["*.so", "*.sass", "*.txt"])
    image = image.add_local_dir(OLD, str(Path(old_manifest["source"]).parent), ignore=["*.so", "*.sass", "*.txt"])


@base.app.function(image=image, gpu="H200", cpu=2, memory=8192, timeout=210,
                   retries=0, max_containers=1, scaledown_window=2,
                   volumes={"/cache": base.cache})
def run_gemm_kstage_gpu(label, suite):
    start = time.monotonic()
    out = Path("/cache/gemm-kstage")/label
    out.mkdir(parents=True, exist_ok=False)
    # Preserve compiler signature for cache lookup, but reject an actual JIT.
    compiler = Path("/tmp/kstage-cache-only-nvcc")
    compiler.write_text('#!/bin/sh\nif [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then\n  exec /usr/local/cuda/bin/nvcc --version\nfi\necho "GPU JIT compilation disabled for this experiment" >&2\nexit 97\n')
    compiler.chmod(0o755)
    env = dict(os.environ, DG_JIT_NVCC_COMPILER=str(compiler), DG_JIT_USE_NVRTC="0")
    driver = ["python", "-u", "/experiment/bench_gemm_kstage.py", "--out", str(out), "--suite", suite, "--mode"]
    report = "ffn-gemm-k128s5-k128s6-k256s3-tma-vs-v10-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    if suite == "output-overlap":
        report = "ffn-gemm-k256-output-producer-vs-consumer-single-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    elif suite == "half-output":
        report = "ffn-gemm-k256-half-output-s2-s3-vs-alias-s3-full-output-s2-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    elif suite == "wg-output":
        report = "ffn-gemm-k256s3-wg-mbarrier-uniform-vs-half-output-vs-alias-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    elif suite == "wg-scales":
        report = "ffn-gemm-k256s3-wg-private-vs-shared-scales-vs-half-output-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    elif suite == "wg-arrive":
        report = "ffn-gemm-k256s3-wg-single-vs-all-arrive-private-scales-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    elif suite == "descriptor":
        report = "ffn-gemm-k256s3-uniform-desc-vs-private-scales-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    elif suite == "deepgemm-align":
        report = "ffn-gemm-k256s3-direct-desc-early-scale-vs-uniform-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    elif suite == "v16-schedule":
        report = "ffn-gemm-k256s3-v16-q4-after-lds-desc-pipeline-vs-compiler-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    elif suite == "scale-schedule":
        report = "ffn-gemm-k256s3-sass-lds-interleave-late-fmul-vs-compiler-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
        if Path("/kstage-build/libgemm_kstage_four_desc.so").is_file():
            report = "ffn-gemm-k256s3-sass-four-desc-lds-interleave-late-fmul-vs-compiler-vs-deepgemm-m2048-d4096-i12288-full-" + label.rsplit("-", 1)[-1]
    launch_count = "12" if suite == "scale-schedule" and Path("/kstage-build/libgemm_kstage_four_desc.so").is_file() else \
                   {"output-overlap": "12", "wg-scales": "8", "wg-arrive": "6", "descriptor": "6"}.get(suite, "10")
    commands = [
        ("memcheck", [base.SANITIZER, "--tool", "memcheck", "--error-exitcode", "97"] + driver + ["sanity"]),
        *([("synccheck", [base.SANITIZER, "--tool", "synccheck", "--error-exitcode", "97"] + driver + ["sync"])]
          if suite != "stage" else []),
        *([("racecheck-smoke", [base.SANITIZER, "--tool", "racecheck", "--kernel-name", "kernel_substring=gemm_kstage", "--racecheck-report", "hazard", "--print-limit", "12", "--error-exitcode", "97"] + driver + ["race-smoke"])]
          if suite == "wg-arrive" else []),
        *([("racecheck", [base.SANITIZER, "--tool", "racecheck", "--error-exitcode", "97"] + driver + ["race"])]
          if suite in ("wg-output", "wg-scales", "wg-arrive", "descriptor", "deepgemm-align", "scale-schedule", "v16-schedule") else []),
        ("bench", driver + ["bench"]),
        ("ncu", ["/usr/local/cuda/bin/ncu", "--set", "full", "--clock-control", "none",
                 "--profile-from-start", "off", "--kernel-name", "regex:gemm_kstage|fused_ffn|sm90_fp8_gemm_1d2d",
                 "--launch-count", launch_count, "--import-source", "yes", "--source-folders", "/kstage-build,/cache/deepgemm",
                 "--force-overwrite", "-o", str(out/report)] + driver + ["profile"]),
    ]
    if suite == "wg-arrive":
        # Fail early on the output handoff before the larger validation matrix.
        commands.sort(key=lambda item: item[0] != "racecheck-smoke")
    results, rc = [], 0
    for name, command in commands:
        remaining = (110 if suite == "wg-arrive" else 180) - (time.monotonic() - start)
        if remaining <= 1:
            rc = 124
            break
        with (out/f"{name}.log").open("w") as log:
            try:
                rc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=min(remaining, {"memcheck": 45, "synccheck": 40,
                                                "racecheck-smoke": 25,
                                                "racecheck": 55 if suite == "v16-schedule" else 35,
                                                "bench": 60, "ncu": 90}.get(name, remaining))
                                    if suite in ("wg-output", "wg-scales", "wg-arrive", "descriptor", "deepgemm-align", "scale-schedule", "v16-schedule") else remaining).returncode
            except subprocess.TimeoutExpired:
                rc = 124
                log.write("\nBounded subprocess timeout\n")
        results.append({"name": name, "command": command, "returncode": rc})
        print(name, "returncode", rc, (out/f"{name}.log").read_text()[-5000:], flush=True)
        base.cache.commit()
        if rc:
            break
    result = {"returncode": rc, "seconds": time.monotonic()-start, "commands": results, "remote_dir": str(out)}
    (out/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    files = {p.name: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in out.iterdir() if p.is_file()}
    (out/"files.json").write_text(json.dumps(files, indent=2)+"\n")
    base.cache.commit()
    return dict(result, files=files)


@base.app.local_entrypoint()
def gemm_kstage_main(label: str, volume_http_proxy: bool = False, suite: str = "stage"):
    assert re.fullmatch(r"[a-z0-9-]+", label)
    assert suite in ("stage", "output-overlap", "half-output", "wg-output", "wg-scales", "wg-arrive", "descriptor", "deepgemm-align", "scale-schedule", "v16-schedule")
    if suite == "v16-schedule":
        # The extra A-scale prefetch diagnostic failed full-shape equality.
        # Reject its archived package instead of silently omitting that library.
        assert not (PACKAGE/"libgemm_kstage_desc_prefetch_scale.so").exists(), "Rejected prefetch diagnostic package"
    out = base.ART/"evidence"/label
    out.mkdir(exist_ok=False)
    for name in ("gemm_kstage.cu", "gemm_kstage.h", "patch_kstage_sass.py", "bench_gemm_kstage.py",
                 "modal_gemm_kstage.py", "probe_kstage_layout.cu", "bench.py", "prepare_kstage_align.py",
                 "patch_kstage_scale_schedule.py", "patch_kstage_v16_schedule.py"):
        shutil.copy2(base.HERE/name, out/name)
    shutil.copy2(PACKAGE/"patch.json", out/"patch.json")
    ledger_path = base.ART/"budget-ledger.json"
    ledger = json.loads(ledger_path.read_text())
    held = sum(c.get("settled_held_usd", c.get("held_usd", c["reserved_usd"])) for c in ledger["calls"])
    # The two-variant arrival comparison fits a shorter bounded invocation.
    hard_timeout = 140 if suite == "wg-arrive" else 210
    reservation = .233 if suite == "wg-arrive" else .325
    assert held + reservation <= ledger["ceiling_usd"] <= 28
    row = {"label": label, "app_id": base.app.app_id, "build": BUILD, "reserved_usd": reservation,
               "timeout_seconds": hard_timeout, "mode": suite + "-bf16-output-controls-full-ncu"}
    ledger["calls"].append(row)
    ledger["all_apps_stopped"] = False
    ledger_path.write_text(json.dumps(ledger, indent=2)+"\n")
    worker = run_gemm_kstage_gpu.with_options(timeout=hard_timeout) if suite == "wg-arrive" else run_gemm_kstage_gpu
    call = worker.spawn(label, suite)
    (out/"call.json").write_text(json.dumps({"call_id": call.object_id, "app_id": base.app.app_id}, indent=2)+"\n")
    result = call.get(timeout=hard_timeout + 30)
    (out/"remote-result.json").write_text(json.dumps(result, indent=2)+"\n")
    row.update(seconds=result["seconds"], returncode=result["returncode"],
               held_usd=min(reservation, (result["seconds"]+30)*.001305166666666667+.01))
    ledger_path.write_text(json.dumps(ledger, indent=2)+"\n")
    if volume_http_proxy:
        from modal._utils import http_utils
        factory = http_utils._http_client_with_tls
        def session_with_proxy(timeout):
            session = factory(45)
            session._trust_env = True
            return session
        http_utils._http_client_with_tls = session_with_proxy
        registry = http_utils.ClientSessionRegistry
        if registry._client_session_active:
            from aiohttp import ClientTimeout
            registry._client_session._trust_env = True
            registry._client_session._timeout = ClientTimeout(total=45)
    for name, meta in result["files"].items():
        with (out/name).open("wb") as f:
            for chunk in base.cache.read_file(f"gemm-kstage/{label}/{name}"):
                f.write(chunk)
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == meta["sha256"], name
    print("RESULT", result["returncode"], "seconds", result["seconds"], "downloaded_files", len(result["files"]))
    if result["returncode"]:
        raise RuntimeError("Experiment failed; logs and partial artifacts preserved")
