"""One bounded, serial H200 SASS comparison; reports persist before download."""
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

BUILD = os.environ.get("FFN_SASS_COMPARE_BUILD", "ffn-v10-sass-scale-interleave-v1")
STAGE_DEPTH = BUILD == "ffn-v10-sass-stage3-vs-stage5-v1"
EARLY_QUERY = BUILD == "ffn-v10-stage5-early-query-compare-v1"
DEEPGEMM_ORDER = BUILD == "ffn-v10-stage5-deepgemm-order-compare-v1"
M_WAVES = BUILD in ("ffn-v10-m128-vs-m256-waves-compare-v1", "ffn-v10-m128-vs-m256-waves-compare-v2")
COMPARISON = STAGE_DEPTH or EARLY_QUERY or DEEPGEMM_ORDER or M_WAVES
assert COMPARISON or BUILD == "ffn-v10-sass-scale-interleave-v1"
BUILD_DIR = base.ART/"builds"/BUILD
MANIFEST = "comparison.json" if COMPARISON else "patch.json"
image = base.image
if modal.is_local():
    manifest = json.loads((BUILD_DIR/MANIFEST).read_text())
    hashes = (manifest["sha256"] if COMPARISON else
              {"original": manifest["source_sha256"], "interleaved": manifest["result_sha256"]})
    for name, digest in hashes.items():
        assert hashlib.sha256((BUILD_DIR/f"libffn_{name}.so").read_bytes()).hexdigest() == digest
    image = image.add_local_dir(BUILD_DIR, "/sass-build", ignore=["extracted", "*.sass", "*.txt"])
    if STAGE_DEPTH:
        # Preserve each compilation path so NCU cannot confuse same-named sources.
        for label, build in (("stage3", "ffn-component-ablation-v2"),
                             ("stage5", "ffn-component-ablation-stage5-v1")):
            image = image.add_local_dir(BUILD_DIR/label, str(base.ART/"builds"/build),
                                        ignore=["*.json"])
    if EARLY_QUERY or DEEPGEMM_ORDER or M_WAVES:
        for source in manifest["source_mounts"]:
            image = image.add_local_dir(BUILD_DIR/source["directory"], source["compile_path"],
                                        ignore=["*.json"])


@base.app.function(image=image, gpu="H200", cpu=2, memory=8192, timeout=240,
                   retries=0, max_containers=1, scaledown_window=2,
                   volumes={"/cache": base.cache})
def run_v10_scale_sass_gpu(label, profile_only=False, stage_depth=False, early_query=False,
                         deepgemm_order=False, m_waves=False):
    started = time.monotonic()
    out = Path("/cache/v10-scale-sass")/label
    out.mkdir(parents=True, exist_ok=False)
    script = "bench_v10_m_waves.py" if m_waves else "bench_v10_scale_sass.py"
    driver = ["python", "-u", "/experiment/" + script, "--out", str(out)]
    if stage_depth:
        driver += ["--baseline-label", "stage3", "--candidate-label", "stage5"]
    if early_query:
        driver += ["--baseline-label", "stage5", "--candidate-label", "earlyquery"]
    if deepgemm_order:
        driver += ["--baseline-label", "earlyquery", "--candidate-label", "dgorder"]
    driver += ["--mode"]
    comparison = "interleaved-stage3-vs-stage5" if stage_depth else "sass-original-vs-interleaved"
    if early_query:
        comparison = "stage5-interleaved-vs-early-query"
    if deepgemm_order:
        comparison = "stage5-early-query-vs-deepgemm-order"
    if m_waves:
        comparison = "m128-s5-vs-m128-m256-s4-waves"
    sequence = label.rsplit("-", 1)[-1] if m_waves else "01"
    profile_name = f"ffn-v10-{comparison}-m2048-d4096-i12288-full-{sequence}"
    commands = [
        ("memcheck", [base.SANITIZER, "--tool", "memcheck", "--error-exitcode", "97"] + driver + ["sanity"]),
        ("bench", driver + ["bench"]),
        ("ncu", ["/usr/local/cuda/bin/ncu", "--set", "full", "--clock-control", "none",
                 "--profile-from-start", "off", "--kernel-name", "regex:fused_ffn", "--launch-count", "6" if m_waves else "4",
                 "--import-source", "yes", "--source-folders", "/sass-build,/sass-build/stage3,/sass-build/stage5,/sass-build/earlyquery,/sass-build/dgorder,/sass-build/m128s5,/sass-build/m128s4,/sass-build/m256s4",
                 "--force-overwrite", "-o", str(out/profile_name)] + driver + ["profile"]),
    ]
    if profile_only:
        commands = commands[-1:]
    results = []
    rc = 0
    for name, command in commands:
        remaining = 210-(time.monotonic()-started)
        if remaining <= 1:
            rc = 124
            break
        with (out/f"{name}.log").open("w") as log:
            try:
                p = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=remaining)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = 124
                log.write("\nBounded subprocess timeout\n")
        print(name, "returncode", rc, (out/f"{name}.log").read_text()[-4500:], flush=True)
        results.append({"name": name, "command": command, "returncode": rc})
        base.cache.commit()
        if rc:
            break
    result = {"returncode": rc, "seconds": time.monotonic()-started, "commands": results,
              "remote_dir": str(out)}
    (out/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    files = {p.name: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in out.iterdir() if p.is_file()}
    (out/"files.json").write_text(json.dumps(files, indent=2)+"\n")
    base.cache.commit()
    return dict(result, files=files)


@base.app.local_entrypoint()
def v10_scale_sass_main(label: str, profile_only: bool = False, volume_http_proxy: bool = False):
    assert re.fullmatch(r"[a-z0-9-]+", label)
    out = base.ART/"evidence"/label
    out.mkdir(exist_ok=False)
    for name in ("patch_v10_scale_sass.py", "bench_v10_scale_sass.py", "modal_v10_scale_sass.py", "bench.py"):
        shutil.copy2(base.HERE/name, out/name)
    if M_WAVES:
        for name in ("bench_v10_m_waves.py", "prepare_v10_m_waves.py", "ffn_v10_waves.cuh"):
            shutil.copy2(base.HERE/name, out/name)
    shutil.copy2(BUILD_DIR/MANIFEST, out/MANIFEST)
    ledger_path = base.ART/"budget-ledger.json"
    ledger = json.loads(ledger_path.read_text())
    held = sum(c.get("settled_held_usd", c.get("held_usd", c["reserved_usd"])) for c in ledger["calls"])
    assert held + .40 <= ledger["ceiling_usd"] <= 28
    row = {"label": label, "app_id": base.app.app_id,
           "mode": ("m-waves-three-way-bench-full-ncu" if M_WAVES else
                    "deepgemm-order-paired-bench-full-ncu" if DEEPGEMM_ORDER else
                    "early-query-paired-bench-full-ncu" if EARLY_QUERY else
                    "stage-depth-paired-bench-full-ncu" if STAGE_DEPTH else "sass-paired-bench-full-ncu"),
           "build": BUILD, "reserved_usd": .40, "timeout_seconds": 240}
    ledger["calls"].append(row)
    ledger["all_apps_stopped"] = False
    ledger_path.write_text(json.dumps(ledger, indent=2)+"\n")
    call = run_v10_scale_sass_gpu.spawn(label, profile_only, STAGE_DEPTH, EARLY_QUERY, DEEPGEMM_ORDER, M_WAVES)
    (out/"call.json").write_text(json.dumps({"call_id": call.object_id, "app_id": base.app.app_id}, indent=2)+"\n")
    result = call.get(timeout=270)
    (out/"remote-result.json").write_text(json.dumps(result, indent=2)+"\n")
    row.update(seconds=result["seconds"], returncode=result["returncode"],
               held_usd=min(.40, (result["seconds"]+30)*.001305166666666667+.01))
    ledger_path.write_text(json.dumps(ledger, indent=2)+"\n")
    if volume_http_proxy:
        # Modal 1.5.2's volume HTTP session ignores environment proxies. This
        # process-local workaround was verified on the 21 MB report download.
        # Keep gRPC direct with MODAL_DISABLE_API_PROXY=1 when using this flag.
        from modal._utils import http_utils
        factory = http_utils._http_client_with_tls

        def session_with_proxy(timeout):
            session = factory(45)
            session._trust_env = True
            return session

        http_utils._http_client_with_tls = session_with_proxy
        # An earlier mount upload may already have created the session.
        registry = http_utils.ClientSessionRegistry
        if registry._client_session_active:
            from aiohttp import ClientTimeout
            registry._client_session._trust_env = True
            registry._client_session._timeout = ClientTimeout(total=45)
    # Download over the Volume API rather than embedding large reports in RPC.
    for name, meta in result["files"].items():
        with (out/name).open("wb") as f:
            for chunk in base.cache.read_file(f"v10-scale-sass/{label}/{name}"):
                f.write(chunk)
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == meta["sha256"], name
    print("RESULT", result["returncode"], "seconds", result["seconds"], "downloaded_files", len(result["files"]))
    if result["returncode"]:
        raise RuntimeError("Experiment failed; logs and partial artifacts preserved")
