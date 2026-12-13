"""Run locally compiled FFN variants on one H200. Return each stage before starting the next."""

import hashlib
import json
import lzma
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
IMAGE = "im-WKQ2ErRrFAyeipiP7erDjE"  # FFN image with deepseek-ai/DeepGEMM 5081f851
app = modal.App("ffn-paired-n256")
image = modal.Image.from_id(IMAGE)
if modal.is_local():
    build = Path(os.environ["FFN_TASK_BUILD"]).resolve()
    public = HERE.parents[2] / "artifacts/ffn-h200/builds/public-swiglu-v2"
    manifest = json.loads((build / "build.json").read_text())
    pub = json.loads((public / "build.json").read_text())
    files = [
        build / "gemm_packed_roll.so",
        build / "gemm_m256.so",
        public / "libpublic_swiglu.so",
        HERE / "bench_n256.py",
        HERE.parent / "bench.py",
        HERE.parent / "bench_gemm_kstage.py",
    ]
    digests = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    built = {b["library"]: b["sha256"] for b in manifest["builds"]}
    for path in files[:2]:
        assert digests[path.name] == built[path.name]
    assert digests["libpublic_swiglu.so"] == pub["sha256"]["libpublic_swiglu.so"]
    assert (
        hashlib.sha256((HERE / "paired_n256.cuh").read_bytes()).hexdigest()
        == manifest["paired_n256_sha256"]
    )
    assert (
        hashlib.sha256((HERE / "paired_stream.cuh").read_bytes()).hexdigest()
        == manifest["paired_stream_sha256"]
    )
    for path in files:
        # Compress the fatbins so the client can use the same upload as for small files.
        if path.suffix == ".so":
            data = lzma.compress(path.read_bytes(), preset=2)
            size = 2 * 1024 * 1024
            for i in range(0, len(data), size):
                dest = build / f"{path.name}.xz.{i // size:03}"
                dest.write_bytes(data[i : i + size])
                image = image.add_local_file(dest, "/ffn-n256/" + dest.name)
        else:
            image = image.add_local_file(path, "/ffn-n256/" + path.name)


@app.function(
    image=image, gpu="H200", cpu=2, memory=8192, timeout=360, max_containers=1, scaledown_window=2
)
def run(stages, rounds, hashes):
    for name, expected in hashes.items():
        path = Path("/ffn-n256") / name
        if name.endswith(".so"):
            parts = sorted(path.parent.glob(name + ".xz.*"))
            path.write_bytes(lzma.decompress(b"".join(f.read_bytes() for f in parts)))
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("File mismatch " + name)
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, DG_JIT_CACHE_DIR=tmp + "/jit", DG_JIT_PRINT_COMPILER_COMMAND="0")
        for stage in stages:
            path = Path(tmp) / (stage + ".json")
            cmd = [sys.executable, "-u", "/ffn-n256/bench_n256.py", "--out", str(path)]
            limit = 105
            if stage in ("memcheck", "synccheck", "racecheck"):
                cmd = [
                    "compute-sanitizer",
                    "--tool",
                    stage,
                    "--error-exitcode",
                    "97",
                    "--kernel-name",
                    "kns=paired_gate_up",
                    "--kernel-name",
                    "kns=paired_stream",
                    *cmd,
                    "sanitize",
                ]
                limit = 118
            elif stage == "check":
                cmd += ["check"]
            elif stage == "profile":
                cmd = [
                    "ncu",
                    "--profile-from-start",
                    "off",
                    "--kernel-name-base",
                    "function",
                    "--kernel-name",
                    "regex:paired_gate_up|paired_stream|gemm_m256|gemm_packed_rolling|sm90_fp8_gemm_1d2d",
                    "--clock-control",
                    "none",
                    "--cache-control",
                    "none",
                    "--metrics",
                    "gpu__time_duration.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,"
                    "dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,smsp__inst_executed.sum",
                    "--csv",
                    *cmd,
                    "profile",
                ]
            else:
                cmd += ["bench", "--case", stage, "--rounds", str(rounds)]
            print("BEGIN", stage, flush=True)
            with (Path(tmp) / "log").open("wb") as out:
                try:
                    status = subprocess.run(
                        cmd, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=limit
                    ).returncode
                except subprocess.TimeoutExpired:
                    status = 124
            log = (Path(tmp) / "log").read_text(errors="replace")
            if "No kernels were profiled" in log or "No kernels were checked" in log:
                status = 98
            yield (
                stage,
                status,
                log[-250000:],
                path.read_bytes() if path.exists() else b"",
                time.monotonic() - start,
            )
            if status or not path.exists():
                return


@app.local_entrypoint()
def main(
    out: str, stages: str = "check,racecheck,memcheck,synccheck,1,0,profile", rounds: int = 16
):
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "image": IMAGE,
                "hashes": digests,
                "build": manifest,
                "public": pub["sha256"]["libpublic_swiglu.so"],
                "stages": stages,
                "rounds": rounds,
            },
            indent=2,
        )
    )
    requested = stages.split(",")
    completed = []
    for name, rc, log, data, elapsed in run.remote_gen(requested, rounds, digests):
        (directory / (name + ".log")).write_text(log)
        if data:
            (directory / (name + ".json")).write_bytes(data)
        print(
            name, rc, round(elapsed, 2), log[-700:] if name != "profile" else log[:250], flush=True
        )
        if rc or not data:
            raise RuntimeError(f"failed {name} status={rc} (see {directory}/{name}.log)")
        completed.append(name)
    if requested != completed:
        raise RuntimeError(f"expected {requested}, received {completed}")
    (directory / "complete.json").write_text(json.dumps(completed))
