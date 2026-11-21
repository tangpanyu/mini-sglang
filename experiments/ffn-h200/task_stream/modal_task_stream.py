"""One H200 call for correctness, randomized CUDA Graph timing, NCU and Compute Sanitizer.

From experiments/ffn-h200/task_stream, set FFN_TASK_BUILD to a build output directory:

    python build.py --cuda /usr/local/cuda-12.9 --cutlass "$CUTLASS_DIR" --out "$FFN_TASK_BUILD"
    python -m modal run modal_task_stream.py --out "$EVIDENCE_DIR"

The frozen v6 reference comes from artifacts/ffn-h200/builds in the FFN checkout.
Set PYTHONPATH to Nsight Compute's extras/python before running summarize.py on the evidence.
For the swizzled producer-queue comparison, add --consumer-tickets to the build and run with
--names m128_loop,m128_math4,work_control,work_queue,work_queue_math4,work_queue_next,work_local_next.
The paired and steady stages alternate ABBA/BAAB with 8 and 96 untimed operations respectively.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import modal

HERE = Path(__file__).resolve().parent
FFN = HERE.parent
FROZEN = "ffn-m256-g128-u128-u256-v6"
IMAGE = "im-WKQ2ErRrFAyeipiP7erDjE"
REPORT = "ffn-m128-task-unroll-m256-split-ready-stream-m2048-d4096-i12288-cache"
app = modal.App("ffn-hopper-task-stream")
image = modal.Image.from_id(IMAGE)
if modal.is_local():
    ART = FFN.parents[1] / "artifacts/ffn-h200"
    build = Path(os.environ["FFN_TASK_BUILD"]).resolve()
    frozen = ART / "builds" / FROZEN
    files = {**{b["library"]: (build/b["library"], b["sha256"]) for b in json.loads((build/"build.json").read_text())["builds"]},
             "frozen_v6.so": (frozen/"libgemm_m256.so", json.loads((frozen/"build.json").read_text())["sha256"]["libgemm_m256.so"])}
    for name, (path, expected) in files.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        image = image.add_local_file(path, "/ffn/lib/"+name)
    for f in (HERE/"measure.py", FFN/"bench.py", FFN/"bench_gemm_kstage.py"):
        image = image.add_local_file(f, "/ffn/"+f.name)

METRICS = [
    "gpu__time_duration.sum", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed", "sm__cycles_elapsed.avg",
    "dram__bytes_read.sum", "dram__bytes_write.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct", "lts__t_sectors_op_read.sum", "lts__t_sectors_op_read_lookup_miss.sum",
    "sm__icc_requests.sum", "sm__icc_requests_lookup_miss.sum", "sm__icc_requests_lookup_miss_tag_miss.sum",
    "sm__icc_requests_lookup_miss_tag_hit.sum", "sm__icc_requests_lookup_miss_tag_unavailable.sum",
    "smsp__inst_executed_pipe_tensor.sum",
    "smsp__inst_executed.sum", "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
]


@app.function(image=image, gpu="H200", cpu=2, memory=8192, timeout=620, retries=0,
              max_containers=1, scaledown_window=2)
def run(stages, names, sanitizer_shape):
    response = io.BytesIO()
    results = {}
    tickets = any(name.startswith("work_") for name in names.split(","))
    report = "ffn-m128-swizzled-work-queue-next-wgmma-m2048-d4096-i12288-cache" if tickets else REPORT
    metrics = METRICS + (["launch__shared_mem_per_block", "launch__registers_per_thread",
                          "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"] if tickets else [])
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for stage in stages.split(","):
            mode = "sanitize" if stage in ("memcheck", "synccheck", "racecheck") else stage
            command = [sys.executable, "-u", "/ffn/measure.py", mode, "--out", str(out/(stage+".json"))]
            if names:
                command += ["--names", names]
            if mode == "sanitize" and sanitizer_shape:
                command += ["--sanitizer-shape", *sanitizer_shape.split(",")]
            if stage == "profile":
                command = ["ncu", "--profile-from-start", "off", "--kernel-name", "regex:^(gemm_kstage|gemm_m256)",
                           "--clock-control", "none", "--cache-control", "none", "--metrics", ",".join(metrics),
                           "-o", str(out/report)] + command
            elif mode == "sanitize":
                command = ["compute-sanitizer", "--tool", stage, "--error-exitcode", "97",
                           "--kernel-name", "kns=gemm_", *command]
            print("starting", stage, flush=True)
            start = time.monotonic()
            with (out/(stage+".log")).open("w") as f:
                try:
                    rc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT,
                                        timeout=160 if stage in ("profile", "racecheck") else 80).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
            results[stage] = {"returncode":rc, "seconds":round(time.monotonic()-start, 2), "command":command}
            print(stage, results[stage]["seconds"], rc, (out/(stage+".log")).read_text()[-3100:], flush=True)
            if rc and (stage == "check" or mode == "sanitize"):
                break
        (out/"steps.json").write_text(json.dumps(results, indent=2)+"\n")
        with zipfile.ZipFile(response, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in out.iterdir():
                archive.write(file, file.name)
    return response.getvalue()


@app.local_entrypoint()
def main(out: str, stages: str = "check,memcheck,synccheck,racecheck,time,profile", names: str = "",
         sanitizer_shape: str = ""):
    dest = Path(out).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((build/"build.json").read_text())
    for filename in ["build.json", *(b["compile_log"] for b in manifest["builds"])]:
        shutil.copyfile(build/filename, dest/filename)
    call = run.spawn(stages, names, sanitizer_shape)
    (dest/"modal.json").write_text(json.dumps(dict(app=app.app_id, call=call.object_id, image=IMAGE,
         stages=stages, names=names, sanitizer_shape=sanitizer_shape,
         frozen_sha256=files["frozen_v6.so"][1]), indent=2)+"\n")
    with zipfile.ZipFile(io.BytesIO(call.get())) as archive:
        for name in archive.namelist():
            assert Path(name).name == name
            (dest/name).write_bytes(archive.read(name))
    steps = json.loads((dest/"steps.json").read_text())
    print("Completed", {k:s["returncode"] for k,s in steps.items()}, dest)
    if any(s["returncode"] for s in steps.values()):
        raise SystemExit(1)
