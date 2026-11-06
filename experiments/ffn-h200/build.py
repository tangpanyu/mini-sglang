"""Compile on CPU; preserve each build, source snapshot and resource report."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--cutlass", type=Path, default=Path("/home/tpy/reps/cutlass"))
    p.add_argument("--target", choices=["ffn", "ffn_ablation", "cutlass_baseline", "gemm_kstage", "gemm_m256"], default="ffn")
    p.add_argument("--early-barrier-query", action="store_true",
                   help="Enable the diagnostic v10 consumer query/promotion overlap")
    p.add_argument("--deepgemm-scale-order", action="store_true",
                   help="Load v10 scales before WGMMA, following the DeepGEMM mainloop")
    p.add_argument("--v10-block-m", type=int, choices=(128, 256),
                   help="Use the v10-only one/two-wave GEMM diagnostic")
    p.add_argument("--v10-stages", type=int, choices=(3, 4), default=4)
    args = p.parse_args()
    if args.early_barrier_query and args.target != "ffn_ablation":
        p.error("--early-barrier-query requires --target ffn_ablation")
    if args.deepgemm_scale_order and args.target != "ffn_ablation":
        p.error("--deepgemm-scale-order requires --target ffn_ablation")
    if args.v10_block_m and (args.target != "ffn_ablation" or args.deepgemm_scale_order):
        p.error("--v10-block-m requires ffn_ablation and uses the Q4 SASS interleave experiment")
    build = ROOT / "artifacts/ffn-h200/builds" / args.name
    build.mkdir(parents=True, exist_ok=False)
    for src in (HERE / (args.target + ".cu"), *HERE.glob("*.h"), *HERE.glob("*.cuh")):
        shutil.copy2(src, build)
    library = "libffn.so" if args.target == "ffn_ablation" else "lib" + args.target + ".so"
    command = [
        "/usr/local/cuda/bin/nvcc",
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-arch=sm_90a",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-lineinfo",
        "--ptxas-options=-v,--warn-on-spills",
        "-Xcompiler=-fPIC",
        "-shared",
        "-I" + str(args.cutlass / "include"),
        "-I" + str(args.cutlass / "tools/util/include"),
        str(build / (args.target + ".cu")),
        "-o",
        str(build / library),
        "-lcuda",
    ]
    if args.early_barrier_query:
        command.insert(1, "-DFFN_EARLY_BARRIER_QUERY=1")
    if args.deepgemm_scale_order:
        command.insert(1, "-DFFN_DEEPGEMM_SCALE_ORDER=1")
    if args.v10_block_m:
        command[1:1] = [f"-DFFN_V10_BLOCK_M={args.v10_block_m}", f"-DFFN_V10_STAGES={args.v10_stages}"]
    start = time.monotonic()
    result = subprocess.run(
        command,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (build / "compile.log").write_text(result.stdout)
    meta = {
        "command": command,
        "returncode": result.returncode,
        "seconds": time.monotonic() - start,
        "cutlass_commit": subprocess.check_output(
            ["git", "-C", str(args.cutlass), "rev-parse", "HEAD"], text=True
        ).strip(),
        "nvcc": subprocess.check_output(["/usr/local/cuda/bin/nvcc", "--version"], text=True),
        "sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in build.iterdir()
            if f.is_file()
        },
    }
    (build / "build.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(result.stdout)
    if result.returncode == 0:
        lib = build / library
        for flag, filename in [
            ("--dump-resource-usage", "resources.txt"),
            ("--dump-sass", "sass.txt"),
        ]:
            report = subprocess.check_output(
                ["/usr/local/cuda/bin/cuobjdump", flag, str(lib)], text=True
            )
            (build / filename).write_text(report)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
