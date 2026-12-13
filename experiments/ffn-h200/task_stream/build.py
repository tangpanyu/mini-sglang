"""Build the H200 ablation against the existing FFN sources in an isolated directory."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent
CUTLASS_REV = "91843b71d90737e0a9b86f7d9df213cff5a3526f"
FILES = ("gemm_kstage.cu", "gemm_m256.cu", "gemm_kstage.h", "m256_rotation.cuh", "tile_order.h")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cuda", type=Path, required=True)
    p.add_argument("--cutlass", type=Path, required=True, help="CUTLASS git checkout containing the pinned commit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--consumer-tickets", action="store_true", help="also build the producer work queue and next-task MMA")
    p.add_argument("--rolling", action="store_true", help="include the continuous two-group WGMMA and output pipeline")
    p.add_argument("--packed-output", action="store_true", help="keep the original K256 compute pipeline and defer BF16 output")
    p.add_argument("--n256", action="store_true", help="build the paired Gate/Up kernels with the packed-output control")
    args = p.parse_args()
    if args.n256:
        args.packed_output = True
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "build.json"
    manifest_path.unlink(missing_ok=True)
    source = out / "src"
    source.mkdir(exist_ok=True)
    for name in FILES:
        shutil.copyfile(SOURCES / name, source / name)
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(HERE / "task_stream.patch")], cwd=source, check=True)
    stems = ["gemm_kstage", "gemm_m256"]
    if args.consumer_tickets or args.rolling or args.packed_output:
        shutil.copyfile(source / "gemm_kstage.cu", source / "gemm_work_queue.cu")
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(HERE / "consumer_tickets.patch")],
                       cwd=source, check=True)
        stems.insert(0, "gemm_work_queue")
    if args.packed_output:
        shutil.copyfile(source / "gemm_work_queue.cu", source / "gemm_packed_roll.cu")
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(HERE / "packed_output.patch")],
                       cwd=source, check=True)
        stems.insert(0, "gemm_packed_roll")
    if args.n256:
        shutil.copyfile(HERE / "paired_stream.cuh", source / "paired_stream.cuh")
        shutil.copyfile(HERE / "paired_n256.cuh", source / "paired_n256.cuh")
        with (source / "gemm_packed_roll.cu").open("a") as f:
            f.write('\n#include "paired_n256.cuh"\n')
        if not (args.rolling or args.consumer_tickets):
            stems = ["gemm_packed_roll", "gemm_m256"]
    if args.rolling:
        shutil.copyfile(HERE / "rolling_ffn.cuh", source / "rolling_ffn.cuh")
        with (source / "gemm_work_queue.cu").open("a") as f:
            f.write('\n#include "rolling_ffn.cuh"\n')
    archive = out / "cutlass-include.tar"
    with archive.open("wb") as dst:
        subprocess.run(["git", "-C", args.cutlass, "archive", CUTLASS_REV, "include"], stdout=dst, check=True)
    subprocess.run(["tar", "-xf", archive, "-C", out], check=True)
    archive.unlink()
    nvcc = args.cuda.resolve() / "bin/nvcc"
    dump = nvcc.with_name("cuobjdump")

    def build(stem):
        so = out / (stem + ".so")
        arch = "-gencode=arch=compute_90a,code=sm_90a" if args.n256 else "-arch=sm_90a"
        cmd = [str(nvcc), "-std=c++17", "-O3", "-DNDEBUG", arch,
               "--expt-relaxed-constexpr", "--expt-extended-lambda", "-lineinfo",
               "--ptxas-options=-v,--warn-on-spills", "-Xcompiler=-fPIC", "-shared",
               "-I" + str(out / "include"), str(source / (stem + ".cu")), "-o", str(so),
               "-L" + str(args.cuda.resolve() / "lib64/stubs"), "-lcuda"]
        log = out / (stem + ".log")
        with log.open("w") as f:
            status = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if status.returncode:
            raise RuntimeError(log.read_text()[-9000:])
        sass = subprocess.check_output([dump, "-sass", so], text=True)
        functions = []
        current = None
        for line in sass.splitlines():
            symbol = re.search(r"Function : (\S+)", line)
            if symbol:
                current = {"symbol": symbol[1], "instructions": 0, "qgmma": 0}
                functions.append(current)
            elif current is not None and re.match(r"\s*/\*[a-fA-F0-9]+\*/", line):
                current["instructions"] += 1
                current["qgmma"] += int("QGMMA" in line)
        return {"library": so.name, "sha256": sha(so), "command": cmd,
                "functions": functions, "compile_log": log.name}

    with ThreadPoolExecutor(max_workers=2) as pool:
        builds = list(pool.map(build, stems))
    manifest = {"nvcc": subprocess.check_output([nvcc, "--version"], text=True), "cutlass": CUTLASS_REV,
                    "patch_sha256": sha(HERE / "task_stream.patch"), "input_sha256": {n:sha(SOURCES/n) for n in FILES},
                    "builds": builds}
    if args.consumer_tickets or args.rolling or args.packed_output:
        manifest["consumer_tickets_sha256"] = sha(HERE / "consumer_tickets.patch")
    if args.packed_output:
        manifest["packed_output_sha256"] = sha(HERE / "packed_output.patch")
    if args.rolling:
        manifest["rolling_sha256"] = sha(HERE / "rolling_ffn.cuh")
    if args.n256:
        manifest["paired_stream_sha256"] = sha(HERE / "paired_stream.cuh")
        manifest["paired_n256_sha256"] = sha(HERE / "paired_n256.cuh")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print([(b["library"], b["sha256"][:12]) for b in builds])


if __name__ == "__main__":
    main()
