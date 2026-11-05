"""Three-way v10 tile/register comparison, with no GPU compilation."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch
from bench import Kernels, inputs, timing
from bench_v10_scale_sass import validate

BUILD = Path("/sass-build")
LABELS = ("m128s5", "m128s4", "m256s4")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("sanity", "bench", "profile"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    engines = {label: Kernels(str(BUILD / f"libffn_{label}.so")) for label in LABELS}
    clocks = lambda: subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,clocks.sm,clocks.mem,power.draw,temperature.gpu", "--format=csv"], text=True)
    result = {"mode": args.mode, "device": str(torch.cuda.get_device_properties()),
              "clock_before": clocks(), "sha256": {
                  label: hashlib.sha256((BUILD / f"libffn_{label}.so").read_bytes()).hexdigest() for label in LABELS}}
    if args.mode in ("sanity", "bench"):
        cases = ([((17, 128, 128), 17), ((129, 512, 256), 713), ((257, 512, 256), 29),
                  ((513, 384, 128), 37), ((129, 32896, 128), 713)] if args.mode == "sanity" else
                 [((2048, 4096, 12288), 1147), ((2048, 4096, 12288), 43)])
        result["checks"] = []
        for candidate in LABELS[1:]:
            pair = {k: engines[k] for k in (LABELS[0], candidate)}
            for shape, seed in cases:
                checked = validate(pair, shape, seed, changed_scales=shape[0] < 600)
                result["checks"].append(dict(checked, candidate=candidate))
    if args.mode != "sanity":
        tensors, _, _ = inputs(2048, 4096, 12288)
        q = torch.empty((2048, 12288), device="cuda", dtype=torch.float8_e4m3fn)
        scale = torch.empty((2048, 96), device="cuda")
        funcs = {label: (lambda e=engine: e.fused(tensors, q, scale, 10)) for label, engine in engines.items()}
        result["shape"] = [2048, 4096, 12288]
        if args.mode == "bench":
            result["scope"] = "Graph: input-scale transpose plus v10 GEMM+scale; no debug/output stores"
            result["timing"] = timing(funcs, rounds=9, samples=20, repeats=8)
            print("TIMING", {k: v["median_us"] for k, v in result["timing"].items()}, flush=True)
        else:
            for fn in funcs.values():
                for _ in range(3): fn()
            torch.cuda.synchronize()
            result["action_order"] = list(LABELS) + list(reversed(LABELS))
            torch.cuda.profiler.start()
            try:
                for i, label in enumerate(result["action_order"]):
                    torch.cuda.nvtx.range_push(f"v10_waves_{i}_{label}")
                    funcs[label]()
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
            finally:
                torch.cuda.profiler.stop()
    result.update(clock_after=clocks(), status="pass")
    (args.out / f"{args.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS", args.mode, flush=True)


if __name__ == "__main__":
    main()
