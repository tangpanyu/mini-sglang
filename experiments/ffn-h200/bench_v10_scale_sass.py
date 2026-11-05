"""Paired original/patched v10 validation, graph timing, and NCU capture."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
from bench import Kernels, inputs, metrics, reference, timing


BUILD = Path(os.environ.get("FFN_SASS_BUILD", "/sass-build"))


def validate(engines, shape, seed, changed_scales=False):
    baseline, candidate = engines
    tensors, _, _ = inputs(*shape, seed=seed)
    m, _, n = shape
    q = torch.full((m, n), 0x55, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
    scale = torch.full((m, n//128), -1234., device="cuda")
    debug = {name: [torch.full((m, n), -1234., device="cuda") for _ in range(3)]
             for name in engines}
    def compare():
        for name, engine in engines.items():
            engine.fused(tensors, q, scale, 10, debug[name])
        torch.cuda.synchronize()
        for i in (0, 1):
            assert torch.isfinite(debug[baseline][i]).all()
            assert torch.equal(debug[baseline][i], debug[candidate][i]), (shape, seed, i)
        assert all((d[2] == -1234).all() for d in debug.values())
        assert (q.view(torch.uint8) == 0x55).all() and (scale == -1234).all()
    compare()
    result = {"shape": shape, "seed": seed, "gate_up_bf16_bitwise": True}
    if shape[0] < 300 and shape[1] <= 512:
        expected = reference(tensors)
        result["independent_reference"] = [metrics(debug[candidate][i], expected[i]) for i in (0, 1)]
        assert all(r["finite"] and r["nrmse"] < .004 for r in result["independent_reference"])
    if changed_scales:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            engines[candidate].fused(tensors, q, scale, 10, debug[candidate])
        for s in tensors[3:]:
            saved = s.clone()
            s.mul_(1.125)
            graph.replay()
            engines[baseline].fused(tensors, q, scale, 10, debug[baseline])
            torch.cuda.synchronize()
            assert all(torch.equal(debug[baseline][i], debug[candidate][i]) for i in (0, 1))
            s.copy_(saved)
        result["graph_replay_changed_each_scale"] = True
    print("CHECK", result, flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("bench", "sanity", "profile"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline-label", default="original")
    p.add_argument("--candidate-label", default="interleaved")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    labels = (args.baseline_label, args.candidate_label)
    assert labels[0] != labels[1]
    engines = {name: Kernels(str(BUILD/f"libffn_{name}.so")) for name in labels}
    result = {"mode": args.mode, "device": str(torch.cuda.get_device_properties()),
              "sha256": {name: hashlib.sha256((BUILD/f"libffn_{name}.so").read_bytes()).hexdigest()
                         for name in engines},
              "clock_before": subprocess.check_output(["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                                                        "--format=csv"], text=True)}
    if args.mode == "sanity":
        result["checks"] = [validate(engines, shape, 713, changed_scales=True) for shape in
                            ((129, 512, 256), (129, 32896, 128))]
    elif args.mode == "bench":
        result["checks"] = [validate(engines, shape, seed, changed_scales=shape[0] < 300)
                            for shape, seed in [((17, 128, 128), 17), ((257, 512, 256), 29),
                                                ((2048, 4096, 12288), 1147), ((2048, 4096, 12288), 43)]]
        tensors, _, _ = inputs(2048, 4096, 12288)
        q = torch.empty((2048, 12288), device="cuda", dtype=torch.float8_e4m3fn)
        scale = torch.empty((2048, 96), device="cuda")
        funcs = {name: (lambda e=engine: e.fused(tensors, q, scale, 10)) for name, engine in engines.items()}
        result["shape"] = [2048, 4096, 12288]
        result["scope"] = "CUDA graph: unchanged input-scale transpose plus v10, no debug output"
        result["timing"] = timing(funcs, rounds=9, samples=20, repeats=8)
        a, b = (result["timing"][n]["median_us"] for n in engines)
        result["duration_reduction_pct"] = 100*(1-b/a)
        print("TIMING", {n: s["median_us"] for n, s in result["timing"].items()},
              "reduction_pct", result["duration_reduction_pct"], flush=True)
    else:
        tensors, _, _ = inputs(2048, 4096, 12288)
        q = torch.empty((2048, 12288), device="cuda", dtype=torch.float8_e4m3fn)
        scale = torch.empty((2048, 96), device="cuda")
        for e in engines.values():
            for _ in range(3):
                e.fused(tensors, q, scale, 10)
        torch.cuda.synchronize()
        result["action_order"] = [labels[0], labels[1], labels[1], labels[0]]
        torch.cuda.profiler.start()
        try:
            for i, name in enumerate(result["action_order"]):
                torch.cuda.nvtx.range_push(f"sass_{i}_{name}")
                engines[name].fused(tensors, q, scale, 10)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
        finally:
            torch.cuda.profiler.stop()
    result["clock_after"] = subprocess.check_output(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu", "--format=csv"], text=True)
    result["status"] = "pass"
    (args.out/f"{args.mode}.json").write_text(json.dumps(result, indent=2)+"\n")
    print("PASS", args.mode, flush=True)


if __name__ == "__main__":
    main()
