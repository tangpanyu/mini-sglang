"""Compare identical runtime-scale arithmetic with and without X-scale TMA/transpose."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from bench import Kernels, inputs, timing

VARIANTS = {"runtime_scale": 16, "no_x_scale_tma": 19, "no_x_scale_tma_or_transpose": 20}
QUANT = {"full": 3, "quant_store": 17, "quant_no_store": 18, "no_quant_no_store": 21}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("validate", "bench", "profile"), required=True)
    parser.add_argument("--variants", default="16,19,20")
    parser.add_argument("--shapes", default="512,2048,8192")
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    engine = Kernels()
    baseline = Kernels(os.environ["FFN_BASELINE_LIBRARY"])
    output = {"status": "pass", "mode": args.mode, "variants": VARIANTS,
              "sha256": hashlib.sha256(Path(os.environ["FFN_LIBRARY"]).read_bytes()).hexdigest(),
              "device": str(torch.cuda.get_device_properties())}
    if args.mode == "validate":
        cases = [(17, 128, 128), (129, 256, 256), (129, 128, 12288), (1, 32896, 128)]
        for m, d, n in cases:
            tensors, _, _ = inputs(m, d, n)
            results = []
            for variant in VARIANTS.values():
                raw = torch.full((m * n + 256,), 0x55, dtype=torch.uint8, device="cuda")
                q = raw[128:-128].view(torch.float8_e4m3fn).reshape(m, n)
                scale = torch.full((m, n // 128), -1234., device="cuda")
                debug = [torch.full((m, n), -1234., device="cuda") for _ in range(3)]
                engine.fused(tensors, q, scale, variant, debug)
                results.append((raw, scale, debug))
            torch.cuda.synchronize()
            for raw, scale, debug in results:
                assert bool((raw == 0x55).all()) and bool((scale == -1234).all())
                assert bool((debug[2] == -1234).all())
                assert all(torch.equal(debug[i], results[0][2][i]) for i in (0, 1))
            quant_results = []
            for current, variant in [(baseline, 3)] + [(engine, v) for v in QUANT.values()]:
                raw = torch.full((m * n + 256,), 0x55, dtype=torch.uint8, device="cuda")
                q = raw[128:-128].view(torch.float8_e4m3fn).reshape(m, n)
                scale = torch.full((m, n // 128), -1234., device="cuda")
                debug = [torch.full((m, n), -1234., device="cuda") for _ in range(3)]
                current.fused(tensors, q, scale, variant, debug)
                quant_results.append((raw, scale, debug))
            torch.cuda.synchronize()
            for index, (raw, scale, debug) in enumerate(quant_results):
                if index < 3:
                    assert torch.equal(raw, quant_results[0][0]) and torch.equal(scale, quant_results[0][1])
                else:
                    assert bool((raw == 0x55).all()) and bool((scale == -1234).all())
                assert all(torch.equal(debug[i], quant_results[0][2][i]) for i in (0, 1, 2))
            print("CHECK", [m, d, n], "PASS", flush=True)
        output["cases"] = cases
    elif args.mode == "bench":
        output["benchmarks"] = []
        shapes = [int(m) for m in args.shapes.split(",")]
        assert shapes and all(m in (512, 2048, 8192) for m in shapes)
        assert 1 <= args.rounds <= 10
        for m in shapes:
            d, n = 4096, 12288
            tensors, _, _ = inputs(m, d, n)
            funcs, allocations = {}, {}
            for name, variant in {**VARIANTS, **QUANT}.items():
                q = torch.empty((m, n), dtype=torch.float8_e4m3fn, device="cuda")
                s = torch.empty((m, n // 128), device="cuda")
                allocations[name] = (q, s)
                funcs[name] = lambda v=variant, q=q, s=s: engine.fused(tensors, q, s, v)
            stats = timing(funcs, rounds=args.rounds, samples=16, repeats=5)
            output["benchmarks"].append({"shape": [m, d, n], "timing": stats})
            print("BENCH", m, {k: round(v["median_us"], 3) for k, v in stats.items()}, flush=True)
            del tensors, funcs, allocations
            torch.cuda.empty_cache()
    else:
        m, d, n = 2048, 4096, 12288
        tensors, _, _ = inputs(m, d, n)
        q = torch.empty((m, n), device="cuda", dtype=torch.float8_e4m3fn)
        s = torch.empty((m, n // 128), device="cuda")
        ids = [int(v) for v in args.variants.split(",")]
        assert ids and all(v in (*VARIANTS.values(), *QUANT.values()) for v in ids)
        for v in ids:
            for _ in range(3):
                engine.fused(tensors, q, s, v)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for v in ids:
                torch.cuda.nvtx.range_push("scale_pipeline_v" + str(v))
                engine.fused(tensors, q, s, v)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
        finally:
            torch.cuda.profiler.stop()
        output["shape"] = [m, d, n]
        output["profiled_variants"] = ids
    Path("/tmp/profile.scale-pipeline-" + args.mode + ".json").write_text(json.dumps(output, indent=2) + "\n")
    print("PASS", args.mode, flush=True)


if __name__ == "__main__":
    main()
