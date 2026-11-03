"""Validate and time controlled H200 FFN diagnostic variants.

These variants intentionally remove work and are not replacement FFNs. The
existing bench.py timing routine captures the scale transpose and fused kernel.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from bench import Kernels, inputs, timing

VARIANTS = {
    "full": 3,
    "no_quant_store": 9,
    "no_activation_mul_quant_store": 10,
    "no_silu": 12,
    "no_mul": 13,
    "scaled_ffma": 14,
    "scaled_no_ffma": 15,
    "runtime_scale_ffma": 16,
    "quant_checksum_store": 17,
    "quant_checksum_no_store": 18,
}


def run_case(engine, baseline, m, d, n):
    tensors, _, _ = inputs(m, d, n)
    results = {}
    for name, variant in VARIANTS.items():
        raw = torch.full((m * n + 256,), 0x55, device="cuda", dtype=torch.uint8)
        q = raw[128:-128].view(torch.float8_e4m3fn).reshape(m, n)
        scale = torch.full((m, n // 128), -1234.0, device="cuda")
        dbg = [torch.full((m, n), -1234.0, device="cuda") for _ in range(3)]
        engine.fused(tensors, q, scale, variant, dbg)
        results[name] = (raw, scale, dbg)
    raw = torch.full((m * n + 256,), 0x55, device="cuda", dtype=torch.uint8)
    q = raw[128:-128].view(torch.float8_e4m3fn).reshape(m, n)
    scale = torch.full((m, n // 128), -1234.0, device="cuda")
    dbg = [torch.full((m, n), -1234.0, device="cuda") for _ in range(3)]
    baseline.fused(tensors, q, scale, 3, dbg)
    torch.cuda.synchronize()
    reference = (raw, scale, dbg)

    for name, (r, s, debug) in results.items():
        assert bool((r[:128] == 0x55).all() and (r[-128:] == 0x55).all()), name
        if name in ("full", "quant_checksum_store"):
            assert torch.equal(r, reference[0]) and torch.equal(s, reference[1]), name
        else:
            assert bool((r == 0x55).all()) and bool((s == -1234).all()), name
        if name not in ("scaled_no_ffma", "runtime_scale_ffma"):
            assert torch.equal(debug[0], reference[2][0]), (name, "gate")
            assert torch.equal(debug[1], reference[2][1]), (name, "up")
        if name in ("full", "quant_checksum_store", "quant_checksum_no_store", "no_quant_store"):
            assert torch.equal(debug[2], reference[2][2]), (name, "H")

    g, u = reference[2][:2]
    expected_no_silu = (g.clamp(max=10) * u.clamp(-10, 10)).to(torch.bfloat16).float()
    assert torch.equal(results["no_silu"][2][2], expected_no_silu), "no SiLU formula"
    x = g.clamp(max=10)
    expected_no_mul = (x / (1 + torch.exp(-x))).to(torch.bfloat16).float()
    assert torch.allclose(results["no_mul"][2][2], expected_no_mul, rtol=0.008, atol=0.0001), "no multiply formula"
    for name in ("no_activation_mul_quant_store", "scaled_ffma", "scaled_no_ffma", "runtime_scale_ffma"):
        assert bool((results[name][2][2] == -1234).all()), name

    # V15 keeps only the last raw K=128 WGMMA result. Compare it with V14 on a
    # physically contiguous one-group input and unit scales.
    x, wg, wu, sx, sg, su = tensors
    last = (x[:, -128:].contiguous(), wg[:, -128:].contiguous(), wu[:, -128:].contiguous(),
            torch.ones((m, 1), device="cuda"), torch.ones((n // 128, 1), device="cuda"),
            torch.ones((n // 128, 1), device="cuda"))
    last_dbg = [torch.empty((m, n), device="cuda") for _ in range(3)]
    baseline_out = torch.empty((m, n), device="cuda", dtype=torch.float8_e4m3fn)
    baseline_scale = torch.empty((m, n // 128), device="cuda")
    engine.fused(last, baseline_out, baseline_scale, 14, last_dbg)
    torch.cuda.synchronize()
    assert all(torch.equal(results["scaled_no_ffma"][2][i], last_dbg[i]) for i in (0, 1)), "last K"

    # V16 uses the runtime limit (10) as its scale. V14 with sx=10 and sw=1
    # performs the same FP32 operations and gives the same G/U.
    constant = (x, wg, wu, torch.full_like(sx, 10), torch.ones_like(sg), torch.ones_like(su))
    const_out = []
    for v in (14, 16):
        debug = [torch.empty((m, n), device="cuda") for _ in range(3)]
        engine.fused(constant, baseline_out, baseline_scale, v, debug)
        const_out.append(debug)
    torch.cuda.synchronize()
    assert all(torch.equal(const_out[0][i], const_out[1][i]) for i in (0, 1)), "runtime scale"
    print("CHECK", [m, d, n], "PASS", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("validate", "sanity", "bench", "profile"), required=True)
    parser.add_argument("--variants", default="")
    parser.add_argument("--shapes", default="512,2048,8192")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    engine = Kernels()
    baseline = Kernels(os.environ["FFN_BASELINE_LIBRARY"])
    output = {"status": "pass", "mode": args.mode, "variants": VARIANTS,
              "sha256": {k: hashlib.sha256(Path(os.environ[k]).read_bytes()).hexdigest()
                         for k in ("FFN_LIBRARY", "FFN_BASELINE_LIBRARY")},
              "device": str(torch.cuda.get_device_properties())}
    if args.mode in ("validate", "sanity"):
        cases = [(129, 128, 12288)] if args.mode == "sanity" else [
            (17, 128, 128), (129, 256, 256), (129, 128, 12288), (129, 512, 256)]
        for case in cases:
            run_case(engine, baseline, *case)
        output["cases"] = cases
    elif args.mode == "bench":
        output["benchmarks"] = []
        shapes = [int(m) for m in args.shapes.split(",")]
        assert shapes and all(m in (512, 2048, 8192) for m in shapes)
        assert 1 <= args.rounds <= 10
        for m in shapes:
            d, n = 4096, 12288
            tensors, _, _ = inputs(m, d, n)
            allocations, funcs = {}, {}
            for name, variant in VARIANTS.items():
                q = torch.empty((m, n), device="cuda", dtype=torch.float8_e4m3fn)
                scale = torch.empty((m, n // 128), device="cuda")
                allocations[name] = (q, scale)
                funcs[name] = lambda v=variant, q=q, s=scale: engine.fused(tensors, q, s, v)
            q = torch.empty((m, n), device="cuda", dtype=torch.float8_e4m3fn)
            scale = torch.empty((m, n // 128), device="cuda")
            allocations["original"] = (q, scale)
            funcs["original"] = lambda q=q, s=scale: baseline.fused(tensors, q, s, 3)
            q2 = torch.empty_like(q)
            scale2 = torch.empty_like(scale)
            allocations["original_no_cross_tile_overlap"] = (q2, scale2)
            funcs["original_no_cross_tile_overlap"] = lambda q=q2, s=scale2: baseline.fused(tensors, q, s, 2)
            stats = timing(funcs, rounds=args.rounds, samples=16, repeats=5)
            output["benchmarks"].append({"shape": [m, d, n], "timing": stats})
            print("BENCH", m, {k: round(v["median_us"], 3) for k, v in stats.items()}, flush=True)
            del allocations, funcs, tensors
            torch.cuda.empty_cache()
    else:
        ids = [int(v) for v in args.variants.split(",") if v]
        assert ids and all(v in VARIANTS.values() for v in ids)
        m, d, n = 2048, 4096, 12288
        tensors, _, _ = inputs(m, d, n)
        q = torch.empty((m, n), device="cuda", dtype=torch.float8_e4m3fn)
        scale = torch.empty((m, n // 128), device="cuda")
        for v in ids:
            for _ in range(3):
                engine.fused(tensors, q, scale, v)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for v in ids:
                torch.cuda.nvtx.range_push("ablation_v" + str(v))
                engine.fused(tensors, q, scale, v)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
        finally:
            torch.cuda.profiler.stop()
        output["profiled_variants"] = ids
        output["shape"] = [m, d, n]
    path = Path("/tmp/profile.ablation-" + args.mode + ".json")
    path.write_text(json.dumps(output, indent=2) + "\n")
    print("PASS", args.mode, flush=True)


if __name__ == "__main__":
    main()
