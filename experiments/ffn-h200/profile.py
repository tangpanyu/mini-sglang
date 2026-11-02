"""Small bounded workloads for sanitizer and Nsight; not timing results."""

import argparse
import json
import os
from pathlib import Path

import torch
from bench import Kernels, inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sanitize", "ncu", "trace", "silu", "compare"], required=True)
    p.add_argument("--output", default="/tmp/result.json")
    args = p.parse_args()
    k = Kernels()
    rows = []
    if args.mode == "sanitize":
        cases = [(129, 256, 256, v) for v in range(k.variant_count)] + [
            (257, 128, 12288, 3),
            (1025, 256, 2176, 3),
            (129, 384, 256, 3),
            (129, 4096, 256, 3),
            (129, 8192, 256, 3),
            (3, 32896, 128, 3),  # Check the shared weight-scale chunk rollover.
        ]
        for v in range(4, k.variant_count):
            cases.extend([(257, 128, 12288, v), (1025, 256, 2176, v),
                          (129, 4096, 256, v), (129, 8192, 256, v)])
        for m, d, n, v in cases:
            ts, _, _ = inputs(m, d, n, zero=True)
            raw = torch.full((m * n + 256,), 0x55, device="cuda", dtype=torch.uint8)
            q = raw[128:-128].view(torch.float8_e4m3fn).reshape(m, n)
            s = torch.full((m, n // 128), float("nan"), device="cuda")
            k.fused(ts, q, s, v)
            torch.cuda.synchronize()
            assert bool((q.float() == 0).all() and torch.isfinite(s).all())
            assert bool((raw[:128] == 0x55).all() and (raw[-128:] == 0x55).all())
            rows.append({"m": m, "d": d, "n": n, "variant": v, "status": "pass"})
    elif args.mode in ("silu", "compare"):
        ts, _, _ = inputs(2048, 4096, 12288)
        q = torch.empty(2048, 12288, device="cuda", dtype=torch.float8_e4m3fn)
        s = torch.empty(2048, 96, device="cuda")
        old = Kernels(os.environ["FFN_PREVIOUS_LIBRARY"])
        paths = ((old, 3), (k, 3))
        if args.mode == "silu":
            paths += ((k, 4), (k, 5))
        for _ in range(2):
            for engine, v in paths:
                engine.fused(ts, q, s, v)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for engine, v in paths:
                engine.fused(ts, q, s, v)
                torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        rows.append({"m": 2048, "variants": [f"{'previous' if engine is old else 'current'}:{v}"
                                             for engine, v in paths],
                     "status": "pass"})
    elif args.mode == "ncu":
        ts, _, _ = inputs(2048, 4096, 12288)
        q = torch.empty(2048, 12288, device="cuda", dtype=torch.float8_e4m3fn)
        s = torch.empty(2048, 96, device="cuda")
        old = Kernels(os.environ["FFN_PREVIOUS_LIBRARY"])
        for _ in range(2):
            for engine, v in ((old, 3), (k, 2), (k, 3)):
                engine.fused(ts, q, s, v)
                torch.cuda.synchronize()
        rows.append(
            {"m": 2048, "variants": ["previous:3", "current:2", "current:3"], "status": "pass"}
        )
    else:
        import deep_gemm

        ts, w, sw = inputs(128, 4096, 12288)
        x, _, _, sx, _, _ = ts
        gu = torch.empty(128, 24576, device="cuda", dtype=torch.bfloat16)
        q = torch.empty(128, 12288, device="cuda", dtype=torch.float8_e4m3fn)
        s = torch.empty(128, 96, device="cuda")
        sxt = torch.empty(32, 128, device="cuda").T
        workspace = torch.empty(2**22, device="cuda", dtype=torch.uint8)
        deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)
        torch.cuda.synchronize()
        for _ in range(3):
            torch.cuda.nvtx.range_push("fused_overlap")
            k.fused(ts, q, s, 3)
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("cutlass_plus_epilogue")
            sxt.copy_(sx)
            k.cutlass(x, w, sxt, sw, gu, workspace, 1)
            k.epi(gu, q, s)
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("deepgemm_plus_epilogue")
            deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)
            k.epi(gu, q, s)
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        rows.append({"m": 128, "deepgemm_version": deep_gemm.__version__, "status": "pass"})
    result = {"status": "pass", "mode": args.mode, "cases": rows}
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
