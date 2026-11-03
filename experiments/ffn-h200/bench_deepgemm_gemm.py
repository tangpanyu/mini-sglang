"""Time DeepGEMM scale preparation + GEMM and matched FFN diagnostics.

This uses the same FP8 inputs and graph timing helper as the FFN benchmarks.
The custom no-epilogue diagnostic intentionally does not write its GEMM output;
DeepGEMM writes a complete BF16 gate/up tensor, so their work is not identical.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import deep_gemm
import torch

from bench import Kernels, inputs, metrics, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bench", "profile"), default="bench")
    args = parser.parse_args()
    m, d, n = 2048, 4096, 12288
    tensors, w, sw = inputs(m, d, n)
    x, _, _, sx, _, _ = tensors
    diagnostic = Kernels()
    original = Kernels(os.environ["FFN_BASELINE_LIBRARY"])

    gu = torch.empty((m, 2 * n), dtype=torch.bfloat16, device="cuda")
    out = torch.full((m, n), 0x55, dtype=torch.uint8, device="cuda")
    out_fp8 = out.view(torch.float8_e4m3fn)
    scale = torch.full((m, n // 128), -1234.0, dtype=torch.float32, device="cuda")
    debug_g = torch.empty((m, n), dtype=torch.float32, device="cuda")
    debug_u = torch.empty_like(debug_g)

    def deepgemm_gemm():
        # sx is row-major: DeepGEMM must prepare its TMA-compatible scale layout.
        deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)

    # Keep numerical validation outside the benchmark: diagnostic debug outputs
    # are BF16-rounded FP32 and the measured diagnostic passes null pointers.
    deepgemm_gemm()
    diagnostic.fused(tensors, out_fp8, scale, 10, [debug_g, debug_u, None])
    torch.cuda.synchronize()
    checks = {
        "gate": metrics(debug_g, gu[:, :n]),
        "up": metrics(debug_u, gu[:, n:]),
        "diagnostic_output_untouched": bool((out == 0x55).all() and (scale == -1234).all()),
    }
    for name in ("gate", "up"):
        assert checks[name]["finite"] and checks[name]["nrmse"] < 0.02, (name, checks[name])
    assert checks["diagnostic_output_untouched"], checks
    del debug_g, debug_u

    # Verify graph replay observes changed SX, and save graph nodes when the
    # CUDA debug-dump API is available. Mutating input is not part of timing.
    graph = torch.cuda.CUDAGraph()
    graph.enable_debug_mode()
    with torch.cuda.graph(graph):
        deepgemm_gemm()
    graph.replay()
    normal = gu[0, :128].clone()
    original_sx = sx.clone()
    sx.mul_(2.0)
    graph.replay()
    changed = gu[0, :128].clone()
    sx.copy_(original_sx)
    graph.replay()
    restored = gu[0, :128].clone()
    torch.cuda.synchronize()
    checks["graph_scale_changed_output"] = bool((normal != changed).any())
    checks["graph_scale_restore_bitwise"] = bool(torch.equal(normal, restored))
    assert checks["graph_scale_changed_output"] and checks["graph_scale_restore_bitwise"], checks
    try:
        graph.debug_dump("/tmp/profile.deepgemm-gemm-graph.dot")
        checks["graph_dump"] = "saved"
    except (RuntimeError, OSError) as exc:
        checks["graph_dump"] = str(exc)
    del graph, original_sx

    deep_out = torch.empty_like(out_fp8)
    deep_scale = torch.empty_like(scale)

    def deepgemm_full():
        deepgemm_gemm()
        original.epi(gu, deep_out, deep_scale)

    # Full path validation is approximate across backends, with the same bound
    # as the project's existing full FFN benchmark.
    deepgemm_full()
    original.fused(tensors, out_fp8, scale, 3)
    deep_dequant = deep_out.float() * deep_scale.repeat_interleave(128, dim=1)
    original_dequant = out_fp8.float() * scale.repeat_interleave(128, dim=1)
    checks["full_dequant"] = metrics(deep_dequant, original_dequant)
    assert checks["full_dequant"]["finite"] and checks["full_dequant"]["nrmse"] < 0.02, checks
    del deep_dequant, original_dequant

    functions = {
        "our_gemm_scale_no_output": lambda: diagnostic.fused(tensors, out_fp8, scale, 10),
        "our_full_front_half": lambda: original.fused(tensors, out_fp8, scale, 3),
        "deepgemm_scale_and_gemm": deepgemm_gemm,
        "deepgemm_scale_gemm_epilogue": deepgemm_full,
    }
    if args.mode == "profile":
        # Both scale-layout kernels are inside the profiling range. Keep input
        # generation, JIT, correctness checks, and SiLU/quantization outside it.
        selected = ("deepgemm_scale_and_gemm", "our_gemm_scale_no_output")
        for name in selected:
            for _ in range(2):
                functions[name]()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for name in selected:
                torch.cuda.nvtx.range_push(name)
                try:
                    functions[name]()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.nvtx.range_pop()
        finally:
            torch.cuda.profiler.stop()
        stats = {}
    else:
        selected = tuple(functions)
        stats = timing(functions, rounds=7, samples=16, repeats=5)
    result = {
        "status": "pass",
        "mode": args.mode,
        "paths": list(selected),
        "shape_m_d_i": [m, d, n],
        "device": str(torch.cuda.get_device_properties()),
        "deepgemm_version": deep_gemm.__version__,
        "sx_shape": list(sx.shape),
        "sx_stride": list(sx.stride()),
        "checks": checks,
        "timing": stats,
        "binary_sha256": {
            key: hashlib.sha256(Path(os.environ[key]).read_bytes()).hexdigest()
            for key in ("FFN_LIBRARY", "FFN_BASELINE_LIBRARY", "CUTLASS_LIBRARY")
        },
        "note": (
            "CUDA Graph includes each path's input scale preparation. DeepGEMM "
            "writes BF16 G/U; our no-epilogue diagnostic writes no G/U. "
            "Times exclude initial input generation and static weight concatenation."
        ),
    }
    Path(f"/tmp/profile.deepgemm-gemm-{args.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print("CHECKS", json.dumps(checks), flush=True)
    if stats:
        print("BENCH", {key: round(value["median_us"], 3) for key, value in stats.items()}, flush=True)
    print("PASS", args.mode, flush=True)


if __name__ == "__main__":
    main()
