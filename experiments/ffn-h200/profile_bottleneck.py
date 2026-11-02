"""Profile the current fused paths and matched GEMM/epilogue baselines."""

import hashlib
import json
import os
from pathlib import Path

import deep_gemm
import torch
from bench import Kernels, inputs


def main():
    m, d, n = 2048, 4096, 12288
    kernels = Kernels()
    tensors, w, sw = inputs(m, d, n)
    x, _, _, sx, _, _ = tensors
    gu = torch.empty(m, 2 * n, dtype=torch.bfloat16, device="cuda")
    q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.empty(m, n // 128, device="cuda")
    sxt = torch.empty(d // 128, m, device="cuda").T
    workspace = torch.empty(2**22, dtype=torch.uint8, device="cuda")

    def deepgemm():
        deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)
        kernels.epi(gu, q, scale)

    def cutlass():
        sxt.copy_(sx)
        kernels.cutlass(x, w, sxt, sw, gu, workspace, 1)
        kernels.epi(gu, q, scale)

    paths = {
        "current_variant_2": lambda: kernels.fused(tensors, q, scale, 2),
        "current_variant_3": lambda: kernels.fused(tensors, q, scale, 3),
        "deepgemm_plus_epilogue": deepgemm,
        "cutlass_m256_plus_epilogue": cutlass,
    }
    # Input generation, JIT, and warmup stay outside the profiling range.
    for fn in paths.values():
        for _ in range(2):
            fn()
        torch.cuda.synchronize()

    torch.cuda.profiler.start()
    try:
        for name, fn in paths.items():
            torch.cuda.nvtx.range_push(name)
            try:
                fn()
                torch.cuda.synchronize()
            finally:
                torch.cuda.nvtx.range_pop()
    finally:
        torch.cuda.profiler.stop()

    result = {
        "status": "pass",
        "mode": "bottleneck",
        "shape": [m, d, n],
        "paths": list(paths),
        "device": str(torch.cuda.get_device_properties(0)),
        "binary_sha256": {
            key: hashlib.sha256(Path(os.environ[key]).read_bytes()).hexdigest()
            for key in ("FFN_LIBRARY", "CUTLASS_LIBRARY", "FFN_PREVIOUS_LIBRARY")
        },
        "note": "Profiling only; use bench.py CUDA Graph results for latency comparisons.",
    }
    Path("/tmp/result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
