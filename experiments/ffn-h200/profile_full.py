"""Profile only the current fused FFN and DeepGEMM's main GEMM kernel."""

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
    q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.empty(m, n // 128, dtype=torch.float32, device="cuda")
    gu = torch.empty(m, 2 * n, dtype=torch.bfloat16, device="cuda")

    def fused_ffn():
        kernels.fused(tensors, q, scale, 3)

    def deepgemm():
        deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)

    paths = (("current_ffn_variant_3", fused_ffn), ("deepgemm_gemm", deepgemm))
    # Generation, DeepGEMM JIT, and warmup are outside the profiling range.
    for name, fn in paths:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()

    torch.cuda.profiler.start()
    try:
        for name, fn in paths:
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
        "mode": "full",
        "shape_m_d_intermediate": [m, d, n],
        "paths": [name for name, _ in paths],
        "device": str(torch.cuda.get_device_properties(0)),
        "ffn_binary_sha256": hashlib.sha256(Path(os.environ["FFN_LIBRARY"]).read_bytes()).hexdigest(),
        "ffn_source_sha256": hashlib.sha256(Path("/experiment/ffn.cu").read_bytes()).hexdigest(),
        "note": "FFN includes activation and quantization; DeepGEMM records only the GEMM. Not an end-to-end latency comparison.",
    }
    Path("/tmp/result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
