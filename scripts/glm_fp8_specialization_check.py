"""Compare routed kernels with real versus unused constant M, including PTX."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import triton
from minisgl.kernel.fp8 import _mm
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def check(output, native=False):
    if native and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9):
        raise RuntimeError("Native verification requires SM90+")
    rows = []
    for count, n, k, repeat, dtype in [
        (3, 256, 128, 2, torch.bfloat16),
        (7, 256, 128, 1, torch.float32),
        (3, 4096, 4096, 1, torch.bfloat16),
        (3, 4096, 2048, 1, torch.float32),
    ]:
        constants = {"N": n, "K": k, "ROUTED": True, "REPEAT": repeat, "BM": 16, "BN": 64}
        signature = {
            "A": "*fp8e4nv",
            "B": "*fp8e4nv",
            "SA": "*fp32",
            "SB": "*fp32",
            "Y": "*bf16" if dtype == torch.bfloat16 else "*fp32",
            "IDS": "*i64",
        }
        started = time.perf_counter()
        compiled = [
            triton.compile(
                ASTSource(_mm, signature, constants | {"M": m}),
                target=GPUTarget("cuda", 90, 32),
                options={"num_warps": 4},
            )
            for m in (count, 0)
        ]
        hashes = [hashlib.sha256(c.asm["ptx"].encode()).hexdigest() for c in compiled]
        assert hashes[0] == hashes[1], "Changing unused M changed emitted PTX"
        row = {
            "count": count,
            "N": n,
            "K": k,
            "repeat": repeat,
            "dtype": str(dtype),
            "compile_seconds": time.perf_counter() - started,
            "ptx_sha256": hashes,
            "ptx_identical": True,
            "native_bitwise_equal": None,
        }
        if native:
            torch.manual_seed(41)
            a = (torch.randn(count, k, device="cuda") * 0.1).to(torch.float8_e4m3fn)
            b = (torch.randn(2, n, k, device="cuda") * 0.1).to(torch.float8_e4m3fn)
            sa = torch.ones(count, triton.cdiv(k, 128), device="cuda")
            sb = torch.ones(2, triton.cdiv(n, 128), triton.cdiv(k, 128), device="cuda")
            ids = torch.arange(count * repeat, device="cuda", dtype=torch.int64) % 2
            expected = torch.empty(count * repeat, n, device="cuda", dtype=dtype)
            actual = torch.empty_like(expected)
            for m, target in ((count, expected), (0, actual)):
                _mm[(count * repeat, triton.cdiv(n, 64))](
                    a, b, sa, sb, target, ids, m, n, k, True, repeat, num_warps=4
                )
            torch.cuda.synchronize()
            assert torch.isfinite(actual).all() and torch.equal(actual, expected)
            row["native_bitwise_equal"] = True
        rows.append(row)
    report = {
        "status": "PASS_NATIVE_BITWISE_AND_PTX" if native else "PASS_OFFLINE_PTX_ONLY",
        "rows": rows,
        "model_numerical_acceptance": "NOT_TESTED",
    }
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    check(args.output, args.native)
