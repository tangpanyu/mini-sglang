import pytest
import triton
from minisgl.kernel.fp8 import _mm
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@pytest.mark.parametrize(
    "count,n,k,repeat,dtype",
    [
        (3, 256, 128, 2, "*bf16"),
        (7, 256, 128, 1, "*fp32"),
        (3, 4096, 4096, 1, "*bf16"),
        (3, 4096, 2048, 1, "*fp32"),
    ],
)
def test_unused_routed_row_count_preserves_sm90_ptx(count, n, k, repeat, dtype):
    signature = {
        "A": "*fp8e4nv",
        "B": "*fp8e4nv",
        "SA": "*fp32",
        "SB": "*fp32",
        "Y": dtype,
        "IDS": "*i64",
    }
    constants = {"N": n, "K": k, "ROUTED": True, "REPEAT": repeat, "BM": 16, "BN": 64}

    def ptx(rows):
        source = ASTSource(_mm, signature, constants | {"M": rows})
        kernel = triton.compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4})
        return kernel.asm["ptx"]

    # The grid determines the number of routed pairs. M only bounds dense rows.
    assert ptx(count) == ptx(0)
