import pytest
import torch
from minisgl.layers import glm_ops as ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("length", [1, 3, 4, 5, 63, 64, 65, 127, 128, 129])
@torch.inference_mode()
def test_native_chunk_kda(length):
    torch.manual_seed(23)
    q, k, v = [
        torch.randn(length, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(3)
    ]
    g = torch.randn_like(q).float().sigmoid() * -5
    beta = torch.randn(length, 2, device="cuda", dtype=torch.bfloat16).sigmoid()
    a = torch.zeros(2, 128, 128, device="cuda")
    b = a.clone()
    ref = ops.kda(q, k, v, g, beta, a)
    actual = ops.kda(q, k, v, g, beta, b, True)
    torch.testing.assert_close(actual, ref, rtol=0.04, atol=0.004)
    torch.testing.assert_close(a, b, rtol=0.04, atol=0.004)
