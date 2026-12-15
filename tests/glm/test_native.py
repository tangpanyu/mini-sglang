import pytest
import torch
from minisgl.kvcache.glm_pool import GlmPool
from minisgl.layers import glm_ops as ops
from minisgl.models.glm5_flash import Experts, Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig

from .helpers import forward_chunks, run_tokens

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@torch.inference_mode()
def test_native_kda_conv_mhc_moe():
    torch.manual_seed(19)
    dtype = torch.bfloat16
    q, k, v = [torch.randn(1, 2, 128, device="cuda", dtype=dtype) * 0.1 for _ in range(3)]
    g = torch.randn_like(q).float().sigmoid() * -5
    beta = torch.randn(1, 2, device="cuda", dtype=dtype).sigmoid()
    state = torch.randn(2, 128, 128, device="cuda") * 0.01
    a, b = state.clone(), state.clone()
    expected = ops.kda(q, k, v, g, beta, a)
    actual = ops.kda(q, k, v, g, beta, b, True)
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.003)
    torch.testing.assert_close(a, b, rtol=0.03, atol=0.003)
    x = torch.randn(5, 48, device="cuda", dtype=dtype)
    hist = torch.randn(48, 3, device="cuda", dtype=dtype)
    w = torch.randn(48, 1, 4, device="cuda")
    a, b = hist.clone(), hist.clone()
    torch.testing.assert_close(
        ops.short_conv(x, a, w), ops.short_conv(x, b, w, True), rtol=0.02, atol=0.02
    )
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    c = GlmConfig(hidden_size=32)
    residual = torch.randn(5, 4, 32, device="cuda", dtype=dtype)
    fn = torch.randn(24, 128, device="cuda") * 0.02
    scale = torch.ones(3, device="cuda") * 0.1
    base = torch.randn(24, device="cuda") * 0.1
    a = ops.mhc_pre(residual, fn, scale, base, c)
    b = ops.mhc_pre(residual, fn, scale, base, c, True)
    for ref, out in zip(a, b):
        torch.testing.assert_close(ref, out, rtol=0.01, atol=0.002)
    torch.testing.assert_close(
        ops.mhc_post(a[0], residual, a[1], a[2]),
        ops.mhc_post(a[0], residual, a[1], a[2], True),
        rtol=0.01,
        atol=0.01,
    )
    expert = Experts(c, 0, 1).to(device="cuda", dtype=dtype)
    for p in expert.parameters():
        p.normal_(0, 0.1)
    x = torch.randn(5, 32, device="cuda", dtype=dtype)
    indices = torch.tensor([[0, 1], [1, 3], [2, 3], [0, 2], [1, 2]], device="cuda")
    weights = torch.rand(5, 2, device="cuda")
    torch.testing.assert_close(
        expert(x, indices, weights, False), expert(x, indices, weights, True), rtol=0.04, atol=0.02
    )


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


@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9,
    reason="Hopper TileLang path",
)
@torch.inference_mode()
def test_hopper_sparse_and_full_tiny(tmp_path):
    torch.manual_seed(31)
    q = torch.randn(5, 8, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    latent = torch.randn(65, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    loc = torch.tensor(
        [[0, 2, 4, -1], [1, 4, 9, -1], [2, 8, 20, 21], [6, 7, 31, -1], [9, 10, 63, 64]],
        device="cuda",
        dtype=torch.int32,
    )
    torch.testing.assert_close(
        ops.sparse_attention(q, latent, loc, 0.0625),
        ops.sparse_attention(q, latent, loc, 0.0625, True),
        rtol=0.03,
        atol=0.003,
    )
    from minisgl.models.glm_weight import create_glm_fixture

    model = create_glm_fixture(tmp_path).cuda()
    ids = torch.arange(65) % model.config.vocab_size
    ref, ref_pool = run_tokens(model, ids, [64, 1])
    actual, pool = run_tokens(model, ids, [64, 1], "native")
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, ref, rtol=0.05, atol=0.025)
    torch.testing.assert_close(pool.recurrent, ref_pool.recurrent, rtol=0.05, atol=0.004)
    torch.testing.assert_close(pool.conv, ref_pool.conv, rtol=0.05, atol=0.01)
    torch.testing.assert_close(
        pool.index_keys[:, :16], ref_pool.index_keys[:, :16], rtol=0.05, atol=0.03
    )


@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9,
    reason="Hopper TileLang path",
)
@torch.inference_mode()
def test_hopper_pruned_dsa():
    c = GlmConfig(
        num_layers=1,
        layer_types=("deepseek_sparse_attention",),
        mlp_layer_types=("dense",),
        index_topk=8,
    )
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(c)
    finally:
        torch.set_default_dtype(old)
    model.initialize_dummy("cuda")
    ids = torch.arange(129) % c.vocab_size
    # Use the same non-contiguous physical slots for whole and chunked prefill.
    size = len(ids) + 8
    table = torch.randperm(size, generator=torch.Generator().manual_seed(17)).cuda()[None]

    def evaluate(chunks, backend):
        pool = GlmPool(c, size, 1, table.device, torch.bfloat16, model.tp_size)
        state = pool.allocate()
        logits = forward_chunks(model, ids, chunks, backend, pool, state, table)
        return logits.cpu(), pool.index_keys[:, state.index_slots].cpu()

    ref, ref_index = evaluate([129], "reference")
    actual, index = evaluate([63, 1, 1, 62, 1, 1], "native")
    torch.testing.assert_close(actual, ref, rtol=0.05, atol=0.025)
    torch.testing.assert_close(index, ref_index, rtol=0, atol=0)
