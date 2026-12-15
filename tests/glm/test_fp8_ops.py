import pytest
import torch
import torch.nn.functional as F
from minisgl.layers import fp8
from minisgl.utils.arch import resolve_sm90_backend


def test_auto_never_emulates_fp8_on_cuda(monkeypatch):
    capabilities = {0: (8, 6), 1: (9, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: capabilities[d.index])
    for backend in ("auto", "native"):
        with pytest.raises(ValueError, match="SM90"):
            resolve_sm90_backend(backend, torch.device("cuda:0"))
        assert resolve_sm90_backend(backend, torch.device("cuda:1")) == "native"
    assert resolve_sm90_backend("reference", torch.device("cuda:0")) == "reference"
    assert resolve_sm90_backend("reference", torch.device("cuda:1")) == "reference"
    assert resolve_sm90_backend("auto", torch.device("cpu")) == "reference"
    with pytest.raises(ValueError, match="Unknown backend"):
        resolve_sm90_backend("typo", torch.device("cpu"))


def test_quantization_contract_and_exclusions():
    c = fp8.Fp8Config(("model.layers.2.self_attn", "lm_head", "q_proj"))
    assert fp8.Fp8Config.from_hf(c.to_hf_dict()) == c
    assert c.excludes("model.layers.2.self_attn.q_b_proj")
    assert c.excludes("model.layers.1.self_attn.q_proj")
    assert not c.excludes("model.layers.20.self_attn.q_b_proj")
    for key, value in [
        ("fmt", "e5m2"),
        ("weight_block_size", [64, 128]),
        ("activation_scheme", "static"),
        ("quant_method", "int8"),
    ]:
        raw = c.to_hf_dict()
        raw[key] = value
        with pytest.raises(ValueError, match="Unsupported FP8"):
            fp8.Fp8Config.from_hf(raw)


@pytest.mark.parametrize("shape", [(3, 137, 259), (1, 128, 128), (0, 65, 33)])
def test_linear_reference_block_scales_and_tails(shape):
    m, n, k = shape
    torch.manual_seed(41)
    x = torch.randn(m, k).bfloat16()
    w = torch.randn(n, k) * 0.05
    # Distinct scales in both dimensions catch transposition/broadcast errors.
    w[: min(128, n), : min(128, k)] *= 20
    q, s = fp8.quantize_weight(w)
    aq, sa = fp8.quantize_activation(x)
    expected = torch.zeros(m, n)
    for j in range(n):
        for g in range((k + 127) // 128):
            a = aq[:, g * 128 : (g + 1) * 128].float() * sa[:, g : g + 1]
            b = q[j, g * 128 : (g + 1) * 128].float() * s[j // 128, g]
            expected[:, j] += (a * b).sum(-1)
    actual = fp8.linear(x, q, s, "reference")
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0.008, atol=0.02)
    assert actual.dtype == x.dtype and q.dtype == fp8.DTYPE


def test_zero_activation_and_bad_scale():
    x = torch.zeros(2, 129)
    q, s = fp8.quantize_activation(x)
    assert torch.count_nonzero(q.float()) == 0 and torch.isfinite(s).all() and (s > 0).all()
    w, scale = fp8.quantize_weight(torch.ones(131, 129))
    with pytest.raises(ValueError, match="scale shape"):
        fp8.linear(x, w, scale[:1])
    with pytest.raises(ValueError, match="SM90"):
        fp8.linear(x, w, scale, "native")


def example_moe(device):
    torch.manual_seed(31)
    # Every expert has different weights; one expert receives no tokens.
    x = torch.randn(5, 256, device=device).bfloat16() * 0.1
    gu, gs, down, ds = [], [], [], []
    for i in range(4):
        a, b = fp8.quantize_weight(torch.randn(256, 256, device=device) * (i + 1) * 0.02)
        gu.append(a)
        gs.append(b)
        a, b = fp8.quantize_weight(torch.randn(256, 128, device=device) * (i + 1) * 0.02)
        down.append(a)
        ds.append(b)
    ids = torch.tensor([[2, 0], [1, 2], [0, 1], [2, 1], [1, 0]], device=device)
    scores = torch.rand(5, 2, device=device)
    return x, torch.stack(gu), torch.stack(down), torch.stack(gs), torch.stack(ds), ids, scores


def test_routing_reference_matches_independent_pairs():
    x, gu, dw, gs, ds, ids, scores = example_moe("cpu")
    actual = fp8.experts(x, gu, dw, gs, ds, ids, scores, 1.0, "reference")
    expected = torch.zeros_like(x, dtype=torch.float32)
    for t in range(len(x)):
        for choice in range(ids.shape[1]):
            e = ids[t, choice]
            g, u = fp8.linear(x[t : t + 1], gu[e], gs[e], "reference").chunk(2, -1)
            y = F.silu(g.clamp(max=1.0)) * u.clamp(-1.0, 1.0)
            expected[t] += fp8.linear(y, dw[e], ds[e], "reference")[0].float() * scores[t, choice]
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


HOPPER = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


@pytest.mark.skipif(not HOPPER, reason="SM90+ FP8 Tensor Cores required")
@pytest.mark.parametrize("shape", [(1, 256, 384), (37, 137, 259), (65, 512, 128), (0, 128, 128)])
def test_native_linear(shape):
    m, n, k = shape
    torch.manual_seed(19)
    x = torch.randn(m, k, device="cuda").bfloat16() * 0.2
    q, s = fp8.quantize_weight(torch.randn(n, k, device="cuda") * 0.1)
    out = fp8.linear(x, q, s, "native")
    ref = fp8.linear(x, q, s, "reference")
    torch.testing.assert_close(out, ref, rtol=0.016, atol=0.008)


@pytest.mark.skipif(not HOPPER, reason="SM90+ FP8 Tensor Cores required")
def test_native_moe():
    args = example_moe("cuda")
    actual = fp8.experts(*args, 1.0, "native")
    ref = fp8.experts(*args, 1.0, "reference")
    torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.008)


@pytest.mark.skipif(not HOPPER, reason="SM90+ Tensor Cores required")
def test_fp32_partials_for_tp():
    from minisgl.kernel.fp8 import unquantized_linear_fp32

    torch.manual_seed(112)
    x = torch.randn(7, 384, device="cuda").bfloat16() * 0.1
    w = torch.randn(256, 384, device="cuda").bfloat16() * 0.1
    out = unquantized_linear_fp32(x, w)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, F.linear(x.float(), w.float()), rtol=1e-4, atol=1e-5)
    q, s = fp8.quantize_weight(w)
    out = fp8.linear(x, q, s, "native", output_dtype=torch.float32)
    ref = fp8.linear(x, q, s, "reference", output_dtype=torch.float32)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, rtol=0.016, atol=0.008)
    args = example_moe("cuda")
    out = fp8.experts(*args, 1.0, "native", output_dtype=torch.float32)
    ref = fp8.experts(*args, 1.0, "reference", output_dtype=torch.float32)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, rtol=0.016, atol=0.008)
