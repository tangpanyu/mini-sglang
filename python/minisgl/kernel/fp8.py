"""Functional SM90+ FP8 Tensor Core kernels, without autotuning/performance claims."""

import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl


@tr.jit
def _quant(X, Q, S, K: tl.constexpr, G: tl.constexpr):
    row, group = tl.program_id(0), tl.program_id(1)
    k = group * 128 + tl.arange(0, 128)
    x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), 0), 1e-10) / 448.0
    q = tl.minimum(tl.maximum(x / s, -448.0), 448.0)
    tl.store(Q + row * K + k, q, k < K)
    tl.store(S + row * G + group, s)


@tr.jit
def _mm(
    A,
    B,
    SA,
    SB,
    Y,
    IDS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ROUTED: tl.constexpr,
    REPEAT: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 64,
):
    # Routed mode handles one token/expert pair, with padded Tensor Core rows.
    # It keeps expert weights compressed and avoids Python routing synchronization.
    pid, pn = tl.program_id(0), tl.program_id(1)
    mi = tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    if ROUTED:
        source = pid // REPEAT
        m = tl.full((BM,), source, tl.int32)
        valid_m = mi == 0
        expert = tl.load(IDS + pid)
        b_base = expert * N * K
        sb_base = expert * tl.cdiv(N, 128) * tl.cdiv(K, 128)
    else:
        m = pid * BM + mi
        valid_m = m < M
        b_base = 0
        sb_base = 0
    acc = tl.full((BM, BN), 0, tl.float32)
    for group in range(tl.cdiv(K, 128)):
        k = group * 128 + tl.arange(0, 128)
        a = tl.load(A + m[:, None] * K + k[None, :], valid_m[:, None] & (k[None, :] < K), 0.0)
        b = tl.load(
            B + b_base + n[None, :] * K + k[:, None], (n[None, :] < N) & (k[:, None] < K), 0.0
        )
        sa = tl.load(SA + m * tl.cdiv(K, 128) + group, valid_m, 0)
        sb = tl.load(SB + sb_base + (n // 128) * tl.cdiv(K, 128) + group, n < N, 0)
        dot = tl.dot(a, b, out_dtype=tl.float32, max_num_imprecise_acc=0)
        acc += dot * sa[:, None] * sb[None, :]
    if ROUTED:
        out = pid + mi
    else:
        out = m
    tl.store(Y + out[:, None] * N + n[None, :], acc, valid_m[:, None] & (n[None, :] < N))


def quantize(x):
    x = x.contiguous()
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty((len(x), tr.cdiv(x.shape[1], 128)), device=x.device, dtype=torch.float32)
    if x.numel():
        _quant[(len(x), s.shape[1])](x, q, s, x.shape[1], s.shape[1], num_warps=4)
    return q, s


def linear(x, weight, scale, output_dtype=None):
    q, s = quantize(x)
    out = torch.empty((len(x), len(weight)), device=x.device, dtype=output_dtype or x.dtype)
    if len(x):
        _mm[(tr.cdiv(len(x), 16), tr.cdiv(len(weight), 64))](
            q,
            weight.contiguous(),
            s,
            scale.contiguous(),
            out,
            q,
            len(x),
            len(weight),
            x.shape[1],
            False,
            1,
            num_warps=4,
        )
    return out


def experts(x, gate_up, down, gate_scale, down_scale, indices, weights, limit, output_dtype=None):
    ids = indices.contiguous().flatten()
    pairs, topk, mid = ids.numel(), indices.shape[1], down.shape[-1]
    if pairs == 0:
        return torch.zeros_like(x, dtype=output_dtype or x.dtype)
    q, s = quantize(x)
    gu = torch.empty((pairs, 2 * mid), device=x.device, dtype=x.dtype)
    # Routed bounds come from the pair grid and mi == 0; M is unused in that
    # branch. A fixed value avoids recompiling identical code for every EP
    # receive count. Dense linear calls still need their actual M tail bound.
    _mm[(pairs, tr.cdiv(2 * mid, 64))](
        q, gate_up, s, gate_scale, gu, ids, 0, 2 * mid, x.shape[1], True, topk, num_warps=4
    )
    g, u = gu.chunk(2, -1)
    activation = F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)
    q, s = quantize(activation)
    y = torch.empty((pairs, x.shape[1]), device=x.device, dtype=output_dtype or x.dtype)
    _mm[(pairs, tr.cdiv(x.shape[1], 64))](
        q, down, s, down_scale, y, ids, 0, x.shape[1], mid, True, 1, num_warps=4
    )
    return (
        (y.reshape(len(x), topk, -1).float() * weights[:, :, None])
        .sum(1)
        .to(output_dtype or x.dtype)
    )


def unquantized_linear_fp32(x, weight):
    """BF16 row-parallel partials retained in FP32 before the TP collective.

    In a mixed FP8 model, early BF16 partial rounding can perturb the next
    dynamic quantization scale. This computes BF16 dots, without FP8 casting.
    """
    x, weight = x.contiguous(), weight.contiguous()
    groups = tr.cdiv(x.shape[1], 128)
    sa = torch.ones((len(x), groups), device=x.device, dtype=torch.float32)
    sb = torch.ones((tr.cdiv(len(weight), 128), groups), device=x.device, dtype=torch.float32)
    out = torch.empty((len(x), len(weight)), device=x.device, dtype=torch.float32)
    if len(x):
        _mm[(tr.cdiv(len(x), 16), tr.cdiv(len(weight), 64))](
            x, weight, sa, sb, out, x, len(x), len(weight), x.shape[1], False, 1, num_warps=4
        )
    return out
