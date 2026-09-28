"""Small inference-only Triton operators for GLM state and mHC mixing."""

import torch
import triton as tr
import triton.language as tl


def sinkhorn(mixes, scale, base, eps, iters):
    from .mhc_sglang import _hc_split_sinkhorn_triton

    pre, post, comb = _hc_split_sinkhorn_triton(mixes[None], scale, base, 4, iters, eps)
    return pre[0], post[0], comb[0]


@tr.jit
def _post(Y, R, P, C, O, H: tl.constexpr, BLOCK: tl.constexpr):
    t, j = tl.program_id(0), tl.program_id(1)
    h = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(Y + t * H + h, h < H, 0).to(tl.float32) * tl.load(P + t * 4 + j)
    for i in range(4):
        val += tl.load(C + t * 16 + i * 4 + j) * tl.load(R + (t * 4 + i) * H + h, h < H, 0).to(
            tl.float32
        )
    tl.store(O + (t * 4 + j) * H + h, val, h < H)


def post_mix(y, residual, post, comb):
    out = torch.empty_like(residual)
    _post[(len(y), 4, tr.cdiv(y.shape[-1], 256))](y, residual, post, comb, out, y.shape[-1], 256)
    return out


@tr.jit
def _conv(X, H, W, Y, C: tl.constexpr, T: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for j in range(K):
        xt = t + j - (K - 1)
        past = tl.load(H + c * (K - 1) + xt + (K - 1), (c < C) & (xt < 0) & (xt >= -(K - 1)), 0).to(
            tl.float32
        )
        now = tl.load(X + xt * C + c, (c < C) & (xt >= 0) & (xt < T), 0).to(tl.float32)
        weight = tl.load(W + c * K + j, c < C, 0).to(tl.float32)
        acc += (past + now) * weight
    tl.store(Y + t * C + c, acc * tl.sigmoid(acc), c < C)


def conv(x, history, weight):
    output = torch.empty_like(x)
    _conv[(len(x), tr.cdiv(x.shape[1], 256))](
        x, history, weight, output, x.shape[1], len(x), weight.shape[-1], 256
    )
    joined = torch.cat((history, x.T), dim=1)
    history.copy_(joined[:, -history.shape[-1] :])
    return output
