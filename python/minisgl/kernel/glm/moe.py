"""Correctness-first routed expert GEMV kernels; no EP or autotuning runs."""

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _gate_up(
    X,
    W,
    IDS,
    A,
    H: tl.constexpr,
    M: tl.constexpr,
    TOPK: tl.constexpr,
    LIMIT: tl.constexpr,
    BN: tl.constexpr = 16,
    BK: tl.constexpr = 128,
):
    pair = tl.program_id(0)
    token = pair // TOPK
    expert = tl.load(IDS + pair)
    rows = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    gate = tl.full((BN,), 0, tl.float32)
    up = tl.full((BN,), 0, tl.float32)
    for block in range(tl.cdiv(H, BK)):
        k = block * BK + ks
        x = tl.load(X + token * H + k, k < H, 0).to(tl.float32)
        g = tl.load(
            W + (expert * 2 * M + rows[:, None]) * H + k[None, :],
            (rows[:, None] < M) & (k[None, :] < H),
            0,
        ).to(tl.float32)
        u = tl.load(
            W + (expert * 2 * M + M + rows[:, None]) * H + k[None, :],
            (rows[:, None] < M) & (k[None, :] < H),
            0,
        ).to(tl.float32)
        gate += tl.sum(g * x[None, :], 1)
        up += tl.sum(u * x[None, :], 1)
    gate = tl.minimum(gate.to(X.dtype.element_ty).to(tl.float32), LIMIT)
    up = tl.minimum(tl.maximum(up.to(X.dtype.element_ty).to(tl.float32), -LIMIT), LIMIT)
    act = (gate * tl.sigmoid(gate)).to(X.dtype.element_ty).to(tl.float32) * up
    tl.store(A + pair * M + rows, act, rows < M)


@tr.jit
def _down(
    A, W, IDS, Y, H: tl.constexpr, M: tl.constexpr, BN: tl.constexpr = 16, BK: tl.constexpr = 128
):
    pair = tl.program_id(0)
    expert = tl.load(IDS + pair)
    rows = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BN,), 0, tl.float32)
    for block in range(tl.cdiv(M, BK)):
        k = block * BK + ks
        a = tl.load(A + pair * M + k, k < M, 0).to(tl.float32)
        w = tl.load(
            W + (expert * H + rows[:, None]) * M + k[None, :],
            (rows[:, None] < H) & (k[None, :] < M),
            0,
        ).to(tl.float32)
        acc += tl.sum(w * a[None, :], 1)
    tl.store(Y + pair * H + rows, acc, rows < H)


def experts(x, gate_up, down, indices, weights, limit):
    n, h = x.shape
    k = indices.shape[1]
    mid = down.shape[-1]
    activation = torch.empty((n * k, mid), device=x.device, dtype=x.dtype)
    output = torch.empty((n * k, h), device=x.device, dtype=x.dtype)
    _gate_up[(n * k, tr.cdiv(mid, 16))](x, gate_up, indices, activation, h, mid, k, limit)
    _down[(n * k, tr.cdiv(h, 16))](activation, down, indices, output, h, mid)
    return (output.reshape(n, k, h).float() * weights[:, :, None]).sum(1).to(x.dtype)
