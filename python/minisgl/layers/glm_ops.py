"""Functional GLM equations plus lazy native dispatch (no SGLang runtime)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rms(x, weight, eps):
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def kda_beta(logits, dtype):
    """Default beta boundary; diagnostics can isolate its BF16 rounding."""
    return logits.float().sigmoid().to(dtype)


def gated_rms(x, weight, gate, eps):
    """Per-head RMS and sigmoid gate, with a single output-dtype cast."""
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (y * weight.float() * gate.float().sigmoid()).to(x.dtype)


def mhc_pre(x, fn, scale, base, config, native=False):
    n = config.hc_mult
    flat = x.flatten(1).float()
    mixes = F.linear(flat, fn.float()) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + config.rms_norm_eps
    )
    if native:
        from minisgl.kernel.glm.elementwise import sinkhorn

        pre, post, comb = sinkhorn(mixes, scale, base, config.hc_eps, config.hc_sinkhorn_iters)
    else:
        pre = torch.sigmoid(mixes[:, :n] * scale[0] + base[:n]) + config.hc_eps
        post = 2 * torch.sigmoid(mixes[:, n : 2 * n] * scale[1] + base[n : 2 * n])
        comb = (mixes[:, 2 * n :] * scale[2] + base[2 * n :]).reshape(-1, n, n).softmax(
            -1
        ) + config.hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + config.hc_eps)
        for _ in range(config.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + config.hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + config.hc_eps)
    return (pre.unsqueeze(-1) * x.float()).sum(1).to(x.dtype), post, comb


def mhc_post(y, residual, post, comb, native=False):
    if native:
        from minisgl.kernel.glm.elementwise import post_mix

        return post_mix(y, residual, post, comb)
    return (
        post.unsqueeze(-1) * y.float().unsqueeze(1)
        + torch.einsum("tij,tih->tjh", comb, residual.float())
    ).to(y.dtype)


def short_conv(x, history, weight, native=False):
    if native:
        from minisgl.kernel.glm.elementwise import conv

        return conv(x, history, weight)
    joined = torch.cat((history, x.T), dim=1)
    y = F.conv1d(joined.float().unsqueeze(0), weight.float(), groups=x.shape[1])[0].T
    history.copy_(joined[:, -(weight.shape[-1] - 1) :])
    return F.silu(y).to(x.dtype)


def kda(q, k, v, g, beta, state, native=False):
    if native:
        from fla.ops.kda import chunk_kda, fused_recurrent_kda

        kernel = fused_recurrent_kda if len(q) == 1 else chunk_kda
        output, final = kernel(
            q[None],
            k[None],
            v[None],
            g[None],
            beta[None],
            initial_state=state[None],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        state.copy_(final[0])
        return output[0]
    q = (
        q.float()
        * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)
        * q.shape[-1] ** -0.5
    )
    k = k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
    result = []
    current = state.clone()
    for t in range(len(q)):
        current = current * g[t].float().exp().unsqueeze(-1)
        delta = (v[t].float() - torch.einsum("hkv,hk->hv", current, k[t])) * beta[
            t
        ].float().unsqueeze(-1)
        current = current + k[t].unsqueeze(-1) * delta.unsqueeze(-2)
        result.append(torch.einsum("hkv,hk->hv", current, q[t]))
    state.copy_(current)
    return torch.stack(result).to(v.dtype)


def sparse_attention(q, latent_cache, locations, scale, native=False):
    if native:
        from minisgl.kernel.glm.sparse_tilelang import sparse_attention_fwd_kernel_v1

        width = (locations.shape[1] + 63) // 64 * 64
        locations = F.pad(locations, (0, width - locations.shape[1]), value=-1).to(torch.int32)
        kernel = sparse_attention_fwd_kernel_v1(q.shape[1], q.shape[2], 0, width, sm_scale=scale)
        return kernel(q[None], latent_cache[None, :, None, :], locations[None, :, None, :])[0]
    # Bound temporary memory by processing a query at a time in the oracle.
    result = []
    for query, loc in zip(q, locations):
        values = latent_cache[loc.clamp_min(0).long()].float()
        # The sentinel may address an unwritten/NaN slot. Zero probability
        # alone does not suppress 0 * NaN in the subsequent value reduction.
        values.masked_fill_(loc[:, None] < 0, 0)
        scores = query.float() @ values.T * scale
        scores.masked_fill_(loc[None] < 0, -torch.inf)
        probs = scores.softmax(-1).nan_to_num()
        result.append(probs @ values)
    return torch.stack(result).to(q.dtype)


def hadamard(x):
    # Orthogonal rotation used by the GLM BF16 indexer; pooling precedes rotation.
    result = x.float()
    width = x.shape[-1]
    step = 1
    while step < width:
        pairs = result.reshape(*x.shape[:-1], -1, 2, step)
        a, b = pairs.unbind(-2)
        result = torch.stack((a + b, a - b), -2).reshape(x.shape)
        step *= 2
    return (result * width**-0.5).to(x.dtype)
