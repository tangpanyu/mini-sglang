"""GLM-5.3-Flash text backbone: identical implementation for tiny and full shapes.

Parameters retain checkpoint names. Runtime state is owned by GlmPool, never by
the model. Reference/native differ only at operator boundaries.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from minisgl.layers import fp8
from minisgl.layers import glm_ops as ops
from minisgl.utils.arch import resolve_sm90_backend
from torch import nn

from .glm_config import GlmConfig


def reduce(x, size):
    if size == 1:
        return x
    if x.is_cuda:
        from minisgl.distributed import DistributedCommunicator

        return DistributedCommunicator().all_reduce(x)
    torch.distributed.all_reduce(x)
    return x


class Linear(nn.Module):
    def __init__(self, inputs, outputs, rank=0, size=1, shard=None, fp32=False):
        super().__init__()
        self.shard, self.rank, self.size = shard, rank, size
        self.fp32, self.is_fp8, self.reduce_fp32 = fp32, False, False
        self.linear_method = self._unquantized
        self.fp8_backend = "auto"
        if shard == 0:
            if outputs % size:
                raise ValueError("Column projection must divide TP size")
            outputs //= size
        elif shard == 1:
            if inputs % size:
                raise ValueError("Row projection must divide TP size")
            inputs //= size
        self.weight = nn.Parameter(
            torch.empty(outputs, inputs, dtype=torch.float32 if fp32 else None)
        )

    def _unquantized(self, x):
        if self.reduce_fp32:
            if resolve_sm90_backend(self.fp8_backend, x.device) == "native":
                from minisgl.kernel.fp8 import unquantized_linear_fp32

                return unquantized_linear_fp32(x, self.weight)
            return F.linear(x.float(), self.weight.float())
        return F.linear(x.to(self.weight.dtype), self.weight)

    def _quantized(self, x):
        return fp8.linear(
            x,
            self.weight,
            self.weight_scale_inv,
            self.fp8_backend,
            torch.float32 if self.shard == 1 else None,
        )

    def enable_fp8(self):
        n, k = self.weight.shape
        axis_width = n if self.shard == 0 else k
        if self.shard is not None and self.size > 1 and axis_width % 128:
            raise ValueError("FP8 TP partitions must align to 128-element blocks")
        self.weight = nn.Parameter(
            torch.empty_like(self.weight, dtype=fp8.DTYPE), requires_grad=False
        )
        self.weight_scale_inv = nn.Parameter(
            self.weight.new_empty(((n + 127) // 128, (k + 127) // 128), dtype=torch.float32),
            requires_grad=False,
        )
        self.is_fp8 = True
        self.linear_method = self._quantized

    def forward(self, x):
        y = self.linear_method(x)
        y = reduce(y, self.size) if self.shard == 1 else y
        return y.to(x.dtype) if self.is_fp8 or self.reduce_fp32 else y


class Norm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        return ops.rms(x, self.weight, self.eps)


class KDA(nn.Module):
    def __init__(self, c, rank, size):
        super().__init__()
        self.c, self.heads = c, c.linear_num_heads // size
        dim = c.linear_num_heads * c.linear_head_dim
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(self, name, Linear(c.hidden_size, dim, rank, size, 0))
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            mod = nn.Module()
            mod.weight = nn.Parameter(
                torch.empty(dim // size, 1, c.short_conv_kernel_size, dtype=torch.float32)
            )
            setattr(self, name, mod)
        self.f_a_proj = Linear(c.hidden_size, c.linear_head_dim)
        self.f_b_proj = Linear(c.linear_head_dim, dim, rank, size, 0)
        self.g_a_proj = Linear(c.hidden_size, c.linear_head_dim)
        self.g_b_proj = Linear(c.linear_head_dim, dim, rank, size, 0)
        self.b_proj = Linear(c.hidden_size, c.linear_num_heads, rank, size, 0)
        self.A_log = nn.Parameter(torch.empty(self.heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(dim // size, dtype=torch.float32))
        self.o_norm = Norm(c.linear_head_dim, c.rms_norm_eps)
        self.o_proj = Linear(dim, c.hidden_size, rank, size, 1)

    def forward(self, x, state, pool, layer_id, native):
        c = self.c
        row = pool.kda_map[layer_id]
        mixed = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), -1)
        weights = torch.cat((self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight))
        conv = ops.short_conv(mixed, pool.conv[row, state.mamba_pool_idx], weights, native)
        q, k, v = [
            part.reshape(len(x), self.heads, c.linear_head_dim) for part in conv.chunk(3, -1)
        ]
        gate = self.f_b_proj(self.f_a_proj(x)).float().reshape_as(q)
        gate = gate + self.dt_bias.reshape(self.heads, c.linear_head_dim)
        rate = self.A_log.exp().reshape(self.heads, 1)
        gate = (
            c.linear_lower_bound * torch.sigmoid(rate * gate)
            if c.linear_lower_bound is not None
            else -rate * F.softplus(gate)
        )
        beta = ops.kda_beta(self.b_proj(x), x.dtype)
        y = ops.kda(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            gate.contiguous(),
            beta.contiguous(),
            pool.recurrent[row, state.mamba_pool_idx],
            native,
        )
        out_gate = self.g_b_proj(self.g_a_proj(x)).reshape_as(y)
        # Per-head RMS normalization and sigmoid gate accumulate before the BF16 cast.
        z = ops.gated_rms(y, self.o_norm.weight, out_gate, c.rms_norm_eps)
        return self.o_proj(z.flatten(1))


class Indexer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.wq_b = Linear(c.q_lora_rank, c.index_n_heads * c.index_head_dim)
        self.wk = Linear(c.hidden_size, c.index_head_dim)
        self.weights_proj = Linear(c.hidden_size, c.index_n_heads, fp32=True)
        self.k_norm = nn.LayerNorm(c.index_head_dim, eps=1e-6, dtype=torch.float32)
        self.index_kpool_compress_ape = nn.Parameter(
            torch.empty(c.index_kpool, c.index_head_dim, dtype=torch.float32)
        )
        self.index_kpool_compress_gate = nn.Parameter(torch.empty(c.index_head_dim, c.hidden_size))

    def forward(self, x, q_lora, state, pool, layer_id):
        c, p = self.c, self.c.index_kpool
        row, slot, start = pool.dsa_map[layer_id], state.mamba_pool_idx, state.length
        key_raw = self.wk(x)
        keys = F.layer_norm(
            key_raw.float(),
            (c.index_head_dim,),
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.eps,
        ).to(x.dtype)
        gates = F.linear(x, self.index_kpool_compress_gate)
        tail_len = start % p
        keys = torch.cat((pool.tail_keys[row, slot, :tail_len], keys))
        gates = torch.cat((pool.tail_scores[row, slot, :tail_len], gates))
        complete = len(keys) // p
        if complete:
            grouped = keys[: complete * p].reshape(complete, p, -1).float()
            scores = (
                gates[: complete * p].reshape(complete, p, -1).float()
                + self.index_kpool_compress_ape
            )
            pooled = ops.hadamard((grouped * scores.softmax(1)).sum(1).to(x.dtype))
            destination = torch.tensor(
                state.index_slots[start // p : start // p + complete], device=x.device
            )
            pool.index_keys[row, destination] = pooled
        remainder = len(keys) % p
        if remainder:
            pool.tail_keys[row, slot, :remainder].copy_(keys[-remainder:])
            pool.tail_scores[row, slot, :remainder].copy_(gates[-remainder:])
        query = ops.hadamard(self.wq_b(q_lora).reshape(len(x), c.index_n_heads, c.index_head_dim))
        visible = torch.arange(start + 1, start + len(x) + 1, device=x.device)
        total_groups = (start + len(x)) // p
        candidates = []
        if total_groups:
            groups = torch.tensor(state.index_slots[:total_groups], device=x.device)
            cached_keys = pool.index_keys[row, groups]
            scores = torch.einsum("thd,pd->thp", query.float(), cached_keys.float())
            scores = (scores * c.index_head_dim**-0.5).relu()
            head_weights = self.weights_proj(x).float() * c.index_n_heads**-0.5
            scores = (scores * head_weights[:, :, None]).sum(1)
            valid = torch.arange(total_groups, device=x.device)[None, :] < (visible // p)[:, None]
            scores = scores.masked_fill(~valid, -torch.inf)
            # Equal scores (including all-zero ReLU rows) must select the same
            # groups in prefill and decode, independent of padded future groups.
            selected = scores.argsort(dim=-1, descending=True, stable=True)[
                :, : min(c.index_topk // p, total_groups)
            ]
            selected_valid = selected < (visible // p)[:, None]
            raw = selected[:, :, None] * p + torch.arange(p, device=x.device)
            candidates.append(raw.masked_fill(~selected_valid[:, :, None], -1).flatten(1))
        tail = (visible // p * p)[:, None] + torch.arange(p - 1, device=x.device)
        candidates.append(tail.masked_fill(tail >= visible[:, None], -1))
        return torch.cat(candidates, -1)


class DSA(nn.Module):
    def __init__(self, c, rank, size):
        super().__init__()
        self.c, self.heads = c, c.num_qo_heads // size
        self.q_a_proj = Linear(c.hidden_size, c.q_lora_rank)
        self.q_a_layernorm = Norm(c.q_lora_rank, c.rms_norm_eps)
        self.q_b_proj = Linear(c.q_lora_rank, c.num_qo_heads * c.qk_nope_head_dim, rank, size, 0)
        self.kv_a_proj_with_mqa = Linear(c.hidden_size, c.kv_lora_rank)
        self.kv_a_layernorm = Norm(c.kv_lora_rank, c.rms_norm_eps)
        self.kv_b_proj = Linear(
            c.kv_lora_rank, c.num_qo_heads * (c.qk_nope_head_dim + c.v_head_dim), rank, size, 0
        )
        self.o_proj = Linear(c.num_qo_heads * c.v_head_dim, c.hidden_size, rank, size, 1)
        self.indexer = Indexer(c)

    def forward(self, x, state, pool, layer_id, token_locs, out_loc, native):
        c = self.c
        ql = self.q_a_layernorm(self.q_a_proj(x))
        query = self.q_b_proj(ql).reshape(len(x), self.heads, c.qk_nope_head_dim)
        latent = self.kv_a_layernorm(self.kv_a_proj_with_mqa(x))
        row = pool.dsa_map[layer_id]
        pool.latent[row, out_loc.long()] = latent
        logical = self.indexer(x, ql, state, pool, layer_id)
        locations = token_locs[logical.clamp_min(0).long()].masked_fill(logical < 0, -1)
        w = self.kv_b_proj.weight.reshape(
            self.heads, c.qk_nope_head_dim + c.v_head_dim, c.kv_lora_rank
        )
        wk, wv = w.split((c.qk_nope_head_dim, c.v_head_dim), dim=1)
        absorbed_query = torch.einsum("thd,hdr->thr", query, wk).contiguous()
        attended = ops.sparse_attention(
            absorbed_query, pool.latent[row], locations, c.qk_nope_head_dim**-0.5, native
        )
        y = torch.einsum("thr,hvr->thv", attended, wv)
        return self.o_proj(y.flatten(1))


class MLP(nn.Module):
    def __init__(self, c, mid, rank, size):
        super().__init__()
        self.limit = c.swiglu_limit
        self.gate_proj = Linear(c.hidden_size, mid, rank, size, 0)
        self.up_proj = Linear(c.hidden_size, mid, rank, size, 0)
        self.down_proj = Linear(mid, c.hidden_size, rank, size, 1)

    def forward(self, x, native=False):
        g = self.gate_proj(x).clamp(max=self.limit)
        u = self.up_proj(x).clamp(-self.limit, self.limit)
        return self.down_proj(F.silu(g) * u)


class Experts(nn.Module):
    def __init__(self, c, rank, size, ep=None):
        super().__init__()
        self.ep = ep
        self.expert_start = rank * (c.n_routed_experts // size) if ep else 0
        self.total_experts = c.n_routed_experts
        count = c.n_routed_experts // size if ep else c.n_routed_experts
        if ep:
            size = 1  # local experts are complete, not tensor-parallel shards
        if c.moe_intermediate_size % size:
            raise ValueError("Expert intermediate width must divide TP")
        self.rank, self.size, self.mid, self.limit = (
            rank,
            size,
            c.moe_intermediate_size // size,
            c.swiglu_limit,
        )
        self.gate_up_proj = nn.Parameter(torch.empty(count, 2 * self.mid, c.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(count, c.hidden_size, self.mid))
        self.fp8_backend = "auto"

    def enable_fp8(self):
        if self.mid % 128:
            raise ValueError("FP8 packed expert intermediate partitions must align to 128")
        for name in ("gate_up_proj", "down_proj"):
            p = getattr(self, name)
            e, n, k = p.shape
            setattr(
                self, name, nn.Parameter(torch.empty_like(p, dtype=fp8.DTYPE), requires_grad=False)
            )
            setattr(
                self,
                name + "_scale_inv",
                nn.Parameter(
                    p.new_empty((e, (n + 127) // 128, (k + 127) // 128), dtype=torch.float32),
                    requires_grad=False,
                ),
            )

    def forward(self, x, indices, weights, native):
        if self.ep is not None:

            def compute(tokens, local_ids):
                ones = torch.ones_like(local_ids, dtype=torch.float32)
                return self._local_forward(tokens, local_ids, ones, native, ep_output=True)

            return self.ep.forward(x, indices, weights, len(self.gate_up_proj), compute)
        return self._local_forward(x, indices, weights, native)

    def _local_forward(self, x, indices, weights, native, ep_output=False):
        if hasattr(self, "gate_up_proj_scale_inv"):
            result = reduce(
                fp8.experts(
                    x,
                    self.gate_up_proj,
                    self.down_proj,
                    self.gate_up_proj_scale_inv,
                    self.down_proj_scale_inv,
                    indices,
                    weights,
                    self.limit,
                    self.fp8_backend,
                    output_dtype=torch.float32,
                ),
                self.size,
            )
            return result if ep_output else result.to(x.dtype)
        if native:
            from minisgl.kernel.glm.moe import experts

            return reduce(
                experts(x, self.gate_up_proj, self.down_proj, indices, weights, self.limit),
                self.size,
            )
        result = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(len(self.gate_up_proj)):
            tokens, choice = torch.where(indices == expert)
            if tokens.numel() == 0:
                continue
            g, u = F.linear(x[tokens], self.gate_up_proj[expert]).chunk(2, -1)
            y = F.silu(g.clamp(max=self.limit)) * u.clamp(-self.limit, self.limit)
            y = F.linear(y, self.down_proj[expert]).float() * weights[tokens, choice, None]
            result.index_add_(0, tokens, y)
        return reduce(result.to(x.dtype), self.size)


class MoE(nn.Module):
    def __init__(self, c, rank, size, ep=None):
        super().__init__()
        self.c = c
        self.gate = Linear(c.hidden_size, c.n_routed_experts, fp32=True)
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.zeros(c.n_routed_experts, dtype=torch.float32)
        )
        self.experts = Experts(c, rank, size, ep)
        self.shared_experts = MLP(c, c.moe_intermediate_size * c.n_shared_experts, rank, size)

    def forward(self, x, native=False):
        scores = self.gate(x).sigmoid()
        indices = (
            (scores + self.gate.e_score_correction_bias)
            .topk(self.c.num_experts_per_tok, -1)
            .indices
        )
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * self.c.routed_scaling_factor
        return self.experts(x, indices, weights, native) + self.shared_experts(x)


class Decoder(nn.Module):
    def __init__(self, c, layer_id, rank, size, ep=None):
        super().__init__()
        self.c, self.layer_id = c, layer_id
        self.linear = c.layer_types[layer_id] == "linear_attention"
        self.self_attn = (KDA if self.linear else DSA)(c, rank, size)
        self.mlp = (
            MLP(c, c.intermediate_size, rank, size)
            if c.mlp_layer_types[layer_id] == "dense"
            else MoE(c, rank, size, ep)
        )
        self.input_layernorm = Norm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = Norm(c.hidden_size, c.rms_norm_eps)
        for name in ("attn", "ffn"):
            setattr(
                self,
                f"hc_{name}_fn",
                nn.Parameter(torch.empty(24, 4 * c.hidden_size, dtype=torch.float32)),
            )
            setattr(self, f"hc_{name}_scale", nn.Parameter(torch.ones(3, dtype=torch.float32)))
            setattr(self, f"hc_{name}_base", nn.Parameter(torch.zeros(24, dtype=torch.float32)))

    def forward(self, x, states, pool, reqs, offsets, page_table, out_loc, native):
        z, post, comb = ops.mhc_pre(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.c, native
        )
        z = self.input_layernorm(z)
        pieces = []
        for req, state, begin, end in zip(reqs, states, offsets[:-1], offsets[1:]):
            if state.length != req.cached_len:
                raise RuntimeError("GLM state length disagrees with request cached_len")
            args = (
                ()
                if self.linear
                else (page_table[req.table_idx, : req.device_len], out_loc[begin:end])
            )
            pieces.append(self.self_attn(z[begin:end], state, pool, self.layer_id, *args, native))
        x = ops.mhc_post(torch.cat(pieces), x, post, comb, native)
        z, post, comb = ops.mhc_pre(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.c, native
        )
        y = self.mlp(self.post_attention_layernorm(z), native)
        return ops.mhc_post(y, x, post, comb, native)


class Glm5FlashForCausalLM(nn.Module):
    def __init__(self, config: GlmConfig, rank=None, size=None, ep_size=1, ep_timeout=60.0):
        super().__init__()
        if rank is None:
            from minisgl.distributed.info import try_get_tp_info

            info = try_get_tp_info()
            rank, size = (info.rank, info.size) if info else (0, 1)
        self.config, self.rank, self.tp_size = config, rank, size
        if ep_size not in (1, size):
            raise ValueError("Mini supports only EP=1 or EP=TP world size")
        if config.n_routed_experts % ep_size:
            raise ValueError("Routed expert count must divide EP size")
        self.ep_size = ep_size
        from minisgl.distributed.ep import ExpertParallel

        self.expert_parallel = ExpertParallel(rank, size, ep_timeout) if ep_size > 1 else None
        c = config
        if c.num_qo_heads % size or c.linear_num_heads % size or c.vocab_size % size:
            raise ValueError("GLM heads and vocabulary must divide TP size")
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(c.vocab_size // size, c.hidden_size)
        self.model.layers = nn.ModuleList(
            [Decoder(c, i, rank, size, self.expert_parallel) for i in range(c.num_layers)]
        )
        self.model.norm = Norm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, rank, size, 0)
        self.backend = "auto"
        if c.quantization is not None:
            self._configure_fp8()

    def _configure_fp8(self):
        q = self.config.quantization
        for name, module in self.named_modules():
            if isinstance(module, Linear):
                module.reduce_fp32 = module.shard == 1
            if isinstance(module, Linear) and not q.excludes(name):
                # These weights are consumed directly or require FP32 accumulation.
                if module.fp32 or name.endswith("self_attn.kv_b_proj"):
                    raise ValueError(f"FP8 config must exclude {name}")
                module.enable_fp8()
            elif isinstance(module, Experts):
                choices = [
                    not q.excludes(f"{name}.{e}.{p}")
                    for e in range(module.total_experts)
                    for p in ("gate_proj", "up_proj", "down_proj")
                ]
                if any(choices) and not all(choices):
                    raise ValueError("Mixed quantization within packed experts is unsupported")
                if all(choices):
                    module.enable_fp8()

    def set_fp8_backend(self, backend):
        if backend not in ("auto", "reference", "native"):
            raise ValueError(f"Unknown FP8 backend {backend}")
        for module in self.modules():
            if isinstance(module, (Linear, Experts)):
                module.fp8_backend = backend

    def initialize_dummy(self, device, seed=0):
        if self.config.quantization is not None:
            raise ValueError(
                "Create an FP8 fixture from BF16 weights instead of random FP8 parameters"
            )
        self.to_empty(device=device)
        # Generate one parameter at a time; deterministic by parameter name.
        # TP-equivalent fixtures are produced from the saved TP1 checkpoint.
        gen = torch.Generator(device=device).manual_seed(seed)
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name.endswith(("norm.weight", "layernorm.weight", "k_norm.weight")):
                    param.fill_(1)
                elif name.endswith("dt_bias"):
                    param.fill_(-3)
                elif name.endswith(
                    ("_base", "e_score_correction_bias", "k_norm.bias", "A_log", "compress_ape")
                ):
                    param.zero_()
                elif name.endswith("_scale"):
                    param.fill_(0.1)
                else:
                    param.normal_(0, 0.02, generator=gen)
        return self

    def forward_tokens(self, input_ids, reqs, pool, page_table, out_loc, backend=None):
        backend = self.backend if backend is None else backend
        native = resolve_sm90_backend(backend, input_ids.device) == "native"
        states = [r.kv for r in reqs]
        offsets = [0]
        for req in reqs:
            offsets.append(offsets[-1] + req.extend_len)
        if offsets[-1] != len(input_ids):
            raise ValueError("Packed input length does not match request lengths")
        start = self.rank * (self.config.vocab_size // self.tp_size)
        local = input_ids.long() - start
        valid = (local >= 0) & (local < self.model.embed_tokens.num_embeddings)
        x = self.model.embed_tokens(local.clamp(0, self.model.embed_tokens.num_embeddings - 1))
        x = reduce(x * valid[:, None], self.tp_size)
        x = x[:, None, :].expand(-1, self.config.hc_mult, -1).contiguous()
        for layer in self.model.layers:
            x = layer(x, states, pool, reqs, offsets, page_table, out_loc, native)
        x = self.model.norm(x.float().mean(1).to(x.dtype))
        logits = self.lm_head(x)
        if self.tp_size > 1:
            if logits.is_cuda:
                from minisgl.distributed import DistributedCommunicator

                gathered = DistributedCommunicator().all_gather(logits)
                logits = gathered.reshape(self.tp_size, *logits.shape).transpose(0, 1).flatten(1)
            else:
                parts = [torch.empty_like(logits) for _ in range(self.tp_size)]
                torch.distributed.all_gather(parts, logits)
                logits = torch.cat(parts, -1)
        for state, req in zip(states, reqs):
            state.length = req.device_len
        return logits.float()

    def forward(self):
        from minisgl.core import get_global_ctx

        ctx = get_global_ctx()
        batch = ctx.batch
        logits = self.forward_tokens(
            batch.input_ids, batch.reqs, ctx.kv_cache, ctx.page_table, batch.out_loc
        )
        return logits[batch.attn_metadata.get_last_indices(batch.size)]
