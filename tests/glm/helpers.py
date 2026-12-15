from dataclasses import replace
from types import SimpleNamespace

import torch
from minisgl.kvcache.glm_pool import GlmPool
from minisgl.models.glm_config import GlmConfig


def small_config(**kwargs):
    return replace(
        GlmConfig(),
        hidden_size=32,
        vocab_size=64,
        num_qo_heads=2,
        linear_num_heads=2,
        linear_head_dim=16,
        q_lora_rank=16,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        v_head_dim=16,
        index_head_dim=16,
        index_n_heads=2,
        intermediate_size=64,
        moe_intermediate_size=32,
        **kwargs,
    )


@torch.inference_mode()
def run_tokens(model, ids, chunks, backend="reference"):
    device = next(model.parameters()).device
    dtype = model.model.embed_tokens.weight.dtype
    pool = GlmPool(model.config, len(ids) + 8, 2, device, dtype, model.tp_size)
    state = pool.allocate()
    table = torch.arange(len(ids) + 8, device=device, dtype=torch.int32)[None]
    return forward_chunks(model, ids, chunks, backend, pool, state, table), pool


def forward_chunks(model, ids, chunks, backend, pool, state, table):
    logits = []
    start = 0
    for count in chunks:
        end = start + count
        req = SimpleNamespace(
            kv=state, cached_len=start, device_len=end, extend_len=count, table_idx=0
        )
        pool.reserve_groups(state, end)
        logits.append(
            model.forward_tokens(
                ids[start:end].to(table.device), [req], pool, table, table[0, start:end], backend
            )
        )
        start = end
    assert start == len(ids)
    return torch.cat(logits)
