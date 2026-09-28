"""Numerical cache tests with real model states, not synthetic state sentinels."""

from types import SimpleNamespace

import pytest
import torch
from minisgl.core import Req, SamplingParams
from minisgl.kvcache.glm_pool import GlmPool
from minisgl.kvcache.radix_manager import RadixTreeNode
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.scheduler.mamba_radix_cache import MambaRadixCache

from .helpers import run_tokens, small_config


@pytest.fixture
def runtime(monkeypatch):
    torch.set_num_threads(1)

    def compare(node, ids):
        count = min(len(ids), node.length)
        different = (node._key[:count] != ids[:count]).nonzero()
        return int(different[0]) if len(different) else count

    monkeypatch.setattr(RadixTreeNode, "get_match_len", compare)
    model = Glm5FlashForCausalLM(small_config()).initialize_dummy("cpu")
    pool = GlmPool(model.config, 256, 5, "cpu", torch.float32)
    cache = MambaRadixCache(torch.device("cpu"), 256, pool, 64, 3)
    table = torch.zeros(3, 256, dtype=torch.int32)
    return model, pool, cache, table


def enter(runtime, tokens, row=0):
    _, pool, cache, table = runtime
    assert cache.ensure_state()
    handle, locations = cache.match_req(SimpleNamespace(input_ids=tokens, input_len=len(tokens)))
    cache.lock(handle)
    table[row, : handle.cached_len] = locations
    state = cache.alloc_req_state(handle)
    req = Req(
        input_ids=tokens,
        table_idx=row,
        cached_len=handle.cached_len,
        output_len=1,
        uid=row,
        sampling_params=SamplingParams(),
        cache_handle=handle,
        kv=state,
    )
    return req


@torch.inference_mode()
def advance(runtime, req, end):
    model, pool, cache, table = runtime
    begin = req.cached_len
    req.device_len = end
    pool.reserve_groups(req.kv, end)
    locations = cache.allocate(end - begin)
    table[req.table_idx, begin:end] = locations
    out = model.forward_tokens(req.host_ids[begin:end], [req], pool, table, locations)
    req.cached_len = end
    req.kv_allocated_len = end
    cache.cache_unfinished_req(req, table)
    return out


@torch.inference_mode()
def test_real_state_backfill_interleaved_cow_and_eviction(runtime):
    model, pool, cache, table = runtime
    prefix = torch.arange(128) % 48 + 2
    warm = enter(runtime, prefix)
    advance(runtime, warm, 128)
    cache.cache_finished_req(warm, table)
    a_ids = torch.cat((prefix[:64], torch.tensor([50, 51, 52, 53, 54])))
    b_ids = torch.cat((prefix[:64], torch.tensor([55, 56, 57, 58, 59, 60])))
    a_ref, _ = run_tokens(model, a_ids, [len(a_ids)])
    b_ref, _ = run_tokens(model, b_ids, [len(b_ids)])
    refill = enter(runtime, a_ids)
    assert refill.cached_len == 0 and refill.cache_handle.backfill_len == 64
    actual = torch.cat((advance(runtime, refill, 64), advance(runtime, refill, len(a_ids))))
    torch.testing.assert_close(actual, a_ref, rtol=2e-4, atol=2e-5)
    cache.cache_finished_req(refill, table)
    a, b = enter(runtime, a_ids, 0), enter(runtime, b_ids, 1)
    assert a.cached_len == b.cached_len == 64
    checkpoint = a.cache_handle.node.checkpoint
    saved = [
        t[:, checkpoint.mamba_pool_idx].clone()
        for t in (pool.recurrent, pool.conv, pool.tail_keys, pool.tail_scores)
    ]
    # Interleave incomplete KPool tails of different lengths.
    a1, b1 = advance(runtime, a, 67), advance(runtime, b, 65)
    a2, b2 = advance(runtime, a, 69), advance(runtime, b, 70)
    torch.testing.assert_close(torch.cat((a1, a2)), a_ref[64:], rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(torch.cat((b1, b2)), b_ref[64:], rtol=2e-4, atol=2e-5)
    for tensor, expected in zip(
        (pool.recurrent, pool.conv, pool.tail_keys, pool.tail_scores), saved
    ):
        torch.testing.assert_close(tensor[:, checkpoint.mamba_pool_idx], expected, rtol=0, atol=0)
    cache.cache_finished_req(a, table)
    cache.cache_finished_req(b, table)
    cache.check_integrity()
    cache.reset()
    again = enter(runtime, a_ids)
    assert again.cached_len == 0
    torch.testing.assert_close(advance(runtime, again, len(a_ids)), a_ref, rtol=2e-4, atol=2e-5)
    cache.cache_finished_req(again, table)
    cache.check_integrity()


@torch.inference_mode()
def test_seeded_prefix_forks_under_eviction(runtime):
    model, pool, cache, table = runtime
    generator = torch.Generator().manual_seed(53)
    prefix = torch.randint(2, 40, (129,), generator=generator)
    cases = [prefix[:128], prefix[:64]]
    for shared, total in [
        (64, 65),
        (64, 69),
        (0, 129),
        (64, 127),
        (64, 128),
        (0, 63),
        (0, 4),
        (64, 129),
    ] * 2:
        cases.append(
            torch.cat(
                (prefix[:shared], torch.randint(40, 64, (total - shared,), generator=generator))
            )
        )
    for ids in cases:
        expected, _ = run_tokens(model, ids, [len(ids)])
        req = enter(runtime, ids)
        hit = req.cached_len
        chunks = []
        target = req.cache_handle.backfill_len
        if hit < target < len(ids):
            chunks.append(advance(runtime, req, target))
        chunks.append(advance(runtime, req, len(ids)))
        torch.testing.assert_close(torch.cat(chunks), expected[hit:], rtol=2e-4, atol=2e-5)
        cache.cache_finished_req(req, table)
        cache.check_integrity()
    cache.reset()
    assert pool.available_states == 5
    assert pool.available_groups == len(pool._group_refs)
