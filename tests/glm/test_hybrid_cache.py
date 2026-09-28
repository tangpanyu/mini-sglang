from types import SimpleNamespace

import pytest
import torch
from minisgl.core import Req, SamplingParams
from minisgl.kvcache.glm_pool import GlmPool
from minisgl.kvcache.radix_manager import RadixTreeNode
from minisgl.scheduler.mamba_radix_cache import MambaRadixCache

from .helpers import small_config


@pytest.fixture
def runtime(monkeypatch):
    def compare(node, ids):
        count = min(len(ids), node.length)
        diff = (node._key[:count] != ids[:count]).nonzero()
        return int(diff[0]) if len(diff) else count

    monkeypatch.setattr(RadixTreeNode, "get_match_len", compare)
    pool = GlmPool(small_config(), 1024, 8, "cpu", torch.float32)
    manager = MambaRadixCache(torch.device("cpu"), 1024, pool, 64, 4)
    table = torch.zeros(4, 512, dtype=torch.int32)
    return manager, pool, table


def enter(runtime, tokens, row):
    manager, pool, table = runtime
    tokens = torch.tensor(tokens, dtype=torch.int32)
    handle, loc = manager.match_req(SimpleNamespace(input_ids=tokens, input_len=len(tokens)))
    manager.lock(handle)
    state = manager.alloc_req_state(handle)
    table[row, : handle.cached_len] = loc
    req = Req(
        input_ids=tokens,
        table_idx=row,
        cached_len=handle.cached_len,
        output_len=2,
        uid=row,
        sampling_params=SamplingParams(),
        cache_handle=handle,
        kv=state,
    )
    return req


def compute(runtime, req, end):
    manager, pool, table = runtime
    table[req.table_idx, req.cached_len : end] = manager.allocate(end - req.cached_len)
    pool.reserve_groups(req.kv, end)
    pool.recurrent[:, req.kv.mamba_pool_idx].fill_(end)
    req.kv.length = end
    req.cached_len = end
    manager.cache_unfinished_req(req, table)


def test_missing_branch_checkpoint_backfill_and_cow(runtime):
    manager, pool, table = runtime
    seed = list(range(128))
    first = enter(runtime, seed, 0)
    compute(runtime, first, 128)
    manager.cache_finished_req(first, table)
    branch = seed[:64] + [200] * 5
    second = enter(runtime, branch, 0)
    assert second.cached_len == 0
    assert second.cache_handle.backfill_len == 64
    compute(runtime, second, 64)
    compute(runtime, second, len(branch))
    manager.cache_finished_req(second, table)
    a = enter(runtime, branch, 0)
    b = enter(runtime, seed[:64] + [201] * 5, 1)
    assert a.cached_len == b.cached_len == 64
    assert a.kv.mamba_pool_idx != b.kv.mamba_pool_idx
    snapshot = a.cache_handle.node.checkpoint
    pool.recurrent[:, a.kv.mamba_pool_idx].add_(1)
    assert (pool.recurrent[:, b.kv.mamba_pool_idx] == 64).all()
    assert (pool.recurrent[:, snapshot.mamba_pool_idx] == 64).all()
    manager.cache_finished_req(a, table)
    manager.cache_finished_req(b, table)
    manager.check_integrity()
    manager.reset()
    assert manager.available_size == 1024
    assert pool.available_states == 8


def test_locked_prefix_survives_pressure(runtime):
    manager, pool, table = runtime
    seed = list(range(64)) + [99]
    req = enter(runtime, seed, 0)
    compute(runtime, req, 64)
    manager.cache_finished_req(req, table)
    req = enter(runtime, seed, 0)
    assert not manager._evict_checkpoint()
    manager.cache_finished_req(req, table)
    assert manager._evict_checkpoint()
    req = enter(runtime, seed, 0)
    assert req.cached_len == 0
    compute(runtime, req, 64)
    manager.cache_finished_req(req, table)
    manager.check_integrity()


def test_naive_never_reuses_state(runtime):
    manager, pool, table = runtime
    manager.enabled = False
    for _ in range(3):
        req = enter(runtime, list(range(64)), 0)
        assert req.cached_len == 0
        compute(runtime, req, 64)
        manager.cache_finished_req(req, table)
        manager.check_integrity()


def test_failure_releases_allocated_uncommitted_suffix(runtime):
    manager, pool, table = runtime
    req = enter(runtime, list(range(65)), 0)
    table[0, :65] = manager.allocate(65)
    pool.reserve_groups(req.kv, 65)
    req.kv_allocated_len = 65
    # Simulate failure partway through layers: cached_len is still zero.
    pool.recurrent[:, req.kv.mamba_pool_idx].fill_(123)
    manager.abort(req, table)
    manager.check_integrity()
    assert pool.available_states == 8
    with pytest.raises(RuntimeError, match="released"):
        pool.release(req.kv)


def test_admission_defers_when_active_state_capacity_is_full(runtime):
    from minisgl.scheduler.prefill import PrefillAdder
    from minisgl.scheduler.table import TableManager
    from minisgl.scheduler.utils import PendingReq

    manager, pool, table = runtime
    tables = TableManager(4, table)
    occupied = [pool.allocate() for _ in range(8)]
    pending = PendingReq(0, torch.arange(65, dtype=torch.int32), SamplingParams(max_tokens=2))
    adder = PrefillAdder(128, 0, manager, tables)
    assert adder.try_add_one(pending) is None
    assert tables.available_size == 4
    assert not manager.manager.protected_size
    for state in occupied:
        pool.release(state)
    assert manager.ensure_state()
    manager.check_integrity()


def test_admission_defers_when_index_capacity_is_reserved(runtime):
    from minisgl.scheduler.prefill import PrefillAdder
    from minisgl.scheduler.table import TableManager
    from minisgl.scheduler.utils import PendingReq

    manager, pool, table = runtime
    tables = TableManager(4, table)
    occupied = pool.allocate()
    pool.reserve_capacity(occupied, 4 * pool.available_groups)
    pending = PendingReq(0, torch.arange(65, dtype=torch.int32), SamplingParams(max_tokens=2))
    assert PrefillAdder(128, 0, manager, tables).try_add_one(pending) is None
    assert tables.available_size == 4
    assert not manager.manager.protected_size
    pool.release(occupied)
    assert manager.ensure_index_capacity(17)
    manager.check_integrity()


def test_admission_exception_rolls_back_row_and_state(runtime, monkeypatch):
    from minisgl.scheduler.prefill import PrefillAdder
    from minisgl.scheduler.table import TableManager
    from minisgl.scheduler.utils import PendingReq

    manager, pool, table = runtime
    tables = TableManager(4, table)
    pending = PendingReq(0, torch.arange(65, dtype=torch.int32), SamplingParams(max_tokens=2))

    def fail(*args):
        raise RuntimeError("injected admission failure")

    monkeypatch.setattr(pool, "reserve_capacity", fail)
    with pytest.raises(RuntimeError, match="admission failure"):
        PrefillAdder(128, 0, manager, tables).try_add_one(pending)
    assert tables.available_size == 4
    assert pool.available_states == 8
    manager.check_integrity()
