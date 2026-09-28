"""Exercise scheduler admission without a GLM pool, slot, or index layout."""

from dataclasses import dataclass

import pytest
import torch
from minisgl.core import Req, SamplingParams
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.prefill import ChunkedReq, PrefillAdder
from minisgl.scheduler.table import TableManager
from minisgl.scheduler.utils import PendingReq


@dataclass
class CounterState:
    updates: int = 0
    released: bool = False


class CounterCache(CacheManager):
    """A different recurrent-state layout to detect scheduler coupling."""

    def __init__(self, device, num_pages, type):
        super().__init__(device, num_pages, type)
        self.allocated = []

    def alloc_req_state(self, handle, max_length):
        state = CounterState()
        self.allocated.append(state)
        return state

    def free_req_state(self, state):
        if state is not None:
            assert not state.released
            state.released = True

    def cache_unfinished_req(self, req, page_table):
        req.kv.updates += 1

    def cache_finished_req(self, req, page_table):
        super().cache_finished_req(req, page_table)
        self.free_req_state(req.kv)


@pytest.fixture
def resources(monkeypatch):
    # These tests examine host admission/copy ownership, not pinned DMA.
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    table = torch.zeros((2, 32), dtype=torch.int32)
    return CounterCache(torch.device("cpu"), 32, "naive"), TableManager(2, table)


def test_opaque_state_survives_chunk_reconstruction(resources):
    cache, tables = resources
    pending = PendingReq(7, torch.arange(5, dtype=torch.int32), SamplingParams(max_tokens=2))
    first = PrefillAdder(3, 0, cache, tables).try_add_one(pending)
    assert isinstance(first, ChunkedReq)
    tables.page_table[first.table_idx, :3] = cache.allocate(3)
    first.complete_one()
    cache.cache_unfinished_req(first, tables.page_table)
    pending.chunked_req = first
    second = PrefillAdder(3, 0, cache, tables).try_add_one(pending)
    assert type(second) is Req
    assert second.kv is first.kv and second.table_idx == first.table_idx
    assert cache.active == {7: second} and len(cache.allocated) == 1
    tables.page_table[second.table_idx, 3:5] = cache.allocate(2)
    second.complete_one()
    cache.cache_unfinished_req(second, tables.page_table)
    cache.cache_finished_req(second, tables.page_table)
    tables.free(second.table_idx)
    assert first.kv.updates == 2 and first.kv.released
    assert not cache.active and tables.available_size == 2
    cache.check_integrity()


def test_state_rollback_after_admission_copy_failure(resources, monkeypatch):
    cache, tables = resources
    pending = PendingReq(3, torch.arange(5, dtype=torch.int32), SamplingParams(max_tokens=2))

    def fail(self):
        raise RuntimeError("copy failure")

    monkeypatch.setattr(torch.Tensor, "pin_memory", fail)
    with pytest.raises(RuntimeError, match="copy failure"):
        PrefillAdder(3, 0, cache, tables).try_add_one(pending)
    assert cache.allocated[0].released
    assert not cache.active and tables.available_size == 2
    cache.check_integrity()


def test_plain_kv_failure_releases_allocated_uncommitted_tokens(resources):
    _, tables = resources
    cache = CacheManager(torch.device("cpu"), 32, "naive")
    pending = PendingReq(9, torch.arange(5, dtype=torch.int32), SamplingParams(max_tokens=2))
    req = PrefillAdder(8, 0, cache, tables).try_add_one(pending)
    assert req.kv is None
    tables.page_table[req.table_idx, :5] = cache.allocate(5)
    req.kv_allocated_len = 5
    assert req.cached_len == 0
    cache.abort(req, tables.page_table)
    tables.free(req.table_idx)
    assert not cache.active and tables.available_size == 2
    cache.check_integrity()
