from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from minisgl.kvcache import BaseCacheHandle, create_cache_manager

if TYPE_CHECKING:
    from minisgl.core import Req

    from .utils import PendingReq


class CacheManager:
    """Scheduler-facing token allocation and request cache lifecycle.

    Subclasses own extra state: admission probes may evict unlocked cache, but
    do not allocate a request. alloc_req_state must roll back on failure;
    free_req_state handles a failed admission before bind_req. Once bound,
    cache_finished_req or abort releases the request. Unfinished publication
    must leave req.cache_handle protecting exactly the tree-owned prefix.
    """
    chunk_size = 1

    def __init__(self, device: torch.device, num_pages: int, type: str):
        # TODO: support page_size > 1
        self._free_slots = torch.arange(num_pages, dtype=torch.int32, device=device)
        self.device = device
        self.manager = create_cache_manager(device=device, type=type)
        self.num_pages = num_pages
        self.active: dict[int, Req] = {}

    def can_admit(self) -> bool:
        return True

    def can_allocate(self, req, handle) -> bool:
        return True

    def alloc_req_state(self, handle, max_length):
        """Return an opaque request-owned handle; ordinary token KV needs none."""
        return None

    def free_req_state(self, state) -> None:
        pass

    def bind_req(self, req) -> None:
        # ChunkedReq is reconstructed; uid and the resource handle stay stable.
        self.active[req.uid] = req

    def prefill_chunk_size(self, handle, cached_len, remain_len, budget):
        return min(remain_len, budget)

    def prepare_req(self, req) -> None:
        pass

    def cache_unfinished_req(self, req, page_table) -> None:
        # Ordinary Mini token-KV caching retains its original finish-only policy.
        pass

    def cache_finished_req(self, req, page_table) -> None:
        self.free_and_cache_finished_req(
            req.cache_handle,
            req.host_ids[: req.cached_len],
            page_table[req.table_idx, : req.cached_len],
        )
        self.active.pop(req.uid, None)

    def abort(self, req, page_table) -> None:
        self._free(
            page_table[req.table_idx, req.cache_handle.cached_len : req.kv_allocated_len].clone()
        )
        self.unlock(req.cache_handle)
        self.active.pop(req.uid, None)

    def _free(self, indices: torch.Tensor) -> None:
        if len(indices) > 0:
            self._free_slots = torch.cat([self._free_slots, indices])

    def match_req(self, req: PendingReq):
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        return self.manager.match_prefix(req.input_ids[: input_len - 1])

    @property
    def available_size(self) -> int:
        return self.manager.size_info.evictable_size + len(self._free_slots)

    def lock(self, handle: BaseCacheHandle) -> None:
        self.manager.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.manager.lock_handle(handle, unlock=True)

    def allocate(self, needed_len: int) -> torch.Tensor:
        if needed_len <= (free_len := len(self._free_slots)):
            allocated = self._free_slots[:needed_len]
            self._free_slots = self._free_slots[needed_len:]
            return allocated

        # NOTE: len(evicted) + free_len >= needed_len
        evicted = self.manager.evict(needed_len - free_len)
        merged = torch.cat([self._free_slots, evicted])
        assert len(merged) >= needed_len, "Eviction did not free enough space."

        allocated = merged[:needed_len]
        self._free_slots = merged[needed_len:]
        return allocated

    def free_and_cache_finished_req(
        self,
        old_handle: BaseCacheHandle,
        input_ids: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        in_cache_len = self.manager.insert_prefix(input_ids, indices)
        self._free(indices[old_handle.cached_len : in_cache_len])
        self.unlock(old_handle)

    def check_integrity(self) -> None:
        self.manager.check_integrity()
        if len(self._free_slots) + self.manager.size_info.total_size != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_slots({len(self._free_slots)}) +"
                f" total_size({self.manager.size_info.total_size}) != num_pages({self.num_pages})"
            )
