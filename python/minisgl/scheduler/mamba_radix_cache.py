"""Joint radix matches and request-owned copies of recurrent checkpoints."""

from dataclasses import dataclass

import torch
from minisgl.kvcache.radix_manager import RadixCacheHandle

from .cache import CacheManager


@dataclass(frozen=True)
class MambaCacheHandle(RadixCacheHandle):
    backfill_len: int = 0


class MambaRadixCache(CacheManager):
    """Radix plus immutable recurrent checkpoints, named after SGLang's cache.

    The pool owns state tensors and any auxiliary history (GLM: KPool). Its
    allocation/copy/reservation/canonicalization operations define that layout;
    this class owns joint matching, locks, endpoint publication and eviction.
    This is the eager subset, not SGLang's controller or ping-pong machinery.
    """
    def __init__(
        self,
        device,
        num_pages,
        pool,
        checkpoint_interval=64,
        checkpoint_capacity=32,
        cache_type="radix",
    ):
        super().__init__(device, num_pages, "radix")
        self.pool = pool
        self.interval = checkpoint_interval
        self.capacity = checkpoint_capacity
        self.enabled = cache_type == "radix"
        self.checkpoints = {}
        self.manager.on_evict = self._drop_checkpoint
        self.hits = []

    @property
    def chunk_size(self):
        return self.interval

    def can_admit(self):
        return self.ensure_state()

    def can_allocate(self, req, handle):
        needed = self.pool.extra_slots_needed(req.input_len + req.output_len, handle.cached_len)
        return self.ensure_index_capacity(needed)

    def prefill_chunk_size(self, handle, cached_len, remain_len, budget):
        size = min(budget, remain_len)
        if cached_len < handle.backfill_len < cached_len + size:
            size = handle.backfill_len - cached_len
        if size < remain_len:
            size = (cached_len + size) // self.interval * self.interval - cached_len
            assert size > 0, "Prefill budget must cover one checkpoint interval"
        return size

    def _drop_checkpoint(self, node):
        if node.checkpoint is not None:
            self.pool.release(node.checkpoint)
            node.checkpoint = None
            self.checkpoints.pop(node.uuid, None)

    def _evict_checkpoint(self):
        eligible = [n for n in self.checkpoints.values() if n.ref_count == 0]
        if not eligible:
            return False
        self._drop_checkpoint(min(eligible, key=lambda n: n.timestamp))
        return True

    def ensure_state(self):
        while not self.pool.available_states:
            if not self._evict_checkpoint():
                return False
        return True

    def ensure_index_capacity(self, needed):
        while needed > self.pool.unreserved_groups:
            if not self._evict_checkpoint():
                return False
        return True

    def match_req(self, req):
        root = self.manager.root_node
        if not self.enabled:
            return MambaCacheHandle(0, root), self.manager.empty_tensor
        structural, _ = self.manager.match_prefix(req.input_ids[: req.input_len - 1])
        aligned = structural.cached_len // self.interval * self.interval
        if not aligned:
            return MambaCacheHandle(0, root), self.manager.empty_tensor
        handle, _ = self.manager.match_prefix(req.input_ids[:aligned])
        node, length = handle.node, aligned
        while not node.is_root() and node.checkpoint is None:
            length -= node.length
            node = node.parent
        if node.is_root():
            return MambaCacheHandle(0, node, aligned), self.manager.empty_tensor
        values = []
        cursor = node
        while not cursor.is_root():
            values.append(cursor.value)
            cursor = cursor.parent
        return MambaCacheHandle(length, node, aligned if aligned > length else 0), torch.cat(
            values[::-1]
        )

    def alloc_req_state(self, handle, max_length=None):
        # Prefix is locked by admission before copying or evicting any checkpoint.
        if not self.ensure_state():
            raise RuntimeError("No recurrent slot available after admission")
        state = self.pool.allocate(handle.node.checkpoint)
        try:
            if max_length is not None:
                self.pool.reserve_capacity(state, max_length)
        except Exception:
            self.pool.release(state)
            raise
        self.hits.append(handle.cached_len)
        return state

    def free_req_state(self, state):
        if state is not None:
            self.pool.release(state)

    def prepare_req(self, req):
        self.pool.reserve_groups(req.kv, req.device_len)

    def cache_unfinished_req(self, req, page_table):
        length = req.cached_len
        if not self.enabled or length == 0 or length % self.interval:
            return
        if req.kv.length != length:
            raise RuntimeError("Cannot publish a checkpoint at a different state position")
        # At aligned boundaries KPool has no live tail. Keep at most capacity
        # checkpoints; a skipped publication never creates a false cache hit.
        while len(self.checkpoints) >= self.capacity or not self.pool.available_states:
            if not self._evict_checkpoint():
                return
        ids = req.host_ids[:length]
        loc = page_table[req.table_idx, :length].clone()
        existing = self.manager.insert_prefix(ids, loc)
        handle, canonical = self.manager.match_prefix(ids)
        self.pool.canonicalize_groups(req.kv, canonical)
        if handle.node.checkpoint is None:
            handle.node.checkpoint = self.pool.allocate(req.kv)
            self.checkpoints[handle.node.uuid] = handle.node
        # Transfer the entire computed prefix to the tree and extend protection.
        # Protect new handle before unlocking the old one (they may overlap).
        self.manager.lock_handle(handle)
        old_length = req.cache_handle.cached_len
        self.manager.lock_handle(req.cache_handle, unlock=True)
        self._free(loc[old_length:existing])
        page_table[req.table_idx, :length].copy_(canonical)
        req.cache_handle = MambaCacheHandle(length, handle.node)

    def cache_finished_req(self, req, page_table):
        # Unpublished suffixes are request-owned. Published token ranges remain
        # owned by the tree; active recurrent/index references are released once.
        self._free(page_table[req.table_idx, req.cache_handle.cached_len : req.cached_len].clone())
        self.unlock(req.cache_handle)
        self.pool.release(req.kv)
        self.active.pop(req.uid, None)

    def abort(self, req, page_table):
        self._free(
            page_table[req.table_idx, req.cache_handle.cached_len : req.kv_allocated_len].clone()
        )
        self.unlock(req.cache_handle)
        self.pool.release(req.kv)
        self.active.pop(req.uid, None)

    def check_integrity(self):
        super().check_integrity()
        self.pool.check_integrity()

    def reset(self):
        if self.manager.protected_size:
            raise RuntimeError("Cannot reset hybrid cache with live requests")
        self._free(self.manager.evict(self.manager.evictable_size))
        self.check_integrity()
