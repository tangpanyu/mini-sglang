"""GLM storage. Token loc, pooled-index slot and recurrent slot are distinct IDs."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from minisgl.models.glm_config import GlmConfig


@dataclass(eq=False)
class GlmReqKvInfo:
    """Mini's Req.kv handle; mamba_pool_idx is a physical recurrent slot ID.

    length tracks committed state, not a promise of a published tree checkpoint.
    Index history/tail metadata belongs to this pool, never to PrefillAdder.
    """
    mamba_pool_idx: int
    index_slots: list[int] = field(default_factory=list)
    length: int = 0
    released: bool = False
    group_budget: int = 0


class GlmPool:
    def __init__(
        self,
        config: GlmConfig,
        num_tokens: int,
        num_states: int,
        device,
        dtype,
        tp_size=1,
        num_index_slots=None,
    ):
        self.config, self.device, self.dtype = config, torch.device(device), dtype
        self.num_layers = config.num_layers
        self.kda_map = {layer: i for i, layer in enumerate(config.kda_layers)}
        self.dsa_map = {layer: i for i, layer in enumerate(config.dsa_layers)}
        h, d, w = (
            config.linear_num_heads // tp_size,
            config.linear_head_dim,
            config.short_conv_kernel_size,
        )
        if config.linear_num_heads % tp_size:
            raise ValueError("KDA heads must divide TP size")
        self.recurrent = torch.zeros(
            len(self.kda_map), num_states, h, d, d, device=device, dtype=torch.float32
        )
        self.conv = torch.zeros(
            len(self.kda_map), num_states, 3 * h * d, w - 1, device=device, dtype=dtype
        )
        self.latent = torch.empty(
            len(self.dsa_map), num_tokens, config.kv_lora_rank, device=device, dtype=dtype
        )
        groups = num_index_slots or (num_tokens // config.index_kpool + num_states)
        self.index_keys = torch.empty(
            len(self.dsa_map), groups, config.index_head_dim, device=device, dtype=dtype
        )
        self.tail_keys = torch.zeros(
            len(self.dsa_map),
            num_states,
            config.index_kpool,
            config.index_head_dim,
            device=device,
            dtype=dtype,
        )
        self.tail_scores = torch.zeros_like(self.tail_keys)
        self._free_states = list(range(num_states - 1, -1, -1))
        self._free_groups = list(range(groups - 1, -1, -1))
        self._group_refs = [0] * groups
        self._live: dict[int, GlmReqKvInfo] = {}
        self._canonical_groups = {}
        self._group_keys = {}

    @staticmethod
    def state_bytes(config, dtype, tp_size):
        h, d = config.linear_num_heads // tp_size, config.linear_head_dim
        return (
            len(config.kda_layers)
            * (h * d * d * 4 + 3 * h * d * (config.short_conv_kernel_size - 1) * dtype.itemsize)
            + len(config.dsa_layers)
            * 2
            * config.index_kpool
            * config.index_head_dim
            * dtype.itemsize
        )

    @property
    def available_states(self):
        return len(self._free_states)

    @property
    def available_groups(self):
        return len(self._free_groups)

    @property
    def unreserved_groups(self):
        return self.available_groups - sum(s.group_budget for s in self._live.values())

    def reserve_capacity(self, state, target_length):
        self._validate(state)
        needed = max(0, target_length // self.config.index_kpool - len(state.index_slots))
        if needed > self.unreserved_groups + state.group_budget:
            raise RuntimeError("GLM index capacity was not available at admission")
        state.group_budget = needed

    def extra_slots_needed(self, target_length, cached_len):
        return target_length // self.config.index_kpool - cached_len // self.config.index_kpool

    def allocate(self, source: GlmReqKvInfo | None = None):
        if source is not None:
            self._validate(source)
        if not self._free_states:
            raise RuntimeError("GLM recurrent pool exhausted")
        slot = self._free_states.pop()
        state = GlmReqKvInfo(slot)
        self._live[slot] = state
        for tensor in (self.recurrent, self.conv, self.tail_keys, self.tail_scores):
            if source is None:
                tensor[:, slot].zero_()
            else:
                tensor[:, slot].copy_(tensor[:, source.mamba_pool_idx])
        if source:
            state.length = source.length
            state.index_slots = list(source.index_slots)
            for group in state.index_slots:
                self._group_refs[group] += 1
        return state

    def reserve_groups(self, state, target_length):
        self._validate(state)
        needed = target_length // self.config.index_kpool - len(state.index_slots)
        if needed < 0:
            raise RuntimeError("Cannot rewind an active KPool mapping")
        if needed > self.unreserved_groups + state.group_budget:
            raise RuntimeError("GLM index pool exhausted")
        state.group_budget = max(0, state.group_budget - needed)
        for _ in range(needed):
            group = self._free_groups.pop()
            self._group_refs[group] = 1
            state.index_slots.append(group)

    def _release_group(self, group):
        self._group_refs[group] -= 1
        if self._group_refs[group] == 0:
            self._free_groups.append(group)
            key = self._group_keys.pop(group, None)
            if key is not None:
                del self._canonical_groups[key]

    def canonicalize_groups(self, state, token_locations):
        """Share completed index groups after radix has canonicalized token locs.

        This prevents recomputed prefixes from keeping duplicate index histories
        alive in different endpoint checkpoints. Partial tails never enter here.
        """
        self._validate(state)
        p = self.config.index_kpool
        locations = token_locations.tolist()
        for i in range(len(locations) // p):
            key = tuple(locations[i * p : (i + 1) * p])
            group = state.index_slots[i]
            canonical = self._canonical_groups.get(key)
            if canonical is None:
                self._canonical_groups[key] = group
                self._group_keys[group] = key
            elif canonical != group:
                self._group_refs[canonical] += 1
                self._release_group(group)
                state.index_slots[i] = canonical

    def release(self, state):
        self._validate(state)
        for group in state.index_slots:
            self._release_group(group)
        del self._live[state.mamba_pool_idx]
        self._free_states.append(state.mamba_pool_idx)
        state.released = True

    def _validate(self, state):
        if state.released or self._live.get(state.mamba_pool_idx) is not state:
            raise RuntimeError("Invalid or already released GLM state")

    def check_integrity(self):
        assert len(self._live) + len(self._free_states) == self.recurrent.shape[1]
        assert len(set(self._free_states)) == len(self._free_states)
        refs = [0] * len(self._group_refs)
        for state in self._live.values():
            assert state.mamba_pool_idx not in self._free_states
            for group in state.index_slots:
                refs[group] += 1
        assert refs == self._group_refs
        assert self.unreserved_groups >= 0
        assert sorted(self._free_groups) == [i for i, count in enumerate(refs) if count == 0]
