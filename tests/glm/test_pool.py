import pytest
import torch
from minisgl.kvcache.glm_pool import GlmPool

from .helpers import small_config


def test_snapshot_cow_index_ownership():
    pool = GlmPool(small_config(), 128, 3, "cpu", torch.float32)
    active = pool.allocate()
    pool.reserve_groups(active, 64)
    active.length = 64
    pool.recurrent[:, active.mamba_pool_idx].fill_(7)
    checkpoint = pool.allocate(active)
    branch = pool.allocate(checkpoint)
    pool.recurrent[:, branch.mamba_pool_idx].add_(1)
    assert (pool.recurrent[:, checkpoint.mamba_pool_idx] == 7).all()
    assert active.index_slots == branch.index_slots
    with pytest.raises(RuntimeError, match="exhausted"):
        pool.allocate()
    pool.release(active)
    pool.release(branch)
    pool.check_integrity()
    pool.release(checkpoint)
    pool.check_integrity()
    with pytest.raises(RuntimeError, match="released"):
        pool.release(checkpoint)
    with pytest.raises(RuntimeError, match="released"):
        pool.allocate(checkpoint)
    assert pool.available_states == 3
    new = pool.allocate()
    assert not pool.recurrent[:, new.mamba_pool_idx].count_nonzero()


def test_index_reservation_and_canonicalization():
    pool = GlmPool(small_config(), 16, 3, "cpu", torch.float32, num_index_slots=6)
    a, b = pool.allocate(), pool.allocate()
    pool.reserve_capacity(a, 16)
    with pytest.raises(RuntimeError, match="admission"):
        pool.reserve_capacity(b, 12)
    pool.reserve_groups(a, 8)
    pool.reserve_groups(b, 8)
    original = list(a.index_slots)
    pool.canonicalize_groups(a, torch.arange(8))
    pool.canonicalize_groups(b, torch.arange(8))
    assert b.index_slots == original
    pool.release(a)
    pool.check_integrity()
    pool.release(b)
    assert pool.available_groups == 6
    assert not pool._canonical_groups
