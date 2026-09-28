import pytest
import torch
from minisgl.kvcache.radix_manager import RadixCacheManager, RadixTreeNode


@pytest.fixture
def cache(monkeypatch):
    def compare(node, ids):
        n = min(node.length, len(ids))
        mismatch = (node._key[:n] != ids[:n]).nonzero()
        return int(mismatch[0]) if len(mismatch) else n

    monkeypatch.setattr(RadixTreeNode, "get_match_len", compare)
    return RadixCacheManager(torch.device("cpu"))


def ids(*values):
    return torch.tensor(values, dtype=torch.int32)


def test_hit_lock_split_unlock_evict(cache):
    cache.insert_prefix(ids(1, 2, 3, 4), ids(10, 11, 12, 13))
    first, values = cache.match_prefix(ids(1, 2, 3, 4))
    assert not first.node.is_root()
    cache.lock_handle(first)
    second, _ = cache.match_prefix(ids(1, 2, 9))
    cache.lock_handle(second)
    cache.check_integrity()
    assert cache.size_info.protected_size == 4
    cache.lock_handle(first, unlock=True)
    assert cache.size_info == (2, 2)
    assert cache.evict(2).tolist() == [12, 13]
    cache.lock_handle(second, unlock=True)
    cache.check_integrity()
    assert cache.evict(2).tolist() == [10, 11]
    cache.check_integrity()


def test_reset_rejects_live_handles(cache):
    cache.insert_prefix(ids(1), ids(7))
    handle, _ = cache.match_prefix(ids(1))
    cache.lock_handle(handle)
    with pytest.raises(RuntimeError):
        cache.reset()
    cache.lock_handle(handle, unlock=True)
    cache.reset()
    cache.check_integrity()
    assert cache.size_info == (0, 0)
