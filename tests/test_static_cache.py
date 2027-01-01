import torch
import pytest

from minigpt.cache import StaticKVCache


def test_cache_append():

    cache = StaticKVCache(capacity=16)

    keys = torch.randn(1, 4, 3, 32)
    values = torch.randn(1, 4, 3, 32)

    stored_keys, stored_values = cache.append(keys, values)

    assert cache.length == 3
    assert cache.keys.shape == (1, 4, 16, 32)

    torch.testing.assert_close(stored_keys, keys)
    torch.testing.assert_close(stored_values, values)


def test_cache_preserves_memory():

    cache = StaticKVCache(capacity=16)

    x = torch.randn(1, 4, 1, 32)

    cache.append(x, x)

    original_keys = cache.keys
    original_values = cache.values

    cache.append(x, x)

    assert cache.keys is original_keys
    assert cache.values is original_values
    assert cache.length == 2


def test_cache_overflow():

    cache = StaticKVCache(capacity=2)

    x = torch.randn(1, 4, 3, 32)

    with pytest.raises(ValueError):
        cache.append(x, x)


def test_cache_reset():

    cache = StaticKVCache(capacity=16)

    x = torch.randn(1, 4, 3, 32)

    cache.append(x, x)

    original_keys = cache.keys

    cache.reset()

    assert cache.length == 0
    assert cache.keys is original_keys

    new_keys, _ = cache.append(x, x)

    assert new_keys.shape[2] == 3
    torch.testing.assert_close(new_keys, x)
