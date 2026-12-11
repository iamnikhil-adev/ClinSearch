"""Unit tests for the TTL cache and the service-level query caching."""

from __future__ import annotations

from clinsearch.service.cache import TTLCache


def test_returns_cached_value_and_counts_hits() -> None:
    cache: TTLCache[int] = TTLCache(max_entries=2, ttl_s=60.0)
    assert cache.get("a") is None
    cache.put("a", 1)
    assert cache.get("a") == 1
    assert (cache.hits, cache.misses) == (1, 1)


def test_evicts_least_recently_used() -> None:
    cache: TTLCache[int] = TTLCache(max_entries=2, ttl_s=60.0)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # refresh "a"
    cache.put("c", 3)  # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert len(cache) == 2


def test_entries_expire() -> None:
    now = [0.0]
    cache: TTLCache[int] = TTLCache(max_entries=2, ttl_s=10.0, clock=lambda: now[0])
    cache.put("a", 1)
    now[0] = 11.0
    assert cache.get("a") is None
    assert len(cache) == 0


def test_zero_entries_disables_cache() -> None:
    cache: TTLCache[int] = TTLCache(max_entries=0, ttl_s=60.0)
    cache.put("a", 1)
    assert cache.get("a") is None
