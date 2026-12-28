import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from core_daemon.memory_cache import MemoryCache, digest, footprint


def test_eviction_observes_bytes_recency_and_a_replaced_entry():
    cache = MemoryCache(10_000)
    cache.put("a", b"a" * 2900)
    cache.put("b", b"b" * 2900)
    cache.put("b", b"B" * 2900)
    cache.put("c", b"c" * 2900)
    assert cache.get("a") is not None
    cache.put("d", b"d" * 2900)
    assert cache.get("b") is None
    assert [cache.get(k)[:1] for k in "acd"] == [b"a", b"c", b"d"]
    cache.put("e", bytes(12000))
    assert cache.get("e") is None and cache.get("a") is not None
    cache.clear()
    assert cache.get("c") is None


def test_digest_keeps_no_raw_source_and_a_miss_is_not_a_job_limit():
    class Source(str):
        pass

    made = []
    cache = MemoryCache(8192)

    @cache.memoize(lambda content, size: (digest(content), size))
    def work(content, size):
        made.append(size)
        return bytes(size)

    text = Source("ab" * 120000)
    ref = weakref.ref(text)
    first = work(text, 800)
    del text
    gc.collect()
    assert ref() is None
    assert work("ab" * 120000, 800) is first
    assert work("ab", 9000) == work("ab", 9000)
    assert made == [800, 9000, 9000]
    work.cache_clear()
    assert work("ab" * 120000, 800) is not first


def test_failed_work_never_becomes_a_hit_and_values_from_distinct_functions_are_separate():
    cache = MemoryCache(8192)
    calls = []

    @cache.memoize(digest)
    def read(text):
        calls.append(text)
        if len(calls) == 1:
            raise ValueError("not ready")

    @cache.memoize(digest)
    def size(text):
        return len(text)

    with pytest.raises(ValueError, match="not ready"):
        read("one")
    assert size("one") == 3
    assert read("one") is None and read("one") is None
    assert calls == ["one", "one"]


def test_shared_immutable_buffers_are_charged_until_the_last_copy_is_evicted():
    cache = MemoryCache(20000)
    original = bytes(15000)
    for key in range(3):
        cache.put(key, [original], size=64, blocks=[original, original])
    assert all(cache.get(k)[0] is original for k in range(3))
    cache.put("big", bytes(8500))
    assert all(cache.get(k) is None for k in range(3))
    assert cache.get("big") == bytes(8500)
    cache.put(0, [original], size=64, blocks=[original])
    cache.put("small", bytes(1500))
    assert cache.get("big") is None and cache.get(0) and cache.get("small")


def test_account_for_shared_members_and_parallel_writers():
    data = bytes(25000)
    assert 25000 < footprint({"a": [data], "b": (data,)}) < 27000
    cache = MemoryCache(60000)

    def fetch(i):
        cache.put(i, data)
        assert cache.get(i) in (None, data)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, list(range(200)) * 2))
    assert sum(cache.get(i) is data for i in range(200)) == 2
