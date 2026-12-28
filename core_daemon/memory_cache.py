"""Keep immutable work products in process by byte cost. A cache miss never limits the job."""
from __future__ import annotations

import hashlib
import sys
import threading
from collections import OrderedDict
from functools import wraps


def digest(text: str) -> bytes:
    """Use an identity, never a second retained reference to a large input or data URL."""
    return hashlib.sha256(text.encode()).digest()


def footprint(value) -> int:
    """Object sizes for a tree of built-in containers. Shared members count once per entry."""
    seen = set()

    def measure(item):
        if id(item) in seen:
            return 0
        seen.add(id(item))
        amount = sys.getsizeof(item)
        if isinstance(item, dict):
            amount += sum(measure(k) + measure(v) for k, v in item.items())
        elif isinstance(item, (tuple, list)):
            amount += sum(map(measure, item))
        return amount

    return measure(value)


_MISSING = object()


class MemoryCache:
    """LRU with a byte budget, including keys. Expensive work happens outside the lock."""

    def __init__(self, budget: int):
        self.budget = budget
        self._lock = threading.Lock()
        self._entries = OrderedDict()
        self._copies = {}
        self._size = 0

    def get(self, key, default=None):
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return default
            self._entries.move_to_end(key)
            return entry[0]

    def _drop(self, key):
        _, cost, shared = self._entries.pop(key)
        self._size -= cost
        for token in shared:
            self._copies[token] -= 1
            if not self._copies[token]:
                self._size -= shared[token]
                del self._copies[token]

    def put(self, key, value, *, size=None, blocks=()):
        """With shared blocks, size covers the rest of the value. Each block must stay
        referenced by that value, so its id is stable while the entry is resident."""
        shared = {id(block): sys.getsizeof(block) for block in blocks}
        # Include the entry's tuple, OrderedDict link and per-block accounting.
        cost = 192 + footprint(key) + (footprint(value) if size is None else size) + footprint(shared)
        if cost + sum(shared.values()) > self.budget:
            return
        with self._lock:
            if key in self._entries:
                self._drop(key)
            self._entries[key] = (value, cost, shared)
            self._size += cost
            for token, amount in shared.items():
                if token not in self._copies:
                    self._size += amount
                self._copies[token] = self._copies.get(token, 0) + 1
            while self._size > self.budget:
                self._drop(next(iter(self._entries)))

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._copies.clear()
            self._size = 0

    def memoize(self, key, *, size=footprint, blocks=lambda value: ()):
        """The key function must account for all inputs that can change the output."""
        def decorate(fn):
            @wraps(fn)
            def cached(*args, **kwargs):
                ident = (fn, key(*args, **kwargs))
                old = self.get(ident, _MISSING)
                if old is not _MISSING:
                    return old
                result = fn(*args, **kwargs)
                self.put(ident, result, size=size(result), blocks=blocks(result))
                return result

            cached.cache_clear = self.clear
            return cached
        return decorate
