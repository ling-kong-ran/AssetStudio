"""Desktop OS notification channel polled by the Electron main process."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from ... import store as store_mod
from ..types import ChannelMessage

DEFAULT_POLL_WINDOW_S = 10.0
MAX_PENDING_ITEMS = 100


class DesktopOSChannel:
    """Thread-safe bounded queue polled by Electron (`pending`) and acknowledged (`ack`)."""

    id: str = "desktop_os"

    def __init__(
        self,
        *,
        enabled: Callable[[], bool] | bool = True,
        now: Callable[[], float] = time.time,
        poll_window_s: float = DEFAULT_POLL_WINDOW_S,
        max_items: int = MAX_PENDING_ITEMS,
        on_ack: Callable[[dict[str, Any], bool], None] | None = None,
    ) -> None:
        self._enabled = enabled
        self._now = now
        self._poll_window_s = float(poll_window_s)
        self._max_items = max(1, int(max_items))
        self._on_ack = on_ack

        self._lock = threading.Lock()
        self._items: deque[dict[str, Any]] = deque(maxlen=self._max_items)
        # The desktop app remembers the last id it saw, so ids must keep rising across restarts of the daemon.
        self._next_id = int(now() * 1000)
        self._last_poll_at: float | None = None
        self._fetched: set[int] = set()

    def available(self) -> bool:
        """Whether the desktop app has polled within the poll window."""
        with self._lock:
            last = self._last_poll_at
        if last is None:
            return False
        return (self._now() - last) < self._poll_window_s

    def ready(self) -> bool:
        is_enabled = bool(self._enabled()) if callable(self._enabled) else bool(self._enabled)
        return is_enabled and self.available()

    def send(self, message: ChannelMessage) -> str | None:
        clean = dict(message)
        clean.pop("actionToken", None)
        with self._lock:
            if clean.get("event") == "resolved":
                # Not fetched yet: there is nothing to close, it just must not pop up any more.
                same = [i for i in self._items if i.get("interruptId") == clean.get("interruptId")]
                unseen = [i for i in same if i["id"] not in self._fetched]
                for item in unseen:
                    self._items.remove(item)
                if unseen and len(unseen) == len(same):
                    return None
            self._next_id += 1
            item_id = self._next_id
            entry = {**clean, "id": item_id}
            self._items.append(entry)
        return str(item_id)

    def pending(self, after: int | str | None = 0) -> list[dict[str, Any]]:
        """Record a desktop poll and return queued notifications with `id > after`."""
        since = 0
        if after is not None and str(after).strip() != "":
            try:
                since = int(after)
            except (ValueError, TypeError) as exc:
                raise store_mod.Problem(422, f"Invalid cursor 'after': {after!r}", code="INVALID_CURSOR") from exc
        with self._lock:
            self._last_poll_at = self._now()
            out = [dict(item) for item in self._items if item["id"] > since]
            self._fetched.update(item["id"] for item in out)
            self._fetched.intersection_update(item["id"] for item in self._items)
            return out

    def ack(self, item_id: int | str, clicked: bool = False) -> bool:
        """Remove an acknowledged notification by id; returns True if it was present."""
        try:
            target = int(item_id)
        except (ValueError, TypeError):
            return False
        removed: dict[str, Any] | None = None
        with self._lock:
            for item in self._items:
                if item["id"] == target:
                    removed = item
                    self._items.remove(item)
                    break
        if removed is not None and callable(self._on_ack):
            self._on_ack(dict(removed), bool(clicked))
        return removed is not None
