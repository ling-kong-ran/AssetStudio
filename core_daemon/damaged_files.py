"""Local files that cannot be read: records a list had to leave out, and settings that were set aside to save new ones.

One bad record must not take the whole list, the daemon or the start of the app with it, and it must not vanish either:
the list calls `read()` or `skipped()` and goes on, and `listed()` is what the user sees in Settings > Environment and an agent in
studio_info(status). Asking for the damaged record itself still answers with its error.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from . import shared_files
from .store import Problem

logger = logging.getLogger(__name__)
T = TypeVar("T")

_LOCK = threading.Lock()
_ROWS: dict[str, dict[str, dict[str, Any]]] = {}


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def skipped(store: Any, path: Path, error: Exception) -> None:
    """`path`, a record file of `store`, was left out of a list because of `error`."""
    if store is None:  # a command without a library: nothing to list it in
        logger.warning("damaged record skipped: %s: %s", path, error)
        return
    key = str(path)
    row = {"path": key, "detail": str(error), "stamp": _stamp(path)}
    with _LOCK:
        rows = _ROWS.setdefault(str(store.root), {})
        known = rows.get(key)
        rows[key] = row
    if known is None or known["stamp"] != row["stamp"]:
        logger.warning("damaged record skipped: %s: %s", path, error)


def read(store: Any, path: Path) -> dict[str, Any] | None:
    """The JSON object in a record file of a list, or None after `skipped()` when the file does not hold one."""
    try:
        data = json.loads(shared_files.read_text(path))
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
    except (OSError, ValueError) as exc:
        skipped(store, path, exc)
        return None
    return data


def listed(store: Any) -> list[dict[str, str]]:
    """The records skipped so far: `[{"path", "detail"}]`. One that was repaired or deleted since is no longer listed."""
    with _LOCK:
        rows = _ROWS.get(str(store.root), {})
        for key in [k for k, row in rows.items() if row["stamp"] is None or _stamp(Path(k)) != row["stamp"]]:
            del rows[key]
        return [{"path": row["path"], "detail": row["detail"]} for _, row in sorted(rows.items())]


def set_aside(store: Any, path: Path, error: Exception) -> Path:
    """Moves a file that nobody can read next to its place, so that a new one can take it, and lists it. OSError: it cannot be moved."""
    kept = path.with_name(f"{path.name}.damaged-{int(time.time())}")
    os.replace(path, kept)
    skipped(store, kept, error)
    return kept


def for_saving(store: Any, path: Path, read: Callable[[], T]) -> T:
    """`read()`: the settings or cache in `path` that the caller is about to change and write back.

    When the file is damaged, reading it answers with its error everywhere else. Saving must still work, or nothing in the
    app could repair it: the damaged file is kept next to its place, listed for the user, and `read()` starts anew.

    A file the system does not let us open is not damaged. It is tried again for a moment, as another thread or program may be
    using it; after that the error goes to the caller and the file stays where it is.
    """
    def occupied(exc: Problem) -> bool:
        return isinstance(exc.__cause__, PermissionError)

    for wait in shared_files.WAITS:
        try:
            return read()
        except Problem as exc:
            if not occupied(exc):
                break
            time.sleep(wait)
    try:
        return read()
    except Problem as exc:
        if occupied(exc):
            raise
        try:
            set_aside(store, path, exc)
        except OSError:
            raise exc from None
        return read()
