"""Small files that several threads or programs read and replace.

On Windows a file cannot be replaced while someone reads it, nor opened at the moment it is replaced, and a virus scanner may
hold it as well. Each lasts for milliseconds, so it is tried again for a moment; the last failure goes to the caller.
Threads of this program take turns: with many of them reading, a replacement might otherwise never find its moment.
"""
from __future__ import annotations

import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")
_turn = threading.RLock()  # held for one attempt, never while waiting for the next

# Seconds before each further attempt, 0.6 in all.
WAITS = (0.01, 0.02, 0.04, 0.08, 0.15, 0.3)


def _patiently(step: Callable[[], T]) -> T:
    for wait in WAITS:
        try:
            with _turn:
                return step()
        except PermissionError:
            time.sleep(wait)
    with _turn:
        return step()


def replace(source: Path, target: Path) -> None:
    _patiently(lambda: os.replace(source, target))


def read_text(path: Path) -> str:
    return _patiently(lambda: path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    """Put `text` in place of the file at once: a reader sees the old text or the new, and a failure keeps the old."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def lease(folder: Path) -> sqlite3.Connection | None:
    """The folder, for whoever works on it: None while someone else has it, also in another process. Closing the
    connection gives it back, and so does a crash."""
    held = sqlite3.connect(folder / ".lease.sqlite", timeout=0, check_same_thread=False)
    try:
        held.execute("BEGIN IMMEDIATE")
    except sqlite3.Error as exc:
        held.close()
        if getattr(exc, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            return None
        raise
    return held
