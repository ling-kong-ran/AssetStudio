"""One LangGraph SqliteSaver per store root, living in the same `workflows.db` file as the workflow records."""

from __future__ import annotations

import sqlite3
import threading
import zlib
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

_lock = threading.Lock()
_savers: dict[Path, tuple[SqliteSaver, sqlite3.Connection]] = {}


class WorkflowSerializer(JsonPlusSerializer):
    """Large graph states repeat plans and evidence on every superstep.

    Preserve LangGraph's native encoding for small or incompressible values,
    old checkpoints, and values outside the bounded decoder's size range.
    """
    _tag = "assetstudio-msgpack-z1"
    _limit = 64 * 1024 * 1024

    def dumps_typed(self, obj):
        kind, data = super().dumps_typed(obj)
        if kind == "msgpack" and 65536 <= len(data) <= self._limit:
            packed = zlib.compress(data, 1)
            if len(packed) < len(data) * 0.85:
                return self._tag, packed
        return kind, data

    def loads_typed(self, data):
        kind, blob = data
        if kind == self._tag:
            stream = zlib.decompressobj()
            payload = stream.decompress(blob, self._limit + 1)
            if len(payload) > self._limit or not stream.eof or stream.unused_data:
                raise ValueError("Invalid or oversized workflow checkpoint")
            return super().loads_typed(("msgpack", payload))
        return super().loads_typed(data)


def db_path(store) -> Path:
    return Path(store.root) / "workflows.db"


def open_saver(store) -> SqliteSaver:
    key = Path(store.root).resolve()
    with _lock:
        cached = _savers.get(key)
        if cached is not None:
            return cached[0]
        conn = sqlite3.connect(db_path(store), check_same_thread=False, timeout=15)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        saver = SqliteSaver(conn, serde=WorkflowSerializer())
        saver.setup()
        _savers[key] = (saver, conn)
        return saver


def close_saver(store) -> None:
    with _lock:
        cached = _savers.pop(Path(store.root).resolve(), None)
    if cached is not None:
        saver, conn = cached
        # A run whose step outlasted `WorkflowRuntime.close` may be saving just now. Closing the connection under a
        # statement that runs crashes the process; whoever comes after this gets an error.
        with saver.lock:
            conn.close()


def delete_thread(store, run_id: str) -> None:
    open_saver(store).delete_thread(run_id)


def drop_checkpoint(store, run_id: str, checkpoint_id: str) -> None:
    """Take back the newest checkpoint of a run: the one before it is its state again."""
    with open_saver(store).cursor() as db:
        for table in ("writes", "checkpoints"):
            db.execute(f"DELETE FROM {table} WHERE thread_id=? AND checkpoint_id=?", (run_id, checkpoint_id))
