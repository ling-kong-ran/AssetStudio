"""One LangGraph SqliteSaver per store root, living in the same `workflows.db` file as the workflow records."""

from __future__ import annotations

import sqlite3
import threading
import zlib
from pathlib import Path

import ormsgpack
from langgraph.checkpoint.serde.jsonplus import EXT_NUMPY_ARRAY, JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from ..i18n import tr
from ..store import Problem
from . import positions

_lock = threading.Lock()
_savers: dict[Path, tuple[SqliteSaver, sqlite3.Connection]] = {}


# The classes in a saved state are LangGraph's own. Whatever a step returns is plain data.
OWN = frozenset(("langgraph.types", name) for name in ("Command", "Interrupt", "Overwrite", "Send"))


def _plain(data: bytes):
    """Refuses saved values with an object of any other class in them."""
    others: set[str] = set()
    extensions = False

    def look(code: int, inner: bytes) -> None:  # what is raised in here loses its words
        nonlocal extensions
        extensions = True
        if code == EXT_NUMPY_ARRAY:
            others.add("numpy.ndarray")
            return
        module, name = ormsgpack.unpackb(inner, ext_hook=look, option=ormsgpack.OPT_NON_STR_KEYS)[:2]
        if (module, name) not in OWN:
            others.add(f"{module}.{name}")

    plain = ormsgpack.unpackb(data, ext_hook=look, option=ormsgpack.OPT_NON_STR_KEYS)
    if others:
        raise TypeError(f"the state of a run is plain data, not {', '.join(sorted(others))}")
    # The validator already decoded this value. Only LangGraph's own extensions need revival.
    return extensions, None if extensions else plain


class WorkflowSerializer(JsonPlusSerializer):
    """What a run needs to go on, also after an update of the app: plain data, which reads the same in every version.

    LangGraph would also write an object of any class, and give back a plain dict with a line in the log when that class is no longer
    there. Here the step that returns one fails, and so does reading one.

    Large graph states repeat plans and evidence on every superstep, so they are compressed. Small or incompressible values, and
    values outside the bounded decoder's size range, keep LangGraph's native encoding.
    """
    _tag = "assetstudio-msgpack-z1"
    _limit = 64 * 1024 * 1024

    def dumps_typed(self, obj):
        kind, data = super().dumps_typed(obj)
        if kind == "msgpack":
            _plain(data)
            if 65536 <= len(data) <= self._limit:
                packed = zlib.compress(data, 1)
                if len(packed) < len(data) * 0.85:
                    return self._tag, packed
        return kind, data

    def loads_typed(self, data):
        kind, blob = data
        try:
            if kind == self._tag:
                stream = zlib.decompressobj()
                blob = stream.decompress(blob, self._limit + 1)
                if len(blob) > self._limit or not stream.eof or stream.unused_data:
                    raise ValueError("Invalid or oversized workflow checkpoint")
                kind = "msgpack"
            if kind == "msgpack":
                extensions, plain = _plain(blob)
                if not extensions:
                    return plain
            return super().loads_typed((kind, blob))
        except (ValueError, TypeError, NotImplementedError, zlib.error) as exc:
            raise Problem(409, tr("这次运行存下的进度读不出来：{reason}。可以从头重建", reason=exc),
                          code="WORKFLOW_STATE_UNREADABLE") from exc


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
        positions.setup(conn)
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
    saver = open_saver(store)
    saver.delete_thread(run_id)
    with saver.cursor() as db:
        db.execute("DELETE FROM workflow_position_versions WHERE thread_id=?", (run_id,))


def drop_checkpoint(store, run_id: str, checkpoint_id: str) -> None:
    """Take back the newest checkpoint of a run: the one before it is its state again."""
    with open_saver(store).cursor() as db:
        for table in ("writes", "checkpoints"):
            db.execute(f"DELETE FROM {table} WHERE thread_id=? AND checkpoint_id=?", (run_id, checkpoint_id))
