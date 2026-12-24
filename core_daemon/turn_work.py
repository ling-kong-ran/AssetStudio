"""What an agent turn, or a task on a model website, made or changed, recorded where it is saved.

Several agents and the person work in one library at the same time, so "the newest thing that was not there before"
says nothing about who made it. While a tool of a turn runs, `CURRENT` holds the turn's id. The jobs it starts copy
the context, so what they save later belongs to the same turn. Every place that saves something calls `note`.
"""

from __future__ import annotations

import contextlib
import contextvars
import time
from contextlib import closing
from typing import Any, Iterator

CURRENT: contextvars.ContextVar[str] = contextvars.ContextVar("agent_turn", default="")

_SCHEMA = """CREATE TABLE IF NOT EXISTS turn_work(
  turnId TEXT NOT NULL, kind TEXT NOT NULL, itemId TEXT NOT NULL, at REAL NOT NULL, PRIMARY KEY(turnId, kind, itemId))"""


@contextlib.contextmanager
def use(turn_id: str) -> Iterator[None]:
    token = CURRENT.set(turn_id)
    try:
        yield
    finally:
        CURRENT.reset(token)


def note_in_tx(db: Any, kind: str, item_id: str) -> None:
    """The running turn, if there is one, just made or changed this. The last change counts as its time."""
    turn_id = CURRENT.get()
    if not turn_id or not item_id:
        return
    db.execute(_SCHEMA)
    db.execute("INSERT OR REPLACE INTO turn_work(turnId, kind, itemId, at) VALUES(?,?,?,?)",
               (turn_id, kind, str(item_id), time.time()))


def note(store: Any, kind: str, item_id: str) -> None:
    if CURRENT.get() and item_id:
        with store.write() as db:
            note_in_tx(db, kind, item_id)


def times(store: Any, turn_id: str, kind: str) -> list[tuple[str, float]]:
    """What a turn made or changed of one kind and when it last did, the latest first."""
    with closing(store.connect()) as db:
        db.execute(_SCHEMA)
        rows = db.execute("SELECT itemId, at FROM turn_work WHERE turnId=? AND kind=? ORDER BY at DESC, rowid DESC",
                          (turn_id, kind)).fetchall()
    return [(str(row[0]), float(row[1])) for row in rows]


def of(store: Any, turn_id: str, kind: str) -> list[str]:
    """The ids of one kind that a turn made or changed, the latest first."""
    return [ident for ident, _ in times(store, turn_id, kind)]


def all_of(store: Any, turn_id: str) -> list[tuple[str, str]]:
    """(kind, id) of everything a turn made or changed, the earliest first."""
    with closing(store.connect()) as db:
        db.execute(_SCHEMA)
        return [(str(row[0]), str(row[1])) for row in db.execute(
            "SELECT kind, itemId FROM turn_work WHERE turnId=? ORDER BY at, rowid", (turn_id,))]


def forget(store: Any, turn_id: str) -> None:
    with store.write() as db:
        db.execute(_SCHEMA)
        db.execute("DELETE FROM turn_work WHERE turnId=?", (turn_id,))


def hand_over(store: Any, giver: str, taker: str, kind: str, item_id: str) -> None:
    """Something that was made under one id is the work of another from now on."""
    with store.write() as db:
        db.execute(_SCHEMA)
        db.execute("DELETE FROM turn_work WHERE turnId=? AND kind=? AND itemId=?", (giver, kind, item_id))
        db.execute("INSERT OR REPLACE INTO turn_work(turnId, kind, itemId, at) VALUES(?,?,?,?)", (taker, kind, item_id, time.time()))
