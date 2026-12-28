"""Small navigation index for the current branch, shared by the run page and rollback.

Only LangGraph interprets checkpoints and pending writes. Ask it for an explicit historical
state on an index miss or when a step's actual inputs, outputs or interrupt are needed.
Changing a checkpoint or its writes invalidates the row and the thread's in-memory entry,
including replacements that change neither the latest checkpoint ID nor the row count.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import NamedTuple

from ..i18n import tr
from ..store import Problem


def setup(conn):
    with conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS workflow_positions(
            thread_id TEXT NOT NULL, checkpoint_id TEXT NOT NULL, edition INTEGER NOT NULL,
            created_at TEXT NOT NULL, source TEXT NOT NULL, following TEXT NOT NULL, waits TEXT NOT NULL,
            PRIMARY KEY(thread_id, checkpoint_id)) WITHOUT ROWID""")
        conn.execute("""CREATE TABLE IF NOT EXISTS workflow_position_versions(
            thread_id TEXT PRIMARY KEY, revision INTEGER NOT NULL) WITHOUT ROWID""")
        for table in ("checkpoints", "writes"):
            for event, row in (("INSERT", "new"), ("DELETE", "old"), ("UPDATE", "old")):
                conn.execute(f"""CREATE TRIGGER IF NOT EXISTS workflow_index_{table}_{event}
                    AFTER {event} ON {table} WHEN {row}.checkpoint_ns = ''
                    BEGIN
                      DELETE FROM workflow_positions
                        WHERE thread_id={row}.thread_id AND checkpoint_id={row}.checkpoint_id;
                      INSERT INTO workflow_position_versions VALUES({row}.thread_id,1)
                        ON CONFLICT(thread_id) DO UPDATE SET revision=revision+1;
                    END""")


class Task(NamedTuple):
    link: str
    key: str
    after: tuple[str, ...]
    state: str


def _schedule(items, link):
    """Only identifiers and execution facts belong in this index. Neither child inputs nor results do."""
    for item in items:
        data = item.value
        if not isinstance(data, dict) or data.get("wait") != "children":
            continue
        active = {row["key"] for row in data["children"]}
        note = data.get("progress")
        if note is not None:
            needs, accepted, rejected = note["needs"], set(note["accepted"]), set(note["rejected"])
        else:
            # Plain waits and checkpoints written before complete schedules were recorded.
            needs = data.get("plan", {row["key"]: [] for row in data["children"]})
            accepted, rejected = set(), set()
        for key, sources in needs.items():
            state = ("accepted" if key in accepted else "rejected" if key in rejected else
                     "dispatched" if key in active else "waiting")
            yield Task(link(item), key, tuple(sources), state)


@dataclass(frozen=True)
class Position:
    checkpoint_id: str
    created_at: str
    source: str
    next: tuple[str, ...]
    waits: tuple[str, ...]
    tasks: tuple[Task, ...] = ()


def mark(saver, thread):
    with saver.lock:
        return _mark(saver.conn, thread)


def _mark(conn, thread):
    return conn.execute(
        "SELECT (SELECT MAX(checkpoint_id) FROM checkpoints WHERE thread_id=? AND checkpoint_ns=''),"
        " (SELECT revision FROM workflow_position_versions WHERE thread_id=?)", (thread, thread),
    ).fetchone()


def _missing(ident):
    return Problem(409, tr("这次运行存下的进度读不出来：{reason}。可以从头重建", reason=ident),
                   code="WORKFLOW_STATE_UNREADABLE")


def snapshot(graph, cfg, ident):
    snap = graph.get_state({**cfg, "configurable": {**cfg["configurable"], "checkpoint_ns": "", "checkpoint_id": ident}})
    if (snap.config["configurable"].get("checkpoint_id") != ident or not snap.metadata
            or not snap.created_at or "source" not in snap.metadata):
        raise _missing(ident)
    return snap


def _cached(current, at, source, following, waits):
    if at is None:
        return None
    try:
        datetime.fromisoformat(at)
        steps, parts = json.loads(following), json.loads(waits)
        if parts == []:
            links, tasks = [], []
        elif isinstance(parts, dict) and isinstance(parts.get("tasks"), list):
            links, tasks = parts["links"], []
            for row in parts["tasks"]:
                if not isinstance(row, list) or len(row) != 4:
                    return None
                link, key, after, state = row
                if (not isinstance(key, str) or link not in links or not isinstance(after, list)
                        or not all(isinstance(k, str) for k in after)
                        or state not in ("accepted", "rejected", "dispatched", "waiting")):
                    return None
                tasks.append(Task(link, key, tuple(after), state))
        else:
            # Old rows only listed the interrupt ids. Rebuild these from their original checkpoint.
            return None
    except (ValueError, KeyError, TypeError, RecursionError):
        return None  # Only a derived index. Retry from the original checkpoint below.
    if not isinstance(source, str) or not all(isinstance(items, list) and all(isinstance(v, str) for v in items)
                                              for items in (steps, links)):
        return None
    return Position(current, at, source, tuple(steps), tuple(links), tuple(tasks))


def read(graph, cfg, edition, link, unread: list[Problem]) -> list[Position]:
    saver, thread = graph.checkpointer, cfg["configurable"]["thread_id"]
    with saver.lock:
        start = _mark(saver.conn, thread)
        rows = saver.conn.execute(
            """SELECT c.checkpoint_id, c.parent_checkpoint_id, p.created_at, p.source, p.following, p.waits
                 FROM checkpoints c LEFT JOIN workflow_positions p
                   ON p.thread_id=c.thread_id AND p.checkpoint_id=c.checkpoint_id AND p.edition=?
                WHERE c.thread_id=? AND c.checkpoint_ns=''""", (edition, thread)).fetchall()
    by_id = {row[0]: row[1:] for row in rows}
    chain, fresh = [], []
    current = start[0]
    while current is not None:
        if current not in by_id:  # A missing parent or a cycle must not turn into an apparent root.
            unread.append(_missing(current))
            break
        parent, *cached = by_id.pop(current)
        point = _cached(current, *cached)
        if point is None:
            try:
                snap = snapshot(graph, cfg, current)
            except Problem as exc:
                # Report the unread portion without retaining the deserializer's buffers via the traceback.
                unread.append(Problem(exc.status, str(exc), code=exc.code, extra=exc.extra))
                break
            point = Position(current, snap.created_at, snap.metadata["source"], tuple(snap.next),
                             tuple(link(item) for item in snap.interrupts), tuple(_schedule(snap.interrupts, link)))
            del snap
            fresh.append((thread, current, edition, point.created_at, point.source,
                          json.dumps(point.next), json.dumps({"links": point.waits, "tasks": point.tasks})))
        chain.append(point)
        current = parent
    if fresh:
        with saver.lock, saver.conn:
            saver.conn.execute("BEGIN IMMEDIATE")
            if _mark(saver.conn, thread) == start:
                saver.conn.executemany("INSERT OR REPLACE INTO workflow_positions VALUES (?,?,?,?,?,?,?)", fresh)
    return chain[::-1]
