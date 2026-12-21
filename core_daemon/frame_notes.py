"""Persist timeline annotations and notify connected workspace clients of changes."""

import asyncio
import json
import os
import tempfile
import threading
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal, get_args

from .i18n import tr
from .store import MAX_CAPTURE_BASE64_CHARS, MAX_CAPTURE_BYTES, Problem, Store


NoteStatus = Literal["open", "in_progress", "resolved", "accepted", "reverted"]
NoteScope = Literal["vfx", "scene"]
_STATUSES = get_args(NoteStatus)
_SCOPES = get_args(NoteScope)
# Layers of a layered effect design (core_daemon/vfx_design.py).
_LAYER_IDS = tuple(f"form{index}" for index in range(10))
_NOTE_FIELDS = """
    SELECT id, frame, item_id AS itemId, item_name AS itemName, layer_id AS layerId,
           layer_name AS layerName, comment, status, before_revision AS beforeRevision,
           after_revision AS afterRevision, progress, steps_json AS steps, reply,
           scope, created_at AS createdAt, updated_at AS updatedAt
    FROM frame_notes
"""

# Keep local notifications in commit order when several threads update the same note.
_changes_lock = threading.Lock()
_listeners_lock = threading.Lock()
_listeners: set[tuple[Path | None, asyncio.AbstractEventLoop, asyncio.Queue]] = set()


@contextmanager
def subscribe(*, root: Path | None = None):
    """Subscribe from a running event loop, unregistering on disconnect."""
    events = asyncio.Queue()
    listener = (root, asyncio.get_running_loop(), events)
    with _listeners_lock:
        _listeners.add(listener)
    try:
        yield events
    finally:
        with _listeners_lock:
            _listeners.discard(listener)


def publish_event(event_type: str, payload: dict, *, root: Path | None = None) -> None:
    """Broadcast from any thread, optionally limiting delivery to one workspace."""
    event = {"type": event_type, "payload": payload}
    with _listeners_lock:
        for scope, loop, events in tuple(_listeners):
            if root is not None and scope is not None and scope != root:
                continue
            try:
                loop.call_soon_threadsafe(events.put_nowait, event)
            except RuntimeError:
                # A loop may shut down while a worker thread is finishing a mutation.
                _listeners.discard((scope, loop, events))


def _ensure_schema(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS frame_notes (
            id TEXT PRIMARY KEY, frame INTEGER NOT NULL, item_id TEXT, item_name TEXT,
            layer_id TEXT, layer_name TEXT, comment TEXT NOT NULL, status TEXT NOT NULL,
            before_revision TEXT, after_revision TEXT, progress TEXT, steps_json TEXT NOT NULL,
            reply TEXT, scope TEXT NOT NULL DEFAULT 'vfx', created_at REAL NOT NULL, updated_at REAL NOT NULL
        )
    """)
    cols = {row["name"] for row in db.execute("PRAGMA table_info(frame_notes)")}
    if "scope" not in cols:
        db.execute("ALTER TABLE frame_notes ADD COLUMN scope TEXT NOT NULL DEFAULT 'vfx'")


def _as_note(row):
    if row is None:
        raise Problem(404, tr("找不到指定的帧批注"))
    note = dict(row)
    note["steps"] = json.loads(note["steps"])
    if note.get("scope") in (None, "vfx"):
        note.pop("scope", None)
    return note


def _get_note(db, note_id):
    return _as_note(db.execute(_NOTE_FIELDS + " WHERE id = ?", (note_id,)).fetchone())


def _validate_frame(frame):
    if type(frame) is not int or not 0 <= frame <= 179:
        raise Problem(422, tr("帧号必须是 0 到 179 之间的整数"))


def _validate_status(status):
    if status is not None and status not in _STATUSES:
        raise Problem(422, tr("无效的帧批注状态"))


def _validate_scope(scope):
    if scope is not None and scope not in _SCOPES:
        raise Problem(422, tr("无效的帧批注作用域"))


def list_notes(store: Store, *, status: NoteStatus | None = None, scope: NoteScope | None = None,
               project: str | None = None) -> list[dict]:
    from . import projects

    _validate_status(status)
    _validate_scope(scope)
    clauses: list[str] = []
    params: list[str] = []
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    if scope is not None:
        clauses.append("scope = ?")
        params.append(scope)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with closing(store.connect()) as db:
        _ensure_schema(db)
        rows = db.execute(_NOTE_FIELDS + where + " ORDER BY frame, created_at, rowid", tuple(params))
        items = [_as_note(row) for row in rows]
    return projects.filter_items(store, "frame_note", items, project_key=None, project=project)


def get_note(store: Store, note_id: str) -> dict:
    with closing(store.connect()) as db:
        _ensure_schema(db)
        return _get_note(db, note_id)


def create_note(store: Store, *, frame: int, comment: str, item_id: str | None = None,
                item_name: str | None = None, layer_id: str | None = None,
                layer_name: str | None = None, before_revision: str | None = None,
                scope: NoteScope = "vfx") -> dict:
    _validate_frame(frame)
    _validate_scope(scope)
    if not isinstance(comment, str) or not 1 <= len(comment.strip()) <= 1000:
        raise Problem(422, tr("批注内容须为 1 至 1000 个字符"))
    if layer_id is not None and layer_id not in _LAYER_IDS:
        raise Problem(422, tr("无效的特效图层"))
    with _changes_lock:
        with store.write() as db:
            _ensure_schema(db)
            now = time.time()
            note_id = "note_" + uuid.uuid4().hex[:12]
            db.execute("""
                INSERT INTO frame_notes (id, frame, item_id, item_name, layer_id, layer_name,
                    comment, status, before_revision, steps_json, scope, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, '[]', ?, ?, ?)
            """, (note_id, frame, item_id, item_name, layer_id, layer_name, comment.strip(),
                  before_revision, scope, now, now))
            note = _get_note(db, note_id)
        from . import projects
        projects.record_item(store, "frame_note", note_id)
        publish_event("note.created", note, root=store.root)
    return note


def update_note(store: Store, note_id: str, *, status: NoteStatus | None = None,
                progress: str | None = None, step_message: str | None = None,
                reply: str | None = None, before_revision: str | None = None,
                after_revision: str | None = None,
                scope: NoteScope | None = None) -> dict:
    _validate_status(status)
    _validate_scope(scope)
    if step_message is not None and not isinstance(step_message, str):
        raise Problem(422, tr("步骤消息必须是文本"))
    message = step_message.strip()[:240] if step_message else ""
    with _changes_lock:
        with store.write() as db:
            _ensure_schema(db)
            row = db.execute(_NOTE_FIELDS + " WHERE id = ?", (note_id,)).fetchone()
            existing = _as_note(row)
            existing_scope = row["scope"] if row is not None else "vfx"
            if scope is not None and existing_scope != scope:
                raise Problem(404, tr("找不到指定作用域下的帧批注"))
            steps = existing["steps"]
            now = time.time()
            if message:
                steps.append({"ts": now, "message": message})
            db.execute("""
                UPDATE frame_notes SET status = coalesce(?, status), progress = coalesce(?, progress),
                    reply = coalesce(?, reply), before_revision = coalesce(?, before_revision),
                    after_revision = coalesce(?, after_revision), steps_json = ?, updated_at = ?
                WHERE id = ?
            """, (status, progress, reply, before_revision, after_revision,
                  json.dumps(steps[-40:], ensure_ascii=False), now, note_id))
            note = _get_note(db, note_id)
        publish_event("note.updated", note, root=store.root)
    return note


def delete_note(store: Store, note_id: str, *, scope: NoteScope | None = None) -> dict:
    _validate_scope(scope)
    with _changes_lock:
        with store.write() as db:
            _ensure_schema(db)
            if scope is not None:
                res = db.execute("DELETE FROM frame_notes WHERE id = ? AND scope = ?", (note_id, scope))
            else:
                res = db.execute("DELETE FROM frame_notes WHERE id = ?", (note_id,))
            if not res.rowcount:
                raise Problem(404, tr("找不到指定的帧批注"))
        from . import projects
        projects.remove_item(store, "frame_note", note_id)
        publish_event("note.deleted", {"id": note_id}, root=store.root)
    return {"ok": True, "id": note_id}


def save_viewport_capture(store: Store, image_data_url: str, *, frame: int) -> Path:
    from .vfx_textures import PNG_DATA_URL, decode_image_base64, read_texture_image

    _validate_frame(frame)
    if not isinstance(image_data_url, str) or not image_data_url.startswith(PNG_DATA_URL):
        raise Problem(422, tr("视口截帧需要 PNG 的 base64 data URL"))
    if len(image_data_url) - len(PNG_DATA_URL) > MAX_CAPTURE_BASE64_CHARS:
        raise Problem(413, tr("视口截帧超过 8 MiB"))
    png = decode_image_base64(image_data_url)
    if len(png) > MAX_CAPTURE_BYTES:
        raise Problem(413, tr("视口截帧超过 8 MiB"))
    read_texture_image(png, formats=("PNG",)).close()

    captures = store.root / "captures"
    captures.mkdir(exist_ok=True)
    fd, staging = tempfile.mkstemp(dir=captures)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(png)
        while True:
            path = captures / f"frame_{frame:03d}_{uuid.uuid4().hex[:8]}.png"
            try:
                os.link(staging, path)
                return path
            except FileExistsError:
                continue
    finally:
        Path(staging).unlink(missing_ok=True)
