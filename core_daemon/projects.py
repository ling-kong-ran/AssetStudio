"""Lightweight projects: a label on items and a switch for what lists show.

Projects live in catalog.sqlite3 (`projects`, `project_items`, `project_meta`).
Items without a `project_items` row belong to the default project (created on first use),
so existing data needs no migration. Reading/opening by id is never restricted.
"""

from __future__ import annotations

import contextvars
import json
import re
import secrets
import time
from contextlib import closing, contextmanager
from typing import Any, Iterator

from . import turn_work
from .i18n import tr
from .store import Problem, Store, inspect_glb_meta

PROJECT_HEADER = b"x-studio-project"
ALL_PROJECTS = "all"
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

KINDS = (
    "asset",
    "audio",
    "scene",
    "ui_doc",
    "assembly",
    "frame_note",
    "model_job",
    "single_asset",
    "reference_job",
    "concept_draft",
    "skill_lesson",
)

_EMPTY_SETTINGS = {"brief": "", "targetEngine": "", "platform": ""}

_current_project: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "assetstudio_project", default=None
)


def current_project() -> str | None:
    return _current_project.get()


def normalize_project_header(raw: str | None) -> str | None:
    if not raw:
        return None
    val = str(raw).strip()
    if val == ALL_PROJECTS:
        return ALL_PROJECTS
    return val if _ID_RE.fullmatch(val) else None


@contextmanager
def use_project(project_id: str | None) -> Iterator[None]:
    token = _current_project.set(normalize_project_header(project_id))
    try:
        yield
    finally:
        _current_project.reset(token)


def copy_project_context(store: Store) -> contextvars.Context:
    """Copy the current contextvars and pin the concrete write project for a background thread."""
    pid = resolve_write_project(store)
    ctx = contextvars.copy_context()
    ctx.run(_current_project.set, pid)
    return ctx


def mcp_project_param(store: Store) -> dict[str, str]:
    """Query parameter pinning a spawned MCP CLI subprocess to the originating project."""
    return {"project": resolve_write_project(store)}


class ProjectMiddleware:
    """ASGI middleware: X-Studio-Project header sets the project context for this request."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        raw = None
        for name, value in scope.get("headers") or ():
            if name == PROJECT_HEADER:
                raw = value.decode("latin-1")
                break
        if raw is None:
            await self.app(scope, receive, send)
            return
        with use_project(raw):
            await self.app(scope, receive, send)


# ---------------------------------------------------------------------------
# Schema & bootstrap
# ---------------------------------------------------------------------------

def ensure_schema(db) -> None:
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS projects(
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          createdAt REAL NOT NULL,
          archived INTEGER NOT NULL DEFAULT 0,
          is_default INTEGER NOT NULL DEFAULT 0,
          settings TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS project_items(
          kind TEXT NOT NULL,
          itemId TEXT NOT NULL,
          projectId TEXT NOT NULL,
          PRIMARY KEY(kind, itemId)
        );
        CREATE INDEX IF NOT EXISTS project_items_by_project ON project_items(projectId, kind);
        CREATE TABLE IF NOT EXISTS project_meta(
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );
        """
    )


def _normalize_settings(raw: Any, existing: dict[str, str] | None = None) -> dict[str, str]:
    base = dict(_EMPTY_SETTINGS)
    if existing:
        for k in base:
            if isinstance(existing.get(k), str):
                base[k] = existing[k]
    if isinstance(raw, str):
        if raw.strip():
            try:
                raw = json.loads(raw)
            except ValueError as exc:
                raise Problem(500, tr("项目配置 JSON 损坏：{exc}", exc=exc)) from exc
            if not isinstance(raw, dict):
                raise Problem(500, tr("项目配置格式无效"))
        else:
            raw = {}
    if isinstance(raw, dict):
        if "brief" in raw and raw["brief"] is not None:
            base["brief"] = str(raw["brief"]).strip()[:2000]
        if "targetEngine" in raw and raw["targetEngine"] is not None:
            base["targetEngine"] = str(raw["targetEngine"]).strip()[:64]
        if "platform" in raw and raw["platform"] is not None:
            base["platform"] = str(raw["platform"]).strip()[:64]
    return base


def _ensure_bootstrapped_in_tx(db) -> tuple[str, str]:
    ensure_schema(db)
    def_row = db.execute("SELECT value FROM project_meta WHERE key='default_project_id'").fetchone()
    default_id = def_row["value"] if def_row else None
    if default_id:
        exists = db.execute("SELECT id FROM projects WHERE id=?", (default_id,)).fetchone()
        if not exists:
            default_id = None
    if not default_id:
        existing_def = db.execute("SELECT id FROM projects WHERE is_default=1 ORDER BY createdAt ASC LIMIT 1").fetchone()
        if existing_def:
            default_id = existing_def["id"]
        else:
            default_id = "prj_" + secrets.token_hex(6)
            db.execute(
                "INSERT INTO projects(id, name, createdAt, archived, is_default, settings) VALUES(?,?,?,0,1,?)",
                (default_id, tr("默认项目"), time.time(), json.dumps(_EMPTY_SETTINGS, ensure_ascii=False)),
            )
        db.execute(
            "INSERT OR REPLACE INTO project_meta(key, value) VALUES('default_project_id', ?)",
            (default_id,),
        )

    act_row = db.execute("SELECT value FROM project_meta WHERE key='active_project_id'").fetchone()
    active_id = act_row["value"] if act_row else None
    if active_id:
        act_proj = db.execute("SELECT id, archived FROM projects WHERE id=?", (active_id,)).fetchone()
        if not act_proj or act_proj["archived"]:
            active_id = None
    if not active_id:
        fallback = db.execute(
            "SELECT id FROM projects WHERE archived=0 ORDER BY is_default DESC, createdAt ASC LIMIT 1"
        ).fetchone()
        active_id = fallback["id"] if fallback else default_id
        db.execute(
            "INSERT OR REPLACE INTO project_meta(key, value) VALUES('active_project_id', ?)",
            (active_id,),
        )
    return default_id, active_id


def _ensure_bootstrapped(store: Store) -> tuple[str, str]:
    # Fast read path avoids taking a write lock once initialized.
    with closing(store.connect()) as db:
        has_meta = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='project_meta'"
        ).fetchone()
        if has_meta:
            rows = dict(
                db.execute(
                    "SELECT key, value FROM project_meta WHERE key IN ('default_project_id', 'active_project_id')"
                ).fetchall()
            )
            default_id = rows.get("default_project_id")
            active_id = rows.get("active_project_id")
            if default_id and active_id:
                ok_def = db.execute("SELECT 1 FROM projects WHERE id=?", (default_id,)).fetchone()
                ok_act = db.execute("SELECT 1 FROM projects WHERE id=? AND archived=0", (active_id,)).fetchone()
                if ok_def and ok_act:
                    return default_id, active_id
    with store.write() as db:
        return _ensure_bootstrapped_in_tx(db)


def get_default_project_id(store: Store) -> str:
    default_id, _ = _ensure_bootstrapped(store)
    return default_id


def get_active_project_id(store: Store) -> str:
    _, active_id = _ensure_bootstrapped(store)
    return active_id


def resolve_read_project(store: Store, explicit: str | None = None) -> str | None:
    """Return project id to filter lists by, or None for 'all'."""
    _, active_id = _ensure_bootstrapped(store)
    candidate = normalize_project_header(explicit) if explicit is not None and str(explicit).strip() else _current_project.get()
    if candidate is None:
        return active_id
    if candidate == ALL_PROJECTS:
        return None
    with closing(store.connect()) as db:
        if db.execute("SELECT 1 FROM projects WHERE id=?", (candidate,)).fetchone():
            return candidate
    # Explicit unknown id yields an empty list; stale header falls back to active so UI recovers.
    if explicit is not None and str(explicit).strip():
        return candidate
    return active_id


def resolve_write_project(store: Store, explicit: str | None = None) -> str:
    """Return a concrete existing project id where newly created items land."""
    _, active_id = _ensure_bootstrapped(store)
    candidate = normalize_project_header(explicit) if explicit is not None and str(explicit).strip() else _current_project.get()
    if candidate and candidate != ALL_PROJECTS:
        with closing(store.connect()) as db:
            if db.execute("SELECT 1 FROM projects WHERE id=?", (candidate,)).fetchone():
                return candidate
    return active_id


# ---------------------------------------------------------------------------
# Membership hooks
# ---------------------------------------------------------------------------

def record_item_in_tx(db, kind: str, item_id: str, project_id: str) -> None:
    if not item_id:
        return
    ensure_schema(db)
    db.execute(
        "INSERT OR IGNORE INTO project_items(kind, itemId, projectId) VALUES(?,?,?)",
        (kind, str(item_id), project_id),
    )
    turn_work.note_in_tx(db, kind, str(item_id))


def record_item(store: Store, kind: str, item_id: str, project_id: str | None = None) -> str:
    pid = resolve_write_project(store, project_id)
    if not item_id:
        return pid
    with store.write() as db:
        record_item_in_tx(db, kind, item_id, pid)
    return pid


def remove_item(store: Store, kind: str, item_id: str) -> None:
    if not item_id:
        return
    with store.write() as db:
        ensure_schema(db)
        db.execute("DELETE FROM project_items WHERE kind=? AND itemId=?", (kind, str(item_id)))


def remove_items_in_tx(db, kind: str, item_ids: list[str]) -> None:
    if not item_ids:
        return
    ensure_schema(db)
    db.executemany(
        "DELETE FROM project_items WHERE kind=? AND itemId=?",
        [(kind, str(i)) for i in item_ids if i],
    )


def item_project_map(store: Store, kind: str) -> tuple[str, set[str], dict[str, str]]:
    default_id, _ = _ensure_bootstrapped(store)
    with closing(store.connect()) as db:
        valid_ids = {r["id"] for r in db.execute("SELECT id FROM projects").fetchall()}
        mapping = {
            r["itemId"]: r["projectId"]
            for r in db.execute("SELECT itemId, projectId FROM project_items WHERE kind=?", (kind,)).fetchall()
        }
    return default_id, valid_ids, mapping


def filter_items(
    store: Store,
    kind: str,
    rows: list[dict[str, Any]],
    *,
    id_key: str = "id",
    project_key: str | None = "projectId",
    project: str | None = None,
) -> list[dict[str, Any]]:
    target = resolve_read_project(store, project)
    default_id, valid_ids, mapping = item_project_map(store, kind)
    out: list[dict[str, Any]] = []
    for row in rows:
        item_id = str(row.get(id_key) or "")
        mapped = mapping.get(item_id)
        owner = mapped if mapped in valid_ids else default_id
        if target is None or owner == target:
            if project_key:
                copy_row = dict(row)
                copy_row[project_key] = owner
                out.append(copy_row)
            else:
                out.append(row)
    return out


def move_items(store: Store, target_project_id: str, kind: str, ids: list[str]) -> dict[str, Any]:
    if kind not in KINDS:
        raise Problem(422, tr("不支持的资产类型：{kind}", kind=kind))
    cleaned = list(dict.fromkeys(str(i).strip() for i in (ids or []) if str(i).strip()))
    if not cleaned:
        raise Problem(422, tr("请至少选择一个要移动的项目条目"))
    _ensure_bootstrapped(store)
    with store.write() as db:
        ensure_schema(db)
        proj = db.execute("SELECT id FROM projects WHERE id=?", (target_project_id,)).fetchone()
        if not proj:
            raise Problem(404, tr("找不到指定的项目"))
        db.executemany(
            "INSERT OR REPLACE INTO project_items(kind, itemId, projectId) VALUES(?,?,?)",
            [(kind, item_id, target_project_id) for item_id in cleaned],
        )
    return {
        "ok": True,
        "projectId": target_project_id,
        "kind": kind,
        "moved": cleaned,
        "count": len(cleaned),
    }


# ---------------------------------------------------------------------------
# Live item counts per project
# ---------------------------------------------------------------------------

def _empty_counts() -> dict[str, int]:
    return {
        "asset": 0,
        "model": 0,
        "motion": 0,
        "effect": 0,
        "audio": 0,
        "scene": 0,
        "ui_doc": 0,
        "assembly": 0,
        "frame_note": 0,
        "model_job": 0,
        "single_asset": 0,
        "reference_job": 0,
        "concept_draft": 0,
        "skill_lesson": 0,
        "total": 0,
    }


def _classify_asset(row, store: Store | None = None) -> str:
    source = (row["source"] or "").lower()
    if source == "vfx":
        return "effect"
    cat = (row["category"] or "").strip().lower()
    if cat in ("motion_clip", "character_anim") or source == "motion":
        return "motion"
    if not cat or cat == "uncategorized":
        sha = row["sha256"] if "sha256" in row.keys() else None
        if store is not None and sha:
            glb = store.objects / (sha + ".glb")
            if glb.is_file():
                meta = inspect_glb_meta(glb)
                if meta.get("animation_count", 0) > 0 and meta.get("mesh_count", 0) == 0:
                    return "motion"
    return "model"


def _collect_counts(store: Store, valid_ids: set[str], default_id: str) -> dict[str, dict[str, int]]:
    counts = {pid: _empty_counts() for pid in valid_ids}
    with closing(store.connect()) as db:
        tables = {r["name"] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        maps: dict[str, dict[str, str]] = {}
        if "project_items" in tables:
            for r in db.execute("SELECT kind, itemId, projectId FROM project_items").fetchall():
                maps.setdefault(r["kind"], {})[r["itemId"]] = r["projectId"]

        def owner(kind: str, item_id: str) -> str:
            pid = maps.get(kind, {}).get(item_id)
            return pid if pid in valid_ids else default_id

        if "assets" in tables:
            columns = {r[1] for r in db.execute("PRAGMA table_info(assets)")}
            visible = " WHERE workflow_only=0" if "workflow_only" in columns else ""
            sha_col = ", sha256" if "sha256" in columns else ""
            for r in db.execute(f"SELECT id, name, source, size, category{sha_col} FROM assets" + visible).fetchall():
                c = counts[owner("asset", r["id"])]
                c["asset"] += 1
                c[_classify_asset(r, store)] += 1
                c["total"] += 1

        for table, kind in (
            ("sfx_audio", "audio"),
            ("unified_scenes", "scene"),
            ("character_assemblies", "assembly"),
            ("frame_notes", "frame_note"),
            ("skill_lessons", "skill_lesson"),
        ):
            if table in tables:
                for r in db.execute(f"SELECT id FROM {table}").fetchall():
                    c = counts[owner(kind, r["id"])]
                    c[kind] += 1
                    c["total"] += 1

    # File-backed kinds (read-only scans; never trigger bootstrap side effects).
    ui_idx = store.root / "ui_projects" / "index.json"
    if ui_idx.is_file():
        try:
            idx = json.loads(ui_idx.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Problem(500, tr("无法读取 UI 工程索引文件：{exc}", exc=exc)) from exc
        if not isinstance(idx, dict):
            raise Problem(500, tr("UI 工程索引文件格式无效"))
        for pid in idx.get("order") or []:
            if (store.root / "ui_projects" / f"{pid}.json").is_file():
                c = counts[owner("ui_doc", str(pid))]
                c["ui_doc"] += 1
                c["total"] += 1

    for root_dir, pattern, kind in (
        (store.root / "agent_model_jobs", "am_*/job.json", "model_job"),
        (store.exports / "single_assets", "sa_*/job.json", "single_asset"),
        (store.root / "reference3d_jobs", "r3d_*/job.json", "reference_job"),
        (store.root / "concept_drafts", "cd_*/draft.json", "concept_draft"),
    ):
        if root_dir.is_dir():
            for path in root_dir.glob(pattern):
                c = counts[owner(kind, path.parent.name)]
                c[kind] += 1
                c["total"] += 1

    return counts


# ---------------------------------------------------------------------------
# Project CRUD
# ---------------------------------------------------------------------------

def _format_project(row, active_id: str, counts: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "createdAt": row["createdAt"],
        "archived": bool(row["archived"]),
        "isDefault": bool(row["is_default"]),
        "active": row["id"] == active_id,
        "settings": _normalize_settings(row["settings"]),
        "counts": counts if counts is not None else _empty_counts(),
    }


def list_projects(store: Store, *, include_archived: bool = True) -> dict[str, Any]:
    default_id, active_id = _ensure_bootstrapped(store)
    with closing(store.connect()) as db:
        rows = db.execute(
            "SELECT id, name, createdAt, archived, is_default, settings FROM projects ORDER BY is_default DESC, createdAt ASC"
        ).fetchall()
    valid_ids = {r["id"] for r in rows}
    counts = _collect_counts(store, valid_ids, default_id)
    items = [
        _format_project(r, active_id, counts.get(r["id"]))
        for r in rows
        if include_archived or not r["archived"]
    ]
    return {
        "activeProjectId": active_id,
        "defaultProjectId": default_id,
        "projects": items,
    }


def get_project(store: Store, project_id: str) -> dict[str, Any]:
    default_id, active_id = _ensure_bootstrapped(store)
    with closing(store.connect()) as db:
        row = db.execute(
            "SELECT id, name, createdAt, archived, is_default, settings FROM projects WHERE id=?",
            (project_id,),
        ).fetchone()
        if not row:
            raise Problem(404, tr("找不到指定的项目"))
        valid_ids = {r["id"] for r in db.execute("SELECT id FROM projects").fetchall()}
    counts = _collect_counts(store, valid_ids, default_id)
    return _format_project(row, active_id, counts.get(project_id))


def saved_settings(store: Store) -> dict[str, str]:
    """Settings of the project this request or thread works in."""
    project_id = resolve_write_project(store)
    with closing(store.connect()) as db:
        row = db.execute("SELECT settings FROM projects WHERE id=?", (project_id,)).fetchone()
    return _normalize_settings(row["settings"])


def agent_lines(store: Store) -> list[str]:
    """What the user saved about the project a turn runs in, as lines for an agent's instruction. Empty when nothing is set."""
    settings = saved_settings(store)
    rows = [f"  {label}: {settings[key]}" for key, label in (
        ("brief", "description"), ("targetEngine", "target engine"), ("platform", "target platform")) if settings[key]]
    return ["- Project settings saved by the user (they apply unless the request below says otherwise):", *rows] if rows else []


def create_project(
    store: Store,
    *,
    name: str,
    settings: dict[str, Any] | None = None,
    activate: bool = False,
) -> dict[str, Any]:
    clean = (name or "").strip()[:100]
    if not clean:
        raise Problem(422, tr("项目名称不能为空"))
    norm_settings = _normalize_settings(settings)
    pid = "prj_" + secrets.token_hex(6)
    now = time.time()
    with store.write() as db:
        _ensure_bootstrapped_in_tx(db)
        db.execute(
            "INSERT INTO projects(id, name, createdAt, archived, is_default, settings) VALUES(?,?,?,0,0,?)",
            (pid, clean, now, json.dumps(norm_settings, ensure_ascii=False)),
        )
        if activate:
            db.execute("INSERT OR REPLACE INTO project_meta(key, value) VALUES('active_project_id', ?)", (pid,))
    return get_project(store, pid)


def update_project(
    store: Store,
    project_id: str,
    *,
    name: str | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _ensure_bootstrapped(store)
    with store.write() as db:
        row = db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise Problem(404, tr("找不到指定的项目"))
        new_name = row["name"]
        if name is not None:
            cleaned = str(name).strip()[:100]
            if not cleaned:
                raise Problem(422, tr("项目名称不能为空"))
            new_name = cleaned
        cur_settings = _normalize_settings(row["settings"])
        new_settings = _normalize_settings(settings, cur_settings) if settings is not None else cur_settings
        db.execute(
            "UPDATE projects SET name=?, settings=? WHERE id=?",
            (new_name, json.dumps(new_settings, ensure_ascii=False), project_id),
        )
    return get_project(store, project_id)


def set_active_project(store: Store, project_id: str) -> dict[str, Any]:
    _ensure_bootstrapped(store)
    with store.write() as db:
        row = db.execute("SELECT id, archived FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise Problem(404, tr("找不到指定的项目"))
        if row["archived"]:
            raise Problem(409, tr("已归档的项目不能设为当前项目"), code="PROJECT_ARCHIVED")
        db.execute("INSERT OR REPLACE INTO project_meta(key, value) VALUES('active_project_id', ?)", (project_id,))
    return get_project(store, project_id)


def archive_project(store: Store, project_id: str) -> dict[str, Any]:
    default_id, _ = _ensure_bootstrapped(store)
    with store.write() as db:
        row = db.execute("SELECT id, archived FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise Problem(404, tr("找不到指定的项目"))
        if not row["archived"]:
            remaining = db.execute("SELECT id FROM projects WHERE archived=0 AND id!=? ORDER BY is_default DESC, createdAt ASC", (project_id,)).fetchall()
            if not remaining:
                raise Problem(409, tr("至少保留一个未归档的项目"), code="LAST_ACTIVE_PROJECT")
            db.execute("UPDATE projects SET archived=1 WHERE id=?", (project_id,))
            act_row = db.execute("SELECT value FROM project_meta WHERE key='active_project_id'").fetchone()
            if act_row and act_row["value"] == project_id:
                next_active = remaining[0]["id"] if remaining else default_id
                db.execute(
                    "INSERT OR REPLACE INTO project_meta(key, value) VALUES('active_project_id', ?)",
                    (next_active,),
                )
    return {
        "project": get_project(store, project_id),
        "activeProjectId": get_active_project_id(store),
    }


def restore_project(store: Store, project_id: str) -> dict[str, Any]:
    _ensure_bootstrapped(store)
    with store.write() as db:
        row = db.execute("SELECT id FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise Problem(404, tr("找不到指定的项目"))
        db.execute("UPDATE projects SET archived=0 WHERE id=?", (project_id,))
    return {
        "project": get_project(store, project_id),
        "activeProjectId": get_active_project_id(store),
    }


def delete_project(store: Store, project_id: str, *, move_to: str | None = None) -> dict[str, Any]:
    from .workflow.records import Records

    default_id, _ = _ensure_bootstrapped(store)
    with closing(store.connect()) as db:
        row = db.execute("SELECT id, is_default FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise Problem(404, tr("找不到指定的项目"))
        if row["is_default"]:
            raise Problem(400, tr("默认项目不能删除"), code="DEFAULT_PROJECT_PROTECTED")
        valid_ids = {r["id"] for r in db.execute("SELECT id FROM projects").fetchall()}

    counts = _collect_counts(store, valid_ids, default_id)
    total = counts.get(project_id, {}).get("total", 0)

    clean_move = (move_to or "").strip() or None
    if total > 0 and not clean_move:
        raise Problem(
            409,
            tr("项目内仍有资产，请先指定接收项目或清空后再删除"),
            code="PROJECT_NOT_EMPTY",
        )
    if clean_move:
        if clean_move == project_id:
            raise Problem(422, tr("接收项目不能是要删除的项目本身"))
        if clean_move not in valid_ids:
            raise Problem(404, tr("找不到指定的接收项目"))

    with store.write() as db:
        if clean_move:
            db.execute("UPDATE project_items SET projectId=? WHERE projectId=?", (clean_move, project_id))
        else:
            db.execute("DELETE FROM project_items WHERE projectId=?", (project_id,))
        db.execute("DELETE FROM projects WHERE id=?", (project_id,))
        act_row = db.execute("SELECT value FROM project_meta WHERE key='active_project_id'").fetchone()
        new_active = act_row["value"] if act_row else default_id
        if new_active == project_id:
            target_row = db.execute("SELECT id, archived FROM projects WHERE id=?", (clean_move or "",)).fetchone() if clean_move else None
            if target_row and not target_row["archived"]:
                new_active = target_row["id"]
            else:
                fb = db.execute(
                    "SELECT id FROM projects WHERE archived=0 ORDER BY is_default DESC, createdAt ASC LIMIT 1"
                ).fetchone()
                new_active = fb["id"] if fb else default_id
            db.execute("INSERT OR REPLACE INTO project_meta(key, value) VALUES('active_project_id', ?)", (new_active,))
        # Runs are no items, so they do not keep a project from being deleted; without a receiver they stay in view in the
        # open project. They are in a file of their own: moved before the deletion counts, none is ever without a project.
        Records(store).move_project(project_id, clean_move or new_active)

    return {
        "ok": True,
        "deleted": project_id,
        "movedTo": clean_move,
        "activeProjectId": new_active,
    }
