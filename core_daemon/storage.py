"""Library storage inspection, active-task guard, and safe cache cleanup."""

from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import stat
import time
from typing import Any

from fastapi import APIRouter, Request

from .i18n import tr
from .store import PROVIDER_COMMANDS, Problem, Store

router = APIRouter(prefix="/storage", tags=["storage"])

# Folders proven to hold only ephemeral scratch or regenerated previews, never referenced by
# catalog.sqlite3, unified_scenes, ui_projects, revisions, publications, or active job state.
ALWAYS_SAFE_CACHE_DIRS: tuple[str, ...] = (
    "production/mannequin_cache",
    "ui_captures",
    "drop_previews",
    "scene_sets",
)
TASK_GATED_CACHE_DIRS: tuple[str, ...] = (
    "staging",
)
EDITOR_GATED_CACHE_DIRS: tuple[str, ...] = (
    "editors/.downloads",
    "editors/.staging",
)
ALL_CACHE_DIRS: tuple[str, ...] = (
    *ALWAYS_SAFE_CACHE_DIRS,
    *TASK_GATED_CACHE_DIRS,
    *EDITOR_GATED_CACHE_DIRS,
)

_EXPORT_PREFIXES: tuple[str, ...] = (
    "exports",
    "deliverables",
    "ui_exports",
    "production/exports",
)
_ASSET_PREFIXES: tuple[str, ...] = (
    "objects",
    "thumbs",
    "sfx_audio",
    "vfx_textures",
    "ui_projects",
    "ui_files",
    "scene_pictures",
    "production/private_blobs",
)
_ASSET_TOP_FILES: tuple[str, ...] = (
    "catalog.sqlite3",
    "catalog.sqlite3-wal",
    "catalog.sqlite3-shm",
)


def _norm_rel(rel: str) -> str:
    return rel.replace("\\", "/").strip("/")


def _matches_prefix(rel_posix: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    return False


def _classify_rel(rel_posix: str) -> str:
    if _matches_prefix(rel_posix, ALL_CACHE_DIRS):
        return "caches"
    if _matches_prefix(rel_posix, ("editors",)):
        return "editors"
    if _matches_prefix(rel_posix, ("presets",)):
        return "presets"
    if _matches_prefix(rel_posix, _EXPORT_PREFIXES):
        return "exports"
    if (
        _matches_prefix(rel_posix, _ASSET_PREFIXES)
        or rel_posix in _ASSET_TOP_FILES
        or rel_posix.startswith("production/motion_docs.db")
    ):
        return "assets"
    return "other"


def _is_link(path: str | Path) -> bool:
    """Whether `path` leads somewhere else: a symbolic link, or a Windows junction, which `is_symlink` does not report."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(st.st_mode) or (
        os.name == "nt" and st.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT)


def _scan_usage(root: Path) -> tuple[int, dict[str, int]]:
    totals = {
        "assets": 0,
        "exports": 0,
        "presets": 0,
        "editors": 0,
        "caches": 0,
        "other": 0,
    }
    total_bytes = 0
    if not root.is_dir():
        return 0, totals
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root_str)
        rel_dir_posix = "" if rel_dir == "." else _norm_rel(rel_dir)
        # Never follow links to directories into outside locations.
        dirnames[:] = [d for d in dirnames if not _is_link(os.path.join(dirpath, d))]
        for fname in filenames:
            full = os.path.join(dirpath, fname)
            if os.path.islink(full):
                continue
            try:
                size = os.lstat(full).st_size
            except FileNotFoundError:
                continue
            rel_file = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            bucket = _classify_rel(rel_file)
            totals[bucket] += size
            total_bytes += size
    return total_bytes, totals


def list_active_tasks(store: Store, app: Any = None) -> list[dict[str, str]]:
    """Return every task currently running against this library so moves can refuse cleanly."""
    tasks: list[dict[str, str]] = []

    # 1. Production job queue (video-to-motion, retarget, text-to-motion, refine, etc.)
    manager = getattr(getattr(app, "state", None), "_production_job_manager", None) if app is not None else None
    if manager is not None:
        with manager._lock:
            active_ids = list(manager._active_ids)
            for jid in active_ids:
                rec = manager._read_job_raw(jid) or {}
                kind = str(rec.get("kind") or "production")
                tasks.append({
                    "kind": "production",
                    "id": str(jid),
                    "label": tr("生产任务 · {kind}", kind=kind),
                })

    # 2. Live Agent CLI turns
    from . import live_turns
    for turn in live_turns.running(store):
        label = str(turn.get("label") or turn.get("scope") or turn["id"])
        tasks.append({
            "kind": "agent_turn",
            "id": turn["id"],
            "label": tr("Agent 会话 · {label}", label=label),
        })

    # 3. Sessions that take up a single-concept job again
    from . import single_asset_jobs
    with single_asset_jobs._STATE_LOCK:
        live_ids = sorted(single_asset_jobs._LIVE)
    for jid in live_ids:
        if not (store.root / "agent_model_jobs" / str(jid)).exists():
            continue
        tasks.append({
            "kind": "model_job",
            "id": str(jid),
            "label": tr("AI 建模任务 · {id}", id=jid),
        })

    # 4. In-flight or queued provider commands in catalog.sqlite3
    now = time.time()
    with closing(store.connect()) as db:
        rows = db.execute(
            f"""
            SELECT id, status, body FROM jobs
            WHERE (status='queued' OR (status='dispatched' AND until>?))
              AND json_extract(body, '$.type') IN ({', '.join('?' * len(PROVIDER_COMMANDS))})
            ORDER BY created
            """,
            (now, *PROVIDER_COMMANDS),
        ).fetchall()
    for row in rows:
        body = json.loads(row["body"])
        provider = str(body.get("provider") or body.get("type") or "provider")
        tasks.append({
            "kind": "provider_command",
            "id": str(row["id"]),
            "label": tr("供应商任务 · {provider}", provider=provider),
        })

    # 5. Managed editor download / install jobs
    from . import editor_updates
    with editor_updates._JOBS_LOCK:
        for kind, jid in list(editor_updates._ACTIVE_JOB.items()):
            if not jid:
                continue
            tasks.append({
                "kind": "editor_install",
                "id": str(jid),
                "label": tr("编辑器安装 · {kind}", kind=kind),
            })

    return tasks


def disk_full(folder: Path, size: int) -> Problem:
    return Problem(507, tr("磁盘空间不足：需要约 {required_mb} MB，可用 {available_mb} MB", required_mb=max(1, size >> 20),
                           available_mb=shutil.disk_usage(folder).free >> 20), code="DISK_FULL")


def need_room(folder: Path, size: int) -> None:
    """Refuses work that writes `size` bytes below `folder` when the disk has not so many left."""
    if size > shutil.disk_usage(folder).free:
        raise disk_full(folder, size)


def storage_info(store: Store, app: Any = None) -> dict[str, Any]:
    total_bytes, buckets = _scan_usage(store.root)
    usage = shutil.disk_usage(store.root)
    free_bytes = int(usage.free)
    disk_total_bytes = int(usage.total)
    consumers = [
        {"id": "assets", "bytes": buckets["assets"]},
        {"id": "exports", "bytes": buckets["exports"]},
        {"id": "presets", "bytes": buckets["presets"]},
        {"id": "editors", "bytes": buckets["editors"]},
        {"id": "caches", "bytes": buckets["caches"], "clearable": True},
    ]
    return {
        "path": str(store.root),
        "libraryId": store.library_id,
        "previousRoots": list(store.previous_roots),
        "totalBytes": total_bytes,
        "freeBytes": free_bytes,
        "diskTotalBytes": disk_total_bytes,
        "consumers": consumers,
        "otherBytes": buckets["other"],
        "cacheFolders": list(ALL_CACHE_DIRS),
        "activeTasks": list_active_tasks(store, app=app),
    }


def _clear_dir_contents(target: Path, *, keep_dir: bool = True) -> tuple[int, list[str]]:
    """Empty a cache folder: (bytes freed, what could not be cleared). A link in it is removed, never followed. A cache
    folder that is itself a link is left alone: what it leads to may hold more than our cache."""
    if _is_link(target):
        return 0, [tr("{folder} 是指向别处的链接，没有清理", folder=str(target))]
    if not target.is_dir():
        return 0, []
    freed = 0
    errors: list[str] = []
    for child in list(target.iterdir()):
        try:
            if _is_link(child):
                child.unlink(missing_ok=True)
            elif child.is_file():
                size = child.lstat().st_size
                child.unlink(missing_ok=True)
                freed += size
            elif child.is_dir():
                sub_bytes = 0
                for dp, dns, fns in os.walk(child, followlinks=False):
                    dns[:] = [d for d in dns if not _is_link(os.path.join(dp, d))]
                    for fn in fns:
                        fp = os.path.join(dp, fn)
                        if not os.path.islink(fp):
                            try:
                                sub_bytes += os.lstat(fp).st_size
                            except FileNotFoundError:
                                pass
                shutil.rmtree(child, ignore_errors=False)
                freed += sub_bytes
        except OSError as exc:
            errors.append(f"{child}: {exc}")
    if not keep_dir and not errors:
        try:
            target.rmdir()
        except OSError as exc:
            errors.append(f"{target}: {exc}")
    return freed, errors


def clear_caches(store: Store, app: Any = None) -> dict[str, Any]:
    active = list_active_tasks(store, app=app)
    has_any_active = bool(active)
    has_editor_active = any(t["kind"] == "editor_install" for t in active)

    freed = 0
    cleared: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []

    for rel in ALWAYS_SAFE_CACHE_DIRS:
        target = store.root / rel
        if target.is_dir():
            dir_freed, dir_errors = _clear_dir_contents(target, keep_dir=True)
            freed += dir_freed
            if dir_errors:
                errors.extend(dir_errors)
            else:
                cleared.append(rel)

    for rel in TASK_GATED_CACHE_DIRS:
        if has_any_active:
            skipped.append(rel)
            continue
        target = store.root / rel
        if target.is_dir():
            dir_freed, dir_errors = _clear_dir_contents(target, keep_dir=True)
            freed += dir_freed
            if dir_errors:
                errors.extend(dir_errors)
            else:
                cleared.append(rel)

    for rel in EDITOR_GATED_CACHE_DIRS:
        if has_editor_active:
            skipped.append(rel)
            continue
        target = store.root / rel
        if target.is_dir():
            dir_freed, dir_errors = _clear_dir_contents(target, keep_dir=False)
            freed += dir_freed
            if dir_errors:
                errors.extend(dir_errors)
            else:
                cleared.append(rel)

    return {
        "ok": not errors,
        "freedBytes": freed,
        "cleared": cleared,
        "skipped": skipped,
        **({"errors": errors} if errors else {}),
        "storage": storage_info(store, app=app),
    }


@router.get("/info")
def get_storage_info(request: Request):
    store: Store = request.app.state.store
    return storage_info(store, app=request.app)


@router.get("/tasks")
def get_storage_tasks(request: Request):
    store: Store = request.app.state.store
    return {"activeTasks": list_active_tasks(store, app=request.app)}


@router.post("/clear-cache")
def post_clear_cache(request: Request):
    store: Store = request.app.state.store
    return clear_caches(store, app=request.app)
