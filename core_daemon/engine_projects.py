"""Engine project folders the user has chosen in the app.

The UI picks a folder with the system dialog and sends it with the publish request; that is the
only way a folder becomes known here. An agent publishing over MCP may only use a folder from this
list, so an injected instruction cannot make the app write into, or launch an engine on, a path
the user never chose. One list per installation, in the app data directory, most recently used first;
Settings shows it and lets the user remove a folder (the next MCP publish into it is refused).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from . import damaged_files
from .store import Problem, Store

_FILE = "engine_projects.json"
_LIMIT = 64
_LOCK = threading.Lock()


def _folder(path: str | Path) -> Path | None:
    """The project directory a path stands for: the directory itself, or the folder of a .uproject file."""
    try:
        p = Path(str(path)).expanduser().resolve()
    except (OSError, ValueError):
        return None
    if p.is_file() and p.suffix.lower() == ".uproject":
        return p.parent
    return p if p.is_dir() else None


def entries(store: Store) -> list[dict[str, object]]:
    """`[{"path": str, "lastUsed": epoch seconds}]`, most recently used first."""
    path = store.root / _FILE
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise Problem(500, f"Failed to read {_FILE}: {exc}") from exc
    try:
        data = json.loads(raw_text)
    except ValueError as exc:
        raise Problem(500, f"Invalid JSON in {_FILE}: {exc}") from exc
    if not isinstance(data, list):
        raise Problem(500, f"Invalid format in {_FILE}: expected JSON array")
    rows = []
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict) and isinstance(item.get("path"), str) and isinstance(item.get("lastUsed"), (int, float)):
            rows.append({"path": item["path"], "lastUsed": float(item["lastUsed"])})
    return sorted(rows, key=lambda r: -r["lastUsed"])


def approved(store: Store) -> list[Path]:
    return [Path(str(r["path"])) for r in entries(store)]


def _write(store: Store, rows: list[dict[str, object]]) -> None:
    rows = sorted(rows, key=lambda r: -float(r["lastUsed"]))[:_LIMIT]
    tmp = (store.root / _FILE).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(store.root / _FILE)


def approve(store: Store, project_path: str | Path | None) -> None:
    """Remember a folder the user chose in the app, or mark it used now. A path that is not an existing folder is ignored."""
    folder = _folder(project_path) if project_path else None
    if folder is None:
        return
    with _LOCK:
        # An unreadable list must not stop the publish that brings a folder.
        known = damaged_files.for_saving(store, store.root / _FILE, lambda: entries(store))
        rows = [r for r in known if r["path"] != str(folder)]
        _write(store, [{"path": str(folder), "lastUsed": time.time()}, *rows])


def remove(store: Store, path: str) -> bool:
    """Forget a folder. Matches the path exactly as listed, so a folder that no longer exists can be removed too."""
    with _LOCK:
        rows = damaged_files.for_saving(store, store.root / _FILE, lambda: entries(store))
        kept = [r for r in rows if r["path"] != str(path)]
        if len(kept) == len(rows):
            return False
        _write(store, kept)
        return True


def require_approved(store: Store, project_path: str | Path | None) -> None:
    """Refuse a publish target the user has not chosen in the app (no path means the app's own export folder)."""
    if not project_path or not str(project_path).strip():
        return
    folder = _folder(project_path)
    if folder is not None:
        for row in entries(store):
            root = Path(str(row["path"]))
            if folder == root or folder.is_relative_to(root):
                approve(store, root)  # last used now
                return
    raise Problem(
        422,
        "project_path is not an engine project folder the user has chosen in AssetStudio, so nothing was written "
        "and no engine was started. Ask the user to bind that folder once in the app (Model studio, publish row of "
        "the engine, folder button), then call again. Without project_path the asset goes to the app's own export folder.",
        code="PROJECT_NOT_APPROVED",
    )
