"""The interface projects of a library: their files, their history, and their export. The format of a document and its
changes are in `ui_design`."""
from __future__ import annotations

import base64
import copy
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import damaged_files, shared_files, turn_work
from .i18n import current_locale, tr
from .presets import library, paid_export, store as preset_store
from .store import Problem, Store
from .ui_design import convert, engines, look, measure, operations, scope
from .ui_design.schema import KEPT, VERSION, problems
from .ui_design.tree import walk

ENGINES = ("unity", "godot", "unreal")
FORMATS = {**dict.fromkeys(ENGINES, ("zip", "application/zip")), "svg": ("svg", "image/svg+xml"), "png": ("png", "image/png"), "json": ("ui.json", "application/json")}
_UI_LOCK = threading.RLock()
_HISTORY_MAX = 50
_UNDO_STACKS: dict[tuple[str, str], list[dict[str, Any]]] = {}
_REDO_STACKS: dict[tuple[str, str], list[dict[str, Any]]] = {}
# Name of the last step of a project, the revision it left, and what could be done again before it.
_LAST_STEP: dict[tuple[str, str], tuple[str, int, list[dict[str, Any]]]] = {}

# A stored document has all of these, so that nobody has to ask for them.
EMPTY = {"gameTag": "", "colors": {}, "numbers": {}, "fonts": {}, "textStyles": {}, "texts": {}, "components": []}
# What a new project begins with: greys and a scale, so that nothing leans towards a look.
NEUTRAL = {
    "colors": {"background": "#16181B", "surface": "#23262B", "line": "#FFFFFF29", "text": "#F1F3F5", "muted": "#A6ADB6", "accent": "#D5DAE1", "onAccent": "#16181B"},
    "numbers": {"small": 8, "medium": 16, "large": 32, "corner": 6},
    "textStyles": {"title": {"size": 32, "weight": 600}, "body": {"size": 18, "weight": 400}, "label": {"size": 18, "weight": 500}, "small": {"size": 14, "weight": 400}},
}


def refused(found: list) -> Problem:
    """A document that is not in order, with every place that is wrong."""
    shown = "；".join(str(problem) for problem in found[:12]) + (f" … (+{len(found) - 12})" if len(found) > 12 else "")
    return Problem(422, tr("界面文档不符合格式：{problem}", problem=shown), code="UI_FORMAT",
                   extra={"problems": [{"path": problem.path, "message": problem.message} for problem in found]})


# -------------------------------------------------------------------------------------------------------------- history
def _hist_key(store: Store, project_id: str) -> tuple[str, str]:
    return (str(store.root.resolve()), str(project_id))


def _push(stacks, key, doc: dict[str, Any]) -> None:
    stack = stacks.setdefault(key, [])
    stack.append(copy.deepcopy(doc))
    del stack[:-_HISTORY_MAX]


def _history_meta_locked(store: Store, project_id: str) -> dict[str, Any]:
    key = _hist_key(store, project_id)
    undo, redo = len(_UNDO_STACKS.get(key) or []), len(_REDO_STACKS.get(key) or [])
    return {"canUndo": undo > 0, "canRedo": redo > 0, "undoCount": undo, "redoCount": redo}


def history_status(store: Store, project_id: str | None = None) -> dict[str, Any]:
    with _UI_LOCK:
        return _history_meta_locked(store, project_id or _read_index_locked(store)["activeProjectId"])


def _step(store: Store, project_id: str | None, back, forth, nothing: str) -> dict[str, Any]:
    """Takes the last document from `back` and puts the present one on `forth`."""
    with _UI_LOCK:
        pid = project_id or _read_index_locked(store)["activeProjectId"]
        key = _hist_key(store, pid)
        if not back.get(key):
            raise Problem(400, nothing)
        now = _load_project_locked(store, pid)
        then = back[key].pop()
        _push(forth, key, now)
        then["revision"] = int(now["revision"]) + 1
        then["updatedAt"] = round(time.time(), 3)
        _write_json_atomic(_project_path(store, pid), then)
        meta = _history_meta_locked(store, pid)
    return {"document": then, **list_projects(store), **meta}


def undo_project(store: Store, project_id: str | None = None) -> dict[str, Any]:
    return _step(store, project_id, _UNDO_STACKS, _REDO_STACKS, tr("没有可撤销的操作"))


def redo_project(store: Store, project_id: str | None = None) -> dict[str, Any]:
    return _step(store, project_id, _REDO_STACKS, _UNDO_STACKS, tr("没有可重做的操作"))


# -------------------------------------------------------------------------------------------------------------- files
def _projects_dir(store: Store) -> Path:
    folder = store.root / "ui_projects"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _index_path(store: Store) -> Path:
    return _projects_dir(store) / "index.json"


def _project_path(store: Store, project_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(project_id)):
        raise Problem(422, tr("界面工程编号无效：{id}", id=project_id))
    return _projects_dir(store) / f"{project_id}.json"


def _first_format_path(store: Store, project_id: str) -> Path:
    """The document as it was before it was converted."""
    return _project_path(store, project_id).with_suffix(".v1.json")


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _index(store: Store) -> dict[str, Any] | None:
    path = _index_path(store)
    if not path.is_file():
        return None
    try:
        idx = json.loads(shared_files.read_text(path))
        if not isinstance(idx, dict) or not isinstance(idx.get("order"), list):
            raise ValueError("expected an object with an order list")
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("无法读取 UI 工程索引文件：{exc}", exc=exc), code="UI_UNREADABLE") from exc
    return idx


def _read_index_locked(store: Store) -> dict[str, Any]:
    """Which projects there are, in their order, and which one is open. Without an index that can be read, the files of the
    projects tell it, the last changed first."""
    files = [path for path in _projects_dir(store).glob("*.json") if re.fullmatch(r"[A-Za-z0-9_-]+", path.stem) and path.stem != "index"]
    try:
        idx = _index(store)
    except Problem as exc:
        if isinstance(exc.__cause__, OSError):  # it may be whole
            raise
        damaged_files.skipped(store, _index_path(store), exc)
        idx = None
    there = [path.stem for path in sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)]
    valid = [pid for pid in idx["order"] if pid in there] if idx else there
    active = idx.get("activeProjectId") if idx else None
    return {"activeProjectId": active if active in valid else valid[0] if valid else "", "order": valid}


def _write_index_locked(store: Store, idx: dict[str, Any]) -> None:
    path = _index_path(store)
    damaged_files.for_saving(store, path, lambda: _index(store))  # one that cannot be read is kept
    _write_json_atomic(path, idx)


def project_ids(store: Store) -> list[str]:
    with _UI_LOCK:
        return _read_index_locked(store)["order"]


def _not_there(project_id: str) -> Problem:
    return Problem(404, tr("界面稿 {id} 已经不在了", id=project_id), code="UI_PROJECT")


def _unreadable(project_id: str, why: Any) -> Problem:
    return Problem(500, tr("界面稿 {id} 的文件读不出来：{reason}", id=project_id, reason=str(why)), code="UI_UNREADABLE")


def _load_project_locked(store: Store, project_id: str) -> dict[str, Any]:
    path = _project_path(store, project_id)
    if not path.is_file():
        raise _not_there(project_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _unreadable(project_id, exc) from exc
    if not isinstance(data, dict) or not isinstance(data.get("artboards"), list):
        raise _unreadable(project_id, "artboards")
    if "version" not in data:
        return _converted_locked(store, project_id, data)
    if data["version"] != VERSION:
        raise Problem(409, tr("这份界面是用更新的版本保存的，请更新软件后再打开"), code="UI_VERSION")
    return data


def _converted_locked(store: Store, project_id: str, old: dict[str, Any]) -> dict[str, Any]:
    try:
        doc, notes = convert.converted({**old, "projectId": project_id})
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise _unreadable(project_id, exc) from exc
    _write_json_atomic(_first_format_path(store, project_id), {"notes": notes, "revision": doc["revision"], "document": old})
    _write_json_atomic(_project_path(store, project_id), doc)
    return doc


def conversion_notes(store: Store, doc: dict[str, Any]) -> list[str]:
    """What did not come over from the first format, as long as the document has not been changed since."""
    path = _first_format_path(store, doc["projectId"])
    if not path.is_file():
        return []
    kept = json.loads(path.read_text(encoding="utf-8"))
    return kept["notes"] if kept["revision"] == doc["revision"] else []


# -------------------------------------------------------------------------------------------------------------- projects
def _card(doc: dict[str, Any], active_id: str) -> dict[str, Any]:
    roots = [board["root"] for board in doc["artboards"]]
    return {
        "projectId": doc["projectId"], "name": doc["name"], "gameTag": doc["gameTag"], "artboardCount": len(roots),
        "totalNodes": sum(1 for root in roots for _ in walk(root)), "revision": doc["revision"], "updatedAt": doc["updatedAt"],
        "colors": list(doc["colors"].values())[:4], "active": doc["projectId"] == active_id,
    }


def list_projects(store: Store, *, project: str | None = None) -> dict[str, Any]:
    from . import projects as studio_projects

    with _UI_LOCK:
        idx = _read_index_locked(store)
        active_id = idx["activeProjectId"]
        items: list[dict[str, Any]] = []
        for pid in idx["order"]:
            try:
                items.append(_card(_load_project_locked(store, pid), active_id))
            except (OSError, ValueError, KeyError, TypeError, Problem) as exc:
                damaged_files.skipped(store, _project_path(store, pid), exc)
    filtered = studio_projects.filter_items(store, "ui_doc", items, id_key="projectId", project_key="studioProjectId", project=project)
    if active_id not in {item["projectId"] for item in filtered}:
        active_id = filtered[0]["projectId"] if filtered else ""
    for item in filtered:
        item["active"] = item["projectId"] == active_id
    return {"activeProjectId": active_id, "total": len(filtered), "projects": filtered}


def load_document(store: Store, project_id: str | None = None) -> dict[str, Any]:
    with _UI_LOCK:
        pid = project_id or _read_index_locked(store)["activeProjectId"]
        if not pid:
            raise Problem(404, tr("当前没有可用的 UI 工程，请先创建 UI 工程"))
        return _load_project_locked(store, pid)


def save_document(store: Store, doc: dict[str, Any], *, make_active: bool = True, record_undo: bool = False, step: str | None = None) -> dict[str, Any]:
    """Stores a whole document under its projectId, or as a new project when it has none. Saves that follow each other
    with the same `step` are undone together; a step that ends where it began is none."""
    found = problems(doc)
    if found:
        raise refused(found)
    with _UI_LOCK:
        idx = _read_index_locked(store)
        pid = str(doc.get("projectId") or f"ui_{uuid.uuid4().hex[:8]}")
        before = _load_project_locked(store, pid) if _project_path(store, pid).is_file() else None
        if record_undo and before:
            key = _hist_key(store, pid)
            name, revision, redo = _LAST_STEP.get(key) or ("", 0, [])
            if step is None or (name, revision) != (step, before["revision"]):
                _push(_UNDO_STACKS, key, before)
                redo = _REDO_STACKS.pop(key, [])
            _LAST_STEP[key] = (step or "", before["revision"] + 1, redo)
        saved = copy.deepcopy({**EMPTY, **doc, "projectId": pid, "revision": (before["revision"] if before else 0) + 1, "updatedAt": round(time.time(), 3)})
        if record_undo and before and (steps := _UNDO_STACKS[key]) and all(steps[-1].get(name) == value for name, value in saved.items() if name not in KEPT):
            steps.pop()
            _REDO_STACKS[key] = _LAST_STEP.pop(key)[2]
        _write_json_atomic(_project_path(store, pid), saved)
        is_new = pid not in idx["order"]
        if is_new:
            idx["order"].insert(0, pid)
        if make_active:
            idx["activeProjectId"] = pid
        _write_index_locked(store, idx)
    if is_new:
        from . import projects as studio_projects

        studio_projects.record_item(store, "ui_doc", pid)
    _noted(store, before or {"artboards": []}, saved)
    return saved


def replace_document(store: Store, doc: dict[str, Any], *, project_id: str | None = None) -> dict[str, Any]:
    """A whole document in the place of a project's own; undo brings that back."""
    with _UI_LOCK:
        pid = load_document(store, project_id)["projectId"]
        if isinstance(doc, dict):
            doc = {**doc, "projectId": pid}
        saved = save_document(store, doc, make_active=project_id is None, record_undo=True)
    return {"document": saved, **list_projects(store), **history_status(store, pid)}


def _noted(store: Store, before: dict[str, Any], saved: dict[str, Any]) -> None:
    """Tells the running piece of work which artboards it changed."""
    was = {board["id"]: board for board in before["artboards"]}
    # Tables and components may show on every artboard.
    shared = any(before.get(name) != value for name, value in saved.items() if name not in (*KEPT, "artboards", "name", "gameTag"))
    for board in saved["artboards"]:
        if shared or was.get(board["id"]) != board:
            turn_work.note(store, "ui_artboard", f"{saved['projectId']}/{board['id']}")
    if set(was) - {board["id"] for board in saved["artboards"]}:
        turn_work.note(store, "workspace", "ui")  # taking an artboard away is work too, with nothing left to show for it


def create_project(store: Store, *, name: str, width: int, height: int, game_tag: str = "") -> dict[str, Any]:
    """A project with one empty artboard."""
    board = {"id": "screen", "name": tr("画板 {n}", n=1), "x": 0, "y": 0, "width": width, "height": height, "backdrop": "$background",
             "root": {"id": "root", "type": "box", "width": "fill", "height": "fill", "layout": "stack", "ink": "$text", "children": []}}
    saved = save_document(store, {"version": VERSION, "name": name.strip(), "gameTag": game_tag.strip(), **NEUTRAL, "artboards": [board]})
    return {"document": saved, **list_projects(store)}


def switch_project(store: Store, project_id: str) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        if project_id not in idx["order"]:
            raise _not_there(project_id)
        doc = _load_project_locked(store, project_id)
        idx["activeProjectId"] = project_id
        _write_index_locked(store, idx)
        hist = _history_meta_locked(store, project_id)
    return {"document": doc, **list_projects(store), **hist}


def duplicate_project(store: Store, project_id: str, *, name: str | None = None) -> dict[str, Any]:
    source = load_document(store, project_id)
    twin = {key: value for key, value in source.items() if key not in KEPT}
    twin["name"] = (name or tr("{name} (副本)", name=source["name"])).strip()
    return {"document": save_document(store, twin), **list_projects(store)}


def rename_project(store: Store, project_id: str, *, name: str | None = None, game_tag: str | None = None) -> dict[str, Any]:
    doc = load_document(store, project_id)
    if name is not None and name.strip():
        doc["name"] = name.strip()
    if game_tag is not None:
        doc["gameTag"] = game_tag.strip()
    saved = save_document(store, doc, make_active=False, record_undo=True)
    return {"document": saved, **list_projects(store), **history_status(store, project_id)}


def delete_project(store: Store, project_id: str) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        if project_id not in idx["order"]:
            raise _not_there(project_id)
        others = [row["projectId"] for row in list_projects(store)["projects"] if row["projectId"] != project_id]  # those that can be read
        if not others:
            raise Problem(400, tr("至少保留一份界面稿（可先新建另一份界面稿后再删除）"))
        idx["order"] = [pid for pid in idx["order"] if pid != project_id]
        for path in (_project_path(store, project_id), _first_format_path(store, project_id)):
            path.unlink(missing_ok=True)
        key = _hist_key(store, project_id)
        _UNDO_STACKS.pop(key, None)
        _REDO_STACKS.pop(key, None)
        _LAST_STEP.pop(key, None)
        if idx["activeProjectId"] not in others:
            idx["activeProjectId"] = others[0]
        _write_index_locked(store, idx)
        doc = _load_project_locked(store, idx["activeProjectId"])
        hist = _history_meta_locked(store, idx["activeProjectId"])
    from . import projects as studio_projects

    studio_projects.remove_item(store, "ui_doc", project_id)
    return {"deletedProjectId": project_id, "document": doc, **list_projects(store), **hist}


# -------------------------------------------------------------------------------------------------------------- examples
def own_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """What only a document has among the finished assets."""
    return library.fields(entry, "artboardCount")


def examples() -> list[dict[str, Any]]:
    """Finished documents that ship with the app."""
    out = []
    for asset_id, entry in preset_store.bundled("ui").items():
        words = entry["i18n"].get(current_locale()) or entry["i18n"]["zh-CN"]
        out.append({"id": asset_id, "name": words["name"], "description": words["description"], "thumbUrl": entry["thumbUrl"], **entry["meta"]})
    return out


def _example(example_id: str) -> tuple[str, dict[str, Any]]:
    found = {row["id"]: row for row in examples()}
    if example_id not in found:
        raise Problem(404, tr("没有示例 {id}；可用 {known}", id=example_id, known=", ".join(found)), code="UI_EXAMPLE")
    return found[example_id]["name"], json.loads(preset_store.open(example_id))


def open_example(store: Store, example_id: str, *, name: str | None = None, game_tag: str = "") -> dict[str, Any]:
    """An example as a project of its own."""
    called, doc = _example(example_id)
    saved = save_document(store, {**doc, "name": (name or called).strip(), "gameTag": game_tag.strip()})
    return {"document": saved, **list_projects(store)}


def begun(doc: dict[str, Any], board_id: str | None = None) -> dict[str, Any]:
    """The document without the values a new project starts with, as far as nothing shows them: nobody chose those. `board_id`: an
    empty artboard that is left out."""
    doc = {**doc, "artboards": [board for board in doc["artboards"] if board["id"] != board_id]}
    shown = scope.uses(doc, [*doc["artboards"], *(part["root"] for part in doc["components"])])
    return {**doc, **{table: {name: value for name, value in doc[table].items() if NEUTRAL[table].get(name) != value or (table, name) in shown} for table in NEUTRAL}}


def change_document(store: Store, project_id: str, change: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    """Stores what `change` makes of the document as it is now, as one step of undo. Leaves open what is open."""
    with _UI_LOCK:
        return save_document(store, change(load_document(store, project_id)), make_active=False, record_undo=True)


def take_back(store: Store, before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Puts `before` in the place of `after`, what a change made of it. False when the document is neither: somebody went on with it."""
    def alike(one: dict[str, Any], other: dict[str, Any]) -> bool:
        return all({**EMPTY, **one}.get(name) == {**EMPTY, **other}.get(name) for name in {*EMPTY, *one, *other} - set(KEPT))

    with _UI_LOCK:
        now = load_document(store, before["projectId"])
        if alike(now, after):
            save_document(store, before, make_active=False, record_undo=True)
        return alike(now, after) or alike(now, before)


def add_example(store: Store, example_id: str, *, project_id: str | None = None) -> dict[str, Any]:
    """The artboards of an example beside those of a project."""
    _, other = _example(example_id)
    with _UI_LOCK:
        doc, ids = operations.brought(load_document(store, project_id), other)
        saved = save_document(store, doc, make_active=project_id is None, record_undo=True)
    return {"document": saved, "addedArtboardIds": ids, **list_projects(store), **history_status(store, saved["projectId"])}


# -------------------------------------------------------------------------------------------------------------- changes
def apply_operations(store: Store, changes: Any, *, project_id: str | None = None, step: str | None = None) -> dict[str, Any]:
    """Carries out a list of operations (ui_design/operations.py) as a whole, or none of it."""
    with _UI_LOCK:
        try:
            doc, applied, notes = operations.apply(load_document(store, project_id), changes)
        except operations.Rejected as exc:
            raise refused(exc.problems) from exc
        saved = save_document(store, doc, make_active=project_id is None, record_undo=True, step=step)
    return {"document": saved, "applied": applied, "notes": notes, **list_projects(store), **history_status(store, saved["projectId"])}


def summarize_document(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "projectId": doc["projectId"], "name": doc["name"], "gameTag": doc["gameTag"], "revision": doc["revision"],
        "artboards": [{"id": board["id"], "name": board["name"], "width": board["width"], "height": board["height"], "nodes": sum(1 for _ in walk(board["root"]))}
                      for board in doc["artboards"]],
        "components": [{"id": part["id"], "name": part["name"]} for part in doc["components"]],
        "locales": list(doc["texts"]),
    }


# -------------------------------------------------------------------------------------------------------------- export
def export_ui(store: Store, *, fmt: str, artboard_id: str | None = None, project_id: str | None = None,
              size: tuple[int, int] | None = None, locale: str | None = None) -> dict[str, Any]:
    """Writes one artboard (svg, png), the whole document (json), or a package for an engine with one artboard or all of them,
    as a file of its own folder."""
    if fmt not in FORMATS:
        raise Problem(422, tr("没有导出格式 {format}；可用 {known}", format=fmt, known=", ".join(FORMATS)), code="UI_EXPORT_FORMAT")
    doc = load_document(store, project_id)
    grant = paid_export.authorize_export(store, target=f"ui_{fmt}")
    notes: list[str] = []
    if fmt in ENGINES:
        if size or locale:
            raise Problem(422, tr("引擎资源包里有画板的所有尺寸和语言，不用选"), code="UI_EXPORT_FORMAT")
        made = engines.package(store, doc, fmt, board_id=artboard_id)
        stem, notes, content = engines.folder_name(made), made.notes, engines.archive(made, account_code=grant.account_code)
    elif fmt == "json":
        if artboard_id or size or locale:
            raise Problem(422, tr("JSON 导出的是整份文档，不选画板、尺寸和语言"), code="UI_EXPORT_FORMAT")
        stem, content = doc["projectId"], json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8")
    else:
        if artboard_id is None:
            if len(doc["artboards"]) > 1:
                raise Problem(422, tr("请选择要导出的画板：{known}", known=", ".join(board["id"] for board in doc["artboards"])), code="UI_ARTBOARD")
            artboard_id = doc["artboards"][0]["id"]
        if fmt == "svg":
            text, notes = look.svg(store, doc, artboard_id, size=size, locale=locale)
            content = text.encode("utf-8")
        else:
            content = look.draw(store, doc, artboard_id, size=size, locale=locale)
        board = next(board for board in doc["artboards"] if board["id"] == artboard_id)
        notes += measure.lacking(store, doc, board)
        other = size and tuple(size) != (board["width"], board["height"])
        stem = "_".join([artboard_id, *(["x".join(map(str, size))] if other else []), *([locale] if locale else [])])
    folder = store.root / "ui_exports" / f"{stem}_{uuid.uuid4().hex[:10]}"
    folder.mkdir(parents=True)
    suffix, mime = FORMATS[fmt]
    path = folder / f"{stem}.{suffix}"
    path.write_bytes(content)
    return {
        **grant.manifest_fields(), "licenceNotice": grant.report_line(), "format": fmt, "filename": path.name, "mime": mime, "path": str(path), "bytes": len(content),
        "contentBase64": base64.b64encode(content).decode("ascii"), "notes": notes,
    }


def send_ui(store: Store, target: str, project_path: str, *, artboard_id: str | None = None, project_id: str | None = None, replaces: str | None = None) -> dict[str, Any]:
    """Puts the document, or one artboard of it, into a game project. The delivery is called projectId, or projectId/artboardId."""
    engines.check_can_send(store, target, project_path)
    made = engines.package(store, load_document(store, project_id), target, board_id=artboard_id)
    return engines.send(store, made, project_path, paid_export.authorize_export(store, target=f"ui_{target}"), replaces=replaces)
