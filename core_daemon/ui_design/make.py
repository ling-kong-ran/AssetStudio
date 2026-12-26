"""What drawn screens become: pictures with measurements to look at, and artboards of a project.

What a piece of work drew is kept as one document until it is delivered, so that its screens share tables and components.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Iterable

from PIL import Image

from .. import ui_vector
from ..designing import Picture
from ..i18n import tr
from ..store import Problem, Store
from . import files, look, measure, operations, schema, scope
from .tree import children_of, expand, walk

SIZES, LANGUAGES = 3, 2  # further pictures of a screen for the model; the measurements see every size and language
BESIDE = 60  # px between artboards
Put = Callable[[Store, str, Callable[[dict[str, Any]], dict[str, Any]]], Any]  # ui_vector.change_document, or what does more around it


# -------------------------------------------------------------------------------------------------------------- to look at
def shown(store: Store, document: dict[str, Any], board_id: str, folder: Path, *, known: Iterable[dict[str, Any]] = (),
          check_cancelled: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """Pictures of an artboard, and what is measured on it. `known`: issues of an earlier state; the same ones are marked, a change is not to blame for them."""
    board = next(board for board in document["artboards"] if board["id"] == board_id)
    controls = [node["id"] for node in walk(expand(document, board["root"])) if node["type"] == "control" and node["role"] != "progress" and not node.get("disabled")]
    size = f"{board['width']:g}x{board['height']:g}"
    first = {"states": {board["focus"]: ["focused"]}} if board.get("focus") in controls else {}
    wanted: list[tuple[str, str, dict[str, Any]]] = [(size + (" as it opens" if first else ""), size.replace("x", "×"), first)]
    if controls:
        wanted.append((f"{size} with every control focused", tr("拿到焦点时"), {"states": {name: ["focused"] for name in controls}}))
    wanted += [(f"{w:g}x{h:g}", f"{w:g}×{h:g}", {"size": (w, h)}) for w, h in (board.get("also") or ())[:SIZES]]
    longest = sorted((locale for locale, table in document["texts"].items() if table), key=lambda locale: -sum(map(len, document["texts"][locale].values())))
    wanted += [(f"{size} in {locale}", locale, {"locale": locale}) for locale in longest[:LANGUAGES]]
    views = []
    with look.view(store, document, check_cancelled=check_cancelled) as view:
        for i, (label, name, how) in enumerate(wanted):
            path = folder / f"{board_id}-{i}.png"
            path.write_bytes(view.draw(board_id, **how))
            views.append({"label": label, "name": name, "path": str(path)})
    before = {(issue["kind"], issue["what"]) for issue in known}
    issues = [{"level": row["level"], "kind": row["kind"], "nodes": row["nodes"], "what": row["message"], "where": row["where"], "known": (row["kind"], row["message"]) in before}
              for row in measure.findings(store, document, [board_id], check_cancelled=check_cancelled)]
    return {"previewPath": views[0]["path"], "size": size, "views": views, "issues": issues, "missing": measure.missing_pictures(store, document, board)}


def pictures(seen: dict[str, Any]) -> list[Picture]:
    return [Picture(f"CURRENT {row['label']}", Path(row["path"]).read_bytes()) for row in seen["views"]]


def _places(issue: dict[str, Any]) -> list[str]:
    return [" ".join(filter(None, (f"{place['size'][0]:g}x{place['size'][1]:g}", place["locale"]))) for place in issue["where"]]


def measured(seen: dict[str, Any]) -> list[dict[str, Any]]:
    """The issues for a model that is to put them right: with the nodes, and where only some sizes or languages have them."""
    return [{"level": issue["level"], "problem": issue["what"], "nodes": issue["nodes"], "at": _places(issue)} for issue in seen["issues"]]


def only_at(issue: dict[str, Any], seen: dict[str, Any]) -> list[str]:
    """For a person, who looks at the artboard as it is: the sizes and languages an issue belongs to, when it is not to be seen there."""
    places = _places(issue)
    return [] if seen["size"] in places else [place.replace("x", "×", 1) for place in places]


def failing(seen: dict[str, Any]) -> list[dict[str, Any]]:
    """What a player cannot read, reach or see, as far as this work is to blame for it."""
    return [issue for issue in seen["issues"] if issue["level"] == "failed" and not issue["known"]]


# -------------------------------------------------------------------------------------------------------------- pictures to place
def usable(store: Store, rows: Iterable[dict[str, Any]], document: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Pictures a design may place, by id: the ones that were sent along, and those the document shows already."""
    out: dict[str, dict[str, Any]] = {}
    for number, row in enumerate(rows, 1):
        if row["seconds"] is None:  # a moment of a video only shows what is meant
            kept = files.keep(store, Path(row["path"]).read_bytes())
            out[kept["id"]] = {"width": kept["width"], "height": kept["height"], "sentAs": f"REFERENCE {number}"}
    for name in sorted(look.named_files(document)) if document else ():
        place = files.find(store, name)
        if place is not None and name.endswith(schema.PICTURES) and name not in out:
            with Image.open(place) as picture:
                out[name] = {"width": picture.width, "height": picture.height}
    for part in [*document["artboards"], *document["components"]] if document else ():
        for node in walk(part["root"]):
            if node["type"] == "image" and node.get("asset") in out and node.get("shows"):
                out[node["asset"]].setdefault("shows", node["shows"])
    return out


# -------------------------------------------------------------------------------------------------------------- one document of all screens
def empty(name: str = "") -> dict[str, Any]:
    return {"version": schema.VERSION, "name": name, **copy.deepcopy(ui_vector.EMPTY), "artboards": []}


def is_empty(board: dict[str, Any]) -> bool:
    return not children_of(board["root"])


def joined(document: dict[str, Any], drawn: dict[str, Any], order: Iterable[str], *, in_a_row: bool) -> dict[str, Any]:
    """The document with the one artboard of `drawn` in the place of an earlier version of it. What the two mean alike is there once.
    `in_a_row`: whether the artboards are laid side by side; otherwise each one lies where it says."""
    board = drawn["artboards"][0]
    board_id, spot = board["id"], (board["x"], board["y"])
    if any(board["id"] == board_id for board in document["artboards"]):
        document = scope.without(document, board_id)
    kept = {(table, name) for table, there in scope.names(document).items() for name in there} | scope.uses(drawn, drawn["artboards"])
    out, _ = operations.brought(document, scope.trimmed(drawn, kept))
    out["artboards"][-1]["x"], out["artboards"][-1]["y"] = spot
    places, right = {name: i for i, name in enumerate(order)}, 0
    out["artboards"].sort(key=lambda board: places[board["id"]])
    for board in out["artboards"] if in_a_row else ():
        board["x"], board["y"], right = right, 0, right + board["width"] + BESIDE
    return out


def restyled(document: dict[str, Any], old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """The document with the values a new look gives to the names of the old one."""
    out = copy.deepcopy(document)
    for table in ("colors", "numbers", "textStyles"):
        for name, value in new.get(table, {}).items():
            if name not in out[table] or out[table][name] == old.get(table, {}).get(name):
                out[table][name] = copy.deepcopy(value)
    return out


# -------------------------------------------------------------------------------------------------------------- into a project
def _gone(store: Store, project_id: str) -> bool:
    try:
        ui_vector.load_document(store, project_id)
    except Problem as exc:
        if exc.status != 404:
            raise
        return True
    return False


def add(store: Store, drawn: dict[str, Any], *, project_id: str | None, into: str | None = None, put: Put = ui_vector.change_document) -> dict[str, Any]:
    """Puts the artboards into a project as one step of undo, or makes a project of them. `into`: an empty artboard that the only one of them fills.
    `put` stores the change of the project."""
    notices = []
    if project_id is not None and _gone(store, project_id):
        notices.append(tr("原来的界面稿已经不在了，结果放进了新的界面稿"))
        project_id = into = None
    if project_id is None:
        saved = ui_vector.save_document(store, scope.trimmed(drawn, scope.uses(drawn, drawn["artboards"])))
        return {"projectId": saved["projectId"], "artboardIds": [board["id"] for board in saved["artboards"]], "notices": notices}
    ids: list[str] = []

    def change(now):
        place = next((i for i, board in enumerate(now["artboards"]) if board["id"] == into and is_empty(board)), None)
        if into and place is None:
            notices.append(tr("选中的画板已经有内容或不在了，结果放在了旁边"))
        out, brought = operations.brought(ui_vector.begun(now, into if place is not None else None), scope.trimmed(drawn, scope.uses(drawn, drawn["artboards"])))
        if place is not None:
            was, board = now["artboards"][place], out["artboards"].pop()
            board.update(id=into, x=was["x"], y=was["y"])
            out["artboards"].insert(place, board)
            brought = [into]
        ids.extend(brought)
        return out

    put(store, project_id, change)
    return {"projectId": project_id, "artboardIds": ids, "notices": notices}


def change(store: Store, project_id: str, board_id: str, nodes: Iterable[str], done: list[dict[str, Any]], drawn: dict[str, Any], *, origin: dict[str, Any],
           put: Put = ui_vector.change_document) -> dict[str, Any]:
    """Carries out the operations of a finished change on the project as it is now, as one step of undo. `origin` has the
    artboard they were written for, `drawn` what they made of it. What a person did meanwhile stays; where both do not go
    together, the result is put beside as an artboard of its own; where the project is gone, into a new one. `put` as in `add`."""
    if _gone(store, project_id):
        return add(store, drawn, project_id=project_id)
    notices, ids = [], [board_id]

    def carried(now):
        board = next((board for board in now["artboards"] if board["id"] == board_id), None)
        if board is None or not scope.chosen(board, nodes) and nodes:
            return None
        here = scope.alone(now, board_id)
        try:
            after, touched, _ = operations.apply(here, done)
            _, meant, _ = operations.apply(origin, done)
        except operations.Rejected:
            return None
        if touched != meant:  # a copy has another name here than the one the later operations call it by
            return None
        if scope.problems(here, after, board_id, scope.Scope(tuple(nodes), scope.elsewhere(now, board_id, nodes))):
            return None
        if board != origin["artboards"][0]:
            notices.append(tr("画板在这期间改过：修改做在了现在的内容上，之前的预览和它不完全一样"))
        return {**now, **{name: after[name] for name in scope.EVERY}, "artboards": [after["artboards"][0] if one is board else one for one in now["artboards"]]}

    def beside(now):
        out, brought = operations.brought(now, scope.trimmed(drawn, scope.uses(drawn, drawn["artboards"])))
        ids[:] = brought
        notices.append(tr("画板在这期间改过，和这次修改对不上：结果放在了旁边，原来的画板没有动"))
        return out

    put(store, project_id, lambda now: carried(now) or beside(now))
    return {"projectId": project_id, "artboardIds": ids, "notices": notices}
