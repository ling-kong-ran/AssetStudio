"""What of an interface document belongs to one artboard or to chosen nodes of it, and whether a change stayed inside."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..formats import SpecError
from .names import mapped
from .schema import KEPT, TABLES
from .tree import children_of, find, parents, walk

EVERY = (*TABLES, "components")
FRAME = ("name", "width", "height", "also", "safe", "target")


@dataclass(frozen=True)
class Scope:
    """`nodes`: only these and what is put beside them; none means the whole artboard. `fixed`: entries of the tables and
    components that show elsewhere too, by table. `frame`: whether name and sizes of the artboard stay."""
    nodes: tuple[str, ...] = ()
    fixed: dict[str, list[str]] = field(default_factory=dict)
    frame: bool = False


def names(document: dict[str, Any]) -> dict[str, list[str]]:
    """All entries a document has, by table."""
    return {**{table: list(document[table]) for table in TABLES if table != "texts"}, "texts": sorted({key for table in document["texts"].values() for key in table}),
            "components": [part["id"] for part in document["components"]]}


def uses(document: dict[str, Any], values: Iterable[Any]) -> set[tuple[str, str]]:
    """(table, name) of every entry these nodes or artboards show, also through components and text styles."""
    parts = {part["id"]: part["root"] for part in document["components"]}
    found: set[tuple[str, str]] = set()
    todo = list(values)

    def seen(table, name):
        if (table, name) not in found:
            found.add((table, name))
            if table == "components":
                todo.append(parts[name])
            elif table == "textStyles":
                todo.append(document["textStyles"][name])
        return name

    while todo:
        mapped(todo.pop(), seen)
    return found


def elsewhere(document: dict[str, Any], board_id: str, nodes: Iterable[str] = ()) -> dict[str, list[str]]:
    """The entries that something besides these nodes of an artboard shows, or nothing at all: by table, for `Scope.fixed`."""
    board, chosen = next(board for board in document["artboards"] if board["id"] == board_id), set(nodes)
    others = [other for other in document["artboards"] if other is not board]
    if chosen:
        inside, rest = [node for node in walk(board["root"]) if node["id"] in chosen], _rest(board, chosen, {node["id"] for node in walk(board["root"])}, set())
    else:
        inside, rest = [board], {}
    mine = uses(document, inside) - uses(document, [*others, rest])
    return {table: [name for name in there if (table, name) not in mine] for table, there in names(document).items()}


def alone(document: dict[str, Any], board_id: str | None = None) -> dict[str, Any]:
    """The document with this one of its artboards, or none, and all it has to draw with."""
    return copy.deepcopy({**{name: value for name, value in document.items() if name not in KEPT},
                          "artboards": [board for board in document["artboards"] if board["id"] == board_id]})


def without(document: dict[str, Any], board_id: str) -> dict[str, Any]:
    """The document without an artboard and without what only that one showed."""
    fixed = elsewhere(document, board_id)
    out = copy.deepcopy({**document, "artboards": [board for board in document["artboards"] if board["id"] != board_id]})
    return trimmed(out, {(table, name) for table, kept in fixed.items() for name in kept})


def trimmed(document: dict[str, Any], kept: set[tuple[str, str]]) -> dict[str, Any]:
    """The document with only these entries."""
    out = {table: {name: value for name, value in document[table].items() if (table, name) in kept} for table in TABLES if table != "texts"}
    texts = {locale: {key: said for key, said in table.items() if ("texts", key) in kept} for locale, table in document["texts"].items()}
    return {**document, **out, "texts": {locale: table for locale, table in texts.items() if table},
            "components": [part for part in document["components"] if ("components", part["id"]) in kept]}


# -------------------------------------------------------------------------------------------------------------- did a change stay inside
def _entry(document, table, name):
    if table == "texts":
        return {locale: words[name] for locale, words in document["texts"].items() if name in words}
    if table == "components":
        return next((part for part in document["components"] if part["id"] == name), None)
    return document[table].get(name)


def _rest(board, chosen: set[str], old: set[str], above: set[str]) -> dict[str, Any]:
    """An artboard without the chosen nodes and without new ones (not in `old`) in the boxes `above` them. What pointed to them points nowhere."""
    gone: set[str] = set()

    def left(node):
        children = []
        for child in children_of(node):
            if child["id"] in chosen or child["id"] not in old and node["id"] in above:
                gone.update(one["id"] for one in walk(child))
            else:
                children.append(left(child))
        return {**node, **({"children": children} if "children" in node else {})}

    root = {} if board["root"]["id"] in chosen else left(copy.deepcopy(board["root"]))
    for node in walk(root) if root else ():
        for ways in ([node["focus"]] if "focus" in node else []):
            node["focus"] = {way: target for way, target in ways.items() if target.split("/")[0] not in gone}
            if not node["focus"]:
                del node["focus"]
        for look in (node.get("states") or {}).values():
            if "parts" in look:
                look["parts"] = {name: patch for name, patch in look["parts"].items() if name not in gone}
    frame = {name: value for name, value in board.items() if name != "root" and not (name == "focus" and (not root or value.split("/")[0] in gone))}
    return {**frame, "root": root}


def problems(before: dict[str, Any], after: dict[str, Any], board_id: str, scope: Scope) -> list[SpecError]:
    """Everything a change touched that was not its own. `before` and `after` have the one artboard."""
    found = [SpecError(f"{table}.{name}", "其他地方也在用，不能改也不能删：换一个新名称，用新的")
             for table, fixed in scope.fixed.items() for name in fixed if _entry(before, table, name) != _entry(after, table, name)]
    if [board["id"] for board in after["artboards"]] != [board_id]:
        return [*found, SpecError("artboards", f"只能有画板 {board_id}：不能增加、删除或复制画板")]
    if any(before.get(name) != after.get(name) for name in ("name", "gameTag")):
        found.append(SpecError("document", "工程的名称不能改"))
    was, now = before["artboards"][0], after["artboards"][0]
    if scope.frame:
        found += [SpecError(f"artboards.{board_id}.{name}", "画板的名称和尺寸不能改") for name in FRAME if was.get(name) != now.get(name)]
    if scope.nodes:
        found += _strayed(was, now, board_id, set(scope.nodes))
    return found


def _strayed(was, now, board_id, chosen) -> list[SpecError]:
    over = parents(was["root"])
    above = {over[name]["id"] for name in chosen if over.get(name)}
    old = {node["id"] for node in walk(was["root"])}
    one, two = _rest(was, chosen, old, above), _rest(now, chosen, old, above)
    if one == two:
        return []

    def rows(board):
        own = {name: value for name, value in board.items() if name != "root"}
        return {board_id: own, **({node["id"]: {**node, "children": [child["id"] for child in children_of(node)]} for node in walk(board["root"])} if board["root"] else {})}

    a, b = rows(one), rows(two)
    names_ = [name for name in dict.fromkeys((*a, *b)) if a.get(name) != b.get(name)]
    return [SpecError(f"artboards.{board_id}.{name}", f"不能改：只能改 {', '.join(sorted(chosen))}，或在它旁边加新的") for name in names_]


def chosen(board: dict[str, Any], nodes: Iterable[str]) -> list[str]:
    """The nodes that are there, by id."""
    return [name for name in nodes if find(board["root"], name)]
