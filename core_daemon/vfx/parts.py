"""A change to a design as the parts of it that change. Whoever changes a design writes only these, each one whole; everything else stays
exactly as it was, whatever the answer forgets to say about it."""

from __future__ import annotations

import copy
import re
from typing import Any

from ..formats import SpecError
from .schema import DESIGN

LISTS = ("phases", "layers")  # parts with an id, in an order that means something
NAMED = ("markers", "points", "bodies", "textures")
FIELDS = ("design", *LISTS, *NAMED, "remove", "order")

FORMAT = (
    '{"design"?: {the fields of DESIGN that change}, "phases"?: [phase], "layers"?: [layer], "markers"?: {name: marker}, "points"?: {name: point}, "bodies"?: {name: body}, '
    '"textures"?: {name: texture}, "remove"?: {"phases" | "layers" | "markers" | "points" | "bodies" | "textures": [ids or names that go]}, '
    '"order"?: {"phases" | "layers": [every id in its new order]}}, only the parts of currentDesign that change or are new, each of these whole as the format says. '
    "What you leave out stays exactly as it is. What is new comes after the others unless `order` says otherwise.")


def _held(graph: dict[str, Any], name: str):
    """The list or object that holds the parts called `name`, made when there is none."""
    holder = graph if name in ("layers", "textures") else graph["design"]
    if holder.get(name) is None:
        holder[name] = [] if name in LISTS else {}
    return holder[name]


def rows(graph: dict[str, Any], name: str):
    """The parts of a design called `name`, [] or {} when it has none."""
    return (graph if name in ("layers", "textures") else graph["design"]).get(name) or ([] if name in LISTS else {})


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(one, str) for one in value)


def _keys(value: Any, allowed, path: str) -> list[SpecError]:
    if not isinstance(value, dict):
        return [SpecError(path, "需要对象")]
    return [SpecError(f"{path}.{key}", f"这里没有这一项，只能是 {', '.join(allowed)}") for key in value if key not in allowed]


def _malformed(change: Any) -> list[SpecError]:
    wrong = _keys(change, FIELDS, "graph")
    if wrong:
        return wrong
    for name in LISTS:
        rows = change.get(name, [])
        ids = [row.get("id") if isinstance(row, dict) else None for row in rows] if isinstance(rows, list) else [None]
        if not _strings(ids) or len(set(ids)) < len(ids):
            wrong.append(SpecError(f"graph.{name}", "需要列表，每一项有自己的 id"))
    wrong += [SpecError(f"graph.{name}", "需要对象") for name in NAMED if not isinstance(change.get(name, {}), dict)]
    wrong += _keys(change.get("design", {}), DESIGN, "graph.design")
    for key, allowed in (("remove", (*LISTS, *NAMED)), ("order", LISTS)):
        rows = change.get(key, {})
        wrong += _keys(rows, allowed, f"graph.{key}") or [SpecError(f"graph.{key}.{name}", "需要名称的列表") for name, names in rows.items() if not _strings(names)]
    return wrong


def put(change: Any, previous: dict[str, Any]) -> tuple[dict[str, Any] | None, list[SpecError]]:
    """`previous` with the parts of `change` in it, and what is wrong with the change itself. Whether the whole fits the format is not
    looked at here."""
    wrong = _malformed(change)
    if wrong:
        return None, wrong
    change, graph = copy.deepcopy(change), copy.deepcopy(previous)
    graph["design"].update(change.get("design", {}))
    removed = change.get("remove", {})
    for name in (*LISTS, *NAMED):
        gone, new = removed.get(name, []), change.get(name, [] if name in LISTS else {})
        if not gone and not new:
            continue
        held = _held(graph, name)
        ids = [row["id"] for row in held] if name in LISTS else list(held)
        given = [row["id"] for row in new] if name in LISTS else list(new)
        for one in gone:
            if one not in ids:
                wrong.append(SpecError(f"graph.remove.{name}", f"现在的方案里没有 {one}，有 {', '.join(ids)}"))
            elif one in given:
                wrong.append(SpecError(f"graph.remove.{name}", f"{one} 不能既去掉又写出来"))
        if name in LISTS:
            fresh = {row["id"]: row for row in new}
            held[:] = [fresh.pop(row["id"], row) for row in held if row["id"] not in gone] + [row for row in new if row["id"] in fresh]
        else:
            held.update(new)
            for one in gone:
                held.pop(one, None)
            if not held and name != "markers":  # what a design may leave out is not there when it is empty
                (graph if name == "textures" else graph["design"]).pop(name)
    for name, order in change.get("order", {}).items():
        held = _held(graph, name)
        rows = {row["id"]: row for row in held}
        if sorted(order) != sorted(rows):
            wrong.append(SpecError(f"graph.order.{name}", f"需要每一个 id 正好一次：{', '.join(rows)}"))
        else:
            held[:] = [rows[one] for one in order]
    return graph, wrong


def named(error: SpecError, graph: dict[str, Any]) -> SpecError:
    """A problem of the whole design with the id of its layer or phase in place of its number, which the answer does not show."""
    found = re.match(r"(layers|design\.phases)\[(\d+)\]", error.path)
    if not found:
        return error
    name, at = found[1].rpartition(".")[2], int(found[2])
    return SpecError(f"{name}.{_held(graph, name)[at]['id']}{error.path[found.end():]}", error.message)


def between(previous: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    """The change that turns one design into another."""
    change: dict[str, Any] = {}
    fields = {key: value for key, value in graph["design"].items() if key in DESIGN and value != previous["design"].get(key)}
    if fields:
        change["design"] = fields
    before, after = copy.deepcopy(previous), copy.deepcopy(graph)
    for name in (*LISTS, *NAMED):
        old, new = _held(before, name), _held(after, name)
        if name in LISTS:
            rows, order = {row["id"]: row for row in old}, [row["id"] for row in new]
            parts: Any = [row for row in new if rows.get(row["id"]) != row]
            kept = [one for one in rows if one in order]
            if order != [*kept, *(one for one in order if one not in rows)]:
                change.setdefault("order", {})[name] = order
        else:
            rows, order = old, list(new)
            parts = {key: value for key, value in new.items() if old.get(key) != value}
        if parts:
            change[name] = parts
        if gone := [one for one in rows if one not in order]:
            change.setdefault("remove", {})[name] = gone
    return change
