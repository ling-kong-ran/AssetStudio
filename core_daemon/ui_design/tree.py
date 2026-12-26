"""The nodes of an interface document as a tree: walking it, and putting components in their places.

`src/uivector/tree.ts` does the same for the renderer; tests/backend/ui_design/test_ui_design.py compares the two.
"""

from __future__ import annotations

import copy
from typing import Any, Iterator

# What an instance says about itself goes before what the root of its component says.
OWN = ("name", "code", "width", "height", "share", "min", "max", "place", "opacity", "hidden", "turn")


def children_of(node: dict[str, Any]) -> list[dict[str, Any]]:
    return node.get("children") or []


def walk(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in children_of(node):
        yield from walk(child)


def words(node: dict[str, Any]) -> str:
    """What is written on a node itself, in the language of the document; "" when nothing is."""
    return node.get("text", node.get("placeholder", ""))


def has_letters(node: dict[str, Any]) -> bool:
    """Whether another language could say it differently: a number alone is the same everywhere."""
    return any(letter.isalpha() for letter in words(node))


def parents(root: dict[str, Any]) -> dict[str, dict[str, Any] | None]:
    """Id of every node to its parent."""
    out: dict[str, dict[str, Any] | None] = {root["id"]: None}
    for node in walk(root):
        out |= {child["id"]: node for child in children_of(node)}
    return out


def find(root: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    return next((node for node in walk(root) if node["id"] == node_id), None)


def cycle(components: dict[str, dict[str, Any]]) -> list[str]:
    """Ids of components that contain each other, in the order they do; empty when none does."""
    done: set[str] = set()

    def look(name, path):
        if name in path:
            return [*path[path.index(name):], name]
        if name in done:
            return []
        for node in walk(components[name]["root"]):
            if node["type"] in ("use", "repeat") and (loop := look(node["component"], [*path, name])):
                return loop
        done.add(name)
        return []

    return next((loop for name in components if (loop := look(name, []))), [])


def expand(document: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """A copy of the tree with every component in its place. The root of an instance has the id of the instance, a node
    inside it `instance/node`; an item of a repeat is `repeat/0`. `use` nodes are gone, a repeat is a box; both keep the
    id of their component as `from`. A group of toggles inside of an instance is `instance/group`; the root of the instance
    is of a group of the place it stands in, and so is a toggle that the instance gives a group."""
    parts = {part["id"]: part["root"] for part in document.get("components") or []}
    return _put(copy.deepcopy(root), parts, "")


def _put(node, parts, inner):
    """`inner` stands in front of the ids of this tree."""
    node["id"] = inner + node["id"]
    if node.get("focus"):
        node["focus"] = {way: inner + target for way, target in node["focus"].items()}
    if node.get("states"):
        node["states"] = {state: _parts(look, inner) for state, look in node["states"].items()}
    if "group" in node:
        node["group"] = inner + node["group"]
    if node["type"] == "use":
        here = _instance(parts, node["component"], node.get("set") or {}, node["id"], inner)
        return {**here, **{field: node[field] for field in OWN if field in node}}
    if node["type"] == "repeat":
        node["children"] = [_instance(parts, node["component"], item, f"{node['id']}/{i}", inner) for i, item in enumerate(node.pop("items"))]
        node["from"] = node.pop("component")
        node["type"] = "box"
        return node
    if node.get("children"):
        node["children"] = [_put(child, parts, inner) for child in node["children"]]
    return node


def _parts(look, inner):
    return {**look, "parts": {inner + name: change for name, change in look["parts"].items()}} if "parts" in look else look


def _instance(parts, component, changes, name, outer):
    root = copy.deepcopy(parts[component])
    own = root["id"]
    aims, groups = {}, {}
    for node in walk(root):
        change = copy.deepcopy(changes.get(node["id"]) or {})
        # Written beside the instance, so its ids and groups are those of that place.
        if "focus" in change:
            aims[node["id"]] = {way: outer + target for way, target in (change.pop("focus") or {}).items()}
        if change.get("group") is not None:
            groups[f"{name}/{node['id']}"] = outer + change["group"]
        node.update(change)
        for field in [field for field, value in node.items() if value is None]:
            del node[field]
    placed = _put(root, parts, name + "/")
    for node in walk(placed):
        for origin, aim in aims.items():
            if node["id"] == f"{name}/{origin}":
                node["focus"] = aim
        if node["id"] in groups:
            node["group"] = groups[node["id"]]
    if "group" in placed and placed["id"] not in groups:
        placed["group"] = outer + placed["group"].removeprefix(name + "/")
    return _renamed(placed, f"{name}/{own}", name) | {"from": component}


def _renamed(tree, old, new):
    """The root of an instance goes by the id of the instance, also where others point to it."""
    def fresh(name):
        return new if name == old else name

    for node in walk(tree):
        node["id"] = fresh(node["id"])
        if node.get("focus"):
            node["focus"] = {way: fresh(target) for way, target in node["focus"].items()}
    return tree
