"""Changes of an interface document, written as a list that is carried out as a whole or not at all."""

from __future__ import annotations

import copy
import re
from typing import Any, Callable, Iterable

from ..formats import SpecError, check_fields, fail, fields_in_words, integer, ref
from ..i18n import tr
from .names import mapped, renamed
from .schema import TABLES, problems
from .tree import OWN, children_of, find, parents, walk

_PART = dict(
    artboardId=ref("name", "id of the artboard the node is in", "", optional=True),
    componentId=ref("name", "id of the component the node is in", "instead of artboardId", optional=True),
)
_ID = ref("name", "id", "")
_INDEX = integer(0, 100000, "place among its new siblings, the last one when left out", optional=True)
_FIELDS = ref("object", "{field: value}", "a field given is replaced as a whole; null takes it away")
_NAME = ref("name", "name of the entry", "")
OPERATIONS: dict[str, dict[str, dict[str, dict]]] = {
    "node": dict(
        set=dict(**_PART, id=_ID, fields=_FIELDS),
        add=dict(**_PART, parent=ref("name", "id of a box or control", ""), index=_INDEX, node=ref("object", "a node", "with ids that are not taken there")),
        remove=dict(**_PART, id=_ID),
        move=dict(**_PART, id=_ID, parent=ref("name", "id of a box or control", ""), index=_INDEX),
        duplicate=dict(**_PART, id=_ID),
        extract=dict(**_PART, id=_ID, component=ref("name", "id of the new component", "the node becomes its root, and an instance with the id of the node stands in its place"),
                     name=ref("name", "name of the new component", "")),
        detach=dict(**_PART, id=ref("name", "id of a use or repeat", "the nodes of its component take its place and belong to this artboard or component from then on")),
    ),
    "artboard": dict(
        set=dict(artboardId=_ID, fields=_FIELDS), add=dict(artboard=ref("object", "an artboard", "")), remove=dict(artboardId=_ID),
        move=dict(artboardId=_ID, index=_INDEX), duplicate=dict(artboardId=_ID),
    ),
    "component": dict(
        set=dict(componentId=_ID, fields=_FIELDS), add=dict(component=ref("object", "a component", "")), remove=dict(componentId=_ID),
        move=dict(componentId=_ID, index=_INDEX), duplicate=dict(componentId=_ID),
    ),
    **{table: dict(set=dict(name=_NAME, value=ref("any", "its value", "adds the entry when there is none")), remove=dict(name=_NAME),
                   rename=dict(name=_NAME, to=ref("name", "new name", "everything that uses the entry follows"))) for table in TABLES if table != "texts"},
    "texts": dict(set=dict(name=ref("name", "language", ""), value=ref("object", "{key: text}", "adds or changes these keys; null takes one away")),
                  remove=dict(name=ref("name", "language", ""))),
    "document": dict(set=dict(fields=ref("object", "{name?, gameTag?}", ""))),
}
FIXED = {"node": ("id", "type", "role", "children"), "artboard": ("id", "root"), "component": ("id", "root")}


class Rejected(ValueError):
    """The operations, or the document they would lead to, are not in order. `problems` has every one with its place."""

    def __init__(self, found: list[SpecError]):
        super().__init__("；".join(str(problem) for problem in found[:12]))
        self.problems = found


def in_words() -> str:
    """The operations for a model that writes them."""
    return "\n".join(f'on "{on}":\n' + "\n".join(f'  op "{op}":\n{fields_in_words(fields, 2)}' for op, fields in ops.items()) for on, ops in OPERATIONS.items())


def _name(value, spec, path, ctx):
    if not isinstance(value, str) or not value:
        fail(path, "需要名称")


def _object(value, spec, path, ctx):
    if not isinstance(value, dict):
        fail(path, "需要对象")


_REFS = {"name": _name, "object": _object, "any": lambda *_: None}


def apply(document: dict[str, Any], operations: Any) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """The changed copy, what each operation touched, and what went along with it. Raises Rejected."""
    if not isinstance(operations, list) or not operations:
        raise Rejected([SpecError("operations", "需要至少一项操作")])
    work = _Work(copy.deepcopy(document))
    done = []
    for i, operation in enumerate(operations):
        path = f"operations[{i}]"
        try:
            done.append(work.run(operation, path))
        except SpecError as exc:
            raise Rejected([exc]) from exc
        except (KeyError, TypeError, AttributeError) as exc:
            # A node given with the wrong shape; the check of the whole says what is wrong with it.
            raise Rejected(problems(work.document) or [SpecError(path, f"内容不完整：{exc}")]) from exc
    if found := problems(work.document):
        raise Rejected(found)
    unused = [tr("{nodes} 的 {fields} 在新的布局里没有作用，已去掉", nodes="、".join(dict.fromkeys(nodes)), fields=fields) for fields, nodes in work.unused.items()]
    return work.document, done, [*work.notes, *unused]


class _Work:
    def __init__(self, document):
        self.document, self.notes = document, []
        self.unused: dict[str, list[str]] = {}  # fields that mean nothing in a new layout, and the nodes that had them

    def run(self, operation, path) -> dict[str, Any]:
        if not isinstance(operation, dict):
            fail(path, "需要对象")
        on, op = operation.get("on"), operation.get("op")
        if not isinstance(on, str) or on not in OPERATIONS:
            fail(f"{path}.on", f"只能是 {', '.join(OPERATIONS)}")
        if not isinstance(op, str) or op not in OPERATIONS[on]:
            fail(f"{path}.op", f"只能是 {', '.join(OPERATIONS[on])}")
        given = {name: value for name, value in operation.items() if name not in ("on", "op")}
        check_fields(given, OPERATIONS[on][op], path, {"refs": _REFS, "null": False})
        kind = on if on in ("node", "artboard", "component", "texts", "document") else "table"
        return {"op": op, "on": on, **getattr(self, f"{kind}_{op}")(**({"table": on} if kind == "table" else {}), **{name.replace("Id", "_id"): value for name, value in given.items()}, path=path)}

    # ---------------------------------------------------------------- finding
    def _listed(self, kind, name, path):
        rows = self.document[f"{kind}s"]
        at = next((i for i, row in enumerate(rows) if row["id"] == name), None)
        if at is None:
            fail(f"{path}.{kind}Id", f"没有 {name}；已有 {', '.join(row['id'] for row in rows) or '无'}")
        return rows, at

    def _part(self, artboard_id, component_id, path):
        """The artboard or component an operation on nodes names."""
        if (artboard_id is None) == (component_id is None):
            fail(path, "写 artboardId 或 componentId 其中一个")
        kind, name = ("artboard", artboard_id) if component_id is None else ("component", component_id)
        rows, at = self._listed(kind, name, path)
        return rows[at]

    @staticmethod
    def _node(part, name, path):
        node = find(part["root"], name)
        if node is None:
            fail(path, f"{part['id']} 里没有节点 {name}")
        return node

    def _merged(self, row, fields, kind, path):
        fixed = sorted(set(fields) & set(FIXED[kind]))
        if fixed:
            fail(f"{path}.fields", f"不能改 {', '.join(fixed)}")
        for name, value in fields.items():
            if value is None:
                row.pop(name, None)
            else:
                row[name] = copy.deepcopy(value)

    # ---------------------------------------------------------------- nodes
    def node_set(self, id, fields, path, artboard_id=None, component_id=None):
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        before = node.get("layout")
        self._merged(node, fields, "node", path)
        if node.get("layout") != before:
            unused = {"stack": ("gap", "justify", "align"), None: ()}.get(node.get("layout"), ()) + tuple(
                name for name, layout in (("columns", "grid"), ("wrap", "row")) if node.get("layout") != layout and node["type"] != "text")
            self._dropped(node, [name for name in unused if name not in fields])
        above = parents(part["root"])[id]
        for box in (node, above):
            if box is not None:
                self._settled(box)
        return {"id": id}

    def _dropped(self, node, names: Iterable[str]):
        gone = [name for name in names if node.pop(name, None) is not None]
        if gone:
            self._unused(node, gone)

    def _unused(self, node, names: list[str]):
        self.unused.setdefault(", ".join(names), []).append(node.get("name") or node["id"])

    def _settled(self, box):
        """Children say nothing any more about a layout they are not in."""
        side = {"row": "width", "column": "height"}.get(box.get("layout"))
        for child in children_of(box):
            self._dropped(child, [name for name, fits in (("place", box.get("layout") in ("stack", "grid")), ("share", side and child.get(side) == "fill")) if not fits])
            if box.get("layout") == "grid" and {"dx", "dy"} & set(child.get("place") or ()):
                kept = {way: where for way, where in child.pop("place").items() if way in ("x", "y")}
                if kept:
                    child["place"] = kept
                self._unused(child, ["dx", "dy"])

    def node_add(self, parent, node, path, index=None, artboard_id=None, component_id=None):
        part = self._part(artboard_id, component_id, path)
        box = self._node(part, parent, f"{path}.parent")
        node = copy.deepcopy(node)
        self._put(box, node, index)
        return {"id": node["id"]}

    def _put(self, box, node, index):
        row = box.setdefault("children", [])
        row.insert(len(row) if index is None else index, node)
        self._settled(box)

    def node_remove(self, id, path, artboard_id=None, component_id=None):
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        above = parents(part["root"])[id]
        if above is None:
            fail(f"{path}.id", "根节点不能删除")
        above["children"].remove(node)
        self._forgotten(part, {inner["id"] for inner in walk(node)})
        return {"id": id}

    def _forgotten(self, part, gone: set[str]):
        """Links to what is gone are taken away, never led to something else."""
        def lost(target):
            return target.split("/")[0] in gone

        for node in walk(part["root"]):
            aims = node.get("focus") or {}
            if left := [way for way, target in aims.items() if lost(target)]:
                node["focus"] = {way: target for way, target in aims.items() if way not in left}
                if not node["focus"]:
                    del node["focus"]
                self.notes.append(tr("{node} 的焦点方向 {ways} 指向删掉的控件，已去掉", node=node.get("name") or node["id"], ways=", ".join(left)))
            for look in (node.get("states") or {}).values():
                if "parts" in look:
                    look["parts"] = {name: patch for name, patch in look["parts"].items() if name not in gone}
        if "focus" in part and lost(part["focus"]):
            del part["focus"]
            self.notes.append(tr("开始时的焦点指向删掉的控件，已去掉"))

    def node_move(self, id, parent, path, index=None, artboard_id=None, component_id=None):
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        above = parents(part["root"])[id]
        if above is None:
            fail(f"{path}.id", "根节点不能移动")
        if find(node, parent):
            fail(f"{path}.parent", "节点不能移进自己里面")
        box = self._node(part, parent, f"{path}.parent")
        above["children"].remove(node)
        self._put(box, node, index)
        return {"id": id}

    def node_duplicate(self, id, path, artboard_id=None, component_id=None):
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        above = parents(part["root"])[id]
        if above is None:
            fail(f"{path}.id", "根节点不能复制，请复制画板或组件")
        twin, ids = self._twin(self._with_own_texts(node), {inner["id"] for inner in walk(part["root"])})
        above["children"].insert(above["children"].index(node) + 1, twin)
        return {"id": twin["id"], "ids": ids}

    def _with_own_texts(self, thing):
        """A copy whose texts can be changed without those of the original: under new keys, the same in every language."""
        tables = self.document["texts"].values()
        taken, fresh = {key for table in tables for key in table}, {}

        def change(table, name):
            if table != "texts":
                return name
            if name not in fresh:
                fresh[name] = _free(name, taken)
            return fresh[name]

        twin = mapped(thing, change)
        for table in tables:
            table |= {new: table[old] for old, new in fresh.items() if old in table}
        return twin

    def _twin(self, node, taken):
        """A copy with ids of its own. Names for the code and the chosen one of a group exist only once."""
        twin = copy.deepcopy(node)
        ids = {inner["id"]: _free(inner["id"], taken) for inner in walk(twin)}

        def fresh(target):
            head, slash, rest = target.partition("/")
            return ids.get(head, head) + slash + rest

        for inner in walk(twin):
            inner["id"] = ids[inner["id"]]
            if inner.get("focus"):
                inner["focus"] = {way: fresh(target) for way, target in inner["focus"].items()}
            for look in (inner.get("states") or {}).values():
                if "parts" in look:
                    look["parts"] = {ids[name]: patch for name, patch in look["parts"].items()}
            gone = [name for name in ("code", *(("on",) if "group" in inner else ())) if inner.pop(name, None)]
            if gone:
                self.notes.append(tr("{fields} 只能有一个，副本 {node} 没有带上", fields=", ".join(gone), node=inner.get("name") or inner["id"]))
        return twin, ids

    def node_extract(self, id, component, name, path, artboard_id=None, component_id=None):
        """Links to what is inside, and from there to the outside, lead to the same things afterwards."""
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        above = parents(part["root"])[id]
        if above is None:
            fail(f"{path}.id", "根节点不能做成组件，请选里面的节点")
        inside = {inner["id"] for inner in walk(node)}

        def seen(target):
            """A target from outside of the new component."""
            return target if target == id or target.split("/")[0] not in inside else f"{id}/{target}"

        root = copy.deepcopy(node)
        here = {"id": id, "type": "use", "component": component, **{field: root.pop(field) for field in ("name", "code", "place", "share", "hidden") if field in root}}
        changes: dict[str, dict[str, Any]] = {}
        for inner in walk(root):
            if inner.get("on") and "group" in inner:  # only one of a group is on, so it cannot be so in every instance
                changes.setdefault(inner["id"], {})["on"] = inner.pop("on")
            aims = inner.get("focus") or {}
            if any(target.split("/")[0] not in inside for target in aims.values()):
                changes.setdefault(inner["id"], {})["focus"] = {way: seen(target) for way, target in aims.items()}
                inner["focus"] = {way: target for way, target in aims.items() if target.split("/")[0] in inside}
                if not inner["focus"]:
                    del inner["focus"]
        if changes:
            here["set"] = changes
        above["children"][above["children"].index(node)] = here
        _linked(part, seen, but=here)
        self._parts_lost(part, inside - {id})
        self.document["components"].append({"id": component, "name": name, "root": root})
        return {"id": id}

    def _parts_lost(self, part, gone: set[str]):
        """States of a control reach what is inside of it, but not what is inside of an instance."""
        for node in walk(part["root"]):
            for state, look in (node.get("states") or {}).items():
                if lost := sorted(gone & set(look.get("parts") or ())):
                    look["parts"] = {name: patch for name, patch in look["parts"].items() if name not in gone}
                    self.notes.append(tr("{node} 的状态 {state} 改不到组件里面的 {parts}，这部分变化已去掉", node=node.get("name") or node["id"], state=state, parts=", ".join(lost)))

    def node_detach(self, id, path, artboard_id=None, component_id=None):
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        above = parents(part["root"])[id]
        if node["type"] not in ("use", "repeat"):
            fail(f"{path}.id", f"{id} 不是组件实例")
        if above is None:
            fail(f"{path}.id", "根节点不能拆开")
        nodes = [inner for inner in walk(part["root"]) if inner is not node]
        taken, codes = {inner["id"] for inner in nodes} | {id}, {inner["code"] for inner in nodes if "code" in inner}
        component = next(row for row in self.document["components"] if row["id"] == node["component"])["root"]
        copies = {id: self._fresh_ids(component, taken, id)} if node["type"] == "use" else {f"{id}/{i}": self._fresh_ids(component, taken) for i in range(len(node["items"]))}

        def seen(target):
            for front, ids in copies.items():
                if target == front:
                    return ids[component["id"]]
                if target.startswith(front + "/"):
                    return _aim(target.removeprefix(front + "/"), ids)
            return target

        _linked(part, seen)
        if node["type"] == "use":
            own = {**_own(component, node.get("set") or {}, copies[id]), **{field: node[field] for field in OWN if field in node}}
        else:
            own = {field: value for field, value in node.items() if field not in ("items", "component")} | {
                "type": "box", "children": [_own(component, item, ids) for item, ids in zip(node["items"], copies.values())]}
        above["children"][above["children"].index(node)] = own
        for inner in walk(own):
            if inner.get("code") in codes:
                self.notes.append(tr("代码里的名字 {code} 已经有别的节点在用，拆开后的 {node} 没有带上", code=inner.pop("code"), node=inner.get("name") or inner["id"]))
            elif "code" in inner:
                codes.add(inner["code"])
        return {"id": id}

    @staticmethod
    def _fresh_ids(component, taken: set[str], root: str | None = None) -> dict[str, str]:
        """An id that is free for every node of a component; its root can have one given."""
        ids = {}
        for inner in walk(component):
            ids[inner["id"]] = root if inner is component and root else inner["id"] if inner["id"] not in taken else _free(inner["id"], taken)
            taken.add(ids[inner["id"]])
        return ids

    # ---------------------------------------------------------------- artboards and components
    def artboard_set(self, artboard_id, fields, path):
        rows, at = self._listed("artboard", artboard_id, path)
        self._merged(rows[at], fields, "artboard", path)
        return {"id": artboard_id}

    def component_set(self, component_id, fields, path):
        rows, at = self._listed("component", component_id, path)
        self._merged(rows[at], fields, "component", path)
        return {"id": component_id}

    def artboard_add(self, artboard, path):
        self.document["artboards"].append(copy.deepcopy(artboard))
        return {"id": artboard["id"]}

    def component_add(self, component, path):
        self.document["components"].append(copy.deepcopy(component))
        return {"id": component["id"]}

    def artboard_remove(self, artboard_id, path):
        rows, at = self._listed("artboard", artboard_id, path)
        del rows[at]
        return {"id": artboard_id}

    def component_remove(self, component_id, path):
        rows, at = self._listed("component", component_id, path)
        del rows[at]
        return {"id": component_id}

    def _shifted(self, kind, name, index, path):
        rows, at = self._listed(kind, name, path)
        row = rows.pop(at)
        rows.insert(len(rows) if index is None else index, row)
        return {"id": name}

    def artboard_move(self, artboard_id, path, index=None):
        return self._shifted("artboard", artboard_id, index, path)

    def component_move(self, component_id, path, index=None):
        return self._shifted("component", component_id, index, path)

    def artboard_duplicate(self, artboard_id, path):
        """Ids inside stay as they are: they count within one artboard."""
        rows, at = self._listed("artboard", artboard_id, path)
        twin = self._with_own_texts(rows[at])
        twin["id"] = _free(twin["id"], {row["id"] for row in rows})
        twin["name"] = tr("{name} 副本", name=twin["name"])
        twin["x"] = max(row["x"] + row["width"] for row in rows) + 60
        rows.insert(at + 1, twin)
        return {"id": twin["id"]}

    def component_duplicate(self, component_id, path):
        rows, at = self._listed("component", component_id, path)
        twin = self._with_own_texts(rows[at])
        twin["id"] = _free(twin["id"], {row["id"] for row in rows})
        twin["name"] = tr("{name} 副本", name=twin["name"])
        rows.insert(at + 1, twin)
        return {"id": twin["id"]}

    # ---------------------------------------------------------------- tables
    def _entry(self, table, name, path):
        if name not in self.document[table]:
            fail(f"{path}.name", f"{table} 里没有 {name}；已有 {', '.join(self.document[table]) or '无'}")

    def table_set(self, table, name, value, path):
        self.document[table][name] = copy.deepcopy(value)
        return {"id": name}

    def table_remove(self, table, name, path):
        self._entry(table, name, path)
        del self.document[table][name]
        return {"id": name}

    def table_rename(self, table, name, to, path):
        self._entry(table, name, path)
        if to in self.document[table]:
            fail(f"{path}.to", f"{table} 里已经有 {to}")
        renamed(self.document, table, name, to)
        return {"id": to}

    def texts_set(self, name, value, path):
        table = self.document["texts"].setdefault(name, {})
        for key, text in value.items():
            if text is None:
                table.pop(key, None)
            else:
                table[key] = text
        self._unkeyed({key for key, text in value.items() if text is None})
        return {"id": name}

    def texts_remove(self, name, path):
        self._entry("texts", name, path)
        self._unkeyed(set(self.document["texts"].pop(name)))
        return {"id": name}

    def _unkeyed(self, gone: set[str]):
        """A text whose key is in no language any more has none."""
        gone = gone - {key for table in self.document["texts"].values() for key in table}
        components = {part["id"]: part["root"] for part in self.document["components"]}
        nodes = [node for part in (*self.document["components"], *self.document["artboards"]) for node in walk(part["root"])]
        lost = [(name, change, components[node["component"]]) for node in nodes for table in (node.get("set") or {}, *(node.get("items") or ()))
                for name, change in table.items() if change.get("key") in gone]
        for node in nodes:
            if node.get("key") in gone:
                del node["key"]
        for name, change, component in lost:
            del change["key"]
            if "key" in find(component, name):  # the text is another one than that of the component
                change["key"] = None

    def document_set(self, fields, path):
        extra = sorted(set(fields) - {"name", "gameTag"})
        if extra:
            fail(f"{path}.fields", f"不认识的字段 {', '.join(extra)}；可用 name, gameTag")
        self.document |= fields
        return {}


def _own(component: dict[str, Any], changes: dict[str, Any], ids: dict[str, str]) -> dict[str, Any]:
    """The nodes of an instance with everything it changes, under new ids."""
    root = copy.deepcopy(component)
    _linked({"root": root}, lambda target: _aim(target, ids))
    for inner in walk(root):
        for look in (inner.get("states") or {}).values():
            if "parts" in look:
                look["parts"] = {ids[name]: patch for name, patch in look["parts"].items()}
    for inner in walk(root):
        for field, value in copy.deepcopy(changes.get(inner["id"]) or {}).items():
            if value is None:
                inner.pop(field, None)
            else:
                inner[field] = value
        inner["id"] = ids[inner["id"]]
    return root


def _aim(target: str, ids: dict[str, str]) -> str:
    head, slash, rest = target.partition("/")
    return ids[head] + slash + rest


def _linked(part: dict[str, Any], change: Callable[[str], str], but: dict[str, Any] | None = None) -> None:
    """Gives every focus target written in an artboard or component its new name, except in one node."""
    def aimed(row):
        if isinstance(row.get("focus"), dict):
            row["focus"] = {way: change(target) for way, target in row["focus"].items()}
        for table in (row.get("set") or {}, *(row.get("items") or ())):
            for changes in table.values():
                aimed(changes)

    for node in walk(part["root"]):
        if node is not but:
            aimed(node)
    if "focus" in part:
        part["focus"] = change(part["focus"])


def _base(name: str) -> str:
    return re.sub(r"-\d+$", "", name)[:58]


def _free(name: str, taken: set[str]) -> str:
    """`name` with the next number that is free; it is taken afterwards."""
    base = _base(name)
    n = 2
    while f"{base}-{n}" in taken:
        n += 1
    taken.add(f"{base}-{n}")
    return f"{base}-{n}"


def brought(document: dict[str, Any], other: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """`document` with the artboards of another one to the right of its own, and their ids. What they use comes along; an
    entry whose name already means something else here gets a new name, or the one it got when it was brought before."""
    out, other = copy.deepcopy(document), copy.deepcopy(other)
    renames: dict[tuple[str, str], str] = {}

    def change(table, name):
        return renames.get((table, name), name)

    def clashes(table, here, theirs) -> bool:
        """Names the entries that mean something else here anew. What an entry refers to may have a new name itself."""
        found = [name for name, value in theirs.items() if (table, name) not in renames and name in here and here[name] != mapped(value, change)]
        for name in found:
            value, numbered = mapped(theirs[name], change), re.compile(re.escape(_base(name)) + r"-\d+")
            before = (old for old, entry in here.items() if numbered.fullmatch(old) and entry == ({**value, "id": old} if table == "components" else value))
            renames[table, name] = next(before, None) or _free(name, {*here, *theirs, *(new for (kind, _), new in renames.items() if kind == table)})
        return bool(found)

    keys = {key for table in out["texts"].values() for key in table}
    for key in sorted({key for locale, table in other["texts"].items() for key, text in table.items() if out["texts"].get(locale, {}).get(key, text) != text}):
        renames["texts", key] = _free(key, keys)
    for table in ("colors", "numbers", "fonts", "textStyles"):
        clashes(table, out[table], other[table])
    here, theirs = ({part["id"]: part for part in doc["components"]} for doc in (out, other))
    while clashes("components", here, theirs):  # a component that holds one with a new name is another one too
        pass
    for table in ("colors", "numbers", "fonts", "textStyles"):
        out[table] |= {change(table, name): mapped(value, change) for name, value in other[table].items()}
    for locale, table in other["texts"].items():
        out["texts"].setdefault(locale, {}).update({change("texts", key): text for key, text in table.items()})
    known = {part["id"] for part in out["components"]}
    out["components"] += [part for part in ({**mapped(part, change), "id": change("components", part["id"])} for part in other["components"]) if part["id"] not in known]
    ids, taken = [], {board["id"] for board in out["artboards"]}
    right = max((board["x"] + board["width"] for board in out["artboards"]), default=-60) + 60
    left = min((board["x"] for board in other["artboards"]), default=0)
    for board in mapped(other["artboards"], change):
        if board["id"] in taken:
            board["id"] = _free(board["id"], taken)
        taken.add(board["id"])
        board["x"] += right - left
        out["artboards"].append(board)
        ids.append(board["id"])
    return out, ids
