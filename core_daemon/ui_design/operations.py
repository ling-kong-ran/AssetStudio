"""Changes of an interface document, written as a list that is carried out as a whole or not at all."""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable

from ..formats import SpecError, check_fields, fail, fields_in_words, integer, ref
from ..i18n import tr
from . import scope
from .names import mapped, renamed
from .schema import TABLES, problems
from .tree import OWN, children_of, expand, find, parents, walk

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
        add=dict(**_PART, parent=ref("name", "id of a box or control", ""), index=_INDEX, node=ref("object", "a node", "with ids that are not taken there"),
                 source=ref("object", "the interface document the node is from", "when that is another one: what the node uses comes along, under another name where the name means something else here", optional=True)),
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
OUTSIDE = ("name", "code", "place", "share", "hidden")  # what a node that becomes a component leaves to its instance
_HERE = object()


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

    def node_add(self, parent, node, path, index=None, artboard_id=None, component_id=None, source=None):
        if source is not None:
            node = self._from(source, node)
        part = self._part(artboard_id, component_id, path)
        box = self._node(part, parent, f"{path}.parent")
        node = copy.deepcopy(node)
        self._put(box, node, index)
        return {"id": node["id"]}

    def _from(self, source, node):
        """A node of another document as it is written here, where what it uses is put as well."""
        other = {**source, "artboards": [{"id": "", "x": 0, "width": 0, "root": node}]}
        self.document, _ = brought(self.document, scope.trimmed(other, scope.uses(other, [node])))
        return self.document["artboards"].pop()["root"]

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
        before, about = self._all("id"), self._about(component_id)
        above["children"].remove(node)
        gone = {inner["id"] for inner in walk(node)}
        if lost := [name for _, table in about for name in [*table] if name in gone and table.pop(name)]:
            self.notes.append(tr("用到这个组件的地方对 {nodes} 有 {n} 处自己的改动，一起去掉了", nodes=", ".join(dict.fromkeys(lost)), n=len(lost)))
        self._forgotten(before)
        self._unreached(part)
        return {"id": id}

    def _forgotten(self, before):
        """Links to what is gone are taken away, never led to something else."""
        now = self._all("id")

        def lost(target, frame):
            return target in before[frame] and target not in now[frame]

        for row, frame, origin in self._links():
            aims, node = row.get("focus") or {}, origin or row
            if left := [way for way, target in aims.items() if lost(target, frame)]:
                self._aimed(row, {way: target for way, target in aims.items() if way not in left}, origin)
                self.notes.append(tr("{node} 的焦点方向 {ways} 指向删掉的控件，已去掉", node=node.get("name") or node["id"], ways=", ".join(left)))
        for board in self.document["artboards"]:
            if "focus" in board and lost(board["focus"], ("artboards", board["id"])):
                del board["focus"]
                self.notes.append(tr("开始时的焦点指向删掉的控件，已去掉"))

    @staticmethod
    def _aimed(row, aims, origin):
        """`origin`: the node of the component when `row` is what an instance changes on it."""
        row["focus"] = aims or None
        if not aims and "focus" not in (origin or {}):
            del row["focus"]

    # ---------------------------------------------------------------- what instances have different
    def _tables(self, node, frame=None):
        """The differences of an instance and of every instance inside of it, one row for each: its id where it stands, its component,
        the artboard or component whose ids its links are, {id of a node: change}."""
        if node["type"] not in ("use", "repeat"):
            return
        root = next(part["root"] for part in self.document["components"] if part["id"] == node["component"])
        for at, table in [(node["id"], node.get("set"))] if node["type"] == "use" else [(f"{node['id']}/{i}", item) for i, item in enumerate(node.get("items") or ())]:
            if table is None:
                continue
            yield at, node["component"], frame, table
            for name, change in [*table.items()]:
                if origin := find(root, name):  # one that is not there is refused in the end
                    yield from self._tables({**change, "id": name, "type": origin["type"], "component": origin.get("component")}, ("components", node["component"]))

    def _differences(self, node):
        """Everything an instance has different, after the node of the component it is about."""
        for _, component, _, table in self._tables(node):
            root = next(part["root"] for part in self.document["components"] if part["id"] == component)
            yield from ((origin, change) for name, change in table.items() if (origin := find(root, name)))

    def _shared(self, node, below=False):
        """(node of the component, change) for what an instance says of toggles whose group is of the place it stands in: the root of its
        component, and those that it gives a group itself. `below`: it is the root of a component, so what it gives a group is inside of that."""
        root = next(part["root"] for part in self.document["components"] if part["id"] == node["component"])
        for table in [node.get("set") or {}] if node["type"] == "use" else node["items"]:
            for name, change in table.items():
                if name == root["id"] and root["type"] == "use":
                    yield from self._shared({**root, "set": change.get("set")}, below=True)
                elif (name == root["id"] or change.get("group") and not below) and (origin := find(root, name)):
                    yield origin, change

    def _regrouped(self, node, names: dict[str, str]) -> None:
        """Other names for the groups that an instance shares with the place it stands in."""
        root = next(part["root"] for part in self.document["components"] if part["id"] == node["component"])
        for table in [node.setdefault("set", {})] if node["type"] == "use" else node["items"]:
            for change in table.values():
                if change.get("group") in names:
                    change["group"] = names[change["group"]]
            own = {**root, **table.get(root["id"], {})}
            if own["type"] == "use":
                inner = {**own, "set": copy.deepcopy(own.get("set") or {})}
                self._regrouped(inner, names)
                if inner.get("set", {}) != (own.get("set") or {}):
                    table.setdefault(root["id"], {})["set"] = inner["set"]
            elif own.get("group") in names:
                table.setdefault(root["id"], {})["group"] = names[own["group"]]
        if node.get("set") == {}:
            del node["set"]

    def _about(self, component):
        """(id of an instance, what it has different) for every one of a component, wherever it is."""
        nodes = [node for part in (*self.document["components"], *self.document["artboards"]) for node in walk(part["root"])] if component is not None else []
        return [(at, table) for node in nodes for at, of, _, table in self._tables(node) if of == component]

    def _links(self):
        """Everything that can have links, with the artboard or component whose ids they are. For a change of an instance its node comes third."""
        for kind in ("components", "artboards"):
            for part in self.document[kind]:
                for node in walk(part["root"]):
                    yield node, (kind, part["id"]), None
                    for _, component, frame, table in self._tables(node, (kind, part["id"])):
                        root = next(one["root"] for one in self.document["components"] if one["id"] == component)
                        yield from ((change, frame, origin) for name, change in table.items() if (origin := find(root, name)))

    def _all(self, field: str) -> dict[tuple[str, str], list[str | None]]:
        """A field of every node on every artboard and in every component, with the components in their places."""
        return {(kind, part["id"]): [node.get(field) for node in walk(expand(self.document, part["root"]))] for kind in ("components", "artboards") for part in self.document[kind]}

    def _led(self, before):
        """Links lead to the same things as `before` nodes went into a component or came out of one: the tree as a whole is the same."""
        now = {frame: dict(zip(names, there)) for frame, there in self._all("id").items() if (names := before.get(frame))}
        for row, frame, _ in self._links():
            if row.get("focus"):
                row["focus"] = {way: now.get(frame, {}).get(target, target) for way, target in row["focus"].items()}
        for board in self.document["artboards"]:
            if "focus" in board:
                board["focus"] = now["artboards", board["id"]].get(board["focus"], board["focus"])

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
        self._unreached(part)
        return {"id": id}

    def node_duplicate(self, id, path, artboard_id=None, component_id=None):
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        above = parents(part["root"])[id]
        if above is None:
            fail(f"{path}.id", "根节点不能复制，请复制画板或组件")
        copied, keys = self._with_own_texts(node)
        twin, ids = self._twin(copied, {inner["id"] for inner in walk(part["root"])})
        above["children"].insert(above["children"].index(node) + 1, twin)
        return {"id": twin["id"], "ids": ids, "keys": keys}

    def _with_own_texts(self, thing):
        """A copy whose texts can be changed without those of the original, and the new keys they have, the same in every language."""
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
        return twin, fresh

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
            gone += ["code" for _, change in self._differences(inner) if change.get("code") and change.pop("code")]
            if inner["type"] in ("use", "repeat"):
                gone += ["on" for origin, change in self._shared(inner) if {**origin, **change}.get("group") and change.get("on") and change.pop("on")]
            if gone:
                self.notes.append(tr("{fields} 只能有一个，副本 {node} 没有带上", fields=", ".join(dict.fromkeys(gone)), node=inner.get("name") or inner["id"]))
        return twin, ids

    def node_extract(self, id, component, name, path, artboard_id=None, component_id=None):
        """Links to what is inside, and from there to the outside, lead to the same things afterwards. Inside of a component its instances
        keep what they have different."""
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        above = parents(part["root"])[id]
        if above is None:
            fail(f"{path}.id", "根节点不能做成组件，请选里面的节点")
        before, about, groups = self._all("id"), self._about(component_id), self._all("group")
        inside, there = {inner["id"] for inner in walk(node)}, ("artboards", artboard_id) if component_id is None else ("components", component_id)
        others = {group for name, group in zip(before[there], groups[there]) if name.split("/")[0] not in inside}

        def kept(row, origin=None, name="", seen=lambda target: target if target.split("/")[0] in inside else None):
            """Links that can be said in the new place."""
            aims = {way: aim for way, target in (row.get("focus") or {}).items() if (aim := seen(target))}
            if lost := [way for way in row.get("focus") or {} if way not in aims]:
                self._aimed(row, aims, origin)
                if origin:
                    self.notes.append(tr("{node} 的焦点方向 {ways} 通到新组件外面，已去掉", node=origin.get("name") or name, ways=", ".join(lost)))
            elif aims:
                row["focus"] = aims

        def beneath(node):
            """What `node` changes on the instance it is, whose links are now those of the new component."""
            for _, of, frame, table in self._tables(node, _HERE):
                if frame is _HERE:
                    for inner, change in table.items():
                        kept(change, find(next(part["root"] for part in self.document["components"] if part["id"] == of), inner), inner)

        root = copy.deepcopy(node)
        here = {"id": id, "type": "use", "component": component, **{field: root.pop(field) for field in OUTSIDE if field in root}}
        changes: dict[str, dict[str, Any]] = {}
        for inner in walk(root):
            if "group" in inner and (inner is root or inner["group"] in others):
                # The group goes on outside of the component: all instances are in it, and only one toggle of it is on.
                if own := {**({"group": inner["group"]} if inner is not root else {}), **({"on": inner.pop("on")} if inner.get("on") else {})}:
                    changes.setdefault(inner["id"], {}).update(own)
            if any(target.split("/")[0] not in inside for target in (inner.get("focus") or {}).values()):
                changes.setdefault(inner["id"], {})["focus"] = {**inner["focus"]}
                kept(inner)
            beneath(inner)
        if root["type"] == "use" and (chosen := [change for origin, change in self._shared(root, below=True) if {**origin, **change}.get("group") and change.get("on")]):
            changes.setdefault(id, {})["set"] = copy.deepcopy(root["set"])
            for change in chosen:
                del change["on"]
        if changes:
            here["set"] = changes
        for at, table in about:
            moved = {name: table.pop(name) for name in [*table] if name in inside}
            own = {field: moved[id].pop(field) for field in OUTSIDE if field in moved.get(id, {})}
            for name, change in moved.items():
                origin = find(root, name)
                kept(change, origin, name, lambda target: part["root"]["id"] if target == at else target.removeprefix(f"{at}/") if target.startswith(f"{at}/") else None)
                beneath({**change, "id": name, "type": origin["type"], "component": origin.get("component")})
            # Differences of an instance inside are given as a whole.
            if moved := {name: change for name in {**changes, **moved} if (change := {**copy.deepcopy(changes.get(name, {})), **moved.get(name, {})})}:
                own["set"] = moved
            if own:
                table[id] = own
        above["children"][above["children"].index(node)] = here
        self.document["components"].append({"id": component, "name": name, "root": root})
        self._unreached(part)
        self._led(before)
        now = self._all("group")
        names = [{*zip(there, now[frame])} for frame, there in groups.items()]
        if parted := sorted({old for pairs in names for old, _ in pairs if old and sum(old == one for one, _ in pairs) > 1}):
            self.notes.append(tr("新组件里的部件不能和外面的开关同组，{groups} 分成了几组", groups=", ".join(parted)))
        return {"id": id}

    def _unreached(self, part):
        """States of a control reach what is inside of it, but not what was moved out or into an instance."""
        changed = [(change, find(part["root"], name)) for _, table in self._about(part["id"] if part in self.document["components"] else None) for name, change in table.items()]
        for row, node in [*((node, node) for node in walk(part["root"])), *((change, node) for change, node in changed if node)]:
            inside = {inner["id"] for inner in walk(node)} if row.get("states") else ()
            for state, look in list((row.get("states") or {}).items()):
                if lost := [name for name in look.get("parts") or () if name not in inside]:
                    look["parts"] = {name: patch for name, patch in look["parts"].items() if name in inside}
                    if not look["parts"]:
                        del look["parts"]
                    if not look:
                        del row["states"][state]
                    self.notes.append(tr("{node} 的状态 {state} 改不到 {parts} 了，这部分变化已去掉", node=node.get("name") or node["id"], state=state, parts=", ".join(lost)))
            if row is node and row.get("states") == {}:
                del row["states"]

    def node_detach(self, id, path, artboard_id=None, component_id=None):
        part = self._part(artboard_id, component_id, path)
        node = self._node(part, id, f"{path}.id")
        above = parents(part["root"])[id]
        if node["type"] not in ("use", "repeat"):
            fail(f"{path}.id", f"{id} 不是组件实例")
        if above is None:
            fail(f"{path}.id", "根节点不能拆开")
        before, about = self._all("id"), self._about(component_id)
        nodes = [inner for inner in walk(part["root"]) if inner is not node]
        taken, codes = {inner["id"] for inner in nodes} | {id}, {inner["code"] for inner in nodes if "code" in inner}
        component = next(row for row in self.document["components"] if row["id"] == node["component"])["root"]
        copies = {id: self._fresh_ids(component, taken, id)} if node["type"] == "use" else {f"{id}/{i}": self._fresh_ids(component, taken) for i in range(len(node["items"]))}
        # Groups inside of an instance are groups of this place from now on, and stay apart from those that are there.
        groups = sorted({*self._all("group")["artboards" if component_id is None else "components", part["id"]]} - {None})
        held, fresh = {group for group in groups if "/" not in group}, {front: {} for front in copies}
        for front, _, group in (group.rpartition("/") for group in groups):
            if front in copies and group in held:
                fresh[front][group] = _free(group, held)
            elif front in copies:
                held.add(group)

        def nodes(table, front):
            made = _own(component, table, copies[front])
            for origin, inner in [*zip(walk(component), walk(made))][1:] if fresh[front] else ():
                if inner["type"] in ("use", "repeat"):
                    self._regrouped(inner, fresh[front])
                elif "group" not in table.get(origin["id"], {}) and inner.get("group") in fresh[front]:
                    inner["group"] = fresh[front][inner["group"]]
            return made

        def opened(node):
            if node["type"] == "use":
                return {**nodes(node.get("set") or {}, id), **{field: node[field] for field in OWN if field in node}}
            return {field: value for field, value in node.items() if field not in ("items", "component")} | {
                "type": "box", "children": [nodes(item, front) for item, front in zip(node["items"], copies)]}

        own = opened(node)
        for at, table in about:
            if not (change := table.pop(id, None)):
                continue
            other = {field: value for field, value in {**node, **change}.items() if value is not None}
            if len(other.get("items") or ()) != len(node.get("items") or ()):
                fail(f"{path}.id", f"用到这个组件的 {at} 给 {id} 增减了列表项，先在那里改回来再拆开")
            for here, there in zip(walk(own), walk(opened(other))):
                if fields := {field: there.get(field) for field in {**here, **there} if field not in ("id", "children") and here.get(field) != there.get(field)}:
                    if fields.get("focus"):
                        fields["focus"] = {way: at if target == part["root"]["id"] else f"{at}/{target}" for way, target in fields["focus"].items()}
                    table[here["id"]] = fields
        above["children"][above["children"].index(node)] = own
        self._led(before)
        for inner in walk(own):
            if inner.get("code") in codes:
                self.notes.append(tr("代码里的名字 {code} 已经有别的节点在用，拆开后的 {node} 没有带上", code=inner.pop("code"), node=inner.get("name") or inner["id"]))
            elif "code" in inner:
                codes.add(inner["code"])
        return {"id": id, "ids": {f"{front}/{old}": new for front, ids in copies.items() for old, new in ids.items() if new != front}}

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
        twin, keys = self._with_own_texts(rows[at])
        twin["id"] = _free(twin["id"], {row["id"] for row in rows})
        twin["name"] = tr("{name} 副本", name=twin["name"])
        twin["x"] = max(row["x"] + row["width"] for row in rows) + 60
        rows.insert(at + 1, twin)
        return {"id": twin["id"], "keys": keys}

    def component_duplicate(self, component_id, path):
        rows, at = self._listed("component", component_id, path)
        twin, keys = self._with_own_texts(rows[at])
        twin["id"] = _free(twin["id"], {row["id"] for row in rows})
        twin["name"] = tr("{name} 副本", name=twin["name"])
        rows.insert(at + 1, twin)
        return {"id": twin["id"], "keys": keys}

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
        nodes = [node for part in (*self.document["components"], *self.document["artboards"]) for node in walk(part["root"])]
        lost = [(origin, change) for node in nodes for origin, change in self._differences(node) if change.get("key") in gone]
        for node in nodes:
            if node.get("key") in gone:
                del node["key"]
        for origin, change in lost:
            del change["key"]
            if "key" in origin:  # the text is another one than that of the component
                change["key"] = None

    def document_set(self, fields, path):
        extra = sorted(set(fields) - {"name", "gameTag"})
        if extra:
            fail(f"{path}.fields", f"不认识的字段 {', '.join(extra)}；可用 name, gameTag")
        self.document |= fields
        return {}


def _own(component: dict[str, Any], changes: dict[str, Any], ids: dict[str, str]) -> dict[str, Any]:
    """The nodes of an instance with everything it changes, under new ids."""
    root, changes = copy.deepcopy(component), copy.deepcopy(changes)

    def aimed(row):
        if row.get("focus"):
            row["focus"] = {way: ids[head] + slash + rest for way, target in row["focus"].items() for head, slash, rest in [target.partition("/")]}

    for inner in walk(root):
        change = changes.get(inner["id"]) or {}
        inner |= {field: value for field, value in change.items() if field != "focus"}
        aimed(inner)
        for table in (inner.get("set") or {}, *(inner.get("items") or ())):
            for row in table.values():
                aimed(row)
        if "focus" in change:  # written beside the instance: these are not ids of the component
            inner["focus"] = change["focus"]
        for field in [field for field, value in inner.items() if value is None]:
            del inner[field]
        for look in (inner.get("states") or {}).values():
            if "parts" in look:
                look["parts"] = {ids[name]: patch for name, patch in look["parts"].items()}
        inner["id"] = ids[inner["id"]]
    return root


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

    said, brings = ({key: {locale: table[key] for locale, table in doc["texts"].items() if key in table} for table in doc["texts"].values() for key in table} for doc in (out, other))
    keys = {*said, *brings}
    for key in sorted(said.keys() & brings.keys()):
        both = said[key].keys() & brings[key].keys()
        if not both or any(said[key][locale] != brings[key][locale] for locale in both):  # in no language in common: nothing says they mean the same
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
