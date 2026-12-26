"""Assets of Unity as text: objects of its YAML, prefabs with instances of others in them, and which numbers objects have in a file."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xxhash

from ..engine_place import unity_text

HEAD = "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n"
KINDS = {"GameObject": 1, "Transform": 4, "Camera": 20, "Material": 21, "MeshRenderer": 23, "MeshFilter": 33, "AnimationClip": 74, "AudioListener": 81, "AudioSource": 82,
         "Animator": 95, "RenderSettings": 104, "Light": 108, "MonoBehaviour": 114, "LightmapSettings": 157, "SkinnedMeshRenderer": 137, "PlayableDirector": 320,
         "PrefabInstance": 1001, "SceneRoots": 1660057539, "PositionConstraint": 1818360608,
         "PlayerSettings": 129, "GraphicsSettings": 30, "EditorBuildSettings": 1045}
MASK = 2 ** 63 - 1
MAIN = 11400000  # of an asset that is one object of a script
MAIN_SCRIPT = 11500000  # of a script
CLIP, SOUND, SURFACE, PICTURE, CUBE = 7400000, 8300000, 2100000, 2800000, 8900000
INSTANCE = 100100000  # of what an instance is one of


class Flow(str):
    """Text that goes into a file as it is."""


@dataclass(frozen=True)
class Ref:
    """Another object: by its number, and by the identity of its file where that is another one."""

    file: int = 0
    guid: str = ""
    type: int = 3  # 2 for what the editor itself writes: materials, clips, other assets

    def __str__(self) -> str:
        return f"{{fileID: {self.file}, guid: {self.guid}, type: {self.type}}}" if self.guid else f"{{fileID: {self.file}}}"


NONE = Ref()


def number(value: float) -> str:
    value = float(value)
    if value in (float("inf"), float("-inf")):
        return "Infinity" if value > 0 else "-Infinity"
    return f"{value:.9g}" if value else "0"


def xyz(values: Iterable[float], names: str = "xyzw") -> Flow:
    return Flow("{" + ", ".join(f"{name}: {number(value)}" for name, value in zip(names, values)) + "}")


def rgba(values: Iterable[float], alpha: float = 1) -> Flow:
    return xyz([*values, alpha][:4], "rgba")


def _lines(value: Any, indent: str) -> str:
    """What stands behind `key:`."""
    if isinstance(value, bool):
        return f" {int(value)}"
    if isinstance(value, (Flow, Ref)):
        return f" {value}"
    if isinstance(value, (int, np.integer)):
        return f" {int(value)}"
    if isinstance(value, (float, np.floating)):
        return f" {number(value)}"
    if isinstance(value, str):
        return f" {unity_text(value)}" if value else " "
    if isinstance(value, Mapping):
        return "\n" + _fields(value, indent + "  ") if value else " {}"
    if value is None:
        return " "
    rows = []
    for one in value:
        if isinstance(one, Mapping) and one:
            rows.append(f"{indent}- " + _fields(one, indent + "  ").removeprefix(indent + "  "))
        else:
            rows.append(f"{indent}-{_lines(one, indent + '  ')}")
    return "\n" + "\n".join(rows) if rows else " []"


def _fields(fields: Mapping[str, Any], indent: str) -> str:
    return "\n".join(f"{indent}{key}:{_lines(value, indent)}" for key, value in fields.items())


def settings(kind: str, fields: Mapping[str, Any], guid: str) -> bytes:
    """The .meta file beside a file: its identity and how Unity imports it."""
    return f"fileFormatVersion: 2\nguid: {guid}\n{kind}:\n{_fields(fields, '  ')}\n".encode()


def shown_as(materials: Mapping[str, Ref]) -> dict[str, Any]:
    """How the settings of an FBX begin. `materials`: what the names of materials in the file stand for."""
    return {"serializedVersion": 24300, "externalObjects": [{"first": {"type": "UnityEngine:Material", "assembly": "UnityEngine.CoreModule", "name": name}, "second": at} for name, at in materials.items()] or {}}


def native(main: int) -> tuple[str, dict[str, Any]]:
    """Of an asset that Unity writes itself."""
    return "NativeFormatImporter", {"externalObjects": {}, "mainObjectFileID": main, "userData": ""}


def seconds(value: float) -> Flow:
    """A moment, as exactly as the time line keeps it: at the very frame at which something begins it has begun."""
    return Flow(repr(float(value)))


def keys(times: Iterable[float], values: np.ndarray, into: np.ndarray, out: np.ndarray) -> dict[str, Any]:
    """A curve of rows of numbers, with the slopes into and out of every key."""
    wide = values.shape[1]
    said = (lambda row: Flow(number(row[0]))) if wide == 1 else xyz
    third = said([1 / 3] * wide)
    rows = [{"serializedVersion": 3, "time": time, "value": said(value), "inSlope": said(a), "outSlope": said(b), "tangentMode": 0, "weightedMode": 0, "inWeight": third, "outWeight": third}
            for time, value, a, b in zip(times, values, into, out)]
    return {"serializedVersion": 2, "m_Curve": rows, "m_PreInfinity": 2, "m_PostInfinity": 2, "m_RotationOrder": 4}


def straight(times, values) -> dict[str, Any]:
    """A curve of numbers, or of rows of them, that goes evenly from key to key."""
    times, rows = np.asarray(times, float), np.asarray(values, float).reshape(len(times), -1)
    slope = np.diff(rows, axis=0) / np.diff(times)[:, None] if len(times) > 1 else np.zeros_like(rows)
    return keys(times, rows, np.concatenate([slope[:1], slope])[:len(times)], np.concatenate([slope, slope[-1:]])[:len(times)])


class Asset:
    """The objects of one file. `key`s stay the same from one delivery to the next, so that what points at an object in a project
    still finds it."""

    def __init__(self, title: str = "") -> None:
        self.title = title
        self.rows: list[tuple[str, int, Mapping[str, Any], str]] = []

    def id(self, key: str) -> int:
        """Different in files of different titles: Unity numbers what lies in an instance by the instance and the object together, and two
        equal numbers cancel out."""
        return xxhash.xxh64_intdigest(f"{self.title}/{key}".encode()) & MASK or 1

    def put(self, kind: str, at: int, fields: Mapping[str, Any], *, stripped: bool = False) -> int:
        self.rows.append((kind, at, fields, " stripped" if stripped else ""))
        return at

    def add(self, kind: str, key: str, fields: Mapping[str, Any]) -> int:
        return self.put(kind, self.id(key), fields)

    def text(self) -> bytes:
        return (HEAD + "".join(f"--- !u!{KINDS[kind]} &{at}{stripped}\n{kind}:\n{_fields(fields, '  ')}\n" for kind, at, fields, stripped in self.rows)).encode()


def alone(kind: str, at: int, fields: Mapping[str, Any]) -> bytes:
    asset = Asset()
    asset.put(kind, at, {"m_ObjectHideFlags": 0, **fields})
    return asset.text()


def behaviour(script: Ref, fields: Mapping[str, Any], *, name: str = "", hidden: int = 0) -> dict[str, Any]:
    """An object of a script that is not on a GameObject."""
    return {"m_ObjectHideFlags": hidden, "m_GameObject": NONE, "m_Enabled": 1, "m_EditorHideFlags": 0, "m_Script": script, "m_Name": name, "m_EditorClassIdentifier": "", **fields}


def imported(kind: str, path: str = "", *, name: str = "") -> int:
    """The number that Unity gives an object it makes from a model file: a GameObject or component by its path below the root, a mesh
    or a material by its `name`."""
    where = f"//RootNode/root{'/' * bool(path)}{path}"
    text = f"Type:{kind}->{name or (where if kind == 'GameObject' else f'{where}/{kind}')}0"
    return int(np.uint64(xxhash.xxh64_intdigest(text.encode())).astype(np.int64))


@dataclass
class Node:
    """A GameObject that others can lie below: here, or the one that an instance brings."""

    object: int
    transform: int
    children: list[int] = field(default_factory=list)


class Prefab(Asset):
    """GameObjects and instances of other prefabs."""

    def __init__(self, title: str) -> None:
        super().__init__(title)
        self.links: dict[int, str] = {}
        self.brought: set[int] = set()

    def object(self, key: str, name: str, parent: Node | None, components: Iterable[tuple[str, str, Mapping[str, Any]]] = (), *, position=(0, 0, 0), rotation=(0, 0, 0, 1),
               scale=(1, 1, 1), active: bool = True) -> Node:
        """`components`: (key, kind, fields) of each beside its Transform."""
        node = Node(self.id(key), self.id(f"{key}/Transform"))
        rows = [(kind, self.id(f"{key}/{part}"), fields) for part, kind, fields in components]
        self.put("GameObject", node.object, {"m_ObjectHideFlags": 0, "serializedVersion": 6, "m_Component": [{"component": Ref(at)} for at in (node.transform, *(at for _, at, _ in rows))],
                                             "m_Layer": 0, "m_Name": name, "m_TagString": "Untagged", "m_IsActive": active})
        self.put("Transform", node.transform, {"m_ObjectHideFlags": 0, "m_GameObject": Ref(node.object), "serializedVersion": 2, "m_LocalRotation": xyz(rotation),
                                               "m_LocalPosition": xyz(position), "m_LocalScale": xyz(scale), "m_ConstrainProportionsScale": 0, "m_Children": node.children,
                                               "m_Father": Ref(parent.transform if parent else 0)})
        for kind, at, fields in rows:
            self.put(kind, at, {"m_ObjectHideFlags": 0, "m_GameObject": Ref(node.object), **({"m_Enabled": 1} if kind != "PlayableDirector" else {}), **fields})
        if parent:
            parent.children.append(Ref(node.transform))
        return node

    def component(self, key: str, part: str) -> int:
        return self.id(f"{key}/{part}")

    def instance(self, key: str, guid: str, parent: Node | None, *, root: tuple[int, int], whole: int = INSTANCE, changes: Iterable[tuple[int, str, Any]] = (), name: str | None = None, position=None,
                 rotation=None, scale=None) -> "Instance":
        """Another prefab or a model in this one. `root`: the numbers of its GameObject and its Transform in its own file, `whole` that of
        the prefab itself. `changes`: (number of an object there, property, value) of what is different here."""
        made = Instance(self, self.id(key), guid, whole, *root, key)
        rows = [(root[0], "m_Name", name)] if name is not None else []
        for title, values, zero in (("m_LocalPosition", position, (0, 0, 0)), ("m_LocalRotation", rotation, (0, 0, 0, 1)), ("m_LocalScale", scale, None)):
            if values is not None or zero:
                rows += [(root[1], f"{title}.{axis}", float(value)) for axis, value in zip("xyzw", zero if values is None else values)]
        made.changes = [*rows, *changes]
        self.put("PrefabInstance", made.at, made.fields(parent.transform if parent else 0))
        if parent:
            parent.children.append(Ref(made.inner(root[1], "Transform")))
        return made


@dataclass
class Instance:
    file: Prefab
    at: int
    guid: str
    whole: int
    object: int
    transform: int
    key: str
    changes: list[tuple[int, str, Any]] = field(default_factory=list)
    children: list[Mapping[str, Any]] = field(default_factory=list)
    components: list[Mapping[str, Any]] = field(default_factory=list)

    def fields(self, parent: int) -> Mapping[str, Any]:
        return {"m_ObjectHideFlags": 0, "serializedVersion": 2, "m_Modification": {
            "serializedVersion": 3, "m_TransformParent": Ref(parent), "m_Modifications": _Late(lambda: list(map(self._change, self.changes))),
            "m_RemovedComponents": [], "m_RemovedGameObjects": [], "m_AddedGameObjects": self.children, "m_AddedComponents": self.components}, "m_SourcePrefab": Ref(self.whole, self.guid)}

    def _change(self, change: tuple[int, str, Any]) -> Mapping[str, Any]:
        at, what, value = change
        is_ref = isinstance(value, Ref)
        return {"target": Ref(at, self.guid), "propertyPath": what, "value": None if is_ref else value, "objectReference": value if is_ref else NONE}

    def inner(self, at: int, kind: str, script: Ref | None = None) -> int:
        """The number in this file of an object of the instance, so that others can point at it."""
        here = (self.at ^ at) & MASK
        if here not in self.file.brought:
            self.file.brought.add(here)
            self.file.put(kind, here, {"m_CorrespondingSourceObject": Ref(at, self.guid), "m_PrefabInstance": Ref(self.at), "m_PrefabAsset": NONE,
                                       **({"m_GameObject": NONE, "m_Enabled": 1, "m_EditorHideFlags": 0, "m_Script": script, "m_Name": "", "m_EditorClassIdentifier": ""} if script else {})},
                          stripped=True)
        return here

    def holds(self, key: str, name: str, below: tuple[int, int], **place: Any) -> Node:
        """An object of its own below one of the instance, whose GameObject and Transform are `below`."""
        parent = Node(self.inner(below[0], "GameObject"), self.inner(below[1], "Transform"))
        node = self.file.object(key, name, parent, **place)
        self.children.append({"targetCorrespondingSourceObject": Ref(below[1], self.guid), "insertIndex": -1, "addedObject": Ref(node.transform)})
        return node

    def gets(self, part: str, kind: str, fields: Mapping[str, Any]) -> int:
        """A component of its own on the first object of the instance."""
        at = self.file.component(self.key, part)
        self.file.put(kind, at, {"m_ObjectHideFlags": 0, "m_GameObject": Ref(self.inner(self.object, "GameObject")), "m_Enabled": 1, **fields})
        self.components.append({"targetCorrespondingSourceObject": Ref(self.object, self.guid), "insertIndex": -1, "addedObject": Ref(at)})
        return at


class _Late:
    """Rows that are known only when the file is written."""

    def __init__(self, rows) -> None:
        self.rows = rows

    def __iter__(self):
        return iter(self.rows())
