"""Models for Unity: FBX files made by Blender, whose nodes and bones keep their axes, and their motions as clips of the editor.

Unity counts x the other way: a place (x, y, z) of the scene is (-x, y, z) there, a rotation (x, y, z, w) is (x, -y, -z, w)."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ... import blender
from ...engine_place import bridge_scripts
from ...i18n import tr
from ...motion_edit import _CHANNEL_TYPES, _append_float32_accessor, _load_glb, _read_accessor, _sample_channel
from ...store import Problem, Store
from ...workflow.edits import read_glb_bytes, write_glb_bytes
from .godot_motions import one_name_each
from .places import axes
from ...unity.files import CLIP, KINDS, NONE, alone, keys

TURN = 15.0  # degrees between two keys, at most: Unity goes straight from one rotation to the next and not along the circle
STILL = 1e-6  # a value that changes by less stands still
STEP = float("inf")  # the slope of a value that stays until the next key
REST = {"translation": (0, 0, 0), "rotation": (0, 0, 0, 1), "scale": (1, 1, 1)}


def there(values: np.ndarray, path: str) -> np.ndarray:
    """Places or rotations of the scene as Unity counts them."""
    return values * {"translation": (-1, 1, 1), "rotation": (1, -1, -1, 1), "scale": (1, 1, 1)}[path]


def bone_name(name: str) -> str:
    """As a node is called in Unity, where a slash begins the next one."""
    return name.replace("/", "_")


@dataclass
class Node:
    """A node of a model, or a bone. `path` below the first object of the model in Unity, None where it is not a node there."""

    index: int
    name: str
    parent: int | None
    rest: np.ndarray  # its own matrix
    path: str | None = None
    before: np.ndarray = field(default_factory=lambda: np.eye(4))  # own matrix in the FBX = before @ own matrix in the GLB @ after
    after: np.ndarray = field(default_factory=lambda: np.eye(4))


@dataclass
class Model:
    fbx: bytes
    nodes: list[Node]
    surfaces: dict[int, list[str]]  # by node: the materials of its mesh, by their names in the FBX and in the order that Unity has them in
    materials: dict[str, tuple[int, bool]]  # by such a name: the material of the GLB, and whether the colours of the points count
    draws: dict[int, str]  # by node: the component that draws its mesh
    shapes: dict[int, list[str]]  # by node: the names of the shapes of its mesh

    def within(self, index: int, at: np.ndarray) -> tuple[str, np.ndarray]:
        """A place `at` metres along the axes of a node, however large the node is, in the nearest object of Unity that moves with it."""
        size = np.linalg.norm(self.world(index)[:3, :3], axis=0)
        place, node = np.append(at / size, 1), self.nodes[index]
        while node.path is None or node.before is None:
            place, node = node.rest @ place, self.nodes[node.parent]
        return node.path, there((np.linalg.inv(node.after) @ place)[:3], "translation")

    def world(self, index: int | None) -> np.ndarray:
        return np.eye(4) if index is None else self.world(self.nodes[index].parent) @ self.nodes[index].rest


def _own(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.reshape(np.array(node["matrix"], float), (4, 4)).T
    out = np.eye(4)
    out[:3, :3] = axes(node.get("rotation", REST["rotation"])) * np.array(node.get("scale", REST["scale"]), float)
    out[:3, 3] = node.get("translation", REST["translation"])
    return out


def models(store: Store, raw: dict[str, bytes]) -> dict[str, Model]:
    """The models as FBX files, all of them by one run of Blender. A model that is one file more than once is the same file every time."""
    if not raw:
        return {}
    with tempfile.TemporaryDirectory(prefix="scene_models_", dir=store.stage) as temp:
        home, plain, jobs = Path(temp), {}, []
        for i, (key, glb) in enumerate(raw.items()):
            plain[key], content = _plain(glb)
            (home / f"{i}.glb").write_bytes(content)
            jobs.append({"source": str(home / f"{i}.glb"), "output": str(home / f"{i}.fbx")})
        (home / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
        try:
            blender.run(bridge_scripts() / "blender" / "unity_models.py", [home / "jobs.json", home / "said.json"], cwd=home, what=tr("Blender 资产转换"),
                        writes=[home / "said.json", *(Path(job["output"]) for job in jobs)], reads=[Path(job["source"]) for job in jobs], store=store)
        except blender.BlenderError as exc:
            raise Problem(exc.status, exc.user_message, code=exc.code) from exc
        said = json.loads((home / "said.json").read_text(encoding="utf-8"))
        return {key: _model(key, Path(job["output"]).read_bytes(), plain[key], said[job["output"]]["models"]) for key, job in zip(raw, jobs)}


def _plain(raw: bytes) -> tuple[dict[str, Any], bytes]:
    """What Blender needs of a model: nodes with a name each, meshes, and materials that are nothing but a name."""
    doc = read_glb_bytes(one_name_each(raw, bone_name))
    gltf = doc.gltf
    taken = {bone_name(node["name"]) for node in gltf["nodes"] if node.get("name")}
    for i, node in enumerate(gltf["nodes"]):
        node["name"] = bone_name(node.get("name") or next(one for k in range(len(taken) + 1) if (one := f"Node_{i}" + "_" * k) not in taken))
        for key in ("camera", "extras"):
            node.pop(key, None)
        node.get("extensions", {}).pop("KHR_lights_punctual", None)
    gltf["materials"] = [{"name": f"m{i}"} for i in range(len(gltf.get("materials", [])) + 1)]  # the last one for what has none
    for mesh in gltf.get("meshes", []):
        count, said = len(mesh["primitives"][0].get("targets", ())), mesh.get("extras", {}).get("targetNames", ())
        mesh["extras"] = {"targetNames": said if len({*said}) == count else [f"shape_{i}" for i in range(count)]}
        for part in mesh["primitives"]:
            part.setdefault("material", len(gltf["materials"]) - 1)
            part.pop("extensions", None) if "KHR_draco_mesh_compression" not in part.get("extensions", {}) else None
    for key in ("animations", "textures", "images", "samplers", "cameras"):
        gltf.pop(key, None)
    return gltf, write_glb_bytes(doc)


def _model(ident: str, fbx: bytes, gltf: dict[str, Any], rows: list[dict[str, Any]]) -> Model:
    parents = {child: i for i, node in enumerate(gltf["nodes"]) for child in node.get("children", ())}
    nodes = [Node(i, node["name"], parents.get(i), _own(node)) for i, node in enumerate(gltf["nodes"])]
    by_id, known = {row["id"]: row for row in rows}, {node.name: node for node in nodes}

    def world(node: Node | None) -> np.ndarray:
        return np.eye(4) if node is None else world(nodes[node.parent] if node.parent is not None else None) @ node.rest

    def way(row: dict[str, Any] | None) -> list[dict[str, Any]]:
        return [*way(by_id.get(row["parent"])), row] if row else []

    surfaces: dict[int, list[str]] = {}
    materials: dict[str, tuple[int, bool]] = {}
    for row in rows:
        node = known.get(row["name"])
        if node is None:
            continue  # the armature that Blender adds where the bones have no node above them
        chain = way(row)
        above = np.linalg.multi_dot([np.eye(4), np.eye(4), *(np.array(one["matrix"]) for one in chain[:-1])])
        parent, moves_with = nodes[node.parent] if node.parent is not None else None, next((known[one["name"]] for one in reversed(chain[:-1]) if one["name"] in known), None)
        node.path = "/".join(one["name"] for one in chain)
        node.before = np.linalg.inv(above) @ world(parent)
        node.after = np.linalg.inv(world(node)) @ above @ np.array(row["matrix"])
        if moves_with is not parent:
            if "skin" not in gltf["nodes"][node.index]:
                raise ValueError(f"{node.name} lies below {moves_with and moves_with.name} in the FBX")
            node.after = node.before = None  # drawn where its bones are, wherever it is itself
        if row["materials"]:
            surfaces[node.index] = row["materials"]
            colored = {part["material"] for part in gltf["meshes"][gltf["nodes"][node.index]["mesh"]]["primitives"] if "COLOR_0" in part["attributes"]}
            for name in row["materials"]:
                index = int(name[1:].partition(".")[0])  # Blender makes a second one of a material that is used with and without colours
                materials[name] = index, index in colored or materials.get(name, (0, False))[1]
    if gone := [nodes[i].name for i in _shown(gltf) if nodes[i].path is None]:
        raise Problem(500, tr("把模型 {id} 转换成 FBX 时丢了这些部件：{names}。没有导出。", id=ident, names="、".join(gone[:8])), code="SCENE_MODEL_PARTS")
    meshes = {i: gltf["meshes"][nodes_["mesh"]] for i, nodes_ in enumerate(gltf["nodes"]) if "mesh" in nodes_ and nodes[i].path is not None}
    shapes = {i: mesh["extras"]["targetNames"] for i, mesh in meshes.items()}
    draws = {i: "SkinnedMeshRenderer" if "skin" in gltf["nodes"][i] or shapes[i] else "MeshRenderer" for i in meshes}
    # The points of a mesh are written in the axes of its node, so these have to be the same ones.
    if moved := [nodes[i].name for i in meshes if "skin" not in gltf["nodes"][i] and np.abs(nodes[i].after - np.eye(4)).max() > 1e-3]:
        raise Problem(500, tr("把模型 {id} 转换成 FBX 后，这些部件不在原来的位置：{names}。没有导出。", id=ident, names="、".join(moved[:8])), code="SCENE_MODEL_PARTS")
    return Model(fbx, nodes, surfaces, materials, draws, shapes)


def _shown(gltf: dict[str, Any]) -> list[int]:
    todo, found = [*gltf.get("scenes", [{}])[gltf.get("scene", 0)].get("nodes", [])], []
    while todo:
        found.append(node := todo.pop())
        todo += gltf["nodes"][node].get("children", [])
    return found


# ------------------------------------------------------------------------------------------------------------- motions
def turned(matrix: np.ndarray) -> np.ndarray:
    """The rotation of a matrix as (x, y, z, w)."""
    m = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
    q = np.array([1 + m[0, 0] - m[1, 1] - m[2, 2], 1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2], 1 + m[0, 0] + m[1, 1] + m[2, 2]])
    signs = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], 1])
    return (np.sqrt(np.maximum(q, 0)) / 2 * np.where(signs < 0, -1, 1)) if q[3] > 1e-4 else _half_turn(m, int(np.argmax(q[:3])))


def _half_turn(m: np.ndarray, i: int) -> np.ndarray:
    out, (j, k) = np.zeros(4), ((i + 1) % 3, (i + 2) % 3)
    out[i] = math.sqrt(max(0.0, 1 + m[i, i] - m[j, j] - m[k, k])) / 2
    out[j], out[k], out[3] = (m[j, i] + m[i, j]) / (4 * out[i]), (m[k, i] + m[i, k]) / (4 * out[i]), (m[k, j] - m[j, k]) / (4 * out[i])
    return out


def _times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotations one after the other, for rows of them; it is linear in each, so slopes go through it as well."""
    (ax, ay, az, aw), (bx, by, bz, bw) = np.moveaxis(np.atleast_2d(a), -1, 0), np.moveaxis(np.atleast_2d(b), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def placed(node: Node, path: str, values: np.ndarray, *, slopes: bool = False) -> np.ndarray:
    """Rows of a track of a node in the GLB as the same node has them in Unity."""
    if path == "translation":
        out = values @ node.before[:3, :3].T + (0 if slopes else node.before[:3, 3])
        if not slopes and np.abs(node.after[:3, 3]).max() > 1e-4:
            raise ValueError(f"{node.name} is shifted in the FBX")
    elif path == "rotation":
        out = _times(_times(turned(node.before), values), turned(node.after))
    else:
        out = values @ np.abs(node.after[:3, :3] / np.linalg.norm(node.after[:3, :3], axis=0)) * np.linalg.norm(node.after[:3, :3], axis=0)
    return there(out, path)


def pose(node: Node, own: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Where a node is in Unity as the FBX has it, or with another matrix of its own in the GLB."""
    matrix = node.before @ (node.rest if own is None else own) @ node.after
    return {"translation": there(matrix[:3, 3], "translation"), "rotation": there(turned(matrix), "rotation"), "scale": np.linalg.norm(matrix[:3, :3], axis=0)}


@dataclass
class Track:
    """The keys of one value: seconds, rows, and the slopes into and out of every key."""

    node: int
    path: str
    times: np.ndarray
    values: np.ndarray
    into: np.ndarray
    out: np.ndarray


def tracks(raw: bytes, model: Model) -> list[list[Track]]:
    """Every clip of a model. `raw`: the GLB with its clips."""
    source = _load_glb(raw)
    return [[track for channel in clip["channels"] if (track := _track(source, model, clip["samplers"][channel["sampler"]], channel["target"]))] for clip in source.gltf.get("animations", [])]


def _track(source, model: Model, sampler: dict[str, Any], target: dict[str, Any]) -> Track | None:
    path = target["path"]
    node = model.nodes[target["node"]] if "node" in target else None
    if path not in _CHANNEL_TYPES or node is None or node.path is None or (node.before is None and path != "weights"):
        return None
    times = np.ravel(_read_accessor(source, sampler["input"], "SCALAR")).astype(float)
    said = np.asarray(_read_accessor(source, sampler["output"], _CHANNEL_TYPES[path]), float)
    mode = sampler.get("interpolation", "LINEAR")
    said = said.reshape(len(times), 3 if mode == "CUBICSPLINE" else 1, -1)
    if mode == "CUBICSPLINE":
        into, values, out = said[:, 0], said[:, 1], said[:, 2]
    else:
        if path == "rotation" and mode == "LINEAR":
            times, rows = finer(source, sampler, times, said[:, 0])
        else:
            rows = said[:, 0]
        values = one_way(rows) if path == "rotation" else rows
        into = out = np.zeros_like(values)
    if path != "weights":
        values, into, out = placed(node, path, values), placed(node, path, into, slopes=True), placed(node, path, out, slopes=True)
    else:
        values, into, out = values * 100, into * 100, out * 100
    if mode != "CUBICSPLINE" and len(times) > 1:
        slope = np.full_like(values[1:], STEP) if mode == "STEP" else np.diff(values, axis=0) / np.maximum(np.diff(times), 1e-9)[:, None]
        into, out = np.concatenate([slope[:1], slope]), np.concatenate([slope, slope[-1:]])
    return Track(node.index, path, times, values, into, out)


def one_way(rows: np.ndarray) -> np.ndarray:
    """A rotation and its negative are the same: every row the one that is nearer to the last."""
    turns = np.where((rows[1:] * rows[:-1]).sum(1) < 0, -1.0, 1.0)
    return rows * np.concatenate([[1.0], np.cumprod(turns)])[:, None]


def straight_keys(doc, clip: dict[str, Any], path: str, times: np.ndarray, rows: np.ndarray) -> int:
    """The number of a new sampler of a clip that goes straight from key to key."""
    clock = _append_float32_accessor(doc, times, "SCALAR")
    doc.gltf["accessors"][clock] |= {"min": [float(times[0])], "max": [float(times[-1])]}
    clip["samplers"].append({"input": clock, "output": _append_float32_accessor(doc, rows, _CHANNEL_TYPES[path]), "interpolation": "LINEAR"})
    return len(clip["samplers"]) - 1


def finer(source, sampler: dict[str, Any], times: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seconds and rotations of a motion with keys no more than TURN apart; `times` itself where they are that already."""
    unit = rows / np.linalg.norm(rows, axis=1)[:, None]
    far = np.degrees(2 * np.arccos(np.clip(np.abs((unit[1:] * unit[:-1]).sum(1)), 0, 1)))
    if not (far > TURN).any():
        return times, rows
    more = np.concatenate([[times[0]], *(np.linspace(a, b, max(1, math.ceil(angle / TURN)) + 1)[1:] for a, b, angle in zip(times, times[1:], far))])
    return more, np.asarray(_sample_channel(source, sampler, "rotation", more), float)


def clip(name: str, model: Model, rows: list[Track], seconds: float, loop: bool, fps: float) -> bytes:
    """A motion as an asset."""
    turns, moves, sizes, floats = [], [], [], []
    for track in rows:
        path = model.nodes[track.node].path
        if track.path == "weights":
            floats += [curve(path, model.draws[track.node], f"blendShape.{shape}", keys(*_keys(track, seconds, i))) for i, shape in enumerate(model.shapes[track.node])]
        else:
            {"translation": moves, "rotation": turns, "scale": sizes}[track.path].append({"curve": keys(*_keys(track, seconds)), "path": path})
    return animation(name, seconds, loop, fps, turns=turns, moves=moves, sizes=sizes, floats=floats)


def _keys(track: Track, seconds: float, one: int | None = None) -> tuple[np.ndarray, ...]:
    values, into, out = ((rows if one is None else rows[:, one:one + 1]) for rows in (track.values, track.into, track.out))
    if len(values) == 1 or np.abs(values - values[0]).max() < STILL and not (np.isfinite(into).all() and max(np.abs(into).max(), np.abs(out).max()) > STILL):
        zero = np.zeros((2, values.shape[1]))
        return np.array([0, max(seconds, 1e-3)]), np.repeat(values[:1], 2, 0), zero, zero
    if track.times[0] <= 0:
        return track.times, values, into, out
    still = np.zeros_like(values[:1])  # every clip begins at 0, or Unity counts it from its first key
    return np.r_[0, track.times], np.r_[values[:1], values], np.r_[still, still, into[1:]], np.r_[still, out]


def curve(path: str, kind: str, attribute: str, made: dict[str, Any]) -> dict[str, Any]:
    """A curve of one value of a component."""
    return {"serializedVersion": 2, "curve": made, "attribute": attribute, "path": path, "classID": KINDS[kind], "script": NONE, "flags": 0}


def animation(name: str, seconds: float, loop: bool, fps: float, *, turns=(), moves=(), sizes=(), floats=()) -> bytes:
    return alone("AnimationClip", CLIP, {
        "m_Name": name, "serializedVersion": 7, "m_Legacy": 0, "m_Compressed": 0, "m_UseHighQualityCurve": 1, "m_RotationCurves": turns, "m_CompressedRotationCurves": [], "m_EulerCurves": [],
        "m_PositionCurves": moves, "m_ScaleCurves": sizes, "m_FloatCurves": floats, "m_PPtrCurves": [], "m_SampleRate": fps, "m_WrapMode": 0,
        "m_AnimationClipSettings": {"serializedVersion": 2, "m_StartTime": 0, "m_StopTime": seconds, "m_OrientationOffsetY": 0, "m_Level": 0, "m_CycleOffset": 0, "m_HasAdditiveReferencePose": 0,
                                    "m_LoopTime": loop, "m_LoopBlend": 0, "m_KeepOriginalOrientation": 0, "m_KeepOriginalPositionY": 1, "m_KeepOriginalPositionXZ": 0, "m_HeightFromFeet": 0, "m_Mirror": 0},
        "m_EditorCurves": [], "m_EulerEditorCurves": [], "m_HasGenericRootTransform": 0, "m_HasMotionFloatCurves": 0, "m_Events": []})
