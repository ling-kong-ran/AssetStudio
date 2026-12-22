"""Automatic rigging: give a static humanoid model a skeleton and skin weights.

Two steps, so that nothing is guessed behind the user's back. `propose` reads joint positions from the shape
(core_daemon/auto_rig_shape.py) and says how each was found; `bind` builds the skeleton from the positions it is given.
Bone names are those of the skeleton standard the caller chose, so retargeting and the engines know every bone.

Weights fall with the distance to each bone *through the body* (geodesic voxel binding): a hand hanging next to the
thigh is far from the leg, and models made of many open pieces work, where a heat solver needs one closed surface.

Runs locally without Blender. Fingers, faces, clothes and four-legged bodies are not covered.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra

from . import auto_rig_shape as shape
from . import motion_edit
from .i18n import tr
from .store import Problem, Store

# Every joint a body can get, with the one it hangs from. A standard without a joint leaves it out.
PARENTS: dict[str, str | None] = {
    "hips": None, "spine": "hips", "chest": "spine", "upper_chest": "chest", "neck": "upper_chest", "head": "neck",
    **{f"{side}_{name}": (f"{side}_{parent}" if parent in ("shoulder", "upper_arm", "lower_arm", "upper_leg", "lower_leg", "foot")
                          else parent)
       for side in ("left", "right")
       for name, parent in (("shoulder", "upper_chest"), ("upper_arm", "shoulder"), ("lower_arm", "upper_arm"),
                            ("hand", "lower_arm"), ("upper_leg", "hips"), ("lower_leg", "upper_leg"),
                            ("foot", "lower_leg"), ("toes", "foot"))},
}
FRONTS: dict[str, float] = {"+Z": 0.0, "+X": -90.0, "-Z": 180.0, "-X": 90.0}
MAX_INFLUENCES = 4
# Weights fall with this power of the distance: high enough that the middle of a limb follows one bone.
_FALLOFF = 5.0
# Passes over the surface, and how many voxels long an edge still carries much of a pass.
_SMOOTHING, _REACH = 12, 3.0


def bones(standard: str) -> list[tuple[str, str | None]]:
    """The joints a skeleton of this standard gets, parents first, each with its parent."""
    names = _standard(standard)
    kept = [slot for slot in PARENTS if slot in names]
    out = []
    for slot in kept:
        parent = PARENTS[slot]
        while parent is not None and parent not in names:
            parent = PARENTS[parent]
        out.append((slot, parent))
    return out


def _standard(standard: str) -> dict[str, str]:
    names = motion_edit.SKELETON_STANDARD_MAPS.get(standard)
    if names is None:
        allowed = sorted(motion_edit.KNOWN_SKELETON_STANDARDS)
        raise Problem(422, tr("未知的骨架标准 {standard}，可选值：{allowed}", standard=standard, allowed=", ".join(allowed)),
                      code="INVALID_SKELETON_STANDARD", extra={"skeletonStandard": standard, "allowed": allowed})
    return names


def _turn(front: str) -> np.ndarray:
    """The rotation that makes a model with this front face +Z."""
    if front not in FRONTS:
        raise Problem(422, tr("未知的正面方向 {front}，可选值：{allowed}", front=front, allowed=", ".join(FRONTS)),
                      code="RIG_FRONT_INVALID", extra={"allowed": list(FRONTS)})
    angle = np.radians(FRONTS[front])
    c, s = np.round(np.cos(angle)), np.round(np.sin(angle))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# ---------------------------------------------------------------------------
# Reading the model
# ---------------------------------------------------------------------------


def _read(doc: motion_edit._GLBDocument, index: int) -> np.ndarray:
    """The values of an accessor, also when only some differ from zero and are stored (sparse), as in most morph targets."""
    accessor = doc.gltf["accessors"][index]
    sparse = accessor.get("sparse")
    if sparse is None and "bufferView" in accessor:
        return motion_edit._read_accessor(doc, index)

    def part(entry: dict) -> np.ndarray:
        return motion_edit._read_accessor(replace(doc, gltf={**doc.gltf, "accessors": [entry]}), 0)

    kind = {k: v for k, v in accessor.items() if k in ("componentType", "type", "normalized")}
    if "bufferView" in accessor:
        out = part({k: v for k, v in accessor.items() if k != "sparse"})
    else:
        width = motion_edit._TYPE_COUNTS[accessor["type"]]
        out = np.zeros((accessor["count"], width) if width > 1 else accessor["count"])
    if sparse is not None:
        places = part({"type": "SCALAR", "count": sparse["count"], **sparse["indices"]}).astype(np.int64)
        out[places] = part({**kind, "count": sparse["count"], **sparse["values"]})
    return out


def _is_collider(gltf: dict, node: dict) -> bool:
    owners = (node, gltf["meshes"][node["mesh"]])
    return any((owner.get("extras") or {}).get("assetstudio_collider") is True for owner in owners)


def _static_model(source: Path | bytes) -> tuple[motion_edit._GLBDocument, list[int], list[np.ndarray]]:
    """The document, its nodes with a visible mesh, and the world matrix of every node. Refuses what moves already."""
    doc = motion_edit._load_glb(source)
    gltf = doc.gltf
    nodes = gltf.get("nodes") or []
    if gltf.get("skins"):
        raise Problem(409, tr("模型已经有骨架，不需要自动绑骨。骨骼对不上时请在动作工坊设置骨骼映射。"), code="RIG_EXISTS")
    if gltf.get("animations"):
        raise Problem(409, tr("模型带有部件动画，自动绑骨会让它失效。请先导出不含动画的静态模型。"), code="RIG_ANIMATED")
    if "MSFT_lod" in (gltf.get("extensionsUsed") or []):
        raise Problem(422, tr("模型用 MSFT_lod 扩展保存多级细节，自动绑骨不支持。请使用只含最高精度的模型。"), code="RIG_LOD_UNSUPPORTED")
    visible = _in_scene(gltf)
    chosen = [i for i, node in enumerate(nodes)
              if i in visible and node.get("mesh") is not None and not _is_collider(gltf, node)]
    if not chosen:
        raise Problem(422, tr("模型里没有可以绑骨的网格"), code="RIG_NO_BODY")
    return doc, chosen, motion_edit._build_hierarchy(nodes)[4]


def _in_scene(gltf: dict) -> set[int]:
    nodes = gltf["nodes"]
    scenes = gltf.get("scenes") or []
    todo = list(scenes[gltf.get("scene", 0)].get("nodes") or []) if scenes else list(range(len(nodes)))
    seen: set[int] = set()
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(nodes[i].get("children") or [])
    return seen


def _triangles(doc: motion_edit._GLBDocument, prim: dict, count: int) -> np.ndarray:
    mode = prim.get("mode", 4)
    if mode not in (4, 5, 6):
        return np.zeros((0, 3), dtype=np.int64)
    index = _read(doc, prim["indices"]).astype(np.int64) if "indices" in prim else np.arange(count)
    if mode == 4:
        return index[: len(index) // 3 * 3].reshape(-1, 3)
    if mode == 5:
        return np.stack([index[:-2], index[1:-1], index[2:]], axis=1)
    return np.stack([np.full(len(index) - 2, index[0]), index[1:-1], index[2:]], axis=1)


def _surface(doc: motion_edit._GLBDocument, chosen: list[int], worlds: list[np.ndarray], turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All visible triangles of the scene, turned to face +Z, in the order of the nodes and their primitives."""
    vertices, faces, total = [], [], 0
    for i in chosen:
        world = worlds[i]
        for prim in doc.gltf["meshes"][doc.gltf["nodes"][i]["mesh"]]["primitives"]:
            points = _read(doc, prim["attributes"]["POSITION"])
            tris = _triangles(doc, prim, len(points))
            vertices.append((points @ world[:3, :3].T + world[:3, 3]) @ turn.T)
            faces.append(tris + total)
            total += len(points)
    if not sum(map(len, faces)):
        raise Problem(422, tr("模型里没有可以绑骨的网格"), code="RIG_NO_BODY")
    return np.concatenate(vertices), np.concatenate(faces)


def _opened(source: Path | bytes, turn: np.ndarray):
    try:
        doc, chosen, worlds = _static_model(source)
        return doc, chosen, worlds, *_surface(doc, chosen, worlds, turn)
    except (ValueError, KeyError, IndexError) as exc:
        # Compressed geometry, outside files, broken references.
        raise Problem(422, tr("无法读取模型的几何数据：{reason}", reason=str(exc)[:200]), code="RIG_MODEL_UNREADABLE") from exc


def propose(source: Path | bytes, *, front: str) -> dict[str, Any]:
    """Joint positions read from the shape, in the coordinates of the model. Changes nothing."""
    turn = _turn(front)
    doc, chosen, worlds, vertices, faces = _opened(source, turn)
    found = shape.find_joints(shape.solidify(vertices, faces))
    return {
        "front": front,
        "joints": {slot: [round(float(v), 5) for v in p @ turn] for slot, p in found["joints"].items()},
        "sources": found["sources"],
        "warnings": found["warnings"],
        "height": round(found["height"], 5),
    }


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


def _segments(solid: shape.Solid, joints: Mapping[str, np.ndarray], skeleton: list[tuple[str, str | None]]) -> list[np.ndarray]:
    """What each bone runs along: to its children, or on in its own direction at the end of a chain."""
    top = float(solid.points[:, 1].max())
    height = top - float(solid.points[:, 1].min())
    children: dict[str, list[str]] = {slot: [] for slot, _ in skeleton}
    for slot, parent in skeleton:
        if parent is not None:
            children[parent].append(slot)
    parents = dict(skeleton)
    out = []
    for slot, _ in skeleton:
        start = joints[slot]
        ends = [joints[c] for c in children[slot]]
        if not ends:
            back = joints[parents[slot]]
            if slot == "head":
                # Up through the skull, and forward so that the chin turns with the head and not with the neck.
                ends = [np.array([start[0], start[1] + 0.8 * max(top - start[1], 0.0), start[2]]),
                        start + np.array([0.0, 0.0, 0.8 * solid.reach(start, 2)])]
            elif slot.endswith("_toes"):
                ends = [start + np.array([0.0, 0.0, 0.03 * height])]
            elif slot.endswith("_foot"):
                ends = [start + np.array([0.0, -0.02 * height, 0.08 * height])]
            else:
                ends = [start + 0.5 * (start - back)]
        out.append(np.stack([np.stack([start, end]) for end in ends]))
    return out


def _bone_distances(solid: shape.Solid, segments: list[np.ndarray]) -> np.ndarray:
    """Distance from every bone to every voxel, walking only through the body."""
    out = np.empty((len(segments), len(solid.points)))
    for k, lines in enumerate(segments):
        samples = np.concatenate([a + np.linspace(0, 1, max(int(np.linalg.norm(b - a) / solid.pitch * 2), 2))[:, None] * (b - a)
                                  for a, b in lines])
        inside = np.unique(solid.nearest(samples))
        out[k] = dijkstra(solid.graph, directed=False, indices=inside, min_only=True)
    return out


def _smooth(weights: np.ndarray, points: np.ndarray, faces: np.ndarray, pitch: float) -> np.ndarray:
    """Even out the steps of the voxels along the surface. Long edges carry little, so coarse meshes keep their bends."""
    if not len(faces):
        return weights
    pairs = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    length = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    pull = np.exp(-((length / (_REACH * pitch)) ** 2))
    n = len(points)
    graph = coo_matrix((np.tile(pull, 2), (np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]]))),
                       shape=(n, n)).tocsr()
    total = np.asarray(graph.sum(axis=1)).ravel()
    step = diags(1.0 / (1.0 + total)) @ (graph + diags(np.ones(n)))
    for _ in range(_SMOOTHING):
        weights = step @ weights
    return weights


def skin_weights(solid: shape.Solid, segments: list[np.ndarray], points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Weights (points x bones, rows sum to 1, at most four per row) of surface points on the bones."""
    # Points that share a place get the same weights, or the surface would open along its texture seams.
    _, first, same = np.unique(np.round(points / (1e-3 * solid.pitch)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    same = same.reshape(-1)
    places = points[first]
    far, near = solid.tree.query(places, k=8, distance_upper_bound=1.8 * solid.pitch)
    closest = solid.nearest(places)
    share = np.where(np.isfinite(far), np.maximum(1.8 * solid.pitch - far, 0.0), 0.0)
    lonely = share.sum(axis=1) <= 0
    near[lonely, 0], share[lonely, 0] = closest[lonely], 1.0
    near = np.where(share > 0, near, closest[:, None])
    share /= share.sum(axis=1, keepdims=True)
    distances = _bone_distances(solid, segments)
    reach = np.stack([(d[near] * share).sum(axis=1) for d in distances], axis=1)
    weights = (reach + 0.5 * solid.pitch) ** -_FALLOFF
    weights /= weights.sum(axis=1, keepdims=True)
    weights = _smooth(weights, places, same[faces], solid.pitch)
    if weights.shape[1] > MAX_INFLUENCES:
        # Less the fifth largest, not cut off below it: a bone that drops out must fade first, or the skin creases there.
        fifth = np.partition(weights, -MAX_INFLUENCES - 1, axis=1)[:, -MAX_INFLUENCES - 1][:, None]
        weights = np.maximum(weights - fifth, 0.0)
    return (weights / weights.sum(axis=1, keepdims=True))[same]


# ---------------------------------------------------------------------------
# Writing the skinned model
# ---------------------------------------------------------------------------


def _checked_joints(joints: Any, skeleton: list[tuple[str, str | None]], turn: np.ndarray, vertices: np.ndarray) -> dict[str, np.ndarray]:
    """The given positions, turned to face +Z. Every joint of the skeleton must be there and make sense."""
    wanted = [slot for slot, _ in skeleton]
    if not isinstance(joints, Mapping):
        raise Problem(422, tr("joints 必须是关节名到 [x, y, z] 的对应表"), code="RIG_JOINTS_INVALID")
    unknown = sorted(set(map(str, joints)) - set(PARENTS))
    if unknown:
        raise Problem(422, tr("未知的关节 {names}，可选值：{allowed}", names=", ".join(unknown), allowed=", ".join(PARENTS)),
                      code="RIG_JOINTS_INVALID", extra={"unknown": unknown, "allowed": list(PARENTS)})
    missing = [slot for slot in wanted if slot not in joints]
    if missing:
        raise Problem(422, tr("缺少关节位置：{names}。请先识别关节，再补齐这些位置。", names=", ".join(missing)),
                      code="RIG_JOINTS_MISSING", extra={"missing": missing})
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    size = float((high - low).max())
    out = {}
    for slot in wanted:
        try:
            point = np.asarray(joints[slot], dtype=float)
        except (TypeError, ValueError):
            point = np.zeros(0)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise Problem(422, tr("关节 {name} 的位置必须是三个数字", name=slot), code="RIG_JOINTS_INVALID", extra={"joint": slot})
        point = turn @ point
        if (point < low - 0.05 * size).any() or (point > high + 0.05 * size).any():
            raise Problem(422, tr("关节 {name} 在模型外面", name=slot), code="RIG_JOINTS_INVALID", extra={"joint": slot})
        out[slot] = point
    for slot, parent in skeleton:
        if parent is not None and np.linalg.norm(out[slot] - out[parent]) < 1e-4 * size:
            raise Problem(422, tr("关节 {name} 与 {parent} 重合", name=slot, parent=parent), code="RIG_JOINTS_INVALID", extra={"joint": slot})
    for name in ("upper_arm", "upper_leg"):
        if out[f"left_{name}"][0] <= out[f"right_{name}"][0]:
            raise Problem(422, tr("左右关节放反了，或者正面方向选错了：角色的左手应在它自己的左边。"), code="RIG_SIDES_SWAPPED")
    return out


def _append(doc: motion_edit._GLBDocument, data: np.ndarray, kind: str) -> int:
    """A vertex attribute: joints as bytes, everything else as floats."""
    if data.dtype != np.uint8:
        accessor = motion_edit._append_float32_accessor(doc, data, kind)
    else:
        motion_edit._ensure_bin_buffer(doc)
        doc.bin_data.extend(b"\x00" * (-len(doc.bin_data) % 4))
        offset, raw = len(doc.bin_data), data.tobytes()
        doc.bin_data.extend(raw)
        doc.gltf["buffers"][0]["byteLength"] = len(doc.bin_data)
        views = doc.gltf.setdefault("bufferViews", [])
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw)})
        doc.gltf["accessors"].append({"bufferView": len(views) - 1, "componentType": 5121, "count": len(data), "type": kind})
        accessor = len(doc.gltf["accessors"]) - 1
    doc.gltf["bufferViews"][doc.gltf["accessors"][accessor]["bufferView"]]["target"] = 34962
    return accessor


def _baked(doc: motion_edit._GLBDocument, prim: dict, matrix: np.ndarray) -> dict:
    """The primitive with its node's transform applied: engines disagree on what a transformed skinned mesh means."""
    # Weights without a skin are left over from an export; the second set of four would join the new ones.
    out = {**prim, "attributes": {k: v for k, v in prim["attributes"].items() if not k.startswith(("JOINTS_", "WEIGHTS_"))}}
    if np.allclose(matrix, np.eye(4), atol=1e-9):
        return out
    linear = matrix[:3, :3]
    if abs(np.linalg.det(linear)) < 1e-18:
        raise Problem(422, tr("模型里有被压成零厚度的部件，无法绑骨"), code="RIG_NO_BODY")
    normal = np.linalg.inv(linear).T
    mirrored = bool(np.linalg.det(linear) < 0)

    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    attributes = out["attributes"]
    source = dict(attributes)
    attributes["POSITION"] = _append(doc, _read(doc, source["POSITION"]) @ linear.T + matrix[:3, 3], "VEC3")
    if "NORMAL" in source:
        attributes["NORMAL"] = _append(doc, unit(_read(doc, source["NORMAL"]) @ normal.T), "VEC3")
    if "TANGENT" in source:
        tangent = _read(doc, source["TANGENT"])
        hand = tangent[:, 3:] * (-1.0 if mirrored else 1.0)
        attributes["TANGENT"] = _append(doc, np.concatenate([unit(tangent[:, :3] @ linear.T), hand], axis=1), "VEC4")
    if prim.get("targets"):
        out["targets"] = []
        for target in prim["targets"]:
            moved = dict(target)
            for name, by in (("POSITION", linear), ("NORMAL", normal), ("TANGENT", linear)):
                if name in target:
                    moved[name] = _append(doc, _read(doc, target[name]) @ by.T, "VEC3")
            out["targets"].append(moved)
    if mirrored:
        faces = _triangles(doc, prim, doc.gltf["accessors"][source["POSITION"]]["count"])[:, [0, 2, 1]]
        out["mode"] = 4
        out["indices"] = _append_indices(doc, faces)
    return out


def _append_indices(doc: motion_edit._GLBDocument, faces: np.ndarray) -> int:
    doc.bin_data.extend(b"\x00" * (-len(doc.bin_data) % 4))
    offset, raw = len(doc.bin_data), faces.astype("<u4").tobytes()
    doc.bin_data.extend(raw)
    doc.gltf["buffers"][0]["byteLength"] = len(doc.bin_data)
    doc.gltf["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": 34963})
    doc.gltf["accessors"].append({"bufferView": len(doc.gltf["bufferViews"]) - 1, "componentType": 5125,
                                  "count": int(faces.size), "type": "SCALAR"})
    return len(doc.gltf["accessors"]) - 1


def _accessors(meshes: list[dict]) -> set[int]:
    found: set[int] = set()
    for prim in (prim for mesh in meshes for prim in mesh["primitives"]):
        found.update(prim["attributes"].values(), *(target.values() for target in prim.get("targets") or []))
        found.update([prim["indices"]] if "indices" in prim else [])
    return found


def _numbers(value: Any) -> set[int]:
    """Every whole number in a piece of the document: whatever an extension may point at."""
    if isinstance(value, dict):
        return set().union(*map(_numbers, value.values()))
    if isinstance(value, list):
        return set().union(*map(_numbers, value))
    return {value} if isinstance(value, int) else set()


def _drop_unused_data(doc: motion_edit._GLBDocument, before: set[int]) -> None:
    """Take the geometry that was replaced out of the file. Its entries stay, empty, so no index changes."""
    gltf = doc.gltf
    accessors, views = gltf["accessors"], gltf["bufferViews"]
    pointed = {skin["inverseBindMatrices"] for skin in gltf["skins"]} | _numbers([gltf.get("extensions"), gltf.get("images")]) \
        | _numbers([o.get("extensions") for k in ("nodes", "meshes", "materials", "textures") for o in gltf.get(k) or []]) \
        | _numbers([prim.get("extensions") for mesh in gltf["meshes"] for prim in mesh["primitives"]])

    def of(accessor: dict) -> set[int]:
        sparse = accessor.get("sparse") or {}
        return {part["bufferView"] for part in (accessor, sparse.get("indices", {}), sparse.get("values", {})) if "bufferView" in part}

    dead = before - _accessors(gltf["meshes"]) - pointed
    live = pointed.union(*(of(a) for i, a in enumerate(accessors) if i not in dead))
    empty = set().union(*(of(accessors[i]) for i in dead)) - live
    for i in dead:
        for key in ("bufferView", "byteOffset", "sparse"):
            accessors[i].pop(key, None)
    packed = bytearray()
    for i, view in enumerate(views):
        if view["buffer"] != 0:
            continue
        start = view.get("byteOffset", 0)
        if i in empty:
            views[i] = {"buffer": 0, "byteLength": 1}
            continue
        packed.extend(b"\x00" * (-len(packed) % 8))
        view["byteOffset"] = len(packed)
        packed.extend(doc.bin_data[start:start + view["byteLength"]])
    doc.bin_data[:] = packed
    gltf["buffers"][0]["byteLength"] = len(packed)


def _drop_empty_nodes(gltf: dict) -> None:
    """Remove the nodes that only placed the meshes, which now stand on their own next to the skeleton."""
    nodes = gltf["nodes"]
    joints = {j for skin in gltf["skins"] for j in skin["joints"]}
    parent = {c: i for i, node in enumerate(nodes) for c in node.get("children") or []}
    keep = {i for i, node in enumerate(nodes)
            if i in joints or set(node) - {"name", "children", "translation", "rotation", "scale", "matrix"}}
    for i in list(keep):
        while (i := parent.get(i)) is not None and i not in keep:
            keep.add(i)
    order = [i for i in range(len(nodes)) if i in keep]
    place = {old: new for new, old in enumerate(order)}
    gltf["nodes"] = [nodes[i] for i in order]
    for node in gltf["nodes"]:
        children = [place[c] for c in node.pop("children", []) if c in place]
        if children:
            node["children"] = children
    for scene in gltf["scenes"]:
        scene["nodes"] = [place[i] for i in scene["nodes"] if i in place]
    for skin in gltf["skins"]:
        skin["joints"] = [place[j] for j in skin["joints"]]
        skin["skeleton"] = place[skin["skeleton"]]


def bind(source: Path | bytes, *, joints: Mapping[str, Any], skeleton_standard: str, front: str) -> tuple[bytes, dict[str, Any]]:
    """The model with a skeleton at these joints and weights on it, facing +Z, and what was built."""
    names, skeleton, turn = _standard(skeleton_standard), bones(skeleton_standard), _turn(front)
    doc, chosen, worlds, vertices, faces = _opened(source, turn)
    gltf = doc.gltf
    placed = _checked_joints(joints, skeleton, turn, vertices)
    solid = shape.solidify(vertices, faces)
    segments = _segments(solid, placed, skeleton)
    weights = skin_weights(solid, segments, vertices, faces)

    turned = np.eye(4)
    turned[:3, :3] = turn
    nodes = gltf["nodes"]
    if not gltf.get("scenes"):
        children = {c for node in nodes for c in node.get("children") or []}
        gltf["scenes"], gltf["scene"] = [{"nodes": [i for i in range(len(nodes)) if i not in children]}], 0
    scene = gltf["scenes"][gltf.get("scene", 0)]
    if front != "+Z":
        # What stays behind (lights, sockets, colliders) turns with the body.
        nodes.append({"name": "AssetStudioFront", "matrix": [float(v) for v in turned.T.reshape(-1)], "children": list(scene["nodes"])})
        scene["nodes"] = [len(nodes) - 1]

    before = _accessors([gltf["meshes"][nodes[i]["mesh"]] for i in chosen])
    users = Counter(node["mesh"] for node in nodes if node.get("mesh") is not None)
    skin_index = len(gltf.setdefault("skins", []))
    start = 0
    for i in chosen:
        mesh = gltf["meshes"][nodes[i]["mesh"]]
        prims = []
        for prim in mesh["primitives"]:
            count = gltf["accessors"][prim["attributes"]["POSITION"]]["count"]
            rows = weights[start:start + count]
            start += count
            strongest = np.argsort(-rows, axis=1, kind="stable")[:, :MAX_INFLUENCES]
            amount = np.take_along_axis(rows, strongest, axis=1).astype(np.float32)
            strongest = np.where(amount > 0, strongest, 0).astype(np.uint8)
            new = _baked(doc, prim, turned @ worlds[i])
            new["attributes"]["JOINTS_0"] = _append(doc, strongest, "VEC4")
            new["attributes"]["WEIGHTS_0"] = _append(doc, amount / amount.sum(axis=1, keepdims=True), "VEC4")
            prims.append(new)
        old = nodes[i]
        place = old["mesh"]
        users[place] -= 1
        if users[place]:
            place = len(gltf["meshes"])
            gltf["meshes"].append(mesh)
        gltf["meshes"][place] = {**mesh, "primitives": prims}
        moved = {k: old.pop(k) for k in ("mesh", "weights", "extras", "extensions") if k in old}
        nodes.append({**({"name": old["name"]} if "name" in old else {}), **moved,
                      "mesh": place, "skin": skin_index})
        scene["nodes"].append(len(nodes) - 1)

    first = len(nodes)
    index = {slot: first + k for k, (slot, _) in enumerate(skeleton)}
    for slot, parent in skeleton:
        offset = placed[slot] - (placed[parent] if parent is not None else 0.0)
        nodes.append({"name": names[slot], "translation": [float(v) for v in offset]})
        if parent is not None:
            nodes[index[parent]].setdefault("children", []).append(index[slot])
    scene["nodes"].insert(0, index[skeleton[0][0]])
    inverse = np.tile(np.eye(4), (len(skeleton), 1, 1))
    for k, (slot, _) in enumerate(skeleton):
        inverse[k, 3, :3] = -placed[slot]  # column-major
    gltf["skins"].append({
        "name": "AssetStudioRig", "joints": [index[slot] for slot, _ in skeleton], "skeleton": index[skeleton[0][0]],
        "inverseBindMatrices": motion_edit._append_float32_accessor(doc, inverse.reshape(-1, 16), "MAT4"),
    })
    _drop_empty_nodes(gltf)
    _drop_unused_data(doc, before)
    colliders = [n for n in gltf["nodes"] if n.get("mesh") is not None and _is_collider(gltf, n)]
    warnings = [tr("模型里的碰撞体（{count}）不会跟随骨骼，请在引擎里为角色另设碰撞。", count=len(colliders))] if colliders else []
    return motion_edit._dump_glb(doc), {
        "boneMap": {slot: names[slot] for slot, _ in skeleton},
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# On assets of the library
# ---------------------------------------------------------------------------


def propose_for_asset(store: Store, asset_id: str, *, front: str) -> dict[str, Any]:
    with store.open_asset_path(asset_id) as path:
        found = propose(path, front=front)
    return {"assetId": asset_id, **found, "parents": PARENTS, "availableStandards": sorted(motion_edit.KNOWN_SKELETON_STANDARDS)}


def rig_asset(store: Store, asset_id: str, *, joints: Mapping[str, Any], skeleton_standard: str, front: str,
              name: str | None = None) -> dict[str, Any]:
    """Save a rigged copy of a model as its next version; the model itself does not change."""
    from . import motion_doc

    meta = store.asset(asset_id)
    with store.open_asset_path(asset_id) as path:
        data, report = bind(path, joints=joints, skeleton_standard=skeleton_standard, front=front)
    asset = store.import_bytes(
        data, name or f"{meta['name'].removesuffix('.glb')}_rigged.glb", source=meta["source"], parent_id=asset_id,
        operation={"kind": "auto_rig", "skeletonStandard": skeleton_standard, "front": front, "bones": len(report["boneMap"])},
        category="rigged_char", tags=meta.get("tags"), skeleton_standard=skeleton_standard,
    )
    motion_doc.save_bone_map(store, asset["id"], {
        "version": 2, "rigType": "humanoid", "skeletonStandard": skeleton_standard, "slotMap": report["boneMap"],
    })
    return {"asset": asset, "bones": len(report["boneMap"]), "warnings": report["warnings"]}
