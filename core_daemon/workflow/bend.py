"""Bend tool backend (touch-up batch two): find the places where bending tears the skin, offer program-made weight
fixes, and apply the chosen one to a copy of the model. Design: docs/LANGGRAPH_WORKFLOW_DESIGN.md section 5.3.

Nothing is tied to a body plan: joints, their names and their order come from the model's own skin. Every joint is
bent with linear blend skinning about the axis of its own frame that is most perpendicular to its bone, and the
worst ratio between a posed and a rest edge length is the stretch.
"""

from __future__ import annotations

import logging
import math
import secrets
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..i18n import tr
from ..store import Problem
from . import edits

logger = logging.getLogger(__name__)

# NOT CALIBRATED. 2.4 is the demo value of the design; the real limit has to be measured on real models.
STRETCH_LIMIT = 2.4
TEST_ANGLES: tuple[float, ...] = (45, 90, 120)
MAX_INFLUENCES = 4
SUM_TOLERANCE = 1e-5
PREVIEW_SIZE = 256
FIX_IDS = ("smooth_narrow", "smooth_wide", "follow_parent", "follow_child")
# Half widths of the transition band, in bone lengths.
_NARROW, _WIDE = 0.25, 0.6
_EPS = 1e-9

_COMPONENT = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_NORMALIZER = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}
_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


# ---------------------------------------------------------------------------
# Reading the skin
# ---------------------------------------------------------------------------


def _read_accessor(doc: edits._GlbDoc, index: int) -> np.ndarray:
    """All components of an accessor as (count, components); normalized integers become floats in 0..1."""
    accessors = doc.gltf.get("accessors") or []
    if not isinstance(index, int) or not 0 <= index < len(accessors):
        raise Problem(422, tr("GLB 访问器索引越界"), code="INVALID_GLB")
    acc = accessors[index]
    if "sparse" in acc:
        raise Problem(422, tr("暂不支持稀疏访问器"), code="INVALID_GLB")
    count, width = int(acc["count"]), _COMPONENTS[acc["type"]]
    kind = int(acc["componentType"])
    dtype = np.dtype(_COMPONENT[kind])
    if "bufferView" not in acc:
        return np.zeros((count, width))
    view = doc.gltf["bufferViews"][acc["bufferView"]]
    raw = edits._buffer_bytes(doc, int(view.get("buffer", 0)))
    stride = int(view.get("byteStride") or width * dtype.itemsize)
    layout = np.dtype({"names": ["v"], "formats": [(dtype, (width,))], "offsets": [0], "itemsize": stride})
    offset = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    try:
        data = np.frombuffer(raw, dtype=layout, count=count, offset=offset)["v"]
    except ValueError as exc:
        raise Problem(422, tr("GLB 访问器超出缓冲区"), code="INVALID_GLB") from exc
    if acc.get("normalized") and kind in _NORMALIZER:
        return np.maximum(data.astype(np.float64) / _NORMALIZER[kind], -1.0)
    return data.astype(np.float64) if dtype.kind == "f" else data.astype(np.int64)


def _world_matrices(gltf: dict[str, Any], override: dict[int, np.ndarray] | None = None) -> dict[int, np.ndarray]:
    nodes = gltf.get("nodes") or []
    parents = edits._parent_map(gltf)
    worlds: dict[int, np.ndarray] = {}

    def world(index: int, depth: int = 0) -> np.ndarray:
        if index in worlds:
            return worlds[index]
        if depth > len(nodes):
            raise Problem(422, tr("GLB 节点层级存在循环"), code="INVALID_GLB")
        local = override[index] if override and index in override else edits._local_matrix(nodes[index])
        parent = parents.get(index)
        worlds[index] = local if parent is None else world(parent, depth + 1) @ local
        return worlds[index]

    for index in range(len(nodes)):
        world(index)
    return worlds


@dataclass
class _Prim:
    mesh: int
    prim: int
    start: int
    count: int


@dataclass
class _Rig:
    """One skin of the model with all vertices of the primitives it deforms pooled together."""

    doc: edits._GlbDoc
    skin: int
    nodes: list[int]
    names: list[str]
    parent: list[int | None]
    ibm: np.ndarray
    positions: np.ndarray
    jids: np.ndarray
    weights: np.ndarray
    tris: np.ndarray
    prims: list[_Prim] = field(default_factory=list)
    rest_mats: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 4)))
    rest_origin: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    rest_posed: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))

    @property
    def children(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in self.nodes]
        for k, parent in enumerate(self.parent):
            if parent is not None:
                out[parent].append(k)
        return out

    def subtree(self, k: int) -> list[int]:
        children, found, todo = self.children, [], [k]
        while todo:
            cur = todo.pop()
            found.append(cur)
            todo.extend(children[cur])
        return found

    def matrices(self, override: dict[int, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """3x4 skinning matrices (joint world * inverse bind) and the world origin of every joint."""
        worlds = _world_matrices(self.doc.gltf, override)
        joint_worlds = np.stack([worlds[n] for n in self.nodes])
        return (joint_worlds @ self.ibm)[:, :3, :], joint_worlds[:, :3, 3]


def _top_influences(jids: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The four strongest influences of every vertex, weights summing to 1 (the guard rail of every candidate)."""
    order = np.argsort(-weights, axis=1, kind="stable")[:, :MAX_INFLUENCES]
    top_w = np.take_along_axis(weights, order, axis=1)
    top_j = np.take_along_axis(jids, order, axis=1)
    if top_w.shape[1] < MAX_INFLUENCES:
        pad = MAX_INFLUENCES - top_w.shape[1]
        top_w = np.pad(top_w, ((0, 0), (0, pad)))
        top_j = np.pad(top_j, ((0, 0), (0, pad)))
    total = top_w.sum(axis=1)
    empty = total <= _EPS
    # A vertex without any weight is unskinned; it follows the first joint rather than breaking the sum.
    top_w[empty] = [1.0, 0.0, 0.0, 0.0]
    top_j[empty] = 0
    total = top_w.sum(axis=1)
    return top_j, top_w / total[:, None]


def _load_rig(doc: edits._GlbDoc, skin_index: int) -> _Rig | None:
    gltf = doc.gltf
    skin = gltf["skins"][skin_index]
    joint_nodes = [int(n) for n in skin.get("joints") or []]
    nodes = gltf.get("nodes") or []
    if not joint_nodes or any(not 0 <= n < len(nodes) for n in joint_nodes):
        return None
    ordinal = {node: k for k, node in enumerate(joint_nodes)}
    parent_of = edits._parent_map(gltf)
    names = [edits._node_name(gltf, nodes[n]) or f"joint_{n}" for n in joint_nodes]
    parents = [ordinal.get(parent_of.get(n, -1)) for n in joint_nodes]
    if "inverseBindMatrices" in skin:
        ibm = _read_accessor(doc, int(skin["inverseBindMatrices"])).reshape(-1, 4, 4).transpose(0, 2, 1)
    else:
        ibm = np.tile(np.eye(4), (len(joint_nodes), 1, 1))

    pooled: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    prims: list[_Prim] = []
    seen_meshes: set[int] = set()
    total = 0
    for node in nodes:
        mesh_index = node.get("mesh")
        if node.get("skin") != skin_index or mesh_index is None or mesh_index in seen_meshes:
            continue
        seen_meshes.add(mesh_index)
        for prim_index, prim in enumerate(gltf["meshes"][mesh_index].get("primitives") or []):
            attrs = prim.get("attributes") or {}
            if not {"POSITION", "JOINTS_0", "WEIGHTS_0"} <= set(attrs):
                continue
            positions = _read_accessor(doc, attrs["POSITION"])
            sets = [n for n in range(8) if f"JOINTS_{n}" in attrs and f"WEIGHTS_{n}" in attrs]
            jids = np.concatenate([_read_accessor(doc, attrs[f"JOINTS_{n}"]) for n in sets], axis=1)
            weights = np.concatenate([_read_accessor(doc, attrs[f"WEIGHTS_{n}"]) for n in sets], axis=1)
            if jids.size and int(jids.max()) >= len(joint_nodes):
                raise Problem(422, tr("蒙皮引用了不存在的关节"), code="INVALID_GLB")
            if int(prim.get("mode", 4)) == 4 and "indices" in prim:
                tri = _read_accessor(doc, prim["indices"]).reshape(-1)
            elif int(prim.get("mode", 4)) == 4:
                tri = np.arange(len(positions))
            else:
                tri = np.zeros(0, dtype=np.int64)
            tri = tri[: len(tri) // 3 * 3].reshape(-1, 3) + total
            pooled.append((positions, jids, weights, tri))
            prims.append(_Prim(mesh_index, prim_index, total, len(positions)))
            total += len(positions)
    if not pooled:
        return None
    # Primitives may carry different numbers of influence sets; give all of them the widest one.
    width = max(p[1].shape[1] for p in pooled)
    pooled = [(positions, *(np.pad(a, ((0, 0), (0, width - a.shape[1]))) for a in (jids, weights)), tri)
              for positions, jids, weights, tri in pooled]
    rig = _Rig(
        doc=doc, skin=skin_index, nodes=joint_nodes, names=names, parent=parents, ibm=ibm,
        positions=np.concatenate([p[0] for p in pooled]), jids=np.concatenate([p[1] for p in pooled]),
        weights=np.concatenate([p[2] for p in pooled]), tris=np.concatenate([p[3] for p in pooled]), prims=prims,
    )
    # Keep the rule of four from the start.
    rig.jids, rig.weights = _top_influences(rig.jids, rig.weights)
    rig.rest_mats, rig.rest_origin = rig.matrices()
    rig.rest_posed = _skin(rig.positions, rig.rest_mats, rig.jids, rig.weights)
    rig.edges = _unique_edges(rig.tris)
    return rig


def _rigs(doc: edits._GlbDoc) -> list[_Rig]:
    found = []
    for index in range(len(doc.gltf.get("skins") or [])):
        rig = _load_rig(doc, index)
        if rig is not None:
            found.append(rig)
    return found


def _unique_edges(tris: np.ndarray) -> np.ndarray:
    if not len(tris):
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    return np.unique(np.sort(pairs, axis=1), axis=0)


# ---------------------------------------------------------------------------
# Posing and measuring
# ---------------------------------------------------------------------------


def _skin(positions: np.ndarray, mats: np.ndarray, jids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([positions, np.ones((len(positions), 1))], axis=1)
    out = np.zeros((len(positions), 3))
    for column in range(jids.shape[1]):
        out += weights[:, column, None] * np.einsum("vab,vb->va", mats[jids[:, column]], homogeneous)
    return out


@dataclass
class _Bend:
    k: int
    axis_local: np.ndarray
    axis_world: np.ndarray
    direction: np.ndarray
    length: float
    origin: np.ndarray


def _bend_frame(rig: _Rig, k: int) -> _Bend:
    """The joint's bone (towards its children, else from its parent) and the local axis most perpendicular to it."""
    origin = rig.rest_origin[k]
    children = rig.children[k]
    if children:
        target = rig.rest_origin[children].mean(axis=0) - origin
    elif rig.parent[k] is not None:
        target = origin - rig.rest_origin[rig.parent[k]]
    else:
        target = np.zeros(3)
    length = float(np.linalg.norm(target))
    direction = target / length if length > _EPS else np.array([0.0, 1.0, 0.0])
    world = _world_matrices(rig.doc.gltf)[rig.nodes[k]]
    linear = world[:3, :3]
    basis = linear / np.maximum(np.linalg.norm(linear, axis=0), _EPS)
    # |dot| of the bone with each local axis: the smallest is the most perpendicular one.
    alignment = np.abs(basis.T @ direction)
    pick = int(np.argmin(alignment))
    axis_local = np.eye(3)[pick]
    axis_world = basis[:, pick]
    return _Bend(k, axis_local, axis_world / max(float(np.linalg.norm(axis_world)), _EPS), direction, length, origin)


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    mat = np.eye(4)
    mat[:3, :3] = [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
    return mat


def _bent_positions(rig: _Rig, bend: _Bend, degrees: float, jids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    node = rig.nodes[bend.k]
    local = edits._local_matrix(rig.doc.gltf["nodes"][node]) @ _rotation(bend.axis_local, degrees)
    mats, _ = rig.matrices({node: local})
    return _skin(rig.positions, mats, jids, weights)


def _edge_ratios(rig: _Rig, posed: np.ndarray, rest: np.ndarray) -> np.ndarray:
    a, b = rig.edges[:, 0], rig.edges[:, 1]
    rest_len = np.linalg.norm(rest[a] - rest[b], axis=1)
    posed_len = np.linalg.norm(posed[a] - posed[b], axis=1)
    return np.where(rest_len > _EPS, posed_len / np.maximum(rest_len, _EPS), 1.0)


def _measure(rig: _Rig, bend: _Bend, angles: tuple[float, ...], jids: np.ndarray, weights: np.ndarray) -> list[dict]:
    rest = _skin(rig.positions, rig.rest_mats, jids, weights)
    rows = []
    for angle in angles:
        ratios = _edge_ratios(rig, _bent_positions(rig, bend, angle, jids, weights), rest)
        rows.append({"angle": angle, "ratio": float(ratios.max()) if len(ratios) else 1.0, "edgeRatios": ratios})
    return rows


def _affected(rig: _Rig, k: int) -> bool:
    members = np.zeros(len(rig.nodes), dtype=bool)
    members[rig.subtree(k)] = True
    return bool((rig.weights * members[rig.jids]).sum() > _EPS)


def _vertex_ids(rig: _Rig, ratios: np.ndarray) -> list[int]:
    return sorted({int(v) for v in rig.edges[ratios > STRETCH_LIMIT].reshape(-1)})


def _joint_report(rig: _Rig, k: int, rig_index: int, angles: tuple[float, ...]) -> dict[str, Any]:
    bend = _bend_frame(rig, k)
    rows = _measure(rig, bend, angles, rig.jids, rig.weights)
    worst = max(rows, key=lambda row: row["ratio"])
    return {
        "joint": rig.names[k], "node": rig.nodes[k], "skin": rig_index,
        "parent": rig.names[rig.parent[k]] if rig.parent[k] is not None else None,
        "byAngle": [{"angle": row["angle"], "ratio": round(row["ratio"], 4)} for row in rows],
        "worst": round(worst["ratio"], 4), "worstAngle": worst["angle"], "limit": STRETCH_LIMIT,
        "flagged": worst["ratio"] > STRETCH_LIMIT, "vertexIds": _vertex_ids(rig, worst["edgeRatios"]),
        "axis": [round(float(v), 6) for v in bend.axis_world],
    }


def _bendable(rig: _Rig) -> list[int]:
    return [k for k in range(len(rig.nodes)) if rig.parent[k] is not None and _affected(rig, k)]


def find_stretch(glb_path: Path | str, angles: tuple[float, ...] = TEST_ANGLES) -> list[dict[str, Any]]:
    """Every joint of the model's own skin bent to the test angles: the worst edge stretch and the vertices over the
    limit. A model without a skin has nothing to bend and gives `[]`."""
    doc = edits.read_glb(Path(glb_path))
    report: list[dict[str, Any]] = []
    for rig_index, rig in enumerate(_rigs(doc)):
        report.extend(_joint_report(rig, k, rig_index, tuple(angles)) for k in _bendable(rig))
    return report


# ---------------------------------------------------------------------------
# Candidate fixes
# ---------------------------------------------------------------------------


def _fix_weights(
    rig: _Rig, k: int, fix: str, amount: float, jids: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weights after fix `fix` of joint `k`, blended with the given ones by `amount` (0 = unchanged, 1 = the fix)."""
    bend = _bend_frame(rig, k)
    parent = rig.parent[k]
    count = len(rig.nodes)
    below = np.zeros(count, dtype=bool)
    below[rig.subtree(k)] = True
    near = below.copy()
    near[parent] = True
    half = (_WIDE if fix != "smooth_narrow" else _NARROW) * max(bend.length, _EPS)
    along = (rig.rest_posed - bend.origin) @ bend.direction
    mass_near = (weights * near[jids]).sum(axis=1)
    rows = np.nonzero((mass_near >= 0.5) & (np.abs(along) <= half))[0]
    if not len(rows) or amount <= 0.0:
        return _top_influences(jids, weights)

    dense = np.zeros((len(rows), count))
    np.add.at(dense, (np.repeat(np.arange(len(rows)), jids.shape[1]), jids[rows].reshape(-1)), weights[rows].reshape(-1))
    if fix.startswith("smooth"):
        t = np.clip((along[rows] + half) / (2 * half), 0.0, 1.0)
        target = t * t * (3.0 - 2.0 * t)
    else:
        target = np.full(len(rows), 0.0 if fix == "follow_parent" else 1.0)
    mass_below = dense[:, below].sum(axis=1)
    scale_in = np.where(mass_below > _EPS, target / np.maximum(mass_below, _EPS), 0.0)
    scale_out = np.where(1.0 - mass_below > _EPS, (1.0 - target) / np.maximum(1.0 - mass_below, _EPS), 0.0)
    fixed = dense * np.where(below[None, :], scale_in[:, None], scale_out[:, None])
    fixed[mass_below <= _EPS, k] += target[mass_below <= _EPS]
    fixed[1.0 - mass_below <= _EPS, parent] += 1.0 - target[1.0 - mass_below <= _EPS]
    blended = (1.0 - amount) * dense + amount * fixed

    out_j, out_w = _top_influences(jids, weights)
    new_j, new_w = _top_influences(
        np.tile(np.arange(count), (len(rows), 1)), blended
    )
    out_j[rows], out_w[rows] = new_j, new_w
    return out_j, out_w


def _guard(jids: np.ndarray, weights: np.ndarray, joint_count: int) -> dict[str, Any]:
    sums = weights.sum(axis=1)
    used = (weights > _EPS).sum(axis=1)
    return {
        "sumToOne": bool(np.abs(sums - 1.0).max() <= SUM_TOLERANCE) if len(sums) else True,
        "maxInfluences": int(used.max()) if len(used) else 0,
        "valid": bool(
            (not len(sums) or (np.abs(sums - 1.0).max() <= SUM_TOLERANCE and used.max() <= MAX_INFLUENCES))
            and (not weights.size or (weights.min() >= 0.0 and jids.max() < joint_count))
        ),
    }


def _find(rigs: list[_Rig], joint: str) -> tuple[int, _Rig, int] | None:
    for rig_index, rig in enumerate(rigs):
        for k in _bendable(rig):
            if rig.names[k] == joint:
                return rig_index, rig, k
    return None


def _unknown(joint: str) -> Problem:
    return Problem(404, tr("模型的骨架里没有「{joint}」这个关节", joint=joint), code="UNKNOWN_JOINT")


def _preview(rig: _Rig, bend: _Bend, posed: np.ndarray, ratios: np.ndarray, frame: np.ndarray, path: Path) -> None:
    """Side view along the bend axis: the rest shape as a faint ghost, the bent shape shaded, over-stretched
    triangles red."""
    up = np.array([0.0, 1.0, 0.0]) if abs(bend.axis_world[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
    up = up - bend.axis_world * float(up @ bend.axis_world)
    up /= np.linalg.norm(up)
    right = np.cross(up, bend.axis_world)
    basis = np.stack([right, up, bend.axis_world])
    lo, hi = (frame @ basis.T).min(axis=0), (frame @ basis.T).max(axis=0)
    scale = 0.84 * PREVIEW_SIZE / max(float(max(hi[0] - lo[0], hi[1] - lo[1])), _EPS)
    centre = (lo + hi) / 2

    def project(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        view = points @ basis.T
        x = (view[:, 0] - centre[0]) * scale + PREVIEW_SIZE / 2
        y = PREVIEW_SIZE / 2 - (view[:, 1] - centre[1]) * scale
        return np.stack([x, y], axis=1), view[:, 2]

    image = Image.new("RGB", (PREVIEW_SIZE, PREVIEW_SIZE), (24, 26, 32))
    draw = ImageDraw.Draw(image)
    flat, _ = project(rig.rest_posed)
    for tri in rig.tris:
        draw.polygon([tuple(flat[i]) for i in tri], fill=(44, 48, 58))
    hot = np.zeros(len(posed), dtype=bool)
    hot[rig.edges[ratios > STRETCH_LIMIT].reshape(-1)] = True
    xy, depth = project(posed)
    normals = np.cross(posed[rig.tris[:, 1]] - posed[rig.tris[:, 0]], posed[rig.tris[:, 2]] - posed[rig.tris[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), _EPS)
    light = 0.35 + 0.65 * np.abs(normals @ basis[2])
    for t in np.argsort(-depth[rig.tris].mean(axis=1)):
        tri = rig.tris[t]
        color = (225, 60, 60) if hot[tri].sum() >= 2 else tuple(int(c * light[t]) for c in (150, 175, 215))
        draw.polygon([tuple(xy[i]) for i in tri], fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _candidate_label(fix: str) -> str:
    return {
        "smooth_narrow": tr("沿着皮肤窄范围过渡"),
        "smooth_wide": tr("沿着皮肤宽范围过渡"),
        "follow_parent": tr("整块跟着关节上一段走"),
        "follow_child": tr("整块跟着关节下一段走"),
    }[fix]


def fixes(glb_path: Path | str, joint: str, out_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Weight fixes for one joint, each re-measured at the test angles with a preview PNG at the joint's worst angle.
    The smallest stretch is `recommended`. Previews go to `out_dir` (a new temporary folder when not given)."""
    doc = edits.read_glb(Path(glb_path))
    rigs = _rigs(doc)
    located = _find(rigs, joint)
    if located is None:
        raise _unknown(joint)
    rig_index, rig, k = located
    target = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="bend_fixes_"))
    bend = _bend_frame(rig, k)
    base = _measure(rig, bend, TEST_ANGLES, rig.jids, rig.weights)
    worst_angle = max(base, key=lambda row: row["ratio"])["angle"]
    rest = _skin(rig.positions, rig.rest_mats, rig.jids, rig.weights)
    frame = np.concatenate([rest, _bent_positions(rig, bend, worst_angle, rig.jids, rig.weights)])

    candidates: list[dict[str, Any]] = []
    for fix in FIX_IDS:
        jids, weights = _fix_weights(rig, k, fix, 1.0, rig.jids, rig.weights)
        guard = _guard(jids, weights, len(rig.nodes))
        if not guard["valid"]:
            logger.warning("bend fix %s of %s broke the weight rules and was dropped: %s", fix, joint, guard)
            continue
        rows = _measure(rig, bend, TEST_ANGLES, jids, weights)
        at_worst = next(row for row in rows if row["angle"] == worst_angle)
        preview = target / f"bend_{rig_index}_{k}_{fix}.png"
        _preview(rig, bend, _bent_positions(rig, bend, worst_angle, jids, weights), at_worst["edgeRatios"], frame, preview)
        changed = int(np.any((jids != rig.jids) | (np.abs(weights - rig.weights) > 1e-9), axis=1).sum())
        candidates.append({
            "id": fix, "label": _candidate_label(fix), "joint": joint,
            "stretch": round(max(row["ratio"] for row in rows), 4),
            "byAngle": [{"angle": row["angle"], "ratio": round(row["ratio"], 4)} for row in rows],
            "before": round(max(row["ratio"] for row in base), 4), "previewAngle": worst_angle,
            "previewPath": str(preview), "changedVertices": changed, "recommended": False, "checks": guard,
        })
    if candidates:
        min(candidates, key=lambda c: c["stretch"])["recommended"] = True
    return candidates


# ---------------------------------------------------------------------------
# Applying the chosen fix
# ---------------------------------------------------------------------------


def _mirror_partner(rig: _Rig, k: int) -> int | None:
    """The joint at the mirrored position across the model's centre plane (x), found from positions only."""
    centre = (rig.rest_posed[:, 0].min() + rig.rest_posed[:, 0].max()) / 2
    diag = float(np.linalg.norm(rig.rest_posed.max(axis=0) - rig.rest_posed.min(axis=0)))
    here = rig.rest_origin[k]
    if abs(here[0] - centre) <= 1e-4 * max(diag, 1.0):
        return None
    wanted = np.array([2 * centre - here[0], here[1], here[2]])
    gaps = np.linalg.norm(rig.rest_origin - wanted, axis=1)
    gaps[k] = np.inf
    best = int(np.argmin(gaps))
    return best if gaps[best] <= 0.05 * diag and best in _bendable(rig) else None


def _clean_op(op: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(op, dict) or op.get("tool") != "bend":
        raise Problem(422, tr("弯曲微调的 tool 必须是 bend"), code="INVALID_TOOL")
    target = op.get("target")
    joint = target.get("joint") if isinstance(target, dict) else None
    if not isinstance(joint, str) or not joint.strip():
        raise Problem(422, tr("弯曲微调需要指定 target.joint"), code="INVALID_BEND_TARGET")
    params = op.get("params") or {}
    if not isinstance(params, dict):
        raise Problem(422, tr("params 必须是对象"), code="INVALID_EDIT_OP")
    fix, amount, mirror = params.get("fix"), params.get("amount", 1.0), params.get("mirror", False)
    if fix not in FIX_IDS:
        raise Problem(422, tr("不支持的改法：{fix}", fix=str(fix)), code="INVALID_BEND_PARAMS")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0.0 <= float(amount) <= 1.0:
        raise Problem(422, tr("改多少需要在 0 到 1 之间"), code="INVALID_BEND_PARAMS")
    if not isinstance(mirror, bool):
        raise Problem(422, tr("mirror 必须是布尔值"), code="INVALID_BEND_PARAMS")
    op_id = op.get("id")
    return {
        "id": op_id.strip() if isinstance(op_id, str) and op_id.strip() else "edit_" + secrets.token_hex(6),
        "enabled": op.get("enabled", True) is not False, "joint": joint.strip(), "fix": fix,
        "amount": float(amount), "mirror": mirror,
    }


def _write_weights(doc: edits._GlbDoc, rig: _Rig, jids: np.ndarray, weights: np.ndarray) -> None:
    gltf = doc.gltf
    buffers = gltf.get("buffers") or []
    if not doc.has_bin or not buffers or "uri" in buffers[0]:
        raise Problem(422, tr("需要内嵌二进制缓冲区的 GLB"), code="INVALID_GLB")
    data = bytearray(edits._pad4(doc.bin_data, b"\x00"))
    views = gltf.setdefault("bufferViews", [])
    accessors = gltf.setdefault("accessors", [])

    def add(array: np.ndarray, kind: int) -> int:
        raw = array.astype(_COMPONENT[kind]).tobytes()
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data.extend(edits._pad4(raw, b"\x00"))
        accessors.append({"bufferView": len(views) - 1, "componentType": kind, "count": len(array), "type": "VEC4"})
        return len(accessors) - 1

    for prim in rig.prims:
        sl = slice(prim.start, prim.start + prim.count)
        attrs = gltf["meshes"][prim.mesh]["primitives"][prim.prim]["attributes"]
        for extra in range(1, 8):
            attrs.pop(f"JOINTS_{extra}", None)
            attrs.pop(f"WEIGHTS_{extra}", None)
        attrs["JOINTS_0"] = add(jids[sl], 5123)
        attrs["WEIGHTS_0"] = add(weights[sl], 5126)
    doc.bin_data = bytes(data)
    buffers[0]["byteLength"] = len(doc.bin_data)


def apply_bend(glb_path: Path | str, op: dict[str, Any], out_dir: Path | str) -> dict[str, Any]:
    """Apply one `bend` EditOp to a copy: `out_dir/edited.glb`. The result has the shape of `edits.apply_to_glb`.
    A joint the model no longer has is reported in `reconfirm`, never dropped."""
    src = Path(glb_path)
    target_dir = Path(out_dir)
    edited = target_dir / "edited.glb"
    if src.resolve() == edited.resolve():
        raise Problem(422, tr("微调输出不能覆盖源模型文件"), code="INVALID_OUTPUT")
    clean = _clean_op(op)
    doc = edits.read_glb(src)
    applied: list[str] = []
    reconfirm: list[str] = []
    notes: list[str] = []

    if clean["enabled"]:
        rigs = _rigs(doc)
        located = _find(rigs, clean["joint"])
        if located is None:
            reconfirm.append(clean["id"])
            notes.append(tr("未找到关节「{joint}」，已标记为需重新确认", joint=clean["joint"]))
        else:
            _, rig, k = located
            jids, weights = rig.jids, rig.weights
            targets = [k]
            if clean["mirror"]:
                partner = _mirror_partner(rig, k)
                if partner is None:
                    notes.append(tr("「{joint}」在另一侧没有对称的关节，只改了这一侧", joint=clean["joint"]))
                else:
                    targets.append(partner)
            for joint_k in targets:
                before = max(row["ratio"] for row in _measure(rig, _bend_frame(rig, joint_k), TEST_ANGLES, jids, weights))
                jids, weights = _fix_weights(rig, joint_k, clean["fix"], clean["amount"], jids, weights)
                after = max(row["ratio"] for row in _measure(rig, _bend_frame(rig, joint_k), TEST_ANGLES, jids, weights))
                notes.append(tr(
                    "「{joint}」弯曲时皮肤最大拉伸从 {before} 倍变为 {after} 倍",
                    joint=rig.names[joint_k], before=f"{before:.2f}", after=f"{after:.2f}",
                ))
                if after > STRETCH_LIMIT:
                    notes.append(tr("「{joint}」仍超过拉伸上限 {limit} 倍，建议换一种改法", joint=rig.names[joint_k],
                                    limit=f"{STRETCH_LIMIT:g}"))
            _write_weights(doc, rig, jids, weights)
            applied.append(clean["id"])

    target_dir.mkdir(parents=True, exist_ok=True)
    edited.write_bytes(edits.write_glb_bytes(doc))
    return {"path": str(edited), "applied": applied, "reconfirm": reconfirm, "notes": notes}
