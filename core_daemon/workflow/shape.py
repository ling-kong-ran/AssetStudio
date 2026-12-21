"""Non-destructive shape sculpting and edge-sharpness touch-up tools for GLB 2.0 assets.

Design: docs/LANGGRAPH_WORKFLOW_DESIGN.md chapter 5 (§5.3 "形状") and Phase 4 contract (P4-SHAPE).
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
from pathlib import Path
import secrets
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .. import mesh_clearance, stage_quality
from ..i18n import tr
from ..store import Problem
from . import edits
from .edits import _GlbDoc, read_glb, write_glb_bytes

logger = logging.getLogger(__name__)

_VALID_SCULPT_MODES = ("inflate", "deflate", "smooth", "thicken", "thin")
_VALID_MODES = (*_VALID_SCULPT_MODES, "edge")
_VALID_EDGE_STYLES = ("sharp", "bevel", "round")
_VALID_BY = ("user", "agent")

_COMPONENT_INFO: dict[int, tuple[str, int, float | None, bool]] = {
    5120: ("<i1", 1, 127.0, True),
    5121: ("<u1", 1, 255.0, False),
    5122: ("<i2", 2, 32767.0, True),
    5123: ("<u2", 2, 65535.0, False),
    5125: ("<u4", 4, None, False),
    5126: ("<f4", 4, None, True),
}

_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# Geometric and guard-rail thresholds.
CREASE_DIHEDRAL_DEG = 45.0
SOFT_NORMAL_ANGLE_DEG = 18.0
SHARP_NORMAL_ANGLE_DEG = 25.0
PATCH_COPLANAR_DEG = 12.0
BEVEL_MIN_TRANSITION_DEG = 12.0
BEVEL_MAX_TRANSITION_DEG = 65.0
BEVEL_WIDTH_FRACTION = 0.06
SCULPT_DISPLACEMENT_SCALE = 0.5
THICK_SCALE_FACTOR = 0.5
SMOOTH_ITERATIONS = 6
MAX_BUMP_SIZE_RATIO = 0.25
MAX_SILHOUETTE_CHANGE_RATIO = 0.25
SILHOUETTE_RENDER_SIZE = 128


# ---------------------------------------------------------------------------
# GLB accessor reading & writing (reusing edits._GlbDoc / buffer helpers)
# ---------------------------------------------------------------------------


def _read_accessor_raw(
    doc: _GlbDoc,
    acc_idx: int,
    expected_type: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    accessors = doc.gltf.get("accessors") or []
    if not isinstance(acc_idx, int) or not 0 <= acc_idx < len(accessors):
        raise Problem(422, tr("GLB 访问器索引越界"), code="INVALID_GLB")
    acc = accessors[acc_idx]
    if "sparse" in acc:
        raise Problem(422, tr("暂不支持稀疏 GLB 访问器"), code="INVALID_GLB")

    acc_type = acc.get("type")
    if acc_type not in _TYPE_COUNTS:
        raise Problem(422, tr("GLB 访问器类型无效"), code="INVALID_GLB")
    if expected_type is not None and acc_type != expected_type:
        raise Problem(422, tr("GLB 访问器维度不匹配"), code="INVALID_GLB")

    comp_type = acc.get("componentType")
    if comp_type not in _COMPONENT_INFO:
        raise Problem(422, tr("GLB 访问器数据类型不支持"), code="INVALID_GLB")

    dtype_str, comp_size, _, _ = _COMPONENT_INFO[comp_type]
    dtype = np.dtype(dtype_str)
    num_comps = _TYPE_COUNTS[acc_type]
    count = int(acc.get("count", 0))
    if count <= 0:
        raise Problem(422, tr("GLB 访问器元素数量无效"), code="INVALID_GLB")
    if "bufferView" not in acc:
        raise Problem(422, tr("GLB 访问器缺少缓冲区视图"), code="INVALID_GLB")

    bv_idx = int(acc["bufferView"])
    views = doc.gltf.get("bufferViews") or []
    if not 0 <= bv_idx < len(views):
        raise Problem(422, tr("GLB 缓冲区视图索引越界"), code="INVALID_GLB")
    bv = views[bv_idx]
    buf = edits._buffer_bytes(doc, int(bv["buffer"]))

    bv_off = int(bv.get("byteOffset", 0))
    bv_len = int(bv["byteLength"])
    acc_off = int(acc.get("byteOffset", 0))
    elem_size = comp_size * num_comps
    stride = int(bv.get("byteStride") or elem_size)
    if bv_off < 0 or acc_off < 0 or bv_len < 0 or stride < elem_size:
        raise Problem(422, tr("GLB 缓冲区视图布局无效"), code="INVALID_GLB")

    span = (count - 1) * stride + elem_size
    if acc_off + span > bv_len or bv_off + acc_off + span > len(buf):
        raise Problem(422, tr("GLB 访问器数据越界"), code="INVALID_GLB")

    start = bv_off + acc_off
    if stride == elem_size:
        raw = np.frombuffer(buf, dtype=dtype, count=count * num_comps, offset=start).copy()
        arr = raw.reshape((count, num_comps)) if num_comps > 1 else raw
    else:
        byte_arr = np.frombuffer(buf, dtype=np.uint8, count=span, offset=start)
        strided = np.lib.stride_tricks.as_strided(byte_arr, shape=(count, elem_size), strides=(stride, 1))
        packed = np.ascontiguousarray(strided)
        arr = packed.view(dtype).reshape((count, num_comps)) if num_comps > 1 else packed.view(dtype).reshape((count,))
    return arr, acc


def _read_accessor(doc: _GlbDoc, acc_idx: int, expected_type: str | None = None) -> np.ndarray:
    raw, acc = _read_accessor_raw(doc, acc_idx, expected_type=expected_type)
    _, _, norm_div, is_signed = _COMPONENT_INFO[acc["componentType"]]
    out = raw.astype(np.float64)
    if acc.get("normalized", False) and norm_div is not None:
        out = out / norm_div
        if is_signed:
            out = np.maximum(out, -1.0)
    if not np.all(np.isfinite(out)):
        raise Problem(422, tr("GLB 访问器包含无效数值"), code="INVALID_GLB")
    return out


def _node_world_matrix(gltf: dict[str, Any], node_idx: int) -> np.ndarray:
    parent_world = edits._parent_world_matrix(gltf, node_idx)
    local_mat = edits._local_matrix(gltf["nodes"][node_idx])
    return parent_world @ local_mat


def _accessor_and_bv_refs(gltf: dict[str, Any]) -> tuple[dict[int, int], dict[int, int]]:
    acc_refs: dict[int, int] = {}
    bv_refs: dict[int, int] = {}

    def bump(mapping: dict[int, int], idx: Any) -> None:
        if isinstance(idx, int):
            mapping[idx] = mapping.get(idx, 0) + 1

    for mesh in gltf.get("meshes") or []:
        if not isinstance(mesh, dict):
            continue
        for prim in mesh.get("primitives") or []:
            if not isinstance(prim, dict):
                continue
            for idx in (prim.get("attributes") or {}).values():
                bump(acc_refs, idx)
            bump(acc_refs, prim.get("indices"))
            for target in prim.get("targets") or []:
                if isinstance(target, dict):
                    for idx in target.values():
                        bump(acc_refs, idx)
    for skin in gltf.get("skins") or []:
        if isinstance(skin, dict):
            bump(acc_refs, skin.get("inverseBindMatrices"))
    for anim in gltf.get("animations") or []:
        if isinstance(anim, dict):
            for sampler in anim.get("samplers") or []:
                if isinstance(sampler, dict):
                    bump(acc_refs, sampler.get("input"))
                    bump(acc_refs, sampler.get("output"))

    for acc in gltf.get("accessors") or []:
        if isinstance(acc, dict):
            bump(bv_refs, acc.get("bufferView"))
    for img in gltf.get("images") or []:
        if isinstance(img, dict):
            bump(bv_refs, img.get("bufferView"))
    return acc_refs, bv_refs


def _append_buffer_view(doc: _GlbDoc, payload: bytes, *, target: int | None = None) -> int:
    buffers = doc.gltf.setdefault("buffers", [])
    views = doc.gltf.setdefault("bufferViews", [])
    if not buffers:
        buffers.append({"byteLength": 0})
        doc.has_bin = True
        doc.bin_data = b""

    buf0 = buffers[0]
    if buf0.get("uri") is None:
        padded = bytearray(edits._pad4(doc.bin_data, b"\x00"))
        offset = len(padded)
        padded.extend(payload)
        doc.bin_data = edits._pad4(padded, b"\x00")
        doc.has_bin = True
        buf0["byteLength"] = len(doc.bin_data)
    else:
        old_bytes = edits._buffer_bytes(doc, 0)
        padded = bytearray(edits._pad4(old_bytes, b"\x00"))
        offset = len(padded)
        padded.extend(payload)
        new_bytes = edits._pad4(padded, b"\x00")
        buf0["uri"] = "data:application/octet-stream;base64," + base64.b64encode(new_bytes).decode("ascii")
        buf0["byteLength"] = len(new_bytes)

    entry: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(payload)}
    if target is not None:
        entry["target"] = target
    views.append(entry)
    return len(views) - 1


def _ensure_unique_node_mesh(gltf: dict[str, Any], node_idx: int) -> int:
    nodes = gltf.get("nodes") or []
    mesh_idx = nodes[node_idx].get("mesh")
    meshes = gltf.get("meshes") or []
    if not isinstance(mesh_idx, int) or not 0 <= mesh_idx < len(meshes):
        raise Problem(422, tr("目标节点缺少网格数据"), code="INVALID_GLB")
    users = [i for i, n in enumerate(nodes) if isinstance(n, dict) and n.get("mesh") == mesh_idx]
    if len(users) <= 1:
        return mesh_idx
    cloned = json.loads(json.dumps(meshes[mesh_idx]))
    new_mesh_idx = len(meshes)
    meshes.append(cloned)
    nodes[node_idx]["mesh"] = new_mesh_idx
    return new_mesh_idx


@dataclass
class _PrimData:
    prim_idx: int
    prim: dict[str, Any]
    local_pos: np.ndarray
    world_pos: np.ndarray
    faces: np.ndarray
    indexed: bool
    local_normals: np.ndarray | None
    world_normals: np.ndarray | None
    extra_attrs: dict[str, tuple[np.ndarray, dict[str, Any]]] = field(default_factory=dict)
    pos_dirty: bool = False
    normal_dirty: bool = False
    topology_dirty: bool = False


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.where(norms > 1e-12, vectors / np.maximum(norms, 1e-12), 0.0)


def _read_mesh_primitives(doc: _GlbDoc, mesh_idx: int, world_mat: np.ndarray) -> list[_PrimData]:
    mesh = (doc.gltf.get("meshes") or [])[mesh_idx]
    lin = world_mat[:3, :3]
    trans = world_mat[:3, 3]
    try:
        inv_lin = np.linalg.inv(lin)
    except np.linalg.LinAlgError as exc:
        raise Problem(422, tr("节点变换不可逆，无法应用形状微调"), code="INVALID_GLB") from exc

    out: list[_PrimData] = []
    for p_idx, prim in enumerate(mesh.get("primitives") or []):
        if not isinstance(prim, dict) or prim.get("mode", 4) != 4:
            continue
        attrs = prim.get("attributes") or {}
        if "POSITION" not in attrs:
            continue
        local_pos = _read_accessor(doc, int(attrs["POSITION"]), "VEC3")
        world_pos = local_pos @ lin.T + trans

        indexed = "indices" in prim and prim["indices"] is not None
        if indexed:
            raw_idx, idx_acc = _read_accessor_raw(doc, int(prim["indices"]), "SCALAR")
            if idx_acc["componentType"] not in (5121, 5123, 5125) or idx_acc.get("normalized"):
                raise Problem(422, tr("GLB 三角形索引必须是无符号整数"), code="INVALID_GLB")
            idx_flat = raw_idx.astype(np.int64).reshape(-1)
            if len(idx_flat) < 3 or len(idx_flat) % 3 != 0 or int(idx_flat.max()) >= len(local_pos):
                raise Problem(422, tr("GLB 三角形索引无效"), code="INVALID_GLB")
            faces = idx_flat.reshape(-1, 3)
        else:
            usable = (len(local_pos) // 3) * 3
            if usable < 3:
                continue
            faces = np.arange(usable, dtype=np.int64).reshape(-1, 3)

        local_normals: np.ndarray | None = None
        world_normals: np.ndarray | None = None
        if "NORMAL" in attrs:
            local_normals = _unit_rows(_read_accessor(doc, int(attrs["NORMAL"]), "VEC3"))
            if len(local_normals) == len(local_pos):
                world_normals = _unit_rows(local_normals @ inv_lin)
            else:
                local_normals = None

        extra_attrs: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        for attr_key, acc_id in attrs.items():
            if attr_key in ("POSITION", "NORMAL"):
                continue
            raw_attr, acc_meta = _read_accessor_raw(doc, int(acc_id))
            extra_attrs[attr_key] = (raw_attr, dict(acc_meta))

        out.append(
            _PrimData(
                prim_idx=p_idx,
                prim=prim,
                local_pos=local_pos,
                world_pos=world_pos,
                faces=faces,
                indexed=indexed,
                local_normals=local_normals,
                world_normals=world_normals,
                extra_attrs=extra_attrs,
            )
        )
    return out


def _commit_primitives(doc: _GlbDoc, prims: list[_PrimData]) -> None:
    acc_refs, bv_refs = _accessor_and_bv_refs(doc.gltf)
    accessors = doc.gltf.setdefault("accessors", [])
    views = doc.gltf.setdefault("bufferViews", [])
    bv_replacements: dict[int, bytes] = {}
    deferred_appends: list[tuple[int, bytes, int | None]] = []

    def schedule_write(
        existing_acc: int | None,
        payload: bytes,
        *,
        count: int,
        comp_type: int,
        acc_type: str,
        target: int,
        normalized: bool = False,
        bounds: tuple[list[float], list[float]] | None = None,
    ) -> int:
        if existing_acc is not None and 0 <= existing_acc < len(accessors):
            acc = accessors[existing_acc]
            bv_idx = acc.get("bufferView")
            if (
                acc_refs.get(existing_acc, 0) == 1
                and isinstance(bv_idx, int)
                and 0 <= bv_idx < len(views)
                and bv_refs.get(bv_idx, 0) == 1
                and bv_idx not in bv_replacements
                and int(acc.get("byteOffset", 0)) == 0
                and not views[bv_idx].get("byteStride")
            ):
                bv_replacements[bv_idx] = payload
                acc["componentType"] = comp_type
                acc["count"] = count
                acc["type"] = acc_type
                if normalized:
                    acc["normalized"] = True
                else:
                    acc.pop("normalized", None)
                if bounds is not None:
                    acc["min"], acc["max"] = bounds
                else:
                    acc.pop("min", None)
                    acc.pop("max", None)
                return existing_acc

        new_acc: dict[str, Any] = {
            "bufferView": -1,
            "componentType": comp_type,
            "count": count,
            "type": acc_type,
        }
        if normalized:
            new_acc["normalized"] = True
        if bounds is not None:
            new_acc["min"], new_acc["max"] = bounds
        new_acc_idx = len(accessors)
        accessors.append(new_acc)
        deferred_appends.append((new_acc_idx, payload, target))
        return new_acc_idx

    for pd in prims:
        attrs = pd.prim["attributes"]
        if pd.pos_dirty or pd.topology_dirty:
            pos_f32 = np.ascontiguousarray(pd.local_pos, dtype="<f4")
            bounds = (pos_f32.min(axis=0).tolist(), pos_f32.max(axis=0).tolist())
            attrs["POSITION"] = schedule_write(
                int(attrs["POSITION"]),
                pos_f32.tobytes(),
                count=len(pos_f32),
                comp_type=5126,
                acc_type="VEC3",
                target=34962,
                bounds=bounds,
            )
        if (pd.normal_dirty or pd.topology_dirty) and pd.local_normals is not None:
            nrm_f32 = np.ascontiguousarray(_unit_rows(pd.local_normals), dtype="<f4")
            existing_nrm = int(attrs["NORMAL"]) if "NORMAL" in attrs else None
            attrs["NORMAL"] = schedule_write(
                existing_nrm,
                nrm_f32.tobytes(),
                count=len(nrm_f32),
                comp_type=5126,
                acc_type="VEC3",
                target=34962,
            )
        if pd.topology_dirty:
            for attr_key, (raw_arr, acc_meta) in pd.extra_attrs.items():
                comp_type = int(acc_meta["componentType"])
                dtype_str = _COMPONENT_INFO[comp_type][0]
                arr_c = np.ascontiguousarray(raw_arr, dtype=dtype_str)
                attrs[attr_key] = schedule_write(
                    int(attrs[attr_key]) if attr_key in attrs else None,
                    arr_c.tobytes(),
                    count=len(arr_c),
                    comp_type=comp_type,
                    acc_type=str(acc_meta["type"]),
                    target=34962,
                    normalized=bool(acc_meta.get("normalized", False)),
                )
            flat_idx = pd.faces.reshape(-1)
            max_idx = int(flat_idx.max()) if len(flat_idx) else 0
            if max_idx < 65535:
                idx_arr = np.ascontiguousarray(flat_idx, dtype="<u2")
                idx_comp = 5123
            else:
                idx_arr = np.ascontiguousarray(flat_idx, dtype="<u4")
                idx_comp = 5125
            existing_idx = int(pd.prim["indices"]) if pd.indexed and "indices" in pd.prim else None
            pd.prim["indices"] = schedule_write(
                existing_idx,
                idx_arr.tobytes(),
                count=len(idx_arr),
                comp_type=idx_comp,
                acc_type="SCALAR",
                target=34963,
            )
            pd.indexed = True

    edits._apply_buffer_replacements(doc, bv_replacements)
    for new_acc_idx, payload, target in deferred_appends:
        bv_idx = _append_buffer_view(doc, payload, target=target)
        accessors[new_acc_idx]["bufferView"] = bv_idx


# ---------------------------------------------------------------------------
# Welded geometry helpers
# ---------------------------------------------------------------------------


@dataclass
class _WeldedMesh:
    points: np.ndarray  # (W, 3) model-space welded vertex positions
    weld_eps: float
    part_extent: float
    prim_offsets: list[int]  # vertex offset per prim into concatenated render arrays
    render_to_weld: np.ndarray  # (R,) -> welded id
    faces_render: np.ndarray  # (F, 3) global render vertex indices
    faces_weld: np.ndarray  # (F, 3) welded vertex indices
    face_prim: np.ndarray  # (F,) prim index in prims list
    face_local_idx: np.ndarray  # (F,) triangle index within prim


def _weld_mesh(prims: list[_PrimData]) -> _WeldedMesh:
    pts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    face_prim_list: list[np.ndarray] = []
    face_local_list: list[np.ndarray] = []
    prim_offsets: list[int] = []
    cursor = 0
    for p_i, pd in enumerate(prims):
        prim_offsets.append(cursor)
        pts_list.append(pd.world_pos)
        faces_list.append(pd.faces + cursor)
        face_prim_list.append(np.full(len(pd.faces), p_i, dtype=np.int64))
        face_local_list.append(np.arange(len(pd.faces), dtype=np.int64))
        cursor += len(pd.world_pos)

    all_pts = np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float64)
    all_faces = np.vstack(faces_list) if faces_list else np.zeros((0, 3), dtype=np.int64)
    face_prim = np.concatenate(face_prim_list) if face_prim_list else np.zeros(0, dtype=np.int64)
    face_local = np.concatenate(face_local_list) if face_local_list else np.zeros(0, dtype=np.int64)

    if len(all_pts) == 0:
        return _WeldedMesh(
            points=all_pts,
            weld_eps=1e-6,
            part_extent=0.0,
            prim_offsets=prim_offsets,
            render_to_weld=np.zeros(0, dtype=np.int64),
            faces_render=all_faces,
            faces_weld=all_faces,
            face_prim=face_prim,
            face_local_idx=face_local,
        )

    part_extent = float(np.ptp(all_pts, axis=0).max())
    weld_eps = max(part_extent * 1e-5, 1e-6)
    quant = np.rint(all_pts / weld_eps).astype(np.int64)
    _, first_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel().astype(np.int64)
    w_pts = all_pts[first_idx].copy()
    return _WeldedMesh(
        points=w_pts,
        weld_eps=weld_eps,
        part_extent=part_extent,
        prim_offsets=prim_offsets,
        render_to_weld=inv,
        faces_render=all_faces,
        faces_weld=inv[all_faces],
        face_prim=face_prim,
        face_local_idx=face_local,
    )


def _face_normals_and_areas(
    points: np.ndarray,
    faces: np.ndarray,
    det_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    cross = np.cross(b - a, c - a) * det_sign
    norm = np.linalg.norm(cross, axis=1)
    unit = np.where(norm[:, None] > 1e-12, cross / np.maximum(norm[:, None], 1e-12), 0.0)
    return unit, 0.5 * norm


def _welded_sculpt_normals(prims: list[_PrimData], welded: _WeldedMesh, det_sign: float) -> np.ndarray:
    n_w = len(welded.points)
    accum = np.zeros((n_w, 3), dtype=np.float64)
    has_any_authored = False
    for p_i, pd in enumerate(prims):
        if pd.world_normals is None:
            continue
        has_any_authored = True
        off = welded.prim_offsets[p_i]
        w_ids = welded.render_to_weld[off : off + len(pd.world_pos)]
        np.add.at(accum, w_ids, pd.world_normals)

    # Fill missing or cancelled normals from area-weighted geometric face normals.
    lengths = np.linalg.norm(accum, axis=1)
    need_geom = (lengths < 1e-6) if has_any_authored else np.ones(n_w, dtype=bool)
    if need_geom.any() and len(welded.faces_weld):
        fn, areas = _face_normals_and_areas(welded.points, welded.faces_weld, det_sign)
        weighted = fn * np.maximum(areas, 1e-12)[:, None]
        geom_acc = np.zeros((n_w, 3), dtype=np.float64)
        for col in range(3):
            np.add.at(geom_acc, welded.faces_weld[:, col], weighted)
        accum[need_geom] = geom_acc[need_geom]
    return _unit_rows(accum)


def _recompute_affected_local_normals(pd: _PrimData, moved_verts: np.ndarray) -> None:
    if pd.local_normals is None or len(pd.faces) == 0 or not moved_verts.any():
        return
    affected_tris = moved_verts[pd.faces].any(axis=1)
    if not affected_tris.any():
        return
    affected_verts = np.zeros(len(pd.local_pos), dtype=bool)
    affected_verts[pd.faces[affected_tris].ravel()] = True

    a, b, c = pd.local_pos[pd.faces[:, 0]], pd.local_pos[pd.faces[:, 1]], pd.local_pos[pd.faces[:, 2]]
    cross = np.cross(b - a, c - a)
    acc = np.zeros_like(pd.local_normals)
    for col in range(3):
        np.add.at(acc, pd.faces[:, col], cross)
    lengths = np.linalg.norm(acc, axis=1)
    valid = affected_verts & (lengths > 1e-12)
    if valid.any():
        new_nrm = pd.local_normals.copy()
        new_nrm[valid] = acc[valid] / lengths[valid, None]
        pd.local_normals = new_nrm
        pd.normal_dirty = True


# ---------------------------------------------------------------------------
# Sculpt operations (inflate, deflate, smooth, thicken, thin)
# ---------------------------------------------------------------------------


def _smooth_falloff(dist: np.ndarray, radius: float) -> np.ndarray:
    t = np.clip(dist / float(radius), 0.0, 1.0)
    return np.where(dist < radius, 1.0 - (3.0 * t * t - 2.0 * t * t * t), 0.0)


def _directional_half_thickness(
    welded_pts: np.ndarray,
    normals: np.ndarray,
    active_ids: np.ndarray,
    part_extent: float,
    fallback: float,
) -> np.ndarray:
    out = np.empty(len(active_ids), dtype=np.float64)
    min_valid = max(part_extent * 1e-4, 1e-6)
    for start in range(0, len(active_ids), 256):
        chunk_ids = active_ids[start : start + 256]
        n_chunk = normals[chunk_ids]  # (B, 3)
        proj = welded_pts @ n_chunk.T  # (W, B)
        half_span = 0.5 * (proj.max(axis=0) - proj.min(axis=0))
        out[start : start + len(chunk_ids)] = np.where(half_span >= min_valid, half_span, fallback)
    return out


def _welded_adjacency(n_w: int, faces_weld: np.ndarray) -> list[list[int]]:
    adj_sets: list[set[int]] = [set() for _ in range(n_w)]
    for i0, i1, i2 in faces_weld.tolist():
        if i0 != i1:
            adj_sets[i0].add(i1)
            adj_sets[i1].add(i0)
        if i1 != i2:
            adj_sets[i1].add(i2)
            adj_sets[i2].add(i1)
        if i2 != i0:
            adj_sets[i2].add(i0)
            adj_sets[i0].add(i2)
    return [sorted(s) for s in adj_sets]


def _apply_sculpt_op(
    doc: _GlbDoc,
    mesh_idx: int,
    world_mat: np.ndarray,
    op: dict[str, Any],
) -> float:
    prims = _read_mesh_primitives(doc, mesh_idx, world_mat)
    if not prims:
        return 0.0
    welded = _weld_mesh(prims)
    if len(welded.points) == 0:
        return 0.0

    lin = world_mat[:3, :3]
    trans = world_mat[:3, 3]
    det_sign = -1.0 if float(np.linalg.det(lin)) < 0.0 else 1.0
    inv_lin = np.linalg.inv(lin)

    region = op["target"]["region"]
    center = np.asarray(region["center"], dtype=np.float64)
    radius = float(region["radius"])
    mode = str(op["params"]["mode"])
    amount = float(op["params"]["amount"])

    dist = np.linalg.norm(welded.points - center[None, :], axis=1)
    weights = _smooth_falloff(dist, radius)
    active_ids = np.flatnonzero(weights > 0.0)
    if len(active_ids) == 0 or amount == 0.0:
        return 0.0

    new_w_pts = welded.points.copy()
    if mode in ("inflate", "deflate"):
        normals = _welded_sculpt_normals(prims, welded, det_sign)
        sign = 1.0 if mode == "inflate" else -1.0
        scale = sign * amount * (radius * SCULPT_DISPLACEMENT_SCALE)
        new_w_pts[active_ids] = welded.points[active_ids] + (weights[active_ids] * scale)[:, None] * normals[active_ids]
    elif mode in ("thicken", "thin"):
        normals = _welded_sculpt_normals(prims, welded, det_sign)
        sign = 1.0 if mode == "thicken" else -1.0
        half_thick = _directional_half_thickness(
            welded.points,
            normals,
            active_ids,
            welded.part_extent,
            fallback=0.25 * radius,
        )
        disp = (sign * amount * THICK_SCALE_FACTOR) * weights[active_ids] * half_thick
        new_w_pts[active_ids] = welded.points[active_ids] + disp[:, None] * normals[active_ids]
    else:
        # Laplacian smoothing (amount > 0) or mild unsharp enhancement (amount < 0) inside the region.
        adj = _welded_adjacency(len(welded.points), welded.faces_weld)
        if amount > 0.0:
            step_rate = 0.5 * amount
            n_iters = SMOOTH_ITERATIONS
        else:
            step_rate = 0.25 * amount
            n_iters = 1
        cur = welded.points.copy()
        for _ in range(n_iters):
            nxt = cur.copy()
            for wid in active_ids.tolist():
                nbs = adj[wid]
                if not nbs:
                    continue
                avg = cur[nbs].mean(axis=0)
                nxt[wid] = cur[wid] + (step_rate * weights[wid]) * (avg - cur[wid])
            cur = nxt
        new_w_pts = cur

    delta_w = new_w_pts - welded.points
    max_disp = float(np.linalg.norm(delta_w, axis=1).max())
    if max_disp <= 1e-12:
        return 0.0

    for p_i, pd in enumerate(prims):
        off = welded.prim_offsets[p_i]
        w_ids = welded.render_to_weld[off : off + len(pd.world_pos)]
        prim_delta = delta_w[w_ids]
        moved = np.linalg.norm(prim_delta, axis=1) > 1e-12
        if not moved.any():
            continue
        pd.world_pos = pd.world_pos + prim_delta
        pd.local_pos = (pd.world_pos - trans) @ inv_lin.T
        pd.pos_dirty = True
        _recompute_affected_local_normals(pd, moved)

    _commit_primitives(doc, prims)
    return max_disp


# ---------------------------------------------------------------------------
# Edge analysis (soft_edges) & edge sharpness styles (sharp, bevel, round)
# ---------------------------------------------------------------------------


@dataclass
class _ManifoldEdge:
    w0: int
    w1: int
    fa: int  # global face index containing directed half-edge (w0 -> w1)
    fb: int  # global face index containing directed half-edge (w1 -> w0)
    dihedral_deg: float
    normal_angle_deg: float
    length: float


@dataclass
class _SoftLoop:
    loop_id: str
    ordered_verts: list[int]  # welded vertex ids; if closed, ordered_verts[-1] == ordered_verts[0]
    edge_indices: list[int]  # indices into _EdgeAnalysis.edges
    closed: bool
    length: float
    dihedral_deg: float
    normal_angle_deg: float
    center: list[float]
    points: list[list[float]]
    recommended: str
    style_counts: dict[str, int]


@dataclass
class _EdgeAnalysis:
    part_name: str
    node_idx: int
    mesh_idx: int
    world_mat: np.ndarray
    det_sign: float
    prims: list[_PrimData]
    welded: _WeldedMesh
    face_normals: np.ndarray
    face_areas: np.ndarray
    edges: list[_ManifoldEdge]
    edge_lookup: dict[tuple[int, int], int]
    loops: list[_SoftLoop]
    loops_by_id: dict[str, _SoftLoop]


def _vec_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def _edge_vertex_normal_world(
    prims: list[_PrimData],
    welded: _WeldedMesh,
    face_idx: int,
    target_w: int,
) -> np.ndarray | None:
    p_i = int(welded.face_prim[face_idx])
    pd = prims[p_i]
    if pd.world_normals is None:
        return None
    tri_idx = int(welded.face_local_idx[face_idx])
    off = welded.prim_offsets[p_i]
    for slot in range(3):
        r_v = int(pd.faces[tri_idx, slot])
        if int(welded.render_to_weld[off + r_v]) == target_w:
            return pd.world_normals[r_v]
    return None


def _chain_edge_loops(
    edge_ids: list[int],
    edges: list[_ManifoldEdge],
    w_pts: np.ndarray,
    *,
    collinear_only: bool = False,
) -> list[tuple[list[int], list[int], bool]]:
    """Chain undirected welded edges into ordered loops/polylines."""
    if not edge_ids:
        return []
    vert_edges: dict[int, list[int]] = {}
    for eid in edge_ids:
        me = edges[eid]
        vert_edges.setdefault(me.w0, []).append(eid)
        vert_edges.setdefault(me.w1, []).append(eid)

    # At degree-2 vertices we chain open/closed loops unless collinear_only is set;
    # at higher-degree junctions (or when counting straight crease runs) only link collinear pairs.
    pair_next: dict[tuple[int, int], int | None] = {}
    for v, inc in vert_edges.items():
        if len(inc) == 2 and not collinear_only:
            e0, e1 = inc
            pair_next[(v, e0)] = e1
            pair_next[(v, e1)] = e0
        elif len(inc) >= 2:
            dirs: dict[int, np.ndarray] = {}
            for eid in inc:
                me = edges[eid]
                other = me.w1 if me.w0 == v else me.w0
                d = w_pts[other] - w_pts[v]
                ln = float(np.linalg.norm(d))
                dirs[eid] = d / ln if ln > 1e-12 else np.zeros(3)
            candidates: list[tuple[float, int, int]] = []
            for i in range(len(inc)):
                for j in range(i + 1, len(inc)):
                    # Straight continuation through v means opposite outgoing directions (dot near -1).
                    straightness = float(-np.dot(dirs[inc[i]], dirs[inc[j]]))
                    if straightness > 0.85:
                        candidates.append((straightness, inc[i], inc[j]))
            candidates.sort(reverse=True)
            matched: set[int] = set()
            for _, ea, eb in candidates:
                if ea in matched or eb in matched:
                    continue
                matched.add(ea)
                matched.add(eb)
                pair_next[(v, ea)] = eb
                pair_next[(v, eb)] = ea

    visited: set[int] = set()
    chains: list[tuple[list[int], list[int], bool]] = []

    def other_end(eid: int, v: int) -> int:
        me = edges[eid]
        return me.w1 if me.w0 == v else me.w0

    # First trace open chains from endpoints.
    for eid in edge_ids:
        if eid in visited:
            continue
        me = edges[eid]
        for start_v in (me.w0, me.w1):
            if pair_next.get((start_v, eid)) is None:
                v_seq = [start_v]
                e_seq: list[int] = []
                cur_v = start_v
                cur_e: int | None = eid
                while cur_e is not None and cur_e not in visited:
                    visited.add(cur_e)
                    e_seq.append(cur_e)
                    nxt_v = other_end(cur_e, cur_v)
                    v_seq.append(nxt_v)
                    cur_e = pair_next.get((nxt_v, cur_e))
                    cur_v = nxt_v
                if e_seq:
                    chains.append((v_seq, e_seq, False))
                break

    # Remaining unvisited edges form closed loops.
    for eid in edge_ids:
        if eid in visited:
            continue
        me = edges[eid]
        v_seq = [me.w0]
        e_seq = []
        cur_v = me.w0
        cur_e = eid
        while cur_e is not None and cur_e not in visited:
            visited.add(cur_e)
            e_seq.append(cur_e)
            nxt_v = other_end(cur_e, cur_v)
            v_seq.append(nxt_v)
            cur_e = pair_next.get((nxt_v, cur_e))
            cur_v = nxt_v
        if e_seq:
            closed = len(v_seq) >= 4 and v_seq[0] == v_seq[-1]
            chains.append((v_seq, e_seq, closed))

    return chains


def _loop_stable_id(edge_ids: list[int], edges: list[_ManifoldEdge], w_pts: np.ndarray) -> str:
    tokens: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    for eid in edge_ids:
        me = edges[eid]
        p0 = tuple(int(round(float(v) * 10000.0)) for v in w_pts[me.w0])
        p1 = tuple(int(round(float(v) * 10000.0)) for v in w_pts[me.w1])
        tokens.append((p0, p1) if p0 <= p1 else (p1, p0))
    tokens.sort()
    digest = hashlib.sha1(json.dumps(tokens, separators=(",", ":")).encode("ascii")).hexdigest()
    return f"edge_{digest[:8]}"


def _find_bevel_patches(
    n_faces: int,
    face_normals: np.ndarray,
    face_areas: np.ndarray,
    edges: list[_ManifoldEdge],
    w_pts: np.ndarray,
) -> tuple[set[int], int]:
    """Identify narrow planar bevel strips bridging two faces at a sharp corner."""
    if n_faces == 0 or not edges:
        return set(), 0

    # Group faces into coplanar patches (connected across dihedral < PATCH_COPLANAR_DEG).
    coplanar_adj: list[list[int]] = [[] for _ in range(n_faces)]
    for me in edges:
        if me.dihedral_deg < PATCH_COPLANAR_DEG:
            coplanar_adj[me.fa].append(me.fb)
            coplanar_adj[me.fb].append(me.fa)

    patch_of_face = np.full(n_faces, -1, dtype=np.int64)
    patch_normals: list[np.ndarray] = []
    patch_areas: list[float] = []
    for f0 in range(n_faces):
        if patch_of_face[f0] != -1:
            continue
        pid = len(patch_areas)
        comp = [f0]
        patch_of_face[f0] = pid
        q = deque([f0])
        while q:
            u = q.popleft()
            for nb in coplanar_adj[u]:
                if patch_of_face[nb] == -1:
                    patch_of_face[nb] = pid
                    q.append(nb)
                    comp.append(nb)
        areas_c = face_areas[comp]
        total_area = float(areas_c.sum())
        n_sum = (face_normals[comp] * np.maximum(areas_c, 1e-12)[:, None]).sum(axis=0)
        n_len = float(np.linalg.norm(n_sum))
        patch_normals.append(n_sum / n_len if n_len > 1e-12 else face_normals[f0])
        patch_areas.append(total_area)

    # Accumulate border edges between distinct patches.
    pair_borders: dict[tuple[int, int], list[int]] = {}
    for eid, me in enumerate(edges):
        pa = int(patch_of_face[me.fa])
        pb = int(patch_of_face[me.fb])
        if pa == pb:
            continue
        key = (pa, pb) if pa < pb else (pb, pa)
        pair_borders.setdefault(key, []).append(eid)

    neighbors_of_patch: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    for (pa, pb), eids in pair_borders.items():
        total_len = sum(edges[i].length for i in eids)
        # Compute dominant border direction vector.
        ref_dir = w_pts[edges[eids[0]].w1] - w_pts[edges[eids[0]].w0]
        ref_norm = float(np.linalg.norm(ref_dir))
        ref_unit = ref_dir / ref_norm if ref_norm > 1e-12 else np.array([1.0, 0.0, 0.0])
        dir_acc = np.zeros(3, dtype=np.float64)
        for i in eids:
            d = w_pts[edges[i].w1] - w_pts[edges[i].w0]
            if float(np.dot(d, ref_unit)) < 0.0:
                d = -d
            dir_acc += d
        d_len = float(np.linalg.norm(dir_acc))
        dir_unit = dir_acc / d_len if d_len > 1e-12 else ref_unit
        neighbors_of_patch.setdefault(pa, []).append((pb, total_len, dir_unit))
        neighbors_of_patch.setdefault(pb, []).append((pa, total_len, dir_unit))

    bevel_patches: set[int] = set()
    for pid, nbs in neighbors_of_patch.items():
        if len(nbs) < 2:
            continue
        max_border = max(item[1] for item in nbs)
        long_nbs = [item for item in nbs if item[1] >= 0.25 * max_border]
        if len(long_nbs) < 2:
            continue
        n_s = patch_normals[pid]
        area_s = patch_areas[pid]
        found_bevel = False
        for i in range(len(long_nbs)):
            pa, _, dir_a = long_nbs[i]
            for j in range(i + 1, len(long_nbs)):
                pb, _, dir_b = long_nbs[j]
                if abs(float(np.dot(dir_a, dir_b))) < 0.80:
                    continue
                n_a = patch_normals[pa]
                n_b = patch_normals[pb]
                ang_ab = _vec_angle_deg(n_a, n_b)
                if ang_ab < CREASE_DIHEDRAL_DEG:
                    continue
                ang_as = _vec_angle_deg(n_a, n_s)
                ang_bs = _vec_angle_deg(n_b, n_s)
                if not (BEVEL_MIN_TRANSITION_DEG <= ang_as <= BEVEL_MAX_TRANSITION_DEG):
                    continue
                if not (BEVEL_MIN_TRANSITION_DEG <= ang_bs <= BEVEL_MAX_TRANSITION_DEG):
                    continue
                if abs((ang_as + ang_bs) - ang_ab) > 15.0:
                    continue
                if area_s < 0.45 * max(patch_areas[pa], patch_areas[pb]):
                    found_bevel = True
                    break
            if found_bevel:
                break
        if found_bevel:
            bevel_patches.add(pid)

    bevel_faces = {f_i for f_i in range(n_faces) if int(patch_of_face[f_i]) in bevel_patches}
    return bevel_faces, len(bevel_patches)


def _analyze_part_edges(doc: _GlbDoc, node_idx: int) -> _EdgeAnalysis:
    gltf = doc.gltf
    node = gltf["nodes"][node_idx]
    part_name = edits._node_name(gltf, node) or f"Node_{node_idx}"
    mesh_idx = int(node["mesh"])
    world_mat = _node_world_matrix(gltf, node_idx)
    det_sign = -1.0 if float(np.linalg.det(world_mat[:3, :3])) < 0.0 else 1.0
    prims = _read_mesh_primitives(doc, mesh_idx, world_mat)
    welded = _weld_mesh(prims)
    face_normals, face_areas = _face_normals_and_areas(welded.points, welded.faces_weld, det_sign)

    # Build manifold interior edges from directed half-edges.
    half_edges: dict[tuple[int, int], list[int]] = {}
    for f_i, (a, b, c) in enumerate(welded.faces_weld.tolist()):
        if a == b or b == c or c == a:
            continue
        for u, v in ((a, b), (b, c), (c, a)):
            half_edges.setdefault((u, v), []).append(f_i)

    undirected_seen: set[tuple[int, int]] = set()
    edges: list[_ManifoldEdge] = []
    edge_lookup: dict[tuple[int, int], int] = {}
    for (u, v), fwd in half_edges.items():
        key = (u, v) if u < v else (v, u)
        if key in undirected_seen:
            continue
        undirected_seen.add(key)
        rev = half_edges.get((v, u))
        if len(fwd) != 1 or rev is None or len(rev) != 1:
            continue
        fa, fb = fwd[0], rev[0]
        if fa == fb:
            continue
        w0, w1 = u, v
        dihedral_deg = _vec_angle_deg(face_normals[fa], face_normals[fb])
        na0 = _edge_vertex_normal_world(prims, welded, fa, w0)
        na1 = _edge_vertex_normal_world(prims, welded, fa, w1)
        nb0 = _edge_vertex_normal_world(prims, welded, fb, w0)
        nb1 = _edge_vertex_normal_world(prims, welded, fb, w1)
        if na0 is not None and na1 is not None and nb0 is not None and nb1 is not None:
            n_ang = 0.5 * (_vec_angle_deg(na0, nb0) + _vec_angle_deg(na1, nb1))
        else:
            # glTF 2.0 flat-shaded default when NORMAL is omitted.
            n_ang = dihedral_deg
        length = float(np.linalg.norm(welded.points[w1] - welded.points[w0]))
        eid = len(edges)
        edges.append(
            _ManifoldEdge(
                w0=w0,
                w1=w1,
                fa=fa,
                fb=fb,
                dihedral_deg=dihedral_deg,
                normal_angle_deg=n_ang,
                length=length,
            )
        )
        edge_lookup[key] = eid

    bevel_faces, bevel_count = _find_bevel_patches(
        len(welded.faces_weld),
        face_normals,
        face_areas,
        edges,
        welded.points,
    )

    soft_edge_ids: list[int] = []
    sharp_edge_ids: list[int] = []
    for eid, me in enumerate(edges):
        if me.fa in bevel_faces or me.fb in bevel_faces:
            continue
        if me.dihedral_deg < CREASE_DIHEDRAL_DEG:
            continue
        soft_limit = min(SOFT_NORMAL_ANGLE_DEG, 0.35 * me.dihedral_deg)
        sharp_limit = min(SHARP_NORMAL_ANGLE_DEG, 0.45 * me.dihedral_deg)
        if me.normal_angle_deg < soft_limit:
            soft_edge_ids.append(eid)
        elif me.normal_angle_deg >= sharp_limit:
            sharp_edge_ids.append(eid)
        elif me.normal_angle_deg < 0.40 * me.dihedral_deg:
            soft_edge_ids.append(eid)
        else:
            sharp_edge_ids.append(eid)

    soft_chains = _chain_edge_loops(soft_edge_ids, edges, welded.points)
    sharp_runs = _chain_edge_loops(sharp_edge_ids, edges, welded.points, collinear_only=True)

    total_sharp = len(sharp_runs)
    total_bevel = bevel_count

    loops: list[_SoftLoop] = []
    seen_ids: dict[str, int] = {}
    for v_seq, e_seq, closed in soft_chains:
        base_id = _loop_stable_id(e_seq, edges, welded.points)
        if base_id in seen_ids:
            seen_ids[base_id] += 1
            loop_id = f"{base_id}_{seen_ids[base_id]}"
        else:
            seen_ids[base_id] = 1
            loop_id = base_id

        pts_arr = welded.points[v_seq]
        total_len = sum(edges[i].length for i in e_seq)
        w_sum = max(total_len, 1e-12)
        mean_dihedral = sum(edges[i].dihedral_deg * edges[i].length for i in e_seq) / w_sum
        mean_n_ang = sum(edges[i].normal_angle_deg * edges[i].length for i in e_seq) / w_sum
        center = pts_arr[:-1].mean(axis=0) if closed else pts_arr.mean(axis=0)

        loop_edge_set = set(e_seq)
        other_soft_ids = [i for i in soft_edge_ids if i not in loop_edge_set]
        other_round = len(_chain_edge_loops(other_soft_ids, edges, welded.points, collinear_only=True))
        other_counts = {
            "sharp": total_sharp,
            "bevel": total_bevel,
            "round": other_round,
        }
        if sum(other_counts.values()) == 0:
            recommended = "sharp"
        else:
            recommended = max(
                ("sharp", "bevel", "round"),
                key=lambda style: (other_counts[style], -("sharp", "bevel", "round").index(style)),
            )

        loops.append(
            _SoftLoop(
                loop_id=loop_id,
                ordered_verts=v_seq,
                edge_indices=e_seq,
                closed=closed,
                length=total_len,
                dihedral_deg=mean_dihedral,
                normal_angle_deg=mean_n_ang,
                center=[round(float(v), 5) for v in center],
                points=[[round(float(v), 5) for v in pt] for pt in pts_arr],
                recommended=recommended,
                style_counts=other_counts,
            )
        )

    loops.sort(key=lambda item: (tuple(item.center), -round(item.length, 5), item.loop_id))
    loops_by_id = {lp.loop_id: lp for lp in loops}
    return _EdgeAnalysis(
        part_name=part_name,
        node_idx=node_idx,
        mesh_idx=mesh_idx,
        world_mat=world_mat,
        det_sign=det_sign,
        prims=prims,
        welded=welded,
        face_normals=face_normals,
        face_areas=face_areas,
        edges=edges,
        edge_lookup=edge_lookup,
        loops=loops,
        loops_by_id=loops_by_id,
    )


def _loop_to_public_dict(part_name: str, lp: _SoftLoop) -> dict[str, Any]:
    return {
        "id": lp.loop_id,
        "part": part_name,
        "edgeCount": len(lp.edge_indices),
        "closed": lp.closed,
        "length": round(float(lp.length), 5),
        "dihedralDeg": round(float(lp.dihedral_deg), 2),
        "normalAngleDeg": round(float(lp.normal_angle_deg), 2),
        "center": list(lp.center),
        "points": [list(pt) for pt in lp.points],
        "recommended": lp.recommended,
        "styleCounts": dict(lp.style_counts),
    }


def soft_edges(glb_path: str | Path, part: str) -> list[dict[str, Any]]:
    """List blurred edge loops (high dihedral angle with smoothed normals) on `part`."""
    if not isinstance(part, str) or not part.strip():
        return []
    doc = read_glb(Path(glb_path))
    node_idx = edits._find_node_index(doc.gltf, part.strip())
    if node_idx is None:
        return []
    node = doc.gltf["nodes"][node_idx]
    mesh_idx = node.get("mesh")
    if not isinstance(mesh_idx, int) or not 0 <= mesh_idx < len(doc.gltf.get("meshes") or []):
        return []
    analysis = _analyze_part_edges(doc, node_idx)
    return [_loop_to_public_dict(analysis.part_name, lp) for lp in analysis.loops]


# ---------------------------------------------------------------------------
# Applying edge styles: sharp, round, bevel
# ---------------------------------------------------------------------------


def _append_vertex_copy(
    pd: _PrimData,
    src_v: int,
    *,
    local_pos: np.ndarray | None = None,
    local_normal: np.ndarray | None = None,
    lerp_target: tuple[int, float] | None = None,
) -> int:
    new_idx = len(pd.local_pos)
    pos_val = pd.local_pos[src_v] if local_pos is None else np.asarray(local_pos, dtype=np.float64)
    pd.local_pos = np.vstack([pd.local_pos, pos_val[None, :]])
    if pd.local_normals is not None:
        nrm_val = pd.local_normals[src_v] if local_normal is None else np.asarray(local_normal, dtype=np.float64)
        pd.local_normals = np.vstack([pd.local_normals, nrm_val[None, :]])

    for key, (arr, meta) in list(pd.extra_attrs.items()):
        comp_type = int(meta["componentType"])
        if lerp_target is not None and comp_type == 5126 and not key.startswith("JOINTS_"):
            dst_v, frac = lerp_target
            val = (1.0 - frac) * arr[src_v].astype(np.float64) + frac * arr[dst_v].astype(np.float64)
            if key == "TANGENT" and len(val) == 4:
                t_len = float(np.linalg.norm(val[:3]))
                if t_len > 1e-12:
                    val[:3] /= t_len
                val[3] = float(arr[src_v, 3])
            row = np.asarray(val, dtype=arr.dtype)
        else:
            row = arr[src_v].copy()
        new_arr = np.concatenate([arr, row[None, ...]], axis=0)
        pd.extra_attrs[key] = (new_arr, meta)

    pd.topology_dirty = True
    return new_idx


def _ensure_local_normals(prims: list[_PrimData]) -> None:
    for pd in prims:
        if pd.local_normals is not None:
            continue
        a, b, c = pd.local_pos[pd.faces[:, 0]], pd.local_pos[pd.faces[:, 1]], pd.local_pos[pd.faces[:, 2]]
        cross = np.cross(b - a, c - a)
        acc = np.zeros_like(pd.local_pos)
        for col in range(3):
            np.add.at(acc, pd.faces[:, col], cross)
        pd.local_normals = _unit_rows(acc)
        pd.normal_dirty = True


def _apply_edge_sharp(doc: _GlbDoc, analysis: _EdgeAnalysis, lp: _SoftLoop) -> None:
    prims = analysis.prims
    welded = analysis.welded
    _ensure_local_normals(prims)
    loop_edge_set = set(lp.edge_indices)
    loop_verts = set(lp.ordered_verts)
    loop_faces: set[int] = set()
    for eid in lp.edge_indices:
        me = analysis.edges[eid]
        loop_faces.add(me.fa)
        loop_faces.add(me.fb)

    # Map welded vertex -> incident global face indices.
    vert_faces: dict[int, list[int]] = {w: [] for w in loop_verts}
    for f_i, (a, b, c) in enumerate(welded.faces_weld.tolist()):
        for w in (a, b, c):
            if w in vert_faces:
                vert_faces[w].append(f_i)

    # Precompute local geometric face normals per global face.
    local_fn = np.zeros((len(welded.faces_weld), 3), dtype=np.float64)
    local_area = np.zeros(len(welded.faces_weld), dtype=np.float64)
    for f_i in range(len(welded.faces_weld)):
        p_i = int(welded.face_prim[f_i])
        tri_i = int(welded.face_local_idx[f_i])
        pd = prims[p_i]
        v0, v1, v2 = pd.local_pos[pd.faces[tri_i]]
        cr = np.cross(v1 - v0, v2 - v0)
        ln = float(np.linalg.norm(cr))
        local_area[f_i] = 0.5 * ln
        if ln > 1e-12:
            local_fn[f_i] = cr / ln

    for w in sorted(loop_verts):
        inc_faces = vert_faces[w]
        if not inc_faces:
            continue
        inc_set = set(inc_faces)
        adj: dict[int, list[int]] = {f: [] for f in inc_faces}
        for f_i in inc_faces:
            a, b, c = welded.faces_weld[f_i].tolist()
            for u, v in ((a, b), (b, c), (c, a)):
                if w not in (u, v):
                    continue
                key = (u, v) if u < v else (v, u)
                eid = analysis.edge_lookup.get(key)
                if eid is None or eid in loop_edge_set:
                    continue
                me = analysis.edges[eid]
                # Preserve existing sharp splits at adjacent edges; only connect previously smooth edges.
                if me.normal_angle_deg >= 20.0:
                    continue
                nb = me.fb if me.fa == f_i else me.fa
                if nb in inc_set and nb != f_i:
                    adj[f_i].append(nb)

        visited: set[int] = set()
        fans: list[list[int]] = []
        for f0 in inc_faces:
            if f0 in visited:
                continue
            comp = [f0]
            visited.add(f0)
            q = deque([f0])
            while q:
                u = q.popleft()
                for nb in adj[u]:
                    if nb not in visited:
                        visited.add(nb)
                        q.append(nb)
                        comp.append(nb)
            fans.append(comp)

        # Split shared render vertices between distinct fans and assign each affected fan its geometric normal.
        used_render_by_prim: dict[int, set[int]] = {}
        for fan in fans:
            if not any(f in loop_faces for f in fan):
                # Record untouched fans' render vertices so an affected fan won't overwrite them in place.
                for f_i in fan:
                    p_i = int(welded.face_prim[f_i])
                    tri_i = int(welded.face_local_idx[f_i])
                    pd = prims[p_i]
                    for slot in range(3):
                        if int(welded.faces_weld[f_i, slot]) == w:
                            used_render_by_prim.setdefault(p_i, set()).add(int(pd.faces[tri_i, slot]))
                continue

            n_acc = (local_fn[fan] * np.maximum(local_area[fan], 1e-12)[:, None]).sum(axis=0)
            n_len = float(np.linalg.norm(n_acc))
            fan_nrm = n_acc / n_len if n_len > 1e-12 else local_fn[fan[0]]

            remap_in_fan: dict[tuple[int, int], int] = {}
            for f_i in fan:
                p_i = int(welded.face_prim[f_i])
                tri_i = int(welded.face_local_idx[f_i])
                pd = prims[p_i]
                used_set = used_render_by_prim.setdefault(p_i, set())
                for slot in range(3):
                    if int(welded.faces_weld[f_i, slot]) != w:
                        continue
                    old_rv = int(pd.faces[tri_i, slot])
                    rk = (p_i, old_rv)
                    if rk in remap_in_fan:
                        new_rv = remap_in_fan[rk]
                    elif old_rv in used_set:
                        new_rv = _append_vertex_copy(pd, old_rv, local_normal=fan_nrm)
                        remap_in_fan[rk] = new_rv
                    else:
                        pd.local_normals[old_rv] = fan_nrm
                        pd.normal_dirty = True
                        new_rv = old_rv
                        remap_in_fan[rk] = new_rv
                        used_set.add(old_rv)
                    if new_rv != old_rv:
                        pd.faces[tri_i, slot] = new_rv
                        pd.topology_dirty = True

    _commit_primitives(doc, prims)


def _apply_edge_round(doc: _GlbDoc, analysis: _EdgeAnalysis, lp: _SoftLoop) -> None:
    prims = analysis.prims
    welded = analysis.welded
    _ensure_local_normals(prims)
    loop_verts = set(lp.ordered_verts)
    loop_faces: set[int] = set()
    for eid in lp.edge_indices:
        me = analysis.edges[eid]
        loop_faces.add(me.fa)
        loop_faces.add(me.fb)

    for w in sorted(loop_verts):
        n_acc = np.zeros(3, dtype=np.float64)
        targets: list[tuple[int, int]] = []
        for f_i in loop_faces:
            p_i = int(welded.face_prim[f_i])
            tri_i = int(welded.face_local_idx[f_i])
            pd = prims[p_i]
            v0, v1, v2 = pd.local_pos[pd.faces[tri_i]]
            cr = np.cross(v1 - v0, v2 - v0)
            for slot in range(3):
                if int(welded.faces_weld[f_i, slot]) == w:
                    n_acc += cr
                    targets.append((p_i, int(pd.faces[tri_i, slot])))
        n_len = float(np.linalg.norm(n_acc))
        if n_len <= 1e-12:
            continue
        avg_n = n_acc / n_len
        for p_i, rv in set(targets):
            prims[p_i].local_normals[rv] = avg_n
            prims[p_i].normal_dirty = True

    _commit_primitives(doc, prims)


def _tri_other_vertex(tri_w: np.ndarray, a: int, b: int) -> int:
    for v in tri_w.tolist():
        if v != a and v != b:
            return v
    return a


def _walk_ccw_fan_around_vertex(
    w: int,
    start_face: int,
    start_spoke: int,
    stop_face: int,
    welded_faces: np.ndarray,
    directed_edge_face: dict[tuple[int, int], int],
) -> tuple[list[int], list[int], bool]:
    """Walk triangles CCW around `w` starting at `start_face = (w, start_spoke, u1)` up to `stop_face`.

    Returns `(faces_in_fan, spokes, closed_to_stop)` where `spokes[r]` is the entry spoke of `faces_in_fan[r]`.
    """
    fan_faces = [start_face]
    spokes = [start_spoke]
    seen = {start_face}
    cur_f = start_face
    cur_spoke = start_spoke
    while cur_f != stop_face:
        nxt_spoke = _tri_other_vertex(welded_faces[cur_f], w, cur_spoke)
        spokes.append(nxt_spoke)
        nxt_f = directed_edge_face.get((w, nxt_spoke))
        if nxt_f is None or nxt_f in seen:
            return fan_faces, spokes, False
        seen.add(nxt_f)
        fan_faces.append(nxt_f)
        cur_f = nxt_f
        cur_spoke = nxt_spoke
    spokes.append(_tri_other_vertex(welded_faces[cur_f], w, cur_spoke))
    return fan_faces, spokes, True


def _apply_edge_bevel(
    doc: _GlbDoc,
    analysis: _EdgeAnalysis,
    lp: _SoftLoop,
    *,
    width_scale: float = 1.0,
) -> float:
    prims = analysis.prims
    welded = analysis.welded
    _ensure_local_normals(prims)
    lin = analysis.world_mat[:3, :3]
    trans = analysis.world_mat[:3, 3]
    inv_lin = np.linalg.inv(lin)

    # Directed half-edge (u -> v) -> global face index.
    directed_face: dict[tuple[int, int], int] = {}
    for f_i, (a, b, c) in enumerate(welded.faces_weld.tolist()):
        if a == b or b == c or c == a:
            continue
        directed_face[(a, b)] = f_i
        directed_face[(b, c)] = f_i
        directed_face[(c, a)] = f_i

    verts = lp.ordered_verts
    n_segs = len(verts) - 1
    if n_segs <= 0:
        return 0.0

    # Gather segment info oriented consistently along (verts[k] -> verts[k+1]):
    # fa contains (u -> v) (Side A / left), fb contains (v -> u) (Side B / right).
    seg_info: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
    min_adj_len = float("inf")
    for k in range(n_segs):
        u, v = verts[k], verts[k + 1]
        fa = directed_face.get((u, v))
        fb = directed_face.get((v, u))
        if fa is None or fb is None:
            return 0.0
        t_vec = welded.points[v] - welded.points[u]
        t_len = float(np.linalg.norm(t_vec))
        if t_len <= 1e-12:
            return 0.0
        t_unit = t_vec / t_len
        # Inward direction along face A perpendicular to (u -> v), accounting for reflected transforms.
        d_a = np.cross(analysis.face_normals[fa], t_unit) * analysis.det_sign
        d_a_len = float(np.linalg.norm(d_a))
        d_a = d_a / d_a_len if d_a_len > 1e-12 else np.zeros(3)
        # Inward direction along face B perpendicular to (v -> u), accounting for reflected transforms.
        d_b = np.cross(analysis.face_normals[fb], -t_unit) * analysis.det_sign
        d_b_len = float(np.linalg.norm(d_b))
        d_b = d_b / d_b_len if d_b_len > 1e-12 else np.zeros(3)
        seg_info.append((u, v, fa, fb, d_a, d_b))

        # Bound bevel width by adjacent non-loop edge lengths so triangles never fold.
        for f_i in (fa, fb):
            opp = _tri_other_vertex(welded.faces_weld[f_i], u, v)
            for end_w in (u, v):
                ln = float(np.linalg.norm(welded.points[opp] - welded.points[end_w]))
                if ln > 1e-9:
                    min_adj_len = min(min_adj_len, ln)

    base_ref = min(welded.part_extent, max(lp.length, 1e-6))
    delta = BEVEL_WIDTH_FRACTION * max(0.1, float(width_scale)) * max(base_ref, 1e-6)
    if math.isfinite(min_adj_len):
        delta = min(delta, 0.28 * min_adj_len)
    if delta <= 1e-9:
        return 0.0

    # Unique loop vertices to split into Side A and Side B positions.
    unique_loop_verts = verts[:-1] if lp.closed else verts
    n_u = len(unique_loop_verts)

    pos_a_world: dict[int, np.ndarray] = {}
    pos_b_world: dict[int, np.ndarray] = {}
    lerp_a_hint: dict[int, tuple[int, float]] = {}
    lerp_b_hint: dict[int, tuple[int, float]] = {}
    side_a_faces: dict[int, set[int]] = {w: set() for w in unique_loop_verts}
    side_b_faces: dict[int, set[int]] = {w: set() for w in unique_loop_verts}
    # Wedge caps at open endpoints: (w, spoke_u, cap_prim_idx, cap_face_ref, end_is_start)
    wedges: list[tuple[int, int, int, int, bool]] = []

    def miter_offset(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
        s = d1 + d2
        s_norm = float(np.linalg.norm(s))
        if s_norm < 1e-6:
            return delta * d1
        denom = max(float(np.dot(s, d1)), 0.35)
        vec = (delta / denom) * s
        max_len = 2.0 * delta
        v_len = float(np.linalg.norm(vec))
        return vec * (max_len / v_len) if v_len > max_len else vec

    def slide_along_spoke(w: int, spoke_w: int, fallback_dir: np.ndarray) -> tuple[np.ndarray, float]:
        edge_v = welded.points[spoke_w] - welded.points[w]
        e_len = float(np.linalg.norm(edge_v))
        if e_len <= 1e-9:
            return welded.points[w] + delta * fallback_dir, 0.0
        e_unit = edge_v / e_len
        proj = float(np.dot(e_unit, fallback_dir))
        if proj > 0.25:
            step = min(delta / proj, 0.32 * e_len)
        else:
            step = min(delta, 0.32 * e_len)
        return welded.points[w] + step * e_unit, step / e_len

    for idx_u, w in enumerate(unique_loop_verts):
        is_interior = lp.closed or (0 < idx_u < n_u - 1)
        if is_interior:
            prev_seg = seg_info[(idx_u - 1) % n_segs]
            next_seg = seg_info[idx_u % n_segs]
            w_prev, _, fa_prev, fb_prev, da_prev, db_prev = prev_seg
            _, w_next, fa_next, fb_next, da_next, db_next = next_seg

            pos_a_world[w] = welded.points[w] + miter_offset(da_prev, da_next)
            pos_b_world[w] = welded.points[w] + miter_offset(db_prev, db_next)

            # Side A fan walks CCW around w from fa_next (spoke w_next) to fa_prev (spoke w_prev).
            fan_a, _, _ = _walk_ccw_fan_around_vertex(
                w, fa_next, w_next, fa_prev, welded.faces_weld, directed_face
            )
            # Side B fan walks CCW around w from fb_prev (spoke w_prev) to fb_next (spoke w_next).
            fan_b, _, _ = _walk_ccw_fan_around_vertex(
                w, fb_prev, w_prev, fb_next, welded.faces_weld, directed_face
            )
            side_a_faces[w].update(fan_a)
            side_b_faces[w].update(fan_b)
        else:
            is_start = idx_u == 0
            if is_start:
                _, w_other, fa, fb, d_a, d_b = seg_info[0]
                fan, spokes, closed_fan = _walk_ccw_fan_around_vertex(
                    w, fa, w_other, fb, welded.faces_weld, directed_face
                )
            else:
                w_other, _, fa, fb, d_a, d_b = seg_info[-1]
                # Walk CCW around end vertex w starting at fb (spoke w_other) to fa.
                fan, spokes, closed_fan = _walk_ccw_fan_around_vertex(
                    w, fb, w_other, fa, welded.faces_weld, directed_face
                )

            if closed_fan and len(fan) >= 3:
                k = len(fan)
                # Find the first spoke where the plane leaves fan[0] and last spoke before fan[-1].
                n_first = analysis.face_normals[fan[0]]
                n_last = analysis.face_normals[fan[-1]]
                r0 = 1
                while r0 < k - 1 and _vec_angle_deg(n_first, analysis.face_normals[fan[r0]]) < PATCH_COPLANAR_DEG:
                    r0 += 1
                r1 = k - 1
                while r1 > r0 and _vec_angle_deg(n_last, analysis.face_normals[fan[r1 - 1]]) < PATCH_COPLANAR_DEG:
                    r1 -= 1
                m = (r0 + r1) // 2
                first_half = fan[:m]
                second_half = fan[m:]
                spoke_first = spokes[r0]
                spoke_second = spokes[r1]
                spoke_mid = spokes[m]
                cap_ref_face = fan[r0] if r0 < k - 1 else fan[max(0, m - 1)]
                cap_prim = int(welded.face_prim[cap_ref_face])

                if is_start:
                    side_a_faces[w].update(first_half)
                    side_b_faces[w].update(second_half)
                    pa, fa_frac = slide_along_spoke(w, spoke_first, d_a)
                    pb, fb_frac = slide_along_spoke(w, spoke_second, d_b)
                    pos_a_world[w], pos_b_world[w] = pa, pb
                    lerp_a_hint[w] = (spoke_first, fa_frac)
                    lerp_b_hint[w] = (spoke_second, fb_frac)
                    wedges.append((w, spoke_mid, cap_prim, cap_ref_face, True))
                else:
                    side_b_faces[w].update(first_half)
                    side_a_faces[w].update(second_half)
                    pb, fb_frac = slide_along_spoke(w, spoke_first, d_b)
                    pa, fa_frac = slide_along_spoke(w, spoke_second, d_a)
                    pos_a_world[w], pos_b_world[w] = pa, pb
                    lerp_a_hint[w] = (spoke_second, fa_frac)
                    lerp_b_hint[w] = (spoke_first, fb_frac)
                    wedges.append((w, spoke_mid, cap_prim, cap_ref_face, False))
            else:
                # Open mesh boundary at endpoint: inset without adding a cap wedge.
                side_a_faces[w].add(fa)
                side_b_faces[w].add(fb)
                pos_a_world[w] = welded.points[w] + delta * d_a
                pos_b_world[w] = welded.points[w] + delta * d_b

    pos_a_local = {w: (p - trans) @ inv_lin.T for w, p in pos_a_world.items()}
    pos_b_local = {w: (p - trans) @ inv_lin.T for w, p in pos_b_world.items()}
    orig_faces_by_prim = [pd.faces.copy() for pd in prims]

    def find_orig_render_vertex(p_i: int, face_global: int, target_w: int) -> int | None:
        tri_i = int(welded.face_local_idx[face_global])
        orig_f = orig_faces_by_prim[p_i]
        for slot in range(3):
            if int(welded.faces_weld[face_global, slot]) == target_w:
                return int(orig_f[tri_i, slot])
        return None

    # Helper to find a render vertex for lerp target spoke inside primitive p_i.
    def find_spoke_rv(p_i: int, w: int, spoke_w: int) -> int | None:
        pd = prims[p_i]
        off = welded.prim_offsets[p_i]
        w_ids = welded.render_to_weld[off : off + len(pd.world_pos)]
        matches = np.flatnonzero(w_ids == spoke_w)
        return int(matches[0]) if len(matches) else None

    # Cache created render vertices per (prim, orig_rv, side) so faces stay welded on each side,
    # while leaving untouched faces' original vertices unmodified.
    created_side_rv: dict[tuple[int, int, str], int] = {}
    cap_rv_lookup: dict[tuple[int, int, str], int] = {}

    def get_or_create_side_rv(p_i: int, orig_rv: int, w: int, side: str) -> int:
        key = (p_i, orig_rv, side)
        if key in created_side_rv:
            return created_side_rv[key]
        pd = prims[p_i]
        new_pos = pos_a_local[w] if side == "A" else pos_b_local[w]
        hint = lerp_a_hint.get(w) if side == "A" else lerp_b_hint.get(w)
        lerp_arg: tuple[int, float] | None = None
        if hint is not None and hint[1] > 0.0:
            spoke_rv = find_spoke_rv(p_i, w, hint[0])
            if spoke_rv is not None:
                lerp_arg = (spoke_rv, hint[1])
        new_rv = _append_vertex_copy(pd, orig_rv, local_pos=new_pos, lerp_target=lerp_arg)
        created_side_rv[key] = new_rv
        return new_rv

    # Rewrite incident faces to use Side A or Side B vertices.
    for w in unique_loop_verts:
        for side_label, face_set in (("A", side_a_faces[w]), ("B", side_b_faces[w])):
            for f_i in face_set:
                p_i = int(welded.face_prim[f_i])
                tri_i = int(welded.face_local_idx[f_i])
                pd = prims[p_i]
                for slot in range(3):
                    if int(welded.faces_weld[f_i, slot]) != w:
                        continue
                    orig_rv = int(pd.faces[tri_i, slot])
                    new_rv = get_or_create_side_rv(p_i, orig_rv, w, side_label)
                    pd.faces[tri_i, slot] = new_rv
                    pd.topology_dirty = True
                    cap_rv_lookup.setdefault((p_i, w, side_label), new_rv)

    # Refresh normals on the newly created Side A / Side B vertices that border the bevel strip.
    loop_border_faces = {fa for _, _, fa, _, _, _ in seg_info} | {fb for _, _, _, fb, _, _ in seg_info}
    border_nrm_acc: dict[tuple[int, int], np.ndarray] = {}
    for f_i in loop_border_faces:
        p_i = int(welded.face_prim[f_i])
        tri_i = int(welded.face_local_idx[f_i])
        pd = prims[p_i]
        v0, v1, v2 = pd.local_pos[pd.faces[tri_i]]
        cr = np.cross(v1 - v0, v2 - v0)
        for slot in range(3):
            rv = int(pd.faces[tri_i, slot])
            if int(welded.faces_weld[f_i, slot]) in pos_a_local:
                border_nrm_acc[(p_i, rv)] = border_nrm_acc.get((p_i, rv), np.zeros(3)) + cr
    for (p_i, rv), acc in border_nrm_acc.items():
        ln = float(np.linalg.norm(acc))
        if ln > 1e-12:
            prims[p_i].local_normals[rv] = acc / ln
            prims[p_i].normal_dirty = True

    # Append endpoint wedge cap triangles in the cap face's plane (preserving its original normal).
    for w, spoke_u, cap_prim, cap_ref_face, is_start in wedges:
        pd = prims[cap_prim]
        # Obtain a source render vertex on the cap face at w and at spoke_u from original faces.
        cap_orig_w = find_orig_render_vertex(cap_prim, cap_ref_face, w)
        if cap_orig_w is None:
            continue
        spoke_rv = find_orig_render_vertex(cap_prim, cap_ref_face, spoke_u)
        if spoke_rv is None:
            for f_cand in side_a_faces[w] | side_b_faces[w]:
                if int(welded.face_prim[f_cand]) == cap_prim:
                    cand_rv = find_orig_render_vertex(cap_prim, f_cand, spoke_u)
                    if cand_rv is not None:
                        spoke_rv = cand_rv
                        break
        if spoke_rv is None:
            spoke_rv = find_spoke_rv(cap_prim, w, spoke_u)
        if spoke_rv is None:
            continue

        rv_a = get_or_create_side_rv(cap_prim, cap_orig_w, w, "A")
        rv_b = get_or_create_side_rv(cap_prim, cap_orig_w, w, "B")

        # Winding: at start vertex (w0 -> w1), wedge is (w0_A, spoke_u, w0_B);
        # at end vertex (w0 -> w1), wedge is (w1_B, spoke_u, w1_A).
        wedge_tri = np.array([[rv_a, spoke_rv, rv_b] if is_start else [rv_b, spoke_rv, rv_a]], dtype=np.int64)
        pd.faces = np.vstack([pd.faces, wedge_tri])
        pd.topology_dirty = True

    # Append bevel strip quads (2 triangles per segment): (u_A, u_B, v_B, v_A).
    for u, v, fa, fb, _, _ in seg_info:
        p_i = int(welded.face_prim[fa])
        pd = prims[p_i]
        src_u_a = cap_rv_lookup.get((p_i, u, "A"), 0)
        src_v_a = cap_rv_lookup.get((p_i, v, "A"), 0)
        src_u_b = cap_rv_lookup.get((p_i, u, "B"), src_u_a)
        src_v_b = cap_rv_lookup.get((p_i, v, "B"), src_v_a)

        p_ua = pos_a_local[u]
        p_ub = pos_b_local[u]
        p_vb = pos_b_local[v]
        p_va = pos_a_local[v]
        n1 = np.cross(p_ub - p_ua, p_vb - p_ua)
        n2 = np.cross(p_vb - p_ua, p_va - p_ua)
        bn = n1 + n2
        bn_len = float(np.linalg.norm(bn))
        bevel_nrm = bn / bn_len if bn_len > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

        b_ua = _append_vertex_copy(pd, src_u_a, local_pos=p_ua, local_normal=bevel_nrm)
        b_ub = _append_vertex_copy(pd, src_u_b, local_pos=p_ub, local_normal=bevel_nrm)
        b_vb = _append_vertex_copy(pd, src_v_b, local_pos=p_vb, local_normal=bevel_nrm)
        b_va = _append_vertex_copy(pd, src_v_a, local_pos=p_va, local_normal=bevel_nrm)
        strip_tris = np.array([[b_ua, b_ub, b_vb], [b_ua, b_vb, b_va]], dtype=np.int64)
        pd.faces = np.vstack([pd.faces, strip_tris])
        pd.topology_dirty = True

    _commit_primitives(doc, prims)
    return delta


# ---------------------------------------------------------------------------
# Guard rails (reusing mesh_clearance and stage_quality)
# ---------------------------------------------------------------------------


def _extract_part_world_geometry(doc: _GlbDoc, node_idx: int) -> tuple[np.ndarray, np.ndarray, float]:
    mesh_idx = int(doc.gltf["nodes"][node_idx]["mesh"])
    world_mat = _node_world_matrix(doc.gltf, node_idx)
    prims = _read_mesh_primitives(doc, mesh_idx, world_mat)
    if not prims:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), 0.0
    pts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    off = 0
    for pd in prims:
        pts_list.append(pd.world_pos)
        faces_list.append(pd.faces + off)
        off += len(pd.world_pos)
    pts = np.vstack(pts_list)
    faces = np.vstack(faces_list)
    extent = float(np.ptp(pts, axis=0).max()) if len(pts) else 0.0
    return pts, faces, extent


def _count_self_intersections(pts: np.ndarray, faces: np.ndarray) -> int:
    """Count self-intersecting triangle pairs on one mesh using core_daemon.mesh_clearance."""
    if len(faces) < 2 or len(pts) < 4:
        return 0
    extent = float(np.ptp(pts, axis=0).max())
    if extent <= 1e-12:
        return 0
    tol = extent * 2e-6
    weld_eps = max(extent * 1e-5, 1e-6)
    _, weld = np.unique(np.rint(pts / weld_eps).astype(np.int64), axis=0, return_inverse=True)
    wfaces = weld.ravel()[faces]

    surf = SimpleNamespace(
        xyz=np.ascontiguousarray(pts, dtype=np.float64),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
        bvh=mesh_clearance._bvh(pts, faces),
    )
    still = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)])
    try:
        ci, cj, _ = mesh_clearance.crossings(surf, surf, still, tol)
    except ValueError as exc:
        logger.warning("mesh_clearance.crossings saturated on self-intersection check: %s", exc)
        return 1

    if len(ci) == 0:
        return 0
    uniq = ci < cj
    ci, cj = ci[uniq], cj[uniq]
    if len(ci) == 0:
        return 0

    wa = wfaces[ci]
    wb = wfaces[cj]
    # Count shared welded vertices per pair (shape K).
    shared_mat = wa[:, :, None] == wb[:, None, :]
    shared_count = shared_mat.any(axis=2).sum(axis=1)
    keep = shared_count < 2
    if not keep.any():
        return 0
    ci, cj = ci[keep], cj[keep]
    shared_mat = shared_mat[keep]
    shared_count = shared_count[keep]

    ta = pts[faces[ci]]
    tb = pts[faces[cj]]
    pa, ka = mesh_clearance._edge_cuts(ta, tb)
    pb, kb = mesh_clearance._edge_cuts(tb, ta)

    disjoint = shared_count == 0
    real_hit = np.zeros(len(ci), dtype=bool)
    if disjoint.any():
        real_hit[disjoint] = ka[disjoint].any(axis=1) | kb[disjoint].any(axis=1)

    one_shared = ~disjoint
    if one_shared.any():
        # For vertex-sharing triangles, verify an opposite edge cuts strictly away from the shared vertex.
        idxs = np.flatnonzero(one_shared)
        for k in idxs.tolist():
            s_slot_a = int(np.flatnonzero(shared_mat[k].any(axis=1))[0])
            s_pt = ta[k, s_slot_a]
            cut_pts: list[np.ndarray] = []
            for e_i in range(3):
                if ka[k, e_i]:
                    cut_pts.append(pa[k, e_i])
                if kb[k, e_i]:
                    cut_pts.append(pb[k, e_i])
            if any(float(np.linalg.norm(cp - s_pt)) > tol for cp in cut_pts):
                real_hit[k] = True

    return int(real_hit.sum())


def _rasterize_silhouettes_fallback(
    tris_world: np.ndarray,
    size: int,
    anchors: dict[str, tuple[np.ndarray, float]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, float]]]:
    cameras = {
        "front": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).T,
        "right": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]).T,
        "top": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]).T,
        "threeQuarter": np.array([[1.0, 0.0, -1.0], [-0.5, 1.2, -0.5]]).T,
    }
    used_anchors: dict[str, tuple[np.ndarray, float]] = {} if anchors is None else dict(anchors)
    masks: dict[str, np.ndarray] = {}
    pts = tris_world.reshape(-1, 3)
    for name, axes in cameras.items():
        basis = axes / np.linalg.norm(axes, axis=0)
        proj = pts @ basis
        if name in used_anchors:
            origin, scale_unit = used_anchors[name]
        else:
            lo = proj.min(axis=0)
            extent = proj.max(axis=0) - lo
            origin = lo + extent * 0.5
            scale_unit = 0.88 / max(float(extent.max()), 1e-10)
            used_anchors[name] = (origin, scale_unit)
        scale = scale_unit * float(size)
        screen = np.rint((proj - origin) * scale + (size - 1) * 0.5).astype(np.int32).reshape(-1, 3, 2)
        screen[:, :, 1] = (size - 1) - screen[:, :, 1]
        img = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(img)
        for tri in screen:
            poly = [(int(tri[k, 0]), int(tri[k, 1])) for k in range(3)]
            draw.polygon(poly, fill=1)
        masks[name] = np.asarray(img, dtype=np.uint8) > 0
    return masks, used_anchors


def _measure_silhouette_change(
    tris_before: np.ndarray,
    tris_after: np.ndarray,
) -> dict[str, Any]:
    empty_views = {"front": 0.0, "right": 0.0, "top": 0.0, "threeQuarter": 0.0}
    if len(tris_before) == 0 or len(tris_after) == 0:
        return {"ratio": 0.0, "meanRatio": 0.0, "byView": empty_views}
    combined = np.concatenate([tris_before, tris_after], axis=0)
    try:
        _, anchors = stage_quality._rasterize_silhouette_views(combined, SILHOUETTE_RENDER_SIZE)
        ref_masks, _ = stage_quality._rasterize_silhouette_views(tris_before, SILHOUETTE_RENDER_SIZE, anchors)
        cur_masks, _ = stage_quality._rasterize_silhouette_views(tris_after, SILHOUETTE_RENDER_SIZE, anchors)
    except ImportError:
        _, anchors = _rasterize_silhouettes_fallback(combined, SILHOUETTE_RENDER_SIZE)
        ref_masks, _ = _rasterize_silhouettes_fallback(tris_before, SILHOUETTE_RENDER_SIZE, anchors)
        cur_masks, _ = _rasterize_silhouettes_fallback(tris_after, SILHOUETTE_RENDER_SIZE, anchors)

    by_view: dict[str, float] = {}
    for view_name in ("front", "right", "top", "threeQuarter"):
        a, b = ref_masks[view_name], cur_masks[view_name]
        union = int((a | b).sum())
        diff = int((a ^ b).sum())
        by_view[view_name] = round(diff / max(1, union), 4)
    worst = max(by_view.values())
    mean_val = round(sum(by_view.values()) / len(by_view), 4)
    return {"ratio": round(float(worst), 4), "meanRatio": mean_val, "byView": by_view}


def _evaluate_guard_rails(
    before_by_part: dict[str, tuple[np.ndarray, np.ndarray, float]],
    after_by_part: dict[str, tuple[np.ndarray, np.ndarray, float]],
    max_disp_by_part: dict[str, float],
) -> tuple[dict[str, Any], list[str]]:
    notes: list[str] = []
    worst_bump_ratio = 0.0
    worst_disp = 0.0
    worst_part_size = 0.0
    total_crossings = 0
    total_new_inward = 0
    total_new_degenerate = 0
    worst_sil = {
        "ratio": 0.0,
        "meanRatio": 0.0,
        "byView": {"front": 0.0, "right": 0.0, "top": 0.0, "threeQuarter": 0.0},
    }
    per_part: dict[str, dict[str, Any]] = {}

    for part_name, (pts_before, faces_before, part_size) in before_by_part.items():
        pts_after, faces_after, _ = after_by_part[part_name]
        max_disp = float(max_disp_by_part.get(part_name, 0.0))
        bump_ratio = max_disp / max(part_size, 1e-9) if part_size > 1e-9 else 0.0
        bump_ok = bump_ratio <= MAX_BUMP_SIZE_RATIO
        if bump_ratio >= worst_bump_ratio:
            worst_bump_ratio = bump_ratio
            worst_disp = max_disp
            worst_part_size = part_size

        crossings = _count_self_intersections(pts_after, faces_after)
        topo_before = stage_quality._analyze_part_topology(pts_before, faces_before, None)
        topo_after = stage_quality._analyze_part_topology(pts_after, faces_after, None)
        new_inward = max(0, int(topo_after["inwardMask"].sum()) - int(topo_before["inwardMask"].sum()))
        new_deg = max(0, int(topo_after["degenerateMask"].sum()) - int(topo_before["degenerateMask"].sum()))
        part_self_int = (crossings > 0) or (new_inward > 0)
        total_crossings += crossings
        total_new_inward += new_inward
        total_new_degenerate += new_deg

        tris_before = pts_before[faces_before] if len(faces_before) else np.zeros((0, 3, 3), dtype=np.float64)
        tris_after = pts_after[faces_after] if len(faces_after) else np.zeros((0, 3, 3), dtype=np.float64)
        sil = _measure_silhouette_change(tris_before, tris_after)
        sil_ok = sil["ratio"] <= MAX_SILHOUETTE_CHANGE_RATIO
        if sil["ratio"] >= worst_sil["ratio"]:
            worst_sil = sil

        per_part[part_name] = {
            "bumpRatio": round(bump_ratio, 4),
            "maxDisplacement": round(max_disp, 5),
            "partSize": round(part_size, 5),
            "selfIntersects": part_self_int,
            "crossingPairs": crossings,
            "newInwardFaces": new_inward,
            "newDegenerateFaces": new_deg,
            "silhouetteChangeRatio": sil["ratio"],
        }

        if not bump_ok:
            notes.append(
                tr(
                    "部件「{part}」局部形变幅度偏大（最大位移为部件尺寸的 {pct}%）",
                    part=part_name,
                    pct=round(bump_ratio * 100.0, 1),
                )
            )
        if part_self_int:
            notes.append(
                tr(
                    "部件「{part}」形状微调后存在自相穿插（{count} 处三角面交叉），请检查并减小幅度",
                    part=part_name,
                    count=max(crossings, new_inward),
                )
            )
        if not sil_ok:
            notes.append(
                tr(
                    "部件「{part}」形状微调导致轮廓变化较大（变化率 {pct}%）",
                    part=part_name,
                    pct=round(sil["ratio"] * 100.0, 1),
                )
            )

    bump_passed = worst_bump_ratio <= MAX_BUMP_SIZE_RATIO
    self_int_flag = (total_crossings > 0) or (total_new_inward > 0)
    self_int_passed = not self_int_flag
    sil_passed = worst_sil["ratio"] <= MAX_SILHOUETTE_CHANGE_RATIO

    checks = {
        "passed": bump_passed and self_int_passed and sil_passed,
        "bumpSize": {
            "passed": bump_passed,
            "ratio": round(worst_bump_ratio, 4),
            "maxDisplacement": round(worst_disp, 5),
            "partSize": round(worst_part_size, 5),
            "threshold": MAX_BUMP_SIZE_RATIO,
        },
        "selfIntersection": {
            "passed": self_int_passed,
            "selfIntersects": self_int_flag,
            "crossingPairs": total_crossings,
            "newInwardFaces": total_new_inward,
            "newDegenerateFaces": total_new_degenerate,
        },
        "silhouetteChange": {
            "passed": sil_passed,
            "ratio": worst_sil["ratio"],
            "meanRatio": worst_sil["meanRatio"],
            "byView": worst_sil["byView"],
            "threshold": MAX_SILHOUETTE_CHANGE_RATIO,
        },
        "parts": per_part,
    }
    return checks, notes


# ---------------------------------------------------------------------------
# Op validation, normalization and public apply_shape
# ---------------------------------------------------------------------------


def clean_ops(
    raw: list[dict[str, Any]],
    *,
    node_names: set[str],
    edge_ids_by_part: Mapping[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Validate and normalize shape EditOp records; unknown parts/edges are kept with status 'reconfirm'."""
    if not isinstance(raw, list):
        raise Problem(422, tr("微调记录必须是列表"), code="INVALID_EDITS")

    known_nodes = set(node_names)
    seen_ids: set[str] = set()
    cleaned: list[dict[str, Any]] = []

    for item in raw:
        if not isinstance(item, dict):
            raise Problem(422, tr("每条微调记录必须是对象"), code="INVALID_EDIT_OP")

        raw_id = item.get("id")
        if raw_id is None:
            op_id = "edit_" + secrets.token_hex(6)
        elif isinstance(raw_id, str) and raw_id.strip():
            op_id = raw_id.strip()
        else:
            raise Problem(422, tr("微调记录的 id 必须是非空字符串"), code="INVALID_EDIT_OP")
        if op_id in seen_ids:
            raise Problem(422, tr("微调记录 ID 重复：{op_id}", op_id=op_id), code="DUPLICATE_EDIT_ID")
        seen_ids.add(op_id)

        tool = item.get("tool")
        if tool != "shape":
            raise Problem(422, tr("不支持的形状微调工具：{tool}", tool=str(tool)), code="INVALID_TOOL")

        by = item.get("by", "user")
        if by not in _VALID_BY:
            raise Problem(422, tr("微调来源必须是 user 或 agent"), code="INVALID_EDIT_OP")

        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise Problem(422, tr("enabled 必须是布尔值"), code="INVALID_EDIT_OP")

        raw_label = item.get("label", "")
        if raw_label is None:
            label = ""
        elif isinstance(raw_label, str):
            label = raw_label
        else:
            raise Problem(422, tr("label 必须是字符串"), code="INVALID_EDIT_OP")

        target = item.get("target")
        if not isinstance(target, dict):
            raise Problem(422, tr("形状微调缺少 target 对象"), code="INVALID_SHAPE_TARGET")
        part_name = target.get("part")
        if not isinstance(part_name, str) or not part_name.strip():
            raise Problem(422, tr("形状微调需要指定 target.part"), code="INVALID_SHAPE_TARGET")
        part_name = part_name.strip()

        raw_params = item.get("params")
        if not isinstance(raw_params, dict):
            raise Problem(422, tr("形状微调缺少 params 对象"), code="INVALID_SHAPE_PARAMS")
        mode = raw_params.get("mode")
        if mode not in _VALID_MODES:
            raise Problem(422, tr("不支持的形状微调模式：{mode}", mode=str(mode)), code="INVALID_SHAPE_PARAMS")

        part_known = part_name in known_nodes
        if mode in _VALID_SCULPT_MODES:
            region = target.get("region")
            if not isinstance(region, dict):
                raise Problem(422, tr("形状微调需要指定 target.region"), code="INVALID_SHAPE_TARGET")
            center = edits._clean_vec(region.get("center"), 3, "region.center")
            radius = region.get("radius")
            if not edits._is_finite_number(radius) or float(radius) <= 0.0:
                raise Problem(422, tr("形状微调区域半径 region.radius 必须是正数"), code="INVALID_SHAPE_TARGET")
            amount = raw_params.get("amount")
            if not edits._is_finite_number(amount) or not (-1.0 <= float(amount) <= 1.0):
                raise Problem(422, tr("形状微调幅度 amount 必须在 -1 到 1 之间"), code="INVALID_SHAPE_PARAMS")

            target_clean: dict[str, Any] = {
                "part": part_name,
                "region": {"center": center, "radius": float(radius)},
            }
            params_clean: dict[str, Any] = {"mode": mode, "amount": float(amount)}
            status = "ok" if part_known else "reconfirm"
        else:
            edge_id = raw_params.get("edge")
            if not isinstance(edge_id, str) or not edge_id.strip():
                raise Problem(422, tr("棱角微调需要指定 params.edge"), code="INVALID_SHAPE_PARAMS")
            edge_id = edge_id.strip()
            raw_style = raw_params.get("style")
            if raw_style is not None and raw_style not in _VALID_EDGE_STYLES:
                raise Problem(
                    422,
                    tr("不支持的棱角样式：{style}", style=str(raw_style)),
                    code="INVALID_SHAPE_PARAMS",
                )
            params_clean = {"mode": "edge", "edge": edge_id}
            if raw_style is not None:
                params_clean["style"] = raw_style
            if "amount" in raw_params and raw_params["amount"] is not None:
                amt = raw_params["amount"]
                if not edits._is_finite_number(amt) or not (0.0 < float(amt) <= 1.0):
                    raise Problem(422, tr("倒角幅度 amount 必须在 0 到 1 之间"), code="INVALID_SHAPE_PARAMS")
                params_clean["amount"] = float(amt)
            target_clean = {"part": part_name}
            if not part_known:
                status = "reconfirm"
            elif edge_ids_by_part is not None and edge_id not in edge_ids_by_part.get(part_name, set()):
                status = "reconfirm"
            else:
                status = "ok"

        cleaned.append(
            {
                "id": op_id,
                "tool": "shape",
                "by": by,
                "enabled": enabled,
                "label": label,
                "target": target_clean,
                "params": params_clean,
                "strokes": [],
                "layerPath": None,
                "status": status,
            }
        )
    return cleaned


def apply_shape(
    glb_path: str | Path,
    op: dict[str, Any] | Sequence[dict[str, Any]],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Apply one or more shape EditOps to `glb_path`, writing `out_dir/edited.glb` without modifying the source."""
    src_path = Path(glb_path)
    target_dir = Path(out_dir)
    edited_path = target_dir / "edited.glb"
    if src_path.resolve() == edited_path.resolve():
        raise Problem(422, tr("微调输出不能覆盖源模型文件"), code="INVALID_OUTPUT")

    raw_ops = [op] if isinstance(op, dict) else list(op)
    doc = read_glb(src_path)
    gltf = doc.gltf
    node_names, _ = edits._collect_targets(gltf)
    cleaned = clean_ops(raw_ops, node_names=node_names)

    applied: list[str] = []
    reconfirm: list[str] = []
    notes: list[str] = []
    before_by_part: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    edited_node_by_part: dict[str, int] = {}
    max_disp_by_part: dict[str, float] = {}

    for item in cleaned:
        if not item["enabled"]:
            continue
        part_name = item["target"]["part"]
        node_idx = edits._find_node_index(gltf, part_name) if item["status"] == "ok" else None
        if node_idx is None:
            item["status"] = "reconfirm"
            reconfirm.append(item["id"])
            notes.append(tr("未找到目标零件「{part}」，已标记为需重新确认", part=part_name))
            continue

        mesh_ref = gltf["nodes"][node_idx].get("mesh")
        if not isinstance(mesh_ref, int) or not 0 <= mesh_ref < len(gltf.get("meshes") or []):
            item["status"] = "reconfirm"
            reconfirm.append(item["id"])
            notes.append(tr("未找到目标零件「{part}」，已标记为需重新确认", part=part_name))
            continue

        mode = item["params"]["mode"]
        if mode == "edge":
            analysis = _analyze_part_edges(doc, node_idx)
            edge_id = item["params"]["edge"]
            lp = analysis.loops_by_id.get(edge_id)
            if lp is None:
                item["status"] = "reconfirm"
                reconfirm.append(item["id"])
                notes.append(
                    tr(
                        "未找到零件「{part}」上的目标棱角「{edge}」，已标记为需重新确认",
                        part=part_name,
                        edge=edge_id,
                    )
                )
                continue

            if part_name not in before_by_part:
                before_by_part[part_name] = _extract_part_world_geometry(doc, node_idx)
                edited_node_by_part[part_name] = node_idx
            _ensure_unique_node_mesh(gltf, node_idx)
            # Re-bind analysis if mesh was cloned for node isolation.
            if int(gltf["nodes"][node_idx]["mesh"]) != analysis.mesh_idx:
                analysis = _analyze_part_edges(doc, node_idx)
                lp = analysis.loops_by_id[edge_id]

            style = item["params"].get("style") or lp.recommended
            if style == "sharp":
                _apply_edge_sharp(doc, analysis, lp)
                disp = 0.0
            elif style == "bevel":
                width_scale = float(item["params"].get("amount", 1.0))
                disp = _apply_edge_bevel(doc, analysis, lp, width_scale=width_scale)
            else:
                _apply_edge_round(doc, analysis, lp)
                disp = 0.0
            max_disp_by_part[part_name] = max(max_disp_by_part.get(part_name, 0.0), disp)
            applied.append(item["id"])
        else:
            if part_name not in before_by_part:
                before_by_part[part_name] = _extract_part_world_geometry(doc, node_idx)
                edited_node_by_part[part_name] = node_idx
            mesh_idx = _ensure_unique_node_mesh(gltf, node_idx)
            world_mat = _node_world_matrix(gltf, node_idx)
            disp = _apply_sculpt_op(doc, mesh_idx, world_mat, item)
            max_disp_by_part[part_name] = max(max_disp_by_part.get(part_name, 0.0), disp)
            applied.append(item["id"])

    after_by_part = {
        part_name: _extract_part_world_geometry(doc, node_idx)
        for part_name, node_idx in edited_node_by_part.items()
    }
    checks, guard_notes = _evaluate_guard_rails(before_by_part, after_by_part, max_disp_by_part)
    notes.extend(guard_notes)

    target_dir.mkdir(parents=True, exist_ok=True)
    edited_path.write_bytes(write_glb_bytes(doc))
    return {
        "path": str(edited_path),
        "applied": applied,
        "reconfirm": reconfirm,
        "notes": notes,
        "checks": checks,
        "ops": cleaned,
    }
