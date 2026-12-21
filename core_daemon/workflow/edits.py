"""Non-destructive touch-up edits (parts, textures, joints) applied directly to GLB 2.0 assets.

Design: docs/LANGGRAPH_WORKFLOW_DESIGN.md chapter 5 and Phase 2c contract.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import struct
import tempfile
from typing import Any

import numpy as np
from PIL import Image

from .. import joints
from ..i18n import tr
from ..store import Problem

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = b"JSON"
CHUNK_BIN = b"BIN\x00"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_LAYER_DIM = 8192

_VALID_TOOLS = ("part", "texture", "joint", "shape", "bend")
# Tools that rewrite mesh data; they run after the node and texture ops, each on the previous result.
_GEOMETRY_TOOLS = ("shape", "bend")
_VALID_BY = ("user", "agent")
_VALID_STROKE_TOOLS = ("brush", "eraser", "clone")
_PART_PARAM_KEYS = frozenset({"translate", "rotate", "scale", "mirrorCopy"})
_MIRROR_X = np.diag([-1.0, 1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# Self-contained GLB 2.0 reader / writer
# ---------------------------------------------------------------------------


@dataclass
class _GlbDoc:
    gltf: dict[str, Any]
    bin_data: bytes
    has_bin: bool
    extra_chunks: list[tuple[bytes, bytes]]


def _pad4(data: bytes | bytearray, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return bytes(data)
    return bytes(data) + pad_byte * (4 - rem)


def read_glb_bytes(raw: bytes) -> _GlbDoc:
    """Parse a GLB 2.0 binary payload without altering JSON or BIN contents."""
    if len(raw) < 20:
        raise Problem(422, tr("GLB 文件过短或已损坏"), code="INVALID_GLB")
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION or total_len < 20 or total_len > len(raw):
        raise Problem(422, tr("需要有效的 glTF 2.0 二进制 GLB"), code="INVALID_GLB")

    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    if json_type != CHUNK_JSON or json_len % 4 != 0 or 20 + json_len > total_len:
        raise Problem(422, tr("GLB 的 JSON 区段无效"), code="INVALID_GLB")
    try:
        gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise Problem(422, tr("GLB 元数据无法解析"), code="INVALID_GLB") from exc
    if not isinstance(gltf, dict) or not isinstance(gltf.get("asset"), dict) or gltf["asset"].get("version") != "2.0":
        raise Problem(422, tr("缺少 glTF 2.0 资产头"), code="INVALID_GLB")

    offset = 20 + json_len
    bin_data = b""
    has_bin = False
    extra_chunks: list[tuple[bytes, bytes]] = []
    while offset < total_len:
        if offset + 8 > total_len:
            raise Problem(422, tr("GLB 数据区段不完整"), code="INVALID_GLB")
        chunk_len, chunk_type = struct.unpack_from("<I4s", raw, offset)
        offset += 8
        if chunk_len % 4 != 0 or offset + chunk_len > total_len:
            raise Problem(422, tr("GLB 数据区段越界"), code="INVALID_GLB")
        payload = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == CHUNK_BIN and not has_bin:
            bin_data = payload
            has_bin = True
        else:
            extra_chunks.append((chunk_type, payload))

    return _GlbDoc(gltf=gltf, bin_data=bin_data, has_bin=has_bin, extra_chunks=extra_chunks)


def read_glb(path: Path) -> _GlbDoc:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise Problem(422, tr("无法读取模型文件：{path}", path=str(path)), code="INVALID_GLB") from exc
    return read_glb_bytes(raw)


def write_glb_bytes(doc: _GlbDoc) -> bytes:
    """Serialize a GLB 2.0 document with 4-byte aligned JSON (spaces) and BIN (zeros)."""
    json_raw = json.dumps(doc.gltf, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    json_padded = _pad4(json_raw, b" ")
    chunks: list[tuple[bytes, bytes]] = [(CHUNK_JSON, json_padded)]
    if doc.has_bin or len(doc.bin_data) > 0:
        chunks.append((CHUNK_BIN, _pad4(doc.bin_data, b"\x00")))
    for chunk_type, payload in doc.extra_chunks:
        chunks.append((chunk_type, _pad4(payload, b"\x00")))

    total_len = 12 + sum(8 + len(payload) for _, payload in chunks)
    out = bytearray(total_len)
    struct.pack_into("<4sII", out, 0, GLB_MAGIC, GLB_VERSION, total_len)
    pos = 12
    for chunk_type, payload in chunks:
        struct.pack_into("<I4s", out, pos, len(payload), chunk_type)
        pos += 8
        out[pos : pos + len(payload)] = payload
        pos += len(payload)
    return bytes(out)


write_glb = write_glb_bytes


def _decode_data_uri_bytes(uri: str) -> bytes:
    header, sep, payload = uri.partition(",")
    if not sep or not header.lower().startswith("data:"):
        raise Problem(422, tr("内嵌资源 URI 格式无效"), code="INVALID_GLB")
    if ";base64" not in header.lower():
        raise Problem(422, tr("内嵌资源需要 base64 编码"), code="INVALID_GLB")
    try:
        return base64.b64decode(re.sub(r"\s+", "", payload), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise Problem(422, tr("内嵌资源的 base64 数据无效"), code="INVALID_GLB") from exc


def _buffer_bytes(doc: _GlbDoc, buffer_index: int) -> bytes:
    buffers = doc.gltf.get("buffers") or []
    if not isinstance(buffer_index, int) or not 0 <= buffer_index < len(buffers):
        raise Problem(422, tr("GLB 缓冲区索引越界"), code="INVALID_GLB")
    buf_def = buffers[buffer_index]
    uri = buf_def.get("uri")
    if uri is None:
        if buffer_index != 0 or not doc.has_bin:
            raise Problem(422, tr("GLB 缺少内置二进制缓冲区"), code="INVALID_GLB")
        return doc.bin_data
    if isinstance(uri, str) and uri.lower().startswith("data:"):
        return _decode_data_uri_bytes(uri)
    raise Problem(422, tr("不支持外部缓冲区 URI，请先嵌入 GLB"), code="INVALID_GLB")


def _rebuild_buffer(
    old_data: bytes,
    buffer_views: list[dict[str, Any]],
    buffer_index: int,
    replacements: dict[int, bytes],
) -> bytes:
    """Rebuild one buffer after replacing image bufferViews, keeping every other view byte-identical."""
    kept: list[tuple[int, int, int]] = []
    items: list[tuple[int, int, bytes, list[tuple[int, int, int]]]] = []

    for bv_idx, bv in enumerate(buffer_views):
        if bv.get("buffer") != buffer_index:
            continue
        off = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        if bv_idx in replacements:
            new_bytes = replacements[bv_idx]
            items.append((off, 1, new_bytes, [(bv_idx, 0, len(new_bytes))]))
        else:
            if off < 0 or length < 0 or off + length > len(old_data):
                raise Problem(422, tr("GLB 缓冲区视图越界"), code="INVALID_GLB")
            kept.append((off, off + length, bv_idx))

    # Merge overlapping kept bufferViews so interleaved vertex streams stay intact.
    kept.sort(key=lambda entry: (entry[0], entry[2]))
    spans: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    for start, end, bv_idx in kept:
        if spans and start < spans[-1][1]:
            prev_start, prev_end, members = spans[-1]
            members.append((bv_idx, start - prev_start, end - start))
            spans[-1] = (prev_start, max(prev_end, end), members)
        else:
            spans.append((start, end, [(bv_idx, 0, end - start)]))

    for span_start, span_end, members in spans:
        items.append((span_start, 0, old_data[span_start:span_end], members))

    items.sort(key=lambda item: (item[0], item[1]))
    new_buf = bytearray()
    for _, _, payload, members in items:
        pad = (-len(new_buf)) % 4
        if pad:
            new_buf.extend(b"\x00" * pad)
        base = len(new_buf)
        new_buf.extend(payload)
        for bv_idx, rel_off, bv_len in members:
            bv = buffer_views[bv_idx]
            new_off = base + rel_off
            if new_off != 0 or "byteOffset" in bv:
                bv["byteOffset"] = new_off
            bv["byteLength"] = bv_len

    final_pad = (-len(new_buf)) % 4
    if final_pad:
        new_buf.extend(b"\x00" * final_pad)
    return bytes(new_buf)


def _apply_buffer_replacements(doc: _GlbDoc, replacements: dict[int, bytes]) -> None:
    if not replacements:
        return
    buffer_views = doc.gltf.get("bufferViews") or []
    buffers = doc.gltf.get("buffers") or []
    by_buf: dict[int, dict[int, bytes]] = {}
    for bv_idx, payload in replacements.items():
        buf_idx = int(buffer_views[bv_idx]["buffer"])
        by_buf.setdefault(buf_idx, {})[bv_idx] = payload

    for buf_idx, buf_repls in by_buf.items():
        old_bytes = _buffer_bytes(doc, buf_idx)
        rebuilt = _rebuild_buffer(old_bytes, buffer_views, buf_idx, buf_repls)
        buf_def = buffers[buf_idx]
        if buf_def.get("uri") is None and buf_idx == 0:
            doc.bin_data = rebuilt
            doc.has_bin = True
        else:
            buf_def["uri"] = "data:application/octet-stream;base64," + base64.b64encode(rebuilt).decode("ascii")
        buf_def["byteLength"] = len(rebuilt)


def _read_image_bytes(doc: _GlbDoc, img_idx: int) -> bytes:
    images = doc.gltf.get("images") or []
    if not 0 <= img_idx < len(images):
        raise Problem(422, tr("GLB 贴图索引越界"), code="INVALID_GLB")
    img = images[img_idx]
    if "bufferView" in img:
        bv_idx = img["bufferView"]
        views = doc.gltf.get("bufferViews") or []
        if not isinstance(bv_idx, int) or not 0 <= bv_idx < len(views):
            raise Problem(422, tr("GLB 贴图缓冲区索引越界"), code="INVALID_GLB")
        bv = views[bv_idx]
        buf = _buffer_bytes(doc, bv["buffer"])
        off = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        if off < 0 or length <= 0 or off + length > len(buf):
            raise Problem(422, tr("GLB 贴图数据越界"), code="INVALID_GLB")
        return buf[off : off + length]
    uri = img.get("uri")
    if isinstance(uri, str) and uri.lower().startswith("data:"):
        return _decode_data_uri_bytes(uri)
    raise Problem(422, tr("不支持外部贴图 URI，请先嵌入 GLB"), code="INVALID_GLB")


# ---------------------------------------------------------------------------
# Node / material inspection and 3D transform math
# ---------------------------------------------------------------------------


def _node_name(gltf: dict[str, Any], node: dict[str, Any]) -> str | None:
    name = node.get("name")
    if isinstance(name, str) and name:
        return name
    mesh_idx = node.get("mesh")
    meshes = gltf.get("meshes") or []
    if isinstance(mesh_idx, int) and 0 <= mesh_idx < len(meshes):
        mesh_name = meshes[mesh_idx].get("name")
        if isinstance(mesh_name, str) and mesh_name:
            return mesh_name
    return None


def _collect_targets(gltf: dict[str, Any]) -> tuple[set[str], set[str]]:
    node_names: set[str] = set()
    for node in gltf.get("nodes") or []:
        if isinstance(node, dict):
            name = _node_name(gltf, node)
            if name:
                node_names.add(name)
    materials: set[str] = set()
    for mat in gltf.get("materials") or []:
        if isinstance(mat, dict):
            name = mat.get("name")
            if isinstance(name, str) and name:
                materials.add(name)
    return node_names, materials


def _quat_to_mat3(quat: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise Problem(422, tr("旋转四元数不能为零向量"), code="INVALID_PART_PARAMS")
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat3_to_quat(rot: np.ndarray) -> list[float]:
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(max(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2], 0.0)) * 2.0
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(max(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2], 0.0)) * 2.0
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1], 0.0)) * 2.0
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= float(np.linalg.norm(q))
    if q[3] < 0.0:
        q = -q
    return [float(v) + 0.0 for v in q]


def _local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    mat = np.eye(4, dtype=np.float64)
    rot = _quat_to_mat3(node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    scale = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    mat[:3, :3] = rot * scale
    mat[:3, 3] = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    return mat


def _write_node_transform(node: dict[str, Any], mat: np.ndarray) -> None:
    """Write a local 4x4 matrix as TRS when shear-free, falling back to glTF matrix only if sheared."""
    lin = mat[:3, :3]
    trans = [float(v) + 0.0 for v in mat[:3, 3]]
    cols = [lin[:, i] for i in range(3)]
    scales = [float(np.linalg.norm(c)) for c in cols]
    if all(s > 1e-12 for s in scales):
        if float(np.linalg.det(lin)) < 0.0:
            scales[0] = -scales[0]
        rot = np.column_stack([cols[i] / scales[i] for i in range(3)])
        if float(np.max(np.abs(rot.T @ rot - np.eye(3)))) < 1e-5 and float(np.linalg.det(rot)) > 0.0:
            quat = _mat3_to_quat(rot)
            check = np.eye(4, dtype=np.float64)
            check[:3, :3] = _quat_to_mat3(quat) * np.asarray(scales, dtype=np.float64)
            check[:3, 3] = trans
            if np.allclose(check, mat, atol=1e-5):
                node.pop("matrix", None)
                node["translation"] = trans
                node["rotation"] = quat
                node["scale"] = [float(s) + 0.0 for s in scales]
                return
    node.pop("translation", None)
    node.pop("rotation", None)
    node.pop("scale", None)
    node["matrix"] = [float(v) + 0.0 for v in mat.T.reshape(16)]


def _parent_map(gltf: dict[str, Any]) -> dict[int, int]:
    parents: dict[int, int] = {}
    for idx, node in enumerate(gltf.get("nodes") or []):
        if isinstance(node, dict):
            for child in node.get("children") or []:
                parents[int(child)] = idx
    return parents


def _parent_world_matrix(gltf: dict[str, Any], node_idx: int) -> np.ndarray:
    parents = _parent_map(gltf)
    nodes = gltf.get("nodes") or []
    chain: list[int] = []
    cur = parents.get(node_idx)
    seen = {node_idx}
    while cur is not None:
        if cur in seen:
            raise Problem(422, tr("GLB 节点层级存在循环"), code="INVALID_GLB")
        seen.add(cur)
        chain.append(cur)
        cur = parents.get(cur)
    world = np.eye(4, dtype=np.float64)
    for anc in reversed(chain):
        world = world @ _local_matrix(nodes[anc])
    return world


def _find_node_index(gltf: dict[str, Any], part_name: str) -> int | None:
    nodes = gltf.get("nodes") or []
    for idx, node in enumerate(nodes):
        if isinstance(node, dict) and node.get("name") == part_name:
            return idx
    for idx, node in enumerate(nodes):
        if isinstance(node, dict) and _node_name(gltf, node) == part_name:
            return idx
    return None


def _unique_mirror_name(gltf: dict[str, Any], base_name: str) -> str:
    existing = {_node_name(gltf, n) for n in (gltf.get("nodes") or []) if isinstance(n, dict)}
    candidate = f"{base_name}_mirror"
    if candidate not in existing:
        return candidate
    suffix = 2
    while f"{candidate}_{suffix}" in existing:
        suffix += 1
    return f"{candidate}_{suffix}"


def _clone_subtree(gltf: dict[str, Any], src_idx: int, *, root_name: str, root_world: np.ndarray) -> int:
    nodes = gltf.setdefault("nodes", [])

    def clone_node(idx: int, is_root: bool) -> int:
        orig = nodes[idx]
        cloned: dict[str, Any] = {}
        for key, val in orig.items():
            if key in ("name", "children", "matrix", "translation", "rotation", "scale"):
                continue
            cloned[key] = json.loads(json.dumps(val))
        if is_root:
            cloned["name"] = root_name
            _write_node_transform(cloned, root_world)
        else:
            orig_name = orig.get("name")
            if isinstance(orig_name, str) and orig_name:
                cloned["name"] = _unique_mirror_name(gltf, orig_name)
            for tf_key in ("matrix", "translation", "rotation", "scale"):
                if tf_key in orig:
                    cloned[tf_key] = list(orig[tf_key])
        new_idx = len(nodes)
        nodes.append(cloned)
        if orig.get("children"):
            cloned["children"] = [clone_node(int(c), False) for c in orig["children"]]
        return new_idx

    new_root = clone_node(src_idx, True)
    scenes = gltf.get("scenes")
    if isinstance(scenes, list) and scenes:
        scene_idx = gltf.get("scene", 0)
        if isinstance(scene_idx, int) and 0 <= scene_idx < len(scenes):
            scenes[scene_idx].setdefault("nodes", []).append(new_root)
    return new_root


def _apply_part_op(gltf: dict[str, Any], op: dict[str, Any]) -> bool:
    part_name = op["target"]["part"]
    node_idx = _find_node_index(gltf, part_name)
    if node_idx is None:
        return False
    nodes = gltf["nodes"]
    node = nodes[node_idx]
    params = op.get("params") or {}

    has_transform = any(k in params for k in ("translate", "rotate", "scale"))
    parent_world = _parent_world_matrix(gltf, node_idx)
    local_mat = _local_matrix(node)
    world_mat = parent_world @ local_mat

    if has_transform:
        origin_world = world_mat[:3, 3].copy()
        # Matches the touch-up stage: rotate is a world-frame delta about the part's origin, scale multiplies the
        # part's own (local) scale, translate moves its origin in model space.
        rot = _quat_to_mat3(params["rotate"]) if "rotate" in params else np.eye(3, dtype=np.float64)
        own_scale = np.diag(np.asarray(params.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64))
        dt = np.asarray(params.get("translate", [0.0, 0.0, 0.0]), dtype=np.float64)

        new_world = np.eye(4, dtype=np.float64)
        new_world[:3, :3] = rot @ world_mat[:3, :3] @ own_scale
        new_world[:3, 3] = origin_world + dt

        try:
            inv_parent = np.linalg.inv(parent_world)
        except np.linalg.LinAlgError as exc:
            raise Problem(422, tr("父节点变换不可逆，无法应用零件微调"), code="INVALID_GLB") from exc
        new_local = inv_parent @ new_world
        _write_node_transform(node, new_local)
        world_mat = new_world

    if params.get("mirrorCopy"):
        mirror_name = _unique_mirror_name(gltf, part_name)
        mirror_world = _MIRROR_X @ world_mat
        _clone_subtree(gltf, node_idx, root_name=mirror_name, root_world=mirror_world)

    return True


# ---------------------------------------------------------------------------
# Validation helpers & clean_ops
# ---------------------------------------------------------------------------


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _clean_vec(value: Any, length: int, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length or not all(_is_finite_number(v) for v in value):
        raise Problem(422, tr("{field} 需要 {n} 个有限数字", field=label, n=length), code="INVALID_EDIT_PARAMS")
    return [float(v) + 0.0 for v in value]


def _joint_spec_for_declare(params: dict[str, Any]) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    for key, val in params.items():
        if key in ("axis", "origin", "range") and val is None:
            continue
        spec[key] = val
    return spec


def _clean_part_params(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - _PART_PARAM_KEYS
    if unknown:
        raise Problem(
            422,
            tr("零件微调包含不支持的参数：{fields}", fields=", ".join(sorted(unknown))),
            code="INVALID_PART_PARAMS",
        )
    out: dict[str, Any] = {}
    if "translate" in params and params["translate"] is not None:
        out["translate"] = _clean_vec(params["translate"], 3, "translate")
    if "rotate" in params and params["rotate"] is not None:
        q = _clean_vec(params["rotate"], 4, "rotate")
        if float(np.linalg.norm(q)) < 1e-9:
            raise Problem(422, tr("旋转四元数不能为零向量"), code="INVALID_PART_PARAMS")
        out["rotate"] = q
    if "scale" in params and params["scale"] is not None:
        s = _clean_vec(params["scale"], 3, "scale")
        if any(v <= 0.0 for v in s):
            raise Problem(422, tr("缩放比例必须为正数"), code="INVALID_PART_PARAMS")
        out["scale"] = s
    if "mirrorCopy" in params and params["mirrorCopy"] is not None:
        if not isinstance(params["mirrorCopy"], bool):
            raise Problem(422, tr("mirrorCopy 必须是布尔值"), code="INVALID_PART_PARAMS")
        out["mirrorCopy"] = params["mirrorCopy"]
    return out


def _clean_strokes(raw_strokes: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_strokes, list):
        raise Problem(422, tr("strokes 必须是列表"), code="INVALID_STROKE")
    cleaned: list[dict[str, Any]] = []
    for stroke in raw_strokes:
        if not isinstance(stroke, dict):
            raise Problem(422, tr("每笔涂抹记录必须是对象"), code="INVALID_STROKE")
        st_tool = stroke.get("tool")
        if st_tool not in _VALID_STROKE_TOOLS:
            raise Problem(422, tr("不支持的画笔工具：{tool}", tool=str(st_tool)), code="INVALID_STROKE")

        size = stroke.get("size")
        if not _is_finite_number(size) or float(size) <= 0.0:
            raise Problem(422, tr("画笔尺寸必须是正数"), code="INVALID_STROKE")

        hardness = stroke.get("hardness", 1.0)
        if not _is_finite_number(hardness) or not (0.0 <= float(hardness) <= 1.0):
            raise Problem(422, tr("画笔硬度必须在 0 到 1 之间"), code="INVALID_STROKE")

        opacity = stroke.get("opacity", 1.0)
        if not _is_finite_number(opacity) or not (0.0 <= float(opacity) <= 1.0):
            raise Problem(422, tr("画笔不透明度必须在 0 到 1 之间"), code="INVALID_STROKE")

        raw_color = stroke.get("color")
        if st_tool == "brush":
            if raw_color is None:
                raise Problem(422, tr("画笔需要提供颜色 [r, g, b]"), code="INVALID_STROKE")
            color = _clean_vec(raw_color, 3, "color")
            if any(c < 0.0 or c > 255.0 for c in color):
                raise Problem(422, tr("画笔颜色通道必须在 0 到 255 之间"), code="INVALID_STROKE")
        elif raw_color is not None:
            color = _clean_vec(raw_color, 3, "color")
            if any(c < 0.0 or c > 255.0 for c in color):
                raise Problem(422, tr("画笔颜色通道必须在 0 到 255 之间"), code="INVALID_STROKE")
        else:
            color = [0.0, 0.0, 0.0]

        entry: dict[str, Any] = {
            "tool": st_tool,
            "color": color,
            "size": float(size),
            "hardness": float(hardness),
            "opacity": float(opacity),
        }

        if st_tool == "clone":
            if "cloneOffsetUv" not in stroke or stroke["cloneOffsetUv"] is None:
                raise Problem(422, tr("仿制工具需要提供 cloneOffsetUv"), code="INVALID_STROKE")
            entry["cloneOffsetUv"] = _clean_vec(stroke["cloneOffsetUv"], 2, "cloneOffsetUv")
        elif stroke.get("cloneOffsetUv") is not None:
            entry["cloneOffsetUv"] = _clean_vec(stroke["cloneOffsetUv"], 2, "cloneOffsetUv")

        raw_points = stroke.get("points")
        if not isinstance(raw_points, list):
            raise Problem(422, tr("画笔落点 points 必须是列表"), code="INVALID_STROKE")
        clean_points: list[dict[str, Any]] = []
        for pt in raw_points:
            if not isinstance(pt, dict):
                raise Problem(422, tr("每个画笔落点必须是对象"), code="INVALID_STROKE")
            uv = _clean_vec(pt.get("uv"), 2, "uv")
            uv_per_metre = pt.get("uvPerMetre")
            if not _is_finite_number(uv_per_metre) or float(uv_per_metre) <= 0.0:
                raise Problem(422, tr("画笔落点的 uvPerMetre 必须是正数"), code="INVALID_STROKE")
            pt_out: dict[str, Any] = {"uv": uv, "uvPerMetre": float(uv_per_metre)}
            if pt.get("pos") is not None:
                pt_out["pos"] = _clean_vec(pt["pos"], 3, "pos")
            if pt.get("normal") is not None:
                pt_out["normal"] = _clean_vec(pt["normal"], 3, "normal")
            clean_points.append(pt_out)
        entry["points"] = clean_points
        cleaned.append(entry)
    return cleaned


_LAYER_NAME = re.compile(r"layer_[0-9a-f]{16}\.png")


def _checked_layer_path(raw: str) -> str:
    """Only a layer written by `save_layer` may be imported; an op must not read an arbitrary file on disk."""
    path = Path(raw)
    if not (_LAYER_NAME.fullmatch(path.name) and path.parent.parent.name == "workflow_edits" and path.is_absolute()):
        raise Problem(422, tr("贴图图层必须先通过上传保存"), code="INVALID_LAYER_PATH")
    return str(path)


def _clean_bend(op_id: str, by: str, enabled: bool, label: str, target: dict[str, Any],
                params: dict[str, Any]) -> dict[str, Any]:
    """A bend op names a joint of the model's own skin; whether it still exists is decided when it is applied."""
    joint = target.get("joint")
    fix = params.get("fix")
    amount = params.get("amount", 1.0)
    if not isinstance(joint, str) or not joint.strip():
        raise Problem(422, tr("弯曲修改需要指定关节"), code="INVALID_BEND_TARGET")
    if not isinstance(fix, str) or not fix.strip():
        raise Problem(422, tr("弯曲修改需要选一种改法"), code="INVALID_EDIT_OP")
    if not _is_finite_number(amount) or not 0.0 <= float(amount) <= 1.0:
        raise Problem(422, tr("弯曲修改的程度必须在 0 到 1 之间"), code="INVALID_EDIT_OP")
    return {
        "id": op_id, "tool": "bend", "by": by, "enabled": enabled, "label": label,
        "target": {"joint": joint.strip()},
        "params": {"fix": fix.strip(), "amount": float(amount), "mirror": bool(params.get("mirror", False))},
        "strokes": [], "layerPath": None, "status": "ok",
    }


def clean_ops(raw: list, *, node_names: set[str], materials: set[str]) -> list[dict]:
    """Validate and normalize EditOp records; unknown targets are kept with status 'reconfirm'."""
    if not isinstance(raw, list):
        raise Problem(422, tr("微调记录必须是列表"), code="INVALID_EDITS")

    known_nodes = set(node_names)
    known_materials = set(materials)
    seen_ids: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    active_joints: dict[str, dict[str, Any]] = {}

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
        if tool not in _VALID_TOOLS:
            raise Problem(422, tr("不支持的微调工具：{tool}", tool=str(tool)), code="INVALID_TOOL")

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

        raw_status = item.get("status")
        if raw_status is not None and raw_status not in ("ok", "reconfirm"):
            raise Problem(422, tr("不支持的记录状态：{status}", status=str(raw_status)), code="INVALID_EDIT_OP")

        target = item.get("target")
        if not isinstance(target, dict):
            raise Problem(422, tr("微调记录缺少 target 对象"), code="INVALID_EDIT_OP")

        raw_params = item.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = dict(raw_params)
        else:
            raise Problem(422, tr("params 必须是对象"), code="INVALID_EDIT_OP")

        raw_strokes = item.get("strokes")
        raw_layer = item.get("layerPath")
        if raw_layer is None or raw_layer == "":
            layer_path: str | None = None
        elif isinstance(raw_layer, str):
            layer_path = _checked_layer_path(raw_layer)
        else:
            raise Problem(422, tr("layerPath 必须是字符串或 null"), code="INVALID_EDIT_OP")

        if tool == "part":
            part_name = target.get("part")
            if not isinstance(part_name, str) or not part_name.strip():
                raise Problem(422, tr("零件微调需要指定 target.part"), code="INVALID_PART_TARGET")
            part_name = part_name.strip()
            params_clean = _clean_part_params(params)
            status = "ok" if part_name in known_nodes else "reconfirm"
            if enabled and status == "ok" and params_clean.get("mirrorCopy"):
                known_nodes.add(f"{part_name}_mirror")
            cleaned.append(
                {
                    "id": op_id,
                    "tool": "part",
                    "by": by,
                    "enabled": enabled,
                    "label": label,
                    "target": {"part": part_name},
                    "params": params_clean,
                    "strokes": [],
                    "layerPath": None,
                    "status": status,
                }
            )
        elif tool == "texture":
            mat_name = target.get("material")
            if not isinstance(mat_name, str) or not mat_name.strip():
                raise Problem(422, tr("贴图微调需要指定 target.material"), code="INVALID_TEXTURE_TARGET")
            mat_name = mat_name.strip()
            slot = target.get("slot", "baseColor")
            if slot != "baseColor":
                raise Problem(422, tr("暂只支持 baseColor 贴图槽位：{slot}", slot=str(slot)), code="INVALID_TEXTURE_SLOT")
            strokes_clean = _clean_strokes([] if raw_strokes is None else raw_strokes)
            status = "ok" if mat_name in known_materials else "reconfirm"
            cleaned.append(
                {
                    "id": op_id,
                    "tool": "texture",
                    "by": by,
                    "enabled": enabled,
                    "label": label,
                    "target": {"material": mat_name, "slot": "baseColor"},
                    "params": {},
                    "strokes": strokes_clean,
                    "layerPath": layer_path,
                    "status": status,
                }
            )
        elif tool == "shape":
            from . import shape

            cleaned.extend(shape.clean_ops([{**item, "id": op_id, "by": by, "enabled": enabled, "label": label}],
                                           node_names=known_nodes))
        elif tool == "bend":
            cleaned.append(_clean_bend(op_id, by, enabled, label, target, params))
        else:
            part_name = target.get("part")
            if not isinstance(part_name, str) or not part_name.strip():
                raise Problem(422, tr("关节微调需要指定 target.part"), code="INVALID_JOINT_TARGET")
            part_name = part_name.strip()
            spec = _joint_spec_for_declare(params)
            part_exists = part_name in known_nodes
            parent_name = spec.get("parent")
            # Validate syntax/axis/range through joints.declare even when the target part is gone.
            names_for_check = set(known_nodes)
            if not part_exists:
                names_for_check.add(part_name)
                if isinstance(parent_name, str) and parent_name and parent_name != part_name:
                    names_for_check.add(parent_name)
            try:
                joints.declare({part_name: spec}, names_for_check)
            except Problem as exc:
                raise Problem(
                    422,
                    tr("关节参数无效（{part}）：{detail}", part=part_name, detail=str(exc)),
                    code="INVALID_JOINT",
                ) from exc

            status = "ok" if part_exists else "reconfirm"
            if enabled and status == "ok":
                active_joints[part_name] = spec
            cleaned.append(
                {
                    "id": op_id,
                    "tool": "joint",
                    "by": by,
                    "enabled": enabled,
                    "label": label,
                    "target": {"part": part_name},
                    "params": spec,
                    "strokes": [],
                    "layerPath": None,
                    "status": status,
                }
            )

    # Check the combined active joint graph so parent loops across multiple ops are caught.
    if active_joints:
        try:
            joints.declare(active_joints, known_nodes)
        except Problem as exc:
            raise Problem(
                422,
                tr("关节配置存在冲突：{detail}", detail=str(exc)),
                code="INVALID_JOINT",
            ) from exc

    return cleaned


# ---------------------------------------------------------------------------
# Texture rasterization and compositing
# ---------------------------------------------------------------------------


def _alpha_over(src_rgba: np.ndarray, dst_rgba: np.ndarray) -> np.ndarray:
    """Porter-Duff source-over compositing on straight float32 RGBA arrays in [0, 1]."""
    sa = src_rgba[..., 3:4]
    da = dst_rgba[..., 3:4]
    out_a = sa + da * (1.0 - sa)
    safe_a = np.where(out_a > 1e-8, out_a, 1.0)
    out_rgb = np.where(
        out_a > 1e-8,
        (src_rgba[..., :3] * sa + dst_rgba[..., :3] * da * (1.0 - sa)) / safe_a,
        0.0,
    )
    return np.concatenate([out_rgb, out_a], axis=-1).astype(np.float32, copy=False)


def _dab_mask(
    width: int,
    height: int,
    cx: float,
    cy: float,
    radius: float,
    hardness: float,
) -> tuple[slice, slice, np.ndarray] | None:
    """Return bounding slices and radial mask [0, 1] for one dab."""
    r = max(float(radius), 0.5)
    x0 = max(0, int(math.floor(cx - r - 1.0)))
    x1 = min(width, int(math.ceil(cx + r + 1.0)))
    y0 = max(0, int(math.floor(cy - r - 1.0)))
    y1 = min(height, int(math.ceil(cy + r + 1.0)))
    if x0 >= x1 or y0 >= y1:
        return None
    xs = (np.arange(x0, x1, dtype=np.float32) + 0.5) - np.float32(cx)
    ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) - np.float32(cy)
    dist = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2) / np.float32(r)

    if hardness >= 1.0 - 1e-6:
        mask = (dist <= 1.0).astype(np.float32)
    else:
        t = np.clip((dist - np.float32(hardness)) / np.float32(1.0 - hardness), 0.0, 1.0)
        mask = np.where(dist >= 1.0, 0.0, 1.0 - (3.0 * t * t - 2.0 * t * t * t)).astype(np.float32)
    return slice(y0, y1), slice(x0, x1), mask


def _stroke_mask(width: int, height: int, stroke: dict[str, Any]) -> np.ndarray:
    """Rasterize all dab points and interpolated segments of a stroke into a [0, 1] coverage mask."""
    points = stroke.get("points") or []
    mask = np.zeros((height, width), dtype=np.float32)
    if not points:
        return mask
    size = float(stroke["size"])
    hardness = float(stroke["hardness"])

    def stamp(u: float, v: float, uv_per_metre: float) -> None:
        cx = u * width
        cy = v * height
        radius = (size * 0.5) * uv_per_metre * width
        dab = _dab_mask(width, height, cx, cy, radius, hardness)
        if dab is not None:
            ys, xs, patch = dab
            np.maximum(mask[ys, xs], patch, out=mask[ys, xs])

    for idx, pt in enumerate(points):
        u0, v0 = float(pt["uv"][0]), float(pt["uv"][1])
        upm0 = float(pt["uvPerMetre"])
        if idx == 0:
            stamp(u0, v0, upm0)
            continue
        prev = points[idx - 1]
        pu, pv = float(prev["uv"][0]), float(prev["uv"][1])
        pupm = float(prev["uvPerMetre"])
        # Skip interpolating straight across a UV seam jump when 3D positions are adjacent.
        if prev.get("pos") is not None and pt.get("pos") is not None:
            pos_dist = float(np.linalg.norm(np.asarray(pt["pos"], float) - np.asarray(prev["pos"], float)))
            expected_uv = pos_dist * 0.5 * (pupm + upm0)
            if pos_dist > 1e-6 and math.hypot(u0 - pu, v0 - pv) > max(0.2, 4.0 * expected_uv):
                stamp(u0, v0, upm0)
                continue
        dx = (u0 - pu) * width
        dy = (v0 - pv) * height
        dist_px = math.hypot(dx, dy)
        r_px = max((size * 0.5) * min(upm0, pupm) * width, 0.5)
        steps = max(1, int(math.ceil(dist_px / max(1.0, r_px * 0.25))))
        for s in range(1, steps + 1):
            frac = s / steps
            stamp(pu + (u0 - pu) * frac, pv + (v0 - pv) * frac, pupm + (upm0 - pupm) * frac)
    return mask


def _sample_bilinear(image: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """Bilinear sample float32 RGBA image at pixel-index coordinates (sx, sy), clamped to bounds."""
    h, w = image.shape[:2]
    sx = np.clip(sx, 0.0, float(w - 1))
    sy = np.clip(sy, 0.0, float(h - 1))
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (sx - x0)[..., None].astype(np.float32)
    fy = (sy - y0)[..., None].astype(np.float32)
    top = image[y0, x0] * (1.0 - fx) + image[y0, x1] * fx
    bot = image[y1, x0] * (1.0 - fx) + image[y1, x1] * fx
    return (top * (1.0 - fy) + bot * fy).astype(np.float32, copy=False)


def _apply_stroke(base_rgba: np.ndarray, layer_rgba: np.ndarray, stroke: dict[str, Any]) -> np.ndarray:
    height, width = layer_rgba.shape[:2]
    coverage = _stroke_mask(width, height, stroke)
    opacity = float(stroke["opacity"])
    alpha = coverage * np.float32(opacity)
    if not np.any(alpha > 0.0):
        return layer_rgba

    st_tool = stroke["tool"]
    if st_tool == "brush":
        rgb = np.asarray(stroke["color"], dtype=np.float32) / np.float32(255.0)
        src = np.empty_like(layer_rgba)
        src[..., :3] = rgb
        src[..., 3] = alpha
        return _alpha_over(src, layer_rgba)

    if st_tool == "eraser":
        out = layer_rgba.copy()
        out[..., 3] = out[..., 3] * (1.0 - alpha)
        out[out[..., 3] <= 1e-8] = 0.0
        return out

    # clone: sample from the CURRENT composited result at uv + cloneOffsetUv.
    current = _alpha_over(layer_rgba, base_rgba)
    du, dv = float(stroke["cloneOffsetUv"][0]), float(stroke["cloneOffsetUv"][1])
    ys, xs = np.nonzero(alpha > 0.0)
    sampled = _sample_bilinear(
        current,
        xs.astype(np.float32) + np.float32(du * width),
        ys.astype(np.float32) + np.float32(dv * height),
    )
    out = layer_rgba.copy()
    sa = alpha[ys, xs, None]
    da = out[ys, xs, 3:4]
    out_a = sa + da * (1.0 - sa)
    safe_a = np.where(out_a > 1e-8, out_a, 1.0)
    out_rgb = np.where(
        out_a > 1e-8,
        (sampled[:, :3] * sa + out[ys, xs, :3] * da * (1.0 - sa)) / safe_a,
        0.0,
    )
    out[ys, xs, :3] = out_rgb
    out[ys, xs, 3:4] = out_a
    return out


def _load_png_rgba_float(path: Path, target_size: tuple[int, int]) -> np.ndarray:
    if not path.is_file():
        raise Problem(422, tr("找不到导入的贴图图层文件：{path}", path=str(path)), code="LAYER_NOT_FOUND")
    raw = path.read_bytes()
    if raw[:8] != PNG_MAGIC:
        raise Problem(422, tr("贴图图层必须是 PNG 格式"), code="INVALID_LAYER_FORMAT")
    try:
        with Image.open(BytesIO(raw), formats=("PNG",)) as im:
            im.load()
            rgba = im.convert("RGBA")
            if rgba.size != target_size:
                rgba = rgba.resize(target_size, Image.Resampling.LANCZOS)
            return np.asarray(rgba, dtype=np.float32) / np.float32(255.0)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise Problem(422, tr("贴图图层无法读取：{path}", path=str(path)), code="INVALID_LAYER_FORMAT") from exc


def _float_rgba_to_png_bytes(rgba: np.ndarray, *, keep_rgb: bool = False) -> bytes:
    arr = np.rint(np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8)
    im = Image.fromarray(arr[..., :3], mode="RGB") if keep_rgb else Image.fromarray(arr, mode="RGBA")
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _linear_to_srgb_u8(val: float) -> int:
    c = max(0.0, min(1.0, float(val)))
    s = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
    return int(round(max(0.0, min(1.0, s)) * 255.0))


def _ensure_material_base_image(doc: _GlbDoc, mat_idx: int, fallback_size: tuple[int, int] = (512, 512)) -> int:
    gltf = doc.gltf
    mat = gltf["materials"][mat_idx]
    pbr = mat.setdefault("pbrMetallicRoughness", {})
    tex_info = pbr.get("baseColorTexture")
    if isinstance(tex_info, dict) and isinstance(tex_info.get("index"), int):
        tex = (gltf.get("textures") or [])[tex_info["index"]]
        source = tex.get("source")
        if isinstance(source, int):
            return source

    factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
    rgb = tuple(_linear_to_srgb_u8(factor[i] if i < len(factor) else 1.0) for i in range(3))
    alpha = int(round(max(0.0, min(1.0, float(factor[3] if len(factor) > 3 else 1.0))) * 255.0))
    im = Image.new("RGBA", fallback_size, (*rgb, alpha))
    buf = BytesIO()
    im.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    images = gltf.setdefault("images", [])
    textures = gltf.setdefault("textures", [])
    img_idx = len(images)
    if doc.has_bin:
        views = gltf.setdefault("bufferViews", [])
        buffers = gltf.setdefault("buffers", [])
        if not buffers:
            buffers.append({"byteLength": 0})
        padded = bytearray(_pad4(doc.bin_data, b"\x00"))
        offset = len(padded)
        padded.extend(png_bytes)
        doc.bin_data = _pad4(padded, b"\x00")
        buffers[0]["byteLength"] = len(doc.bin_data)
        bv_idx = len(views)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(png_bytes)})
        images.append({"mimeType": "image/png", "bufferView": bv_idx})
    else:
        images.append(
            {
                "mimeType": "image/png",
                "uri": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
            }
        )
    tex_idx = len(textures)
    textures.append({"source": img_idx})
    pbr["baseColorTexture"] = {"index": tex_idx}
    if "baseColorFactor" in pbr:
        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
    return img_idx


def _image_material_users(gltf: dict[str, Any]) -> dict[int, list[str]]:
    textures = gltf.get("textures") or []
    users: dict[int, list[str]] = {}
    for idx, mat in enumerate(gltf.get("materials") or []):
        if not isinstance(mat, dict):
            continue
        pbr = mat.get("pbrMetallicRoughness") or {}
        tex_info = pbr.get("baseColorTexture")
        if not isinstance(tex_info, dict) or not isinstance(tex_info.get("index"), int):
            continue
        tex_idx = tex_info["index"]
        if not 0 <= tex_idx < len(textures):
            continue
        src = textures[tex_idx].get("source")
        if isinstance(src, int):
            name = mat.get("name") or f"material_{idx}"
            users.setdefault(src, []).append(str(name))
    return users


@dataclass
class _TextureState:
    img_idx: int
    first_material: str
    keep_rgb: bool
    base_rgba: np.ndarray
    layer_rgba: np.ndarray


def _safe_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._")
    return cleaned or "item"


# ---------------------------------------------------------------------------
# Public contract functions
# ---------------------------------------------------------------------------


def rerun_from(ops: list[dict]) -> str | None:
    """Return the earliest workflow node to re-run for the enabled edit ops, or None."""
    active = [op for op in (ops or []) if isinstance(op, dict) and op.get("enabled", True)]
    if not active:
        return None
    tools = {op.get("tool") for op in active}
    if tools & {"part", "texture", *_GEOMETRY_TOOLS}:
        return "join"
    if "joint" in tools:
        return "iface"
    return None


def apply_to_glb(src: Path, ops: list[dict], out_dir: Path) -> dict:
    """Apply enabled part and texture ops to `src`, writing `out_dir/edited.glb` and layer PNGs."""
    src_path = Path(src)
    target_dir = Path(out_dir)
    edited_path = target_dir / "edited.glb"
    if src_path.resolve() == edited_path.resolve():
        raise Problem(422, tr("微调输出不能覆盖源模型文件"), code="INVALID_OUTPUT")

    doc = read_glb(src_path)
    gltf = doc.gltf
    node_names, material_names = _collect_targets(gltf)
    cleaned = clean_ops(ops, node_names=node_names, materials=material_names)

    mat_index_by_name: dict[str, int] = {}
    for idx, mat in enumerate(gltf.get("materials") or []):
        if isinstance(mat, dict) and isinstance(mat.get("name"), str) and mat["name"]:
            mat_index_by_name.setdefault(mat["name"], idx)

    applied: list[str] = []
    reconfirm: list[str] = []
    notes: list[str] = []
    tex_states: dict[int, _TextureState] = {}
    tex_order: list[int] = []

    for op in cleaned:
        if not op["enabled"] or op["tool"] in _GEOMETRY_TOOLS:
            continue
        if op["status"] == "reconfirm":
            reconfirm.append(op["id"])
            if op["tool"] == "texture":
                notes.append(
                    tr("未找到目标材质「{material}」，已标记为需重新确认", material=op["target"]["material"])
                )
            else:
                notes.append(
                    tr("未找到目标零件「{part}」，已标记为需重新确认", part=op["target"]["part"])
                )
            continue
        tool = op["tool"]
        if tool == "part":
            if _apply_part_op(gltf, op):
                applied.append(op["id"])
            else:
                reconfirm.append(op["id"])
        elif tool == "texture":
            mat_name = op["target"]["material"]
            mat_idx = mat_index_by_name.get(mat_name)
            if mat_idx is None:
                reconfirm.append(op["id"])
                continue
            fallback_size = (512, 512)
            mat = gltf["materials"][mat_idx]
            has_tex = isinstance((mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture"), dict)
            if not has_tex and op["layerPath"] is not None and Path(op["layerPath"]).is_file():
                with Image.open(op["layerPath"], formats=("PNG",)) as im:
                    fallback_size = im.size
            img_idx = _ensure_material_base_image(doc, mat_idx, fallback_size=fallback_size)
            state = tex_states.get(img_idx)
            if state is None:
                raw_img = _read_image_bytes(doc, img_idx)
                try:
                    with Image.open(BytesIO(raw_img)) as im:
                        im.load()
                        keep_rgb = im.mode == "RGB"
                        base_rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / np.float32(255.0)
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    raise Problem(422, tr("GLB 内嵌贴图无法解码"), code="INVALID_GLB") from exc
                state = _TextureState(
                    img_idx=img_idx,
                    first_material=mat_name,
                    keep_rgb=keep_rgb,
                    base_rgba=base_rgba,
                    layer_rgba=np.zeros_like(base_rgba),
                )
                tex_states[img_idx] = state
                tex_order.append(img_idx)

            h, w = state.base_rgba.shape[:2]
            if op["layerPath"] is not None:
                imported = _load_png_rgba_float(Path(op["layerPath"]), (w, h))
                state.layer_rgba = _alpha_over(imported, state.layer_rgba)
            for stroke in op["strokes"]:
                state.layer_rgba = _apply_stroke(state.base_rgba, state.layer_rgba, stroke)
            applied.append(op["id"])
        # Joint ops are validated above and applied through `joints.apply` by `apply_to_asset` or `iface`.

    target_dir.mkdir(parents=True, exist_ok=True)
    users_by_image = _image_material_users(gltf)
    bv_replacements: dict[int, bytes] = {}
    used_layer_names: set[str] = set()

    for img_idx in tex_order:
        state = tex_states[img_idx]
        stem = f"layer_{_safe_filename(state.first_material)}_baseColor"
        layer_name = f"{stem}.png"
        if layer_name in used_layer_names:
            layer_name = f"{stem}_{img_idx}.png"
        used_layer_names.add(layer_name)
        (target_dir / layer_name).write_bytes(_float_rgba_to_png_bytes(state.layer_rgba, keep_rgb=False))

        composited = _alpha_over(state.layer_rgba, state.base_rgba)
        new_png = _float_rgba_to_png_bytes(composited, keep_rgb=state.keep_rgb)

        img_desc = gltf["images"][img_idx]
        if "bufferView" in img_desc:
            bv_idx = int(img_desc["bufferView"])
            other_refs = [
                i
                for i, other in enumerate(gltf["images"])
                if i != img_idx and other.get("bufferView") == bv_idx and i not in tex_states
            ]
            if other_refs and doc.has_bin:
                views = gltf.setdefault("bufferViews", [])
                buffers = gltf.setdefault("buffers", [])
                padded = bytearray(_pad4(doc.bin_data, b"\x00"))
                new_off = len(padded)
                padded.extend(new_png)
                doc.bin_data = _pad4(padded, b"\x00")
                buffers[0]["byteLength"] = len(doc.bin_data)
                new_bv_idx = len(views)
                views.append({"buffer": 0, "byteOffset": new_off, "byteLength": len(new_png)})
                img_desc["bufferView"] = new_bv_idx
            else:
                bv_replacements[bv_idx] = new_png
            img_desc["mimeType"] = "image/png"
        else:
            img_desc["uri"] = "data:image/png;base64," + base64.b64encode(new_png).decode("ascii")
            img_desc["mimeType"] = "image/png"

        shared = users_by_image.get(img_idx) or []
        if len(shared) > 1:
            notes.append(
                tr("贴图被多个材质共用（{materials}），已统一修改一次", materials="、".join(shared))
            )

    _apply_buffer_replacements(doc, bv_replacements)
    edited_path.write_bytes(write_glb_bytes(doc))
    _apply_geometry_ops(edited_path, [op for op in cleaned if op["enabled"] and op["tool"] in _GEOMETRY_TOOLS],
                        applied, reconfirm, notes)
    return {
        "path": str(edited_path),
        "applied": applied,
        "reconfirm": reconfirm,
        "notes": notes,
    }


def _apply_geometry_ops(edited: Path, ops: list[dict[str, Any]], applied: list[str], reconfirm: list[str],
                        notes: list[str]) -> None:
    """Run shape and bend ops in order on `edited`, each on the previous result, and leave the result there."""
    if not ops:
        return
    from . import bend, shape

    work = edited.parent / ".geometry"
    current = edited
    try:
        for index, op in enumerate(ops):
            step = work / str(index)
            result = (shape.apply_shape if op["tool"] == "shape" else bend.apply_bend)(current, op, step)
            applied.extend(result.get("applied") or [])
            reconfirm.extend(result.get("reconfirm") or [])
            notes.extend(result.get("notes") or [])
            current = Path(result["path"])
        shutil.copyfile(current, edited)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def save_layer(store: Any, run_or_asset: str, data_url: str) -> str:
    """Validate and save a PNG data URL (max 8192x8192) under `store.root / 'workflow_edits'`."""
    if not isinstance(run_or_asset, str) or not run_or_asset.strip():
        raise Problem(422, tr("缺少运行或资产标识"), code="INVALID_LAYER_OWNER")
    safe_owner = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_or_asset.strip()).strip("._")
    if not safe_owner:
        raise Problem(422, tr("运行或资产标识无效"), code="INVALID_LAYER_OWNER")

    if not isinstance(data_url, str) or not data_url.strip():
        raise Problem(422, tr("贴图图层必须是有效的 data URL"), code="INVALID_DATA_URL")
    header, sep, payload = data_url.strip().partition(",")
    if not sep or not header.lower().startswith("data:"):
        raise Problem(422, tr("贴图图层必须是有效的 data URL"), code="INVALID_DATA_URL")

    meta_parts = [part.strip().lower() for part in header[5:].split(";") if part.strip()]
    if not meta_parts or meta_parts[0] != "image/png":
        raise Problem(422, tr("贴图图层只支持 PNG 格式"), code="INVALID_LAYER_FORMAT")
    if "base64" not in meta_parts[1:]:
        raise Problem(422, tr("贴图图层需要 base64 编码的 data URL"), code="INVALID_DATA_URL")

    try:
        raw = base64.b64decode(re.sub(r"\s+", "", payload), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise Problem(422, tr("贴图图层的 base64 数据无效"), code="INVALID_DATA_URL") from exc

    if len(raw) < 24 or raw[:8] != PNG_MAGIC or raw[12:16] != b"IHDR":
        raise Problem(422, tr("贴图图层内容不是有效的 PNG 图片"), code="INVALID_LAYER_FORMAT")

    width, height = struct.unpack_from(">II", raw, 16)
    if width <= 0 or height <= 0:
        raise Problem(422, tr("贴图图层尺寸无效"), code="INVALID_LAYER_FORMAT")
    if width > MAX_LAYER_DIM or height > MAX_LAYER_DIM or width * height > MAX_LAYER_DIM * MAX_LAYER_DIM:
        raise Problem(
            422,
            tr("贴图图层尺寸超过上限（最大 {max_dim}×{max_dim}）", max_dim=MAX_LAYER_DIM),
            code="LAYER_TOO_LARGE",
        )

    try:
        with Image.open(BytesIO(raw), formats=("PNG",)) as im:
            im.verify()
            if im.format != "PNG":
                raise Problem(422, tr("贴图图层只支持 PNG 格式"), code="INVALID_LAYER_FORMAT")
    except Problem:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise Problem(422, tr("贴图图层不是可读的 PNG 图片"), code="INVALID_LAYER_FORMAT") from exc

    base_dir = Path(store.root).resolve() / "workflow_edits"
    dest_dir = (base_dir / safe_owner).resolve()
    if not dest_dir.is_relative_to(base_dir):
        raise Problem(422, tr("运行或资产标识无效"), code="INVALID_LAYER_OWNER")
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"layer_{secrets.token_hex(8)}.png"
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=".layer-", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return str(out_path)


def _existing_joints_to_declare(records: list[dict[str, Any]], valid_names: set[str]) -> dict[str, dict[str, Any]]:
    raw: dict[str, dict[str, Any]] = {}
    for rec in records:
        name = rec.get("name")
        kind = rec.get("type")
        if not isinstance(name, str) or name not in valid_names:
            continue
        parent = rec.get("parent")
        if parent is not None and parent not in valid_names:
            parent = None
        if kind == "fixed":
            if parent is None:
                continue
            raw[name] = {"type": "fixed", "parent": parent}
            continue
        spec: dict[str, Any] = {"type": kind, "axis": list(rec["axis"])}
        if kind != "spin":
            spec["range"] = list(rec.get("declaredRange", rec.get("range")))
        if kind != "slide" and rec.get("origin") is not None:
            spec["origin"] = list(rec["origin"])
        if parent is not None:
            spec["parent"] = parent
        raw[name] = spec
    return raw


def apply_to_asset(store: Any, asset_id: str, ops: list[dict]) -> dict:
    """Apply touch-up ops to a library asset, creating a derived version and updating joints."""
    old_asset = store.asset(asset_id)
    existing_joints = store.joints(asset_id)

    with store.open_asset_path(asset_id, purpose="internal") as src_glb:
        orig_bytes = src_glb.read_bytes()
        doc = read_glb_bytes(orig_bytes)
        node_names, material_names = _collect_targets(doc.gltf)
        cleaned = clean_ops(ops, node_names=node_names, materials=material_names)
        with tempfile.TemporaryDirectory(dir=store.stage) as tmp_dir:
            glb_result = apply_to_glb(src_glb, cleaned, Path(tmp_dir))
            edited_bytes = Path(glb_result["path"]).read_bytes()

    joint_ops = [op for op in cleaned if op["enabled"] and op["tool"] == "joint" and op["status"] == "ok"]
    # Store assets are content-addressed by GLB SHA-256; give joint-only edits a distinct GLB payload
    # so the new version gets its own asset id and never mutates the parent asset's stored joints.
    if joint_ops and edited_bytes == orig_bytes:
        joint_doc = read_glb_bytes(edited_bytes)
        asset_block = joint_doc.gltf.setdefault("asset", {"version": "2.0"})
        extras = asset_block.setdefault("extras", {})
        if isinstance(extras, dict):
            extras["assetStudioJointEdits"] = {op["target"]["part"]: dict(op["params"]) for op in joint_ops}
            edited_bytes = write_glb_bytes(joint_doc)

    new_asset = store.import_bytes(
        edited_bytes,
        old_asset["name"],
        source="edit",
        parent_id=asset_id,
        operation={"kind": "edit", "edits": cleaned},
        category=old_asset.get("category") or None,
        tags=old_asset.get("tags"),
    )
    new_asset_id = new_asset["id"]
    # The ops are baked into the new version and kept in its revision's operation; they are not pending on it.

    notes = list(glb_result["notes"])
    applied_set = set(glb_result["applied"])
    reconfirm = list(glb_result["reconfirm"])

    if joint_ops or (existing_joints and new_asset_id != asset_id):
        with store.open_asset_path(new_asset_id, purpose="internal") as new_glb:
            new_names = set(joints.part_names(new_glb))
        merged = _existing_joints_to_declare(existing_joints, new_names)
        for op in joint_ops:
            part_name = op["target"]["part"]
            if part_name in new_names:
                merged[part_name] = dict(op["params"])
            else:
                reconfirm.append(op["id"])
        if merged:
            try:
                checked = joints.apply(store, new_asset_id, merged)
            except Problem as exc:
                raise Problem(
                    422,
                    tr("关节应用失败：{detail}", detail=str(exc)),
                    code="INVALID_JOINT",
                ) from exc
            for warning in checked.get("warnings") or []:
                notes.append(str(warning))
            applied_set.update(op["id"] for op in joint_ops if op["target"]["part"] in new_names)

    applied = [op["id"] for op in cleaned if op["id"] in applied_set]
    return {
        "assetId": new_asset_id,
        "applied": applied,
        "reconfirm": reconfirm,
        "notes": notes,
    }
