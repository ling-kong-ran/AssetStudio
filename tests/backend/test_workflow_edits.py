"""Tests for Phase 2c non-destructive touch-up edits (GLB writer, parts, textures, joints)."""

from __future__ import annotations

import base64
from io import BytesIO
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest

from core_daemon.store import Problem, Store, inspect_glb_bytes_meta
from core_daemon.workflow import edits
from core_daemon.workflow.records import Records


# ---------------------------------------------------------------------------
# Raw GLB builder (struct + json, no third-party glTF library)
# ---------------------------------------------------------------------------


def _png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _box_mesh_arrays(
    lo: tuple[float, float, float], hi: tuple[float, float, float]
) -> tuple[bytes, bytes, bytes, list[float], list[float]]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype="<f4",
    )
    uvs = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype="<f4",
    )
    # 12 triangles forming a closed CCW box.
    tris = np.array(
        [
            0, 2, 1, 0, 3, 2,
            4, 5, 6, 4, 6, 7,
            0, 1, 5, 0, 5, 4,
            2, 3, 7, 2, 7, 6,
            0, 4, 7, 0, 7, 3,
            1, 2, 6, 1, 6, 5,
        ],
        dtype="<u2",
    )
    return (
        verts.tobytes(),
        uvs.tobytes(),
        tris.tobytes(),
        verts.min(axis=0).tolist(),
        verts.max(axis=0).tolist(),
    )


def _quat_axis_angle(axis: tuple[float, float, float], deg: float) -> list[float]:
    v = np.asarray(axis, dtype=np.float64)
    v /= np.linalg.norm(v)
    half = math.radians(deg) / 2.0
    s = math.sin(half)
    return [float(v[0] * s), float(v[1] * s), float(v[2] * s), float(math.cos(half))]


def _quat_to_rot(q: list[float]) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _node_mat(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    r = _quat_to_rot(node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    m[:3, :3] = r * s
    m[:3, 3] = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    return m


def _world_matrix(gltf: dict[str, Any], node_name: str) -> np.ndarray:
    nodes = gltf["nodes"]
    parents: dict[int, int] = {}
    target_idx = None
    for idx, node in enumerate(nodes):
        if node.get("name") == node_name:
            target_idx = idx
        for child in node.get("children") or []:
            parents[child] = idx
    assert target_idx is not None, f"node {node_name!r} not found"
    chain = [target_idx]
    while chain[-1] in parents:
        chain.append(parents[chain[-1]])
    mat = np.eye(4, dtype=np.float64)
    for idx in reversed(chain):
        mat = mat @ _node_mat(nodes[idx])
    return mat


def _unpack_glb_chunks(raw: bytes) -> tuple[dict[str, Any], bytes, bytes, bytes]:
    """Return (parsed_json, raw_json_chunk, raw_bin_chunk, header)."""
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2 and total_len == len(raw)
    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    assert json_type == b"JSON" and json_len % 4 == 0
    raw_json = raw[20 : 20 + json_len]
    gltf = json.loads(raw_json.decode("utf-8"))
    pos = 20 + json_len
    raw_bin = b""
    if pos < total_len:
        bin_len, bin_type = struct.unpack_from("<I4s", raw, pos)
        assert bin_type == b"BIN\x00" and bin_len % 4 == 0
        raw_bin = raw[pos + 8 : pos + 8 + bin_len]
        assert pos + 8 + bin_len == total_len
    return gltf, raw_json, raw_bin, raw[:12]


def _extract_image(raw_glb: bytes, img_idx: int = 0) -> Image.Image:
    gltf, _, raw_bin, _ = _unpack_glb_chunks(raw_glb)
    desc = gltf["images"][img_idx]
    if "bufferView" in desc:
        bv = gltf["bufferViews"][desc["bufferView"]]
        off = bv.get("byteOffset", 0)
        img_bytes = raw_bin[off : off + bv["byteLength"]]
    else:
        _, payload = desc["uri"].split(",", 1)
        img_bytes = base64.b64decode(payload)
    im = Image.open(BytesIO(img_bytes))
    im.load()
    return im


def _build_raw_glb(
    *,
    image: Image.Image | None = None,
    image_as_data_uri: bool = False,
    shared_materials: bool = False,
    parent_translation: list[float] | None = None,
    parent_rotation: list[float] | None = None,
    parent_scale: list[float] | None = None,
    child_translation: list[float] | None = None,
    child_rotation: list[float] | None = None,
    child_scale: list[float] | None = None,
    standalone_translation: list[float] | None = None,
    standalone_rotation: list[float] | None = None,
    standalone_scale: list[float] | None = None,
) -> bytes:
    """Build a raw-bytes GLB with 2 meshes, a Parent->Child hierarchy + StandAlone node, and 1 textured material.

    When the image is stored in a bufferView, Mesh 1's bufferViews are placed AFTER the image so replacing
    the image with a larger PNG exercises bufferView relocation and byteOffset fixups.
    """
    if image is None:
        image = Image.new("RGBA", (64, 64), (30, 80, 180, 255))
    img_bytes = _png_bytes(image)

    v0, uv0, i0, min0, max0 = _box_mesh_arrays((0.0, 0.0, 0.0), (0.4, 0.3, 0.2))
    v1, uv1, i1, min1, max1 = _box_mesh_arrays((-0.3, 0.0, -0.2), (0.3, 0.3, 0.2))

    bin_buf = bytearray()
    views: list[dict[str, Any]] = []

    def add_view(chunk: bytes, *, target: int | None = None) -> int:
        pad = (-len(bin_buf)) % 4
        if pad:
            bin_buf.extend(b"\x00" * pad)
        off = len(bin_buf)
        bin_buf.extend(chunk)
        entry: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(chunk)}
        if target is not None:
            entry["target"] = target
        views.append(entry)
        return len(views) - 1

    bv_v0 = add_view(v0, target=34962)
    bv_uv0 = add_view(uv0, target=34962)
    bv_i0 = add_view(i0, target=34963)

    if image_as_data_uri:
        image_desc: dict[str, Any] = {"uri": _data_url(img_bytes), "mimeType": "image/png"}
    else:
        bv_img = add_view(img_bytes)
        image_desc = {"bufferView": bv_img, "mimeType": "image/png"}

    bv_v1 = add_view(v1, target=34962)
    bv_uv1 = add_view(uv1, target=34962)
    bv_i1 = add_view(i1, target=34963)

    if len(bin_buf) % 4:
        bin_buf.extend(b"\x00" * (4 - len(bin_buf) % 4))

    materials: list[dict[str, Any]] = [
        {
            "name": "PaintMat",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.7,
            },
        }
    ]
    mat_for_mesh1 = 0
    if shared_materials:
        materials.append(
            {
                "name": "TrimMat",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.5,
                },
            }
        )
        mat_for_mesh1 = 1

    parent_node: dict[str, Any] = {"name": "Parent", "children": [1]}
    if parent_translation is not None:
        parent_node["translation"] = parent_translation
    if parent_rotation is not None:
        parent_node["rotation"] = parent_rotation
    if parent_scale is not None:
        parent_node["scale"] = parent_scale

    child_node: dict[str, Any] = {"name": "Child", "mesh": 0}
    if child_translation is not None:
        child_node["translation"] = child_translation
    if child_rotation is not None:
        child_node["rotation"] = child_rotation
    if child_scale is not None:
        child_node["scale"] = child_scale

    standalone_node: dict[str, Any] = {"name": "StandAlone", "mesh": 1}
    if standalone_translation is not None:
        standalone_node["translation"] = standalone_translation
    if standalone_rotation is not None:
        standalone_node["rotation"] = standalone_rotation
    if standalone_scale is not None:
        standalone_node["scale"] = standalone_scale

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "test_workflow_edits"},
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [parent_node, child_node, standalone_node],
        "meshes": [
            {
                "name": "ChildMesh",
                "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}],
            },
            {
                "name": "StandAloneMesh",
                "primitives": [
                    {"attributes": {"POSITION": 3, "TEXCOORD_0": 4}, "indices": 5, "material": mat_for_mesh1}
                ],
            },
        ],
        "materials": materials,
        "textures": [{"source": 0}],
        "images": [image_desc],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": bv_v0, "componentType": 5126, "count": 8, "type": "VEC3", "min": min0, "max": max0},
            {"bufferView": bv_uv0, "componentType": 5126, "count": 8, "type": "VEC2"},
            {"bufferView": bv_i0, "componentType": 5123, "count": 36, "type": "SCALAR"},
            {"bufferView": bv_v1, "componentType": 5126, "count": 8, "type": "VEC3", "min": min1, "max": max1},
            {"bufferView": bv_uv1, "componentType": 5126, "count": 8, "type": "VEC2"},
            {"bufferView": bv_i1, "componentType": 5123, "count": 36, "type": "SCALAR"},
        ],
    }

    raw_json = json.dumps(gltf, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    raw_json += b" " * ((-len(raw_json)) % 4)
    total = 12 + 8 + len(raw_json) + 8 + len(bin_buf)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(raw_json), b"JSON")
        + raw_json
        + struct.pack("<I4s", len(bin_buf), b"BIN\x00")
        + bytes(bin_buf)
    )


def _mesh0_local_corners() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.4, 0.3, 0.0],
            [0.0, 0.3, 0.0],
            [0.0, 0.0, 0.2],
            [0.4, 0.0, 0.2],
            [0.4, 0.3, 0.2],
            [0.0, 0.3, 0.2],
        ],
        dtype=np.float64,
    )


def _mesh1_local_corners() -> np.ndarray:
    return np.array(
        [
            [-0.3, 0.0, -0.2],
            [0.3, 0.0, -0.2],
            [0.3, 0.3, -0.2],
            [-0.3, 0.3, -0.2],
            [-0.3, 0.0, 0.2],
            [0.3, 0.0, 0.2],
            [0.3, 0.3, 0.2],
            [-0.3, 0.3, 0.2],
        ],
        dtype=np.float64,
    )


def _transform_points(mat: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ mat[:3, :3].T + mat[:3, 3]


# ---------------------------------------------------------------------------
# 1. GLB reader / writer tests
# ---------------------------------------------------------------------------


def test_glb_roundtrip_no_change_keeps_bin_byte_identical_and_json_equal(tmp_path: Path) -> None:
    for use_uri in (False, True):
        raw_in = _build_raw_glb(
            image_as_data_uri=use_uri,
            parent_translation=[1.0, 0.5, -0.25],
            parent_rotation=_quat_axis_angle((0, 1, 0), 45.0),
            parent_scale=[1.5, 1.5, 1.5],
            child_translation=[0.2, 0.1, 0.0],
        )
        src = tmp_path / f"in_{int(use_uri)}.glb"
        src.write_bytes(raw_in)

        out = edits.apply_to_glb(src, [], tmp_path / f"out_{int(use_uri)}")
        raw_out = Path(out["path"]).read_bytes()

        in_json, _, in_bin, _ = _unpack_glb_chunks(raw_in)
        out_json, out_json_raw, out_bin, _ = _unpack_glb_chunks(raw_out)

        assert out_json == in_json
        assert out_bin == in_bin
        assert len(out_json_raw) % 4 == 0
        assert len(out_bin) % 4 == 0
        stripped = out_json_raw.rstrip(b" ")
        assert out_json_raw[len(stripped) :] == b" " * (len(out_json_raw) - len(stripped))
        assert inspect_glb_bytes_meta(raw_out)["mesh_count"] == 2


def test_glb_writer_relocates_later_bufferviews_when_image_grows_and_pads_correctly(tmp_path: Path) -> None:
    raw_in = _build_raw_glb(image=Image.new("RGBA", (64, 64), (10, 20, 30, 255)), image_as_data_uri=False)
    src = tmp_path / "grow.glb"
    src.write_bytes(raw_in)
    in_json, _, in_bin, _ = _unpack_glb_chunks(raw_in)

    rng = np.random.default_rng(7)
    noisy = rng.integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
    noisy[..., 3] = 255
    buf = BytesIO()
    Image.fromarray(noisy, mode="RGBA").save(buf, format="PNG")
    layer_path = edits.save_layer(SimpleNamespace(root=tmp_path / "store"), "run_1", _data_url(buf.getvalue()))

    op = {
        "id": "tex_grow",
        "tool": "texture",
        "by": "user",
        "enabled": True,
        "label": "noisy",
        "target": {"material": "PaintMat", "slot": "baseColor"},
        "params": {},
        "strokes": [],
        "layerPath": str(layer_path),
    }
    res = edits.apply_to_glb(src, [op], tmp_path / "out_grow")
    assert res["applied"] == ["tex_grow"]
    raw_out = Path(res["path"]).read_bytes()
    out_json, out_json_raw, out_bin, _ = _unpack_glb_chunks(raw_out)

    assert len(out_json_raw) % 4 == 0
    assert out_json_raw[len(out_json_raw.rstrip(b" ")) :] == b" " * (len(out_json_raw) - len(out_json_raw.rstrip(b" ")))
    assert len(out_bin) % 4 == 0
    assert out_json["buffers"][0]["byteLength"] == len(out_bin)
    assert inspect_glb_bytes_meta(raw_out)["mesh_count"] == 2

    img_bv_idx = in_json["images"][0]["bufferView"]
    old_img_bv = in_json["bufferViews"][img_bv_idx]
    new_img_bv = out_json["bufferViews"][img_bv_idx]
    assert new_img_bv["byteLength"] > old_img_bv["byteLength"]

    for idx, (old_bv, new_bv) in enumerate(zip(in_json["bufferViews"], out_json["bufferViews"], strict=True)):
        if idx == img_bv_idx:
            continue
        old_off = old_bv.get("byteOffset", 0)
        new_off = new_bv.get("byteOffset", 0)
        assert new_bv["byteLength"] == old_bv["byteLength"]
        assert new_off % 4 == 0
        assert out_bin[new_off : new_off + new_bv["byteLength"]] == in_bin[old_off : old_off + old_bv["byteLength"]]
        if old_off > old_img_bv["byteOffset"]:
            assert new_off > old_off

    # Verify BIN padding bytes between views and after the last view are all zeros.
    ordered_views = sorted(
        ((bv.get("byteOffset", 0), bv.get("byteOffset", 0) + bv["byteLength"]) for bv in out_json["bufferViews"]),
        key=lambda pair: pair[0],
    )
    cursor = 0
    for start, end in ordered_views:
        if start > cursor:
            assert out_bin[cursor:start] == b"\x00" * (start - cursor)
        cursor = max(cursor, end)
    assert out_bin[cursor:] == b"\x00" * (len(out_bin) - cursor)

    decoded = np.asarray(_extract_image(raw_out, 0).convert("RGBA"))
    assert np.array_equal(decoded, noisy)


def test_glb_writer_data_uri_image_edit_keeps_bin_unchanged(tmp_path: Path) -> None:
    raw_in = _build_raw_glb(image=Image.new("RGB", (64, 64), (20, 40, 200)), image_as_data_uri=True)
    src = tmp_path / "uri.glb"
    src.write_bytes(raw_in)
    _, _, in_bin, _ = _unpack_glb_chunks(raw_in)

    op = {
        "id": "tex_uri",
        "tool": "texture",
        "by": "user",
        "enabled": True,
        "label": "dab",
        "target": {"material": "PaintMat", "slot": "baseColor"},
        "params": {},
        "strokes": [
            {
                "tool": "brush",
                "color": [255, 0, 0],
                "size": 0.25,
                "hardness": 1.0,
                "opacity": 1.0,
                "points": [{"uv": [0.5, 0.5], "uvPerMetre": 1.0}],
            }
        ],
        "layerPath": None,
    }
    res = edits.apply_to_glb(src, [op], tmp_path / "out_uri")
    raw_out = Path(res["path"]).read_bytes()
    out_json, _, out_bin, _ = _unpack_glb_chunks(raw_out)

    assert out_bin == in_bin
    assert out_json["images"][0]["uri"].startswith("data:image/png;base64,")
    arr = np.asarray(_extract_image(raw_out, 0).convert("RGB"))
    assert tuple(arr[32, 32]) == (255, 0, 0)
    assert tuple(arr[2, 2]) == (20, 40, 200)


# ---------------------------------------------------------------------------
# 2. Part ops tests
# ---------------------------------------------------------------------------


def test_part_ops_root_translate_rotate_scale_about_own_origin(tmp_path: Path) -> None:
    raw_in = _build_raw_glb(
        standalone_translation=[2.0, 1.0, -0.5],
        standalone_rotation=_quat_axis_angle((0, 0, 1), 20.0),
        standalone_scale=[1.0, 1.5, 0.5],
    )
    src = tmp_path / "root_part.glb"
    src.write_bytes(raw_in)
    in_json, _, _, _ = _unpack_glb_chunks(raw_in)

    corners_local = _mesh1_local_corners()
    m_before = _world_matrix(in_json, "StandAlone")
    origin_before = m_before[:3, 3].copy()

    dt = np.array([0.5, -0.25, 1.2], dtype=np.float64)
    q = _quat_axis_angle((0, 1, 0), 90.0)
    s = np.array([2.0, 0.5, 1.5], dtype=np.float64)
    ops = [
        {
            "id": "p_trs",
            "tool": "part",
            "by": "user",
            "enabled": True,
            "label": "move",
            "target": {"part": "StandAlone"},
            "params": {"translate": dt.tolist(), "rotate": q, "scale": s.tolist()},
        }
    ]
    res = edits.apply_to_glb(src, ops, tmp_path / "out_root")
    assert res["applied"] == ["p_trs"]
    out_json, _, _, _ = _unpack_glb_chunks(Path(res["path"]).read_bytes())

    m_after = _world_matrix(out_json, "StandAlone")
    corners_after = _transform_points(m_after, corners_local)

    r_op = _quat_to_rot(q)
    # rotate is a world-frame delta, scale multiplies the part's own scale (the touch-up stage's meaning)
    expected = corners_local @ (r_op @ m_before[:3, :3] @ np.diag(s)).T + (origin_before + dt)
    assert np.allclose(m_after[:3, 3], origin_before + dt, atol=1e-5)
    assert np.allclose(corners_after, expected, atol=1e-5)


@pytest.mark.parametrize(
    "parent_scale,parent_deg",
    [
        ([2.0, 2.0, 2.0], 90.0),
        ([2.0, 0.5, 3.0], 37.0),
    ],
)
def test_part_ops_child_under_rotated_and_scaled_parent(
    tmp_path: Path, parent_scale: list[float], parent_deg: float
) -> None:
    raw_in = _build_raw_glb(
        parent_translation=[1.5, -0.5, 2.0],
        parent_rotation=_quat_axis_angle((0, 1, 0), parent_deg),
        parent_scale=parent_scale,
        child_translation=[0.3, 0.4, -0.2],
        child_rotation=_quat_axis_angle((1, 0, 0), 25.0),
        child_scale=[1.2, 0.8, 1.0],
    )
    src = tmp_path / "child_part.glb"
    src.write_bytes(raw_in)
    in_json, _, _, _ = _unpack_glb_chunks(raw_in)

    corners_local = _mesh0_local_corners()
    m_before = _world_matrix(in_json, "Child")
    origin_before = m_before[:3, 3].copy()

    dt = np.array([0.75, -0.4, 0.3], dtype=np.float64)
    q_op = _quat_axis_angle((0, 0, 1), 60.0)
    s_op = np.array([1.5, 2.0, 0.5], dtype=np.float64)
    ops = [
        {"id": "c_t", "tool": "part", "target": {"part": "Child"}, "params": {"translate": dt.tolist()}},
        {"id": "c_r", "tool": "part", "target": {"part": "Child"}, "params": {"rotate": q_op}},
        {"id": "c_s", "tool": "part", "target": {"part": "Child"}, "params": {"scale": s_op.tolist()}},
    ]
    res = edits.apply_to_glb(src, ops, tmp_path / f"out_{parent_deg}")
    assert res["applied"] == ["c_t", "c_r", "c_s"]

    out_json, _, _, _ = _unpack_glb_chunks(Path(res["path"]).read_bytes())
    assert out_json["nodes"][0] == in_json["nodes"][0]

    m_after = _world_matrix(out_json, "Child")
    corners_after = _transform_points(m_after, corners_local)

    origin_1 = origin_before + dt
    r_op = _quat_to_rot(q_op)
    c3 = corners_local @ (r_op @ m_before[:3, :3] @ np.diag(s_op)).T + origin_1

    assert np.allclose(m_after[:3, 3], origin_1, atol=1e-5)
    assert np.allclose(corners_after, c3, atol=1e-5)


def test_part_ops_mirror_copy_disabled_and_order_matters(tmp_path: Path) -> None:
    raw_in = _build_raw_glb(
        parent_translation=[1.0, 0.2, 0.0],
        parent_rotation=_quat_axis_angle((0, 1, 0), 30.0),
        parent_scale=[1.5, 1.5, 1.5],
        child_translation=[0.4, 0.0, 0.1],
        standalone_translation=[1.5, 0.0, 0.0],
    )
    src = tmp_path / "mirror.glb"
    src.write_bytes(raw_in)
    in_json, _, in_bin, _ = _unpack_glb_chunks(raw_in)

    disabled_ops = [
        {
            "id": "off1",
            "tool": "part",
            "enabled": False,
            "target": {"part": "Child"},
            "params": {"translate": [5.0, 0.0, 0.0], "mirrorCopy": True},
        },
        {
            "id": "off2",
            "tool": "texture",
            "enabled": False,
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "brush",
                    "color": [255, 0, 0],
                    "size": 0.5,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.5, 0.5], "uvPerMetre": 1.0}],
                }
            ],
        },
    ]
    res_off = edits.apply_to_glb(src, disabled_ops, tmp_path / "out_off")
    assert res_off["applied"] == [] and res_off["reconfirm"] == []
    off_json, _, off_bin, _ = _unpack_glb_chunks(Path(res_off["path"]).read_bytes())
    assert off_json == in_json and off_bin == in_bin

    res_m = edits.apply_to_glb(
        src,
        [{"id": "m1", "tool": "part", "target": {"part": "Child"}, "params": {"mirrorCopy": True}}],
        tmp_path / "out_m",
    )
    m_json, _, m_bin, _ = _unpack_glb_chunks(Path(res_m["path"]).read_bytes())
    assert m_bin == in_bin
    assert len(m_json["nodes"]) == len(in_json["nodes"]) + 1
    assert any(n.get("name") == "Child_mirror" for n in m_json["nodes"])

    corners = _mesh0_local_corners()
    orig_world = _transform_points(_world_matrix(m_json, "Child"), corners)
    mir_world = _transform_points(_world_matrix(m_json, "Child_mirror"), corners)
    expected_mir = orig_world.copy()
    expected_mir[:, 0] *= -1.0
    assert np.allclose(mir_world, expected_mir, atol=1e-5)

    # Scale multiplies the part's own scale, so a world rotation and a scale give the same result in either order.
    op_rot = {
        "id": "o_rot",
        "tool": "part",
        "target": {"part": "StandAlone"},
        "params": {"rotate": _quat_axis_angle((0, 1, 0), 90.0)},
    }
    op_scl = {
        "id": "o_scl",
        "tool": "part",
        "target": {"part": "StandAlone"},
        "params": {"scale": [3.0, 1.0, 1.0]},
    }
    r_rs = edits.apply_to_glb(src, [op_rot, op_scl], tmp_path / "ord_rs")
    r_sr = edits.apply_to_glb(src, [op_scl, op_rot], tmp_path / "ord_sr")
    j_rs, _, _, _ = _unpack_glb_chunks(Path(r_rs["path"]).read_bytes())
    j_sr, _, _, _ = _unpack_glb_chunks(Path(r_sr["path"]).read_bytes())

    c_local = _mesh1_local_corners()
    c_rs = _transform_points(_world_matrix(j_rs, "StandAlone"), c_local)
    c_sr = _transform_points(_world_matrix(j_sr, "StandAlone"), c_local)
    assert np.allclose(c_rs, c_sr, atol=1e-5)
    assert np.ptp(c_rs[:, 0]) == pytest.approx(0.4, abs=1e-4)
    assert np.ptp(c_rs[:, 2]) == pytest.approx(1.8, abs=1e-4)


# ---------------------------------------------------------------------------
# 3. Texture ops tests
# ---------------------------------------------------------------------------


def test_texture_brush_position_hardness_and_opacity(tmp_path: Path) -> None:
    base = Image.new("RGB", (128, 128), (20, 40, 200))
    src = tmp_path / "tex.glb"
    src.write_bytes(_build_raw_glb(image=base))

    ops = [
        {
            "id": "t_dabs",
            "tool": "texture",
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "brush",
                    "color": [240, 20, 10],
                    "size": 0.25,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [
                        {"uv": [0.25, 0.75], "pos": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0], "uvPerMetre": 0.5}
                    ],
                },
                {
                    "tool": "brush",
                    "color": [10, 230, 30],
                    "size": 0.5,
                    "hardness": 0.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.75, 0.25], "uvPerMetre": 0.5}],
                },
                {
                    "tool": "brush",
                    "color": [220, 200, 0],
                    "size": 0.375,
                    "hardness": 1.0,
                    "opacity": 0.5,
                    "points": [{"uv": [0.25, 0.25], "uvPerMetre": 0.5}],
                },
            ],
        }
    ]
    out_dir = tmp_path / "out_tex"
    res = edits.apply_to_glb(src, ops, out_dir)
    assert res["applied"] == ["t_dabs"]

    layer_files = list(out_dir.glob("*.png"))
    assert len(layer_files) == 1
    layer_arr = np.asarray(Image.open(layer_files[0]).convert("RGBA"))
    final_arr = np.asarray(_extract_image(Path(res["path"]).read_bytes(), 0).convert("RGB"))

    assert tuple(final_arr[96, 32]) == (240, 20, 10)
    assert tuple(final_arr[96, 39]) == (240, 20, 10)
    assert layer_arr[96, 39, 3] == 255
    assert tuple(final_arr[96, 41]) == (20, 40, 200)
    assert layer_arr[96, 41, 3] == 0

    a_center = int(layer_arr[32, 96, 3])
    a_mid = int(layer_arr[32, 104, 3])
    a_outer = int(layer_arr[32, 108, 3])
    a_far = int(layer_arr[32, 114, 3])
    assert a_center >= 250
    assert 90 <= a_mid <= 165
    assert 10 <= a_outer < a_mid
    assert a_far == 0

    assert 126 <= int(layer_arr[32, 32, 3]) <= 129
    assert tuple(final_arr[32, 32]) == pytest.approx((120, 120, 100), abs=2)

    cleaned = edits.clean_ops(ops, node_names={"Parent", "Child", "StandAlone"}, materials={"PaintMat"})
    pt0 = cleaned[0]["strokes"][0]["points"][0]
    assert pt0["pos"] == [0.0, 0.0, 0.0] and pt0["normal"] == [0.0, 1.0, 0.0]


def test_texture_eraser_clone_imported_layer_and_single_layer_file(tmp_path: Path) -> None:
    base_arr = np.zeros((64, 64, 3), dtype=np.uint8)
    base_arr[:, :32] = (40, 40, 40)
    base_arr[:, 32:] = (10, 240, 30)
    src = tmp_path / "clone_erase.glb"
    src.write_bytes(_build_raw_glb(image=Image.fromarray(base_arr, mode="RGB")))

    imp_arr = np.zeros((64, 64, 4), dtype=np.uint8)
    imp_arr[48:60, 4:20] = (220, 20, 200, 255)
    fake_store = SimpleNamespace(root=tmp_path / "store")
    layer_path = edits.save_layer(fake_store, "run_1", _data_url(_png_bytes(Image.fromarray(imp_arr, mode="RGBA"))))

    ops = [
        {
            "id": "op_imp",
            "tool": "texture",
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "layerPath": layer_path,
            "strokes": [],
        },
        {
            "id": "op_brush",
            "tool": "texture",
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "brush",
                    "color": [250, 20, 20],
                    "size": 0.375,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.5, 0.5], "uvPerMetre": 1.0}],
                },
                {
                    "tool": "brush",
                    "color": [250, 230, 10],
                    "size": 0.25,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.75, 0.75], "uvPerMetre": 1.0}],
                },
            ],
        },
        {
            "id": "op_erase",
            "tool": "texture",
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "eraser",
                    "size": 0.1875,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.5, 0.5], "uvPerMetre": 1.0}],
                },
                {
                    "tool": "eraser",
                    "size": 0.125,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [8.5 / 64.0, 54.5 / 64.0], "uvPerMetre": 1.0}],
                },
                {
                    "tool": "eraser",
                    "size": 0.125,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [50.5 / 64.0, 10.5 / 64.0], "uvPerMetre": 1.0}],
                },
            ],
        },
        {
            "id": "op_clone",
            "tool": "texture",
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "clone",
                    "size": 0.1875,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "cloneOffsetUv": [0.5, 0.0],
                    "points": [{"uv": [0.25, 0.25], "uvPerMetre": 1.0}],
                },
                {
                    "tool": "clone",
                    "size": 0.1875,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "cloneOffsetUv": [0.5, 0.0],
                    "points": [{"uv": [0.25, 0.75], "uvPerMetre": 1.0}],
                },
            ],
        },
    ]
    out_dir = tmp_path / "out_ce"
    res = edits.apply_to_glb(src, ops, out_dir)
    assert res["applied"] == ["op_imp", "op_brush", "op_erase", "op_clone"]

    layer_files = list(out_dir.glob("*.png"))
    assert len(layer_files) == 1
    layer_arr = np.asarray(Image.open(layer_files[0]).convert("RGBA"))
    final_arr = np.asarray(_extract_image(Path(res["path"]).read_bytes(), 0).convert("RGB"))

    assert layer_arr[32, 31, 3] == 0 and tuple(final_arr[32, 31]) == (40, 40, 40)
    assert layer_arr[32, 32, 3] == 0 and tuple(final_arr[32, 32]) == (10, 240, 30)
    assert tuple(final_arr[40, 32]) == (250, 20, 20)
    assert tuple(final_arr[10, 50]) == (10, 240, 30)
    assert tuple(final_arr[54, 16]) == (220, 20, 200)
    assert layer_arr[54, 8, 3] == 0 and tuple(final_arr[54, 8]) == (40, 40, 40)
    assert tuple(final_arr[16, 16]) == (10, 240, 30)
    assert tuple(final_arr[48, 16]) == (250, 230, 10)


def test_shared_texture_used_by_two_materials_changed_once_and_noted(tmp_path: Path) -> None:
    src = tmp_path / "shared.glb"
    src.write_bytes(_build_raw_glb(image=Image.new("RGB", (64, 64), (50, 50, 50)), shared_materials=True))

    ops = [
        {
            "id": "s1",
            "tool": "texture",
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "brush",
                    "color": [255, 0, 0],
                    "size": 0.25,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.25, 0.5], "uvPerMetre": 1.0}],
                }
            ],
        },
        {
            "id": "s2",
            "tool": "texture",
            "target": {"material": "TrimMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "brush",
                    "color": [0, 255, 0],
                    "size": 0.25,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.75, 0.5], "uvPerMetre": 1.0}],
                }
            ],
        },
    ]
    out_dir = tmp_path / "out_shared"
    res = edits.apply_to_glb(src, ops, out_dir)
    assert res["applied"] == ["s1", "s2"]
    assert len(list(out_dir.glob("*.png"))) == 1
    assert len(res["notes"]) == 1
    assert "PaintMat" in res["notes"][0] and "TrimMat" in res["notes"][0]

    raw_out = Path(res["path"]).read_bytes()
    out_json, _, _, _ = _unpack_glb_chunks(raw_out)
    assert len(out_json["images"]) == 1
    arr = np.asarray(_extract_image(raw_out, 0).convert("RGB"))
    assert tuple(arr[32, 16]) == (255, 0, 0)
    assert tuple(arr[32, 48]) == (0, 255, 0)


# ---------------------------------------------------------------------------
# 4. Joint validation, unknown targets ("reconfirm"), and rerun_from
# ---------------------------------------------------------------------------


def test_joint_ops_validate_through_joints_declare_with_chinese_422() -> None:
    valid = edits.clean_ops(
        [
            {
                "id": "j1",
                "tool": "joint",
                "target": {"part": "Lid"},
                "params": {"type": "hinge", "axis": "X", "range": [-100, 0], "parent": "Body"},
            }
        ],
        node_names={"Body", "Lid"},
        materials=set(),
    )
    assert len(valid) == 1 and valid[0]["status"] == "ok"

    with pytest.raises(Problem) as exc_axis:
        edits.clean_ops(
            [
                {
                    "id": "j_bad_axis",
                    "tool": "joint",
                    "target": {"part": "Lid"},
                    "params": {"type": "hinge", "axis": "NOT_AN_AXIS", "range": [-90, 0]},
                }
            ],
            node_names={"Body", "Lid"},
            materials=set(),
        )
    assert exc_axis.value.status == 422
    assert any("\u4e00" <= ch <= "\u9fff" for ch in str(exc_axis.value))

    with pytest.raises(Problem) as exc_zero:
        edits.clean_ops(
            [
                {
                    "id": "j_zero",
                    "tool": "joint",
                    "target": {"part": "Lid"},
                    "params": {"type": "spin", "axis": [0, 0, 0]},
                }
            ],
            node_names={"Body", "Lid"},
            materials=set(),
        )
    assert exc_zero.value.status == 422
    assert any("\u4e00" <= ch <= "\u9fff" for ch in str(exc_zero.value))

    with pytest.raises(Problem) as exc_loop:
        edits.clean_ops(
            [
                {
                    "id": "ja",
                    "tool": "joint",
                    "target": {"part": "Body"},
                    "params": {"type": "spin", "axis": "Y", "parent": "Lid"},
                },
                {
                    "id": "jb",
                    "tool": "joint",
                    "target": {"part": "Lid"},
                    "params": {"type": "spin", "axis": "Y", "parent": "Body"},
                },
            ],
            node_names={"Body", "Lid"},
            materials=set(),
        )
    assert exc_loop.value.status == 422
    assert any("\u4e00" <= ch <= "\u9fff" for ch in str(exc_loop.value))


def test_unknown_part_or_material_marked_reconfirm_while_other_ops_apply(tmp_path: Path) -> None:
    src = tmp_path / "reconfirm.glb"
    src.write_bytes(_build_raw_glb(image=Image.new("RGB", (64, 64), (10, 10, 10))))

    raw_ops = [
        {"id": "bad_part", "tool": "part", "target": {"part": "GonePart"}, "params": {"translate": [1.0, 0.0, 0.0]}},
        {"id": "good_part", "tool": "part", "target": {"part": "StandAlone"}, "params": {"translate": [0.0, 2.0, 0.0]}},
        {
            "id": "bad_mat",
            "tool": "texture",
            "target": {"material": "GoneMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "brush",
                    "color": [255, 255, 255],
                    "size": 0.2,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.5, 0.5], "uvPerMetre": 1.0}],
                }
            ],
        },
        {
            "id": "good_mat",
            "tool": "texture",
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "brush",
                    "color": [0, 200, 255],
                    "size": 0.25,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.5, 0.5], "uvPerMetre": 1.0}],
                }
            ],
        },
        {
            "id": "bad_joint",
            "tool": "joint",
            "target": {"part": "GoneJointPart"},
            "params": {"type": "spin", "axis": "Y"},
        },
    ]

    cleaned = edits.clean_ops(raw_ops, node_names={"Parent", "Child", "StandAlone"}, materials={"PaintMat"})
    by_id = {op["id"]: op for op in cleaned}
    assert by_id["bad_part"]["status"] == "reconfirm"
    assert by_id["bad_mat"]["status"] == "reconfirm"
    assert by_id["bad_joint"]["status"] == "reconfirm"
    assert by_id["good_part"]["status"] == "ok"
    assert by_id["good_mat"]["status"] == "ok"

    res = edits.apply_to_glb(src, raw_ops, tmp_path / "out_rec")
    assert res["reconfirm"] == ["bad_part", "bad_mat", "bad_joint"]
    assert res["applied"] == ["good_part", "good_mat"]
    assert len(res["notes"]) == 3

    out_bytes = Path(res["path"]).read_bytes()
    out_json, _, _, _ = _unpack_glb_chunks(out_bytes)
    assert np.allclose(_world_matrix(out_json, "StandAlone")[:3, 3], [0.0, 2.0, 0.0], atol=1e-5)
    arr = np.asarray(_extract_image(out_bytes, 0).convert("RGB"))
    assert tuple(arr[32, 32]) == (0, 200, 255)


def test_rerun_from_rules() -> None:
    part_op = {"id": "p", "tool": "part", "enabled": True}
    tex_op = {"id": "t", "tool": "texture", "enabled": True}
    joint_op = {"id": "j", "tool": "joint", "enabled": True}
    disabled_part = {"id": "dp", "tool": "part", "enabled": False}

    assert edits.rerun_from([]) is None
    assert edits.rerun_from([disabled_part]) is None
    assert edits.rerun_from([part_op]) == "join"
    assert edits.rerun_from([tex_op]) == "join"
    assert edits.rerun_from([part_op, tex_op]) == "join"
    assert edits.rerun_from([joint_op]) == "iface"
    assert edits.rerun_from([disabled_part, joint_op]) == "iface"
    assert edits.rerun_from([part_op, joint_op]) == "join"
    assert edits.rerun_from([tex_op, joint_op]) == "join"


# ---------------------------------------------------------------------------
# 5. apply_to_asset with real Store & save_layer validation
# ---------------------------------------------------------------------------


def test_apply_to_asset_creates_derived_version_and_leaves_old_unchanged(tmp_path: Path) -> None:
    store = Store(tmp_path / "library")
    raw_in = _build_raw_glb(
        image=Image.new("RGB", (64, 64), (80, 90, 100)),
        child_translation=[0.0, 0.3, -0.2],
        standalone_translation=[0.0, 0.0, 0.0],
    )
    imported = store.import_bytes(raw_in, "prop.glb", source="local", category="scene_prop", tags=["test"])
    old_id = imported["id"]
    old_bytes = store.read_asset_bytes(old_id)
    assert store.joints(old_id) == []

    ops = [
        {"id": "a_part", "tool": "part", "target": {"part": "Child"}, "params": {"translate": [0.0, 0.1, 0.0]}},
        {
            "id": "a_tex",
            "tool": "texture",
            "target": {"material": "PaintMat", "slot": "baseColor"},
            "strokes": [
                {
                    "tool": "brush",
                    "color": [250, 120, 30],
                    "size": 0.25,
                    "hardness": 1.0,
                    "opacity": 1.0,
                    "points": [{"uv": [0.5, 0.5], "uvPerMetre": 1.0}],
                }
            ],
        },
        {
            "id": "a_joint",
            "tool": "joint",
            "target": {"part": "Child"},
            "params": {"type": "hinge", "axis": "X", "range": [-90, 0], "parent": "StandAlone"},
        },
        {"id": "a_missing", "tool": "part", "target": {"part": "MissingNode"}, "params": {"translate": [1, 0, 0]}},
    ]

    result = edits.apply_to_asset(store, old_id, ops)
    new_id = result["assetId"]
    assert new_id != old_id
    assert result["applied"] == ["a_part", "a_tex", "a_joint"]
    assert result["reconfirm"] == ["a_missing"]

    assert store.read_asset_bytes(old_id) == old_bytes
    assert store.joints(old_id) == []

    assets_by_id = {row["id"]: row for row in store.list_assets()}
    assert assets_by_id[new_id]["parentAssetId"] == old_id
    assert assets_by_id[new_id]["source"] == "edit"

    history = store.history(new_id)
    assert len(history) >= 2
    assert history[0]["asset"] == new_id
    assert history[0]["operation"]["kind"] == "edit"
    assert [op["id"] for op in history[0]["operation"]["edits"]] == ["a_part", "a_tex", "a_joint", "a_missing"]
    revision = store.history(new_id)[0]
    assert [op["id"] for op in revision["operation"]["edits"]] == ["a_part", "a_tex", "a_joint", "a_missing"]

    new_bytes = store.read_asset_bytes(new_id)
    new_json, _, _, _ = _unpack_glb_chunks(new_bytes)
    assert np.allclose(_world_matrix(new_json, "Child")[:3, 3], [0.0, 0.4, -0.2], atol=1e-5)
    arr = np.asarray(_extract_image(new_bytes, 0).convert("RGB"))
    assert tuple(arr[32, 32]) == (250, 120, 30)

    saved_joints = store.joints(new_id)
    assert len(saved_joints) == 1
    assert saved_joints[0]["name"] == "Child"
    assert saved_joints[0]["type"] == "hinge"
    assert saved_joints[0]["parent"] == "StandAlone"

    # A joint-only edit also creates a derived version and leaves the old version's joints untouched.
    joint_only = edits.apply_to_asset(
        store,
        old_id,
        [
            {
                "id": "j_only",
                "tool": "joint",
                "target": {"part": "Child"},
                "params": {"type": "spin", "axis": "Y", "parent": "StandAlone"},
            }
        ],
    )
    assert joint_only["assetId"] != old_id
    assert joint_only["applied"] == ["j_only"]
    assert store.joints(old_id) == []
    assert store.joints(joint_only["assetId"])[0]["type"] == "spin"


def test_save_layer_valid_and_rejects_bad_inputs_with_422(tmp_path: Path) -> None:
    store = Store(tmp_path / "layer_store")

    ok_png = _png_bytes(Image.new("RGBA", (32, 32), (10, 200, 30, 180)))
    saved = Path(edits.save_layer(store, "run_abc", _data_url(ok_png)))
    assert saved.is_file()
    assert saved.resolve().is_relative_to((store.root / "workflow_edits").resolve())
    assert saved.read_bytes() == ok_png

    for bad_url in ("", "not-a-data-url", "https://example.com/layer.png", base64.b64encode(ok_png).decode("ascii")):
        with pytest.raises(Problem) as exc:
            edits.save_layer(store, "run_abc", bad_url)
        assert exc.value.status == 422

    jpg_buf = BytesIO()
    Image.new("RGB", (16, 16), (100, 50, 25)).save(jpg_buf, format="JPEG")
    jpg_bytes = jpg_buf.getvalue()
    with pytest.raises(Problem) as exc_jpg:
        edits.save_layer(store, "run_abc", _data_url(jpg_bytes, mime="image/jpeg"))
    assert exc_jpg.value.status == 422

    with pytest.raises(Problem) as exc_fake_png:
        edits.save_layer(store, "run_abc", _data_url(jpg_bytes, mime="image/png"))
    assert exc_fake_png.value.status == 422

    wide_png = _png_bytes(Image.new("RGBA", (8193, 2), (0, 0, 0, 0)))
    with pytest.raises(Problem) as exc_wide:
        edits.save_layer(store, "run_abc", _data_url(wide_png))
    assert exc_wide.value.status == 422

    patched_huge = bytearray(ok_png)
    struct.pack_into(">II", patched_huge, 16, 9000, 9000)
    with pytest.raises(Problem) as exc_huge:
        edits.save_layer(store, "run_abc", _data_url(bytes(patched_huge)))
    assert exc_huge.value.status == 422


def test_an_op_can_import_only_a_layer_saved_by_save_layer(tmp_path):
    secret = tmp_path / "secret.png"
    Image.new("RGBA", (4, 4)).save(secret)
    op = {"id": "x", "tool": "texture", "target": {"material": "PaintMat"}, "layerPath": str(secret)}
    with pytest.raises(Problem) as err:
        edits.clean_ops([op], node_names=set(), materials={"PaintMat"})
    assert err.value.code == "INVALID_LAYER_PATH"
