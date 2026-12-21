"""Tests for Phase 4 shape sculpting and edge-sharpness backend (core_daemon/workflow/shape.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest

from core_daemon import stage_quality
from core_daemon.store import Problem, inspect_glb_bytes_meta
from core_daemon.workflow import shape


# ---------------------------------------------------------------------------
# Raw GLB builder & reader helpers (struct + json + numpy)
# ---------------------------------------------------------------------------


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


def _unpack_glb(raw: bytes) -> tuple[dict[str, Any], bytes]:
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2 and total_len == len(raw)
    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    assert json_type == b"JSON" and json_len % 4 == 0
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    pos = 20 + json_len
    raw_bin = b""
    if pos < total_len:
        bin_len, bin_type = struct.unpack_from("<I4s", raw, pos)
        assert bin_type == b"BIN\x00" and bin_len % 4 == 0
        raw_bin = raw[pos + 8 : pos + 8 + bin_len]
        assert pos + 8 + bin_len == total_len
    return gltf, raw_bin


def _read_acc(gltf: dict[str, Any], raw_bin: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    comp_map = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    type_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dtype = np.dtype(comp_map[acc["componentType"]])
    n_c = type_map[acc["type"]]
    count = int(acc["count"])
    arr = np.frombuffer(raw_bin, dtype=dtype, count=count * n_c, offset=off).copy()
    return arr.reshape((count, n_c)) if n_c > 1 else arr


def _read_node_mesh(raw: bytes, node_name: str) -> dict[str, np.ndarray]:
    gltf, raw_bin = _unpack_glb(raw)
    node = next(n for n in gltf["nodes"] if n.get("name") == node_name)
    prim = gltf["meshes"][node["mesh"]]["primitives"][0]
    attrs = prim["attributes"]
    pos = _read_acc(gltf, raw_bin, attrs["POSITION"]).astype(np.float64)
    faces = _read_acc(gltf, raw_bin, prim["indices"]).astype(np.int64).reshape(-1, 3)
    out: dict[str, np.ndarray] = {"pos": pos, "faces": faces}
    if "NORMAL" in attrs:
        out["normals"] = _read_acc(gltf, raw_bin, attrs["NORMAL"]).astype(np.float64)
    if "TEXCOORD_0" in attrs:
        out["uvs"] = _read_acc(gltf, raw_bin, attrs["TEXCOORD_0"]).astype(np.float64)
    world = _world_matrix(gltf, node_name)
    out["world_pos"] = pos @ world[:3, :3].T + world[:3, 3]
    out["world_mat"] = world
    return out


def _build_glb_from_specs(
    meshes_spec: list[dict[str, Any]],
    nodes_spec: list[dict[str, Any]],
    *,
    root_nodes: list[int] | None = None,
    materials: list[dict[str, Any]] | None = None,
) -> bytes:
    bin_buf = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def add_acc(arr: np.ndarray, acc_type: str, *, target: int, with_bounds: bool = False) -> int:
        pad = (-len(bin_buf)) % 4
        if pad:
            bin_buf.extend(b"\x00" * pad)
        off = len(bin_buf)
        data = np.ascontiguousarray(arr)
        payload = data.tobytes()
        bin_buf.extend(payload)
        bv_idx = len(views)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(payload), "target": target})
        comp_map = {np.dtype("<f4"): 5126, np.dtype("<u2"): 5123, np.dtype("<u4"): 5125}
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_map[data.dtype],
            "count": len(data),
            "type": acc_type,
        }
        if with_bounds:
            acc["min"] = data.min(axis=0).tolist()
            acc["max"] = data.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    gltf_meshes: list[dict[str, Any]] = []
    for ms in meshes_spec:
        pos = np.asarray(ms["pos"], dtype="<f4")
        attrs: dict[str, int] = {"POSITION": add_acc(pos, "VEC3", target=34962, with_bounds=True)}
        if ms.get("normals") is not None:
            attrs["NORMAL"] = add_acc(np.asarray(ms["normals"], dtype="<f4"), "VEC3", target=34962)
        if ms.get("uvs") is not None:
            attrs["TEXCOORD_0"] = add_acc(np.asarray(ms["uvs"], dtype="<f4"), "VEC2", target=34962)
        faces_flat = np.asarray(ms["faces"], dtype=np.int64).reshape(-1)
        idx_dtype = "<u2" if int(faces_flat.max()) < 65535 else "<u4"
        prim: dict[str, Any] = {
            "attributes": attrs,
            "indices": add_acc(faces_flat.astype(idx_dtype), "SCALAR", target=34963),
            "material": int(ms.get("material", 0)),
        }
        gltf_meshes.append({"name": ms.get("name", f"Mesh_{len(gltf_meshes)}"), "primitives": [prim]})

    if len(bin_buf) % 4:
        bin_buf.extend(b"\x00" * (4 - len(bin_buf) % 4))

    if materials is None:
        materials = [
            {
                "name": "DefaultMat",
                "pbrMetallicRoughness": {"baseColorFactor": [0.7, 0.7, 0.7, 1.0], "roughnessFactor": 0.6},
            }
        ]
    if root_nodes is None:
        children = {c for n in nodes_spec for c in n.get("children") or []}
        root_nodes = [i for i in range(len(nodes_spec)) if i not in children]

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "test_workflow_shape"},
        "scene": 0,
        "scenes": [{"nodes": root_nodes}],
        "nodes": nodes_spec,
        "meshes": gltf_meshes,
        "materials": materials,
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": views,
        "accessors": accessors,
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


def _grid_mesh(nx: int = 12, nz: int = 12, size: float = 2.0, y_offsets: np.ndarray | None = None) -> dict[str, Any]:
    xs = np.linspace(-size * 0.5, size * 0.5, nx + 1)
    zs = np.linspace(-size * 0.5, size * 0.5, nz + 1)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    gy = np.zeros_like(gx) if y_offsets is None else np.asarray(y_offsets, dtype=np.float64).reshape(gx.shape)
    pos = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    normals = np.tile(np.array([[0.0, 1.0, 0.0]]), (len(pos), 1))
    u = (gx.ravel() + size * 0.5) / size
    v = (gz.ravel() + size * 0.5) / size
    uvs = np.column_stack([u, v])
    faces: list[list[int]] = []
    cols = nx + 1
    for iz in range(nz):
        for ix in range(nx):
            a = iz * cols + ix
            b = a + 1
            c = a + cols + 1
            d = a + cols
            # Outward +Y CCW winding: (a, d, c), (a, c, b).
            faces.append([a, d, c])
            faces.append([a, c, b])
    return {"pos": pos, "normals": normals, "uvs": uvs, "faces": np.asarray(faces, dtype=np.int64)}


def _subdivided_box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    subdiv: int = 4,
) -> dict[str, Any]:
    """Closed watertight subdivided box with crisp per-face outward normals and CCW winding."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    face_specs = [
        # (origin, u_vec, v_vec, normal) such that cross(u_vec, v_vec) aligns with normal.
        ((x0, y1, z0), (0.0, 0.0, z1 - z0), (x1 - x0, 0.0, 0.0), (0.0, 1.0, 0.0)),  # +Y
        ((x0, y0, z0), (x1 - x0, 0.0, 0.0), (0.0, 0.0, z1 - z0), (0.0, -1.0, 0.0)),  # -Y
        ((x0, y0, z1), (x1 - x0, 0.0, 0.0), (0.0, y1 - y0, 0.0), (0.0, 0.0, 1.0)),  # +Z
        ((x1, y0, z0), (x0 - x1, 0.0, 0.0), (0.0, y1 - y0, 0.0), (0.0, 0.0, -1.0)),  # -Z
        ((x1, y0, z1), (0.0, 0.0, z0 - z1), (0.0, y1 - y0, 0.0), (1.0, 0.0, 0.0)),  # +X
        ((x0, y0, z0), (0.0, 0.0, z1 - z0), (0.0, y1 - y0, 0.0), (-1.0, 0.0, 0.0)),  # -X
    ]
    pos_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    uv_list: list[np.ndarray] = []
    tri_list: list[list[int]] = []
    base = 0
    for orig, u_vec, v_vec, nrm in face_specs:
        o = np.asarray(orig, dtype=np.float64)
        u = np.asarray(u_vec, dtype=np.float64)
        v = np.asarray(v_vec, dtype=np.float64)
        n = np.asarray(nrm, dtype=np.float64)
        for iv in range(subdiv + 1):
            fv = iv / subdiv
            for iu in range(subdiv + 1):
                fu = iu / subdiv
                pos_list.append(o + fu * u + fv * v)
                nrm_list.append(n)
                uv_list.append(np.array([fu, fv], dtype=np.float64))
        stride = subdiv + 1
        for iv in range(subdiv):
            for iu in range(subdiv):
                a = base + iv * stride + iu
                b = a + 1
                c = a + stride + 1
                d = a + stride
                tri_list.append([a, b, c])
                tri_list.append([a, c, d])
        base += stride * stride
    return {
        "pos": np.asarray(pos_list, dtype=np.float64),
        "normals": np.asarray(nrm_list, dtype=np.float64),
        "uvs": np.asarray(uv_list, dtype=np.float64),
        "faces": np.asarray(tri_list, dtype=np.int64),
    }


def _box_with_blurred_edges(
    lo: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hi: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    blurred_pairs: set[frozenset[str]],
    share_blurred_vertices: bool = True,
) -> dict[str, Any]:
    """Build a 12-triangle box whose normals are averaged across exactly `blurred_pairs` face pairs."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    corners = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    # 6 faces in outward CCW order.
    quads: list[tuple[str, tuple[int, int, int, int], np.ndarray]] = [
        ("top", (3, 7, 6, 2), np.array([0.0, 1.0, 0.0])),
        ("bottom", (0, 1, 5, 4), np.array([0.0, -1.0, 0.0])),
        ("front", (4, 5, 6, 7), np.array([0.0, 0.0, 1.0])),
        ("back", (1, 0, 3, 2), np.array([0.0, 0.0, -1.0])),
        ("right", (5, 1, 2, 6), np.array([1.0, 0.0, 0.0])),
        ("left", (0, 4, 7, 3), np.array([-1.0, 0.0, 0.0])),
    ]
    face_by_name = {name: (verts, nrm) for name, verts, nrm in quads}
    # For each corner, group faces touching that corner across blurred pairs so normals are averaged.
    corner_groups: dict[int, list[set[str]]] = {}
    for cid in range(8):
        touching = [name for name, verts, _ in quads if cid in verts]
        groups: list[set[str]] = [{f} for f in touching]
        changed = True
        while changed:
            changed = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    if any(frozenset((a, b)) in blurred_pairs for a in groups[i] for b in groups[j]):
                        groups[i] |= groups[j]
                        groups.pop(j)
                        changed = True
                        break
                if changed:
                    break
        corner_groups[cid] = groups

    pos_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    uv_list: list[np.ndarray] = []
    faces_list: list[list[int]] = []
    shared_rv: dict[tuple[int, int], int] = {}
    quad_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

    for fname, qv, _ in quads:
        rv_quad: list[int] = []
        for slot, cid in enumerate(qv):
            g_idx, grp = next((idx, g) for idx, g in enumerate(corner_groups[cid]) if fname in g)
            n_sum = sum(face_by_name[f][1] for f in grp)
            n_unit = n_sum / np.linalg.norm(n_sum)
            key = (cid, g_idx)
            if share_blurred_vertices and len(grp) > 1 and key in shared_rv:
                rv_quad.append(shared_rv[key])
            else:
                rv = len(pos_list)
                pos_list.append(corners[cid])
                nrm_list.append(n_unit)
                uv_list.append(np.array(quad_uvs[slot], dtype=np.float64))
                if share_blurred_vertices and len(grp) > 1:
                    shared_rv[key] = rv
                rv_quad.append(rv)
        faces_list.append([rv_quad[0], rv_quad[1], rv_quad[2]])
        faces_list.append([rv_quad[0], rv_quad[2], rv_quad[3]])

    return {
        "pos": np.asarray(pos_list, dtype=np.float64),
        "normals": np.asarray(nrm_list, dtype=np.float64),
        "uvs": np.asarray(uv_list, dtype=np.float64),
        "faces": np.asarray(faces_list, dtype=np.int64),
    }


def _extruded_beveled_bar_with_one_blurred_edge(d: float = 0.08, length: float = 2.0) -> dict[str, Any]:
    """Closed extruded bar with 3 beveled long edges (narrow 45° strips) and 1 blurred 90° long edge.

    Cross-section in XY is a 1x1 square with 3 corners chamfered by `d` and corner (+0.5, +0.5) kept 90°.
    End caps have 2 beveled-transition borders; the 3 long bevel strips + 1 blurred 90° edge give a
    clean beveled majority when end caps are small or open, OR here we bevel the 3 long edges and keep
    the cap edges blurred/beveled so `"bevel"` is strictly the majority of the part's other edges.
    """
    # Actually construct a full closed box with 3 long bevels and open/beveled caps? Even cleaner:
    # A closed 12-edge chamfered cube where 11 edges are beveled and 1 edge (+Y/+Z) is un-beveled & blurred!
    # We construct the exact convex hull of the chamfered box's 22 vertices (11 edges beveled by `d`,
    # leaving edge y=0.5, z=0.5 sharp at corners (-0.5,0.5,0.5) and (0.5,0.5,0.5), or simpler:
    # bevel ALL 4 X-edges, ALL 4 Y-edges, and 3 of 4 Z-edges -> 11 bevel strips!).
    # Using exact halfspaces of the 6 box planes + 11 bevel planes via SciPy HalfspaceIntersection
    # guarantees a 100% exact, watertight, zero-defect convex solid!
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    h = 0.5
    b_off = math.sqrt(2.0) * (h - d * 0.5)
    planes: list[tuple[str, np.ndarray, float]] = [
        ("px", np.array([1.0, 0.0, 0.0]), h),
        ("nx", np.array([-1.0, 0.0, 0.0]), h),
        ("py", np.array([0.0, 1.0, 0.0]), h),
        ("ny", np.array([0.0, -1.0, 0.0]), h),
        ("pz", np.array([0.0, 0.0, 1.0]), h),
        ("nz", np.array([0.0, 0.0, -1.0]), h),
    ]
    # Add 11 of the 12 45° edge-bevel planes, omitting (0, +1, +1) so the (+Y, +Z) edge stays 90°!
    for ax_a, ax_b in ((0, 1), (0, 2), (1, 2)):
        for sa in (-1.0, 1.0):
            for sb in (-1.0, 1.0):
                if (ax_a, ax_b, sa, sb) == (1, 2, 1.0, 1.0):
                    continue
                n = np.zeros(3, dtype=np.float64)
                n[ax_a] = sa
                n[ax_b] = sb
                n /= np.linalg.norm(n)
                planes.append((f"bev_{ax_a}_{ax_b}_{int(sa)}_{int(sb)}", n, b_off))

    hs = np.array([[n[0], n[1], n[2], -off] for _, n, off in planes], dtype=np.float64)
    inter = HalfspaceIntersection(hs, np.zeros(3, dtype=np.float64))
    verts = np.unique(np.round(inter.intersections, 9), axis=0)
    hull = ConvexHull(verts)

    # Orient all hull triangles outward and build split normals except across the (+Y, +Z) edge.
    pos_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    faces_list: list[list[int]] = []

    raw_tris: list[tuple[np.ndarray, np.ndarray]] = []
    for simp in hull.simplices:
        tri = verts[simp]
        fn = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if np.dot(fn, tri.mean(axis=0)) < 0.0:
            tri = tri[[0, 2, 1]]
            fn = -fn
        fn /= np.linalg.norm(fn)
        raw_tris.append((tri, fn))

    avg_py_pz = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
    for tri, fn in raw_tris:
        is_py = abs(fn[1] - 1.0) < 1e-4
        is_pz = abs(fn[2] - 1.0) < 1e-4
        base = len(pos_list)
        for pt in tri:
            on_target_edge = abs(pt[1] - h) < 1e-4 and abs(pt[2] - h) < 1e-4
            if (is_py or is_pz) and on_target_edge:
                nrm = avg_py_pz
            else:
                nrm = fn
            pos_list.append(pt)
            nrm_list.append(nrm)
        faces_list.append([base, base + 1, base + 2])

    return {
        "pos": np.asarray(pos_list, dtype=np.float64),
        "normals": np.asarray(nrm_list, dtype=np.float64),
        "faces": np.asarray(faces_list, dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# 1. Sculpting: inflate / deflate / smooth / thicken / thin + isolation
# ---------------------------------------------------------------------------


def test_inflate_and_deflate_smooth_falloff_monotonic_sign_size_and_isolation(tmp_path: Path) -> None:
    grid = _grid_mesh(nx=16, nz=16, size=2.0)
    other = _subdivided_box_mesh((2.5, 0.0, -0.5), (3.5, 1.0, 0.5), subdiv=2)
    mats = [
        {"name": "GroundMat", "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.6, 0.3, 1.0], "roughnessFactor": 0.5}},
        {"name": "PropMat", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.3, 0.2, 1.0], "roughnessFactor": 0.4}},
    ]
    raw_in = _build_glb_from_specs(
        [{**grid, "name": "PanelMesh", "material": 0}, {**other, "name": "OtherMesh", "material": 1}],
        [
            {"name": "Panel", "mesh": 0, "translation": [0.0, 0.0, 0.0]},
            {"name": "OtherPart", "mesh": 1, "translation": [0.5, 0.0, 0.0]},
        ],
        materials=mats,
    )
    src = tmp_path / "panel.glb"
    src.write_bytes(raw_in)
    in_gltf, _ = _unpack_glb(raw_in)

    center = [0.0, 0.0, 0.0]
    radius = 0.625  # Vertex at (0.625, 0, 0) is on border; vertex at (0.75, 0, 0) is just outside.
    op_inf = {
        "id": "inf_1",
        "tool": "shape",
        "target": {"part": "Panel", "region": {"center": center, "radius": radius}},
        "params": {"mode": "inflate", "amount": 0.4},
    }
    res = shape.apply_shape(src, op_inf, tmp_path / "out_inf")
    assert res["applied"] == ["inf_1"]
    assert res["reconfirm"] == []
    assert src.read_bytes() == raw_in

    out_bytes = Path(res["path"]).read_bytes()
    out_gltf, _ = _unpack_glb(out_bytes)
    assert [n["name"] for n in out_gltf["nodes"]] == ["Panel", "OtherPart"]
    assert out_gltf["nodes"][0] == in_gltf["nodes"][0]
    assert out_gltf["nodes"][1] == in_gltf["nodes"][1]
    assert out_gltf["materials"] == in_gltf["materials"]
    assert inspect_glb_bytes_meta(out_bytes)["mesh_count"] == 2

    panel_before = _read_node_mesh(raw_in, "Panel")
    panel_after = _read_node_mesh(out_bytes, "Panel")
    other_before = _read_node_mesh(raw_in, "OtherPart")
    other_after = _read_node_mesh(out_bytes, "OtherPart")

    # Untouched node is byte-identical.
    assert np.array_equal(other_after["pos"], other_before["pos"])

    # Displacement on Panel is strictly along +Y normal inside radius and zero at/outside radius.
    delta = panel_after["pos"] - panel_before["pos"]
    dists = np.linalg.norm(panel_before["pos"] - np.asarray(center), axis=1)
    outside = dists >= radius - 1e-9
    inside = dists < radius - 1e-6
    assert outside.any() and inside.any()
    assert np.allclose(delta[outside], 0.0, atol=1e-7)
    assert np.allclose(delta[inside, 0], 0.0, atol=1e-6)
    assert np.allclose(delta[inside, 2], 0.0, atol=1e-6)
    assert np.all(delta[inside, 1] > 0.0)

    # Strictly monotonically decreasing displacement from center to border along the +X axis (z == 0).
    axis_mask = (np.abs(panel_before["pos"][:, 2]) < 1e-6) & (panel_before["pos"][:, 0] >= -1e-6)
    axis_order = np.argsort(panel_before["pos"][axis_mask, 0])
    axis_r = panel_before["pos"][axis_mask, 0][axis_order]
    axis_dy = delta[axis_mask, 1][axis_order]
    in_r = axis_r < radius - 1e-6
    assert int(in_r.sum()) >= 4
    assert np.all(np.diff(axis_dy[in_r]) < -1e-5)
    # First sample at/outside radius has exact 0 displacement.
    assert axis_dy[~in_r][0] == pytest.approx(0.0, abs=1e-7)

    # Amount size and sign: amount=0.8 doubles amount=0.4; deflate(+0.4) == inflate(-0.4) == -inflate(+0.4).
    op_inf_big = {**op_inf, "id": "inf_big", "params": {"mode": "inflate", "amount": 0.8}}
    op_inf_neg = {**op_inf, "id": "inf_neg", "params": {"mode": "inflate", "amount": -0.4}}
    op_def = {**op_inf, "id": "def_1", "params": {"mode": "deflate", "amount": 0.4}}

    dy_big = _read_node_mesh(Path(shape.apply_shape(src, op_inf_big, tmp_path / "out_big")["path"]).read_bytes(), "Panel")["pos"] - panel_before["pos"]
    dy_neg = _read_node_mesh(Path(shape.apply_shape(src, op_inf_neg, tmp_path / "out_neg")["path"]).read_bytes(), "Panel")["pos"] - panel_before["pos"]
    dy_def = _read_node_mesh(Path(shape.apply_shape(src, op_def, tmp_path / "out_def")["path"]).read_bytes(), "Panel")["pos"] - panel_before["pos"]

    assert np.allclose(dy_big, delta * 2.0, atol=1e-5)
    assert np.allclose(dy_neg, -delta, atol=1e-5)
    assert np.allclose(dy_def, -delta, atol=1e-5)


def test_smooth_reduces_variance_of_noisy_region_only(tmp_path: Path) -> None:
    nx, nz = 14, 14
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.08, size=(nz + 1, nx + 1))
    grid = _grid_mesh(nx=nx, nz=nz, size=2.0, y_offsets=noise)
    raw_in = _build_glb_from_specs([grid], [{"name": "NoisyPanel", "mesh": 0}])
    src = tmp_path / "noisy.glb"
    src.write_bytes(raw_in)

    center = [0.0, 0.0, 0.0]
    radius = 0.65
    before = _read_node_mesh(raw_in, "NoisyPanel")["pos"]
    dists = np.linalg.norm(before - np.asarray(center), axis=1)
    inside = dists < radius * 0.85
    outside = dists >= radius + 1e-6
    var_before = float(np.var(before[inside, 1]))

    op_soft = {
        "id": "sm_low",
        "tool": "shape",
        "target": {"part": "NoisyPanel", "region": {"center": center, "radius": radius}},
        "params": {"mode": "smooth", "amount": 0.25},
    }
    op_strong = {**op_soft, "id": "sm_hi", "params": {"mode": "smooth", "amount": 0.9}}

    res_low = shape.apply_shape(src, op_soft, tmp_path / "out_low")
    res_hi = shape.apply_shape(src, op_strong, tmp_path / "out_hi")
    assert res_low["applied"] == ["sm_low"] and res_hi["applied"] == ["sm_hi"]

    pos_low = _read_node_mesh(Path(res_low["path"]).read_bytes(), "NoisyPanel")["pos"]
    pos_hi = _read_node_mesh(Path(res_hi["path"]).read_bytes(), "NoisyPanel")["pos"]

    var_low = float(np.var(pos_low[inside, 1]))
    var_hi = float(np.var(pos_hi[inside, 1]))
    assert var_hi < var_low < var_before
    assert var_hi < 0.45 * var_before
    assert np.allclose(pos_low[outside], before[outside], atol=1e-7)
    assert np.allclose(pos_hi[outside], before[outside], atol=1e-7)


def test_thicken_and_thin_scale_along_normals_proportionally(tmp_path: Path) -> None:
    # Anisotropic closed box: X span = 2.0 (half=1.0), Y span = 0.4 (half=0.2), Z span = 0.8 (half=0.4).
    box = _subdivided_box_mesh((-1.0, -0.2, -0.4), (1.0, 0.2, 0.4), subdiv=4)
    raw_in = _build_glb_from_specs([box], [{"name": "Bar", "mesh": 0}])
    src = tmp_path / "bar.glb"
    src.write_bytes(raw_in)
    before = _read_node_mesh(raw_in, "Bar")

    op_thick = {
        "id": "thk_1",
        "tool": "shape",
        "target": {"part": "Bar", "region": {"center": [0.0, 0.0, 0.0], "radius": 3.0}},
        "params": {"mode": "thicken", "amount": 0.5},
    }
    op_thin = {**op_thick, "id": "thn_1", "params": {"mode": "thin", "amount": 0.5}}
    op_thick_neg = {**op_thick, "id": "thk_neg", "params": {"mode": "thicken", "amount": -0.5}}

    p_thick = _read_node_mesh(Path(shape.apply_shape(src, op_thick, tmp_path / "out_thk")["path"]).read_bytes(), "Bar")["pos"]
    p_thin = _read_node_mesh(Path(shape.apply_shape(src, op_thin, tmp_path / "out_thn")["path"]).read_bytes(), "Bar")["pos"]
    p_neg = _read_node_mesh(Path(shape.apply_shape(src, op_thick_neg, tmp_path / "out_neg")["path"]).read_bytes(), "Bar")["pos"]

    d_thick = p_thick - before["pos"]
    d_thin = p_thin - before["pos"]
    d_neg = p_neg - before["pos"]

    assert np.allclose(d_thin, -d_thick, atol=1e-5)
    assert np.allclose(d_neg, d_thin, atol=1e-5)

    # Interior face centers: +X at (1.0, 0, 0) vs +Y at (0, 0.2, 0).
    x_center = np.argmin(np.linalg.norm(before["pos"] - np.array([1.0, 0.0, 0.0]), axis=1))
    y_center = np.argmin(np.linalg.norm(before["pos"] - np.array([0.0, 0.2, 0.0]), axis=1))
    # Displacement is strictly along the face normal and scales with the box's half-thickness along that normal.
    assert d_thick[x_center, 0] > 0.0 and abs(d_thick[x_center, 1]) < 1e-6 and abs(d_thick[x_center, 2]) < 1e-6
    assert d_thick[y_center, 1] > 0.0 and abs(d_thick[y_center, 0]) < 1e-6 and abs(d_thick[y_center, 2]) < 1e-6
    # Because X half-thickness (1.0) is 5x Y half-thickness (0.2), thickening pushes X far more than Y.
    r_x = float(np.linalg.norm(before["pos"][x_center]))
    r_y = float(np.linalg.norm(before["pos"][y_center]))
    w_x = 1.0 - (3.0 * (r_x / 3.0) ** 2 - 2.0 * (r_x / 3.0) ** 3)
    w_y = 1.0 - (3.0 * (r_y / 3.0) ** 2 - 2.0 * (r_y / 3.0) ** 3)
    assert (d_thick[x_center, 0] / w_x) == pytest.approx(5.0 * (d_thick[y_center, 1] / w_y), rel=1e-4)


# ---------------------------------------------------------------------------
# 2. Model-space region under rotated, scaled parent + shared mesh isolation
# ---------------------------------------------------------------------------


def test_model_space_region_with_rotated_scaled_parent(tmp_path: Path) -> None:
    box = _subdivided_box_mesh((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), subdiv=4)
    sibling = _subdivided_box_mesh((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2), subdiv=1)

    parent_t = [2.0, -0.5, 1.5]
    parent_r = _quat_axis_angle((0.3, 1.0, -0.2), 53.0)
    parent_s = [1.8, 0.7, 2.2]
    child_t = [0.4, 0.2, -0.3]
    child_r = _quat_axis_angle((1.0, 0.0, 0.5), 29.0)
    child_s = [1.1, 1.3, 0.85]

    raw_in = _build_glb_from_specs(
        [{**box, "name": "ChildBox"}, {**sibling, "name": "SiblingBox"}],
        [
            {"name": "Parent", "children": [1], "translation": parent_t, "rotation": parent_r, "scale": parent_s},
            {"name": "Child", "mesh": 0, "translation": child_t, "rotation": child_r, "scale": child_s},
            {"name": "Sibling", "mesh": 1, "translation": [-3.0, 0.0, 0.0]},
        ],
    )
    src = tmp_path / "hierarchy.glb"
    src.write_bytes(raw_in)
    in_gltf, _ = _unpack_glb(raw_in)

    before_child = _read_node_mesh(raw_in, "Child")
    before_sib = _read_node_mesh(raw_in, "Sibling")
    world_mat = _world_matrix(in_gltf, "Child")
    world_pts = before_child["pos"] @ world_mat[:3, :3].T + world_mat[:3, 3]

    # Pick a model-space region centered on the +Y face center in model space.
    top_local = np.argmin(np.linalg.norm(before_child["pos"] - np.array([0.0, 0.5, 0.0]), axis=1))
    region_center = world_pts[top_local].tolist()
    region_radius = 0.75

    dists_model = np.linalg.norm(world_pts - np.asarray(region_center), axis=1)
    expected_moved = dists_model < region_radius - 1e-6
    expected_fixed = dists_model >= region_radius + 1e-6
    assert expected_moved.any() and expected_fixed.any()
    # Sanity check: local-space distances would select a completely different set.
    dists_local = np.linalg.norm(before_child["pos"] - np.asarray(region_center), axis=1)
    assert not np.array_equal(dists_local < region_radius, expected_moved)

    op = {
        "id": "hier_inf",
        "tool": "shape",
        "target": {"part": "Child", "region": {"center": region_center, "radius": region_radius}},
        "params": {"mode": "inflate", "amount": 0.4},
    }
    res = shape.apply_shape(src, op, tmp_path / "out_hier")
    assert res["applied"] == ["hier_inf"]

    out_bytes = Path(res["path"]).read_bytes()
    out_gltf, _ = _unpack_glb(out_bytes)
    assert out_gltf["nodes"] == in_gltf["nodes"]

    after_child = _read_node_mesh(out_bytes, "Child")
    after_sib = _read_node_mesh(out_bytes, "Sibling")
    assert np.array_equal(after_sib["pos"], before_sib["pos"])

    world_after = after_child["pos"] @ world_mat[:3, :3].T + world_mat[:3, 3]
    world_disp = np.linalg.norm(world_after - world_pts, axis=1)
    assert np.all(world_disp[expected_moved] > 1e-5)
    assert np.allclose(world_disp[expected_fixed], 0.0, atol=1e-5)

    # Center vertex moved outward along the model-space transformed +Y normal.
    inv_lin = np.linalg.inv(world_mat[:3, :3])
    expected_nrm = np.array([0.0, 1.0, 0.0]) @ inv_lin
    expected_nrm /= np.linalg.norm(expected_nrm)
    center_delta = world_after[top_local] - world_pts[top_local]
    assert np.dot(center_delta / np.linalg.norm(center_delta), expected_nrm) > 0.999


def test_shared_mesh_edit_only_changes_target_node(tmp_path: Path) -> None:
    box = _subdivided_box_mesh((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), subdiv=3)
    raw_in = _build_glb_from_specs(
        [box],
        [
            {"name": "LeftPart", "mesh": 0, "translation": [-1.5, 0.0, 0.0]},
            {"name": "RightPart", "mesh": 0, "translation": [1.5, 0.0, 0.0]},
        ],
    )
    src = tmp_path / "shared_mesh.glb"
    src.write_bytes(raw_in)
    right_before = _read_node_mesh(raw_in, "RightPart")["world_pos"]
    left_before = _read_node_mesh(raw_in, "LeftPart")["world_pos"]

    op = {
        "id": "left_only",
        "tool": "shape",
        "target": {"part": "LeftPart", "region": {"center": [-1.5, 0.5, 0.0], "radius": 0.6}},
        "params": {"mode": "inflate", "amount": 0.5},
    }
    res = shape.apply_shape(src, op, tmp_path / "out_shared")
    assert res["applied"] == ["left_only"]
    out_bytes = Path(res["path"]).read_bytes()

    right_after = _read_node_mesh(out_bytes, "RightPart")["world_pos"]
    left_after = _read_node_mesh(out_bytes, "LeftPart")["world_pos"]
    assert np.array_equal(right_after, right_before)
    assert float(np.linalg.norm(left_after - left_before, axis=1).max()) > 0.05


# ---------------------------------------------------------------------------
# 3. Edge sharpness: soft_edges, sharp split, bevel, round & recommendations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("share_verts", [True, False])
def test_soft_edges_finds_blurred_loop_and_sharp_splits_normals(tmp_path: Path, share_verts: bool) -> None:
    # Box where ONLY the (top, front) edge has averaged normals; the other 11 edges are sharp.
    box = _box_with_blurred_edges(
        blurred_pairs={frozenset(("top", "front"))},
        share_blurred_vertices=share_verts,
    )
    raw_in = _build_glb_from_specs([box], [{"name": "Crate", "mesh": 0}])
    src = tmp_path / f"box_soft_{int(share_verts)}.glb"
    src.write_bytes(raw_in)

    found = shape.soft_edges(src, "Crate")
    assert len(found) == 1
    edge = found[0]
    assert edge["edgeCount"] == 1
    assert edge["closed"] is False
    assert edge["dihedralDeg"] == pytest.approx(90.0, abs=1.0)
    assert edge["normalAngleDeg"] < 2.0
    assert edge["center"] == pytest.approx([0.5, 1.0, 1.0], abs=1e-4)
    assert edge["recommended"] == "sharp"
    assert edge["styleCounts"] == {"sharp": 11, "bevel": 0, "round": 0}

    # Style "sharp" splits normals along that loop so no blurred edges remain.
    op_sharp = {
        "id": "e_sharp",
        "tool": "shape",
        "target": {"part": "Crate"},
        "params": {"mode": "edge", "edge": edge["id"], "style": "sharp"},
    }
    res = shape.apply_shape(src, op_sharp, tmp_path / f"out_sharp_{int(share_verts)}")
    assert res["applied"] == ["e_sharp"]
    assert res["reconfirm"] == []
    assert res["checks"]["selfIntersection"]["passed"] is True
    assert res["checks"]["silhouetteChange"]["ratio"] == pytest.approx(0.0, abs=1e-6)

    out_path = Path(res["path"])
    assert shape.soft_edges(out_path, "Crate") == []

    # Verify the two triangles sharing the (top, front) edge now carry exact (0,1,0) and (0,0,1) normals.
    mesh = _read_node_mesh(out_path.read_bytes(), "Crate")
    pos, faces, normals = mesh["pos"], mesh["faces"], mesh["normals"]
    assert len(faces) == 12
    top_tris = [
        t for t in faces if all(abs(pos[v, 1] - 1.0) < 1e-5 for v in t)
    ]
    front_tris = [
        t for t in faces if all(abs(pos[v, 2] - 1.0) < 1e-5 for v in t)
    ]
    assert len(top_tris) == 2 and len(front_tris) == 2
    for t in top_tris:
        for v in t:
            assert np.allclose(normals[v], [0.0, 1.0, 0.0], atol=1e-4)
    for t in front_tris:
        for v in t:
            assert np.allclose(normals[v], [0.0, 0.0, 1.0], atol=1e-4)

    # Style "round" keeps the edge smooth and marks op applied.
    op_round = {
        "id": "e_round",
        "tool": "shape",
        "target": {"part": "Crate"},
        "params": {"mode": "edge", "edge": edge["id"], "style": "round"},
    }
    res_round = shape.apply_shape(src, op_round, tmp_path / f"out_round_{int(share_verts)}")
    assert res_round["applied"] == ["e_round"]
    assert len(shape.soft_edges(Path(res_round["path"]), "Crate")) == 1


def test_edge_bevel_adds_geometry_only_along_loop_and_stays_watertight(tmp_path: Path) -> None:
    box = _box_with_blurred_edges(blurred_pairs={frozenset(("top", "front"))}, share_blurred_vertices=True)
    raw_in = _build_glb_from_specs([box], [{"name": "Crate", "mesh": 0}])
    src = tmp_path / "box_bevel.glb"
    src.write_bytes(raw_in)

    edges = shape.soft_edges(src, "Crate")
    assert len(edges) == 1
    op_bevel = {
        "id": "e_bevel",
        "tool": "shape",
        "target": {"part": "Crate"},
        "params": {"mode": "edge", "edge": edges[0]["id"], "style": "bevel"},
    }
    res = shape.apply_shape(src, op_bevel, tmp_path / "out_bevel")
    assert res["applied"] == ["e_bevel"]
    assert res["checks"]["selfIntersection"]["passed"] is True

    out_path = Path(res["path"])
    assert shape.soft_edges(out_path, "Crate") == []

    mesh = _read_node_mesh(out_path.read_bytes(), "Crate")
    pos, faces = mesh["pos"], mesh["faces"]
    # 12 original tris + 2 bevel strip tris + 2 endpoint wedge tris = 16 tris.
    assert len(faces) == 16

    # Check topology is watertight with zero boundary edges, non-manifold edges, or inward faces.
    topo = stage_quality._analyze_part_topology(pos, faces, mesh.get("normals"))
    assert topo["isClosed"] is True
    assert len(topo["boundaryEdges"]) == 0
    assert len(topo["nonManifoldEdges"]) == 0
    assert int(topo["degenerateMask"].sum()) == 0
    assert int(topo["inwardMask"].sum()) == 0

    # Verify new geometry lies ONLY along the (top, front) edge (y=1, z=1):
    # every triangle added beyond the original 12 touches a vertex near y=1, z=1,
    # and back/bottom faces are untouched.
    bevel_normals = []
    for tri in faces:
        p0, p1, p2 = pos[tri]
        fn = np.cross(p1 - p0, p2 - p0)
        fn /= np.linalg.norm(fn)
        if fn[1] > 0.5 and fn[2] > 0.5:
            bevel_normals.append(fn)
            # All vertices of bevel strip triangles lie within bevel width of the (y=1, z=1) edge.
            for p in (p0, p1, p2):
                assert abs(1.0 - p[1]) <= 0.15 and abs(1.0 - p[2]) <= 0.15
    assert len(bevel_normals) == 2
    for fn in bevel_normals:
        assert np.allclose(fn, [0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], atol=1e-4)

    # Bottom (y==0) and Back (z==0) face triangles stay untouched (exact original vertices).
    bottom_tris = [t for t in faces if all(abs(pos[v, 1]) < 1e-6 for v in t)]
    back_tris = [t for t in faces if all(abs(pos[v, 2]) < 1e-6 for v in t)]
    assert len(bottom_tris) == 2 and len(back_tris) == 2


def test_closed_loop_bevel_stays_watertight(tmp_path: Path) -> None:
    # All 4 edges around the top face are blurred -> detected as 1 closed loop.
    box = _box_with_blurred_edges(
        blurred_pairs={
            frozenset(("top", "front")),
            frozenset(("top", "back")),
            frozenset(("top", "left")),
            frozenset(("top", "right")),
        },
        share_blurred_vertices=True,
    )
    raw_in = _build_glb_from_specs([box], [{"name": "Pedestal", "mesh": 0}])
    src = tmp_path / "closed_loop.glb"
    src.write_bytes(raw_in)

    edges = shape.soft_edges(src, "Pedestal")
    assert len(edges) == 1
    assert edges[0]["closed"] is True
    assert edges[0]["edgeCount"] == 4
    # Other 8 edges (4 vertical + 4 bottom) are sharp -> recommends "sharp".
    assert edges[0]["recommended"] == "sharp"

    res = shape.apply_shape(
        src,
        {"id": "bevel_rim", "tool": "shape", "target": {"part": "Pedestal"}, "params": {"mode": "edge", "edge": edges[0]["id"], "style": "bevel"}},
        tmp_path / "out_rim",
    )
    assert res["applied"] == ["bevel_rim"]
    assert res["checks"]["selfIntersection"]["passed"] is True
    out_path = Path(res["path"])
    assert shape.soft_edges(out_path, "Pedestal") == []

    mesh = _read_node_mesh(out_path.read_bytes(), "Pedestal")
    # 12 original + 4 * 2 bevel strip tris = 20 tris.
    assert len(mesh["faces"]) == 20
    topo = stage_quality._analyze_part_topology(mesh["pos"], mesh["faces"], mesh.get("normals"))
    assert topo["isClosed"] is True
    assert len(topo["boundaryEdges"]) == 0
    assert len(topo["nonManifoldEdges"]) == 0
    assert int(topo["inwardMask"].sum()) == 0


def test_default_recommendation_matches_majority_style_of_other_edges(tmp_path: Path) -> None:
    # 1) Majority "round": 10 blurred edges, 2 sharp edges -> recommends "round".
    all_pairs = {
        frozenset(("top", "front")),
        frozenset(("top", "back")),
        frozenset(("top", "left")),
        frozenset(("top", "right")),
        frozenset(("bottom", "front")),
        frozenset(("bottom", "back")),
        frozenset(("bottom", "left")),
        frozenset(("bottom", "right")),
        frozenset(("front", "left")),
        frozenset(("front", "right")),
    }
    mostly_round = _box_with_blurred_edges(blurred_pairs=all_pairs, share_blurred_vertices=True)
    src_round = tmp_path / "mostly_round.glb"
    src_round.write_bytes(_build_glb_from_specs([mostly_round], [{"name": "SoftBox", "mesh": 0}]))
    round_edges = shape.soft_edges(src_round, "SoftBox")
    assert len(round_edges) >= 4
    assert all(e["recommended"] == "round" for e in round_edges)

    # 2) Majority "bevel": 11 beveled edges + 1 blurred 90° edge -> finds only the 1 blurred edge, recommends "bevel".
    beveled = _extruded_beveled_bar_with_one_blurred_edge(d=0.08)
    src_bevel = tmp_path / "mostly_bevel.glb"
    src_bevel.write_bytes(_build_glb_from_specs([beveled], [{"name": "BeveledBox", "mesh": 0}]))
    bevel_edges = shape.soft_edges(src_bevel, "BeveledBox")
    assert len(bevel_edges) == 1
    assert bevel_edges[0]["recommended"] == "bevel"
    assert bevel_edges[0]["styleCounts"]["bevel"] == 11
    assert bevel_edges[0]["styleCounts"]["sharp"] == 0


# ---------------------------------------------------------------------------
# 4. Guard rails (bump size, self-intersection, silhouette change)
# ---------------------------------------------------------------------------


def test_guard_rails_clean_large_and_self_intersecting_edits(tmp_path: Path) -> None:
    # A) Clean small inflate on a unit box -> all guard rails pass.
    cube = _subdivided_box_mesh((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), subdiv=4)
    src_cube = tmp_path / "cube.glb"
    src_cube.write_bytes(_build_glb_from_specs([cube], [{"name": "Cube", "mesh": 0}]))

    res_ok = shape.apply_shape(
        src_cube,
        {
            "id": "small_bump",
            "tool": "shape",
            "target": {"part": "Cube", "region": {"center": [0.0, 0.5, 0.0], "radius": 0.4}},
            "params": {"mode": "inflate", "amount": 0.3},
        },
        tmp_path / "out_ok",
    )
    assert res_ok["applied"] == ["small_bump"]
    checks_ok = res_ok["checks"]
    assert checks_ok["passed"] is True
    assert checks_ok["bumpSize"]["passed"] is True
    assert 0.0 < checks_ok["bumpSize"]["ratio"] <= shape.MAX_BUMP_SIZE_RATIO
    assert checks_ok["selfIntersection"]["passed"] is True
    assert checks_ok["selfIntersection"]["selfIntersects"] is False
    assert checks_ok["selfIntersection"]["crossingPairs"] == 0
    assert checks_ok["silhouetteChange"]["passed"] is True
    assert checks_ok["silhouetteChange"]["ratio"] > 0.0

    # B) Huge inflate -> triggers bumpSize and silhouetteChange guard rails, still applied.
    res_huge = shape.apply_shape(
        src_cube,
        {
            "id": "huge_bump",
            "tool": "shape",
            "target": {"part": "Cube", "region": {"center": [0.0, 0.5, 0.0], "radius": 1.2}},
            "params": {"mode": "inflate", "amount": 1.0},
        },
        tmp_path / "out_huge",
    )
    assert res_huge["applied"] == ["huge_bump"]
    assert res_huge["checks"]["passed"] is False
    assert res_huge["checks"]["bumpSize"]["passed"] is False
    assert res_huge["checks"]["bumpSize"]["ratio"] > shape.MAX_BUMP_SIZE_RATIO
    assert res_huge["checks"]["silhouetteChange"]["passed"] is False
    assert res_huge["checks"]["silhouetteChange"]["ratio"] > shape.MAX_SILHOUETTE_CHANGE_RATIO
    assert len(res_huge["notes"]) >= 2

    # C) Extreme deflate on a thin slab pushes the top face straight through the bottom face -> self-intersection!
    slab = _subdivided_box_mesh((-0.5, -0.08, -0.5), (0.5, 0.08, 0.5), subdiv=4)
    src_slab = tmp_path / "slab.glb"
    src_slab.write_bytes(_build_glb_from_specs([slab], [{"name": "Slab", "mesh": 0}]))

    res_int = shape.apply_shape(
        src_slab,
        {
            "id": "poke_through",
            "tool": "shape",
            "target": {"part": "Slab", "region": {"center": [0.0, 0.08, 0.0], "radius": 0.45}},
            "params": {"mode": "deflate", "amount": 1.0},
        },
        tmp_path / "out_int",
    )
    # Edit must STILL be applied even though it self-intersects.
    assert res_int["applied"] == ["poke_through"]
    assert Path(res_int["path"]).is_file()
    slab_after = _read_node_mesh(Path(res_int["path"]).read_bytes(), "Slab")["pos"]
    assert float(slab_after[:, 1].min()) < -0.10  # Top center actually poked below y=-0.08 bottom face.

    si = res_int["checks"]["selfIntersection"]
    assert si["selfIntersects"] is True
    assert si["passed"] is False
    assert si["crossingPairs"] > 0
    assert res_int["checks"]["passed"] is False
    assert any("自相穿插" in note for note in res_int["notes"])


# ---------------------------------------------------------------------------
# 5. Unknown part / edge -> "reconfirm" while other ops still apply + validation
# ---------------------------------------------------------------------------


def test_unknown_part_or_edge_gives_reconfirm_while_other_ops_apply(tmp_path: Path) -> None:
    box = _box_with_blurred_edges(blurred_pairs={frozenset(("top", "front"))}, share_blurred_vertices=True)
    panel = _grid_mesh(nx=8, nz=8, size=1.0)
    raw_in = _build_glb_from_specs(
        [{**box, "name": "CrateMesh"}, {**panel, "name": "PanelMesh"}],
        [
            {"name": "Crate", "mesh": 0},
            {"name": "Panel", "mesh": 1, "translation": [2.0, 0.0, 0.0]},
            {"name": "EmptyGroup", "children": []},
        ],
    )
    src = tmp_path / "mixed.glb"
    src.write_bytes(raw_in)

    real_edge_id = shape.soft_edges(src, "Crate")[0]["id"]
    ops = [
        {
            "id": "bad_part",
            "tool": "shape",
            "target": {"part": "MissingPart", "region": {"center": [0.0, 0.0, 0.0], "radius": 0.5}},
            "params": {"mode": "inflate", "amount": 0.3},
        },
        {
            "id": "empty_node",
            "tool": "shape",
            "target": {"part": "EmptyGroup", "region": {"center": [0.0, 0.0, 0.0], "radius": 0.5}},
            "params": {"mode": "inflate", "amount": 0.3},
        },
        {
            "id": "bad_edge",
            "tool": "shape",
            "target": {"part": "Crate"},
            "params": {"mode": "edge", "edge": "edge_00000000", "style": "sharp"},
        },
        {
            "id": "disabled_bad",
            "tool": "shape",
            "enabled": False,
            "target": {"part": "MissingPart", "region": {"center": [0.0, 0.0, 0.0], "radius": 0.5}},
            "params": {"mode": "inflate", "amount": 0.3},
        },
        {
            "id": "good_sculpt",
            "tool": "shape",
            "target": {"part": "Panel", "region": {"center": [2.0, 0.0, 0.0], "radius": 0.4}},
            "params": {"mode": "inflate", "amount": 0.4},
        },
        {
            "id": "good_edge",
            "tool": "shape",
            "target": {"part": "Crate"},
            "params": {"mode": "edge", "edge": real_edge_id, "style": "sharp"},
        },
    ]

    cleaned = shape.clean_ops(
        ops,
        node_names={"Crate", "Panel", "EmptyGroup"},
        edge_ids_by_part={"Crate": {real_edge_id}},
    )
    by_id = {o["id"]: o for o in cleaned}
    assert by_id["bad_part"]["status"] == "reconfirm"
    assert by_id["bad_edge"]["status"] == "reconfirm"
    assert by_id["good_sculpt"]["status"] == "ok"
    assert by_id["good_edge"]["status"] == "ok"

    res = shape.apply_shape(src, ops, tmp_path / "out_mixed")
    assert res["reconfirm"] == ["bad_part", "empty_node", "bad_edge"]
    assert res["applied"] == ["good_sculpt", "good_edge"]
    ops_by_id = {o["id"]: o for o in res["ops"]}
    assert ops_by_id["bad_part"]["status"] == "reconfirm"
    assert ops_by_id["empty_node"]["status"] == "reconfirm"
    assert ops_by_id["bad_edge"]["status"] == "reconfirm"
    assert ops_by_id["good_sculpt"]["status"] == "ok"
    assert ops_by_id["good_edge"]["status"] == "ok"
    assert len(res["notes"]) >= 3

    out_path = Path(res["path"])
    # Both good ops actually took effect.
    assert shape.soft_edges(out_path, "Crate") == []
    panel_before = _read_node_mesh(raw_in, "Panel")["pos"]
    panel_after = _read_node_mesh(out_path.read_bytes(), "Panel")["pos"]
    assert float((panel_after[:, 1] - panel_before[:, 1]).max()) > 0.05
    # Source file stays completely unchanged.
    assert src.read_bytes() == raw_in


def test_validation_and_output_collision_raise_chinese_422(tmp_path: Path) -> None:
    box = _subdivided_box_mesh((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), subdiv=1)
    src = tmp_path / "edited.glb"
    src.write_bytes(_build_glb_from_specs([box], [{"name": "Box", "mesh": 0}]))

    with pytest.raises(Problem) as exc_out:
        shape.apply_shape(src, [], tmp_path)
    assert exc_out.value.status == 422 and exc_out.value.code == "INVALID_OUTPUT"

    bad_ops = [
        {"id": "b1", "tool": "part", "target": {"part": "Box"}, "params": {"mode": "inflate", "amount": 0.2}},
        {"id": "b2", "tool": "shape", "target": {"part": "Box", "region": {"center": [0, 0, 0], "radius": -1.0}}, "params": {"mode": "inflate", "amount": 0.2}},
        {"id": "b3", "tool": "shape", "target": {"part": "Box", "region": {"center": [0, 0, 0], "radius": 0.5}}, "params": {"mode": "inflate", "amount": 1.5}},
        {"id": "b4", "tool": "shape", "target": {"part": "Box", "region": {"center": [0, 0, 0], "radius": 0.5}}, "params": {"mode": "twist", "amount": 0.2}},
        {"id": "b5", "tool": "shape", "target": {"part": "Box"}, "params": {"mode": "edge", "edge": "e1", "style": "jagged"}},
    ]
    for bad in bad_ops:
        with pytest.raises(Problem) as exc:
            shape.clean_ops([bad], node_names={"Box"})
        assert exc.value.status == 422
        assert any("\u4e00" <= ch <= "\u9fff" for ch in str(exc.value))


def test_edge_bevel_and_default_style_under_rotated_scaled_parent(tmp_path: Path) -> None:
    box = _box_with_blurred_edges(
        blurred_pairs={frozenset(("top", "front")), frozenset(("bottom", "back"))},
        share_blurred_vertices=True,
    )
    raw_in = _build_glb_from_specs(
        [box],
        [
            {
                "name": "RigRoot",
                "children": [1],
                "translation": [1.0, 0.5, -0.5],
                "rotation": _quat_axis_angle((0.0, 1.0, 0.0), 35.0),
                "scale": [1.5, 1.0, 2.0],
            },
            {"name": "Crate", "mesh": 0, "translation": [0.2, 0.0, 0.1]},
        ],
    )
    src = tmp_path / "hier_edges.glb"
    src.write_bytes(raw_in)
    in_gltf, _ = _unpack_glb(raw_in)

    edges = shape.soft_edges(src, "Crate")
    assert len(edges) == 2
    # 10 sharp edges vs 1 other blurred edge -> both recommend "sharp".
    assert all(e["recommended"] == "sharp" for e in edges)

    # Apply two sequential edge ops in one call: omit style on first (uses recommended "sharp"), bevel second.
    ops = [
        {"id": "e_default", "tool": "shape", "target": {"part": "Crate"}, "params": {"mode": "edge", "edge": edges[0]["id"]}},
        {"id": "e_bevel", "tool": "shape", "target": {"part": "Crate"}, "params": {"mode": "edge", "edge": edges[1]["id"], "style": "bevel"}},
    ]
    res = shape.apply_shape(src, ops, tmp_path / "out_hier_edges")
    assert res["applied"] == ["e_default", "e_bevel"]
    assert res["reconfirm"] == []
    assert res["checks"]["selfIntersection"]["passed"] is True

    out_path = Path(res["path"])
    assert shape.soft_edges(out_path, "Crate") == []
    out_gltf, _ = _unpack_glb(out_path.read_bytes())
    assert out_gltf["nodes"] == in_gltf["nodes"]

    mesh = _read_node_mesh(out_path.read_bytes(), "Crate")
    topo = stage_quality._analyze_part_topology(mesh["world_pos"], mesh["faces"], None)
    assert topo["isClosed"] is True
    assert len(topo["boundaryEdges"]) == 0
    assert len(topo["nonManifoldEdges"]) == 0
    assert int(topo["inwardMask"].sum()) == 0


def test_interleaved_bufferview_stays_intact_after_sculpt(tmp_path: Path) -> None:
    """An interleaved POSITION+NORMAL+TEXCOORD_0 bufferView (byteStride=32) must not be corrupted."""
    grid = _grid_mesh(nx=8, nz=8, size=2.0)
    pos = np.asarray(grid["pos"], dtype="<f4")
    nrm = np.asarray(grid["normals"], dtype="<f4")
    uv = np.asarray(grid["uvs"], dtype="<f4")
    faces = np.asarray(grid["faces"], dtype="<u2").reshape(-1)
    n_v = len(pos)

    interleaved = np.empty((n_v, 8), dtype="<f4")
    interleaved[:, 0:3] = pos
    interleaved[:, 3:6] = nrm
    interleaved[:, 6:8] = uv
    v_bytes = interleaved.tobytes()
    i_bytes = faces.tobytes()
    pad = (-len(v_bytes)) % 4
    bin_buf = bytearray(v_bytes + b"\x00" * pad)
    i_off = len(bin_buf)
    bin_buf.extend(i_bytes)
    if len(bin_buf) % 4:
        bin_buf.extend(b"\x00" * (4 - len(bin_buf) % 4))

    gltf = {
        "asset": {"version": "2.0", "generator": "test_interleaved"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "InterleavedGrid", "mesh": 0}],
        "meshes": [
            {
                "name": "InterleavedMesh",
                "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}],
            }
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(v_bytes), "byteStride": 32, "target": 34962},
            {"buffer": 0, "byteOffset": i_off, "byteLength": len(i_bytes), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": n_v, "type": "VEC3", "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": n_v, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": n_v, "type": "VEC2"},
            {"bufferView": 1, "componentType": 5123, "count": len(faces), "type": "SCALAR"},
        ],
    }
    raw_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    raw_json += b" " * ((-len(raw_json)) % 4)
    total = 12 + 8 + len(raw_json) + 8 + len(bin_buf)
    raw_in = (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(raw_json), b"JSON")
        + raw_json
        + struct.pack("<I4s", len(bin_buf), b"BIN\x00")
        + bytes(bin_buf)
    )
    src = tmp_path / "interleaved.glb"
    src.write_bytes(raw_in)

    op = {
        "id": "il_inf",
        "tool": "shape",
        "target": {"part": "InterleavedGrid", "region": {"center": [0.0, 0.0, 0.0], "radius": 0.6}},
        "params": {"mode": "inflate", "amount": 0.5},
    }
    res = shape.apply_shape(src, op, tmp_path / "out_il")
    assert res["applied"] == ["il_inf"]

    # Read edited GLB via shape's own accessor reader (handling stride on untouched UVs).
    edited_doc = shape.read_glb(Path(res["path"]))
    prim = edited_doc.gltf["meshes"][0]["primitives"][0]
    pos_after = shape._read_accessor(edited_doc, prim["attributes"]["POSITION"], "VEC3")
    uv_after = shape._read_accessor(edited_doc, prim["attributes"]["TEXCOORD_0"], "VEC2")
    assert np.allclose(uv_after, uv, atol=1e-6)
    assert float((pos_after[:, 1] - pos[:, 1]).max()) > 0.1



def test_a_shape_record_and_a_part_move_go_through_the_shared_touch_up_pipeline(tmp_path: Path) -> None:
    from core_daemon.workflow import edits

    grid = _grid_mesh(nx=8, nz=8, size=2.0)
    src = tmp_path / "panel.glb"
    src.write_bytes(_build_glb_from_specs([{**grid, "name": "PanelMesh"}], [{"name": "Panel", "mesh": 0}]))
    ops = [
        {"id": "move", "tool": "part", "target": {"part": "Panel"}, "params": {"translate": [0.0, 1.0, 0.0]}},
        {"id": "bump", "tool": "shape", "target": {"part": "Panel", "region": {"center": [0.0, 1.0, 0.0], "radius": 0.5}},
         "params": {"mode": "inflate", "amount": 0.4}},
        {"id": "lost", "tool": "shape", "target": {"part": "Gone", "region": {"center": [0, 0, 0], "radius": 1}},
         "params": {"mode": "smooth", "amount": 0.5}},
    ]
    result = edits.apply_to_glb(src, ops, tmp_path / "out")
    assert result["applied"] == ["move", "bump"] and result["reconfirm"] == ["lost"]
    out_gltf, _ = _unpack_glb(Path(result["path"]).read_bytes())
    assert out_gltf["nodes"][0]["translation"] == pytest.approx([0.0, 1.0, 0.0])
    assert edits.rerun_from(ops) == "join"
