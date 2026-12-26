"""Shared synthetic GLB builders for the stage quality tests."""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core_daemon.stage_quality import _analyze_part_topology


def make_box_mesh(
    size: tuple[float, float, float],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    uv_scale: float = 1.0,
    uv_offset: tuple[float, float] = (0.0, 0.0),
    subdiv: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight outward-wound axis-aligned box with clean per-face UVs & normals.

    Returns (positions[V,3], faces[F,3], normals[V,3], uvs[V,2]).
    The 6 faces are laid out in a 3x2 non-overlapping atlas inside [0.02, 0.98]^2 (scaled by uv_scale).
    """
    sx, sy, sz = (float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5)
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    n = max(1, int(subdiv))

    # Each face: (normal, u_dir, v_dir, origin_corner, u_len, v_len, tile_col, tile_row)
    face_defs = [
        ((0, 0, 1), (1, 0, 0), (0, 1, 0), (-sx, -sy, sz), 2 * sx, 2 * sy, 0, 0),   # +Z front
        ((0, 0, -1), (-1, 0, 0), (0, 1, 0), (sx, -sy, -sz), 2 * sx, 2 * sy, 1, 0), # -Z back
        ((1, 0, 0), (0, 0, -1), (0, 1, 0), (sx, -sy, sz), 2 * sz, 2 * sy, 2, 0),   # +X right
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0), (-sx, -sy, -sz), 2 * sz, 2 * sy, 0, 1), # -X left
        ((0, 1, 0), (1, 0, 0), (0, 0, -1), (-sx, sy, sz), 2 * sx, 2 * sz, 1, 1),   # +Y top
        ((0, -1, 0), (1, 0, 0), (0, 0, 1), (-sx, -sy, -sz), 2 * sx, 2 * sz, 2, 1), # -Y bottom
    ]
    pts, norms, uvs, faces = [], [], [], []
    cell_w, cell_h = 1.0 / 3.0, 1.0 / 2.0
    pad = 0.03
    max_dim = max(2 * sx, 2 * sy, 2 * sz, 1e-6)

    for normal, udir, vdir, origin, ulen, vlen, col, row in face_defs:
        base = len(pts)
        n_v = np.array(normal, dtype=np.float32)
        u_v = np.array(udir, dtype=np.float32)
        v_v = np.array(vdir, dtype=np.float32)
        o_v = np.array(origin, dtype=np.float32) + np.array([cx, cy, cz], dtype=np.float32)
        # Keep uniform texel density proportional to world size inside each tile
        su = (ulen / max_dim) * (cell_w - 2 * pad) * uv_scale
        sv = (vlen / max_dim) * (cell_h - 2 * pad) * uv_scale
        u0 = col * cell_w + pad + uv_offset[0]
        v0 = row * cell_h + pad + uv_offset[1]
        for iy in range(n + 1):
            ty = iy / n
            for ix in range(n + 1):
                tx = ix / n
                p = np.round(o_v + u_v * (tx * ulen) + v_v * (ty * vlen), 6)
                pts.append(p)
                norms.append(n_v)
                uvs.append([u0 + tx * su, v0 + ty * sv])
        stride = n + 1
        for iy in range(n):
            for ix in range(n):
                a = base + iy * stride + ix
                b = a + 1
                c = a + stride + 1
                d = a + stride
                faces.append([a, b, c])
                faces.append([a, c, d])

    return (
        np.asarray(pts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
    )


def make_checker_png(size: int = 256, tiles: int = 16) -> bytes:
    """Create a crisp high-contrast checker PNG (with subtle quadrant tint) for UV inspection."""
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    step = max(1, size // tiles)
    yy, xx = np.mgrid[0:size, 0:size]
    chk = ((xx // step) + (yy // step)) % 2
    # Warm/cool checker so orientation & stretch jump out immediately
    arr[chk == 0] = (232, 234, 238)
    arr[chk == 1] = (52, 62, 78)
    # Faint grid lines every 4 tiles
    g4 = ((xx % (step * 4)) == 0) | ((yy % (step * 4)) == 0)
    arr[g4] = (218, 96, 48)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + fill * (4 - rem)


def write_glb_parts(
    path: Path,
    parts: list[dict[str, Any]],
    *,
    materials: list[dict[str, Any]] | None = None,
    images_png: list[bytes] | None = None,
    extras: dict[str, Any] | None = None,
) -> Path:
    """Write a clean glTF 2.0 binary (.glb) from part dicts.

    Each part dict:
      name: str
      positions: (V, 3) float32
      faces: (F, 3) uint32
      normals: optional (V, 3) float32
      uvs: optional (V, 2) float32
      translation: optional [x, y, z]
      rotation: optional [x, y, z, w]
      scale: optional [sx, sy, sz]
      matrix: optional 16 floats (column-major)
      children: optional list[int] (node indices)
      material: optional int (material index)
      extras: optional dict
    """
    bin_buf = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def add_view(raw: bytes, target: int | None = None) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        offset = len(bin_buf)
        bin_buf.extend(raw)
        entry: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        views.append(entry)
        return len(views) - 1

    def add_accessor(arr: np.ndarray, acc_type: str, comp_type: int, target: int | None = None, bounds: bool = False) -> int:
        arr_c = np.ascontiguousarray(arr)
        v_idx = add_view(arr_c.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": v_idx,
            "componentType": comp_type,
            "count": int(len(arr_c)),
            "type": acc_type,
        }
        if bounds and len(arr_c):
            acc["min"] = [float(v) for v in arr_c.min(axis=0)]
            acc["max"] = [float(v) for v in arr_c.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    gltf_images: list[dict[str, Any]] = []
    gltf_textures: list[dict[str, Any]] = []
    if images_png:
        for i, png_bytes in enumerate(images_png):
            v_idx = add_view(png_bytes)
            gltf_images.append({"bufferView": v_idx, "mimeType": "image/png"})
            gltf_textures.append({"source": i})

    gltf_materials: list[dict[str, Any]] = []
    if materials is not None:
        gltf_materials = list(materials)
    elif images_png:
        gltf_materials = [{
            "name": "TexturedMat",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.1,
                "roughnessFactor": 0.6,
            },
        }]
    else:
        gltf_materials = [{
            "name": "DefaultMat",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.72, 0.74, 0.78, 1.0],
                "metallicFactor": 0.1,
                "roughnessFactor": 0.6,
            },
        }]

    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    child_set: set[int] = set()
    for p in parts:
        for ch in p.get("children") or ():
            child_set.add(int(ch))

    for idx, p in enumerate(parts):
        pos = np.asarray(p["positions"], dtype=np.float32)
        faces = np.asarray(p["faces"], dtype=np.uint32).reshape(-1)
        attrs: dict[str, int] = {
            "POSITION": add_accessor(pos, "VEC3", 5126, target=34962, bounds=True),
        }
        if p.get("normals") is not None:
            nrm = np.asarray(p["normals"], dtype=np.float32)
            attrs["NORMAL"] = add_accessor(nrm, "VEC3", 5126, target=34962)
        if p.get("uvs") is not None:
            uv = np.asarray(p["uvs"], dtype=np.float32)
            attrs["TEXCOORD_0"] = add_accessor(uv, "VEC2", 5126, target=34962)
        ind_acc = add_accessor(faces, "SCALAR", 5125, target=34963)
        prim: dict[str, Any] = {
            "attributes": attrs,
            "indices": ind_acc,
            "mode": 4,
            "material": int(p.get("material", 0)),
        }
        mesh_entry: dict[str, Any] = {"name": p["name"], "primitives": [prim]}
        if p.get("mesh_extras"):
            mesh_entry["extras"] = dict(p["mesh_extras"])
        meshes.append(mesh_entry)

        node: dict[str, Any] = {"name": p["name"], "mesh": idx}
        if "matrix" in p and p["matrix"] is not None:
            node["matrix"] = [float(v) for v in p["matrix"]]
        else:
            if p.get("translation") is not None:
                node["translation"] = [float(v) for v in p["translation"]]
            if p.get("rotation") is not None:
                node["rotation"] = [float(v) for v in p["rotation"]]
            if p.get("scale") is not None:
                node["scale"] = [float(v) for v in p["scale"]]
        if p.get("children"):
            node["children"] = [int(c) for c in p["children"]]
        if p.get("extras"):
            node["extras"] = dict(p["extras"])
        nodes.append(node)

    roots = [i for i in range(len(nodes)) if i not in child_set]
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "AssetStudio-StageQuality"},
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": gltf_materials,
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    if gltf_images:
        gltf["images"] = gltf_images
        gltf["textures"] = gltf_textures
    if extras:
        gltf["extras"] = extras

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = _pad4(bytes(bin_buf), b"\x00")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_bytes), b"BIN\x00"))
        f.write(bin_bytes)
    return path


def box_part(name: str, size: tuple[float, float, float], center: tuple[float, float, float] = (0.0, 0.0, 0.0),
             *, subdiv: int = 1, **node: Any) -> dict[str, Any]:
    """A `write_glb_parts` entry for one box; `node` adds or replaces entries such as translation or uvs."""
    positions, faces, normals, uvs = make_box_mesh(size, center, subdiv=subdiv)
    return {"name": name, "positions": positions, "faces": faces, "normals": normals, "uvs": uvs, **node}


def failed_checks(report: dict[str, Any]) -> set[str]:
    """Names of the failed checks of a stage report, whose verdict has to agree with them."""
    failed = {check["name"] for check in report["checks"] if not check["passed"]}
    assert report["passed"] is (not failed), report["defects"]
    return failed


def topology_faults(points: np.ndarray, quads: np.ndarray) -> set[str]:
    """Kinds of topology fault found in one quad mesh; empty for a closed skin."""
    measured = _analyze_part_topology(points, quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), None)
    edges = {name for name in ("boundaryEdges", "nonManifoldEdges") if len(measured[name])}
    masks = ("interiorMask", "inwardMask", "degenerateMask", "duplicateMask")
    return edges | {name for name in masks if measured[name].any()}
