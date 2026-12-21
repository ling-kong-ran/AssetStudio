"""Shared synthetic GLB builders, real-model paths, and JPEG contact-sheet helpers for stage quality tests."""
from __future__ import annotations

import io
import json
import math
import os
import tempfile
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# The real stage models are not part of the repository: point ASSET_STUDIO_STAGE_RUNS_DIR at them, or the tests that
# need them are skipped. Review sheets go to ASSET_STUDIO_STAGE_SHEETS_DIR (default: the system temp directory).
_SCRATCH = Path(tempfile.gettempdir()) / "assetstudio-stage"
SHEETS_DIR = Path(os.environ.get("ASSET_STUDIO_STAGE_SHEETS_DIR", _SCRATCH / "sheets_stage"))
RUNS_DIR = Path(os.environ.get("ASSET_STUDIO_STAGE_RUNS_DIR", _SCRATCH / "runs"))

REAL_MODELS: dict[str, dict[str, Any]] = {
    "stall": {
        "path": RUNS_DIR / "stall" / "p6_now" / "model.glb",
        "category": "large_prop",
        "platform": "pc",
        "label": "stall (large_prop)",
    },
    "robot": {
        "path": RUNS_DIR / "robot" / "p5_now" / "model.glb",
        "category": "character",
        "platform": "pc",
        "label": "robot (character)",
    },
    "boombox": {
        "path": RUNS_DIR / "boombox" / "p6_now" / "model.glb",
        "category": "small_prop",
        "platform": "pc",
        "label": "boombox (small_prop)",
    },
}


def load_font(size: int = 13) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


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


def load_glb_world_parts(glb_path: Path) -> list[dict[str, Any]]:
    """Load world-space triangles, pivots, and UVs per node from a GLB."""
    from core_daemon.delivery_audit import _geometry, _get, _instances
    from core_daemon.motion_edit import _load_glb, _read_accessor

    doc = _load_glb(glb_path)
    gltf = doc.gltf
    out: list[dict[str, Any]] = []
    for idx, node, world, _ in _instances(gltf):
        mesh = _get(gltf["meshes"], node["mesh"])
        pts_list, faces_list, uv_list = [], [], []
        off = 0
        has_uv = True
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = _geometry(doc, prim, world)
            if len(faces) == 0:
                continue
            pts_list.append(pts.astype(np.float64))
            faces_list.append(faces.astype(np.int64) + off)
            if "TEXCOORD_0" in prim["attributes"]:
                uv_list.append(_read_accessor(doc, prim["attributes"]["TEXCOORD_0"], "VEC2").astype(np.float64))
            else:
                has_uv = False
            off += len(pts)
        if not faces_list:
            continue
        out.append({
            "name": node.get("name") or mesh.get("name") or f"Mesh_{idx}",
            "points": np.vstack(pts_list),
            "faces": np.vstack(faces_list),
            "uvs": np.vstack(uv_list) if (has_uv and len(uv_list) == len(pts_list)) else None,
            "pivot": world[:3, 3].astype(np.float64),
            "world": world.astype(np.float64),
        })
    return out


def ortho_camera_basis(azimuth_deg: float = 38.0, elevation_deg: float = 24.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (right, up, view_dir_toward_eye) orthonormal basis in glTF +Y-up space."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    eye = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)], dtype=np.float64)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(eye, up_ref))) > 0.98:
        up_ref = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    right = np.cross(up_ref, eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    up /= np.linalg.norm(up)
    return right, up, eye


def render_shaded_tile(
    meshes: Sequence[tuple[np.ndarray, np.ndarray, tuple[int, int, int] | np.ndarray]],
    width: int,
    height: int,
    *,
    azimuth_deg: float = 36.0,
    elevation_deg: float = 22.0,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    bg: tuple[int, int, int] = (24, 27, 33),
    lines: Sequence[tuple[np.ndarray, np.ndarray, tuple[int, int, int], int]] | None = None,
    markers: Sequence[tuple[np.ndarray, tuple[int, int, int], int, str | None]] | None = None,
    fill_frac: float = 0.80,
) -> Image.Image:
    """Fast z-buffered orthographic software renderer with optional 3D line segments & point markers.

    Each item in `meshes` is (points[V,3], faces[F,3], color_rgb_or_per_face_colors[F,3]).
    """
    rx, ry, eye = ortho_camera_basis(azimuth_deg, elevation_deg)
    if bounds is not None:
        lo, hi = np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64)
    else:
        all_pts = [p for p, f, _ in meshes if len(p) and len(f)]
        if lines:
            for a, b, _, _ in lines:
                all_pts.append(np.asarray([a, b], dtype=np.float64))
        stacked = np.vstack(all_pts) if all_pts else np.zeros((1, 3))
        lo, hi = stacked.min(axis=0), stacked.max(axis=0)

    ctr = 0.5 * (lo + hi)
    corners = np.array([[lo[0] if i & 1 else hi[0], lo[1] if i & 2 else hi[1], lo[2] if i & 4 else hi[2]] for i in range(8)])
    proj_x = (corners - ctr) @ rx
    proj_y = (corners - ctr) @ ry
    span_x = max(float(proj_x.max() - proj_x.min()), 1e-5)
    span_y = max(float(proj_y.max() - proj_y.min()), 1e-5)
    scale = min((fill_frac * width) / span_x, (fill_frac * height) / span_y)
    cx, cy = 0.5 * width, 0.5 * height

    def project(pts3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts3 - ctr
        sx = (rel @ rx) * scale + cx
        sy = cy - (rel @ ry) * scale
        sz = rel @ eye  # larger = closer to camera
        return sx, sy, sz

    col = np.full((height, width, 3), bg, dtype=np.uint8)
    zbuf = np.full((height, width), -np.inf, dtype=np.float32)
    light1 = np.array([0.38, 0.62, 0.68], dtype=np.float64)
    light1 /= np.linalg.norm(light1)

    # Rasterize triangles via painter-order or fast z-buffer (vectorized per-bbox for crispness)
    import cv2

    # For large meshes (> 6000 tris) use depth-sorted painter's algorithm via cv2.fillConvexPoly (instant & clean);
    # for smaller meshes also works cleanly with back-to-front sorting!
    tri_list_2d = []
    tri_depths = []
    tri_colors = []

    for pts, faces, color in meshes:
        if len(pts) == 0 or len(faces) == 0:
            continue
        sx, sy, sz = project(pts)
        p0, p1, p2 = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        valid = fn_len[:, 0] > 1e-12
        if not valid.any():
            continue
        faces_v = faces[valid]
        fn = fn[valid] / fn_len[valid]
        fn_cam = np.column_stack([fn @ rx, fn @ ry, fn @ eye])
        shade = np.clip(0.32 + 0.68 * np.abs(fn_cam @ light1), 0.25, 1.0)
        depths = sz[faces_v].mean(axis=1)
        if isinstance(color, np.ndarray) and color.ndim == 2:
            c_arr = color[valid].astype(np.float64)
        else:
            c_arr = np.broadcast_to(np.asarray(color, dtype=np.float64), (len(faces_v), 3))
        shaded = np.clip(np.rint(c_arr * shade[:, None]), 0, 255).astype(np.uint8)
        poly2d = np.rint(np.stack([sx[faces_v], sy[faces_v]], axis=-1)).astype(np.int32)
        tri_list_2d.append(poly2d)
        tri_depths.append(depths)
        tri_colors.append(shaded)

    if tri_list_2d:
        all_poly = np.concatenate(tri_list_2d, axis=0)
        all_z = np.concatenate(tri_depths, axis=0)
        all_c = np.concatenate(tri_colors, axis=0)
        order = np.argsort(all_z)  # far to near
        for idx in order:
            c = all_c[idx]
            cv2.fillConvexPoly(col, all_poly[idx], (int(c[0]), int(c[1]), int(c[2])))

    img = Image.fromarray(col, mode="RGB")
    draw = ImageDraw.Draw(img)
    font = load_font(11)

    if lines:
        for a, b, lcol, lw in lines:
            p2 = np.vstack([np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)])
            sx, sy, _ = project(p2)
            draw.line([(float(sx[0]), float(sy[0])), (float(sx[1]), float(sy[1]))], fill=lcol, width=int(lw))

    if markers:
        for pt, mcol, rad, label in markers:
            sx, sy, _ = project(np.asarray([pt], dtype=np.float64))
            x, y = float(sx[0]), float(sy[0])
            draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=mcol, outline=(255, 255, 255), width=1)
            if label:
                draw.text((x + rad + 3, y - 6), label, fill=mcol, font=font)

    return img


def compose_contact_sheet(
    tiles: Sequence[tuple[Image.Image, str, str, bool | None]],
    *,
    title: str,
    subtitle: str = "",
    cols: int = 4,
    max_width: int = 1280,
    footer_lines: Sequence[str] = (),
) -> Image.Image:
    """Arrange labeled tiles into a crisp dark-themed contact sheet <= max_width px wide."""
    n = len(tiles)
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    pad = 10
    header_h = 54 if subtitle else 36
    tile_head_h = 40
    footer_h = (18 * len(footer_lines) + 14) if footer_lines else 8

    cell_w = (max_width - pad * (cols + 1)) // cols
    # Keep aspect ratio of first tile
    t0_w, t0_h = tiles[0][0].size
    img_h = max(120, int(round(cell_w * t0_h / max(1, t0_w))))
    cell_h = img_h + tile_head_h

    total_w = pad * (cols + 1) + cell_w * cols
    total_h = header_h + pad + rows * (cell_h + pad) + footer_h
    sheet = Image.new("RGB", (total_w, total_h), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    f_title = load_font(17)
    f_sub = load_font(12)
    f_cell = load_font(12)
    f_small = load_font(11)

    draw.text((pad, 8), title, fill=(240, 244, 250), font=f_title)
    if subtitle:
        draw.text((pad, 31), subtitle, fill=(168, 178, 194), font=f_sub)
    draw.line([(0, header_h - 2), (total_w, header_h - 2)], fill=(48, 54, 64), width=1)

    for idx, (tile_img, label, metrics_line, passed) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)
        border = (56, 188, 108) if passed is True else (230, 68, 68) if passed is False else (82, 92, 108)
        draw.rectangle([x0 - 1, y0 - 1, x0 + cell_w, y0 + cell_h], outline=border, fill=(24, 27, 33), width=2)
        resized = tile_img.resize((cell_w, img_h), Image.Resampling.LANCZOS)
        sheet.paste(resized, (x0, y0 + tile_head_h))

        badge = "PASS" if passed is True else "FAIL" if passed is False else "INFO"
        bcol = (44, 176, 98) if passed is True else (220, 60, 60) if passed is False else (90, 110, 140)
        draw.rectangle([x0 + 4, y0 + 4, x0 + 44, y0 + 20], fill=bcol)
        draw.text((x0 + 9, y0 + 5), badge, fill=(255, 255, 255), font=f_small)
        draw.text((x0 + 50, y0 + 4), label[:42], fill=(235, 240, 248), font=f_cell)
        draw.text((x0 + 6, y0 + 23), metrics_line[:56], fill=(176, 186, 200), font=f_small)

    if footer_lines:
        fy = total_h - footer_h + 6
        draw.line([(0, fy - 5), (total_w, fy - 5)], fill=(48, 54, 64), width=1)
        for li, line in enumerate(footer_lines):
            draw.text((pad, fy + li * 18), line, fill=(190, 198, 212), font=f_small)

    return sheet


def require_real_models() -> None:
    """Skip the rest of a test when the real stage models are not available on this machine."""
    missing = [name for name, info in REAL_MODELS.items() if not info["path"].is_file()]
    if missing:
        import pytest

        pytest.skip(f"Set ASSET_STUDIO_STAGE_RUNS_DIR to the real stage models (missing: {', '.join(missing)})")


def save_sheet_jpg(img: Image.Image, path: Path, *, max_width: int = 1280, quality: int = 86) -> Path:
    if img.width > max_width:
        h = int(round(img.height * max_width / img.width))
        img = img.resize((max_width, h), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, format="JPEG", quality=quality, optimize=True)
    return path
