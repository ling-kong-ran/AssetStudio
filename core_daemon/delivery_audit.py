"""Inspect the exported glTF scene itself, independent of its construction scores."""

from __future__ import annotations

import base64
import struct
from functools import lru_cache, partial
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from .draft_views import _SIZE, _matrix, _pixels, _sample
from .fidelity import _fit_canvas, score_geometry_masks
from .motion_edit import _get_buffer_bytes, _load_glb, _read_accessor
from .i18n import tr
from .store import Problem, inspect_glb_meta
from .surface_seams import SurfaceSeams
from .voxel_carving import CANONICAL_VIEWS

_INPUT_ERRORS = (
    OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError,
    ArithmeticError, EOFError, SyntaxError, struct.error, Image.DecompressionBombError,
)
# Reuse the same points across maps, without changing the application's RNG.
_BARYCENTRIC = np.random.default_rng(0).dirichlet([1, 1, 1], 1024)
_AREA_SAMPLES = (np.arange(len(_BARYCENTRIC)) + .5) / len(_BARYCENTRIC)


def _get(items, index):
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError(tr("GLB 索引 {index} 越界", index=repr(index)))
    return items[index]


def _instances(gltf):
    """Visit the selected scene only. A referenced mesh may have several instances."""
    nodes = gltf["nodes"]
    if gltf.get("scenes"):
        roots = _get(gltf["scenes"], gltf.get("scene", 0)).get("nodes", [])
    else:
        children = {child for node in nodes for child in node.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    stack = [(i, np.eye(4), None) for i in reversed(roots)]
    seen = set()
    while stack:
        i, parent, parent_mesh = stack.pop()
        node = _get(nodes, i)
        if i in seen:
            raise ValueError(tr("GLB 节点层级存在循环或重复引用"))
        seen.add(i)
        if "matrix" in node and any(k in node for k in ("translation", "rotation", "scale")):
            raise ValueError(tr("GLB 节点不能同时指定矩阵和分离变换"))
        for field, length in (("translation", 3), ("rotation", 4), ("scale", 3), ("matrix", 16)):
            if field in node and np.shape(node[field]) != (length,):
                raise ValueError(tr("GLB 节点的 {field} 长度无效", field=field))
        world = parent @ _matrix(node)
        if not np.isfinite(world).all() or not np.allclose(world[3], [0, 0, 0, 1]):
            raise ValueError(tr("GLB 节点变换无效"))
        if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
            raise ValueError(tr("请先展开 GPU 实例，再检查交付物"))
        if "mesh" in node:
            yield i, node, world, parent_mesh
            parent_mesh = i
        stack.extend((child, world, parent_mesh) for child in reversed(node.get("children", [])))


def _geometry(doc, prim, world):
    attr = prim["attributes"]
    pos = _read_accessor(doc, attr["POSITION"], "VEC3")
    if "indices" in prim:
        accessor = _get(doc.gltf["accessors"], prim["indices"])
        if accessor["componentType"] not in (5121, 5123, 5125) or accessor.get("normalized"):
            raise ValueError(tr("GLB 三角形索引必须是无符号整数"))
        indices = _read_accessor(doc, prim["indices"], "SCALAR").astype(np.int64)
        if indices.max() >= len(pos):
            raise ValueError(tr("GLB 三角形引用了不存在的顶点"))
    else:
        indices = np.arange(len(pos))
    if len(indices) < 3:
        raise ValueError(tr("GLB 图元缺少顶点"))
    mode = prim.get("mode", 4)
    if mode == 4:
        faces = indices.reshape(-1, 3)
    elif mode == 5:
        # Triangle strip winding differs on alternate faces. Neither unsigned
        # areas nor two-sided silhouettes depend on winding.
        faces = np.lib.stride_tricks.sliding_window_view(indices, 3)
    else:
        faces = np.column_stack((np.full(len(indices) - 2, indices[0]), indices[1:-1], indices[2:]))
    points = pos @ world[:3, :3].T + world[:3, 3]
    return points, faces


def _image(doc, index, *, sample=False):
    """Decode bounded, embedded raster data. Retain only a small sampling image."""
    gltf = doc.gltf
    descriptor = _get(gltf["images"], index)
    if "bufferView" in descriptor:
        view = _get(gltf["bufferViews"], descriptor["bufferView"])
        buffer = _get(gltf["buffers"], view["buffer"])
        data = _get_buffer_bytes(doc, view["buffer"])
        offset, length = view.get("byteOffset", 0), view["byteLength"]
        if (type(offset) is not int or type(length) is not int or offset < 0 or length <= 0
                or offset + length > min(len(data), buffer["byteLength"])):
            raise ValueError(tr("GLB 贴图数据越界"))
        raw = memoryview(data)[offset:offset + length]
    else:
        header, _, payload = descriptor["uri"].partition(",")
        if not header.startswith("data:image/") or not header.endswith(";base64"):
            raise ValueError(tr("GLB 贴图需要内嵌图像"))
        raw = base64.b64decode(payload, validate=True)
    with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP", "AVIF")) as im:
        if im.width * im.height > 67_108_864 or max(im.size) > 32_768:
            raise ValueError(tr("GLB 贴图超过解码尺寸上限"))
        im.load()
        if sample:
            # Drop unused alpha *before* filtering. Otherwise transparent atlas
            # pixels would be premultiplied into the measured linear channels.
            if im.mode.startswith("I;16"):
                im = im.point(lambda x: x / 257)
            rgb = im if im.mode == "RGB" else im.convert("RGB")
            rgb.thumbnail((1024, 1024), Image.Resampling.BOX)
            return np.asarray(rgb)
        return im.size


class _Mapping(NamedTuple):
    uv: np.ndarray
    invalid: np.ndarray
    scale: list
    offset: list
    rotation: float


def _mapping(doc, prim, count, faces, info, channels):
    """Validate the selected UV set once per primitive, independently of texture role."""
    transform = info.get("extensions", {}).get("KHR_texture_transform", {})
    channel = transform.get("texCoord", info.get("texCoord", 0))
    if type(channel) is not int or channel < 0:
        raise ValueError(tr("GLB 贴图 UV 通道无效"))
    if channel not in channels:
        uv = _read_accessor(doc, prim["attributes"][f"TEXCOORD_{channel}"], "VEC2")
        if len(uv) != count:
            raise ValueError(tr("GLB 贴图 UV 与位置数量不一致"))
        a, b, c = uv[faces].transpose(1, 0, 2)
        du, dv = (b - a).T
        eu, ev = (c - a).T
        channels[channel] = uv, du * ev == dv * eu
    uv, invalid = channels[channel]
    scale, offset = transform.get("scale", [1, 1]), transform.get("offset", [0, 0])
    rotation = transform.get("rotation", 0.0)
    if np.shape(scale) != (2,) or np.shape(offset) != (2,) or not np.isfinite([*scale, *offset, rotation]).all():
        raise ValueError(tr("GLB 贴图变换无效"))
    # Only a singular scale can collapse a non-degenerate triangle.
    if 0 in scale:
        invalid = np.ones(len(faces), dtype=bool)
    return _Mapping(uv, invalid, scale, offset, rotation)


def _probe(image, sampler, mapping, faces, weights):
    """Probe the UV footprint, so variation in an unused atlas tile does not count."""
    uv, _, scale, offset, rotation = mapping
    # Stratify by world area and use a reproducible set of interior points.
    ends = np.cumsum(weights)
    ids = np.searchsorted(ends, _AREA_SAMPLES * ends[-1], side="right")
    xy = np.einsum("ij,ijk->ik", _BARYCENTRIC, uv[faces[ids]])
    c, s = np.cos(rotation), np.sin(rotation)
    xy = xy * scale @ [[c, s], [-s, c]] + offset
    samples = _sample(SimpleNamespace(image=image, sampler=sampler), xy)
    # Suppress float32 interpolation noise around an exact one-code difference.
    return np.round(np.ptp(samples, axis=0).astype(float) * 255, 3)


def _active_channels(key, info, pbr, variation):
    """Require more than one effective 8-bit step in a rendered channel."""
    if key == "normalTexture":
        scale = info.get("scale", 1.)
        if type(scale) not in (float, int) or not np.isfinite(scale):
            raise ValueError(tr("GLB 法线贴图强度无效"))
        return ["normal"] if abs(scale) * max(variation[:2]) > 1 else []
    # glTF packs roughness in G and metalness in B. Ignore R even for an ORM map.
    active = []
    for role, delta in zip(("roughness", "metallic"), variation[1:3]):
        factor = pbr.get(role + "Factor", 1.)
        if type(factor) not in (float, int) or not 0 <= factor <= 1:
            raise ValueError(tr("GLB 材质系数无效"))
        if factor * delta > 1:
            active.append(role)
    if active:
        active.append("metallicRoughness")
    return active


def _stretched_area(points, faces, areas, mapping, size, limit=4):
    """Area with world-to-texel principal scale ratio above limit.

    For a triangle, ||J||²_F / |det J| = r + 1/r with singular value
    ratio r >= 1. Evaluate with edge Gram matrices to avoid per-face SVD.
    """
    uv, invalid, scale, _, rotation = mapping
    c, s = np.cos(rotation), np.sin(rotation)
    pixels = (uv * scale @ [[c, s], [-s, c]]) * size
    total = 0.0
    for start in range(0, len(faces), 65536):
        block = slice(start, start + 65536)
        a, b, d = points[faces[block]].transpose(1, 0, 2)
        p, q, t = pixels[faces[block]].transpose(1, 0, 2)
        u, v = (q - p).T
        w, z = (t - p).T
        squared = np.sum(((b - a) * z[:, None] - (d - a) * v[:, None]) ** 2, axis=1)
        squared += np.sum(((b - a) * w[:, None] - (d - a) * u[:, None]) ** 2, axis=1)
        bound = (limit + 1 / limit) * np.abs(u * z - v * w) * 2 * areas[block]
        total += float(areas[block][~invalid[block] & (squared > bound)].sum())
    return total


class _SurfaceMaterials:
    """Measure active material bindings. Labels identify provenance, never coverage."""

    def __init__(self, doc):
        self.doc = doc
        self.image = lru_cache(maxsize=8)(partial(_image, doc, sample=True))
        self.base_images = set()
        self.sizes = {}
        self.stretched = 0.0
        self.invalid = set()
        self.invalid_uv_slots, self.unreadable_slots = set(), set()
        self._tested, self._active = set(), set()
        self.area = dict.fromkeys(("projected", "inferred", "metallicRoughness", "roughness", "metallic", "normal"), 0.)

    @property
    def constant(self):
        # A shared slot can sample a flat atlas patch on only some primitives.
        return self._tested - self._active

    def _texture(self, info):
        texture = _get(self.doc.gltf["textures"], info["index"])
        source = texture.get("source")
        if source is None:
            extensions = texture["extensions"]
            source = (extensions.get("EXT_texture_webp") or extensions["EXT_texture_avif"])["source"]
        _get(self.doc.gltf["images"], source)
        return texture, source

    def _color_sampler(self, prim, pbr, info, mapping):
        """Sample RGB at the same edge midpoint in both texture charts."""
        colors=None
        if "COLOR_0" in prim["attributes"]:
            colors=_read_accessor(self.doc,prim["attributes"]["COLOR_0"])
            if colors.ndim!=2 or colors.shape[1] not in (3,4) or len(colors)!=len(mapping[0]):
                raise ValueError(tr("GLB 顶点色与位置数量不一致"))
        texture, source = self._texture(info)
        sampler = _get(self.doc.gltf["samplers"], texture["sampler"]) if "sampler" in texture else {}
        factor = np.asarray(pbr.get("baseColorFactor", [1., 1., 1., 1.])[:3], dtype=float)

        def sample(edge):
            uv, _, scale, offset, rotation = mapping
            c, s = np.cos(rotation), np.sin(rotation)
            xy = uv[edge].mean(axis=1) * scale @ [[c, s], [-s, c]] + offset
            rgb = _sample(SimpleNamespace(image=self.image(source), sampler=sampler), xy)
            linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
            if colors is not None:
                linear=linear*colors[edge,:3].mean(axis=1)
            value = np.clip(linear * factor, 0, 1)
            return np.where(value <= .0031308, 12.92*value, 1.055*value**(1/2.4)-.055)

        return sample

    def inspect(self, prim, points, faces, areas):
        count = len(points)
        self.color_sampler = None
        self.normal_binding = None
        doc, attr = self.doc, prim["attributes"]
        mat = _get(doc.gltf["materials"], prim["material"]) if "material" in prim else {}
        pbr = mat.get("pbrMetallicRoughness", {})
        channels = {}
        source, invalid = "plain", None
        if pbr.get("baseColorTexture") is not None:
            info = pbr["baseColorTexture"]
            _, image = self._texture(info)
            if image not in self.base_images:
                self.sizes[image] = _image(doc, image)
                self.base_images.add(image)
            source = "texture"
            mapping = _mapping(doc, prim, count, faces, info, channels)
            invalid = mapping.invalid
            self.stretched += _stretched_area(points, faces, areas, mapping, self.sizes[image])
            if not invalid.any():
                self.color_sampler = self._color_sampler(prim, pbr, info, mapping)
            extras = mat.get("extras")
            label = extras.get("surfaceSource") if isinstance(extras, dict) else None
            if label in ("projected", "inferred"):
                self.area[label] += float(areas[~invalid].sum())
        elif "COLOR_0" in attr:
            colors = _read_accessor(doc, attr["COLOR_0"])
            if len(colors) != count or colors.ndim != 2 or colors.shape[1] not in (3, 4):
                raise ValueError(tr("GLB 顶点色与位置数量不一致"))
            source = "vertex"

        for owner, key in ((pbr, "metallicRoughnessTexture"), (mat, "normalTexture")):
            if key not in owner:
                continue
            slot = (prim["material"], key)
            try:
                info = owner[key]
                texture, image = self._texture(info)
                sampler = _get(doc.gltf["samplers"], texture["sampler"]) if "sampler" in texture else {}
                mapping = _mapping(doc, prim, count, faces, info, channels)
                if (mapping.invalid & (areas > 0)).any():
                    self.invalid.add(slot)
                    self.invalid_uv_slots.add(slot)
                weights = np.where(mapping.invalid, 0., areas)
                mapped = float(weights.sum())
                if not mapped:
                    continue
                variation = _probe(self.image(image), sampler, mapping, faces, weights)
                active = _active_channels(key, info, pbr, variation)
                if key == "normalTexture":
                    # Keep the binding validated for this primitive, including
                    # the UV set selected by KHR_texture_transform.
                    self.normal_binding = (image, mapping.uv)
                self._tested.add(slot)
                if "KHR_materials_unlit" in mat.get("extensions", {}) or not active:
                    continue
                self._active.add(slot)
                for role in active:
                    self.area[role] += mapped
            except _INPUT_ERRORS:
                # Optional shading maps must not suppress geometric feedback on imports.
                self.invalid.add(slot)
                self.unreadable_slots.add(slot)
        return source, invalid

    def summary(self, total_area, materials, primitives):
        return {
            "materialCount": materials,
            "primitiveCount": primitives,
            "invalidMapCount": len(self.invalid),
            **({"invalidUvMapCount": len(self.invalid_uv_slots - self.unreadable_slots)} if self.invalid_uv_slots else {}),
            "constantMapCount": len(self.constant),
            **{f"{role}AreaPct": round(100 * area / total_area, 2) for role, area in self.area.items()},
        }


def _bounds(lo, hi):
    return {"min": lo.tolist(), "max": hi.tolist(), "size": (hi - lo).tolist()}


def _projections(geometry, masks, lo, hi, top_orientation, flip_top, any_heading=False):
    """Orthographic glTF Y-up cameras, matching the supplied carving convention."""
    if top_orientation not in ("x_horiz", "y_horiz") or len(flip_top) != 2:
        raise ValueError(tr("俯视方向或翻转参数无效"))
    # Axes and signs for screen right, screen down.
    cameras = {
        "front": (0, 1, 1, -1),
        "back": (0, -1, 1, -1),
        "right": (2, -1, 1, -1),
        "left": (2, 1, 1, -1),
        "top": (2, -1, 0, 1) if top_orientation == "y_horiz" else (0, 1, 2, 1),
        "bottom": (2, -1, 0, -1) if top_orientation == "y_horiz" else (0, 1, 2, -1),
    }
    scores = {}
    center = (lo + hi) / 2
    for key, source in masks.items():
        view = str(key).strip().lower()
        if view == "iso":
            continue
        if view not in CANONICAL_VIEWS or view in scores:
            raise ValueError(tr("视角无效或重复 {key}（可选：{views}）", key=key, views=", ".join(CANONICAL_VIEWS)))
        mask = np.asarray(source[1] if isinstance(source, tuple) else source, dtype=bool)
        if mask.ndim != 2 or mask.sum() < 4:
            raise ValueError(tr("{view} 的参考轮廓无效", view=view))
        _, ref, _ = _fit_canvas(None, mask)
        u, su, v, sv = cameras[view]
        if view in ("top", "bottom"):
            su *= -1 if flip_top[0] else 1
            sv *= -1 if flip_top[1] else 1
        span = max((hi - lo)[[u, v]])
        if span <= 0:
            scores[view] = 0.0
            continue
        # Fixed scale per view, then recenter on the actual nonempty silhouette.
        # Unsampled vertices never contribute to the frame or silhouette.
        scale = 0.9 * ref.shape[0] / span
        canvas = np.zeros((_SIZE, _SIZE), dtype=bool)
        for points, faces in geometry:
            screen = (points[:, [u, v]] - center[[u, v]]) * [su * scale, sv * scale] + (_SIZE - 1) / 2
            for pixels, _, _ in _pixels(screen, faces):
                canvas.ravel()[pixels] = True
        _, actual, _ = _fit_canvas(None, canvas)
        # A side drawn from the other side is the same outline mirrored, and a top view may be turned on the page.
        headings = [actual]
        if any_heading and view in ("right", "left"):
            headings.append(actual[:, ::-1])
        elif any_heading and view in ("top", "bottom"):
            headings += [np.rot90(actual, turn) for turn in (1, 2, 3)]
        scores[view] = max(round(100 * int((ref & a).sum()) / int((ref | a).sum()), 2) for a in headings)
    return scores


def _isometric_match(groups, mask):
    """Project Z-up geometry with the fixed perspective camera used by local reconstruction."""
    if mask is None:
        return None
    mask = np.asarray(mask[1] if isinstance(mask, tuple) else mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(tr("斜视参考轮廓无效"))
    if mask.sum() < 16:
        return None
    lo = np.min([vertices.min(axis=0) for vertices, _ in groups], axis=0)
    hi = np.max([vertices.max(axis=0) for vertices, _ in groups], axis=0)
    az, el = np.deg2rad([42.0, 28.0])
    direction = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    right = np.array([np.cos(az), np.sin(az), 0])
    down = np.cross(right, direction)
    distance = np.linalg.norm(hi - lo) * 1.75
    projected = []
    for vertices, faces in groups:
        p = vertices - (lo + hi) * 0.5
        xy = np.column_stack((p @ right, p @ down)) / (distance - p @ direction)[:, None]
        projected.append((xy, faces))
    origin = np.min([xy.min(axis=0) for xy, _ in projected], axis=0)
    span = (np.max([xy.max(axis=0) for xy, _ in projected], axis=0) - origin).max()
    if span <= 0:
        return None
    canvas = Image.new("L", (512, 512))
    draw = ImageDraw.Draw(canvas)
    for xy, faces in projected:
        pixels = np.rint((xy - origin) * (496 / span) + 8).astype(np.int32)
        for start in range(0, len(faces), 8192):
            chunk = faces[start : start + 8192]
            for polygon in pixels[chunk].reshape(len(chunk), -1).tolist():
                draw.polygon(polygon, fill=255)
    score = score_geometry_masks(mask, np.asarray(canvas) > 0, view="iso", size=320)
    return {
        "view": "iso",
        "camera": "studio_42_28_estimate",
        "silhouetteIoU": score["iou"],
        "missingPct": score["missingPct"],
        "excessPct": score["excessPct"],
    }


def _structure(nodes, expected_parts, size):
    if expected_parts is None:
        expected_parts = []
    if type(expected_parts) is int and expected_parts >= 0:
        count, names = expected_parts, []
    elif isinstance(expected_parts, (list, tuple)):
        names = [(v.get("name") or v.get("id")) if isinstance(v, dict) else v for v in expected_parts]
        if any(not isinstance(v, str) or not v.strip() for v in names):
            raise ValueError(tr("expected_parts 需要部件名称或数量"))
        if len(set(names)) != len(names):
            raise ValueError(tr("expected_parts 中的名称不能重复"))
        count = len(names)
    else:
        raise ValueError(tr("expected_parts 需要部件名称或数量"))
    actual_names = {n["name"] for n in nodes if n["named"]}
    missing = [name for name in names if name not in actual_names]
    pivots = np.array([n["pivot"] for n in nodes])
    buckets = np.round((pivots - pivots[0]) / (size * 1e-6))
    distinct = len(np.unique(buckets, axis=0))
    if len(nodes) == 1:
        status = "single_mesh"
    elif missing or len(nodes) < count:
        status = "missing_parts"
    elif distinct < len(nodes):
        status = "shared_pivots"
    elif any(n["parentMesh"] is not None or n["skinned"] for n in nodes):
        status = "linked_transforms"
    else:
        status = "distinct_pivots"
    return {
        "status": status,
        "distinctPivotCount": distinct,
        "expectedCount": count or None,
        "missingParts": missing,
        "independentPivotCandidates": status == "distinct_pivots",
        "verifiedInEngine": False,
    }


# The remaining 10 unique directions of a 26-DOP. The world AABB already
# covers the 3 coordinate axes. Only use vertices referenced by live faces.
_DIAGONALS = np.array([
    [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
    [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
], dtype=float).T
_DIAGONALS /= np.linalg.norm(_DIAGONALS, axis=0)


def _diagonal_intervals(points, previous=None):
    lo = np.full(_DIAGONALS.shape[1], np.inf)
    hi = -lo
    if previous is not None:
        lo, hi = previous["min"], previous["max"]
    for start in range(0, len(points), 8192):
        projected = points[start:start + 8192] @ _DIAGONALS
        lo = np.minimum(lo, projected.min(axis=0))
        hi = np.maximum(hi, projected.max(axis=0))
    return {"min": lo.tolist(), "max": hi.tolist()}


def _count_hard_edges_inside_uv_islands(
    points: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None,
    uv: np.ndarray | None,
    *,
    normal_split_deg: float = 15.0,
    crease_deg: float = 43.0,
) -> int:
    """Count sharp (hard) manifold edges whose two adjacent triangles share identical UV coordinates (no UV seam).

    A sharp edge inside a UV island makes faces with different tangent bases share texels, producing bake seams.
    """
    if uv is None or len(faces) == 0 or len(points) == 0:
        return 0
    # Weld geometric vertices by quantized 3D position so split-normal/split-UV vertices match across shared edges
    span = float(np.ptp(points, axis=0).max())
    eps = max(span * 1e-5, 1e-6)
    qpts = np.rint(points / eps).astype(np.int64)
    _, weld = np.unique(qpts, axis=0, return_inverse=True)
    weld = weld.ravel()
    n_w = int(weld.max()) + 1

    # Build all directed half-edges: (orig_v0, orig_v1, tri_idx)
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    half_orig = np.vstack([e01, e12, e20])
    tri_id = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    w0 = weld[half_orig[:, 0]]
    w1 = weld[half_orig[:, 1]]
    valid_e = w0 != w1
    if not valid_e.any():
        return 0
    half_orig = half_orig[valid_e]
    tri_id = tri_id[valid_e]
    w0 = w0[valid_e]
    w1 = w1[valid_e]

    lo = np.minimum(w0, w1)
    hi = np.maximum(w0, w1)
    key = lo * n_w + hi
    order = np.argsort(key)
    key_s = key[order]
    _, starts, counts = np.unique(key_s, return_index=True, return_counts=True)
    man = counts == 2
    if not man.any():
        return 0
    ia = order[starts[man]]
    ib = order[starts[man] + 1]
    ta, tb = tri_id[ia], tri_id[ib]
    # Keep distinct triangles
    diff_t = ta != tb
    if not diff_t.any():
        return 0
    ia, ib, ta, tb = ia[diff_t], ib[diff_t], ta[diff_t], tb[diff_t]

    # Align endpoint pairs so (a0, b0) share welded vertex lo and (a1, b1) share welded vertex hi
    a_v0 = np.where(w0[ia] <= w1[ia], half_orig[ia, 0], half_orig[ia, 1])
    a_v1 = np.where(w0[ia] <= w1[ia], half_orig[ia, 1], half_orig[ia, 0])
    b_v0 = np.where(w0[ib] <= w1[ib], half_orig[ib, 0], half_orig[ib, 1])
    b_v1 = np.where(w0[ib] <= w1[ib], half_orig[ib, 1], half_orig[ib, 0])

    # Check if edge is INSIDE a UV island (both endpoints share UV coords within 1e-4)
    uv_same = (
        (np.linalg.norm(uv[a_v0] - uv[b_v0], axis=1) < 1e-4)
        & (np.linalg.norm(uv[a_v1] - uv[b_v1], axis=1) < 1e-4)
    )
    if not uv_same.any():
        return 0

    # Among edges inside a UV island, count those that are HARD (split normals OR sharp geometric crease with split/flat shading)
    a_v0, a_v1, b_v0, b_v1 = a_v0[uv_same], a_v1[uv_same], b_v0[uv_same], b_v1[uv_same]
    ta, tb = ta[uv_same], tb[uv_same]

    if normals is not None:
        na0 = normals[a_v0]
        nb0 = normals[b_v0]
        na1 = normals[a_v1]
        nb1 = normals[b_v1]
        na0 = na0 / np.maximum(np.linalg.norm(na0, axis=1, keepdims=True), 1e-9)
        nb0 = nb0 / np.maximum(np.linalg.norm(nb0, axis=1, keepdims=True), 1e-9)
        na1 = na1 / np.maximum(np.linalg.norm(na1, axis=1, keepdims=True), 1e-9)
        nb1 = nb1 / np.maximum(np.linalg.norm(nb1, axis=1, keepdims=True), 1e-9)
        cos_split = float(np.cos(np.radians(normal_split_deg)))
        d0 = np.einsum("ij,ij->i", na0, nb0)
        d1 = np.einsum("ij,ij->i", na1, nb1)
        is_hard = (d0 < cos_split) | (d1 < cos_split)
        return int(is_hard.sum())

    # Fallback without vertex normals: geometric dihedral angle >= crease_deg
    pa0, pa1, pa2 = points[faces[ta]].transpose(1, 0, 2)
    pb0, pb1, pb2 = points[faces[tb]].transpose(1, 0, 2)
    fa = np.cross(pa1 - pa0, pa2 - pa0)
    fb = np.cross(pb1 - pb0, pb2 - pb0)
    fa = fa / np.maximum(np.linalg.norm(fa, axis=1, keepdims=True), 1e-12)
    fb = fb / np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-12)
    cos_cr = float(np.cos(np.radians(crease_deg)))
    return int((np.einsum("ij,ij->i", fa, fb) < cos_cr).sum())


def _audit(path, masks, expected_parts, top_orientation, flip_top, iso_mask, directional_bounds, diagnostics_dir=None,
           any_heading=False, *, surfaces_only=False, authoring_geometry=False):
    from .delivery_diagnostics import run_color_audits

    inspect_glb_meta(path, authoring=authoring_geometry)
    doc = _load_glb(path)
    geometry, nodes, prim_records = [], [], []
    shading, materials = _SurfaceMaterials(doc), set()
    area = {"texture": 0.0, "vertex": 0.0, "plain": 0.0}
    total = degenerate = zero_uv = skipped = surfaces = hard_edges_inside_uv = 0
    textured_prims = tangent_prims = 0
    mapped_area = 0.0
    morphs = False
    warnings, recommendations = [], []
    for i, node, world, parent_mesh in _instances(doc.gltf):
        mesh = _get(doc.gltf["meshes"], node["mesh"])
        seams = SurfaceSeams()
        intervals = None
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        triangles = 0
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) not in (4, 5, 6):
                skipped += 1
                continue
            points, faces = _geometry(doc, prim, world)
            total += len(faces)
            if total > 2_000_000:
                raise ValueError(tr("网格超过本地验收的 200 万三角面上限"))
            a, b, c = points[faces].transpose(1, 0, 2)
            areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            if not np.isfinite(areas).all():
                raise ValueError(tr("GLB 表面积无效"))
            if authoring_geometry:
                empty = int(np.count_nonzero(areas == 0))
                degenerate += empty
                triangles += len(faces) - empty
                continue
            source, invalid_uv = shading.inspect(prim, points, faces, areas)
            if invalid_uv is not None:
                zero_uv += int(invalid_uv.sum())
                mapped_area += float(areas[~invalid_uv].sum())
            if "material" in prim:
                materials.add(prim["material"])
            surfaces += 1
            morphs |= bool(prim.get("targets"))
            area[source] += float(areas.sum())
            degenerate += int(np.count_nonzero(areas == 0))
            valid_mask = areas > 0
            valid = faces[valid_mask]
            if not len(valid):
                continue
            triangles += len(valid)
            normals = None
            if "NORMAL" in prim["attributes"] and triangles <= 100_000:
                values = _read_accessor(doc, prim["attributes"]["NORMAL"], "VEC3")
                if len(values) == len(points):
                    normals = values @ np.linalg.pinv(world[:3, :3])
            from .tile_uv import base_coordinate
            coordinate=base_coordinate(doc,prim)
            uv0 = None
            if coordinate in prim["attributes"]:
                textured_prims += 1
                if "TANGENT" in prim["attributes"]:
                    tangent_prims += 1
                if triangles <= 100_000:
                    cand_uv = _read_accessor(doc, prim["attributes"][coordinate], "VEC2")
                    if len(cand_uv) == len(points):
                        uv0 = cand_uv
                        # Tangent discontinuities affect the normal texture.
                        # A repeating albedo can legitimately cross a hard edge.
                        normal_uv = shading.normal_binding[1] if shading.normal_binding else uv0
                        hard_edges_inside_uv += _count_hard_edges_inside_uv_islands(points, valid, normals, normal_uv)
            if total <= 250_000:
                prim_records.append({
                    "points": points,
                    "faces": valid,
                    "areas": areas[valid_mask],
                    "normals": normals,
                    "uv": uv0,
                    "normal_binding": shading.normal_binding,
                    "prim": prim,
                    "node_extras": node.get("extras") if isinstance(node.get("extras"), dict) else {},
                    "mesh_extras": mesh.get("extras") if isinstance(mesh.get("extras"), dict) else {},
                })
            seams.add(points, valid, normals, shading.color_sampler, material=prim.get("material"))
            used, reindexed = np.unique(valid, return_inverse=True)
            referenced = points[used]
            lo = np.minimum(lo, referenced.min(axis=0))
            hi = np.maximum(hi, referenced.max(axis=0))
            if directional_bounds:
                intervals = _diagonal_intervals(referenced, intervals)
            if masks or iso_mask is not None:
                geometry.append((referenced, reindexed.reshape(-1, 3)))
        if triangles:
            name = node.get("name") or mesh.get("name") or f"Mesh_{i}"
            if not isinstance(name, str):
                raise ValueError(tr("GLB 节点名称无效"))
            if authoring_geometry:
                nodes.append({"index": i, "name": name, "pivot": world[:3, 3].tolist()})
                continue
            nodes.append(
                {
                    "index": i,
                    "name": name,
                    "named": bool(node.get("name")),
                    "pivot": world[:3, 3].tolist(),
                    "triangles": triangles,
                    "surfaceSeams": seams.summary(),
                    "bounds": _bounds(lo, hi),
                    **({"diagonalBounds": intervals} if intervals is not None else {}),
                    "parentMesh": parent_mesh,
                    "skinned": "skin" in node,
                }
            )
    if not nodes:
        raise ValueError(tr("场景没有非退化的三角面"))
    if authoring_geometry:
        # A repair decision uses geometry only. The UV, PBR and density
        # gates belong to the derived model with its actual atlas.
        from .stage_quality import check_scale_and_pivots, check_topology
        del doc, shading
        return {"nodes": nodes, "triangles": total, "degenerateTriangles": degenerate,
                "scalePivots": check_scale_and_pivots(path),
                "topology": check_topology(path, high_poly=True, require_closed=False)}
    lo = np.min([n["bounds"]["min"] for n in nodes], axis=0)
    hi = np.max([n["bounds"]["max"] for n in nodes], axis=0)
    structure = _structure(nodes, expected_parts, float((hi - lo).max()))
    scores = _projections(geometry, masks, lo, hi, top_orientation, flip_top, any_heading)
    held_out = None
    if iso_mask is not None:
        # glTF Y-up back to the camera's Blender Z-up coordinate frame.
        z_up = [(p[:, [0, 2, 1]] * [1, -1, 1], f) for p, f in geometry]
        held_out = _isometric_match(z_up, iso_mask)
    total_area = sum(area.values())
    pct = {key: round(100 * value / total_area, 2) for key, value in area.items()}
    if skipped:
        warnings.append(tr("已略过 {skipped} 个非三角网格图元。", skipped=skipped))
    if degenerate or zero_uv:
        warnings.append(tr("发现 {degenerate} 个退化三角形，{zero_uv} 个基础色贴图三角形 UV 面积为零。", degenerate=degenerate, zero_uv=zero_uv))
        recommendations.append(tr("清理零面积面，检查使用的 UV 通道后重新烘焙。"))
    if shading.invalid:
        warnings.append(tr("{n} 个金属度、粗糙度或法线贴图槽存在无效图像、参数或 UV，已排除受影响的表面。", n=len(shading.invalid)))
    if shading.constant:
        warnings.append(tr("{n} 个金属度、粗糙度或法线贴图槽在采样区域中为常量或未生效。", n=len(shading.constant)))
    if morphs or any(n["skinned"] for n in nodes) or doc.gltf.get("animations"):
        warnings.append(tr("仅检查静态网格，未应用骨骼、变形或动画。"))
    if structure["status"] == "single_mesh":
        warnings.append(tr("交付物只有一个网格节点，无法通过节点单独控制部件。"))
    if structure["status"] == "shared_pivots":
        warnings.append(tr("{n} 个网格节点仅有 {distinctPivotCount} 个不同轴心。", n=len(nodes), distinctPivotCount=structure['distinctPivotCount']))
    if structure["status"] == "linked_transforms":
        warnings.append(tr("存在网格父子关系或蒙皮，需在引擎中验证联动。"))
    if structure["missingParts"] or (structure["expectedCount"] or 0) > len(nodes):
        warnings.append(tr("未找到全部预期的独立部件节点。"))
    if not structure["independentPivotCandidates"]:
        recommendations.append(tr("按部件保留命名节点，为活动部件设置独立轴心，导出后逐件验证。"))
    if pct["plain"] > 0:
        warnings.append(tr("{plain}% 表面积仅使用材质基础色，无基础色贴图或顶点色。", plain=pct['plain']))
    if pct["plain"] > 10:
        recommendations.append(tr("检查未被参考视图覆盖的表面，按需补充视图或烘焙贴图。"))
    for item in nodes:
        seams = item["surfaceSeams"]
        normals = seams.get("normalAngleDeg")
        # Keep intentional colour boundaries in the full measurements, but
        # only flag discontinuities within a single base-colour material.
        colors = seams.get("sameMaterialBaseColorStep8bit")
        if normals and normals["sampledEdges"] >= 3 and normals["aboveThresholdLengthPct"] >= 10:
            warnings.append(tr("{name} 的平缓曲面接缝存在法线跳变，建议查看无贴图白模。", name=item['name']))
        if colors and colors["sampledEdges"] >= 3 and colors["aboveThresholdLengthPct"] >= 10:
            warnings.append(tr("{name} 同一材质的平缓曲面接缝存在明显色差，请核对 UV 岛对齐和贴图边缘。", name=item['name']))
    if scores and min(scores.values()) < 90:
        worst = min(scores, key=scores.get)
        titles = {"front": tr("正视"), "right": tr("右视"), "top": tr("俯视"), "left": tr("左视"), "back": tr("后视"), "bottom": tr("仰视")}
        warnings.append(tr("最终 GLB 的{view}轮廓重合度为 {score}%。", view=titles[worst], score=scores[worst]))
        recommendations.append(tr("在相同视角检查几何比例和部件间隙，核对参考相机俯角。"))
    if held_out and held_out["silhouetteIoU"] < 85:
        warnings.append(tr("斜视复核的轮廓偏差较大，请检查细节、缺损和参考相机角度。"))
    color_checks, diag_paths = run_color_audits(
        doc,
        prim_records,
        hard_edges_inside_uv,
        diagnostics_dir=diagnostics_dir,
    )
    if surfaces_only:
        # The workflow measures scale, topology and UVs separately with
        # platform-specific targets. Do not run those checks a second
        # time here under unrelated default settings.
        return {"nodes":nodes,"meshCount":len(nodes),"triangles":total,
                "zeroAreaTexturedUVs":zero_uv,"texturedAreaPct":pct["texture"],
                "surfaceMaterials":shading.summary(total_area,len(materials),surfaces),
                "colorChecks":color_checks,"warnings":warnings}
    from .stage_quality import check_scale_and_pivots, check_topology, check_uvs

    scale_pivots = check_scale_and_pivots(path)
    if not scale_pivots["passed"]:
        for defect in scale_pivots["defects"]:
            warnings.append(tr("尺度与轴心检查未通过：{defect}", defect=defect))
    topology = check_topology(path, require_closed=False)
    tm = topology["metrics"]
    if any(tm.get(k, 0) > 0 for k in ("nonManifoldEdges", "duplicateFaces", "interiorFaces", "degenerateFaces", "inwardFaces", "ngonFaces")):
        for defect in topology["defects"]:
            if not defect.startswith("triangle_budget:"):
                warnings.append(tr("拓扑检查未通过：{defect}", defect=defect))
    uv_quality = check_uvs(path) if textured_prims > 0 else None
    if uv_quality and not uv_quality["passed"]:
        for defect in uv_quality["defects"]:
            warnings.append(tr("UV 质量检查未通过：{defect}", defect=defect))
    return {
        "method": "glb_static_geometry",
        "meshCount": len(nodes),
        "triangles": total,
        "surfaceCount": surfaces,
        "materialCount": len(materials),
        "baseColorImageCount": len(shading.base_images),
        "surfaceMaterials": shading.summary(total_area, len(materials), surfaces),
        "degenerateTriangles": degenerate,
        "zeroAreaTexturedUVs": zero_uv,
        "hardEdgesInsideUVIslands": hard_edges_inside_uv,
        "hasTangents": bool(textured_prims > 0 and tangent_prims == textured_prims),
        "colorChecks": color_checks,
        "scalePivots": scale_pivots,
        "topology": topology,
        "uvQuality": uv_quality,
        "diagnostics": diag_paths,
        "bounds": _bounds(lo, hi),
        "nodes": nodes,
        "structure": structure,
        "surfaceArea": total_area,
        "texturedAreaPct": pct["texture"],
        "plainAreaPct": pct["plain"],
        "mappedTextureAreaPct": round(100 * mapped_area / total_area, 2),
        "uvStretch": {
            "ratioLimit": 4,
            "aboveLimitMappedAreaPct": round(100 * shading.stretched / mapped_area, 2) if mapped_area else None,
        },
        "vertexColorAreaPct": pct["vertex"],
        "perViewIoU": scores,
        "heldOut": held_out,
        "meanSilhouetteIoU": round(sum(scores.values()) / len(scores), 2) if scores else None,
        "warnings": warnings,
        "recommendations": recommendations,
    }


class SurfaceAudit(NamedTuple):
    digest: str
    report: dict


def inspect_surfaces(path):
    """Scope shared texture and seam evidence to one immutable delivery file."""
    from .store import file_digest
    path=Path(path)
    digest=file_digest(path)
    with np.errstate(over="raise",divide="raise",invalid="raise"):
        report=_audit(path,{},None,"y_horiz",(False,False),None,False,surfaces_only=True)
    if file_digest(path)!=digest:
        raise RuntimeError("delivery file changed during surface inspection")
    return SurfaceAudit(digest,report)


def audit_master_geometry(path: Path) -> dict:
    """Geometry checks for a verified internal master or its repair candidate."""
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _audit(path, {}, None, "y_horiz", (False, False), None, False, authoring_geometry=True)
    except _INPUT_ERRORS as exc:
        raise Problem(422, tr("无法验收 GLB：{exc}", exc=exc)) from exc


def longest_side(glb_path: str | Path) -> float:
    """How long the model is in metres along the longest side of its box, as it stands in its scene."""
    try:
        doc = _load_glb(Path(glb_path))
        corners = []
        for _, node, world, _ in _instances(doc.gltf):
            for prim in _get(doc.gltf["meshes"], node["mesh"])["primitives"]:
                if prim.get("mode", 4) in (4, 5, 6):
                    points, faces = _geometry(doc, prim, world)
                    used = points[np.unique(faces)]
                    corners += [used.min(0), used.max(0)]
        if not corners:
            raise ValueError(tr("场景没有非退化的三角面"))
        return float(np.ptp(corners, axis=0).max())
    except _INPUT_ERRORS as exc:
        raise Problem(422, tr("无法验收 GLB：{exc}", exc=exc)) from exc


def audit_delivery(
    glb_path: str | Path,
    *,
    masks=None,
    expected_parts=None,
    iso_mask=None,
    top_orientation="y_horiz",
    flip_top=(False, False),
    directional_bounds=False,
    diagnostics_dir: str | Path | None = None,
    any_heading: bool = False,
) -> dict[str, Any]:
    """Audit world-space triangle instances of the exported GLB's active scene.

    Masks can be binary arrays or (RGB, mask) pairs. Measurements use fixed
    axes and centered, aspect-preserving silhouettes. They measure geometry
    only, including faces behind alpha masks. Ratios are percentages.
    Surface material coverage counts the UV-valid area of primitives whose
    sampled maps vary after applying factors. Projection and inference labels
    describe exporter provenance, not a verified match to source photographs.
    `any_heading` accepts a side view drawn from either side and a top view turned by quarter turns: image models
    draw the four views with the front pointing anywhere.
    """
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _audit(
                Path(glb_path),
                masks if masks is not None else {},
                expected_parts,
                top_orientation,
                flip_top,
                iso_mask,
                directional_bounds,
                diagnostics_dir=diagnostics_dir,
                any_heading=any_heading,
            )
    except _INPUT_ERRORS as exc:
        raise Problem(422, tr("无法验收 GLB：{exc}", exc=exc)) from exc
