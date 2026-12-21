"""Static GLB diagnostic passes: base colour, depth, and untextured normals."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .delivery_audit import _geometry, _instances, _mapping
from .draft_views import _SIZE, _colors, _pixels, _Primitive, _texture
from .motion_edit import _load_glb, _read_accessor

SIZE = 320
PAD = 16
# _pixels returns flat indices in the draft renderer's larger framebuffer.
assert SIZE <= _SIZE
_MAX_TRIANGLES = 200_000
_MAX_RASTER_SAMPLES = 16_000_000


def _unit(a):
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(length > 0, length, 1)


def _camera(view, top_orientation, flip_top):
    u, su, v, sv, d, sd = {
        "front": (0, 1, 1, -1, 2, 1),
        "back": (0, -1, 1, -1, 2, -1),
        "right": (2, -1, 1, -1, 0, 1),
        "left": (2, 1, 1, -1, 0, -1),
        "top": (2, -1, 0, 1, 1, 1) if top_orientation == "y_horiz" else (0, 1, 2, 1, 1, 1),
        "bottom": (2, -1, 0, -1, 1, -1) if top_orientation == "y_horiz" else (0, 1, 2, -1, 1, -1),
    }[view]
    if view in ("top", "bottom"):
        su *= -1 if flip_top[0] else 1
        sv *= -1 if flip_top[1] else 1
    return [u, v, d], np.array([su, sv, sd])


def load_scene(path, *, owners=None, authoring=False, geometry_only=False, texture_side=None, materials=None):
    """Use the same selected instances and topology as the delivery audit."""
    doc = _load_glb(path)
    g = doc.gltf
    images = {}
    scene = []
    shading_slots = set()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    total_area = material_area = 0.0
    triangles = vertex_count = 0
    # The authoring path is reserved for internally constructed meshes. The
    # public rasterizer and imported files retain their separate sampling cap.
    limits = (2_000_000, 6_000_000, 8192) if authoring else (_MAX_TRIANGLES, 1_000_000, 2048)
    for _, node, world, _ in _instances(g):
        for raw in g["meshes"][node["mesh"]]["primitives"]:
            if raw.get("mode", 4) not in (4, 5, 6):
                continue
            points, faces = _geometry(doc, raw, world)
            triangles += len(faces)
            vertex_count += len(points)
            if triangles > limits[0] or vertex_count > limits[1] or len(scene) >= limits[2]:
                raise ValueError("静态渲染超过网格采样上限")
            a, b, c = points[faces].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
            faces = faces[area > 0]
            if not len(faces):
                continue
            used = points[np.unique(faces)]
            low, high = np.minimum(low, used.min(0)), np.maximum(high, used.max(0))
            attr = raw["attributes"]
            mat = g["materials"][raw["material"]] if "material" in raw else {}
            pbr = mat.get("pbrMetallicRoughness", {})
            for owner, key in ((pbr, "metallicRoughnessTexture"), (mat, "normalTexture")):
                if key in owner:
                    shading_slots.add((raw["material"], key))
            factor = np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1]), dtype=np.float32)
            authored = (
                "KHR_materials_unlit" in mat.get("extensions", {})
                or "metallicRoughnessTexture" in pbr
                or any(k in pbr for k in ("metallicFactor", "roughnessFactor"))
            )
            values = [*factor, pbr.get("metallicFactor", 1), pbr.get("roughnessFactor", 1)]
            if authored and all(0 <= x <= 1 for x in values):
                material_area += float(area.sum())
            total_area += float(area.sum())
            color = uv = image = normals = None
            sampler = {}
            if not geometry_only and "COLOR_0" in attr:
                color = _read_accessor(doc, attr["COLOR_0"]).astype(np.float32)
            if not geometry_only and "NORMAL" in attr:
                normals = _unit(_read_accessor(doc, attr["NORMAL"], "VEC3") @ np.linalg.pinv(world[:3, :3]))
            if not geometry_only and "baseColorTexture" in pbr:
                info = pbr["baseColorTexture"]
                tex = g["textures"][info["index"]]
                source = tex.get("source")
                if source is None:
                    ext = tex["extensions"]
                    source = (ext.get("EXT_texture_webp") or ext["EXT_texture_avif"])["source"]
                if source not in images:
                    images[source] = _texture(doc, source, max_side=texture_side)
                    if sum(i.nbytes for i in images.values()) > 256 * 1024**2:
                        raise ValueError("静态渲染超过贴图采样上限")
                image = images[source]
                sampler = g["samplers"][tex["sampler"]] if "sampler" in tex else {}
                uv, _, scale, offset, rotation = _mapping(doc, raw, len(points), faces, info, {})
                c, s = np.cos(rotation), np.sin(rotation)
                uv = (uv * scale) @ [[c, s], [-s, c]] + offset
            prim = _Primitive(
                points,
                faces,
                factor,
                color,
                uv,
                image,
                sampler,
                mat.get("alphaMode", "OPAQUE"),
                mat.get("alphaCutoff", 0.5),
                False,
            )
            scene.append((prim, normals))
            if materials is not None:
                materials.append((raw.get("material"), mat))
            if owners is not None:
                owners.append(node.get("name") or g["meshes"][node["mesh"]].get("name"))
    if not scene or not np.isfinite(total_area) or total_area <= 0:
        raise ValueError("缺少可渲染的三角面")
    return scene, low, high, material_area / total_area, len(shading_slots)


@dataclass
class Frame:
    rgba: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    overlap: np.ndarray | None = None
    owners: np.ndarray | None = None

    def depth_conflict(self):
        """Summarize only visible patches. Ignore thin touching edges."""
        mask = self.overlap
        if mask is None:
            return None
        squares = mask[1:, 1:] & mask[:-1, 1:] & mask[1:, :-1] & mask[:-1, :-1]
        if squares.sum() < max(8, int(mask.size * .00005)):
            return None
        y, x = np.nonzero(squares)
        return {
            "pixels": int(mask.sum()),
            "resolution": int(mask.shape[0]),
            "bboxPx": [int(x.min()), int(y.min()), int(x.max()) + 2, int(y.max()) + 2],
        }

    def clay(self):
        # Directional key and ambient fill, independent of any captured lighting.
        diffuse = np.maximum(0, self.normal @ _unit(np.array([-0.36, -0.54, 0.76])))
        grey = np.uint8(80 + 160 * diffuse.clip(0, 1))
        grey[self.rgba[..., 3] == 0] = 0
        return np.dstack([grey, grey, grey, self.rgba[..., 3]])


def render(scene, low, high, view, top_orientation, flip_top, *, size=SIZE, check_overlap=False, owner_ids=None):
    if not 64 <= size <= _SIZE:
        raise ValueError("预览尺寸超出缓冲区范围")
    axes, sign = _camera(view, top_orientation, flip_top)
    span = max((high - low)[axes[:2]])
    if span <= 0:
        raise ValueError("空投影视角")
    scale = size * (1 - 2 * PAD / SIZE) / span
    center = (low + high) / 2
    depth = np.full(size**2, -np.inf)
    conflict_depth = np.full(size**2, -np.inf) if check_overlap else None
    tolerance = size * 1e-6
    colors = np.zeros((size**2, 4), dtype=np.uint8)
    normals = np.zeros((size**2, 3), dtype=np.float32)
    owners = np.zeros(size**2, dtype=np.int32) if owner_ids is not None else None
    work = 0
    for index, (prim, vertex_normals) in enumerate(scene):
        coords = (prim.points - center)[:, axes] * sign * scale
        screen = coords[:, :2] + (size - 1) / 2
        work += np.prod(np.ptp(screen[prim.indices], axis=1) + 1, axis=1).sum()
        if work > _MAX_RASTER_SAMPLES:
            raise ValueError("静态渲染超出三角面覆盖上限")
        for pixels, tri, weights in _pixels(screen, prim.indices):
            pixels = (pixels // _SIZE) * size + pixels % _SIZE
            z = np.einsum("ij,ij->i", weights, coords[:, 2][tri])
            rgba = None
            if prim.alpha_mode != "OPAQUE":
                rgba = _colors(prim, tri, weights, axes[2])
                visible = rgba[:, 3] > 0
                pixels, z, tri, weights, rgba = (x[visible] for x in (pixels, z, tri, weights, rgba))
            elif check_overlap:
                # Compare against the previous front layer before updating the
                # depth buffer. Shared edges are not overlapping interiors.
                tie = np.flatnonzero(np.abs(depth[pixels] - z) <= tolerance)
                if tie.size:
                    tie = tie[weights[tie].min(axis=1) > 1e-5]
                if tie.size:
                    prior = colors[pixels[tie]]
                    incoming = _colors(prim, tri[tie], weights[tie], axes[2])
                    delta = np.abs(prior[:, :3].astype(np.int16) - incoming[:, :3])
                    hits = tie[(prior[:, 3] == 255) & (delta.max(axis=1) >= 24)]
                    np.maximum.at(conflict_depth, pixels[hits], z[hits])
            np.maximum.at(depth, pixels, z)
            take = z == depth[pixels]
            at, tri, weights = pixels[take], tri[take], weights[take]
            if owners is not None:
                owners[at] = owner_ids[index]
            colors[at] = _colors(prim, tri, weights, axes[2]) if rgba is None else rgba[take]
            if vertex_normals is None:
                a, b, c = coords[tri].transpose(1, 0, 2)
                n = np.cross(b - a, c - a)
            else:
                n = np.einsum("ij,ijk->ik", weights, vertex_normals[tri])[:, axes] * sign
            normals[at] = _unit(n) * np.where(n[:, 2:] < 0, -1, 1)
    overlap = None
    if check_overlap:
        # Discard interior conflicts covered by geometry drawn later.
        overlap = (np.isfinite(conflict_depth) & (conflict_depth >= depth - tolerance)).reshape(size, size)
    depth[~np.isfinite(depth)] = 0
    return Frame(colors.reshape(size, size, 4), depth.reshape(size, size), normals.reshape(size, size, 3), overlap,
                 None if owners is None else owners.reshape(size, size))


def _inspection_size(rotated, low, high, requested):
    """Largest square diagnostic view within the existing raster work limit."""
    span = max((high - low)[:2])
    if span <= 0 or not 64 <= requested <= _SIZE:
        return requested  # render() owns validation
    scale = (1 - 2 * PAD / SIZE) / span
    # Each projected triangle costs (width * size + 1) * (height * size + 1).
    area = perimeter = 0.0
    count = 0
    for prim, _ in rotated:
        extents = np.ptp(prim.points[prim.indices, :2], axis=1) * scale
        area += float((extents[:, 0] * extents[:, 1]).sum())
        perimeter += float(extents.sum())
        count += len(extents)
    def fits(size):
        return (area * size + perimeter) * size + count < _MAX_RASTER_SAMPLES - 1e-5
    if fits(requested):
        return requested
    lo, hi = 64, requested
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def orbit_frame(scene, azimuth, elevation, *, size=576, check_overlap=False, fit_budget=False):
    """Render the exported mesh from a novel camera. This is inspection only."""
    a, e = np.radians([azimuth, elevation])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    eye = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    camera = np.column_stack([right, np.cross(eye, right), eye])
    rotated = []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for prim, normals in scene:
        points = prim.points @ camera
        used = points[np.unique(prim.indices)]
        low, high = np.minimum(low, used.min(0)), np.maximum(high, used.max(0))
        rotated.append((replace(prim, points=points), normals @ camera if normals is not None else None))
    if fit_budget:
        size = _inspection_size(rotated, low, high, size)
    return render(rotated, low, high, "front", "y_horiz", (False, False), size=size, check_overlap=check_overlap)


_ORBITS = (("threeQuarter", 46, 28), ("reverse", -134, 20), ("underside", 114, -32))


def simplified_depth_conflicts(path):
    """Check reduced LODs where simplification can collapse separate surfaces."""
    scene = load_scene(path)[0]
    findings = {}
    for name, a, e in _ORBITS:
        hit = orbit_frame(scene, a, e, size=512, check_overlap=True).depth_conflict()
        if hit:
            findings[name] = hit
    return findings


def assembly_views(path, directory, *, conflicts=None):
    """Separate from measured projections so no invented camera enters scoring."""
    from PIL import Image

    scene = load_scene(path)[0]
    directory.mkdir(exist_ok=True)
    result = {}
    for name, a, e in _ORBITS:
        frame = orbit_frame(scene, a, e, check_overlap=conflicts is not None)
        if conflicts is not None and (hit := frame.depth_conflict()):
            conflicts[name] = hit
        files = {}
        for mode, pixels in (("color", frame.rgba), ("clay", frame.clay())):
            dest = directory / f"{name}-{mode}.png"
            Image.fromarray(pixels).save(dest)
            files[mode] = dest.relative_to(directory.parent).as_posix()
        result[name] = files
    return result
