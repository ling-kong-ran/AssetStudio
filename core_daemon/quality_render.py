"""Static GLB diagnostic passes: base colour, depth, and untextured normals."""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from .delivery_audit import _geometry, _instances, _mapping
from .draft_views import _SIZE, Pictures, _colors, _pixels, _Primitive
from .motion_edit import _load_glb, _read_accessor

SIZE = 320
PAD = 16
assert SIZE <= _SIZE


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


class PartSource(NamedTuple):
    node_index: int
    mesh_index: int
    primitive_index: int


def load_scene(path, *, owners=None, geometry_only=False, texture_side=None, materials=None, sources=None,
               source_nodes=None):
    """Use the same instances and topology as the delivery audit. Optional sources identify each rendered primitive."""
    doc = _load_glb(path)
    g = doc.gltf
    images, textured = Pictures(doc, texture_side), []
    scene = []
    shading_slots = set()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    total_area = material_area = 0.0
    for node_index, node, world, _ in _instances(g):
        for primitive_index, raw in enumerate(g["meshes"][node["mesh"]]["primitives"]):
            if raw.get("mode", 4) not in (4, 5, 6):
                continue
            points, faces = _geometry(doc, raw, world)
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
            color = uv = normals = None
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
                images.add(source)
                textured.append((len(scene), source))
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
                None,
                sampler,
                mat.get("alphaMode", "OPAQUE"),
                mat.get("alphaCutoff", 0.5),
            )
            scene.append((prim, normals))
            if sources is not None:
                sources.append(PartSource(node_index, node["mesh"], primitive_index))
            if source_nodes is not None:
                source_nodes.append(node)
            if materials is not None:
                materials.append((raw.get("material"), mat))
            if owners is not None:
                owners.append(node.get("name") or g["meshes"][node["mesh"]].get("name"))
    if not scene or not np.isfinite(total_area) or total_area <= 0:
        raise ValueError("缺少可渲染的三角面")
    for index, source in textured:
        scene[index][0].image = images[source]
    return scene, low, high, material_area / total_area, len(shading_slots)


def posed(scene, sources, part_slices, points):
    """The materials of load_scene on one frame from bounds.Model.placed. Match by instance and primitive."""
    out = []
    for (prim, smooth), source in zip(scene, sources, strict=True):
        moved = points[part_slices[source.node_index, source.primitive_index]]
        if moved.shape != prim.points.shape or not np.isfinite(moved).all():
            raise ValueError(f"Invalid posed vertices for {source}")
        normals = None
        if smooth is not None:
            # Area-weighted normals after morphing and skinning. UV seams remain split.
            a, b, c = moved[prim.indices].transpose(1, 0, 2)
            faces = np.cross(b - a, c - a)
            normals = np.zeros_like(moved, dtype=float)
            for column in prim.indices.T:
                np.add.at(normals, column, faces)
            normals = _unit(normals)
        out.append((replace(prim, points=moved), normals))
    return out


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


def project(points, center, axes, sign, scale, size):
    """Orthographic pixel centres and camera coordinates for surfaces and diagnostic overlays."""
    coords = (points - center)[:, axes] * sign * scale
    return coords[:, :2] + (size - 1) / 2, coords


def _framing(low, high, view, top_orientation, flip_top, size, world_span, projection):
    if not 64 <= size <= _SIZE:
        raise ValueError("预览尺寸超出缓冲区范围")
    axes, sign = _camera(view, top_orientation, flip_top)
    span = max((high - low)[axes[:2]])
    if span <= 0:
        raise ValueError("空投影视角")
    if world_span is not None:
        if not np.isfinite(world_span) or world_span <= 0 or (world_span < span and not np.isclose(world_span, span, atol=0)):
            raise ValueError("world_span must contain the entire projected model")
        span = world_span
    scale = size * (1 - 2 * PAD / SIZE) / span
    center = (low + high) / 2
    if projection is not None:
        # The image origin is the top left. Camera up points against the raster's second axis.
        basis = np.eye(3)[:, axes] * sign
        projection.update(center=center.tolist(), eye=basis[:, 2].tolist(), up=(-basis[:, 1]).tolist(),
                          span=float(size / scale), depth=float((high - low)[axes[2]]))
    return center, axes, sign, scale


def render(scene, low, high, view, top_orientation, flip_top, *, size=SIZE, check_overlap=False, owner_ids=None, world_span=None,
           projection=None):
    center, axes, sign, scale = _framing(low, high, view, top_orientation, flip_top, size, world_span, projection)
    depth = np.full(size**2, -np.inf)
    conflict_depth = np.full(size**2, -np.inf) if check_overlap else None
    tolerance = size * 1e-6
    colors = np.zeros((size**2, 4), dtype=np.uint8)
    normals = np.zeros((size**2, 3), dtype=np.float32)
    owners = np.zeros(size**2, dtype=np.int32) if owner_ids is not None else None
    for index, (prim, vertex_normals) in enumerate(scene):
        screen, coords = project(prim.points, center, axes, sign, scale, size)
        for pixels, tri, weights in _pixels(screen, prim.indices, width=size, height=size):
            z = np.einsum("ij,ij->i", weights, coords[:, 2][tri])
            rgba = None
            if prim.alpha_mode != "OPAQUE":
                rgba = _colors(prim, tri, weights)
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
                    incoming = _colors(prim, tri[tie], weights[tie])
                    delta = np.abs(prior[:, :3].astype(np.int16) - incoming[:, :3])
                    hits = tie[(prior[:, 3] == 255) & (delta.max(axis=1) >= 24)]
                    np.maximum.at(conflict_depth, pixels[hits], z[hits])
            np.maximum.at(depth, pixels, z)
            take = z == depth[pixels]
            at, tri, weights = pixels[take], tri[take], weights[take]
            if owners is not None:
                owners[at] = owner_ids[index]
            colors[at] = _colors(prim, tri, weights) if rgba is None else rgba[take]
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


def orbit_axes(azimuth, elevation):
    """Camera right, up and toward-eye directions as columns. Both angles are in degrees."""
    a, e = np.radians([azimuth, elevation])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    eye = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    return np.column_stack([right, np.cross(eye, right), eye])


def _orbit(scene, azimuth, elevation, *, keep_geometry):
    camera = orbit_axes(azimuth, elevation)
    rotated = []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for prim, normals in scene:
        points = prim.points @ camera
        used = points[np.unique(prim.indices)]
        low, high = np.minimum(low, used.min(0)), np.maximum(high, used.max(0))
        if keep_geometry:
            rotated.append((replace(prim, points=points), normals @ camera if normals is not None else None))
    return camera, rotated, low, high


def _world_camera(camera, projection):
    for key in ("center", "eye", "up"):
        projection[key] = (camera @ projection[key]).tolist()


def orbit_projection(scene, azimuth, elevation, *, size, world_span=None):
    """Use orbit_frame's exact visible vertex bounds for a viewer pass without rasterizing a discarded CPU frame."""
    camera, _, low, high = _orbit(scene, azimuth, elevation, keep_geometry=False)
    projection = {}
    _framing(low, high, "front", "y_horiz", (False, False), size, world_span, projection)
    _world_camera(camera, projection)
    return projection


def orbit_frame(scene, azimuth, elevation, *, size=576, check_overlap=False, world_span=None, projection=None,
                owner_ids=None):
    """Render the exported mesh from a novel camera. This is inspection only."""
    camera, rotated, low, high = _orbit(scene, azimuth, elevation, keep_geometry=True)
    frame = render(rotated, low, high, "front", "y_horiz", (False, False), size=size, check_overlap=check_overlap,
                   world_span=world_span, projection=projection, owner_ids=owner_ids)
    if projection is not None:
        _world_camera(camera, projection)
    return frame


_ORBITS = (("threeQuarter", 46, 28), ("reverse", -134, 20), ("underside", 114, -32))


def both_sides(path):
    """The model in its colours, PNG data by "front" and "behind": for a question about a model of which nothing was drawn yet.
    ValueError when it has no surface."""
    from PIL import Image

    scene, shown = load_scene(path)[0], {}
    for name, (_, azimuth, elevation) in zip(("front", "behind"), _ORBITS):
        frame = Image.fromarray(orbit_frame(scene, azimuth, elevation).rgba)
        ground = Image.new("RGBA", frame.size, (235, 235, 235, 255))
        ground.alpha_composite(frame)
        data = io.BytesIO()
        ground.convert("RGB").save(data, format="PNG")
        shown[name] = data.getvalue()
    return shown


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
