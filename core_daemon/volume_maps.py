"""Carry measured optical thickness into the assembled game mesh.

KHR_materials_volume stores the thickness in mesh units, in the green
channel. The assembly exporter applies scale to the positions before writing
the mesh. A translated or mirrored copy can share its lookup. A stretched
copy needs the local distance between its normal planes, not its longest
dimension multiplied into all of the faces.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import finish_layers, solid_bake


@dataclass(frozen=True)
class Page:
    png: bytes
    metres: float


def _green_png(values):
    data = np.zeros((*values.shape, 3), np.uint8)
    data[..., 1] = values
    ok, buf = cv2.imencode(".png", data, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("unable to encode thickness map")
    return buf.tobytes()


def _planes(shells, uv, side, check):
    """One triangle ID per atlas pixel with the same nearest edge padding as the bake."""
    triangles = np.concatenate([
        s.points[s.faces][:, solid_bake.CORNERS].reshape(-1, 3, 3) for s in shells
    ])
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-18)
    if len(triangles) != len(uv):
        raise ValueError("thickness field and UV atlas disagree")
    labels = np.empty(side * side, np.int32)
    for indexes, hit in solid_bake.raster_hits(uv, side):
        check()
        labels[indexes] = hit["primID"]
    labels = labels.reshape(side, side)
    empty = labels < 0
    if empty.all():
        raise ValueError("no surface in thickness atlas")
    if empty.any():
        _, nearest = cv2.distanceTransformWithLabels(
            empty.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        labels[empty] = labels[~empty][nearest[empty] - 1]
    return normals, labels


def _stretch(values, planes, ratio, check):
    # A local plane n.p = h has equation (n/S).p' = h after scaling.
    # Its perpendicular distance from a parallel plane scales by 1/|n/S|.
    # This local estimate uses the low surface direction. The distance
    # itself was measured by an inward ray against the high surface.
    normals, labels = planes
    gain = (1 / np.linalg.norm(normals / ratio, axis=1)).astype(np.float32)
    out = np.empty_like(values)
    for start in range(0, len(values), 256):
        check()
        rows = slice(start, start + 256)
        out[rows] = np.minimum(255, values[rows] * gain[labels[rows]] + 0.5).astype(np.uint8)
    return out


def baked(recipe, copies, shells, uv, record, check):
    """Return per-placement bindings for the checked, immutable atlas."""
    palette = recipe["palette"]
    if not any(finish_layers.volume(palette[k]) for k in {f for s in shells for f in s.finishes}):
        return {}
    scale = record["bakeQuality"]["thicknessScaleM"]
    side = record["resolution"]
    with Image.open(Path(record["maps"]["thickness"])) as im:
        if im.mode != "L" or im.size != (side, side) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("invalid thickness map or physical scale")
        values = np.asarray(im)
    planes = None
    images = {}
    pages = {}
    for p in copies:
        check()
        factor = np.asarray(p["sizeYUp"], float) / recipe["size"]
        if not np.isfinite(factor).all() or min(factor) <= 0:
            raise ValueError("invalid volume placement size")
        length = float(factor.max())
        ratio = factor / length
        key = tuple(ratio.round(7))
        if key not in images:
            pixels = values
            if not np.allclose(ratio, 1, rtol=1e-7, atol=0):
                if planes is None:
                    planes = _planes(shells, uv, side, check)
                pixels = _stretch(values, planes, ratio, check)
            images[key] = _green_png(pixels)
        pages[p["id"]] = Page(images[key], scale * length)
    return pages


def _append_texture(doc, png, *, mipmaps=True):
    from .motion_edit import _ensure_bin_buffer

    _ensure_bin_buffer(doc)
    gltf = doc.gltf
    binary = doc.bin_data
    binary.extend(b"\x00" * (-len(binary) % 4))
    offset = len(binary)
    binary.extend(png)
    gltf["buffers"][0]["byteLength"] = len(binary)
    views = gltf.setdefault("bufferViews", [])
    images = gltf.setdefault("images", [])
    textures = gltf.setdefault("textures", [])
    views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(png)})
    images.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
    samplers = gltf.setdefault("samplers", [])
    clamp = {"wrapS": 33071, "wrapT": 33071, "minFilter": 9987 if mipmaps else 9729, "magFilter": 9729}
    if clamp not in samplers:
        samplers.append(clamp)
    textures.append({"sampler": samplers.index(clamp), "source": len(images) - 1})
    return len(textures) - 1


def bind(doc, pages, check):
    """Specialize only the optical material when copies need other scales."""
    if not pages:
        return
    gltf = doc.gltf
    materials = gltf["materials"]
    images, variants = {}, {}
    observed = set()
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        name = node["name"]
        page = pages.get(name)
        for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
            key = primitive["material"]
            mat = materials[key]
            if "KHR_materials_volume" not in mat.get("extensions", {}):
                continue
            if page is None or "TEXCOORD_1" not in primitive["attributes"]:
                raise ValueError(f"missing thickness projection for {name}")
            observed.add(name)
            if page.png not in images:
                check()
                images[page.png] = _append_texture(doc, page.png)
            index = images[page.png]
            options = variants.setdefault(key, {})
            stamp = (index, page.metres)
            if stamp not in options:
                if options:
                    # A node has unique geometry but shares all unmodified
                    # texture resources and base finishes with its siblings.
                    extra = deepcopy(mat)
                    options[stamp] = len(materials)
                    materials.append(extra)
                else:
                    options[stamp] = key
                volume = materials[options[stamp]]["extensions"]["KHR_materials_volume"]
                volume.update(thicknessTexture={"index": index, "texCoord": 1}, thicknessFactor=page.metres)
            primitive["material"] = options[stamp]
    if observed != pages.keys():
        raise ValueError("unbound volume thickness page")


def _corner_lengths(points, faces, measured, check):
    """Cast into each connected solid, including its opaque closing faces.

    Use face normals and inset samples. At a bevel a smoothed shading
    normal can point into unrelated geometry. Neighbouring bodies and
    internal decorations are never used as the back of this shell.
    """
    owners, _ = finish_layers._body_ranges(points, faces)
    root = owners[faces[:, 0]]
    order = np.argsort(root, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(root[order])) + 1)
    lengths = np.zeros(len(points), np.float64)
    hits = np.zeros(len(points), np.int32)
    for group in groups:
        active = group[measured[group]]
        if not len(active):
            continue
        check()
        body = points[faces[group]]
        # A local frame avoids losing thin-wall precision far from the origin.
        origin = body[0, 0]
        size = float(np.linalg.norm(np.ptp(body.reshape(-1, 3), axis=0)))
        if not np.isfinite(size) or size <= 0:
            raise ValueError("invalid volume extent")
        scene = solid_bake._Scene((body - origin) / size)
        ids = faces[active]
        triangles = (points[ids] - origin) / size
        a, b, c = triangles.transpose(1, 0, 2)
        inward = np.cross(c - a, b - a)
        inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-18)
        # Stay just inside the triangle, then step off its surface.
        rays = np.repeat(inward, 3, axis=0)
        samples = (0.9 * triangles + 0.1 * triangles.mean(1, keepdims=True)).reshape(-1, 3)
        depth = scene.distances(samples + rays * 2e-6, rays, 1.01)
        valid = (depth > 0) & (depth < 1.01)
        if not valid.any():
            raise ValueError("no inward optical path on distant solid")
        # At a numerically grazing corner use the measured median of its
        # own connected solid. Never borrow another instance's distance.
        if not valid.all():
            depth[~valid] = np.median(depth[valid])
        np.add.at(lengths, ids.ravel(), (depth + 2e-6) * size)
        np.add.at(hits, ids.ravel(), 1)
    return lengths / np.maximum(hits, 1)


def distant(doc, check):
    """Encode the simplified mesh's corner field in one linear glTF lookup.

    Neither UV0 (tile detail) nor the near mesh's unrelated UV atlas can
    address distant thickness. The second coordinate set interpolates the
    measured distance. Sampling between texel centres with linear filtering
    recovers that length without allocating an atlas for each placement.
    """
    from .delivery_audit import _geometry
    from .motion_edit import _append_float32_accessor

    materials = doc.gltf["materials"]
    media = {i for i, m in enumerate(materials) if "KHR_materials_volume" in m.get("extensions", {})}
    fields = {}
    for mesh in doc.gltf["meshes"]:
        primitives = mesh["primitives"]
        if not any(p["material"] in media for p in primitives):
            continue
        vertices, topology, selected, bindings = [], [], [], []
        offset = 0
        for p in primitives:
            key, attrs = p["material"], p["attributes"]
            points, faces = _geometry(doc, p, np.eye(4))
            if key in media:
                if "TEXCOORD_1" in attrs:
                    raise ValueError("distant thickness would overwrite an atlas")
                bindings.append((key, attrs, slice(offset, offset + len(points))))
            vertices.append(points)
            topology.append(faces + offset)
            selected.append(np.full(len(faces), key in media, bool))
            offset += len(points)
        length = _corner_lengths(np.vstack(vertices), np.vstack(topology), np.concatenate(selected), check)
        for key, attrs, span in bindings:
            fields.setdefault(key, []).append((attrs, length[span]))
    if not fields:
        return
    lookup = _append_texture(doc, _green_png(np.arange(256, dtype=np.uint8)[None, :]), mipmaps=False)
    for key, entries in fields.items():
        scale = max(float(value.max()) for _, value in entries)
        if not 0 < scale < np.inf:
            raise ValueError("invalid distant optical scale")
        vol = materials[key]["extensions"]["KHR_materials_volume"]
        vol.update(thicknessTexture={"index": lookup, "texCoord": 1}, thicknessFactor=scale)
        for attrs, value in entries:
            uv = np.column_stack(((0.5 + 255 * value / scale) / 256, np.full(len(value), 0.5)))
            attrs["TEXCOORD_1"] = _append_float32_accessor(doc, uv.astype(np.float32), "VEC2")
