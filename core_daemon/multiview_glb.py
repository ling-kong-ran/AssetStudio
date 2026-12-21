"""Local orthographic texture projection for Z-up Surface Nets meshes."""
from __future__ import annotations

from hashlib import sha256
import json
import struct

import numpy as np

from .i18n import tr
from .surface_materials import surface_material
from .voxel_carving import CANONICAL_VIEWS


# Camera axis, sign, and signed (one-based) source axes for image right/down.
# Most face-on view wins. This order also resolves exact ties deterministically.
_VIEWS = {
    "front": (1, -1, 1, -3), "right": (0, 1, 2, -3),
    "back": (1, 1, -1, -3), "left": (0, -1, -2, -3),
    "top": (2, 1, 1, -2), "bottom": (2, -1, 1, 2),
}


def _triangles(mesh):
    vertices = np.asarray(mesh["_verts"], dtype=np.float64)
    quads = np.asarray(mesh["_quads"], dtype=np.int32)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or quads.ndim != 2 or quads.shape[1] != 4 or not len(quads)
            or quads.min() < 0 or quads.max() >= len(vertices)):
        raise ValueError("Invalid Surface Nets vertices or quad indices")
    # Prefer the diagonal whose smaller triangle has more signed area in
    # the quad plane. This also avoids flipping concave quads at sharp bends.
    a, b, c, d = vertices[quads].transpose(1, 0, 2)
    area = np.cross(c-a, d-b)
    half = np.einsum("ij,ij->i", area, area)*.5
    ac = np.einsum("ij,ij->i", area, np.cross(b-a, c-a))
    bd = np.einsum("ij,ij->i", area, np.cross(b-a, d-a))
    rotate = np.abs(ac-half) > np.abs(bd-half)
    q = quads.copy()
    q[rotate] = np.roll(q[rotate], 1, axis=1)
    faces = q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    size = np.linalg.norm(cross, axis=1)
    if (size <= 0).any():
        raise ValueError("Degenerate surface triangle")
    return vertices, faces, cross/size[:, None], size, (a+b+c)/3


def _grid_ranges(counts):
    """Expand ragged spans into (owner, offset within span) arrays."""
    owners = np.repeat(np.arange(len(counts)), counts)
    return owners, np.arange(len(owners)) - (np.cumsum(counts)-counts)[owners]


def _occluded(vertices, faces, centers, normals, axis, candidates):
    """Trace parallel rays from triangle centers. Bin on the two transverse
    axes, then perform exact barycentric depth tests within each occupied bin.
    This works for thin cavities without allocating a full per-view depth map.
    """
    hidden = np.zeros(len(faces), dtype=bool)
    if not len(candidates):
        return hidden
    plane = [(axis+1) % 3, (axis+2) % 3]
    uv = vertices[:, plane]
    depth = vertices[:, axis]
    lo = uv.min(axis=0)
    side = max(1, min(256, int(np.sqrt(len(faces)/6))))
    scale = (side-1e-6) / np.maximum(np.ptp(uv, axis=0), 1e-12)
    xy = ((uv-lo)*scale).astype(np.int32)
    potential = np.flatnonzero(np.abs(normals[:, axis]) > 1e-8)
    boxes = xy[faces[potential]]
    start = boxes.min(axis=1)
    widths = boxes.max(axis=1) - start + 1
    owner, offset = _grid_ranges(widths[:, 0]*widths[:, 1])
    stride = widths[owner, 0]
    keys = (start[owner, 1] + offset//stride)*side + start[owner, 0] + offset % stride
    ordered = potential[owner[np.argsort(keys, kind="stable")]]
    ends = np.cumsum(np.bincount(keys, minlength=side*side))
    starts = np.r_[0, ends[:-1]]
    bins = ((centers[candidates][:, plane]-lo)*scale).astype(np.int32)
    bins = bins[:, 1]*side + bins[:, 0]
    lengths = ends[bins] - starts[bins]
    totals = np.cumsum(lengths)
    eps = max(float(np.ptp(depth)), 1e-6)*1e-7
    # Bound temporary pair arrays even for highly overlapping branches.
    first = 0
    while first < len(bins):
        end = np.searchsorted(totals, totals[first]+200_000, side="right")
        ray, delta = _grid_ranges(lengths[first:end])
        target = candidates[first+ray]
        other = ordered[starts[bins[first+ray]]+delta]
        first = end
        test = target != other
        target = target[test]
        i, j, k = faces[other[test]].T
        x, y = (centers[target][:, plane]-uv[i]).T
        ax, ay = (uv[j]-uv[i]).T
        bx, by = (uv[k]-uv[i]).T
        det = ax*by-ay*bx
        u, v = (x*by-y*bx)/det, (y*ax-x*ay)/det
        inside = (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)
        z = depth[i] + u*(depth[j]-depth[i]) + v*(depth[k]-depth[i])
        nearer = (z-centers[target, axis])*np.sign(normals[target, axis]) > eps
        hidden[target[inside & nearer]] = True
    return hidden


def _project(mesh, vertices, name, mask):
    """Invert voxel_carving's final world normalization and camera transform."""
    params = mesh.get("_projection", {})
    _, _, u, v = _VIEWS[name]
    if name in ("top", "bottom"):
        if mesh.get("topOrientation") == "y_horiz":
            u, v = 2, 1 if name == "top" else -1
        fu, fv = params.get("flip_top", (False, False))
        u, v = -u if fu else u, -v if fv else v
    axes = [abs(u)-1, abs(v)-1]
    signs = np.sign([u, v])
    if name in params.get("scales", {}):
        source = (vertices - [0, 0, params["z_origin"]])/params["scale_world"] + params["origin"]
        x0, x1, y0, y1 = params["bbs"][name]
        return (source[:, axes]*signs*params["scales"][name] + [(x0+x1)*.5, (y0+y1)*.5])
    # Older meshes only have world bounds. Preserve the source mask's offset.
    x, y = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
    xy = vertices[:, axes]*signs
    unit = (xy-xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-12)
    return unit * [x[-1]+1-x[0], y[-1]+1-y[0]] + [x[0], y[0]]


def _texture(rgb, mask, pixels):
    # Keep the mask until material estimation, including padded margins.
    x, y = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
    crop = np.s_[y[0]:y[-1]+1, x[0]:x[-1]+1]
    image, inside = rgb[crop], mask[crop]
    pixels = pixels-[x[0], y[0]]
    border = np.maximum(0, -np.floor(pixels.min(axis=0))).astype(int)
    extra = np.maximum(0, np.ceil(pixels.max(axis=0))-inside.shape[::-1]).astype(int)
    if (border+extra).max() > 8192:
        raise ValueError("View projection exceeds source image bounds")
    if border.any() or extra.any():
        pad = [(border[1], extra[1]), (border[0], extra[0])]
        image = np.pad(image, [*pad, (0, 0)])
        inside = np.pad(inside, pad)
    uv = (pixels+border)/image.shape[1::-1]
    return image, inside, uv


def _select(mesh, views, vertices, faces, normals, centers):
    choice = np.full(len(faces), -1, dtype=np.int8)
    score = np.zeros(len(faces))
    visible = np.zeros(len(faces), dtype=bool)
    facing = np.zeros(len(faces), dtype=bool)
    for axis in range(3):
        cameras = [(i, name, sign) for i, (name, (a, sign, _, _)) in enumerate(_VIEWS.items())
                   if a == axis and name in views]
        if not cameras:
            continue
        test = np.logical_or.reduce([normals[:, axis]*sign > .2 for _, _, sign in cameras])
        facing |= test
        blocked = _occluded(vertices, faces, centers, normals, axis, np.flatnonzero(test))
        visible |= test & ~blocked
        for i, name, sign in cameras:
            alignment = normals[:, axis]*sign
            ids = np.flatnonzero((alignment > .2) & (alignment > score) & ~blocked)
            mask = views[name][1]
            projected = _project(mesh, vertices, name, mask)
            uv = np.floor(projected[faces[ids]].mean(axis=1)).astype(int)
            good = ((uv >= 0) & (uv < mask.shape[::-1])).all(axis=1)
            ids = ids[good]
            x, y = uv[good].T
            ids = ids[mask[y, x]]
            choice[ids], score[ids] = i, alignment[ids]
    reasons = {"noView": int((~facing).sum()), "occluded": int((facing & ~visible).sum()),
               "outsideMask": int((visible & (choice < 0)).sum())}
    return choice, reasons


def _normals(count, indices, vectors):
    total = np.zeros((count, 3), dtype=np.float64)
    for corners in indices.T:
        np.add.at(total, corners, vectors)
    length = np.linalg.norm(total, axis=1)
    return total / np.maximum(length[:, None], 1e-12), length


def _y_up(points):
    return points[:, [0, 2, 1]]*[1, 1, -1]


class _GLB:
    def __init__(self):
        self.data = bytearray()
        self.views, self.accessors, self.primitives = [], [], []
        self.materials, self.images, self.textures = [], [], []
        self._images_by_digest, self._inferred_materials = {}, {}

    def view(self, data, **extra):
        self.views.append({"buffer": 0, "byteOffset": len(self.data), "byteLength": len(data), **extra})
        self.data.extend(data)
        self.data.extend(b"\0" * (-len(self.data) % 4))
        return len(self.views)-1

    def array(self, values, kind, bounds=False):
        indices = kind == "SCALAR"
        dtype = ("<u2" if values.max() < 65535 else "<u4") if indices else "<f4"
        data = np.asarray(values, dtype=dtype)
        acc = {"bufferView": self.view(data.tobytes(), target=34963 if indices else 34962),
               "componentType": {"<u2": 5123, "<u4": 5125, "<f4": 5126}[dtype],
               "type": kind, "count": len(data)}
        if bounds:
            acc.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        self.accessors.append(acc)
        return len(self.accessors)-1

    def _image(self, name, png):
        digest = sha256(png).digest()
        if digest not in self._images_by_digest:
            self._images_by_digest[digest] = len(self.textures)
            self.textures.append({"source": len(self.images), "sampler": 0})
            self.images.append({"name": name, "mimeType": "image/png", "bufferView": self.view(png)})
        return {"index": self._images_by_digest[digest]}

    def material(self, name, *, texture=None, color=None, metallic=None, roughness=None, packed=None, source=None):
        if packed is None and (metallic is None or roughness is None):
            raise ValueError("Both metallic and roughness material parameters are required")
        pbr = {} if packed is not None else {"metallicFactor": float(metallic), "roughnessFactor": float(roughness)}
        if texture is not None:
            pbr["baseColorTexture"] = self._image(name, texture)
        elif color is not None:
            srgb = np.asarray(color)/255
            linear = np.where(srgb <= .04045, srgb/12.92, ((srgb+.055)/1.055)**2.4)
            pbr["baseColorFactor"] = [*linear.tolist(), 1.]
        elif source != "unobserved":
            raise ValueError("Material requires either texture, color, or source='unobserved'")
        if packed is not None:
            # The linear G/B bytes already include the material priors.
            pbr.update(metallicFactor=1, roughnessFactor=1,
                       metallicRoughnessTexture=self._image(name + " roughness-metallic", packed))
        material = {"name": name, "alphaMode": "OPAQUE", "pbrMetallicRoughness": pbr}
        if source is not None:
            material["extras"] = {"surfaceSource": source}
        self.materials.append(material)
        return len(self.materials)-1

    def inferred(self, material):
        """Share maps with a mirrored or occluded surface without claiming camera evidence."""
        original = self.materials[material]
        if original.get("extras", {}).get("surfaceSource") in ("constant", "inferred"):
            return material
        if material not in self._inferred_materials:
            self._inferred_materials[material] = len(self.materials)
            self.materials.append({**original, "name": original["name"] + " (inferred)",
                                   "extras": {**original.get("extras", {}), "surfaceSource": "inferred"}})
        return self._inferred_materials[material]

    def primitive(self, positions, normals, uv, indices, material, *, colors=None):
        attrs = {"POSITION": self.array(_y_up(positions), "VEC3", True),
                 "NORMAL": self.array(_y_up(normals), "VEC3"),
                 "TEXCOORD_0": self.array(uv, "VEC2")}
        if colors is not None:
            attrs["COLOR_0"] = self.array(colors, "VEC3")
        self.primitives.append({"attributes": attrs, "material": material,
                                "indices": self.array(indices.ravel(), "SCALAR")})

    def pack(self, stats, *, components=None):
        doc = {"asset": {"version": "2.0", "generator": "AssetStudio Multiview"},
               "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "Multiview", "mesh": 0}],
               "meshes": [{"primitives": self.primitives}], "materials": self.materials,
               "buffers": [{"byteLength": len(self.data)}], "bufferViews": self.views,
               "accessors": self.accessors, "extras": {"assetStudioMultiview": stats}}
        if components:
            doc["nodes"] = []
            doc["meshes"] = []
            for i, (name, pivot, primitives) in enumerate(components):
                doc["nodes"].append({"name": name, "mesh": i, "translation": _y_up(pivot[None])[0].tolist()})
                doc["meshes"].append({"name": name, "primitives": primitives})
            doc["scenes"][0]["nodes"] = list(range(len(components)))
        if self.textures:
            doc.update(textures=self.textures, images=self.images, samplers=[{"wrapS": 33071, "wrapT": 33071}])
        raw = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 4)
        return (struct.pack("<4sIII4s", b"glTF", 2, 28+len(raw)+len(self.data), len(raw), b"JSON") + raw
                + struct.pack("<I4s", len(self.data), b"BIN\0") + self.data)


def build_textured_glb(mesh: dict, views: dict[str, tuple[np.ndarray, np.ndarray]], *,
                       inferred_views=(), complete=False, metallic: float | None = None,
                       roughness: float | None = None, unobserved_fill=None) -> tuple[bytes, dict]:
    """Project visible camera samples, retaining provenance for synthesized views.

    Optional _parts describe disjoint [start, stop) vertex intervals with a
    name and world-space Z-up pivot. For these meshes, fallbackTriangles counts
    all faces without image textures. inferredColorTriangles measures vertex
    paint within that count, including peerInferredTriangles where applicable.
    """
    if metallic is None or roughness is None:
        raise ValueError("metallic and roughness are required from the caller's material plan")
    if not (0 <= float(metallic) <= 1 and 0 <= float(roughness) <= 1):
        raise ValueError("metallic and roughness must be in [0, 1]")
    fill_rgb: np.ndarray | None = None
    if unobserved_fill is not None:
        fill_rgb = np.asarray(unobserved_fill, dtype=np.float32)
        if fill_rgb.shape != (3,) or not np.isfinite(fill_rgb).all():
            raise ValueError("unobserved_fill must be a 3-element finite RGB sequence")
        fill_rgb = np.clip(fill_rgb, 0.0, 255.0)
    if isinstance(inferred_views, str):
        inferred_views = (inferred_views,)
    inferred: set[str] = set()
    for name in inferred_views:
        key = str(name).strip().lower()
        if key not in CANONICAL_VIEWS:
            raise ValueError(f"Unsupported inferred view name '{name}'; expected one of {list(CANONICAL_VIEWS)}")
        inferred.add(key)
    sources = {}
    for raw_name, pair in views.items():
        name = str(raw_name).strip().lower()
        if name == "iso":  # The isometric reference is not a calibrated camera.
            continue
        if name not in _VIEWS:
            raise ValueError(f"Unsupported view name '{raw_name}'; expected one of {list(CANONICAL_VIEWS)}")
        rgb, mask = np.asarray(pair[0]), np.asarray(pair[1], dtype=bool)
        if rgb.dtype != np.uint8 or mask.ndim != 2 or rgb.shape != (*mask.shape, 3) or not mask.any():
            raise ValueError(f"Invalid RGB or mask for {name}")
        sources[name] = rgb, mask
    if not sources:
        raise ValueError("At least one orthographic RGB view is required")

    vertices, faces, normals, area, centers = _triangles(mesh)
    parts = None
    if "_parts" in mesh:
        from .part_finish import PartCharts

        parts = PartCharts(mesh["_parts"], vertices, faces, centers, area)
    choice, reasons = _select(mesh, sources, vertices, faces, normals, centers)
    directions = np.argmax(np.stack([normals[:, axis]*sign for axis, sign, _, _ in _VIEWS.values()]), axis=0)
    matched = choice >= 0
    smooth, length = _normals(len(vertices), faces, normals)
    # Keep smooth normals across UV seams, but retain sharp turns at ridges.
    sharp = length < .82*np.bincount(faces.ravel(), minlength=len(vertices))
    writer = _GLB()
    vertex_count = 0
    by_view, fallback = {}, {}
    counts = {"projected": 0, "inferred": 0}
    covered = {"projected": 0., "inferred": 0.}
    base_material = None
    for i, name in enumerate(_VIEWS):
        for textured, group in ((True, choice == i), (False, ~matched & (directions == i))):
            if not group.any():
                continue
            ids, indices = np.unique(faces[group].ravel(), return_inverse=True)
            indices = indices.reshape(-1, 3)
            local = smooth[ids].copy()
            if sharp[ids].any():
                flat, _ = _normals(len(ids), indices, normals[group])
                local[sharp[ids]] = flat[sharp[ids]]
            if textured:
                rgb, mask = sources[name]
                pixels = _project(mesh, vertices, name, mask)[ids]
                image, inside, uv = _texture(rgb, mask, pixels)
                material = surface_material(writer, name, image=image, mask=inside,
                                            metallic=metallic, roughness=roughness,
                                            inferred=name in inferred)
                source = writer.materials[material]["extras"]["surfaceSource"]
                if parts and source == "projected":
                    parts.observe(group, pixels, indices, rgb, mask)
                if source == "constant":
                    # A flat generated view is a colour estimate, not a texture.
                    reasons["constant"] = reasons.get("constant", 0) + len(indices)
                    fallback[name] = fallback.get(name, 0) + len(indices)
                else:
                    by_view[name] = len(indices)
                    counts[source] += len(indices)
                    covered[source] += float(area[group].sum())
            elif parts:
                # Resolve paint after collecting evidence from every real view.
                material = None
                fallback[name] = fallback.get(name, 0) + len(indices)
                uv = _project({}, vertices, name, np.ones((1, 1), dtype=bool))[ids]
            else:
                if base_material is None:
                    if fill_rgb is not None:
                        if complete:
                            medians = [np.median(rgb[mask], axis=0) for rgb, mask in sources.values()]
                            nearest = int(np.argmin(np.linalg.norm(medians - fill_rgb, axis=1)))
                            base_material = surface_material(
                                writer, "Unobserved", color=fill_rgb,
                                donor=list(sources.values())[nearest],
                                metallic=metallic, roughness=roughness,
                            )
                        else:
                            base_material = writer.material(
                                "Unobserved", color=fill_rgb,
                                metallic=metallic, roughness=roughness, source="constant",
                            )
                    else:
                        base_material = writer.material(
                            "Unobserved", metallic=metallic, roughness=roughness, source="unobserved",
                        )
                material = base_material
                if writer.materials[material]["extras"]["surfaceSource"] == "inferred":
                    counts["inferred"] += len(indices)
                    covered["inferred"] += float(area[group].sum())
                else:
                    fallback[name] = fallback.get(name, 0) + len(indices)
                uv = _project({}, vertices, name, np.ones((1, 1), dtype=bool))[ids]
            if parts:
                parts.add(group, ids, local, uv, indices, material)
            else:
                writer.primitive(vertices[ids], local, uv, indices, material)
            vertex_count += len(ids)

    warnings = []
    components, part_stats = None, {}
    if parts:
        components, part_stats = parts.write(writer, metallic=metallic, roughness=roughness)
        peer_count = part_stats["peerInferredTriangles"]
        local_count = part_stats["inferredColorTriangles"] - peer_count
        if local_count:
            warnings.append(tr("{n} 个未见三角面按部件局部颜色推断，使用顶点色", n=local_count))
        if peer_count:
            warnings.append(tr("{n} 个未见三角面缺少本件实测颜色，使用多个同类部件的一致色调推断", n=peer_count))
        if part_stats["noEvidenceTriangles"]:
            warnings.append(tr("{n} 个未见三角面缺少本部件颜色依据，已标记为未观测表面", n=part_stats['noEvidenceTriangles']))
    elif fallback:
        warnings.append(tr("{n} 个三角面缺少可用纹理，已标记为未观测表面", n=sum(fallback.values())))
    if not mesh.get("_projection"):
        warnings.append(tr("缺少视图标定参数，已按轮廓包围盒对齐贴图"))
    total_area = float(area.sum())
    stats = {"vertices": vertex_count, "triangles": len(faces), "materials": len(writer.materials),
             "textureCount": len(writer.textures), "texturedTriangles": sum(counts.values()),
             "projectedTriangles": counts["projected"], "inferredTriangles": counts["inferred"],
             "fallbackTriangles": sum(fallback.values()), "trianglesByView": by_view,
             "fallbackByDirection": fallback, "fallbackReasons": reasons,
             "textureCoveragePct": round(sum(covered.values())/total_area*100, 2),
             "projectedAreaPct": round(covered["projected"]/total_area*100, 2),
             "inferredAreaPct": round(covered["inferred"]/total_area*100, 2),
             "warnings": warnings, **part_stats}
    return writer.pack(stats, components=components), stats
