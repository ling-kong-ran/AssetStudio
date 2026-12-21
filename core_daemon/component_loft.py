"""Conservative multiview loft for bilaterally symmetric hard-surface objects.

Stations are measured in the top/side foreground frames. A contrasting central
panel and bilateral protrusions must be visible. No model library, object names,
fixed reference dimensions or isometric observations are used for construction.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .hard_surface import find_ledge, weighted_normals
from .loft_relief import relief_patch
from .multiview_glb import _GLB
from .section_fit import (
    cross_section,
    fit_pairs,
    profile_width,
    wall_levels,
)
from .surface_completion import complete_shell
from .surface_materials import surface_material


class UnsupportedShape(ValueError):
    """The image evidence does not support this family of fitted surfaces."""


def _crop(view):
    rgb, mask = view
    yy, xx = np.where(mask)
    area = np.s_[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    return rgb[area], mask[area]


def _column_limits(mask):
    cols = mask.any(axis=0)
    if not cols.any():
        raise UnsupportedShape("轮廓没有可测量的列")

    def fill(arr):
        return np.interp(np.arange(len(cols)), np.flatnonzero(cols), arr[cols])

    return fill(mask.argmax(axis=0)) / len(mask), 1 - fill(mask[::-1].argmax(axis=0)) / len(mask)


def _panel(top, fg):
    # Detect one contiguous central finish by chromaticity, allowing dark seams.
    h, w = fg.shape
    rgb = top.astype(float)
    chroma = rgb - rgb.mean(axis=-1, keepdims=True)
    length = np.linalg.norm(chroma, axis=2)
    mid = np.abs(np.linspace(-1, 1, h))[:, None] < 0.19
    sample = mid & fg & (length > 25)
    if sample.sum() < 0.04 * fg.sum():
        raise UnsupportedShape("中心面板与外壳没有可靠色差")
    tint = np.median(chroma[sample], axis=0)
    same = (chroma @ tint > 0.91 * length * np.linalg.norm(tint)) & (length > 20) & fg
    labels, _ = ndi.label(ndi.binary_closing(same, iterations=max(1, round(h * 0.006))))
    counts = np.bincount(labels[mid & fg].ravel())
    if len(counts) < 2:
        raise UnsupportedShape("中心色区不连续")
    area = labels == counts[1:].argmax() + 1
    cols = np.flatnonzero(area.any(axis=0))
    symmetry = (area & area[::-1]).sum() / max(1, area.sum())
    if (
        len(cols) < 0.48 * w
        or symmetry < 0.81
        or not 0.21 < area.sum() / fg.sum() < 0.87
        or min(top.shape[:2]) < 48
    ):
        raise UnsupportedShape("未识别出稳定的对称中心面板")
    lo, hi = _column_limits(area)
    return (hi - lo) * 0.5, (cols[0] / w, (cols[-1] + 1) / w)


def _cap(profile):
    """Triangulate a clockwise section without filling the notch around the lip."""
    points = profile[:, np.ptp(profile, axis=0) > 0]
    if points.shape[1] != 2:
        raise UnsupportedShape("截面不共面")
    points = points / np.ptp(points, axis=0)
    active = list(range(len(points)))
    faces = []
    while len(active) > 3:
        for offset, b in enumerate(active):
            a, c = active[offset - 1], active[(offset + 1) % len(active)]
            tri = points[[a, b, c]]
            edge = np.roll(tri, -1, axis=0) - tri
            if np.linalg.det(edge[:2]) >= -1.0e-10:
                continue
            others = points[[i for i in active if i not in (a, b, c)]]
            delta = others[:, None, :] - tri
            if ((edge[:, 0] * delta[:, :, 1] - edge[:, 1] * delta[:, :, 0] <= 1.0e-10).all(axis=1)).any():
                continue
            faces.append([a, b, c])
            active.pop(offset)
            break
        else:
            raise UnsupportedShape("截面自交或末端过薄")
    return np.asarray(faces + [active])


class _Assembly:
    """Watertight rings, one local coordinate system per moving part."""

    def __init__(self, dims, *, material_plan=None):
        self.writer = _GLB()
        self.dims = dims
        self.material_plan = material_plan
        self.components = []
        self.pending = {}
        self.evidence = {}
        self.triangles = self.vertices = self.textured = 0
        self.min = np.full(3, np.inf)
        self.max = -self.min

    def pbr(self, slot: str) -> dict[str, float]:
        return _surface_pbr(self.material_plan, slot)

    def material(self, name, **kwargs):
        return surface_material(self.writer, name, **kwargs)

    def loft(self, name, rings, pivot, strips, cap, **options):
        self.pending[name] = dict(
            rings=np.asarray(rings, float), pivot=pivot, strips=strips, cap=cap, **options
        )

    def _write(
        self,
        name,
        rings,
        pivot,
        strips,
        cap,
        *,
        reverse=False,
        sample_at=None,
        front_cap=None,
        uv_maps=None,
        cells=None,
        smooth_planes=(),
        patch=None,
    ):
        count, n, _ = rings.shape
        if n != len(strips):
            raise UnsupportedShape("截面与材质分段不一致")
        uv_maps = {k: np.asarray(v, float) for k, v in (uv_maps or {}).items()}
        if any(
            v.shape not in ((count, n, 2), (count, n + 1, 2)) or not np.isfinite(v).all()
            for v in uv_maps.values()
        ):
            raise UnsupportedShape("曲面展开坐标无效")
        loc = (rings - [0.5, 0.5, 0]) * self.dims
        pivot = (np.asarray(pivot) - [0.5, 0.5, 0]) * self.dims
        self.min = np.minimum(self.min, loc.min(axis=(0, 1)))
        self.max = np.maximum(self.max, loc.max(axis=(0, 1)))
        positions = loc.reshape(-1, 3)
        coords = (rings if sample_at is None else sample_at).reshape(-1, 3)
        groups = {}
        if patch is not None and patch.points:
            if cells is None:
                cells = {}
            additions = np.asarray(patch.points)
            coords = np.vstack((coords, additions))
            positions = np.vstack((positions, (additions - [0.5, 0.5, 0]) * self.dims))
            self.min = np.minimum(self.min, positions.min(axis=0))
            self.max = np.maximum(self.max, positions.max(axis=0))
            for key, faces in patch.faces:
                groups.setdefault(key, []).append(faces)
        for j, key in enumerate(strips):
            a = np.arange(count - 1) * n + j
            b = a + 1 if j < n - 1 else a - n + 1
            if cells is not None:
                for i, (u, v) in enumerate(zip(a, b)):
                    if patch is not None and (i, j) in patch.skip:
                        continue
                    surface = cells.get((i, j), key)
                    groups.setdefault(surface, []).append([[u, v, v + n], [u, v + n, u + n]])
            else:
                groups.setdefault(key, []).extend([np.c_[a, b, b + n], np.c_[a, b + n, a + n]])
        groups.setdefault(front_cap or cap, []).append(_cap(rings[0])[:, ::-1])
        groups.setdefault(cap, []).append(_cap(rings[-1]) + (count - 1) * n)
        # Validate the closed directed edge graph before splitting UV seams.
        raw = np.concatenate([np.concatenate(group) for group in groups.values()])
        if reverse:
            raw = raw[:, ::-1]
        edges = np.stack([raw, np.roll(raw, -1, axis=1)], axis=-1).reshape(-1, 2)
        base = len(positions)
        codes = edges @ [base, 1]
        if np.unique(codes).size != len(codes) or not np.array_equal(
            np.sort(codes), np.sort(edges @ [1, base])
        ):
            raise UnsupportedShape("截面边界未闭合")
        a, b, c = (positions[raw] - pivot).transpose(1, 0, 2)
        if np.einsum("ij,ij->", a, np.cross(b, c)) <= 0:
            raise UnsupportedShape("截面朝向与几何体积不一致")
        # Shading follows the underlying chart even across material changes.
        # Duplicate only UV seam vertices after accumulating the geometric normals.
        shared = {}
        for planes in [*((k,) for k in uv_maps), *smooth_planes]:
            patches = [block for (_, label), group in groups.items() if label in planes for block in group]
            if not patches:
                continue
            faces = np.concatenate(patches)
            if reverse:
                faces = faces[:, ::-1]
            result = weighted_normals(positions, faces)
            for plane in planes:
                shared[plane] = result
        for (material, plane), blocks in groups.items():
            faces = np.concatenate(blocks)
            if reverse:
                faces = faces[:, ::-1]
            ids, inv = np.unique(faces.ravel(), return_inverse=True)
            indices = inv.reshape(-1, 3)
            xyz = positions[ids] - pivot
            a, b, c = xyz[indices].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            mag = np.linalg.norm(cross, axis=1)
            if mag.min() <= self.dims.max() ** 2 * 1e-13:
                raise UnsupportedShape("截面过薄，无法稳定生成三角面")
            if plane in shared:
                normals, length = (arr[ids] for arr in shared[plane])
            else:
                normals, length = weighted_normals(xyz, indices)
            if length.min() < 1e-8:
                raise UnsupportedShape("相邻截面朝向冲突")
            x, y, z = coords[ids].T
            if plane in uv_maps:
                mapping = uv_maps[plane]
                uv = mapping[ids // n, ids % n]
                if mapping.shape[1] == n + 1:
                    seam = ((faces % n) == n - 1).any(axis=1)[:, None] & (faces % n == 0)
                    if seam.any():
                        source, repeats = np.unique(indices[seam], return_inverse=True)
                        indices[seam] = len(xyz) + repeats
                        xyz = np.vstack([xyz, xyz[source]])
                        normals = np.vstack([normals, normals[source]])
                        uv = np.vstack([uv, mapping[ids[source] // n, n]])
            elif plane in ("wrap", "lip"):
                # Longitudinal cuts use a parametric unwrap. Opposite sides
                # of the seam share a normal but sample opposite UV edges.
                uv = np.c_[(ids // n) / (count - 1), (ids % n) / n]
                seam = (np.ptp(uv[indices, 1], axis=1) > 0.5)[:, None] & (ids[indices] % n == 0)
                if seam.any():
                    source, repeats = np.unique(indices[seam], return_inverse=True)
                    indices[seam] = len(xyz) + repeats
                    xyz = np.vstack([xyz, xyz[source]])
                    normals = np.vstack([normals, normals[source]])
                    uv = np.vstack([uv, uv[source] + [0, 1]])
                uv = (uv - uv.min(axis=0)) / np.maximum(1.0e-10, np.ptp(uv, axis=0))
            elif plane == "top":
                uv = np.c_[y, x]
            elif plane == "side":
                uv = np.c_[y, 1 - z]
            elif plane == "front":
                uv = np.c_[x, 1 - z]
            elif plane == "end":
                uv = np.c_[x, 1 - rings.reshape(-1, 3)[ids, 2]]
            else:
                u = x if plane == "cap_xz" else y
                uv = np.c_[u, z]
                uv = (uv - uv.min(axis=0)) / np.maximum(1.0e-10, np.ptp(uv, axis=0))
            # Do not blend through a folded hard edge. A corner whose smooth
            # normal faces inside needs its own normal at the same XYZ and UV.
            flat = cross / mag[:, None]
            bad = np.einsum("ijk,ik->ij", normals[indices], flat) <= 0
            if bad.any():
                source = indices[bad]
                indices[bad] = np.arange(len(xyz), len(xyz) + len(source))
                xyz = np.vstack([xyz, xyz[source]])
                uv = np.vstack([uv, uv[source]])
                normals = np.vstack([normals, flat[np.nonzero(bad)[0]]])
            self.writer.primitive(xyz, normals, uv, indices, material)
            self.vertices += len(xyz)
            self.triangles += len(faces)
            if "baseColorTexture" in self.writer.materials[material]["pbrMetallicRoughness"]:
                self.textured += len(faces)
        self.components.append((name, pivot, self.writer.primitives))
        self.writer.primitives = []

    def finish(self, pairs, views, radius_at):
        fit = fit_pairs(self.pending, pairs, views, self.dims, radius_at)
        for name, part in self.pending.items():
            self._write(name, **part)
        stats = {
            "surfaceFit": fit,
            "surfaceEvidence": self.evidence,
            "vertices": self.vertices,
            "triangles": self.triangles,
            "textureCount": len(self.writer.textures),
            "materials": len(self.writer.materials),
            "meshCount": len(self.components),
            "partNames": [c[0] for c in self.components],
            "texturedTriangles": self.textured,
            "fallbackTriangles": self.triangles - self.textured,
            "isWatertight": True,
            "nonManifoldEdges": 0,
            "topOrientation": "y_horiz",
            "bounds": {
                "min": self.min.tolist(),
                "max": self.max.tolist(),
                "size": (self.max - self.min).tolist(),
            },
        }
        return self.writer.pack(stats, components=self.components), stats


def _panel_height(mask):
    """Lower visible boundary of a coating in the front view, if it crosses the centre."""
    if mask is None or not mask.any():
        return None
    h, w = mask.shape
    labels, count = ndi.label(ndi.binary_closing(mask, iterations=max(1, round(0.005 * h))))
    if not count:
        return None
    region = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    middle = region[:, int(0.45 * w) : int(0.55 * w)]
    keep = middle.sum(axis=0) >= max(3, 0.025 * h)
    if keep.sum() < 0.7 * middle.shape[1]:
        return None
    z = middle[::-1, keep].argmax(axis=0) / h
    if np.ptp(np.percentile(z, [10, 90])) > 0.08:
        return None
    return float(np.median(z))


def _surface_pbr(material_plan: dict, slot: str) -> dict[str, float]:
    if not isinstance(material_plan, dict):
        raise ValueError("component_loft requires an explicit material_plan with metallic and roughness")
    sub = material_plan.get(slot)
    src = sub if isinstance(sub, dict) else material_plan
    m = src.get("metallic", material_plan.get("metallic"))
    r = src.get("roughness", material_plan.get("roughness"))
    if m is None or r is None:
        raise ValueError(f"material_plan.{slot} requires explicit metallic and roughness")
    return {"metallic": float(m), "roughness": float(r)}


def _wall_finishes(model, side, side_fg, front, front_fg, section, *, side_pbr):
    """Reproject the observed end onto turning walls, fading into the side.

    An abrupt change of camera halfway around a convex corner cuts through
    markings. A flat-ended extrusion should retain its original side image.
    """
    ys = section[:, 0, 1]
    width = section[:, :, 0].max(axis=1) - 0.5
    broad = np.quantile(width, 0.9)
    stop = int(np.argmax(width >= 0.95 * broad))

    def single():
        material = model.material("Side finish", image=side, mask=side_fg, **side_pbr)
        return material, model.writer.inferred(material)

    if stop < 3 or width[0] > 0.8 * broad:
        return single()
    # Interpolate each monotone wall in its own frame. Limit the blend
    # to the first shoulder; a second widening can belong to another feature.
    end = min(ys[stop], 0.4)
    h, w = side_fg.shape
    cols = np.arange(min(w, round(end * w)))
    if len(cols) < 3:
        return single()
    y = (cols + 0.5) / w
    z = 1 - (np.arange(h) + 0.5) / h
    i = np.searchsorted(ys, y) - 1
    t = (y - ys[i]) / (ys[i + 1] - ys[i])
    radii = np.array([np.interp(z, ring[::-1, 2], ring[::-1, 0] - 0.5) for ring in section])
    r = (radii[i] * (1 - t[:, None]) + radii[i + 1] * t[:, None]).T
    v = np.broadcast_to((1 - z[:, None]) * len(front) - 0.5, r.shape)
    t = np.clip((y / end - 0.30) / 0.70, 0, 1)
    alpha = (1 - t * t * (3 - 2 * t))[None, :]
    materials = []
    for sign in (1, -1):
        u = (0.5 + sign * r) * front.shape[1] - 0.5
        valid = ndi.map_coordinates(front_fg, [v, u], order=0)
        weight = (alpha * ndi.gaussian_filter(valid.astype(float), 1) * valid)[..., None]
        pixels = np.stack(
            [ndi.map_coordinates(ch, [v, u], order=1, mode="nearest") for ch in front.transpose(2, 0, 1)],
            axis=-1,
        )
        atlas = side.copy()
        atlas[:, cols] = np.rint(weight * pixels + (1 - weight) * side[:, cols])
        name = "Side finish" if sign > 0 else "Side finish (inferred)"
        materials.append(model.material(name, image=atlas, mask=side_fg, inferred=sign < 0, **side_pbr))
    return materials


def _shell_cells(rings, dims, strips, span, arc_count, front_material, trim):
    """End the lip at the observed inset. Map exposed slopes from the facing view."""
    n = len(strips)
    ys = rings[:, 0, 1]
    cuts = np.searchsorted(ys, span).clip(1, len(ys) - 1)
    a = rings[:-1] * dims
    b = np.roll(a, -1, axis=1)
    d = rings[1:] * dims
    c = np.roll(d, -1, axis=1)
    faces_front = np.ones(a.shape[:2], bool)
    for normal in (np.cross(b - a, c - a), np.cross(c - a, d - a)):
        faces_front &= -normal[..., 1] > 0.12 * np.linalg.norm(normal, axis=2)
    cells = {}
    for i in range(len(ys) - 1):
        opening = arc_count > 1 and (i < cuts[0] or i >= cuts[1])
        band = opening and i in (cuts[0] - 1, cuts[1])
        for j, key in enumerate(strips):
            if key[1] == "side":
                if i < cuts[0] and faces_front[i, j]:
                    cells[i, j] = front_material, "front"
                continue
            upper = min(j, n - j) < arc_count
            if upper:
                if not opening:
                    continue
                if band:
                    cells[i, j] = (trim, "lip")
                    continue
                cells[i, j] = (trim, "lip") if i < cuts[0] else strips[0]
            if (i < cuts[0] or j == n // 2) and faces_front[i, j]:
                cells[i, j] = (front_material, "front")
    return cells


def _body(
    model,
    top,
    fg,
    side,
    side_fg,
    front_fg,
    pairs,
    finish,
    clean_front,
    trim,
    underside,
    front_material,
    stations,
    front_panel=None,
    clean_side=None,
    fusion=False,
    detail=False,
    zones=(),
    front_observed=None,
    side_pbr=None,
):
    """Estimate transverse sections from the registered boundary in each view."""
    from .local_detail import transverse_bands, detail_grid, band_height

    radius, span = _panel(top, fg)
    lo, hi = _column_limits(side_fg)
    sy = np.linspace(0, 1, len(lo))
    for pair in pairs:
        if pair["shape"] == "tapered":
            box = pair["members"][0]["bbox01"]
            keep = (sy < box["y"][0] - 0.06) | (sy > box["y"][1] + 0.015)
            if keep.sum() > 2:
                hi = np.interp(sy, sy[keep], hi[keep])
    smooth = max(1, len(lo) * 0.008)
    lo, hi = [ndi.gaussian_filter1d(q, smooth, mode="nearest") for q in (lo, hi)]
    ys = np.linspace(0, 1, stations)
    ceiling = 1 - np.interp(ys, sy, lo)
    base = 1 - np.interp(ys, sy, hi)
    panel = (ys > span[0]) & (ys < span[1])
    # A rim obscures the inset surface in the side view. Remove bumps from
    # fittings along its middle, retaining the rising ends of the silhouette.
    smooth_top = ndi.gaussian_filter1d(ceiling, max(1, stations * 0.047), mode="nearest")
    ceiling[panel] = smooth_top[panel]
    ceiling = ndi.gaussian_filter1d(ceiling, max(0.5, stations * 0.009), mode="nearest")
    height = ceiling - base
    if height.min() <= 0.005:
        raise UnsupportedShape("侧面高度不足")
    measurement = profile_width(ys, fg, pairs)
    if measurement is None:
        raise UnsupportedShape("中央轮廓遮挡过多")
    outline, visible = measurement
    ty = (np.arange(len(radius)) + 0.5) / len(radius)
    clear = visible & (ty > span[0] + 0.025) & (ty < span[1] - 0.025)
    margin = np.interp(ty, ys, outline) - radius
    border = np.clip(np.percentile(margin[clear], 32), 0, 0.25 * outline.max()) if clear.any() else 0.0
    # A contrasting stripe may be flat paint. Require independent evidence
    # of transverse relief in the front silhouette before adding an inset.
    top_rows, _ = _column_limits(front_fg)
    distance = np.abs((np.arange(len(top_rows)) + 0.5) / len(top_rows) - 0.5)
    central = distance < 0.8 * np.quantile(outline, 0.95)
    relief = np.ptp(np.percentile(top_rows[central], [10, 90])) if central.any() else 0.0
    has_inset = (
        relief > max(0.02, 2 / len(front_fg))
        and border > 1 / len(fg)
        and np.median(margin[clear]) < 0.3 * np.quantile(outline, 0.95)
    )
    width = outline.copy()
    shoulder = np.zeros_like(width)
    if has_inset:
        inner = ndi.gaussian_filter1d(radius, max(1, len(radius) * 0.008))
        proposed = np.interp(ys, ty, inner) + border
        # The material boundary can locate a transition within the profile.
        # The measured outer extent is preserved at every visible section.
        excess = np.clip(outline - proposed, 0, 0.2 * outline)
        weight = np.clip(np.minimum(ys - span[0], span[1] - ys) / 0.09, 0, 1)
        shoulder = ndi.gaussian_filter1d(excess * weight, max(0.5, stations * 0.012))
        shoulder = np.minimum(0.2 * outline, shoulder)
        width = outline - shoulder
        # The outer silhouette can continue past a recessed panel. Resolve
        # the near end against the independent front boundary, but reject
        # incompatible colours/heights and never lower it through the base.
        observed = _panel_height(front_panel)
        reach = max(border * model.dims[0] / model.dims[1], 1 / (stations - 1))
        depth = border * 0.5 * model.dims[0] / model.dims[2]
        near = np.interp(span[0], ys, ceiling)
        if observed is not None and abs(near - observed - depth) < 3 * depth:
            falloff = np.exp(-0.5 * ((ys - span[0]) / (2 * reach)) ** 2)
            ceiling += np.clip((observed + depth - near) * falloff, -height * 0.15, height * 0.15)
            height = ceiling - base
    else:
        border = 0.0
    ledge = find_ledge(side, ys, ceiling, height, shoulder, pairs) if has_inset else None
    model.evidence["raisedBorder"] = bool(has_inset)
    model.evidence["ledge"] = None
    if ledge:
        model.evidence["ledge"] = {
            "depthFractions": [ledge.start, ledge.rise, ledge.crest, ledge.foot],
            "supportCount": len(ledge.ridges),
            "supportCenters": [p[0] for p in ledge.ridges],
        }
        grid = ledge.stations(ys)
        width, ceiling, base, shoulder = [np.interp(grid, ys, v) for v in (width, ceiling, base, shoulder)]
        height = ceiling - base
        ys = grid
        levels, spread = ledge.levels()
    else:
        levels, spread = wall_levels(side, ys, ceiling, height, shoulder)
    bands = transverse_bands(top, radius, span) if detail and has_inset else []
    if detail:
        grid = detail_grid(ys, bands, zones)
        model.evidence["localDetail"] = {
            "bands": bands,
            "depth": "estimated" if bands else None,
            "zones": zones,
            "addedSections": len(grid) - len(ys),
        }
        width, ceiling, base, shoulder = [np.interp(grid, ys, v) for v in (width, ceiling, base, shoulder)]
        height = ceiling - base
        ys = grid
    fractions = cross_section(front_fg, width, ceiling, border, levels)
    # A measured inset separates the central surface from its outer wall.
    # Sample the roundover by angle instead of using an authored section.
    angles = np.linspace(0, np.pi, 7) if has_inset else np.array([0.0])
    rings = []
    for y, r, t, h, extra in zip(ys, width, ceiling, height, shoulder):
        inset = min(r * 0.25, border)
        rim = min(h * 0.14, 0.5 * inset * model.dims[0] / model.dims[2])
        arc_height = np.sin(angles)
        u = 1.0
        if has_inset:
            distance = min(y - span[0], span[1] - y)
            # The two sides of the lip converge around the opening,
            # not around the entire object. Outside, keep a smooth crown.
            inner_width = np.interp(y, ty, inner)
            inset = np.clip(r - inner_width, 0.65 * inset, max(inset, min(r * 0.93, 3 * border)))
            if distance < 0:
                phase = np.clip(1 + distance / reach, 0, 1)
                u = np.clip(phase * 2, 0, 1)
                u = u * u * (3 - 2 * u)
                rim += min(0.25 * h, 0.5 * inset * model.dims[0] / model.dims[2]) * (1 - u)
                arc_height = np.cos(0.5 * angles) * (1 - u) + np.sin(angles) * u
                arc_height += np.sin(np.pi * phase) * (1 - arc_height) * np.cos(0.5 * angles)
        arc_x = r - 0.5 * inset * (1 + np.cos(angles))
        if u < 1:
            arc_x = arc_x * u + (1 - u) * (r - inset + inset * np.sin(0.5 * angles))
        if has_inset:
            # Keep a broad planar land between two narrow bevels. At an
            # exposed end transition back to the smooth crown.
            bevel = np.array([0.0, 0.035, 0.135, 0.5, 0.865, 0.965, 1.0])
            edge_height = np.array([0.0, 0.78, 0.985, 1.0, 0.985, 0.78, 0.0])
            influence = np.clip(distance / reach, 0.0, 1.0)
            arc_x += (r - inset * (1 - bevel) - arc_x) * influence
            arc_height += (edge_height - arc_height) * influence
        arc_z = t - rim * (1 - arc_height)
        if bands:
            arc_z[0] += 0.62 * rim * band_height(y, bands)
        amount = ledge.section(y, levels, spread) if ledge else spread
        expansion = max(0.0, r + extra - (r * fractions + extra * amount).max()) if extra > 0 else 0.0
        wall_x = r * fractions + (extra + expansion) * amount
        wall_x = np.minimum(wall_x, r + extra)
        # The detected edges are measured against the outer silhouette.
        # The analytic fallback is relative to the base of the bevel.
        if ledge:
            wall_z = t - h * levels
            wall_z = np.minimum(wall_z, t - rim - levels * (h - rim) * 0.1)
        else:
            wall_z = t - rim - levels * (h - rim)
        edge = list(zip(np.r_[arc_x, wall_x], np.r_[arc_z, wall_z]))
        rings.append(
            [(0.5 - x, y, z) for x, z in edge[:1]]
            + [(0.5 + x, y, z) for x, z in edge]
            + [(0.5 - x, y, z) for x, z in reversed(edge[1:])]
        )
    rings = np.asarray(rings)
    section = rings[:, 1 + len(angles) // 2 : 1 + len(angles) + len(levels), :]
    shell, opposite = _wall_finishes(
        model, side if clean_side is None else clean_side, side_fg, clean_front, front_fg, section, side_pbr=side_pbr
    )
    wall = [(trim, "lip")] * (len(angles) - 1) + [(shell, "side")] * len(levels)
    mirror = [(opposite, "side") if plane == "side" else (mat, plane) for mat, plane in reversed(wall)]
    strips = [(finish, "top"), *wall, (underside, "wrap"), *mirror]
    smooth = ("side", "front", "lip")
    if width[0] < 0.2 * np.median(width) and height[0] < 0.3 * np.median(height):
        smooth += ("end",)
    cells = _shell_cells(rings, model.dims, strips, span, len(angles), front_material, trim)
    # Never lift an inpainted edge into the mesh. Require original samples
    # and exclude areas that were filled behind an attachment.
    observed = side_fg if clean_side is None else side_fg & (side == clean_side).all(axis=2)
    patch = relief_patch(
        rings,
        len(angles),
        len(wall) + 1,
        side,
        observed,
        model.dims,
        (shell, opposite),
        cells,
    )
    model.evidence["annularRelief"] = patch.features
    if patch.features:
        model.evidence["reliefDepth"] = "estimated"
    maps = {}
    if fusion:
        from .surface_fusion import fuse_shell

        strips, cells, maps, model.evidence["surfaceFusion"] = fuse_shell(
            model,
            rings,
            strips,
            cells,
            patch,
            top=(top, fg),
            side=(side if clean_side is None else clean_side, side_fg),
            front=(clean_front, front_fg),
            observed=observed,
            front_observed=front_observed,
            pairs=pairs,
        )
        smooth += tuple(maps)
    model.loft(
        "Body",
        rings,
        [0.5, 0.5, 0],
        strips,
        (trim, "cap_xz"),
        front_cap=(front_material, "end" if has_inset else "front"),
        smooth_planes=[smooth] if has_inset else [],
        cells=cells,
        patch=patch,
        uv_maps=maps,
    )

    def radius_at(y, z):
        i = min(len(ys) - 2, max(0, np.searchsorted(ys, y) - 1))
        fraction = np.clip((y - ys[i]) / (ys[i + 1] - ys[i]), 0, 1)
        x, _, height = (section[i] * (1 - fraction) + section[i + 1] * fraction).T
        return np.interp(z, height[::-1], x[::-1] - 0.5, left=0.0, right=0.0)

    return ys, width, ceiling, base, radius_at


def component_loft(
    inputs, measured, resolution, *, fusion=False, detail=False, zones=(), independent=False, material_plan=None
):
    """Return a GLB only when this constrained shape family has sufficient evidence."""
    front_pbr = _surface_pbr(material_plan, "front")
    upper_pbr = _surface_pbr(material_plan, "upper")
    edge_pbr = _surface_pbr(material_plan, "edge")
    under_pbr = _surface_pbr(material_plan, "underside")
    side_pbr = _surface_pbr(material_plan, "side")
    pairs = measured["pairedCandidates"]
    if (not independent and not pairs) or any(p["shape"] not in ("rounded", "tapered") or p["confidence"] < 0.68 for p in pairs):
        raise UnsupportedShape("缺少可可靠放样的对称部件")
    if not measured.get("scale"):
        raise UnsupportedShape("正交轮廓不足以量测放样尺寸")
    dims = np.array(measured["scale"]["dimensions"], float)
    if min(dims) <= 0 or dims[1] < dims.max() * 0.98:
        raise UnsupportedShape("需要沿纵向展开的主体")
    top, fg = _crop(inputs["top"])
    side, side_fg = _crop(inputs["right"])
    model = _Assembly(dims, material_plan=material_plan)
    front, front_fg = _crop(inputs["front"])
    center = np.median(side[side_fg], axis=0)
    # Identify the central coating by chromaticity. Ignore its projection
    # on another surface only when it is distinct from the side material.
    clean_front = front.copy()
    stripe = top[len(top) // 2]
    tint = np.median(stripe[fg[len(fg) // 2]], axis=0) if fg[len(fg) // 2].any() else center
    hue = tint - tint.mean()
    colour = front.astype(float) - front.mean(axis=-1, keepdims=True)
    same = None
    if np.linalg.norm(hue) > 25 and np.linalg.norm(hue - (center - center.mean())) > 25:
        same = (colour @ hue > 0.94 * np.linalg.norm(colour, axis=-1) * np.linalg.norm(hue)) & front_fg
        same &= np.linalg.norm(colour, axis=-1) > 20
        same[len(same) // 2 :] = False
        if same.any() and (front_fg & ~same).any():
            nearest = ndi.distance_transform_edt(
                same | ~front_fg, return_distances=False, return_indices=True
            )
            clean_front[same] = front[tuple(nearest[:, same])]
    clean_side, clean_front, model.evidence["completion"] = complete_shell(
        side, side_fg, clean_front, front_fg, pairs
    )
    front_material = model.material("Forward finish", image=clean_front, mask=front_fg, **front_pbr)
    finish = model.material("Upper surface", image=top, mask=fg, **upper_pbr)
    donor = (side, side_fg)
    # Derive the ancillary finishes from actual material samples, preserving
    # their RGB relationships even when the enclosure itself is coloured.
    pixels = side[side_fg]
    intensity = pixels.mean(axis=1)

    def swatch(percentile):
        level = np.percentile(intensity, percentile, method="nearest")
        return np.median(pixels[np.abs(intensity - level) <= 2], axis=0)

    trim = model.material("Edge", color=swatch(88), donor=donor, **edge_pbr)
    under = model.material("Underside", color=swatch(25), donor=donor, **under_pbr)
    body = _body(
        model,
        top,
        fg,
        side,
        side_fg,
        front_fg,
        pairs,
        finish,
        clean_front,
        trim,
        under,
        front_material,
        max(48, resolution),
        front_panel=same,
        clean_side=clean_side,
        fusion=fusion,
        side_pbr=side_pbr,
        detail=detail,
        zones=zones,
        front_observed=front_fg & (front == clean_front).all(axis=2),
    )
    from .loft_round import round_pair
    from .loft_taper import tapered_pair

    views = {"top": (top, fg), "front": (front, front_fg), "right": (side, side_fg)}
    for pair in pairs:
        if pair["shape"] == "rounded":
            a, b = pair["members"][0]["bbox01"]["y"]
            targeted = any(hi > a and lo < b for lo, hi in zones)
            round_pair(model, pair, max(24, resolution // 3) + (8 if targeted else 0), views=views)
        else:
            tapered_pair(model, pair, fg, body, trim, under, front_fg, views=views)
    return model.finish(pairs, {"top": fg, "front": front_fg, "right": side_fg}, body[-1])
