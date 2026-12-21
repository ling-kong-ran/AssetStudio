"""Allocate a prototype's source texture and its independent game bake.

Units here are metres, square metres, and vertical pixels at the intended view.
A material is reusable; an instance count never multiplies the image size.
"""

from __future__ import annotations

import math

import numpy as np


def _positive(value, default):
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return float(value)
    return float(default)


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _side(demand, lower, upper):
    return min(upper, max(lower, 2 ** round(math.log2(max(demand, 1)))))


def _visibility(component):
    sizes = []
    for p in component.get("placements") or ():
        box = p.get("imageBox")
        if box and len(box) == 4:
            x0, y0, x1, y1 = box
            sizes.append(math.sqrt(max(0.0, x1 - x0) * max(0.0, y1 - y0)))
    return min(1.0, max(sizes, default=0.0))


def fit_scale(component, prototype_size):
    """Resolution follows the largest placed copy, not the number of repeats.

    Scale a shared tile by the square root of the mean face-area multiplier.
    Placement dimensions are local to the instance before rotation or reflection.
    """
    size = np.asarray(prototype_size, float)
    if size.shape != (3,) or not np.all(np.isfinite(size) & (size > 0)):
        raise ValueError("invalid prototype dimensions")
    scales = []
    for pose in component.get("placements") or ():
        dims = np.asarray(pose.get("sizeYUp", size), float)
        if dims.shape != (3,) or not np.all(np.isfinite(dims) & (dims > 0)):
            raise ValueError("invalid placement dimensions")
        factors = dims / size
        scales.append(math.sqrt(float(factors @ np.roll(factors, 1)) / 3.0))
    return max(scales, default=1.0)


def fitted(source, scale, *, authoring=False):
    """Convert an archived or new local area estimate to the assembled scale once."""
    if "worldScale" in source:
        return source
    detail = source["detailQuadsPerM2"]

    def weight(quads):
        return _clamp((quads / 20.0) ** 0.12, 0.78, 1.5)

    demand = source["demandPx"] * scale * weight(detail / scale**2) / weight(detail)
    return {
        **source,
        "worldScale": scale,
        "localAreaM2": source["areaM2"],
        "areaM2": source["areaM2"] * scale**2,
        "exposedM2": source["exposedM2"] * scale**2,
        "detailQuadsPerM2": detail / scale**2,
        "demandPx": demand,
        "sourcePx": _side(2 * demand, 1024, 8192) if authoring else source["sourcePx"],
    }


def assess(shells, component=None, camera=None, *, target_length=None, view_distance=None, importance=None):
    """Estimate detail demand once on the undiminished high-poly geometry.

    Count the actual triangles, including tapered/warped quads. Large stacks
    of intersecting shells have diminishing visible area. Preserve the raw
    measurement and use the envelope only as a soft weight on hidden surfaces.
    The distance is normalised to a 50-degree field of view, so moving a zoom
    lens back without changing framing does not make materials blurrier.
    """
    component = component or {}
    camera = camera or {}
    q = np.concatenate([s.points[s.faces] for s in shells])
    edges = q[:, 1:] - q[:, :1]
    areas = 0.5 * np.linalg.norm(np.cross(edges[:, :-1], edges[:, 1:]), axis=2).sum(axis=1)
    area = float(areas.sum())
    dim = np.ptp(q.reshape(-1, 3), axis=0)
    if not math.isfinite(area) or area <= 0 or not np.isfinite(dim).all():
        raise ValueError("texture planning requires a finite surface area")
    envelope = 2 * float(dim @ np.roll(dim, 1))
    visible = min(area, envelope) + 0.20 * max(0.0, area - envelope)
    span = _positive(target_length, dim.max())
    fov = _clamp(_positive(camera.get("fovDeg"), 50), 5, 130)
    projected = (
        _positive(camera.get("distance"), 1.5 * span)
        * math.tan(math.radians(fov * 0.5))
        / math.tan(math.radians(25))
    )
    distance = _positive(view_distance, projected)
    viewing = _clamp((1.5 * span / distance) ** 0.6, 0.55, 2.8)
    importance = _clamp(
        _positive(importance, 0.88 + min(0.34, _visibility(component)) + 0.12 * bool(component.get("joint"))),
        0.5,
        2.0,
    )
    density = len(q) / max(visible, 1e-6)
    details = _clamp((density / 20.0) ** 0.12, 0.78, 1.5)
    demand = math.sqrt(visible) * 200 * viewing * importance * details
    # This limit is an authoring choice. Platform data never enters this function.
    master = _side(2 * demand, 1024, 8192)
    return {
        "sourcePx": master,
        "areaM2": round(area, 6),
        "exposedM2": round(visible, 6),
        "importance": round(importance, 4),
        "detailQuadsPerM2": round(density, 3),
        "viewDistanceM": round(distance, 5),
        "demandPx": round(demand, 3),
    }


def for_platform(source, max_side, density):
    if type(max_side) is not int or not 64 <= max_side <= 8192 or not 1 <= density <= 8192:
        raise ValueError("invalid delivery texture limits")
    upper = min(max_side, source["sourcePx"])
    return _side(source["demandPx"] * density / 1024, 512 if density >= 768 else 256, upper)


def color_binding(row, density):
    """Use a unique albedo only when it resolves the physical base material.

    Samples that describe the secondary normal atlas do not replace a
    higher-frequency repeating colour layer on large architectural surfaces.
    """
    area = (row.get("plan") or {}).get("areaM2")
    coverage = row.get("coverage")
    if not area or not coverage:
        return 0
    effective = row["side"] * math.sqrt(coverage / area)
    return int(effective >= density)
