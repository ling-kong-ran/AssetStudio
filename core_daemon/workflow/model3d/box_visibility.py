"""Visible bounds of overlapping placement boxes from a fitted perspective."""

from __future__ import annotations

import numpy as np

from ...assembly_constraints import frame


def consensus(camera, placements, projected):
    """Use occlusion on an uncertain camera only when all plausible views agree."""
    from .blockout import project_boxes

    if not camera.get("ambiguous"):
        return observe(camera, placements, projected)
    views = camera.get("candidates") or []
    if not 2 <= len(views) <= 6:
        return {}
    shared = observe(camera, placements, projected)
    for view in views:
        if not shared:
            break
        other = observe(view, placements, project_boxes(view, placements))
        for name, original in list(shared.items()):
            second = other.get(name)
            if not second or abs(original["visibleFraction"] - second["visibleFraction"]) > .16:
                del shared[name]
            elif "bounds" in original and "bounds" in second:
                if np.max(abs(np.subtract(original["bounds"], second["bounds"]))) > .04:
                    del shared[name]
            elif original["visibleFraction"] or second["visibleFraction"]:
                del shared[name]
    return shared


def trace(camera, placements, projected, side=512):
    """Find the first visible box surface per ray in the original sensor frame."""
    from .reference_fit import _rays, camera_values

    w, h = camera["image"]["aspect"]
    ratio = side / max(w, h)
    w, h = max(1, round(w * ratio)), max(1, round(h * ratio))
    if min(w, h) < 64:
        return None
    origin, rays = _rays(np.asarray(camera["target"]), camera_values(camera), (w, h))
    nearest = np.full(h * w, np.inf)
    labels = np.full(h * w, -1, np.int32)
    footprint = np.zeros(len(placements), int)
    for i, (placement, corners) in enumerate(zip(placements, projected, strict=True)):
        x0, y0 = np.maximum(0, np.floor(corners.min(0) * [w, h]).astype(int))
        x1, y1 = np.minimum([w, h], np.ceil(corners.max(0) * [w, h]).astype(int))
        if x0 >= x1 or y0 >= y1:
            continue
        centre, basis, half = frame(placement)
        start = (origin - centre) @ basis
        region = (np.arange(y0, y1)[:, None] * w + np.arange(x0, x1)).ravel()
        directions = rays[region] @ basis
        # A parallel ray either lies between both planes or misses this box.
        parallel = np.abs(directions) < 1e-10
        divisor = np.where(parallel, 1.0, directions)
        a = (-half - start) / divisor
        b = (half - start) / divisor
        near = np.maximum(0, np.where(parallel, -np.inf, np.minimum(a, b)).max(1))
        far = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
        inside = (near < far) & ~np.any(parallel & (np.abs(start) > half), axis=1)
        footprint[i] = np.count_nonzero(inside)
        visible = inside & (near < nearest[region])
        nearest[region[visible]] = near[visible]
        labels[region[visible]] = i
    return (w, h), labels, nearest, footprint, origin, rays


def _around(placements):
    """For each box the indices of the boxes it lies inside of. What can be seen although it is inside another box shows that
    the part with the outer box is open there, so that box does not tell what it hides."""
    frames = [frame(p) for p in placements]
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    found = []
    for i, (centre, basis, half) in enumerate(frames):
        corners = centre + (signs * half) @ basis.T
        found.append(tuple(j for j, (c, b, h) in enumerate(frames)
                           if j != i and np.prod(h) > np.prod(half) and np.all(np.abs((corners - c) @ b) <= h * (1 + 1e-6))))
    return found


def observe(camera, placements, projected, side=512):
    """Depth-test actual oriented boxes. Clipped projected corners alone are not visible bounds."""
    result = {}
    inside = _around(placements)
    for outer in dict.fromkeys(inside):
        kept = [i for i in range(len(placements)) if i not in outer]
        seen = _observe(camera, [placements[i] for i in kept], [projected[i] for i in kept], side)
        result.update({key: row for key, row in seen.items()
                       if any(inside[i] == outer and placements[i]["id"] == key for i in kept)})
    return result


def _observe(camera, placements, projected, side):
    hits = trace(camera, placements, projected, side)
    if hits is None:
        return {}
    (w, h), labels, _, footprint, _, _ = hits
    result = {}
    for i, item in enumerate(placements):
        if not item.get("imageBox") or footprint[i] < 64:
            continue
        indices = np.flatnonzero(labels == i)
        fraction = len(indices) / footprint[i]
        if fraction >= 0.94:
            continue
        evidence = {"visibleFraction": round(float(fraction), 4)}
        if len(indices) >= 32:
            y, x = np.divmod(indices, w)
            evidence["bounds"] = [float(x.min() / w), float(y.min() / h),
                                  float((x.max() + 1) / w), float((y.max() + 1) / h)]
        result[item["id"]] = evidence
    return result
