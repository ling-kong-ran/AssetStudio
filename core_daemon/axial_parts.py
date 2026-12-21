"""Recover stepped circular attachments from registered orthographic projections.

Two transverse cameras propose the position, diameter and axial reach. The
end view has to independently confirm a circular rim there. This order avoids
using circles in the paint as evidence of relief.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, label

_VIEWS = (("right", "left"), ("front", "back"), ("top", "bottom"))


def _runs(line):
    return np.flatnonzero(np.diff(np.r_[False, line, False])).reshape(-1, 2)


def _seeds(profiles):
    """Intersect equal-width runs in independent projections at the same depth."""
    seen = set()
    for a, b in zip(*profiles):
        for i, j in _runs(a):
            if j - i < 7:
                continue
            for k, m in _runs(b):
                if abs((j - i) - (m - k)) > max(3, 0.18 * (j - i)):
                    continue
                seed = ((i + j - 1) / 2, (k + m - 1) / 2, (j - i + m - k) / 4)
                if seed not in seen:
                    seen.add(seed)
                    yield seed


def _edges(mask, rgb):
    """Sample edge midpoints, using RGB differences only inside the silhouette."""
    points = []
    # Local gradient directions distinguish a circular rim from a collection
    # of straight lines crossing the same annulus. Include a silhouette channel.
    fields = mask[..., None].astype(np.float32) * 255
    if rgb is not None:
        fields = np.concatenate((fields, np.where(mask[..., None], rgb, 0)), axis=2)
    gradients = [gaussian_filter(fields, (0.85, 0.85, 0), order=order) for order in ((1, 0, 0), (0, 1, 0))]
    for d in range(2):
        a, b = np.moveaxis(mask, d, 0)[:-1], np.moveaxis(mask, d, 0)[1:]
        outline = a ^ b
        edge = outline.copy()
        if rgb is not None:
            diff = np.abs(np.diff(np.moveaxis(rgb, d, 0).astype(np.float32), axis=0)).max(axis=-1)
            edge |= a & b & (diff >= 12)
        pair = np.array(np.nonzero(edge), dtype=float)
        pair[0] += 0.5
        u, v = pair[::-1] if d else pair
        i, j = u.astype(int), v.astype(int)
        p, q = [g[i, j] + g[i + (d == 0), j + (d == 1)] for g in gradients]
        points.append(
            np.array([u, v, (p * p).sum(axis=1), (q * q).sum(axis=1), (p * q).sum(axis=1), outline[edge]])
        )
    return np.concatenate(points, axis=1)


def _rim(seed, edges, mask):
    """Refine a quantized profile intersection by fitting nearby edge samples."""
    x, y, radius = seed
    u, v, pp, qq, pq, outline = edges
    for band in (max(2.25, 0.08 * radius), 1.2):
        near = np.abs(np.hypot(u - x, v - y) - radius) <= band
        if near.sum() < 4 * radius:
            return None
        p, q = u[near] - x, v[near] - y
        mat = np.column_stack((2 * p, 2 * q, np.ones_like(p)))
        dx, dy, r2 = np.linalg.lstsq(mat, p * p + q * q, rcond=None)[0]
        x, y = x + dx, y + dy
        radius = np.sqrt(max(0, r2 + dx * dx + dy * dy))
    if (
        radius < 3
        or np.hypot(x - seed[0], y - seed[1]) > max(2, 0.1 * radius)
        or abs(radius - seed[2]) > max(1.4, 0.08 * radius)
    ):
        return None
    # A dense short arc or a square with the right bounding box is insufficient.
    delta = np.abs(np.hypot(u - x, v - y) - radius)
    good = delta <= 0.75
    a, b = u[good] - x, v[good] - y
    normal = a * a * pp[good] + b * b * qq[good] + 2 * a * b * pq[good]
    total = (a * a + b * b) * (pp[good] + qq[good])
    # At a few cells across, the smoothing kernel can span two nested rims.
    partial_rim = radius < 6 and outline[good].sum() > 3 * radius and (delta <= 0.52).sum() > 5 * radius
    min_alignment = 0.65 if partial_rim else 0.86
    if not len(normal) or np.mean(normal / np.maximum(total, 1e-6)) < min_alignment:
        return None
    angles = np.arctan2(u[good] - x, v[good] - y)
    sectors = min(64, int(4 * radius))
    counts = np.histogram(angles, bins=sectors, range=(-np.pi, np.pi))[0]
    score = np.mean(counts > 0)
    if score < 0.84 or (delta <= 0.52).sum() < 4 * radius:
        return None
    a, b = np.ogrid[: mask.shape[0], : mask.shape[1]]
    dist = np.hypot(a - x, b - y)
    annulus = mask[(dist <= radius - 0.4) & (dist > 0.8 * radius - 0.4)]
    if not annulus.size or annulus.mean() < 0.9:
        return None
    return x, y, radius, score


def _offsets(profile, center, radius):
    """Signed shortfall of the visible run at either end of the diameter."""
    i = round(center)
    a = profile[:, : i + 1]
    b = profile[:, i:]
    low = np.where(a.all(axis=1), 0, i + 1 - (~a[:, ::-1]).argmax(axis=1))
    high = np.where(b.all(axis=1), profile.shape[1], i + (~b).argmax(axis=1))
    return np.column_stack((low - 0.5 - center + radius, center + radius - high + 0.5))


def _layers(profiles, rim):
    x, y, radius, score = rim
    offsets = np.column_stack([_offsets(p, c, radius) for p, c in zip(profiles, (x, y))])
    tol = max(1.35, 0.065 * radius)
    close = np.abs(offsets) <= tol
    # Once part of a rim disappears behind the body, a single exposed tangent
    # still bounds its depth. At least one slice must expose both diameters.
    active = (offsets.max(axis=1) <= tol) & close.any(axis=1)
    for start, stop in _runs(active):
        exact = (close[start:stop].sum(axis=1) >= 3) & (
            offsets[start:stop].min(axis=1) >= -max(1.6, 0.24 * radius)
        )
        if not exact.any():
            continue
        for inside, outside in ((stop, start - 1), (start - 1, stop)):
            if not 0 <= inside < len(offsets):
                continue
            parent = offsets[inside]
            if (parent < -tol).sum() < 2 or parent.max() > radius:
                continue
            # The outer face must terminate or step down in *both* profiles.
            if 0 <= outside < len(offsets) and (offsets[outside].reshape(2, 2).max(axis=1) <= tol).any():
                continue
            yield (int(start), int(stop), x, y, radius, score, exact, int(outside))
            break


def _steps(profiles, layer):
    """Follow narrower coaxial end steps even if their rims blend at low resolution."""
    start, _stop, x, y, radius, score, _exact, i = layer
    group = [layer[:-1]]
    direction = -1 if i < start else 1
    widths = np.column_stack([-_offsets(p, c, 0) for p, c in zip(profiles, (x, y))])
    while 0 <= i < len(widths):
        w = widths[i]
        r = float(np.median(w))
        if (
            w.min() <= 0
            or r >= radius
            or r < 0.75
            or (np.abs(w - r) <= max(1, 0.15 * r)).sum() < 3
            or w.max() > radius * 1.25
        ):
            break
        j = i + direction
        while 0 <= j < len(widths) and np.array_equal(widths[j], w):
            j += direction
        first, end = (j + 1, i + 1) if direction < 0 else (i, j)
        group.append((first, end, x, y, r, score, np.ones(end - first, bool)))
        i, radius = j, r
    return group


def _bore(mask, x, y, radius):
    """Report through holes only when a circular void is visible in silhouette."""
    center = round(x), round(y)
    if mask[center]:
        return 0.0
    labels, _ = label(~mask)
    inside = labels == labels[center]
    r = float(np.sqrt(inside.sum() / np.pi))
    if r >= radius or inside[[0, -1]].any() or inside[:, [0, -1]].any():
        return 0.0
    u, v = np.nonzero(inside)
    if np.hypot(x - u.mean(), y - v.mean()) > max(0.8, 0.1 * r) or np.hypot(u - x, v - y).max() > r + 0.8:
        return 0.0
    return r


def axial_parts(volume, images, samples) -> list[dict]:
    """Suggest disjoint parts and removable overfill in xyz voxel coordinates."""
    views = [next((key for key in pair if key in samples), None) for pair in _VIEWS]
    if None in views:
        return []
    proposals = []
    for axis, pair in enumerate(_VIEWS):
        # For a u,v end view, the transverse masks are depth,u and depth,v.
        axes = [d for d in range(3) if d != axis]
        profiles = [
            np.moveaxis(samples[views[d]], int(axis > other), 0) for d, other in zip(reversed(axes), axes)
        ]
        layers = []
        seeds = list(_seeds(profiles))
        for view in pair:
            if view not in samples or not seeds:
                continue
            mask = samples[view]
            edges = _edges(mask, images.get(view))
            for seed in seeds:
                rim = _rim(seed, edges, mask)
                if rim is not None:
                    layers.extend(_layers(profiles, rim))
        for layer in sorted(layers, key=lambda t: (-t[4], -t[5])):
            if layer[1] - layer[0] < 2:
                continue
            proposals.append((axis, _steps(profiles, layer)))

    result = []
    if not proposals:
        return result
    remaining = volume.copy()
    assigned = np.zeros_like(volume)
    for axis, group in proposals:
        part = np.zeros_like(volume)
        excess = np.zeros_like(volume)
        body, target, trim = (np.moveaxis(v, axis, 0) for v in (remaining, part, excess))
        u, v = np.ogrid[: body.shape[1], : body.shape[2]]
        _, _, x, y, outer, score, exposed = group[0]
        dist = np.hypot(u - x, v - y)
        reach = outer * 1.25
        box = (np.abs(u - x) < reach) & (np.abs(v - y) < reach)
        for start, stop, _, _, radius, _, exact in group:
            slab = body[start:stop]
            limit = radius + np.where(exact, 0.3, 0.8)[:, None, None]
            target[start:stop] = slab & (dist <= limit)
            # Round only isolated rectangular slices. A partially occluded
            # slice may include the parent, which must stay in the base mesh.
            trim[start:stop] = slab & (dist > limit) & box & exact[:, None, None]
        if not part.any() or np.any(assigned & (part | excess)):
            continue
        # Protect every ray lost by this cut, including previously processed cuts.
        corners = excess.copy()
        for d in range(3):
            lost = remaining.any(axis=d) & ~(remaining & ~excess).any(axis=d)
            excess &= ~np.expand_dims(lost, d)
        part |= corners & ~excess
        if label(part)[1] != 1:
            continue
        remaining &= ~excess
        assigned |= part
        bore = _bore(samples[views[axis]], x, y, outer)
        result.append(
            {
                "mask": part,
                "remove": excess,
                "kind": "radial",
                "axis": axis,
                "confidence": round(float(score), 3),
                "evidence": {
                    "center": [float(x), float(y)],
                    "radius": float(outer),
                    "thickness": sum(b - a for a, b, *_ in group),
                    "steps": len(group),
                    "boreRadius": bore,
                    "exposedSlices": int(exposed.sum()),
                    "rimCoverage": float(score),
                },
            }
        )
    return result
