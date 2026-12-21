"""Fit paired loft sections to the three observed masks. No held-out pixels enter this module."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def centered_extent(fg):
    """Radius of the connected span through the centre, ignoring detached silhouettes."""
    n = len(fg) // 2
    sides = (fg[n - 1 :: -1], fg[len(fg) - n :])
    return np.minimum(*(np.logical_and.accumulate(a, axis=0).sum(axis=0) for a in sides)) / len(fg)


def cross_section(front, width, ceiling, offset, levels):
    """Estimate a normalized transverse wall from the central front silhouette.

    The top edge comes from the side view. A monotone envelope of the lower
    cross-section rejects detached islands and overlaid off-axis components.
    Preserve flat-bottomed, rectangular shapes instead of assuming curvature.
    """
    h, w = front.shape
    closed = ndi.binary_fill_holes(front)
    half = centered_extent(closed.T)[::-1]
    rows = np.flatnonzero(half > 0)
    if not len(rows):
        return np.ones_like(levels)
    ref_width = np.quantile(width, 0.95)
    bottom = (rows[0] + 0.5) / h
    top = np.median(ceiling[width >= ref_width])
    if top - bottom < 0.15 or ref_width * w < 8:
        return np.ones_like(levels)
    support = np.maximum.accumulate(ndi.median_filter(half, size=max(3, (h // 100) * 2 + 1)))
    z = bottom + (top - bottom) * (1 - levels)
    profile = np.interp(z, (np.arange(h) + 0.5) / h, support) / ref_width
    # Suppress single-pixel spurs at the lowest contact and smooth transitions.
    floor = max(1 / (w * ref_width), offset / ref_width)
    return np.clip(profile, floor, 1.0)


def wall_levels(side, ys, ceiling, height, extension, stations=12):
    """Place an overhang only on a coherent horizontal contrast edge.

    If there is no such edge, expand the side smoothly through its midspan.
    """
    # More samples near the lowest tangent where the transverse radius
    # often changes rapidly as a function of the vertical distance.
    levels = np.sin(np.linspace(0, np.pi / 2, stations + 1)[1:])
    broad = np.sin(np.pi * levels) ** 2
    anchors = np.flatnonzero(extension > 0.5 * extension.max())
    if len(anchors) < 5:
        return levels, broad
    # Sample the side in local vertical coordinates, so tilted boundaries
    # need not fall on exactly the same image row.
    h, w = side.shape[:2]
    fractions = np.linspace(0.12, 0.86, 70)
    rows = (1 - ceiling[anchors] + fractions[:, None] * height[anchors]) * (h - 1)
    cols = ys[anchors] * (w - 1)
    pixels = ndi.map_coordinates(side.mean(axis=2), [rows, np.broadcast_to(cols, rows.shape)], order=1)
    gradient = np.abs(np.gradient(ndi.gaussian_filter1d(pixels, 1.0, axis=0), axis=0))
    strength = np.median(gradient, axis=1)
    peak = int(np.argmax(strength))
    if strength[peak] < max(3.0, 3 * np.median(strength)) or peak < 2 or peak >= len(strength) - 2:
        return levels, broad
    center = fractions[peak]
    # Keep transverse segments on either side of the measured break.
    support = np.flatnonzero(strength >= strength[peak] * 0.5)
    cluster = next(c for c in np.split(support, np.where(np.diff(support) > 1)[0] + 1) if peak in c)
    sigma = np.clip(len(cluster) * np.diff(fractions)[0], 1 / (2 * stations), 1 / stations)
    return levels, np.exp(-0.5 * ((levels - center) / sigma) ** 2)


def radial_profile(top, member, samples):
    """Measure radius along an axial component, using the exposed half of both silhouettes."""
    x, _, _ = member["pivot01"]
    x = min(x, 1 - x)
    box = member["bbox01"]
    y0, y1 = box["y"]
    r = np.ptp(box["x"]) / 2
    h, w = top.shape
    # Short gaps in highlights must not split the same surface.
    mask = ndi.binary_closing(top | top[::-1], structure=np.ones((max(1, round(h * r * 0.1)), 1)))
    ys = []
    radii = []
    for column in range(max(0, int(y0 * w)), min(w, int(np.ceil(y1 * w)))):
        runs = np.flatnonzero(np.diff(np.r_[False, mask[:, column], False])).reshape(-1, 2) / h
        for left, right in runs:
            if left <= x <= right:
                radius = (x - left) / r
                if 0.04 < radius < 1.4:
                    ys.append((column + 0.5) / w)
                    radii.append(radius)
                break
    if len(ys) < max(4, 0.42 * (y1 - y0) * w):
        return None
    # Do not add a collar or a taper where neither silhouette shows one.
    values = np.clip(ndi.median_filter(radii, size=3, mode="nearest"), 0.06, 1.05)
    smooth = ndi.gaussian_filter1d(values, max(0.6, len(values) / samples * 0.22), mode="nearest")
    positions = np.linspace(y0, y1, samples)
    radius = np.interp(positions, ys, smooth)
    # Estimate end radii by the observed local derivative, constrained to
    # the silhouette. A cut cylinder can have two nonzero end sections.
    for end, neighbor in ((0, 1), (-1, -2)):
        radius[end] = np.clip(2 * radius[end] - radius[neighbor], 0.06, 1.05)
    return positions, radius


def profile_width(ys, fg, pairs):
    """Measure the centre component from the mask; paint cannot set its width.

    A measurement is unavailable only where the centre run reaches a detected
    side component. Reconstruct those intervals from neighbouring clear spans.
    """
    h, w = fg.shape
    x = (np.arange(w) + 0.5) / w
    raw = centered_extent(ndi.binary_fill_holes(fg))
    visible = raw > 0
    for pair in pairs:
        bounds = pair["members"][0]["bbox01"]
        near = 0.5 - max(bounds["x"])
        u, v = bounds["y"]
        overlaps = (x >= u - 1 / w) & (x <= v + 1 / w) & (raw >= near - 1 / h)
        visible &= ~overlaps
    if visible.sum() < max(5, 0.12 * w):
        return None
    values = np.interp(x, x[visible], raw[visible])
    width = ndi.gaussian_filter1d(values, max(0.5, 0.004 * w), mode="nearest")
    return np.maximum(0.5 / h, np.interp(ys, x, width)), visible


def _line(x, values):
    # Robust linear regression. The outermost tips and tiny paint/fastener
    # projections have high leverage and otherwise bias the chord.
    valid = np.ones(len(x), bool)
    for _ in range(3):
        slope, intercept = np.polyfit(x[valid], values[valid], 1)
        residual = np.abs(slope * x + intercept - values)
        valid = residual <= max(0.004, 3 * np.median(residual))
        if valid.sum() < 3:
            break
    return slope, intercept


def frontal_sections(front, positions, expected):
    """Observe thickness and camber of a tapered part along its visible leading edge."""
    h, w = front.shape
    evidence = []
    # Use both observed sides. A shadow or a spur on only one side does not
    # determine the cross-section of a symmetric pair.
    both = front[::-1] & front[::-1, ::-1]
    both = ndi.binary_closing(both, structure=np.ones((max(1, round(0.006 * h)), 1)))
    span = abs(positions[-1] - positions[0])
    for i in range(int(min(positions) * w), min(w, int(np.ceil(max(positions) * w)))):
        x = (i + 0.5) / w
        t = (x - positions[0]) / (positions[-1] - positions[0])
        if not 0.04 < t < 1:
            continue
        runs = np.flatnonzero(np.diff(np.r_[False, both[:, i], False])).reshape(-1, 2) / h
        if not len(runs):
            continue
        center = np.interp(t, np.linspace(0, 1, len(expected)), expected)
        low, high = min(runs, key=lambda r: abs(r.mean() - center))
        if (
            high - low < 0.006
            or high - low > 0.38 * span
            or abs((high + low) / 2 - center) > max(0.04, 0.24 * span)
        ):
            continue
        evidence.append([t, (low + high) * 0.5, (high - low) * 0.5])
    if len(evidence) < max(6, span * w * 0.3):
        return None
    sample, mid, thickness = np.array(evidence).T
    if np.ptp(sample) < 0.32:
        return None
    t = np.linspace(0, 1, len(expected))
    ctr = np.polyval(_line(sample, mid), t)
    thick = np.polyval(_line(sample, thickness), np.minimum(t, sample.max()))
    # The hidden section still needs to meet the body. Do not extrapolate an
    # unconstrained inclination across that region.
    # Measurements take precedence. Limit extrapolation only after the
    # last supported section, with no coupling to the angle of the centreline.
    last = sample.max()
    blend = np.clip((last + 0.25 - t) / 0.25, 0, 1)
    thick = np.clip(thick, max(0.5 / h, thickness.min() * 0.5), thickness.max() * 1.25)
    height = expected + blend * np.clip(ctr - expected, -0.05, 0.05)
    return np.clip(height, thick, 1 - thick), thick


def _projection(rings, view, dims, target):
    """Small orthographic buffer for fitting. Final audit rasterizes the GLB separately."""
    u, v, sign = {"top": (1, 0, 1), "front": (0, 2, -1), "right": (1, 2, -1)}[view]
    h, w = target.shape
    scale = max(h, w) / max(dims[u], dims[v])
    projection = (rings[:, :, [u, v]] - 0.5) * [dims[u] * scale, sign * dims[v] * scale] + [
        (w - 1) / 2,
        (h - 1) / 2,
    ]
    loops = np.rint(projection * 16).astype(np.int32)
    out = np.zeros_like(target)
    # Sweep the convex envelope of consecutive sections. This is used only
    # as a fast fitting proxy, never as the reported render or final score.
    for j in range(len(loops) - 1):
        hull = cv2.convexHull(loops[j : j + 2].reshape(-1, 2))
        cv2.fillConvexPoly(out, hull, 1, shift=4)
    return out


def _intersects(rings, radius_at):
    """Check radial samples at each station against the current central section."""
    for row in rings:
        x, y, z = row.T
        radii = radius_at(y[0], z)
        if (np.abs(x - 0.5) <= radii).any():
            return True
    return False


def fit_pairs(pending, pairs, views, dims, radius_at):
    """Bounded coordinate descent on paired attachments using all three views."""
    masks = {}
    for key, mask in views.items():
        scale = min(1.0, 384.0 / max(mask.shape))
        target = tuple(max(1, round(s * scale)) for s in mask.shape[::-1])
        masks[key] = cv2.resize(mask.astype(np.uint8), target, interpolation=cv2.INTER_NEAREST)

    def project(rings):
        return {k: _projection(rings, k, dims, m) for k, m in masks.items()}

    buffers = {name: project(part["rings"]) for name, part in pending.items()}

    def union(sources):
        return {k: np.bitwise_or.reduce([m[k] for m in sources]) for k in masks}

    def score(buf):
        return np.array(
            [cv2.countNonZero(m & buf[k]) / max(1, cv2.countNonZero(m | buf[k])) for k, m in masks.items()]
        )

    initial = score(union(list(buffers.values())))
    count = 0
    for pair in pairs:
        if pair["shape"] != "rounded":
            continue
        ids = [m["id"] for m in pair["members"]]
        attached = [key for key in ids if _intersects(pending[key]["rings"], radius_at)]
        rest = union([buf for key, buf in buffers.items() if key not in ids])
        original = score(union([rest] + [buffers[key] for key in ids]))
        best, choice = 0.0, None
        zmin, zmax = pair["members"][0]["bbox01"]["z"]
        cz = (zmax + zmin) / 2
        # Bound the search to one third of the observed diameter. The side
        # measurement is a prior; keep it whenever a second view is ambiguous.
        for fraction in (0, -0.11, 0.11, -0.22, 0.22, -0.33, 0.33):
            for scale in (1.0, 1.08, 0.94):
                if fraction == 0 and scale == 1:
                    continue
                shift = (zmax - zmin) * fraction

                def move(points):
                    moved = np.array(points, dtype=float)
                    moved[..., 2] = cz + shift + (moved[..., 2] - cz) * scale
                    return moved

                trials = {key: move(pending[key]["rings"]) for key in ids}
                if any(r[..., 2].min() < 0 or r[..., 2].max() > 1 for r in trials.values()):
                    continue
                proposed = {
                    k: {v: _projection(r, v, dims, masks[v]) for v in ("front", "right")}
                    for k, r in trials.items()
                }
                for k in ids:
                    proposed[k]["top"] = buffers[k]["top"]
                quality = score(union([rest, *proposed.values()]))
                delta = quality - original
                improvement = delta.sum() - 0.01 * (abs(fraction) + abs(1 - scale))
                if improvement > best + 0.001 and delta.min() >= -0.018:
                    if any(not _intersects(trials[k], radius_at) for k in attached):
                        continue
                    best = improvement
                    choice = (trials, proposed, {k: move(pending[k]["pivot"]) for k in ids})
        if choice:
            trials, proposed, pivots = choice
            for k in ids:
                part = pending[k]
                part["sample_at"] = part["rings"]
                part.update(rings=trials[k], pivot=pivots[k])
            buffers.update(proposed)
            count += 1
    final = score(union(list(buffers.values())))
    return {
        "method": "orthographic_sections",
        "adjustedPairs": count,
        "proxyBefore": dict(zip(masks, np.round(100 * initial, 2).tolist())),
        "proxyAfter": dict(zip(masks, np.round(100 * final, 2).tolist())),
    }
