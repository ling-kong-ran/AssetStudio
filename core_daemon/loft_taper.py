"""Fit paired, inclined plates to the registered orthographic views."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .component_loft import UnsupportedShape
from .section_fit import frontal_sections


def _trend(x, y):
    """Repeated median line. Several short excursions can bias least squares."""
    k = np.linspace(0, len(x) - 1, min(len(x), 128)).astype(int)
    dx = x[k, None] - x[k]
    slopes = (y[k, None] - y[k]) / np.where(dx == 0, np.nan, dx)
    slope = np.nanmedian(np.nanmedian(slopes, axis=1))
    return slope, np.median(y - slope * x)


def _smooth(x, y, pixel):
    """Smooth the residual from a robust slope, preserving subpixel linear edges."""
    line = np.polyval(_trend(x, y), x)
    residual = ndi.gaussian_filter1d(y - line, max(2, len(x) * 0.035), mode="nearest")
    # Staircase quantization should not turn a flat surface into corrugations.
    return line + residual * residual**2 / (residual**2 + pixel**2)


def _edge(sample, y, out, stations, pixel):
    """Separate the main chord from local extensions supported by both masks."""
    line = _trend(sample, y)
    residual = out * (y - np.polyval(line, sample))
    threshold = max(3 * pixel, 4 * np.median(np.abs(residual)))
    protrudes = residual > threshold
    # A broad curve or an unbounded run into a neighbour is not a local detail.
    selected = np.zeros_like(protrudes)
    for (sl,) in ndi.find_objects(ndi.label(protrudes)[0]):
        if 0 < sl.start and sl.stop < len(y) and 2 <= sl.stop - sl.start <= len(y) / 4:
            selected[sl] = True
    plain = ~protrudes
    if plain.sum() < 4:
        raise UnsupportedShape("薄片连续边界不足")
    line = _trend(sample[plain], y[plain])
    offset = y[plain] - np.polyval(line, sample[plain])
    curve = np.interp(sample, sample[plain], offset)
    # Keep measured curvature through the exposed span. Limit extrapolation
    # beyond the final unobstructed section to one observed half-span.
    step = np.median(np.diff(sample))
    smooth = _smooth(sample, curve, pixel)
    base = np.polyval(line, np.minimum(stations, sample[-1] + 0.5 * np.ptp(sample)))
    base += np.interp(stations, sample, smooth)
    reach = np.where(selected, out * (y - np.polyval(line, sample) - smooth), 0)
    blurred = ndi.gaussian_filter1d(np.maximum(reach, 0), max(0.5, 0.25 * np.diff(stations)[0] / step))
    depth = np.interp(stations, sample, blurred, left=0, right=0)
    for (sl,) in ndi.find_objects(ndi.label(selected)[0]):
        # A jump at *both* shoulders supports an abrupt edge. A ramp or
        # rounded lobe instead keeps its sampled profile and smooth normals.
        d = reach[sl]
        jumps = np.diff(np.r_[0, d, 0])
        if min(jumps.max(), -jumps.min()) < 0.4 * d.max():
            continue
        ends = out * y[sl]
        plateau = ends >= np.percentile(ends, 90) - max(1.5 * pixel, 0.12 * d.max())
        sx = sample[sl][plateau]
        strip = (stations >= sx.min() - step / 2) & (stations <= sx.max() + step / 2)
        if strip.sum() < 2:
            continue
        # The distal flat determines the width. Avoid flaring the whole
        # shoulder out toward the outermost pixel of a projecting feature.
        inside = (stations > sample[sl.start - 1] - step) & (stations < sample[sl.stop] + step)
        depth[inside] = 0
        depth[strip] = np.maximum(0, np.median(ends[plateau]) - out * base[strip])
    depth[depth < 0.25 * pixel] = 0
    return base, depth


def _plan(fg, member, xs):
    h, w = fg.shape
    common = fg & fg[::-1]
    _, py, _ = member["pivot01"]
    box = member["bbox01"]
    lo, hi = box["y"]
    rows = []
    for i in range(int(xs[0] * h), int(np.ceil(box["x"][1] * h))):
        runs = np.flatnonzero(np.diff(np.r_[False, common[i], False])).reshape(-1, 2)
        candidates = [(a, b) for a, b in runs if a < hi * w and b > lo * w and b - a >= 2]
        if not candidates:
            continue
        a, b = min(candidates, key=lambda r: abs(0.5 * sum(r) / w - py))
        if b - a <= 1.25 * (hi - lo) * w:
            rows.append(((i + 0.5) / h, a / w, b / w))
    if len(rows):
        rows = np.asarray(rows)
        breaks = np.flatnonzero(np.diff(rows[:, 0]) * h > max(3, 0.04 * len(rows))) + 1
        rows = max(np.split(rows, breaks), key=len)
    if len(rows) < 6:
        raise UnsupportedShape("薄片缺少足够的双侧轮廓")
    x, lead, trail = np.array(rows).T
    a, left = _edge(x, lead, -1, xs, 1 / w)
    b, right = _edge(x, trail, 1, xs, 1 / w)
    if (b - a < 1 / w).any():
        raise UnsupportedShape("薄片的前后缘交叉")
    return a, b, left, right, x[-1]


def _elevation(front, xs, expected):
    """Follow both measured boundaries, including tip roll-off and changes in thickness."""
    profile = frontal_sections(front, xs, expected)
    if profile is None:
        raise UnsupportedShape("缺少可验证的双侧厚度轮廓")
    centers, half = profile
    h, w = front.shape
    both = front[::-1] & front[::-1, ::-1]
    both = ndi.binary_closing(both, structure=np.ones((max(1, round(0.006 * h)), 1)), border_value=1)
    observed = []
    for i in range(int(xs[0] * w), int(np.ceil(xs[-1] * w))):
        x = (i + 0.5) / w
        mid = np.interp(x, xs, centers)
        thick = np.interp(x, xs, half)
        runs = np.flatnonzero(np.diff(np.r_[False, both[:, i], False])).reshape(-1, 2) / h
        if len(runs):
            a, b = min(runs, key=lambda r: abs(r.mean() - mid))
            if abs((a + b) / 2 - mid) < thick and 1 / h < b - a < 3.5 * thick:
                observed.append((x, a, b))
    if len(observed) < 6:
        raise UnsupportedShape("无法定位薄片厚度边界")
    x, lo, hi = np.array(observed).T
    fade = np.clip(1 - np.maximum(xs - x[-1], x[0] - xs) / np.ptp(x) * 6, 0, 1)
    result = []
    for y, prior in ((lo, centers - half), (hi, centers + half)):
        smooth = _smooth(x, y, 1 / h)
        residual = smooth - np.interp(x, xs, prior)
        result.append(np.clip(prior + fade * np.interp(xs, x, residual), 0, 1))
    return result[0], result[1], x[-1]


def _joint(xs, a, b, lo, hi, radius_at):
    """Intersect the centerline with the shell. Stop as soon as the rim is buried."""
    path = np.c_[xs, (a + b) / 2, (lo + hi) / 2]

    def gap(p):
        return 0.5 - p[0] - radius_at(p[1], p[2])

    hits = np.flatnonzero([gap(p) <= 0 for p in path])
    if not len(hits) or hits[0] == 0:
        raise UnsupportedShape("找不到薄片和主体的连接截面")
    i = hits[0]
    outer, inner = path[i - 1], path[i]
    for _ in range(18):
        mid = (outer + inner) / 2
        if gap(mid) > 0:
            outer = mid
        else:
            inner = mid
    for k in range(i, len(xs)):
        if all(
            radius_at(y, z) > 0.5 - xs[k]
            for y in np.linspace(a[k], b[k], 7)
            for z in (lo[k], hi[k])
        ):
            return inner, k + 1
    return inner, len(xs)


def _flank(xs, y, depth, out, lo, hi, bevel, dims):
    """A chamfered edge with optional local relief in the middle of its wall."""
    center = (lo + hi) / 2
    wall = (hi - lo) / 2 - bevel * dims[1] / dims[2]
    rows = [(y - out * bevel, hi), (y, center + wall)]
    if depth.any():
        # Confine each projection to the edge. Moving the full section would
        # turn a narrow extension into a thick wedge and stretch the paint.
        span = np.zeros_like(xs)
        for (sl,) in ndi.find_objects(ndi.label(depth > depth.max() * 0.5)[0]):
            span[sl] = np.ptp(xs[sl]) + np.diff(xs)[0]
        support = span > 0
        width = np.interp(xs, xs[support], span[support])
        radius = np.minimum(0.38 * wall, 0.28 * width * dims[0] / dims[2])
        # Leave a flat end with a short chamfer proportional to wall thickness.
        fillet = np.minimum(depth, 0.22 * radius * dims[2] / dims[1])
        for v, extent in ((1, 0), (0.95, depth - fillet), (0.73, depth),
                          (-0.73, depth), (-0.95, depth - fillet), (-1, 0)):
            rows.append((y + out * extent, center + radius * v))
    rows += [(y, center - wall), (y - out * bevel, lo)]
    return np.array([(xs, u, v) for u, v in rows]).transpose(2, 0, 1)


def _paint_limits(polygon, rows):
    """Intersect a measured paint outline with a set of parallel scanlines."""
    p = np.asarray(polygon)
    q = np.roll(p, -1, axis=0)
    dx = q[:, 0] - p[:, 0]
    t = (rows[:, None] - p[:, 0]) / np.where(dx == 0, np.nan, dx)
    valid = (t >= 0) & (t < 1)
    y = p[:, 1] + t * (q[:, 1] - p[:, 1])
    return np.where(valid, y, np.inf).min(axis=1), np.where(valid, y, -np.inf).max(axis=1)


def _register(pair, member, xs, height, exposed, chord):
    """Estimate the relative longitudinal drift between two drawn projections.

    The outlines provide correspondences only. Preserve all the actual pixels
    between the edges, including neutral trim, fasteners and dark lettering.
    """
    side = pair.get("sideOutline01", [])
    plan = member.get("outline01", [])
    if min(len(side), len(plan)) < 3 or np.ptp(height) < 1e-6:
        return None
    a, b = _paint_limits(plan, xs)
    c, d = _paint_limits(np.asarray(side)[:, ::-1], height)
    valid = exposed & (b - a > chord * 0.12) & (d - c > chord * 0.12)
    if valid.sum() < 5:
        return None
    offsets = ((c[valid] - a[valid]) + (d[valid] - b[valid])) / 2
    drift = _trend(xs[valid], offsets)
    correction = np.polyval(drift, xs)
    if np.median(np.abs(offsets - correction[valid])) > np.median(chord[valid]) / 4:
        return None
    # Use the shared edge positions to align the width as well as the center.
    # Hold the final registration where one camera loses sight of the plate.
    def align(values):
        smooth = ndi.gaussian_filter1d(values, max(1, valid.sum() / 20), mode="nearest")
        return np.interp(np.arange(len(xs)), np.flatnonzero(valid), smooth)

    scale = (d[valid] - c[valid]) / (b[valid] - a[valid])
    return align(offsets), align((b[valid] + a[valid]) / 2), align(np.clip(scale, 0.6, 1.6))


def _sample(view, u, v):
    rgb, mask = view
    u, v = np.broadcast_arrays(u, v)
    h, w = mask.shape
    grid = ((u * w - 0.5).astype(np.float32), (v * h - 0.5).astype(np.float32))
    sampled = cv2.remap(rgb, *grid, cv2.INTER_LINEAR)
    coverage = cv2.remap(mask.astype(np.float32), *grid, cv2.INTER_LINEAR)
    return sampled, coverage > 0.95


def _rim(model, views, member, rings, exposed, upper):
    """Unwrap the front wall along its measured thickness, excluding occluders."""
    view = views["front"]
    mask = view[1]
    h, w = mask.shape
    x = rings[:, 0, 0]
    low, high = rings[:, 0, 2], rings[:, upper, 2]
    # Unroll the wall by its physical perimeter. A projection along the edge
    # would squeeze the long faces of narrow tabs into a fraction of a texel.
    wall = rings[:, : upper + 1]
    delta = np.diff(wall * model.dims, axis=1)
    length = np.c_[np.zeros(len(x)), np.cumsum(np.linalg.norm(delta, axis=2), axis=1)]
    arc = length / length[:, -1:]
    step = np.linalg.norm(np.diff(wall.mean(axis=1) * model.dims, axis=0), axis=1)
    span = np.r_[0, np.cumsum(step)] / np.sum(step)
    density = 2 * max(w / model.dims[0], h / model.dims[2])
    rows = int(np.clip(density * np.sum(step), 32, 1024))
    cols = int(np.clip(density * np.median(length[:, -1]), 8, 256))
    t = (np.arange(rows)[:, None] + 0.5) / rows
    q = (np.arange(cols) + 0.5) / cols
    local = np.array([[np.interp(q, u, axis) for axis in row[:, 1:].T] for u, row in zip(arc, wall)])
    i = np.clip(np.searchsorted(span, t) - 1, 0, len(x) - 2)
    mix = ((t - span[i]) / (span[i + 1] - span[i]))[:, :, None]
    y, z = ((1 - mix) * local[i[:, 0]] + mix * local[i[:, 0] + 1]).transpose(1, 0, 2)
    # The outermost texels often contain the matte and a drawn outline.
    border = np.minimum(0.15, 2 / ((high - low) * h))
    inset = np.interp(t, span, border)
    z += inset * (np.interp(t, span, high + low) - 2 * z)
    xcoord = np.interp(t, span, x)
    color, valid = _sample(view, xcoord, 1 - z)
    valid &= t <= span[exposed][-1]
    if not valid.any():
        raise UnsupportedShape("薄片前缘无法匹配正视图")
    # Compress broad baked-in highlights and shade across the wall before
    # real-time lighting. Local seams and the observed hue stay in the map.
    lum = color.mean(axis=2)
    weight = ndi.gaussian_filter(valid.astype(float), (rows * 0.04, cols * 0.08))
    light = ndi.gaussian_filter(lum * valid, (rows * 0.04, cols * 0.08)) / np.maximum(weight, 1e-6)
    level = np.percentile(lum[valid], 68)
    # A bright longitudinal reflection beside an occlusion shadow is baked
    # lighting. Retain the high-frequency markings and true chroma separately.
    diffuse = level + 0.15 * (light - level) + 0.45 * (lum - light)
    color = np.clip(color - lum[:, :, None] + diffuse[:, :, None], 0, 255).astype(np.uint8)
    # On long, upward-facing portions the top view resolves the surface best.
    if upper > 3:
        top, visible = _sample(views["top"], y, xcoord)
        overhang = y < np.interp(t, span, wall[:, 1, 1]) - 1 / views["top"][1].shape[1]
        facing = abs(np.gradient(y, axis=1)) * model.dims[1] > abs(np.gradient(z, axis=1)) * model.dims[2]
        choose = overhang & facing & visible & valid & (q > 0.5)
        color[choose] = 0.7 * color[choose] + 0.3 * top[choose]
    edge = model.material(member["id"] + " Edge", image=color, mask=valid, **model.pbr("taper_edge"))
    uv = np.zeros((*rings.shape[:2], 2))
    uv[:, : upper + 1, 0] = arc
    uv[:, :, 1] = span[:, None]
    hidden = np.flatnonzero(~exposed[1:])
    proxy = model.writer.inferred(edge) if len(hidden) else edge
    cells = {}
    charts = {"rim": uv}
    # Separate normals only on the chamfers and sharp projection returns.
    # The long, gradually varying edge continues to shade as one surface.
    ends = np.diff(wall * model.dims, axis=0)
    slope = np.abs(ends[:, :, 1]) / np.linalg.norm(ends[:, :, ::2], axis=2)
    for i in range(len(x) - 1):
        for j in range(upper):
            name = "rim"
            if j == 0 or j == upper - 1:
                name = "bevel"
            elif min(slope[i, j : j + 2]) > 2:
                name = "return"
            elif np.abs(delta[i : i + 2, j, 1]).max() > np.abs(delta[i : i + 2, j, 2]).max() * 2:
                name = "extension"
            if name != "rim" or not exposed[i + 1]:
                charts[name] = uv
                cells[i, j] = (edge if exposed[i + 1] else proxy, name)
    return edge, charts, cells


def _coating(model, views, pair, member, rings, exposed, upper):
    """Bake the two visible regions in local span/chord coordinates."""
    h, w = views["top"][1].shape
    x, start, height = rings[:, upper].T
    chord = rings[:, upper + 1, 1] - start
    span = np.linspace(0, 1, len(x))
    rows = int(np.clip(2 * np.ptp(x) * h, 32, 1024))
    cols = int(np.clip(2 * chord.max() * w, 32, 1024))
    t = (np.arange(rows) + 0.5) / rows

    def interp(q):
        return np.interp(t, span, q)[:, None]

    y = interp(start) + interp(chord) * ((np.arange(cols) + 0.5) / cols)
    top, valid = _sample(views["top"], y, interp(x))
    last = span[exposed][-1]
    valid &= t[:, None] <= last
    correction = _register(pair, member, x, height, exposed, chord)
    if correction is not None:
        shift, center, scale = map(interp, correction)
        other, supported = _sample(views["right"], center + shift + scale * (y - center), 1 - interp(height))
        # Estimate inter-view exposure only from mutually visible texels.
        # The median ratio suppresses glints and markings in disagreement.
        common = valid & supported
        if common.any():
            gain = np.median((top[common] + 1.0) / (other[common] + 1.0), axis=0)
            other = np.clip(other * gain, 0, 255)
        fade = np.clip((last - t[:, None]) / max(0.2 * last, 1 / rows), 0, 1)
        alpha = np.where(supported, 1 - fade * valid, 0)[:, :, None]
        top = np.rint((1 - alpha) * top + alpha * other).astype(np.uint8)
        valid |= supported
    if not valid.any():
        raise UnsupportedShape("缺少薄片表面的图像证据")
    # Recover edge contrast lost during resampling. Normalize by foreground
    # support to avoid outlining the matte or inventing new colours at seams.
    sigma = 0.018 * min(cols, rows)
    support = ndi.gaussian_filter(valid.astype(float), sigma)
    blur = ndi.gaussian_filter(top * valid[:, :, None].astype(float), (sigma, sigma, 0))
    detail = top - blur / np.maximum(support[:, :, None], 1e-6)
    top = np.rint(np.clip(top + np.clip(0.65 * detail, -14, 14), 0, 255)).astype(np.uint8)
    paint = model.material(member["id"] + " Surface", image=top, mask=valid, **model.pbr("taper_surface"))
    uv = np.zeros((*rings.shape[:2], 2))
    uv[:, upper + 1, 0] = 1
    uv[:, :, 1] = span[:, None]
    # The opposite side of a symmetric pair is inferred wherever the top
    # camera is blocked. Keep this distinction in the exported materials.
    cells = {}
    if member["side"] == "negX" or correction is None:
        inferred = model.writer.inferred(paint)
        cells = {(i, upper): (inferred, "surface") for i in np.flatnonzero(~exposed[1:])}
    return paint, uv, cells


def tapered_pair(model, pair, fg, body, trim, underside, front, *, views):
    """Fit both members from bilateral evidence, then texture them independently."""
    member = next(m for m in pair["members"] if m["side"] == "negX")
    px, py, pz = member["pivot01"]
    box = member["bbox01"]
    tip = box["x"][0]
    tz = box["z"][int(pz < np.mean(box["z"]))]
    ys, width, ceiling, base, radius_at = body
    root = 0.5 - min((0.5 - px) * 0.74, np.interp(py, ys, width) * 0.4)
    if not tip < px < root:
        raise UnsupportedShape("薄片偏转范围无效")
    floor, roof = np.interp(py, ys, base), np.interp(py, ys, ceiling)
    zroot = np.clip(
        tz + (pz - tz) * (root - tip) / (px - tip),
        floor + 0.28 * (roof - floor),
        roof - 0.2 * (roof - floor),
    )
    count = int(np.clip((root - tip) * len(fg) * 0.65, 32, 128))
    xs = np.linspace(tip, root, count)
    a, b, left, right, visible = _plan(fg, member, xs)
    lo, hi, last_front = _elevation(front, xs, np.linspace(tz, zroot, count))
    if (hi <= lo).any():
        raise UnsupportedShape("薄片厚度为零")
    pivot, stop = _joint(xs, a, b, lo, hi, radius_at)
    bevel = np.minimum(0.12 * (b - a), 0.22 * (hi - lo) * model.dims[2] / model.dims[1])
    leading = _flank(xs, a, left, -1, lo, hi, bevel, model.dims)[:, ::-1]
    trailing = _flank(xs, b, right, 1, lo, hi, bevel, model.dims)
    shape = np.concatenate((leading, trailing), axis=1)[:stop]
    upper = leading.shape[1] - 1
    for member in pair["members"]:
        rings = shape.copy()
        anchor = pivot.copy()
        neg = member["side"] == "negX"
        if not neg:
            rings[:, :, 0] = 1 - rings[:, :, 0]
            anchor[0] = 1 - anchor[0]
        paint, uv, cells = _coating(model, views, pair, member, rings, xs[:stop] <= visible, upper)
        edge, charts, hidden = _rim(model, views, member, rings, xs[:stop] <= last_front, upper)
        strips = [(edge, "rim")] * upper + [(paint, "surface")]
        strips += [(trim, "wrap")] * (trailing.shape[1] - 1) + [(underside, "wrap")]
        model.loft(
            member["id"],
            rings,
            anchor,
            strips,
            (trim, "cap_yz"),
            reverse=neg,
            uv_maps={"surface": uv, **charts},
            cells={**cells, **hidden},
        )
