"""Bounded corrections with pixel support in foreground-relative image coordinates."""

import numpy as np
from scipy import ndimage as ndi


def transverse_bands(top, radius, span):
    """Detect narrow relief on a recessed plane. A single paint transition or
    a pair of uniformly dark seams without two light shoulders is insufficient.
    The height, unlike the boundaries, cannot be measured in this projection.
    """
    h, w = top.shape[:2]
    if w < 96:
        return []
    luminance = top.astype(np.float32).mean(axis=2)
    cols = np.arange(w)
    rows = (h * (0.5 + radius * np.linspace(-0.82, 0.82, 39)[:, None])).astype(int)
    sample = luminance[rows.clip(0, h - 1), cols]
    profile = np.median(sample, axis=0)
    width = max(2, round(w * 0.005))
    contrast = ndi.median_filter(profile, size=6 * width + 1) - profile
    lows = np.flatnonzero(
        (profile == ndi.minimum_filter1d(profile, 2 * width + 1))
        & (contrast > 16)
        & (radius * h > 9)
        & (cols > span[0] * w + 4 * width)
        & (cols < span[1] * w - 4 * width)
    )
    result = []
    for a, b in zip(lows, lows[1:]):
        gap = b - a
        if not max(7, 2 * width) <= gap <= min(w * 0.075, h * radius[a] * 0.6):
            continue
        left = sample[:, a - 3 * width : a - width].mean(axis=1)
        right = sample[:, b + width + 1 : b + 3 * width + 1].mean(axis=1)
        mid = (a + b) // 2
        crown = sample[:, mid - 1 : mid + 2].mean(axis=1)
        support = (left - sample[:, a] > 12) & (right - sample[:, b] > 12)
        for outside, shoulder in ((left, sample[:, a + 1 : mid]), (right, sample[:, mid + 1 : b])):
            peak = shoulder.max(axis=1)
            support &= (peak > outside + 8) & (peak > crown + 5)
        if support.mean() < 0.65 or min(np.mean(section) for section in np.array_split(support, 3)) < 0.48:
            continue
        start, end = (a + 0.5) / w, (b + 0.5) / w
        if result and start - result[-1]["end"] < 2 / w:
            continue
        result.append({"start": float(start), "end": float(end), "support": round(float(support.mean()), 3)})
    return result[:12]


def detail_grid(ys, bands, zones):
    """Keep the current support rings and add subpixel-separated local samples."""
    ys = np.asarray(ys)
    extra = []
    for band in bands:
        a, b = band["start"], band["end"]
        extra.extend(a + (b - a) * np.array([0, 0.09, 0.19, 0.81, 0.91, 1]))
    mid = (ys[1:] + ys[:-1]) * 0.5
    for lo, hi in zones:
        extra.extend(mid[(mid > lo) & (mid < hi)])
    if not extra:
        return ys
    for v in extra:
        if np.min(np.abs(ys - v)) > 0.035 / len(ys):
            ys = np.append(ys, v)
    return np.sort(ys)


def band_height(y, bands):
    for band in bands:
        start, end = band["start"], band["end"]
        if start <= y <= end:
            x = min(y - start, end - y) / (end - start)
            return float(np.interp(x, [0, 0.09, 0.19], [0, 0.82, 1]))
    return 0.0


def longitudinal_zones(regions, top_y, flip):
    zones = []
    for region in regions:
        x, y, xx, yy = region["bbox01"]
        if region["view"] == "top":
            a, b, rev = (x, xx, flip[0]) if top_y else (y, yy, not flip[1])
            if rev:
                a, b = 1 - b, 1 - a
        elif region["view"] == "right":
            a, b = x, xx
        else:
            continue
        zones.append((max(0, a - 0.015), min(1, b + 0.015)))
    return zones[:5]


def restore_corners(verts, raw, quads, camera, regions):
    """Locally undo smoothing within reported geometry errors. Cap displacement
    in voxels and keep the two triangulations of each quad positively oriented.
    """
    from .multiview_glb import _VIEWS
    from .surface_fit import _unsafe_faces

    weight = np.zeros(len(verts))
    for item in regions[:12]:
        view = item["view"]
        if item["issue"] not in {"silhouette_missing", "silhouette_excess", "geometry_edge_missing"}:
            continue
        if view not in camera["scales"] or view not in _VIEWS:
            continue
        _, _, u, v = _VIEWS[view]
        if view in ("top", "bottom"):
            if camera["top_y_horiz"]:
                u, v = 2, 1 if view == "top" else -1
            fu, fv = camera["flip_top"]
            u, v = -u if fu else u, -v if fv else v
        x0, x1, y0, y1 = camera["bbs"][view]
        xy = verts[:, [abs(u) - 1, abs(v) - 1]] * np.sign([u, v]) * camera["scales"][view]
        unit = xy / [x1 - x0, y1 - y0] + 0.5
        box = np.asarray(item["bbox01"])
        d = np.maximum(box[:2] - unit, unit - box[2:]).max(axis=1)
        weight = np.maximum(weight, np.clip(1 - d / 0.035, 0, 1))
    step = raw - verts
    length = np.linalg.norm(step, axis=1)
    step = step * (weight * np.minimum(0.72, 0.32 * camera["vox"] / np.maximum(1e-12, length)))[:, None]
    for _ in range(6):
        candidate = (verts + step).astype(verts.dtype)
        bad = _unsafe_faces(verts, candidate, quads)
        if not bad.any():
            return candidate, int(np.count_nonzero(np.any(candidate != verts, axis=1)))
        step[quads[bad].ravel()] = 0
    return verts, 0
