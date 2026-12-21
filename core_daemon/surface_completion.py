"""Estimate the missing finish behind paired parts in orthographic source views.

Operate on the central material only. Masks and the original observations for
the movable parts remain untouched. Completed pixels are inferred, not observed.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .section_fit import frontal_sections


def _side_mask(fg, pair):
    """Use the independent paint contour and the shift from the top camera."""
    h, w = fg.shape
    member = pair["members"][0]
    bbox = member["bbox01"]
    a, b = bbox["y"]
    c, d = bbox["z"]
    plan = np.asarray(member.get("outline01", []))
    side = np.asarray(pair.get("sideOutline01", []))
    if len(side) < 3 or not (a < b and c < d):
        return None
    left, right = side[:, 0].min(), side[:, 0].max()
    if len(plan) >= 3:
        drift = (left + right - plan[:, 1].min() - plan[:, 1].max()) * 0.5
        if abs(drift) < (b - a) * 0.5:
            a, b = min(a, a + drift), max(b, b + drift)
    region = np.zeros_like(fg, dtype=np.uint8)
    points = side * [w, -h] + [-0.5, h - 0.5]
    # The coating contour can contain small unpainted islands and highlights.
    cv2.fillConvexPoly(region, cv2.convexHull(np.rint(points).astype(np.int32)), 1)
    if pair["shape"] == "rounded":
        # Include the unpainted ends, tapering only outside the observed stripe.
        z = (1 - (np.arange(h) + 0.5) / h - (d + c) / 2) / ((d - c) / 2)
        reach = np.sqrt(np.maximum(0, 1 - z * z))[:, None]
        y = (np.arange(w) + 0.5) / w
        caps = (y >= left - (left - a) * reach) & (y <= right + (b - right) * reach)
        region |= caps & (np.abs(z[:, None]) <= 1)
    else:
        # Allow for exposed trim on a sloping contour. The distal tip can
        # have an unpainted edge much wider than the central colour patch.
        rows = np.nonzero(region.any(axis=1))[0]
        if len(rows) < 3:
            return None
        lo = region.argmax(axis=1)[rows]
        hi = w - 1 - region[:, ::-1].argmax(axis=1)[rows]
        offset = min(0.45 * (b - a), max(0, left - a)) * w
        after = min(0.23 * (b - a), max(0, b - right)) * w
        x = np.arange(w)
        region[rows] |= (x >= lo[:, None] - offset) & (x <= hi[:, None] + after)
    radius = max(1, round(0.045 * min((b - a) * w, (d - c) * h)))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    return cv2.dilate(region, brush).astype(bool) & fg


def _annulus(rgb, fg, bbox):
    """Locate a bilateral near-circular boundary without relying on front hue."""
    h, w = fg.shape
    x = np.mean(bbox["x"]) * w
    y = (1 - np.mean(bbox["z"])) * h
    rx, ry = 0.5 * np.ptp(bbox["x"]) * w, 0.5 * np.ptp(bbox["z"]) * h
    if min(rx, ry) < 4:
        return None
    dx, dy, scale = np.mgrid[-0.26:0.27:0.065, -0.85:0.86:0.065, 0.86:1.17:0.035]
    angles = np.arange(64) * np.pi / 32
    cx = x + rx * dx.ravel()
    cy = y + ry * dy.ravel()
    rad = scale.ravel()[:, None]
    # Bilateral support avoids mistaking a one-sided label for a component.
    scores = []
    for image, mask in ((rgb, fg), (rgb[:, ::-1], fg[:, ::-1])):

        def sample(r):
            rows = (cy[:, None] + ry * r * np.sin(angles) - 0.5).astype(np.float32)
            cols = (cx[:, None] + rx * r * np.cos(angles) - 0.5).astype(np.float32)
            return (
                cv2.remap(image, cols, rows, cv2.INTER_LINEAR).astype(np.float32),
                ndi.map_coordinates(mask, [rows, cols], order=0),
            )

        inner, inside = sample(rad - 0.065)
        outer, outside = sample(rad + 0.065)
        contrast = np.where(outside, np.clip(np.abs(inner - outer).mean(axis=2) / 45, 0, 1), 1)
        scores.append(np.mean(contrast * inside, axis=1))
    support = np.minimum(*scores)
    # Shadow edges and partial highlights can score equally well. In that
    # case prefer the position and diameter seen in the other two views.
    best = int(np.argmax(support - 0.25 * (np.abs(dx.ravel()) + np.abs(rad[:, 0] - 1))))
    if support[best] < max(0.46, 1.28 * np.median(support)):
        return None
    r = rad[best, 0] + 0.08
    xx = np.arange(w) + 0.5
    yy = np.arange(h) + 0.5
    distance = (xx - cx[best]) ** 2 / rx**2 + ((yy[:, None] - cy[best]) / ry) ** 2
    disk = distance <= r * r
    return fg & (disk | disk[:, ::-1])


def _branch(fg, member):
    h, w = fg.shape
    bbox = member["bbox01"]
    start, stop = bbox["x"]
    z = member["pivot01"][2]
    tip = bbox["z"][int(z < np.mean(bbox["z"]))]
    if stop <= start:
        return None
    xs = np.linspace(start, stop, 40)
    shape = frontal_sections(fg, xs, np.linspace(tip, z, len(xs)))
    if shape is None:
        return None
    x = (np.arange(w) + 0.5) / w
    center, half = [np.interp(x, xs, v) for v in shape]
    branch = (
        (x >= start)
        & (x <= stop)
        & (np.abs(1 - (np.arange(h)[:, None] + 0.5) / h - center) <= 1.3 * half + 1 / h)
    )
    return (branch | branch[:, ::-1]) & fg


def _bridge(rgb, known, hole, row, col):
    """Interpolate only between compatible neighbours on opposite sides."""
    x = np.arange(known.shape[1], dtype=np.int32)
    left = np.maximum.accumulate(np.where(hole, -1, x), axis=1)[row, col]
    right = np.minimum.accumulate(np.where(hole, len(x), x)[:, ::-1], axis=1)[row, len(x) - 1 - col]
    good = (left >= 0) & (right < len(x))
    # Stop at a background gap, even when a different foreground island
    # would provide a conveniently matching colour in the same scanline.
    left, right = np.maximum(0, left), np.minimum(len(x) - 1, right)
    good &= known[row, left] & known[row, right]
    a = rgb[row, left]
    b = rgb[row, right]
    fraction = (col - left).astype(np.float32) / np.maximum(1, right - left).astype(np.float32)
    level = a + (b - a) * fraction[..., None]
    difference = np.mean(np.abs(a - b), axis=1)
    # A fine marking entering and exiting the hole should win over a
    # featureless orthogonal background. Require matching changes on both
    # sides so an isolated highlight cannot be spread across the hole.
    radius = np.clip((right - left) // 12, 1, 8)
    detail = np.zeros(len(row), np.float32)
    for sign in (-1, 1):
        adjacent = np.clip(row + sign * radius, 0, len(known) - 1)
        da = rgb[adjacent, left] - a
        db = rgb[adjacent, right] - b
        agree = known[adjacent, left] & known[adjacent, right]
        contrast = np.clip((da * db).mean(axis=1) / 1600, 0, 1)
        detail = np.maximum(detail, contrast * agree)
    return level, good * (1 + 15 * detail) / (1 + (difference / 12) ** 2)


def _fill(rgb, fg, occluded):
    """Extend coherent bands and fall back to 2D multiscale diffusion elsewhere."""
    hole = occluded & fg
    known = fg & ~hole
    stats = {"completedPixels": 0, "foregroundPct": 0.0, "regions": 0}
    if not hole.any() or known.sum() < max(8, 0.15 * fg.sum()):
        return rgb.copy(), stats
    # Normalised filtering never includes the background or another
    # occluded component. Coarse scales carry the estimate across wide gaps.
    pixels = rgb.astype(np.float32)
    initial = np.dstack([pixels * known[..., None], known.astype(np.float32)])
    layers = [initial]
    while max(layers[-1].shape[:2]) > 2:
        layers.append(cv2.pyrDown(layers[-1]))
    estimate = np.broadcast_to(pixels[known].mean(axis=0), layers[-1].shape[:2] + (3,)).copy()
    for layer in reversed(layers):
        z = layer[:, :, 3:]
        estimate = cv2.resize(estimate, layer.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        estimate = (layer[:, :, :3] + 0.08 * estimate) / (z + 0.08)
        estimate = cv2.GaussianBlur(estimate, (5, 5), 1)
    del initial, layers
    rows, cols = np.where(hole)
    horizontal, wx = _bridge(pixels, known, hole, rows, cols)
    vertical, wy = _bridge(pixels.transpose(1, 0, 2), known.T, hole.T, cols, rows)
    # A single reliable continuation can preserve a sharp stripe. Competing
    # or missing supports call for progressively more diffusion.
    wd = np.maximum(0, 1 - np.maximum(wx, wy)) ** 2
    mix = horizontal * wx[..., None] + vertical * wy[..., None] + estimate[hole] * wd[..., None]
    mix /= (wx + wy + wd)[..., None]
    result = rgb.copy()
    result[hole] = np.rint(np.clip(mix, 0, 255)).astype(np.uint8)
    stats.update(
        completedPixels=int(hole.sum()),
        foregroundPct=round(float(100 * hole.sum() / fg.sum()), 2),
        regions=int(ndi.label(hole)[1]),
    )
    return result, stats


def complete_shell(side, side_fg, front, front_fg, pairs):
    """Return side and front finishes plus a compact source-pixel diagnostic."""
    right = np.zeros_like(side_fg, dtype=bool)
    face = np.zeros_like(front_fg, dtype=bool)
    for pair in pairs:
        if pair.get("confidence", 0) < 0.68 or pair.get("shape") not in ("rounded", "tapered"):
            continue
        member = pair["members"][0]
        lateral = _side_mask(side_fg, pair)
        if lateral is not None:
            right |= lateral
        frontal = (
            _annulus(front, front_fg, member["bbox01"])
            if pair["shape"] == "rounded"
            else _branch(front_fg, member)
        )
        if frontal is not None:
            face |= frontal
    side, side_stats = _fill(side, side_fg, right)
    front, front_stats = _fill(front, front_fg, face)
    return side, front, {"method": "contour_guided_completion", "right": side_stats, "front": front_stats}
