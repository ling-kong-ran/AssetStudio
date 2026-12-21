"""Constrain hard-surface transitions using independent silhouette and edge evidence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


def weighted_normals(points, faces):
    """Accumulate corner angles with a bounded bias towards broad faces.

    Uniform triangle votes turn a narrow bevel into a large lighting gradient
    across an adjacent plane, and give diagonally split strips a visible twist.
    """
    tri = points[faces]
    edges = np.roll(tri, -1, axis=1) - tri
    area = np.cross(edges[:, 0], edges[:, 1])
    size = np.linalg.norm(area, axis=1)
    unit = area / np.maximum(size[:, None], 1.0e-20)
    angles = np.arctan2(size[:, None], -np.einsum("ijk,ijk->ij", edges, np.roll(edges, 1, axis=1)))
    largest = np.zeros(len(points))
    np.maximum.at(largest, faces, size[:, None])
    weight = np.sqrt(np.maximum(size[:, None], 1.0e-20) / np.maximum(largest[faces], 1.0e-20))
    total = np.zeros_like(points, dtype=float)
    np.add.at(total, faces, unit[:, None, :] * (angles * np.maximum(0.06, weight))[..., None])
    length = np.linalg.norm(total, axis=1)
    return total / np.maximum(length[:, None], 1.0e-20), length


def _ridges(gray, vertical, run, ys, low, high, scale, length):
    """Look for narrow, repeated highlights flanked by two darker strips.

    A change in the *median* alone could be an oblique shadow crossing
    the region. Require the responses to persist in the same columns.
    """
    rows = (vertical >= low + 0.18 * (high - low)) & (vertical <= high - 0.08 * (high - low))
    band = gray[rows]
    if len(band) < 5:
        return ()
    support = np.median(band, axis=0)
    radius = max(3, round((high - low) * scale * 0.30))
    baseline = ndi.median_filter(support, 2 * radius + 1)
    strength = support - baseline
    noise = np.median(np.abs(strength))
    peaks = np.flatnonzero(
        (strength == ndi.maximum_filter1d(strength, 2 * radius + 1)) & (strength > max(24, 6 * noise))
    )
    ridges = []
    seen = set()
    for k in peaks:
        if k < radius or k >= len(ys) - radius or not run[k - radius : k + radius + 1].all():
            continue
        contrast = band[:, k] - np.maximum(band[:, k - radius], band[:, k + radius])
        if (contrast > 18).mean() < 0.6:
            continue
        above = strength > max(12, strength[k] * 0.45)
        a = b = k
        while a > 0 and above[a - 1]:
            a -= 1
        while b + 1 < len(above) and above[b + 1]:
            b += 1
        if (a, b) in seen or not 2 <= b - a + 1 < radius:
            continue
        seen.add((a, b))
        # A vertical marking continues down the next plane. A support
        # terminates at the break, usually with a cast shadow at its foot.
        below = gray[(vertical > high + 0.12 * (high - low)) & (vertical < high + 0.42 * (high - low))]
        if not len(below):
            continue
        difference = np.median(below[:, k] - below[:, [k - radius, k + radius]].mean(axis=1))
        if abs(difference) > 0.45 * strength[k] or (
            abs(difference) > 26 and abs(np.median(below[:, k]) - support[k]) < 12
        ):
            continue
        ridges.append((float((ys[a] + ys[b]) * 0.5), float((b - a + 1) / length)))
    if not 2 <= len(ridges) <= 12:
        return ()
    sizes = np.asarray([size for _, size in ridges])
    if sizes.max() > 2.75 * sizes.min():
        return ()
    return tuple(ridges)


@dataclass(frozen=True)
class Ledge:
    # Heights are local fractions measured downwards between the two
    # silhouettes. The remaining coordinates refer to the long image axis.
    start: float
    rise: float
    crest: float
    foot: float
    ridges: tuple

    def levels(self):
        a, b, c, d = self.start, self.rise, self.crest, self.foot
        e = min(0.012, 0.17 * (c - b), 0.20 * (d - c), 0.10 * (b - a))
        # Sparse support loops leave the intervening surfaces planar.
        depth = np.array(
            [a - e, a + e, a + (b - a) * 0.25, b - e, b, b + e, c - e, c, c + e, d - e, d, d + e]
        )
        amount = np.array([0, 0, 0, 0, 0.015, 0.075, 0.94, 0.99, 1, 1, 0.94, 0])
        return np.r_[depth, d + (1 - d) * np.array([0.2, 0.46, 0.68, 0.84, 0.95, 1])], np.r_[
            amount, np.zeros(6)
        ]

    def stations(self, ys):
        if not self.ridges:
            return ys
        samples = list(ys)
        for center, width in self.ridges:
            # Keep a short planar face and bevel both sides. Replace
            # accidental near-coincident stations, never alter the endpoints.
            half = 0.5 * width
            samples = [y for y in samples if abs(y - center) > 1.85 * half or y in (0, 1)]
            samples.extend(center + half * np.array([-1.55, -1.28, -0.72, 0.72, 1.28, 1.55]))
        return np.unique(samples)

    def section(self, y, depth, amount):
        if not self.ridges:
            return amount
        weight = max(
            np.interp(abs(y - center) / width, [0.36, 0.64, 0.775], [1, 0.08, 0])
            for center, width in self.ridges
        )
        if not weight:
            return amount
        a, b, c = self.start, self.rise, self.crest
        ramp = np.interp(depth, [a, a + 0.25 * (b - a), b, c], [0, 0.09, 0.85, 0.97], right=0.0)
        return np.maximum(amount, ramp * weight)


def find_ledge(side, ys, ceiling, height, shoulder, pairs):
    """A highlight alone is not evidence. Require a measured lateral
    extension and consistent edges across a continuous unoccluded interval.
    """
    h, w = side.shape[:2]
    if min(h, w) < 64 or shoulder.max() < 0.012:
        return None
    x = (np.arange(w) + 0.5) / w
    thickness = np.interp(x, ys, height)
    clear = np.interp(x, ys, shoulder) > 0.25 * shoulder.max()
    for pair in pairs:
        if pair["shape"] == "rounded":
            left, right = pair["members"][0]["bbox01"]["y"]
            clear &= (x < left) | (x > right)
    segments = np.flatnonzero(np.diff(np.r_[False, clear, False])).reshape(-1, 2)
    if not len(segments):
        return None
    left, right = max(segments, key=lambda pair: pair[1] - pair[0])
    if right - left < max(24, 0.10 * w):
        return None
    run = np.arange(left, right)
    cols = x[run]
    scale = np.median(thickness[run]) * h
    if scale < 32:
        return None
    z = np.linspace(0.06, 0.9, min(240, max(60, round(scale))))
    rows = (1 - np.interp(cols, ys, ceiling) + z[:, None] * thickness[run]) * h - 0.5
    gray = ndi.map_coordinates(side.mean(axis=2), [rows, np.broadcast_to(run, rows.shape)], order=1)
    grad = np.gradient(ndi.gaussian_filter1d(gray, 1.25, axis=0), axis=0)
    response = np.median(grad, axis=1)
    valid = np.mean((grad * np.sign(response[:, None])) > 1, axis=1) > 0.57
    peaks = np.flatnonzero(
        valid
        & (abs(response) == ndi.maximum_filter1d(abs(response), 5))
        & (abs(response) > max(3.0, 3.5 * np.median(abs(response))))
    )
    best = None
    confidence = 0.0
    for b in peaks[response[peaks] > 0]:
        after = peaks[(z[peaks] > z[b] + 0.045) & (z[peaks] < z[b] + 0.26) & (response[peaks] < 0)]
        before = peaks[(z[peaks] < z[b] - 0.07) & (z[peaks] > max(0.1, z[b] - 0.35)) & (response[peaks] < 0)]
        if not len(before) or not len(after):
            continue
        a = before[-1]
        c = after[0]
        following = after[(z[after] > z[c] + 0.025) & (z[after] < z[c] + 0.12)]
        if not len(following):
            continue
        d = following[0]
        if z[d] > 0.83:
            continue
        # The bright facet must close in two stages (edge, return).
        # This rejects isolated painted stripes on an otherwise flat wall.
        score = min(response[b], -response[c], -response[d], -response[a])
        if score <= confidence:
            continue
        levels = np.median(gray, axis=1)
        if levels[(b + c) // 2] - max(levels[(a + b) // 2], levels[d]) < 24:
            continue
        confidence = score
        ribs = _ridges(gray, z, clear[run], cols, z[a], z[b], scale, w)
        best = Ledge(*map(float, z[[a, b, c, d]]), ribs)
    return best
