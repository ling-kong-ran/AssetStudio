"""Section sampling in the part's local frame, before bending or assembly."""

from __future__ import annotations

import math

import numpy as np


def sample(rows, *, smooth, high, simplify, sides=1, stations=None):
    """Interpolate dimensions, centre and heading, keeping each authored section.

    A shape-preserving cubic has no new width or depth extrema. Use local
    chord error rather than redistributing a fixed number of rings. Thin
    necks and changes of direction retain their own control sections.
    For a sweep, `stations` are also required positions (corners of the
    path). Subdivide between them, so a corner cannot coincide almost but
    not quite with a sample, creating a sliver or a welded edge on export.
    `sides`: the vertices of a section, to refuse a loft that is too big before it is made.
    """
    from scipy.interpolate import PchipInterpolator

    from .solid_model import room

    data = np.array(rows, float)
    z, controls = data[:, 0], data[:, 1:]
    if np.any(np.diff(z) <= 0):
        raise ValueError("ring heights must increase")
    cubic = PchipInterpolator(z, controls) if smooth and len(rows) >= 3 else None
    limit = 8.0 if high else (12., 15., 18., 22., 25.)[min(simplify, 4)]
    tolerance = .22 if high else (.6, 1., 1.6, 2.8, 4.)[min(simplify, 4)]
    result = [data[0]]
    for i, step in enumerate(np.diff(z)):
        a, b = controls[i], controls[i + 1]
        count = max(1, math.ceil(abs(b[-1] - a[-1]) / limit))
        if cubic is not None:
            # On a cubic interval the second derivative is affine, so its
            # maximum magnitude is attained at one of the two ends.
            left = 2.0 * cubic.c[1, i]
            right = left + 6.0 * step * cubic.c[0, i]
            acceleration = np.maximum(abs(left), abs(right))
            error = step * step * np.max(acceleration) / 8.
            count = max(count, min(12, math.ceil(math.sqrt(error / tolerance))))
            # Bound the largest angular step even on a steep cubic tangent.
            count = max(count, math.ceil(abs(b[-1] - a[-1]) * 2 / limit))
        if stations is None:
            room((len(result) + count) * sides, "this loft with the sections that its roll and curve need")
            for j in range(1, count):
                h = z[i] + step * j / count
                value = cubic(h) if cubic is not None else a + (b - a) * j / count
                result.append(np.r_[h, value])
        else:
            left = np.searchsorted(stations, z[i], side="right")
            right = np.searchsorted(stations, z[i + 1])
            edges = np.r_[z[i], stations[left:right], z[i + 1]]
            counts = np.maximum(1, np.ceil(count * np.diff(edges) / step - 1.e-12)).astype(int)
            room((len(result) + int(counts.sum())) * sides, "this sweep with its path and sections")
            for lo, hi, n in zip(edges[:-1], edges[1:], counts):
                for j in range(n):
                    if j == 0 and lo == z[i]:
                        continue
                    h = lo + (hi - lo) * j / n
                    value = cubic(h) if cubic is not None else a + (b - a) * (h - z[i]) / step
                    result.append(np.r_[h, value])
        result.append(data[i + 1])
    return result


def paired(first, last):
    """Validate a consistent, convex correspondence for two free contours."""
    from .solid_model import _concave, _cross

    if first.shape != last.shape or _concave(first) or _concave(last):
        raise ValueError("endOutline needs matching convex contours with equal vertex counts")
    # A pair of edge vectors interpolates linearly, so its signed turn is
    # quadratic. Test the minimum between the keys too, not just the keys.
    u, v = (np.roll(p, -1, axis=0) - p for p in (first, last))
    if ((u * v).sum(axis=1) <= 0).any():
        raise ValueError("endOutline must start at the corresponding corner and follow perimeter order")
    d = v - u
    du, dd = np.roll(u, -1, axis=0), np.roll(d, -1, axis=0)
    a, b, c = _cross(d, dd), _cross(u, dd) + _cross(d, du), _cross(u, du)
    at = np.clip(-b / np.where(a > 0, 2 * a, 1), 0., 1.)
    if np.any((a > 0) & ((a * at + b) * at + c < -1.e-10 * np.ptp(first, axis=0).prod())):
        raise ValueError("endOutline would fold between the two contours")


def build(opt, scale, length, outline, cross, high, simplify):
    from .solid_model import _outline, _vec

    if opt.get("interpolate", "linear") not in ("linear", "smooth"):
        raise ValueError("interpolate must be linear or smooth")
    rows = []
    for row in opt["rings"]:
        if not isinstance(row, list) or len(row) not in (2, 3, 5, 6):
            raise ValueError("ring needs [height,width,depth?,du?,dv?,roll?]")
        raw = _vec(row, len(row), "ring")
        h, width = raw[:2]
        depth = raw[2] if len(raw) >= 3 else width
        if min(width, depth) <= 0:
            raise ValueError("ring width and depth must be above 0: a section without area has no walls. A point is a small flat tip")
        du, dv = raw[3:5] if len(row) >= 5 else (0, 0)
        roll = raw[5] if len(row) == 6 else 0
        rows.append([h, width, depth, du, dv, roll])
    end = None
    if "endOutline" in opt:
        if outline is None:
            raise ValueError("endOutline requires an initial outline")
        end = _outline(opt["endOutline"], scale)
        paired(outline, end)
    result = []
    sides = len(cross(*scale) if end is None else outline)
    sections = sample(rows, smooth=opt.get("interpolate") == "smooth", high=high, simplify=simplify, sides=sides)
    for h, width, depth, du, dv, roll in sections:
        if end is None:
            xy = cross(*(scale * [width, depth] / 100))
        else:
            fraction = (h - rows[0][0]) / (rows[-1][0] - rows[0][0])
            xy = (outline + (end - outline) * fraction) * [width, depth] / 100
        if roll:
            angle = np.deg2rad(roll)
            c, s = np.cos(angle), np.sin(angle)
            xy = xy @ np.array([[c, s], [-s, c]])
        xy += np.array([du, dv]) * scale / 100
        result.append(np.column_stack([xy, np.full(len(xy), h * length / 100)]))
    return result
