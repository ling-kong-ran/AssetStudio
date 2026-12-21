"""Inset closed annular contours into locally flat loft cells. No loose overlay meshes."""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi


@dataclass
class Patch:
    skip: set = field(default_factory=set)
    faces: list = field(default_factory=list)
    points: list = field(default_factory=list)
    features: list = field(default_factory=list)


def annular_features(rgb, mask):
    """Require nested closed edges plus a directionally lit outer bevel.
    A flat concentric marking does not supply the latter.
    """
    h, w = mask.shape
    if min(h, w) < 48:
        return
    gray = np.uint8(rgb.mean(axis=2))
    edges = cv2.Canny(gray, 22, 55)
    circles = []
    for contour in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(contour) < 24:
            continue
        _, r = cv2.minEnclosingCircle(contour)
        if not 5 < r < min(w, h) * 0.2 or cv2.contourArea(contour) < 0.68 * np.pi * r * r:
            continue
        center, axes, _ = cv2.fitEllipse(contour)
        if min(axes) < 0.84 * max(axes) or min(axes) < 9:
            continue
        circles.append((np.asarray(center), np.mean(axes) * 0.5))
        if len(circles) == 256:
            break
    luminance = gray.astype(np.float32)
    theta = np.arange(64) * 2 * np.pi / 64
    rays = np.array([np.cos(theta), np.sin(theta)])
    for center, inner in circles:
        for other, middle in circles:
            if not 1.16 * inner < middle < 1.85 * inner or np.linalg.norm(other - center) > 0.15 * inner:
                continue
            origin = (center + other) / 2
            radius = np.arange(inner * 0.6, middle * 1.85, 0.5)
            uv = origin[:, None, None] + rays[:, :, None] * radius
            if ndi.map_coordinates(mask, uv[::-1], order=0).mean() < 0.98:
                continue
            luma = ndi.map_coordinates(luminance, uv[::-1], order=1)
            profile = np.median(luma, axis=0)
            band = (radius > middle * 1.12) & (radius < middle * 1.6)
            grad = np.gradient(profile)
            stop = np.argmin(np.where(band, grad, np.inf))
            outer = radius[stop]
            if grad[stop] > -4 or outer - middle < 2:
                continue
            crest = (radius >= middle) & (radius < outer)
            trough = (radius >= inner) & (radius < middle)
            if profile[crest].max() - profile[trough].min() < 22:
                continue
            # Compare the first angular harmonic with the adjacent wall.
            # Exposure steps or a one-sided shadow alone are insufficient.
            outside = radius > outer + 1
            if not outside.any():
                continue
            slope = luma[:, crest].mean(1) - luma[:, outside].mean(1)
            if np.linalg.norm(rays @ slope) / len(theta) < 9 or (slope > 12).mean() < 0.5:
                continue
            yield origin + 0.5, inner, middle, outer
            break


def _boundary(grid, start, end, center, radius):
    """Extract a simple convex-in-angle boundary around the feature."""
    u, v = center
    along = grid[:, start, 0]
    left = np.searchsorted(along, u - radius) - 1
    right = np.searchsorted(along, u + radius)
    if left < 0 or right >= len(grid) or right - left < 2:
        return None
    rows = grid[left : right + 1, start : end + 1, 1]
    before = np.flatnonzero(rows.max(axis=0) < v - radius)
    after = np.flatnonzero(rows.min(axis=0) > v + radius)
    if not len(before) or not len(after):
        return None
    a = start + before[-1]
    b = start + after[0]
    if a >= b:
        return None
    path = (
        [(left, j) for j in range(a, b)]
        + [(i, b) for i in range(left, right)]
        + [(right, j) for j in range(b, a, -1)]
        + [(i, a) for i in range(right, left, -1)]
    )
    cells = {(i, j) for i in range(left, right) for j in range(a, b)}
    return np.array(path), cells


def _insert(boundary, coords, inner, middle, outer):
    # Follow the existing boundary order and refine angular gaps at long
    # straight edges. The outer fan must have the same winding as the chart.
    direction = boundary / np.linalg.norm(boundary, axis=1, keepdims=True)
    angle = np.arctan2(direction[:, 1], direction[:, 0])
    gaps = (angle - np.roll(angle, -1)) % (2 * np.pi)
    if min(gaps) < 1.0e-5 or max(gaps) > np.pi * 0.86 or gaps.sum() > 2 * np.pi + 0.001:
        return None
    lengths = np.ceil(gaps / (np.pi / 14)).astype(int)
    first = np.r_[0, np.cumsum(lengths)]
    angles = np.concatenate([a - g * np.arange(k) / k for a, g, k in zip(angle, gaps, lengths)])
    ray = np.c_[np.cos(angles), np.sin(angles)]
    # Estimate the underlying plane in image pixels, rejecting folds.
    matrix = np.c_[boundary, np.ones(len(boundary))]
    plane = np.linalg.lstsq(matrix, coords, rcond=None)[0]
    if np.max(np.abs(matrix @ plane - coords)) > 0.19 * outer or np.linalg.norm(plane[:2]) > 0.65:
        return None
    count = len(angles)
    faces = []
    n = len(boundary)
    for i, (lo, hi) in enumerate(zip(first, first[1:])):
        j = (i + 1) % n
        # Join at the perpendicular foot, not the angular midpoint. The
        # latter folds triangles on off-centre or long rectangular cells.
        edge = boundary[j] - boundary[i]
        normal = np.array([-edge[1], edge[0]])
        pivot = lo + np.argmax(ray[np.arange(lo, hi + 1) % count] @ normal)
        faces.append([i, j, n + pivot % count])
        for k in range(lo, hi):
            faces.append([i if k < pivot else j, n + (k + 1) % count, n + k])
    profile = [
        (outer, 0.0),
        (0.96 * outer, 0.10),
        (middle + 0.20 * (outer - middle), 0.16),
        (middle, 0.14),
        (middle - 0.23 * (middle - inner), 0.06),
        (inner + 0.18 * (middle - inner), 0.06),
        (inner, 0.13),
        (0.89 * inner, 0.16),
    ]
    points = []
    for layer, (radius, z) in enumerate(profile):
        points.extend(np.c_[radius * ray, z * outer * np.ones(count)])
        first = n + layer * count
        for k in range(count):
            i = first + k
            j = first + (k + 1) % count
            if layer == len(profile) - 1:
                faces.append([i, j, n + len(points)])
            else:
                faces.extend([[i, j, j + count], [i, j + count, i + count]])
    points = np.vstack((points, [0, 0, 0.16 * outer]))
    points[:, 2] += np.c_[points[:, :2], np.ones(len(points))] @ plane
    faces = np.array(faces)
    a, b, c = np.vstack([boundary, points[:, :2]])[faces].transpose(1, 0, 2)
    if np.any(np.linalg.det(np.stack([b - a, c - a], axis=1)) >= -1.0e-6):
        return None
    return points, faces


def relief_patch(rings, first, last, side, fg, dims, materials, cells):
    """Replace only planar wall quads in a single side chart. Keep every
    boundary vertex, and mark the opposite side as inferred in its material.
    """
    patch = Patch()
    h, w = fg.shape
    n = rings.shape[1]
    grid = np.stack([rings[:, :, 1] * w, (1 - rings[:, :, 2]) * h], axis=-1)
    scale = w * dims[0] / dims[1]
    for center, inner, middle, outer in annular_features(side, fg):
        limits = _boundary(grid, first, last, center, outer + 0.25)
        if limits is None:
            continue
        loop, removed = limits
        skip = removed | {(i, n - j) for i, j in removed}
        if any(k in cells or k in patch.skip for k in skip):
            continue
        i, j = loop.T
        offset = (rings[i, j, 0] - 0.5) * scale
        if offset.min() < outer * 0.5:
            continue
        data = _insert(grid[i, j] - center, offset, inner, middle, outer)
        if data is None:
            continue
        pts, faces = data
        if pts[:, 2].max() > 0.5 * scale:
            continue
        patch.skip.update(skip)
        patch.features.append({"center": (center / [w, h]).tolist(), "radiusOverWidth": float(outer / w)})
        for sign, material in zip((1, -1), materials):
            ids = i * n + (j if sign > 0 else (1 - j) % n)
            start = len(rings) * n + len(patch.points)
            vertex = np.r_[ids, start + np.arange(len(pts))]
            patch.points.extend(
                np.c_[
                    0.5 + sign * pts[:, 2] / scale,
                    (pts[:, 0] + center[0]) / w,
                    1 - (pts[:, 1] + center[1]) / h,
                ]
            )
            patch.faces.append(((material, "side"), vertex[faces if sign > 0 else faces[:, ::-1]]))
        if len(patch.features) >= 6:
            break
    return patch
