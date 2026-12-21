"""Conservative separation checks for assembled static meshes in world metres."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .delivery_audit import _geometry, _instances
from .motion_edit import _load_glb


def _support_points(points):
    # A projection extreme is always on the convex hull. Fall back to the full
    # set for thin parts, or when building a hull could dominate the audit.
    if 48 < len(points) < 100_000:
        try:
            return points[ConvexHull(points).vertices]
        except QhullError:
            pass
    return points


def _closest_simplex(vertices):
    """Project the origin onto a face, an edge, a vertex or the tetrahedron."""
    best = float("inf")
    for n in range(1, min(4, len(vertices)) + 1):
        for subset in combinations(vertices, n):
            base = subset[0]
            if n > 1:
                d = np.asarray(subset[1:]) - base
                weights = np.linalg.lstsq(d.T, -base, rcond=None)[0]
                if weights.min() < 0 or weights.sum() > 1:
                    continue
                candidate = base + weights @ d
            else:
                candidate = base
            norm2 = candidate @ candidate
            if norm2 < best:
                best, point, active = norm2, candidate, subset
    return point, list(active)


def _separation(a, b):
    """Find a separating plane. Positive values prove a gap, zero is inconclusive.

    Iterate toward the point of the Minkowski difference closest to the origin.
    A projection lower bound remains valid even if convergence is slow. Never
    report an estimated distance between sampled vertices as proof of a gap.
    """
    point = (a.min(0) + a.max(0) - b.min(0) - b.max(0)) / 2
    best = 0.0
    vertices = []
    for _ in range(32):
        upper = float(np.linalg.norm(point))
        if upper - best < 1e-7:
            break
        v = a[np.argmin(a @ point)] - b[np.argmax(b @ point)]
        best = max(best, float(point @ v) / upper)
        if upper - best < 1e-7:
            break
        point, vertices = _closest_simplex(vertices + [v])
    return max(0.0, best - 1e-7)


def inspect_contacts(path, tolerance):
    """Report connected groups not proven apart. Containment and concavities
    require visual inspection, even if every part is in the same group."""
    doc = _load_glb(path)
    names, clouds = [], []
    for _, node, world, _ in _instances(doc.gltf):
        samples = []
        for prim in doc.gltf["meshes"][node["mesh"]]["primitives"]:
            points, faces = _geometry(doc, prim, world)
            samples.append(points[np.unique(faces)])
        names.append(node["name"])
        clouds.append(_support_points(np.vstack(samples)))
    low = np.array([v.min(0) for v in clouds])
    high = np.array([v.max(0) for v in clouds])
    gaps = np.linalg.norm(np.maximum(0, np.maximum(low[:, None] - high, low - high[:, None])), axis=2)
    # Test near neighbours first; distant boxes have a guaranteed lower bound.
    np.fill_diagonal(gaps, np.inf)
    for i in range(len(names)):
        for j in range(i):
            if gaps[i, j] <= tolerance:
                gaps[i, j] = gaps[j, i] = max(gaps[i, j], _separation(clouds[i], clouds[j]))
    groups = []
    unseen = set(range(len(names)))
    while unseen:
        stack = [min(unseen)]
        group = []
        while stack:
            i = stack.pop()
            if i in unseen:
                unseen.remove(i)
                group.append(names[i])
                stack.extend(int(j) for j in np.flatnonzero(gaps[i] <= tolerance) if j in unseen)
        groups.append(sorted(group))
    return dict(
        groups=groups,
        toleranceM=tolerance,
        lowerBoundM={name: round(float(gaps[i].min()), 7) for i, name in enumerate(names) if len(names) > 1},
        certainty="Only positive separation proves disconnection. A shared group does not prove contact.",
    )
