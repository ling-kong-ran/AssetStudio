"""Resolve co-oriented, overlapping faces before fitting a procedural member.

Coincident layers can produce perfectly black pixels in a ray tracer even when
their UVs and normals are valid. Compare actual facets, not the convex hull of
an entire end cap (which can contain holes, insets and disconnected patches).
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

# Limit work on deliberately overlapping arrays. Unresolved surfaces are left
# as modelled, never removed, moved apart at random or hidden on export.
_MAX_PAIRS = 65536
_MAX_TESTS = 131072


def _planes(shells, unit):
    """Return the coplanar face groups shared by at least two shells."""
    q = np.concatenate([s.points[s.faces] for s in shells]) / unit
    owner = np.repeat(np.arange(len(shells)), [len(s.faces) for s in shells])
    n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    area = np.linalg.norm(n, axis=1)
    n /= np.maximum(area, 1e-30)[:, None]
    depth = np.einsum("ij,ikj->ik", n, q)
    good = np.flatnonzero((area > 1e-12) & (np.ptp(depth, axis=1) < 1e-7))
    if not len(good):
        return
    # Keep normal signs. Two parts seated face to face must stay in contact.
    keys = np.column_stack((np.rint(n[good] * 1e6), np.rint(depth[good, 0] * 1e6))).astype(np.int64)
    order = np.lexsort((owner[good], *keys.T))
    bounds = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)), len(order)]
    ids = good[order]
    first, last = bounds[:-1], bounds[1:]
    shared = owner[ids[first]] != owner[ids[last - 1]]
    for a, b in zip(first[shared], last[shared]):
        rows = ids[a:b]
        normal = n[rows[0]]
        axes = [i for i in range(3) if i != np.argmax(abs(normal))]
        yield normal, owner[rows], np.ascontiguousarray(q[rows][:, :, axes], dtype=np.float32)


def _overlap(a, b):
    # Split along the exported diagonal so concave quads work as well.
    for ta in (a[:3], a[[0, 2, 3]]):
        for tb in (b[:3], b[[0, 2, 3]]):
            area, _ = cv2.intersectConvexConvex(ta, tb)
            if area > 1e-11:
                return True
    return False


def _layers(shells, unit):
    tests = pairs = 0
    # A smaller volume is normally the skin over a chassis. Detail and
    # authoring order break ties deterministically for equal-sized panels.
    priority = [(-np.prod(np.ptp(s.points, axis=0)), s.detail, i) for i, s in enumerate(shells)]
    for normal, owner, xy in _planes(shells, unit):
        low, high = xy.min(axis=1), xy.max(axis=1)
        axis = np.argmax(np.ptp(low, axis=0))
        order = np.argsort(low[:, axis], kind="stable")
        starts = low[order, axis]
        stops = np.searchsorted(starts, high[order, axis] - 1e-7)
        graph = {}
        checked = set()
        for t, i in enumerate(order):
            rows = order[t + 1 : stops[t]]
            if not len(rows):
                continue
            pairs += len(rows)
            if pairs > _MAX_PAIRS:
                return
            other = 1 - axis
            valid = ((owner[rows] != owner[i]) & (low[rows, other] < high[i, other] - 1e-7)
                     & (high[rows, other] > low[i, other] + 1e-7))
            for j in rows[valid]:
                a, b = sorted((owner[i], owner[j]), key=priority.__getitem__)
                if (a, b) in checked:
                    continue
                tests += 1
                if tests > _MAX_TESTS:
                    return
                if _overlap(xy[i], xy[j]):
                    graph.setdefault(b, set()).add(a)
                    checked.add((a, b))
        if graph:
            yield normal, graph, priority


def separate(shells, size):
    """Raise flush detail by a bounded physical relief, retaining its back.

    A whole-shell affine transform preserves flat faces, manifold topology,
    cut-outs and local phase. The regular fitting pass restores the contract
    envelope and derives new UV chart lengths from the final geometry.
    """
    if len(shells) < 2:
        return shells
    unit = float(max(size))
    shifts = {}
    for normal, graph, priority in _layers(shells, unit):
        height = {}
        for i in sorted(graph, key=priority.__getitem__):
            p = shells[i].points
            along = p @ normal
            depth = np.ptp(along)
            if depth < unit * 1e-5:
                continue
            backing = max(height.get(j, 0.0) for j in graph[i])
            offset = min(backing + unit * 1e-4, unit * 5e-4, depth * 0.035)
            if offset <= backing:
                continue
            height[i] = offset
            shifts.setdefault(i, []).append((normal, offset, along.min(), depth))
    result = list(shells)
    for i, layers in shifts.items():
        p = shells[i].points
        delta = np.zeros_like(p)
        for n, offset, low, depth in layers:
            delta += ((p @ n - low) * (offset / depth))[:, None] * n
        # Coincident facets of round or repeated profiles may contribute
        # many directions. Bound the combined displacement and strain.
        limit = max(1.0, sum(v / d for _, v, _, d in layers) / 0.09,
                    np.linalg.norm(delta, axis=1).max() / (unit * 6e-4))
        result[i] = replace(shells[i], points=p + delta / limit)
    return result
