"""Fit a single connected static frame when adjacent hull merges exhaust the piece budget.

The usual splitter and nearest-neighbour merge remain conservative. Only an explicitly
rigid frame can use the game's collision skin. Moving bodies, their pivots, and the
original visual mesh are never edited. Re-evaluate both signed errors as solids.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from .workflow import procs


def witnesses(pieces):
    samples = []
    for piece in pieces:
        if not piece.get("rigidGroup"):
            hull = piece["hullWorld"]
            centre = hull.mean(0)
            samples.extend([piece["worldMatrix"][:3, 3], centre])
            samples.extend(centre + (hull - centre) * 0.75)
    return np.array(samples, dtype=float).reshape(-1, 3)


def _planes(points):
    planes = ConvexHull(points).equations
    return planes[np.unique(np.rint(planes * 1.0e7), axis=0, return_index=True)[1]]


def _outside(points, planes):
    return np.max(points @ planes[:, :3].T + planes[:, 3], axis=1)


def _protected_hull(xyz, blocked, skin, max_vertices, max_faces):
    """Clip at required separating planes before adding optional support planes."""
    # Euler bound for a convex polyhedron with planar polygon faces.
    limit = min((max_vertices + 4) // 2, max_faces)
    if limit < 10:
        return None
    lo, hi = xyz.min(0), xyz.max(0)
    size = np.max(hi - lo)
    pad = size * 2.0e-6
    if size <= 0 or (hi - lo).min() < pad:
        return None
    blocked = blocked[((blocked >= lo - pad * 2) & (blocked <= hi + pad * 2)).all(1)]
    h = _planes(xyz)
    centre = xyz.mean(0)
    planes = np.c_[np.r_[np.eye(3), -np.eye(3)], -np.r_[hi, -lo] - pad]
    if len(blocked):
        # Separate the deepest uncovered witness first. A single plane
        # normally excludes many neighbouring samples of the same joint.
        if len(blocked) * len(h) > 4_000_000:
            return None
        signed = blocked @ h[:, :3].T + h[:, 3]
        far = signed.max(1)
        if far.min() < -skin + pad * 3:
            return None
        active = np.arange(len(blocked))
        while len(active):
            d = signed[active]
            k = far[active].argmin()
            depth = max(0, -far[active[k]]) + pad
            slack = depth + min(0.025 * size, (skin - depth) * 0.10)
            options = np.flatnonzero(d[k] > pad - slack)
            if not len(options) or len(planes) >= limit - 2:
                return None
            cuts = np.maximum(-d[k, options] + pad, 0.0)
            count = (d[:, options] + cuts >= pad * 0.99).sum(0)
            win = np.argmax(count / (1 + np.maximum(0.0, cuts - depth) / (0.002 * size)))
            index = options[win]
            plane = h[index].copy()
            plane[3] += cuts[win]
            planes = np.vstack([planes, plane])
            active = active[d[:, index] + cuts[win] < pad * 0.99]
    if np.max(planes[:, :3] @ centre + planes[:, 3]) >= -pad:
        return None
    while True:
        raw = HalfspaceIntersection(planes, centre).intersections
        if len(planes) >= limit:
            break
        dist = np.maximum(0, raw @ h[:, :3].T + h[:, 3])
        cost = np.einsum("ij,ij->j", dist, dist)
        index = int(cost.argmax())
        if cost[index] < size * size * 1.0e-8:
            break
        planes = np.vstack([planes, h[index] - [0.0, 0.0, 0.0, pad]])
    hull = ConvexHull(raw)
    unique = _planes(raw)
    if len(hull.vertices) > max_vertices or len(unique) > max_faces:
        return None
    if len(blocked) and np.min(_outside(blocked, hull.equations)) < -pad:
        return None
    gap = max(0.0, float(_outside(xyz, hull.equations).max()))
    if gap > skin:
        return None
    return raw[hull.vertices], float(hull.volume), gap


def _partitions(parts, probes, span, skin, budget):
    """Bounded saturation-order colouring. A set of pairwise safe merges
    is only a proposal. Recompute its envelope as a whole on every extension.
    """
    n = len(parts)
    support = [p["support"] for p in parts]
    volumes = [p["hullVol"] for p in parts]
    low = np.array([p.min(0) for p in support])
    high = np.array([p.max(0) for p in support])
    gap = np.linalg.norm(
        np.maximum(0.0, np.maximum(low[:, None], low[None, :]) - np.minimum(high[:, None], high[None, :])), axis=2
    )
    reached = {0}
    while True:
        adjacent = set(np.flatnonzero(np.min(gap[list(reached)], axis=0) <= skin))
        if adjacent == reached:
            break
        reached = adjacent
    if len(reached) != n:
        return []
    occupied = np.array([_outside(probes, _planes(p["hullWorld"])) < -span * 1.0e-5 for p in parts])

    def blocked(ids):
        return probes[~occupied[list(ids)].any(0)]

    @lru_cache(maxsize=512)
    def extreme(ids):
        h = np.vstack([support[i] for i in ids])
        return h[ConvexHull(h).vertices]

    @lru_cache(maxsize=4096)
    def measure(ids):
        if len(ids) == 1:
            return 0.0, volumes[ids[0]]
        procs.check_stop()
        points = np.vstack([extreme(ids[:-1]), support[ids[-1]]])
        sub = blocked(ids)
        sub = sub[((sub > points.min(0)) & (sub < points.max(0))).all(1)]
        hull = ConvexHull(points)
        if len(sub) * len(hull.equations) > 4_000_000:
            return np.inf, hull.volume
        depth = max(0.0, -float(_outside(sub, hull.equations).min())) if len(sub) else 0.0
        return depth, float(hull.volume)

    unit = span**3
    edges = [set() for _ in range(n)]
    for i, j in combinations(range(n), 2):
        depth, volume = measure((i, j))
        if depth >= skin or volume - sum((volumes[i], volumes[j])) > 0.065 * unit:
            edges[i].add(j)
            edges[j].add(i)

    chosen = {}
    attempts = 0

    def explore(pool, rows):
        nonlocal attempts
        if attempts >= 900:
            return
        if not pool:
            if len(rows) == budget:
                cost = 0.0
                for row in rows:
                    depth, vol = measure(row)
                    cost += vol + span * 25 * depth**2
                    if len(row) > 1:
                        cost += span * 0.25 * max(min(gap[i, j] for j in row if j != i) for i in row) ** 2
                chosen[tuple(sorted(rows))] = cost
            return
        attempts += 1

        def rank(k):
            return (
                sum(not edges[k].isdisjoint(g) for g in rows),
                len(pool & edges[k]),
                len(edges[k]),
                volumes[k],
                -k,
            )

        k = max(pool, key=rank)
        options = []
        if len(rows) + len(pool) > budget:
            for i, row in enumerate(rows):
                if not edges[k].isdisjoint(row):
                    continue
                group = tuple(sorted((*row, k)))
                depth, volume = measure(group)
                if depth >= skin:
                    continue
                added = volume - measure(row)[1] - volumes[k]
                separation = min(gap[k, j] for j in row)
                penalty = added + span * 10 * depth**2 + span**2 * 0.065 * separation
                options.append((penalty, i, group))
        if len(rows) < budget:
            options.append((unit * 0.003, len(rows), (k,)))
        for _, i, group in sorted(options):
            explore(pool - {k}, rows[:i] + [group] + rows[i + 1 :])

    explore(set(range(n)), [])
    return [[(ids, blocked(ids)) for ids in groups] for groups in sorted(chosen, key=chosen.get)[:4]]


def _verify(pieces, visual, volume, overshoot_limit, members):
    import manifold3d as md

    from .stage_quality import _hull_to_manifold

    solids = []
    for p in pieces:
        h = _hull_to_manifold(p["hullWorld"])[3]
        if h.status() != md.Error.NoError or h.volume() <= 0:
            return None
        solids.append(h)
    combined = md.Manifold.batch_boolean(solids, md.OpType.Add)
    if combined.status() != md.Error.NoError or combined.volume() <= 0:
        return None
    outside = combined - visual
    missed = visual - combined
    if outside.status() != md.Error.NoError or missed.status() != md.Error.NoError:
        return None
    over = float(outside.volume() / volume)
    lost = float(missed.volume() / volume)
    if not (0 <= over <= overshoot_limit and 0 <= lost <= 0.005):
        return None
    # Small bearings and standalone details must not disappear inside a
    # model-wide average. Only static shapes count towards their coverage.
    body = md.Manifold.batch_boolean(
        [h for h, p in zip(solids, pieces, strict=True) if p.get("rigidGroup")], md.OpType.Add
    )
    if body.status() != md.Error.NoError or body.volume() <= 0:
        return None
    minimum = 1.0
    for member in members:
        remainder = member - body
        if remainder.status() != md.Error.NoError or member.volume() <= 0:
            return None
        covered = 1.0 - remainder.volume() / member.volume()
        if not 0.8 <= covered <= 1.000001:
            return None
        minimum = min(minimum, covered)
    return over, lost, minimum


def fit_frame(pieces, limits, visual, volume, span, solids):
    """Only use skin fitting if exact enclosing proxies exceeded the piece budget."""
    moving = [p for p in pieces if not p.get("rigidGroup")]
    parts = [p for p in pieces if p.get("rigidGroup")]
    budget = int(limits["maxPieces"]) - len(moving)
    vertices = int(limits["maxVerticesPerPiece"])
    faces = int(limits["maxFacesPerPiece"])
    tolerance = max(
        float(limits.get("containmentTolAbsMinMeters", 0.005)), float(limits.get("containmentTolRel", 0.02)) * span
    )
    skin = min(0.8 * tolerance, 0.016 * span)
    if (
        not moving
        or visual is None
        or len(pieces) != len(solids)
        or not 0 < budget < len(parts) <= 56
        or len({p["rigidGroup"] for p in parts}) != 1
        or skin <= 0
        or sum(len(p["support"]) for p in parts) > 20000
    ):
        return None
    probes = witnesses(moving)
    if not 0 < len(probes) <= 4096:
        return None
    try:
        static_solids = [h for p, h in zip(pieces, solids, strict=True) if p.get("rigidGroup")]
        layouts = _partitions(parts, probes, span, skin, budget)
        for layout in layouts:
            result = list(moving)
            max_gap = 0.0
            for ids, blocked in layout:
                procs.check_stop()
                members = [parts[i] for i in ids]
                if len(ids) == 1:
                    result.append(members[0])
                    continue
                samples = np.vstack([m["support"] for m in members])
                proxy = _protected_hull(samples, blocked, skin, vertices, faces)
                if proxy is None:
                    break
                world, vol, gap = proxy
                max_gap = max(max_gap, gap)
                anchor = max(members, key=lambda m: m["hullVol"])
                matrix = anchor["worldMatrix"]
                local = np.linalg.solve(matrix[:3, :3], (world - matrix[:3, 3]).T).T
                if not np.allclose(local @ matrix[:3, :3].T + matrix[:3, 3], world, atol=1.0e-7, rtol=0):
                    break
                result.append(
                    {
                        **anchor,
                        "hullLocal": local,
                        "hullWorld": world,
                        "hullVol": vol,
                        "canSplitComponents": False,
                        "canSplitPlane": False,
                        "support": samples,
                        "members": [m["partName"] for m in members],
                        "visVolEst": sum(m["visVolEst"] for m in members),
                    }
                )
            else:
                accepted = _verify(result, visual, volume, float(limits["maxOvershootVolumeRatio"]), static_solids)
                if accepted is not None:
                    over, lost, minimum = accepted
                    return (
                        result,
                        over,
                        {
                            "maxSupportGapM": max_gap,
                            "skinLimitM": skin,
                            "uncoveredVolumePct": 100 * lost,
                            "minMemberCoveragePct": 100 * minimum,
                            "movablePieces": len(moving),
                            "staticPieces": budget,
                            "motionProbes": len(probes),
                        },
                    )
    except (QhullError, ValueError, np.linalg.LinAlgError, ArithmeticError, RuntimeError):
        # Keep the enclosing proxies and their honest over-budget status.
        return None
    return None
