"""Constrain proposed silhouette edits against a previously verified mounting graph.

Use the same solids as the first inspection. A local trial never publishes a
model or establishes clearance. Only reinspection of the final file can do that.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from ... import joints
from ...component_parallel_assembly import MAX_ALLOWED_PENETRATION_PCT


def _touch(a, b, tol):
    return np.max(np.maximum(a[0] - b[1], b[0] - a[1])) <= tol


def _intersection(a, b):
    from manifold3d import Error

    cut = a ^ b
    if cut.status() != Error.NoError:
        raise ValueError("invalid trial solid")
    if cut.is_empty():
        return 0.0
    fraction = cut.volume() / min(a.volume(), b.volume())
    if not np.isfinite(fraction) or not -1.0e-6 <= fraction <= 1.00001:
        raise ValueError("invalid trial volume")
    return max(0.0, 100.0 * fraction)


def constrain(path, fit, parts, z, report, check, *, seconds=7.0, translations=None, refine=None):
    """Preserve rigid bearings, retain support, and shorten unsafe edits locally."""
    from .contour_fit import _matrices
    from .placement_fit import _bodies

    if not report.get("seats") or (not z.any() and refine is None):
        return z
    deadline = time.monotonic() + seconds
    names = fit.geo.owners
    bodies = _bodies(path)
    group = {p["id"]: cid for cid, c in parts.items() for p in c["placements"]}
    inserted = {frozenset((cid, t)) for cid, c in parts.items() for t in c.get("embedIn") or []}
    seats = defaultdict(set)
    for a, b in report["seats"]:
        seats[a].add(b)
        seats[b].add(a)
    for row in report["interfaceChecks"]:
        if row.get("contactRequired"):
            a, b = row["nodes"]
            seats[a].add(b)
            seats[b].add(a)
    records = report["joints"]["joints"]
    locked = {n for r in records for n in (r["name"], r.get("parent"))}
    moves = translations or {}
    travel = []
    for r in records:
        if r["type"] not in ("slide", "spin", "hinge"):
            continue
        for child in sorted(joints._group(r["name"], records) & bodies.keys()):
            body = bodies[child]
            shift = moves.get(child, 0.0)
            local = {**r, "origin": np.subtract(r["origin"], shift)} if r.get("origin") is not None else r
            lo, hi = joints._swept(local, body)
            travel.append((r, child, np.array([lo, hi]) + shift))
    tol = report["contacts"]["toleranceM"]
    current = {k: np.array([body.lo, body.hi]) + moves.get(k, 0.0) for k, body in bodies.items()}
    placed = {}
    originals = {}

    def solid(k):
        if k not in placed:
            placed[k] = bodies[k].solid()
            if k in moves and placed[k] is not None:
                placed[k] = placed[k].translate(moves[k])
            originals[k] = placed[k]
        return placed[k]

    def fits(k, item):
        if not item or item.is_empty():
            return False
        bb = np.array(item.bounding_box()).reshape(2, 3)
        for n in seats[k]:
            if not _touch(bb, current[n], tol):
                return False
        for n, bounds in current.items():
            if n == k or not _touch(bb, bounds, tol):
                continue
            if time.monotonic() >= deadline:
                return False
            other = solid(n)
            if other is None:
                return False
            inserted_pair = frozenset((group[k], group[n])) in inserted
            # Leave room for a lower resolution tessellation in the next LOD.
            if (
                not inserted_pair
                and _touch(bb, bounds, 0.0)
                and _intersection(item, other) > MAX_ALLOWED_PENETRATION_PCT * 0.82
            ):
                return False
            if n in seats[k] and item.min_gap(other, tol * 1.5) > tol * 0.96:
                return False
        for r, member, swept in travel:
            if not _touch(bb, swept, 0.0):
                continue
            body = solid(member)
            if body is None:
                return False
            rest = _intersection(item, body)
            for ends in joints._samples(r):
                for value in ends[1:]:
                    if time.monotonic() >= deadline:
                        return False
                    moved = body.transform(joints._matrix(r, value))
                    if _touch(bb, np.array(moved.bounding_box()).reshape(2, 3), 0.0) and (
                        _intersection(item, moved) - rest > joints.GRAZE
                    ):
                        return False
        placed[k] = item
        current[k] = bb
        return True

    accepted = np.zeros_like(z)
    for i in sorted(np.flatnonzero(z.any(1)), key=lambda i: -fit.radius[i]):
        check()
        k = names[i]
        if k in locked or time.monotonic() >= deadline:
            continue
        original = solid(k)
        if original is None:
            continue
        for amount in (1.0, 0.55, 0.25):
            dz = z[i : i + 1] * amount
            matrix = _matrices(dz, fit.centres[i : i + 1], fit.angles[i : i + 1], fit.spans[i : i + 1])[0]
            if fits(k, original.transform(matrix)):
                accepted[i] = dz[0]
                break
    if refine is not None:
        # The second pass sees the feasible first pose and reuses its exact
        # bodies. A rejected change must leave the first accepted pose intact.
        adjusted = refine(accepted.copy())
        deadline = time.monotonic() + min(seconds, 4.0)
        for i in sorted(np.flatnonzero((adjusted != accepted).any(1)), key=lambda j: -fit.radius[j]):
            check()
            if time.monotonic() >= deadline:
                break
            k = names[i]
            if k in locked or solid(k) is None:
                continue
            section = slice(i, i + 1)
            matrix = _matrices(
                adjusted[section], fit.centres[section], fit.angles[section], fit.spans[section]
            )[0]
            if fits(k, originals[k].transform(matrix)):
                accepted[i] = adjusted[i]
    return accepted
