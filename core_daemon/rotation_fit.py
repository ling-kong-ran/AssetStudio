"""Find small reversible full-turn edits, retaining the original mounts."""

from __future__ import annotations

import time

import numpy as np

from .rotation_clearance import _check_pair


def hazards(rotation):
    return {
        tuple(p["nodes"])
        for p in rotation.get("pairs", [])
        if p["kind"] != "persistent"
    }


def tip_warp(points, axis, radius, factor, shift):
    radial = np.array(points, copy=True)
    radial[:, axis] = 0
    t = np.clip((np.linalg.norm(radial, axis=1) / radius - 0.33) / 0.42, 0, 1)
    radial *= factor - 1
    radial[:, axis] = shift * radius
    return points + radial * (t * t * (3 - 2 * t))[:, None]


def _try(local, axis, origin, radius, factor, shift, obstacles, deadline, tip):
    """Reject at known worst poses first. Confirm survivors over the whole turn."""
    stretch = np.full(3, factor, dtype=float)
    stretch[axis] = 1
    moved = local.scale(tuple(stretch))
    pivot = origin.copy()
    if tip:
        # Leave most of the bearing engaged when a large tip displacement
        # needs a small axial adjustment at the mount too.
        seat = shift * 0.10 if tip == "combined" else 0.0
        pivot[axis] += radius * seat
        moved = local.warp_batch(
            lambda pts: tip_warp(pts, axis, radius, factor, shift - seat)
        )
    else:
        pivot[axis] += radius * shift
    for fixed, issue, mounted in obstacles:
        if time.monotonic() >= deadline:
            raise TimeoutError
        rest = moved.translate(tuple(pivot))
        if mounted and rest.min_gap(fixed, radius * 0.02) > radius * 0.003:
            return False
        if not issue or issue["kind"] == "persistent":
            continue
        angles = [0, 0, 0]
        angles[axis] = issue["peakDegrees"]
        cut = moved.rotate(tuple(angles)).translate(tuple(pivot)) ^ fixed
        if not cut.is_empty() and cut.volume() * 100 / min(
            moved.volume(), fixed.volume()
        ) > max(1e-6, issue["minPct"] * 1.05):
            return False
    for fixed, issue, _ in obstacles:
        row = _check_pair(moved, fixed, pivot, axis, 5, deadline)
        if row and (
            not issue
            or row["kind"] != "persistent"
            or (
                issue["kind"] != "persistent"
                and row["peakPct"] - row["minPct"] > max(1e-4, row["peakPct"] * 0.003)
            )
            or row["peakPct"] > issue["peakPct"] + max(0.01, issue["peakPct"] * 0.05)
        ):
            return False
    return True


def solve(parts, pivots, mesh, *, seconds=4.0):
    """One axis at a time. The rebuilt GLB is rechecked for interactions between edits."""
    start = time.monotonic()
    deadline = start + seconds
    rot = mesh["rotation"]
    active = sorted({a for a, _ in hazards(rot)})
    result = {"attempts": 0, "status": "ready", "changes": {}, "requested": active}
    if not active or rot["status"] != "ready":
        return result
    issues = {tuple(p["nodes"]): p for p in rot["pairs"]}
    mounts = {frozenset(pair) for pair in mesh["contacts"]}
    # Compare axial clearance and radial clearance in units of swept radius.
    steps = [
        (0.012, 1.0),
        (-0.012, 1.0),
        (0, 0.981),
        (0.032, 1.0),
        (-0.032, 1.0),
        (0, 0.956),
        (0.06, 1.0),
        (-0.06, 1.0),
        (0, 0.928),
        (0.095, 1.0),
        (-0.095, 1.0),
        (0, 0.90),
        (0.13, 1.0),
        (-0.13, 1.0),
        (0.06, 0.94),
        (-0.06, 0.94),
        (0.11, 0.94),
        (-0.11, 0.94),
        (0.13, 0.90),
        (-0.13, 0.90),
        (0, 0.86),
    ]
    try:
        for name in active:
            part = parts[name]
            axis = "XYZ".index(rot["axes"][name])
            origin = np.asarray(pivots[name], dtype=float)
            local = part.solid().translate(tuple(-origin))
            coords = part.xyz - origin
            coords[:, axis] = 0
            radius = float(np.linalg.norm(coords, axis=1).max())
            if radius <= 0:
                continue
            lo, hi = origin - radius, origin + radius
            lo[axis] = part.lo[axis] - 0.14 * radius
            hi[axis] = part.hi[axis] + 0.14 * radius
            obstacles = []
            for key, obj in parts.items():
                if key == name:
                    continue
                mounted = frozenset([key, name]) in mounts
                if not mounted and ((hi < obj.lo).any() or (obj.hi < lo).any()):
                    continue
                if obj.solid() is None:
                    raise ValueError("Open obstacle")
                obstacles.append((obj.solid(), issues.get((name, key)), mounted))
            for tip, shift, factor in [
                (tip, s, f)
                for s, f in steps
                for tip in (
                    (False, True, "combined") if abs(s) > 0.04 else (False, True)
                )
            ]:
                result["attempts"] += 1
                if _try(
                    local, axis, origin, radius, factor, shift, obstacles, deadline, tip
                ):
                    seat = (
                        shift * 0.10 if tip == "combined" else (0.0 if tip else shift)
                    )
                    result["changes"][name] = {
                        "axis": axis,
                        "offset": radius * seat,
                        "shift": radius * (shift - seat),
                        "factor": factor,
                        "tip": bool(tip),
                        "radius": radius,
                    }
                    break
    except (TimeoutError, RuntimeError, ValueError, OverflowError) as exc:
        result.update(status="partial", reason=type(exc).__name__)
    result["seconds"] = round(time.monotonic() - start, 3)
    if len(active) != len(result["changes"]):
        # Do not introduce asymmetric partial adjustments to a coupled assembly.
        result.update(status="unresolved", changes={})
    return result
