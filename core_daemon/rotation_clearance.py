"""Sample declared full-turn joints against closed solids in glTF world coordinates."""

from __future__ import annotations

import time

import numpy as np

from .store import Problem


def axes_for(axes, inventory):
    if not isinstance(axes, dict) or not all(
        name in inventory and isinstance(axis, str) and axis in ("X", "Y", "Z")
        for name, axis in axes.items()
    ):
        raise Problem(
            422, "spin_axes must map inventory names to X, Y or Z in glTF world space"
        )
    return dict(axes)


def _check_pair(movable, body, origin, axis, step, deadline):
    import manifold3d as md

    other_lo, other_hi = np.array(body.bounding_box()).reshape(2, 3)
    scale = min(movable.volume(), body.volume())
    if not scale > 0:
        raise ValueError("Invalid solid")
    values = []
    for angle in range(0, 360, step):
        if time.monotonic() >= deadline:
            raise TimeoutError
        rotation = [0, 0, 0]
        rotation[axis] = angle
        posed = movable.rotate(tuple(rotation)).translate(tuple(origin))
        lo, hi = np.array(posed.bounding_box()).reshape(2, 3)
        v = 0.0
        if np.all(hi >= other_lo) and np.all(other_hi >= lo):
            overlap = posed ^ body
            if overlap.status() != md.Error.NoError:
                raise ValueError("Unreliable intersection")
            if not overlap.is_empty():
                v = overlap.volume() * 100 / scale
                if not np.isfinite(v) or v < -1e-6:
                    raise ValueError("Unreliable volume")
        values.append(round(max(v, 0.0), 6))
    peak = max(values)
    if peak <= 1e-6:
        return None
    low = min(values)
    # Stable overlap at a bearing seat is different evidence from a moving edge
    # entering a previously clear neighbour. Retain both for inspection.
    kind = "persistent"
    if values[0] <= 1e-6:
        kind = "new"
    elif low <= 1e-6 or peak - low > max(0.01, 0.05 * low):
        kind = "variable"
    return {
        "kind": kind,
        "restPct": values[0],
        "minPct": low,
        "peakPct": peak,
        "peakDegrees": step * values.index(peak),
        "hits": sum(v > 1e-6 for v in values),
    }


def sample(parts, pivots, axes, *, seconds=3.0):
    """Axes are fixed. Sweep one moving part at a time, all others at rest."""
    start = time.monotonic()
    deadline = start + seconds
    step = 10
    pairs = []
    unknown = []
    result = {
        "status": "ready",
        "stepDegrees": step,
        "axes": axes,
        "pairs": pairs,
        "tested": 0,
        "total": len(axes) * (len(parts) - 1),
        "unknown": unknown,
    }
    try:
        for name, axis in sorted(axes.items()):
            if time.monotonic() >= deadline:
                raise TimeoutError
            i = "XYZ".index(axis)
            origin = np.array(pivots[name], dtype=float)
            mobile = parts[name]
            solid = mobile.solid()
            if solid is None:
                unknown.append([name])
                continue
            local = solid.translate(tuple(-origin))
            # The sweep preserves axial bounds. Its maximum radius is reached
            # at a vertex, so this broad phase cannot miss an intermediate hit.
            coords = mobile.xyz - origin
            coords[:, i] = 0
            radius = np.sqrt(np.max(np.sum(coords * coords, axis=1)))
            lo, hi = origin - radius, origin + radius
            lo[i], hi[i] = mobile.lo[i], mobile.hi[i]
            for key, other in parts.items():
                if name == key:
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError
                if (hi < other.lo).any() or (other.hi < lo).any():
                    result["tested"] += 1
                    continue
                fixed = other.solid()
                if fixed is None:
                    unknown.append([name, key])
                    continue
                row = _check_pair(local, fixed, origin, i, step, deadline)
                if row:
                    pairs.append({"nodes": [name, key], **row})
                result["tested"] += 1
    except (
        KeyError,
        ImportError,
        ValueError,
        OverflowError,
        RuntimeError,
        TimeoutError,
    ) as exc:
        result.update(status="partial", reason=type(exc).__name__)
    if unknown:
        result.update(status="partial", reason="open_or_invalid_solid")
    result["seconds"] = round(time.monotonic() - start, 3)
    return result


def regression(previous, current):
    if not previous:
        return None
    if (
        previous["status"] != "ready"
        or current.get("status") != "ready"
        or previous["axes"] != current["axes"]
    ):
        return "rotation_check_incomplete"
    old = {tuple(p["nodes"]): p for p in previous["pairs"]}
    for p in current["pairs"]:
        prior = old.get(tuple(p["nodes"]))
        if not prior or (prior["kind"] == "persistent" and p["kind"] != "persistent"):
            return "new_rotation_intersection"
        peak = prior["peakPct"]
        if p["peakPct"] > peak + max(0.01, 0.05 * peak):
            return "deeper_rotation_intersection"
    return None
