"""Fit the occupied end of a leaning insert without moving its exposed end."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ...assembly_interfaces import MAX_ALLOWED_PENETRATION_PCT as LIMIT
from ...component_assembly import placement_rotation
from . import mount_fit as mf


@dataclass(frozen=True)
class Pose:
    placement: dict
    lo: np.ndarray
    hi: np.ndarray


def variants(p):
    """Return paired placement and affine maps. Keep the upper anchor fixed."""
    frame = placement_rotation(p)
    size = np.asarray(p["sizeYUp"])
    axis = frame[:, 1]
    horizontal = np.linalg.norm(axis[[0, 2]])
    if size[1] < 2.0 * max(size[0], size[2]) or axis[1] < .65 or horizontal < .045:
        return
    end = np.array(p["centerYUp"]) + .5 * size[1] * axis
    limit = min(size[1] * .19, 1.50 * min(size[0], size[2]))
    # Use absolute angles for the displacement, not for the resulting part.
    phi = np.arctan2(axis[2], axis[0]) + np.deg2rad(np.arange(-108, 109, 4))
    directions = np.stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)], axis=1)
    for amount in np.linspace(.12, 1., 12):
        for delta in directions * (limit * amount):
            d = size[1] * axis - delta
            length = np.linalg.norm(d)
            target = d / length
            # Reject a reversal and suppress unnecessary spin.
            if np.dot(axis[[0, 2]], target[[0, 2]]) < .13 * horizontal**2:
                continue
            v = np.cross(axis, target)
            rot = Rotation.from_rotvec(v * np.arcsin(np.linalg.norm(v)) / max(np.linalg.norm(v), 1.e-9))
            basis = rot.as_matrix() @ frame
            linear = (basis * [1., length / size[1], 1.]) @ frame.T
            matrix = np.column_stack([linear, end - linear @ end])
            yaw, pitch, roll = Rotation.from_matrix(basis).as_euler("YXZ", degrees=True).tolist()
            result = dict(p, centerYUp=(end - .5*d).tolist(), sizeYUp=[float(size[0]), float(length), float(size[2])],
                          rotationYDeg=yaw, rotationXDeg=pitch, rotationZDeg=roll)
            yield result, matrix


def propose(state, report, bodies, check, *, seconds=9.):
    """Only try isolated, static inserts with a measured intersecting support."""
    from . import placement_fit as pf

    deadline = time.monotonic() + seconds
    records = report["joints"]["joints"]
    parent, _, inserted, unresolved = mf._support_tree(state, bodies, records)
    # A contact forest can include the very penetration we must correct.
    # Preserve actual required seats, explicit bindings and moving members.
    locked = set(parent) | set(parent.values()) | {r["name"] for r in records} | unresolved
    locked.update(host for hosts in inserted.values() for host in hosts)
    locked.update(k for r in report["interfaceChecks"] if r.get("contactRequired") for k in r["nodes"])
    blocked = {}
    for issue in report["sendBacks"]:
        if (issue["measured"].get("penetrationPct") or 0.) <= LIMIT:
            continue
        a, b = issue["nodes"]
        for name, other in ((a, b), (b, a)):
            if name not in locked and inserted.get(name) and other not in inserted[name]:
                blocked.setdefault(name, set()).add(other)
    by_id = {p["id"]: p for part in state["components"].values() if part for p in part["placements"]}
    solids = {}
    volumes = {}
    updates = {}

    def solid(k):
        if k not in solids:
            solids[k] = bodies[k].solid()
        return solids[k]

    def volume(k):
        if k not in volumes:
            volumes[k] = mf.Volume(solid(k))
        return volumes[k]

    for name in sorted(blocked):
        check()
        p = by_id[name]
        if (p.get("pivotYUp") or p.get("spanSeat") or not p.get("imageBox") or time.monotonic() >= deadline
                or solid(name) is None or any(solid(k) is None for k in blocked[name])):
            continue
        choices = list(variants(p))
        if not choices:
            continue
        original = volume(name)
        points = original.samples()
        if len(points) < 64:
            continue
        matrices = np.array([m for _, m in choices])
        samples = points @ matrices[:, :, :3].transpose(0, 2, 1) + matrices[:, None, :, 3]
        merit = np.linalg.norm(np.array([row["centerYUp"] for row, _ in choices]) - p["centerYUp"], axis=1)
        low, high = samples.min((0, 1)), samples.max((0, 1))
        inverse = np.linalg.inv(matrices[:, :, :3]).transpose(0, 2, 1)
        for other, box in bodies.items():
            if time.monotonic() >= deadline:
                return updates
            check()
            if name == other or other in inserted[name] or name in inserted[other]:
                continue
            if other not in updates and (np.any(high < box.lo) or np.any(low > box.hi)):
                continue
            if solid(other) is None:
                continue
            peer = volume(other)
            # Always measure the smaller body. A thin neighbour can be
            # swallowed even if it covers very little of this insert.
            if peer.volume < original.volume:
                xyz = (peer.samples() - matrices[:, None, :, 3]) @ inverse
                receiver = original
            else:
                xyz = samples
                receiver = peer
            if xyz.shape[1]:
                rate = receiver.contains(xyz.reshape(-1, 3)).reshape(len(choices), -1).mean(1)
                merit += np.maximum(rate * 100 - .60 * LIMIT, 0.) * state["targetLength"]
        hosts = [k for k in sorted(inserted[name]) if solid(k) is not None and volume(k).contains(points).mean() > .02]
        if not hosts:
            continue
        for host in hosts:
            hit = volume(host).contains(samples.reshape(-1, 3)).reshape(len(choices), -1).mean(1)
            merit[hit < .01] = np.inf
        for j in np.argsort(merit, kind="stable")[:12]:
            check()
            if time.monotonic() >= deadline or not np.isfinite(merit[j]):
                break
            result, matrix = choices[j]
            shape = solid(name).transform(matrix)
            low, high = np.array(shape.bounding_box()).reshape(2, 3)
            if low[1] < min(0., bodies[name].lo[1]) - state["targetLength"] * .001:
                continue
            if not all(pf._overlap(shape, solid(k), np.zeros(3)) > .5 for k in hosts):
                continue
            for other in bodies:
                if name == other or other in inserted[name] or name in inserted[other]:
                    continue
                peer = bodies[other]
                if (np.any(high < peer.lo) or np.any(low > peer.hi)) and other not in updates:
                    continue
                if solid(other) is None or pf._overlap(shape, solid(other), np.zeros(3)) >= LIMIT * .83:
                    break
            else:
                updates[name] = Pose(result, low, high)
                solids[name] = shape
                volumes.pop(name, None)
                break
    return updates


def repair(state, report, ctx):
    """Validate the entire assembly and all plausible views before publishing a pose."""
    from . import assemble, placement_fit as pf, plan

    if not any(((s.get("measured") or {}).get("penetrationPct") or 0.) > LIMIT
               for s in report.get("sendBacks", [])):
        return {}
    camera = state.get("camera") or {}
    if not camera.get("target") or (camera.get("ambiguous") and not camera.get("candidates")):
        return {}
    source = Path(state["assembly"]["glbPath"])
    bodies = pf._bodies(source)
    changes = propose(state, report, bodies, ctx.check_cancelled)
    if not changes:
        return {}
    parts = assemble._active(state)
    revised = {
        key: {**c, "placements": [changes[p["id"]].placement if p["id"] in changes else p
                                  for p in c["placements"]]}
        for key, c in parts.items()
    }
    plan.check_fit(parts, revised, state["targetLength"])
    dst = ctx.new_dir() / "inserts.glb"
    ctx.check_cancelled()
    trial = {**state, "components": revised}
    normalized, checked, cam, transform = pf.evaluate(trial, {}, dst, bodies={**bodies, **changes})
    if not checked["ok"] or checked["clearanceStatus"] != "ready" or len(checked["clearanceGroups"]) != 1:
        return {}
    projections = []
    for old, new in zip(camera.get("candidates") or [camera], cam.get("candidates") or [cam], strict=True):
        ctx.check_cancelled()
        valid, delta = pf._preserved({**state, "camera": {**old, "ambiguous": False}}, source, dst, new)
        if not valid or not delta:
            return {}
        projections.append(delta)
    ctx.check_cancelled()
    saved = assemble.save_stage(ctx, state, dst, "iface")
    checked.update({k: report[k] for k in ("corrections", "correctionView", "worldTransform") if k in report})
    if transform:
        checked["worldTransform"] = transform
    event = {"node": "iface", "insertPoses": sorted(changes), "projections": projections,
             "before": len(pf._faults(report)), "after": 0}
    return {
        "components": {**revised, **normalized},
        "camera": cam,
        "assembly": {**state["assembly"], "glbPath": str(dst), "assetId": saved["id"]},
        "interfaces": checked,
        "history": [event, *([{"node": "iface", "worldTransform": transform}] if transform else [])],
    }
