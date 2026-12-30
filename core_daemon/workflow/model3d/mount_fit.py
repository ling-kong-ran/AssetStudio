"""Solve local seats on measured geometry without displacing the support frame.

Ray samples rank candidate translations only. The exact closed volume,
declared joint sweep, reference view and assembled connectivity decide if
a result can replace the original in placement_fit.resolve.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from ...assembly_constraints import mount_instances
from ...assembly_interfaces import MAX_ALLOWED_PENETRATION_PCT as LIMIT
from ...solid_bake import _Scene


class Volume:
    def __init__(self, solid):
        mesh = solid.to_mesh64()
        self.tree = _Scene(np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)])
        self.low, self.high = np.array(solid.bounding_box()).reshape(2, 3)
        self.volume = solid.volume()
        self._points = None

    def contains(self, p):
        # For a positively oriented solid the first hit from inside is an
        # exit. A skew direction avoids large grids of coincident edge rays.
        direction = np.array([0.7178213, -0.4173516, 0.5578911], np.float32)
        found = self.tree.hit(p, np.broadcast_to(direction, p.shape))
        return (found["primID"] >= 0) & ((found["Ng"] @ direction) > 0)

    def samples(self):
        if self._points is None:
            from scipy.stats import qmc

            p = qmc.Halton(3, scramble=False).random(16384)[1:]
            xyz = self.low + p * (self.high - self.low)
            self._points = xyz[self.contains(xyz)][:448]
        return self._points


def _intersections(a, b, delta):
    if a.volume > b.volume:
        a, b, delta = b, a, -delta
    points = a.samples()
    if len(points) < 64:
        return None
    values = np.zeros(len(delta))
    inside = np.flatnonzero(((a.low + delta < b.high) & (a.high + delta > b.low)).all(1))
    for start in range(0, len(inside), 128):
        sel = inside[start : start + 128]
        samples = (points[None] + delta[sel, None]).reshape(-1, 3)
        values[sel] = b.contains(samples).reshape(len(sel), len(points)).mean(1) * 100.0
    return values


def _support_tree(state, bodies, records):
    children = defaultdict(set)
    parent = {}
    inserted = defaultdict(set)
    unresolved = set()
    verts = {p["id"]: cid for cid, c in state["components"].items() if c for p in c["placements"]}
    for record in records:
        if record.get("parent") in bodies:
            parent[record["name"]] = record["parent"]
    for name in bodies:
        component = state["components"][verts[name]]
        mounts = component.get("mountOn") or ()
        if mounts and name not in parent:
            # A single branch can follow one bound support. Multiple seats
            # need a joint solve. Never rebind if a declared copy is absent.
            options = {k for k, cid in verts.items() if cid in mounts and k != name}
            bound = mount_instances(component, name, options)
            if len(mounts) == 1 and len(bound) == 1 and bound <= bodies.keys():
                parent[name], = bound
            else:
                unresolved.update({name} | (options & bodies.keys()))
        for other in bodies:
            if verts.get(other) in (component.get("embedIn") or []):
                inserted[name].add(other)
    for child, p in parent.items():
        children[p].add(child)
    branches = {}
    for name in bodies:
        group = {name}
        todo = [name]
        while todo:
            fresh = children[todo.pop()] - group
            group.update(fresh)
            todo.extend(sorted(fresh))
        branches[name] = group
    return parent, branches, inserted, unresolved


def assembly_span(bodies, extent):
    """Bound travel against the measured assembly, including its overhangs."""
    lower = np.min([b.lo for b in bodies.values()], axis=0)
    upper = np.max([b.hi for b in bodies.values()], axis=0)
    # One outlying piece should not make the entire model free to move.
    return min(float(np.max(upper - lower)), extent * 1.20)


def travel_limit(span):
    return span * 0.06


def _mount_ray(state, name, host, body):
    """Only an unambiguous reference and one declared host can anchor a longer move."""
    from . import blockout, outline_review

    camera = state.get("camera") or {}
    if (camera.get("ambiguous") or not camera.get("image") or not camera.get("distance")
            or not camera.get("target") or not state.get("conceptPath")
            or not outline_review.measured_reference(state).is_file()):
        return None
    owners = (state.get("assembly") or {}).get("owners") or {}
    if name not in owners or host not in owners:
        return None
    # The declared prototype must identify one actual host, not the
    # nearest of several plausible instances.
    parts = state["components"]
    child = parts[owners[name]]
    candidates = [p["id"] for p in parts[owners[host]]["placements"]]
    if (child.get("mountOn") != [owners[host]]
            or mount_instances(child, name, candidates) != {host}):
        return None
    return blockout.world_camera_direction(camera, ((body.lo + body.hi) * 0.5).tolist())


def _depth_shift(ray, normal, reach):
    """A translation along the centre ray keeps the centre projection fixed."""
    along = float(normal @ ray)
    squared = float(normal @ normal)
    if not 0 < squared <= abs(along) * reach:
        return None
    return ray * (squared / along)


def _candidates(body, other, extent, attached, cluster):
    dims = body.hi - body.lo
    axis = (body.hi + body.lo - other.hi - other.lo) * 0.5
    axis /= max(np.linalg.norm(axis), 1.0e-9)
    horizontal = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    around = np.column_stack([np.cos(horizontal), np.zeros_like(horizontal), np.sin(horizontal)])
    vectors = np.vstack(
        [axis, np.eye(3), -np.eye(3), around, around[::3] + [0.0, 0.7, 0.0], around[::3] - [0.0, 0.7, 0.0]]
    )
    vectors = vectors[np.linalg.norm(vectors, axis=1) > 0.1]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    limit = min(np.median(dims) * 0.72, max(dims) * 0.28, extent * 0.06)
    if cluster:
        # Translate a rigid branch with all pivots intact. Keep it within
        # the support footprint, but allow enough travel for LOD clearance.
        limit = min(limit, extent * 0.018, min(dims) * 0.12)
    elif attached:
        limit = min(limit, extent * 0.024)
    steps = limit * np.array([0.03, 0.07, 0.13, 0.2, 0.3, 0.42, 0.54, 0.68, 0.82, 1.0])
    shifts = (steps[:, None, None] * vectors[None]).reshape(-1, 3)
    if body.lo[1] < extent * 0.001:
        shifts = shifts[np.abs(shifts[:, 1]) < extent * 0.001]
    return shifts


def propose(state, report, bodies, seed, deadline, check, *, registration=None):
    from .placement_fit import _distance, _overlap

    records = report["joints"]["joints"]
    parent, branches, inserted, unresolved = _support_tree(state, bodies, records)
    extent = max(float(max(b.hi - b.lo)) for b in bodies.values())
    locked = {r["name"] for r in records}
    locked.update(k for k, b in bodies.items() if np.median(b.hi - b.lo) > 0.55 * extent or len(branches[k]) > 6)
    changes = dict(seed)
    volumes = {}
    zero = np.zeros(3)
    seats = defaultdict(set)
    touches = defaultdict(set)
    placements = {
        p["id"]: p for component in state["components"].values() if component for p in component["placements"]
    }
    tasks = defaultdict(list)
    for row in report["interfaceChecks"]:
        a, b = row["nodes"]
        # Keep existing shallow contacts. Moving a detail away from one
        # obstacle can otherwise pull its opposite face off the structure.
        pct = row.get("penetrationPct") or 0
        if row.get("contactRequired"):
            seats[a].add(b)
            seats[b].add(a)
        elif 0 < pct <= LIMIT and b not in inserted[a] and a not in inserted[b]:
            touches[a].add(b)
            touches[b].add(a)
        tight = pct > LIMIT * 0.89 and b not in inserted[a] and a not in inserted[b]
        if (row["ok"] and not tight) or row.get("jointCheck") or not (pct or row.get("gapM")):
            continue
        if not pct and not row.get("contactRequired"):
            continue
        if parent.get(b) == a or (
            parent.get(a) != b and np.prod(bodies[a].hi - bodies[a].lo) > np.prod(bodies[b].hi - bodies[b].lo)
        ):
            a, b = b, a
        if not pct and a in parent and parent[a] != b:
            continue
        if a not in locked and not (branches[a] & unresolved) and not ((branches[a] - {a}) & changes.keys()):
            tasks[a].append((b, row))

    def volume(k):
        if k not in volumes:
            solid = bodies[k].solid()
            volumes[k] = Volume(solid) if solid is not None else None
        return volumes[k]

    # Fix multi-contact conflicts in one operation, then seat small details.
    order = sorted(
        tasks, key=lambda k: (-len(tasks[k]), -max(r.get("penetrationPct") or 0 for _, r in tasks[k]), k)
    )
    for name in order:
        check()
        if time.monotonic() > deadline:
            break
        body = bodies[name]
        host, row = tasks[name][0]
        tol = row["toleranceM"]
        if not row.get("penetrationPct") and row.get("gapM") and name not in seed:
            distance, witness = _distance(body, bodies[host], -changes.get(host, zero))
            # A declared mount on a leaf provides an unambiguous target.
            # Bound travel by both the leaf and the assembly, then verify
            # the translated mesh and the whole motion sweep.
            explicit = parent.get(name) == host and len(branches[name]) == 1
            reach = min(
                max(body.hi - body.lo) * (0.18 if explicit else 0.14), extent * (0.03 if explicit else 0.018)
            )
            if 0 < distance <= reach:
                changes.update(dict.fromkeys(branches[name], witness[1] - witness[0]))
            elif (explicit and distance > reach and row.get("contactRequired") and seats[name] == {host}
                  and not touches[name] and host not in changes
                  and all(k == host and not r.get("penetrationPct") for k, r in tasks[name])
                  and report.get("clearanceStatus") == "ready"):
                # Only a depth move may be used as an independent correction.
                # A move across the image needs a new, verified contour fit.
                travel = min(max(body.hi - body.lo) * 0.18, travel_limit(assembly_span(bodies, extent)))
                ray = _mount_ray(state, name, host, body)
                if ray is None:
                    continue
                normal = witness[1] - witness[0]
                shift = _depth_shift(ray, normal, travel)
                if shift is not None and _distance(body, bodies[host], shift)[0] <= tol:
                    changes[name] = shift
                elif (registration is not None and np.linalg.norm(normal) <= travel
                      and _distance(body, bodies[host], normal)[0] <= tol):
                    registration[name] = normal
            continue
        if volume(name) is None:
            continue
        cluster = len(branches[name]) > 1
        # A deeply embedded stationary fitting can need more travel than
        # a normal snap. Only try it for an explicit seat on an unbranched
        # part. Keep the normal steps and recheck every contact below.
        deep = (
            not cluster
            and name not in seed
            and name in parent
            and any(k in seats[name] and (r.get("penetrationPct") or 0) > 2 * LIMIT for k, r in tasks[name])
        )
        delta = _candidates(body, bodies[host], extent, name in parent, cluster)
        if deep:
            wide = _candidates(body, bodies[host], assembly_span(bodies, extent), False, False)
            delta = np.vstack([delta, wide[np.linalg.norm(wide, axis=1) > extent * 0.024]])
        if name in seed:
            # Keep a clear sweep when the moving part's obstacle also needs
            # to be seated. Try extending the verified direction first.
            base = seed[name]
            extend = np.arange(1.0, 2.51, 0.065)[:, None] * base
            delta = np.vstack([extend, base + delta[delta @ base >= 0]])
            delta = delta[np.linalg.norm(delta, axis=1) <= extent * 0.06]
        delta = np.vstack([zero, delta])
        norm = np.linalg.norm(delta, axis=1)
        cost = norm / extent * 8 + abs(delta[:, 1]) / extent * 3
        if name in seed:
            cost += np.linalg.norm(delta - seed[name], axis=1) / extent * 6
        targets = {k for k, r in tasks[name]}
        close = []
        for other, peer in bodies.items():
            if other in branches[name]:
                continue
            relative = delta - changes.get(other, zero)
            overlap = ((peer.hi > body.lo + relative) & (peer.lo < body.hi + relative)).all(1)
            if not overlap.any() or volume(other) is None:
                continue
            pct = _intersections(volume(name), volume(other), relative)
            if pct is None:
                continue
            if other in inserted[name] or name in inserted[other]:
                if pct[0] > 1.0:
                    cost += np.where(pct < 0.5, 6.0, 0.0)
                continue
            threshold = LIMIT * 0.73 if other in targets else max(LIMIT * 0.76, pct[0])
            if other in targets:
                cost += np.maximum(0, pct - threshold) / 4.0 + np.where(pct >= LIMIT - 1, 3.0, 0.0)
            else:
                cost += np.maximum(0, pct - threshold) / 2.0 + np.where(pct > max(LIMIT - 1, pct[0] + 1), 5.0, 0.0)
            if other in seats[name]:
                cost += np.where(pct < 0.1, 0.35, 0.0)
            elif other in touches[name]:
                cost += np.where(pct < 0.1, 0.08, 0.0)
            if other in targets or other in seats[name] or pct.max() > LIMIT * 0.55:
                close.append(other)
        if not np.isfinite(cost).all():
            continue
        for idx in np.argsort(cost, kind="stable")[:32]:
            if idx == 0 or time.monotonic() > deadline:
                break
            move = delta[idx]
            eligible = True
            for other in sorted(set(close) | targets | seats[name] | touches[name]):
                if other in branches[name]:
                    continue
                peer = bodies[other]
                local = move - changes.get(other, zero)
                require = other in seats[name]
                if other in touches[name]:
                    from ...assembly_constraints import signed_gap

                    p = placements[name]
                    shifted = {**p, "centerYUp": np.add(p["centerYUp"], local).tolist()}
                    require = abs(signed_gap(shifted, placements[other])) <= tol
                if require and _distance(body, peer, local)[0] > tol * 0.65:
                    eligible = False
                    break
                if other in inserted[name] or name in inserted[other]:
                    continue
                if volume(other) is not None:
                    ratio = _overlap(body.solid(), peer.solid(), local)
                    if ratio >= LIMIT * (0.82 if other in targets else 0.91):
                        eligible = False
                        break
            if eligible:
                changes.update(dict.fromkeys(branches[name], move))
                break
    return changes
