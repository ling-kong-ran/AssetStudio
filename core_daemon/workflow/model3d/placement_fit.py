"""Small assembly corrections on copies. Always remeasure the complete high-poly result."""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ... import assembly_interfaces, component_assembly, joints, quality_render


def _bodies(file):
    names = []
    scene = quality_render.load_scene(file, owners=names, geometry_only=True)[0]
    groups = defaultdict(list)
    for (prim, _), name in zip(scene, names, strict=True):
        groups[name].append(prim)
    return {name: joints._Body(ps) for name, ps in groups.items()}


def _distance(a, b, shift):
    import fcl

    first = fcl.CollisionObject(a.surface().bvh, fcl.Transform(np.array(shift, float)))
    second = fcl.CollisionObject(b.surface().bvh)
    result = fcl.DistanceResult()
    d = fcl.distance(first, second, fcl.DistanceRequest(enable_nearest_points=True), result)
    if d < 0 or not np.isfinite(d):
        raise ValueError("invalid contact witnesses")
    return float(d), np.array(result.nearest_points, float)


def _overlap(a, b, shift):
    from manifold3d import Error

    cut = a.translate(shift) ^ b
    if cut.status() != Error.NoError:
        raise ValueError("unreliable solid intersection")
    if cut.is_empty():
        return 0.0
    return 100 * max(0.0, cut.volume()) / min(a.volume(), b.volume())


def _directions(body, anchor, axis=None):
    d = (body.hi + body.lo) / 2 - anchor
    if axis is not None:
        axis = np.asarray(axis)
        d -= np.dot(d, axis) * axis
    else:
        # Keep support height on the ground.
        d[1] = 0
    values = [d, *np.eye(3), *(-np.eye(3))]
    if axis is not None and np.linalg.norm(d) > 1.0e-6:
        # A contact normal can lie between the world axes. Explore the full
        # outward half-plane perpendicular to the bearing.
        tangent = np.cross(axis, d)
        values.extend(d * np.cos(a) + tangent * np.sin(a) for a in np.linspace(-np.pi / 2, np.pi / 2, 13))
    seen = set()
    for v in values:
        n = np.linalg.norm(v)
        if n < 1e-6 or np.dot(v, d) < -1e-8:
            continue
        if axis is not None and abs(np.dot(v, axis)) > 0.99 or axis is None and abs(v[1]) > 0.99:
            continue
        u = v / n
        key = tuple(u.round(4))
        if key not in seen:
            seen.add(key)
            yield u


def _positions(body, anchor, axis=None):
    directions = list(_directions(body, anchor, axis))
    extent = float(max(body.hi - body.lo))
    for ratio in (0.0075, 0.015, 0.03, 0.05, 0.075, 0.1, 0.14, 0.18, 0.22, 0.25):
        for d in directions:
            yield d * (ratio * extent)


def _neighbour_clear(members, obstacle, bodies, spec, delta, deadline):
    """A socket can sit between two supports. Check both sides of every move."""
    for key in members:
        part = bodies[key]
        lower, upper = joints._swept(spec, part)
        for name, other in bodies.items():
            if (
                name in members
                or name == obstacle
                or (upper + delta < other.lo).any()
                or (lower + delta > other.hi).any()
            ):
                continue
            a, b = part.solid(), other.solid()
            if a is None or b is None:
                return False
            old = _overlap(a, b, np.zeros(3))
            rest = _overlap(a, b, delta)
            if rest > old + 0.025:
                return False
            for branch in joints._samples(spec):
                for theta in reversed(branch):
                    if time.monotonic() > deadline:
                        return False
                    matrix = joints._matrix(spec, theta)
                    if joints._apart(part.used @ matrix[:, :3].T + matrix[:, 3] + delta, other):
                        continue
                    if _overlap(a.transform(matrix), b, delta) > rest + min(0.05, joints.GRAZE * 0.15):
                        return False
    return True


def _bearing_steps(body, anchor, axis):
    """Short in-plane moves, never along the pin or away from a slide."""
    axis = np.asarray(axis, float)
    length = float(max(body.hi - body.lo))
    offset = (body.hi + body.lo) * 0.5 - anchor
    directions = []
    for v in (offset, *np.eye(3), *(-np.eye(3))):
        tangent = v - axis * np.dot(v, axis)
        if np.linalg.norm(tangent) < 1.0e-6 or np.dot(tangent, offset) < -1.0e-8:
            continue
        tangent /= np.linalg.norm(tangent)
        if not any(tangent @ other > 0.996 for other in directions):
            directions.append(tangent)
    for step in (0.04, 0.08, 0.12, 0.16):
        for direction in directions:
            yield direction * (length * step)


def _moving_repair(spec, hit, records, bodies, tol, deadline, check, *, bearing=False):
    """Screen translations at measured worst poses, then scan the entire requested arc."""
    obstacle = hit["with"]
    group = joints._group(spec["name"], records)
    locked = {r["name"] for r in records} | {r["parent"] for r in records}
    relocate = obstacle not in locked
    target = obstacle if relocate else spec["name"]
    moving = sorted(group)
    host = bodies[obstacle]
    body = bodies[target]
    if host.solid() is None or any(bodies[m].solid() is None for m in moving):
        return {}
    axis = spec["axis"] if spec["type"] != "slide" else None
    if relocate:
        anchor = np.array(spec["origin"])
    else:
        anchor = (host.lo + host.hi) * 0.5
    initial = {m: _overlap(bodies[m].solid(), host.solid(), np.zeros(3)) for m in moving}
    if bearing and (relocate or axis is None or initial[target] < joints.GRAZE):
        return {}

    def passes(shift, angle, rest):
        transform = joints._matrix(spec, angle)
        for m in moving:
            b = bodies[m]
            points = b.used @ transform[:, :3].T + transform[:, 3] + shift
            if joints._apart(points, host):
                continue
            pct = _overlap(b.solid().transform(transform), host.solid(), shift)
            if pct > rest[m] + (joints.GRAZE * 0.20 if bearing else min(0.03, joints.GRAZE * 0.1)):
                return False
        return True

    extremes = [hit["at"]] if bearing else list(dict.fromkeys([hit["at"], hit["from"], hit["to"]]))
    positions = _bearing_steps if bearing else _positions
    for delta in positions(body, anchor, axis):
        check()
        if time.monotonic() > deadline:
            return {}
        relative = -delta if relocate else delta
        rest = {m: _overlap(bodies[m].solid(), host.solid(), relative) for m in moving}
        if any(rest[m] > initial[m] + 0.025 for m in moving):
            continue
        if bearing and rest[target] > initial[target] * 0.75:
            continue
        if not all(passes(relative, v, rest) for v in extremes):
            continue
        if obstacle == spec["parent"] and _distance(body, host, delta)[0] > min(tol * 0.4, 0.01):
            continue
        if bearing:
            import fcl

            radius = max(0.001, min(tol, 0.10 * min(body.hi - body.lo)))
            pivot = fcl.CollisionObject(fcl.Sphere(radius), fcl.Transform(np.asarray(spec["origin"]) + delta))
            if not fcl.collide(
                pivot,
                fcl.CollisionObject(host.surface().bvh),
                fcl.CollisionRequest(num_max_contacts=1),
                fcl.CollisionResult(),
            ):
                continue
        if all(passes(relative, t, rest) for branch in joints._samples(spec) for t in reversed(branch)):
            if not relocate and not _neighbour_clear(moving, obstacle, bodies, spec, delta, deadline):
                continue
            return {target: delta} if relocate else {member: delta for member in group}
    return {}


def _seat_repair(row, bodies, locked, deadline, check):
    left, right = row["nodes"]
    a, b = bodies[left], bodies[right]
    if np.prod(a.hi - a.lo) > np.prod(b.hi - b.lo):
        left, right = right, left
        a, b = b, a
    if left in locked:
        return {}
    penetration = row.get("penetrationPct") or 0
    if penetration or row.get("clearanceState") == "contained":
        if a.solid() is None or b.solid() is None:
            return {}
        best = penetration
        change = {}
        for delta in _positions(a, (b.lo + b.hi) / 2.0):
            check()
            if time.monotonic() > deadline:
                break
            ratio = _overlap(a.solid(), b.solid(), delta)
            if ratio < best and ratio < assembly_interfaces.MAX_ALLOWED_PENETRATION_PCT * 0.45:
                if row.get("contactRequired") and _distance(a, b, delta)[0] > row["toleranceM"]:
                    continue
                change = {left: delta}
                best = ratio
                if ratio <= 0.05:
                    break
        return change
    if row.get("contactRequired") and row.get("gapM") and row["gapM"] > row["toleranceM"]:
        distance, witness = _distance(a, b, np.zeros(3))
        if distance <= max(a.hi - a.lo) * 0.15:
            return {left: witness[1] - witness[0]}
    return {}


def propose(path, report, check, *, seconds=12.0, state=None, bodies=None, registration=None):
    """Find independent fixes. Reject any new issue in the subsequent assembly check."""
    deadline = time.monotonic() + seconds
    if bodies is None:
        bodies = _bodies(path)
    records = report["joints"]["joints"]
    locked = {r["name"] for r in records} | {r["parent"] for r in records}
    limit = np.max([b.hi - b.lo for b in bodies.values()])
    locked.update(k for k, b in bodies.items() if np.median(b.hi - b.lo) >= limit * 0.55)
    changes = {}
    for record in records:
        if record.get("verified"):
            for hit in record.get("hits") or record.get("narrowedHits") or []:
                move = _moving_repair(
                    record,
                    hit,
                    records,
                    bodies,
                    max(0.002, 0.003 * max(bodies[hit["with"]].hi - bodies[hit["with"]].lo)),
                    deadline,
                    check,
                )
                if not move.keys() & changes.keys() and not any(
                    np.median(bodies[k].hi - bodies[k].lo) >= limit * 0.55 for k in move
                ):
                    changes.update(move)
    from . import mount_fit

    if state is not None and state.get("components"):
        changes = mount_fit.propose(state, report, bodies, changes, deadline, check, registration=registration)
        limit = mount_fit.assembly_span(bodies, limit)
    else:
        for row in report.get("interfaceChecks", []):
            if not row["ok"] and not row.get("jointCheck"):
                changes.update(_seat_repair(row, bodies, locked | changes.keys(), deadline, check))
    return _bounded_changes(changes, mount_fit.travel_limit(limit))


def _bounded_changes(changes, limit):
    """Keep directions at the travel limit despite normalization roundoff."""
    result = {}
    for k, move in changes.items():
        length = float(np.linalg.norm(move))
        if length <= limit:
            result[k] = move
        elif length - limit <= 8 * np.spacing(limit):
            result[k] = np.asarray(move) * ((limit - 4 * np.spacing(limit)) / length)
    return result


def constrain(components, length):
    """Solve the declared rest frame. Pivots move with each copy, including mirrored instances."""
    from ... import assembly_alignment
    from .assemble import _placement_pivot

    changes = assembly_alignment.solve(components, length)
    updated = {}
    for cid, comp in components.items():
        if not any(p["id"] in changes for p in comp["placements"]):
            continue
        places = []
        for p in comp["placements"]:
            new = changes.get(p["id"], p)
            pivot = _placement_pivot(comp, p)
            if pivot is not None:
                local = {"placements": [p], "joint": {"origin": pivot}}
                new = {**new, "pivotYUp": _placement_pivot(local, {**new, "pivotYUp": None})}
            places.append(new)
        item = {**comp, "placements": places}
        if (comp.get("joint") or {}).get("origin") is not None:
            item["joint"] = {**comp["joint"], "origin": places[0]["pivotYUp"]}
        updated[cid] = item
    return updated


def moved_components(components, changes):
    from .assemble import _placement_pivot

    updated = {}
    for cid, c in components.items():
        if not any(p["id"] in changes for p in c["placements"]):
            continue
        places = []
        for p in c["placements"]:
            step = changes.get(p["id"], np.zeros(3))
            shift = {**p, "centerYUp": np.add(p["centerYUp"], step).tolist()}
            pivot = _placement_pivot(c, p)
            if pivot is not None:
                shift["pivotYUp"] = np.add(pivot, step).tolist()
            places.append(shift)
        item = {**c, "placements": places}
        if (c.get("joint") or {}).get("origin") is not None:
            item["joint"] = {**c["joint"], "origin": places[0]["pivotYUp"]}
        updated[cid] = item
    return updated


def _faults(report):
    bad = {
        ("seat", *sorted(e["nodes"]))
        for e in report["interfaceChecks"]
        if not e["ok"] and not ((e.get("jointCheck") or {}).get("hits"))
    }
    for j in report["joints"]["joints"]:
        bad.update(("collision", j["name"], h["with"]) for h in j.get("hits") or [])
        if j["type"] != "fixed" and not j.get("verified"):
            bad.add(("unknown", j["name"]))
        # Nothing has to change for these, but a place where the part keeps its whole range is better.
        bad.update(("narrowed", j["name"], h["with"]) for h in j.get("narrowedHits") or [])
    return bad


def translated_bounds(bodies, moves):
    """Exact bounds from referenced vertices, before rebuilding the candidate."""
    if not bodies or not moves.keys() <= bodies.keys():
        raise ValueError("incomplete layout")
    low = np.min([b.lo + moves.get(name, 0.0) for name, b in bodies.items()], axis=0)
    high = np.max([b.hi + moves.get(name, 0.0) for name, b in bodies.items()], axis=0)
    return low, high


def evaluate(state, moves, destination, *, bodies=None):
    from copy import deepcopy

    from . import assemble, contour_fit, plan

    active = assemble._active(state)
    updates = moved_components(active, moves)
    length = state["targetLength"]
    from ... import assembly_alignment
    assembly_alignment.guard(active, {**active, **updates}, length)
    plan._check_bounds(list(updates.values()), length)
    cam = state.get("camera") or {}
    transform = None
    if bodies is not None and not any(c.get("fitting") for c in active.values()):
        low, high = translated_bounds(bodies, moves)
        origin = contour_fit._world_origin(low, high)
        if max(np.max(abs(origin)), abs(length - max(high - low))) >= max(1.0e-5, length * 1.0e-5):
            # Seat offsets are already known. Normalize once on a private copy
            # before the expensive full clearance test, including metre travel.
            updates = deepcopy({**active, **updates})
            cam, ratio = contour_fit._fit_bounds(updates, cam, low, high, length)
            transform = {"origin": origin.tolist(), "scale": ratio}
            plan._check_bounds(list(updates.values()), length)
    variant = {**state, "components": {**state["components"], **updates}, "camera": cam}
    items, owners, missing = assemble.assembly_items(variant)
    if missing:
        raise ValueError("incomplete assembly")
    component_assembly.assemble_components(items, destination)
    result = assembly_interfaces.check_assembly_interfaces(
        destination, assemble.interface_manifest(variant), owners
    )
    return updates, result, cam, transform


def _preserved(state, source, candidate, candidate_camera=None):
    """Seat repairs cannot visibly detach the base or crop the silhouette.

    Use the same measured projection, expressed in the candidate's units.
    No auto registration, reframing, or cropping are allowed for this guard.
    """
    from . import contour_fit as cf
    from . import outline_review
    from . import reference_fit as rf

    cam = state.get("camera") or {}
    path = outline_review.measured_reference(state)
    if not (path.is_file() and cam.get("target") and cam.get("image") and not cam.get("ambiguous")):
        return True, {}
    ref = rf.Reference.load(path, 448)
    before = cf._metrics(rf.Triangles.load(source), cam, ref)
    after = cf._metrics(rf.Triangles.load(candidate), candidate_camera or cam, ref)
    # Permit sub-pixel variation on long thin outlines. A mount correction
    # must not produce a new visible crop or a different overall shape.
    valid = (
        after["clipped"] <= before["clipped"] + 1.0 / ref.size[0]
        and after["iou"] >= before["iou"] - 0.005
        and after["silhouette"] >= before["silhouette"] - 1.0
    )
    return valid, {"before": before, "after": after}


def _support_changes(state, report, check):
    """Correct only copies stranded by one shared prototype-level parent.

    No movement or axis edits. A successful sibling is evidence for the
    default relationship. A candidate must be the only physical support at
    this pivot and not itself articulated. Always keep explicit bindings.
    """
    from ... import assembly_constraints as ac
    from . import assemble

    contacts = report.get("bearingContacts")
    if not contacts or report.get("clearanceStatus") != "ready":
        return {}
    parts = assemble._active(state)
    owners = state["assembly"]["owners"]
    motions = {r["name"]: r for r in report["joints"]["joints"]}
    rows = {r["nodes"][0]: r for r in report["interfaceChecks"] if r.get("jointCheck")}
    changes = {}
    bodies = None
    for cid, part in parts.items():
        joint = part.get("joint") or {}
        if (
            joint.get("type") not in ("hinge", "spin")
            or joint.get("origin") is None
            or part.get("mountOn")
            or part.get("embedIn")
            or len(part["placements"]) < 2
        ):
            continue
        default = joint["parent"]
        if default not in parts or parts[default].get("joint"):
            continue
        if not any(
            row["ok"] and row["pair"] == [cid, default] and row["jointCheck"].get("verified")
            for row in rows.values()
        ):
            continue
        for p in part["placements"]:
            pid = p["id"]
            row, motion = rows.get(pid), motions.get(pid)
            if (
                not row
                or row["ok"]
                or not motion
                or not motion.get("verified")
                or motion.get("hits")
                or "jointParent" in p
                or row["clearanceState"] != "distant"
                or row["pair"] != [cid, default]
            ):
                continue
            tol = row["toleranceM"]
            if min(ac.signed_gap(p, h) for h in parts[default]["placements"]) <= max(
                4 * tol, min(p["sizeYUp"]) * 0.5
            ):
                continue
            # Descendants are carried by the bearing and cannot support it.
            candidates = []
            for pair in contacts:
                if pid not in pair["nodes"]:
                    continue
                a, b = pair["nodes"]
                other = b if pid == a else a
                if motions.get(other, {}).get("parent") != pid:
                    candidates.append((other, pair))
            if len(candidates) != 1:
                continue
            host, witness = candidates[0]
            other = parts.get(owners.get(host))
            if (
                not other
                or other.get("joint")
                or other.get("embedIn")
                and cid in other["embedIn"]
                or host in motions
                or host in parts
                or other is part
                or witness["state"] not in ("touching", "penetrating")
                or witness.get("smallerVolumePct", 100) > 5.0
                or witness["distance"] > min(tol * 0.10, min(p["sizeYUp"]) * 0.01)
            ):
                continue
            check()
            if bodies is None:
                bodies = _bodies(Path(state["assembly"]["glbPath"]))
            import fcl

            radius = min(tol, min(p["sizeYUp"]) * 0.12)
            probe = fcl.CollisionObject(fcl.Sphere(radius), fcl.Transform(np.asarray(motion["origin"], float)))
            if not fcl.collide(
                probe,
                fcl.CollisionObject(bodies[host].surface().bvh),
                fcl.CollisionRequest(num_max_contacts=1),
                fcl.CollisionResult(),
            ):
                continue
            changes[pid] = {"before": motion["parent"], "after": host}
    return changes


def _bound_parents(parts, changes):
    from ... import assembly_constraints as ac

    updated = {}
    for cid, part in parts.items():
        if any(p["id"] in changes for p in part["placements"]):
            updated[cid] = {
                **part,
                "placements": [
                    {**p, "jointParent": changes[p["id"]]["after"]} if p["id"] in changes else p
                    for p in part["placements"]
                ],
            }
    ac.validate_parents({**parts, **updated})
    return updated


def _draft_constraints(report, moves, changes):
    """Return targeting constraints for static edits, never a clearance verdict.

    This fast path only considers measured translations and unique support
    bindings. A support and its moving descendants may travel only as
    a rigid set. Their translated world pivots are verified after export.
    """
    if not moves or not report.get("seats") or report.get("clearanceStatus") != "ready":
        return None
    joints = report["joints"]["joints"]
    protected = {x["after"] for x in changes.values()} | set(changes)

    def addressed(row):
        return row.get("verified") and all(h.get("with") in moves for h in row.get("hits") or [])

    if moves.keys() & protected or not all(addressed(row) for row in joints):
        return None
    records = []
    for j in joints:
        name, host = j["name"], j.get("parent")
        if name in changes:
            j = {**j, "parent": changes[name]["after"]}
        if name in moves or host in moves:
            if name not in moves or host not in moves or not np.array_equal(moves[name], moves[host]):
                return None
            if j.get("origin") is not None:
                j = {**j, "origin": np.add(j["origin"], moves[name]).tolist()}
        records.append(j)
    rows = []
    for row in report["interfaceChecks"]:
        left, right = row["nodes"]
        if row.get("jointCheck") and left in changes:
            rows.append({**row, "nodes": [left, changes[left]["after"]]})
        elif (row.get("jointCheck") or {}).get("hits") and addressed(row["jointCheck"]):
            rows.append(row)
        elif not row["ok"] and not (left in moves or right in moves):
            return None
        else:
            rows.append(row)
    seats = [*report["seats"], *[[k, v["after"]] for k, v in changes.items()]]
    return {**report, "interfaceChecks": rows, "seats": seats, "joints": {**report["joints"], "joints": records}}


def verified_frame(report, checked, origin, scale):
    """Every joint must still represent the same bearing after a change of units."""
    if (
        not checked.get("ok")
        or checked.get("sendBacks")
        or checked.get("clearanceStatus") != "ready"
        or len(checked.get("clearanceGroups") or []) > 1
    ):
        return False
    original = {r["name"]: r for r in report["joints"]["joints"]}
    measured = {r["name"]: r for r in checked["joints"]["joints"]}
    if measured.keys() != original.keys():
        return False
    for name, old in original.items():
        new = measured[name]
        if (
            not new.get("verified")
            or new.get("hits")
            or any(new.get(k) != old.get(k) for k in ("parent", "type")) or not joints.keeps_range(old, new)
            or (old.get("axis") is None) != (new.get("axis") is None)
            or (old.get("axis") is not None and not np.allclose(old["axis"], new["axis"], rtol=0, atol=1.0e-7))
        ):
            return False
        if old.get("origin") is not None:
            expected = (np.asarray(old["origin"]) - origin) * scale
            if new.get("origin") is None or not np.allclose(expected, new["origin"], atol=1.0e-6, rtol=0):
                return False
    return True


def _reserve_motion(report, bodies, moves, check, *, seconds=6.0):
    """Relocate only a complete, verified hinge assembly on a stationary host.

    The closest approach is measured from the high resolution sweep. A
    legal but marginal fit can become a collision as contact surfaces are
    simplified. No edits to ranges, axes, local pivots or the archive.
    """
    block = report["joints"]
    records = block["joints"]
    margins = block.get("motionMargins") or {}
    by_name = {r["name"]: r for r in records}
    updates = {}
    deadline = time.monotonic() + seconds
    for name, peak in sorted(margins.items(), key=lambda item: -item[1]["peakPct"]):
        check()
        spec = by_name.get(name)
        host = peak["with"]
        if (
            not spec
            or not spec.get("verified")
            or spec.get("hits")
            or spec.get("method") != "solid"
            or host != spec.get("parent")
            or host in by_name
            or host in moves
            or host not in bodies
            or spec.get("type") not in ("hinge", "spin")
            or spec.get("origin") is None
        ):
            continue
        group = joints._group(name, records)
        if group & (moves.keys() | updates.keys()) or not group <= bodies.keys():
            continue
        if any(not by_name[k].get("verified") or by_name[k].get("hits") for k in group):
            continue
        tol = report["contacts"]["toleranceM"]
        delta = _moving_repair(spec, peak, records, bodies, tol, deadline, check, bearing=True)
        if delta and delta.keys() == group:
            updates.update(delta)
    if not updates:
        return report, moves
    # A rigid translation carries each descendant's pivot exactly once.
    shifted = [
        {**r, "origin": np.add(r["origin"], updates[r["name"]]).tolist()}
        if r["name"] in updates and r.get("origin") is not None
        else r
        for r in records
    ]
    return {**report, "joints": {**block, "joints": shifted}}, {**moves, **updates}


def _align_static(state, report, ctx, moves, bodies):
    from . import assemble, contour_fit, plan

    if not assemble._initial_alignment(state) or not state.get("conceptPath") or not state.get("targetLength"):
        return {}
    changes = _support_changes(state, report, ctx.check_cancelled)
    constraints = report if report.get("ok") and not moves else _draft_constraints(report, moves, changes)
    if not constraints:
        return {}
    constraints, moves = _reserve_motion(constraints, bodies, moves, ctx.check_cancelled)
    if not moves:
        return {}
    active = assemble._active(state)
    parts = {**active, **moved_components(active, moves)}
    parts.update(_bound_parents(parts, changes))
    plan._check_bounds(list(parts.values()), state["targetLength"])
    draft = {**state, "components": parts}
    aligned = contour_fit.propose(draft, constraints, ctx, translations=moves)
    if not aligned:
        return {}
    offsets = {k: np.round(d, 7).tolist() for k, d in moves.items()}
    aligned["interfaces"]["corrections"] = offsets
    aligned["history"].insert(
        0,
        {
            "node": "iface",
            "moves": offsets,
            "jointParents": changes,
            "before": len(_faults(report)),
            "after": 0,
            "combined": True,
        },
    )
    return aligned


def resolve_supports(state, report, ctx):
    from . import assemble

    changes = _support_changes(state, report, ctx.check_cancelled)
    if not changes:
        return {}
    updated = _bound_parents(assemble._active(state), changes)
    candidate = {**state, "components": {**state["components"], **updated}}
    assembly = state["assembly"]
    # This is the flat, world-space preview. Parenting is written later at
    # archive and export, after the bearing hierarchy passes a fresh sweep.
    checked = assembly_interfaces.check_assembly_interfaces(
        Path(assembly["glbPath"]), assemble.interface_manifest(candidate), assembly["owners"]
    )
    ctx.check_cancelled()
    if (
        checked.get("clearanceStatus") != "ready"
        or not _faults(checked) < _faults(report)
        or (not checked["ok"] and not _faults(checked))
    ):
        return {}
    original = {r["name"]: r for r in report["joints"]["joints"]}
    measured = {r["name"]: r for r in checked["joints"]["joints"]}
    if measured.keys() != original.keys():
        return {}
    for name, old in original.items():
        new = measured[name]
        expected = changes[name]["after"] if name in changes else old.get("parent")
        if (
            new.get("parent") != expected
            or any(new.get(k) != old.get(k) for k in ("axis", "origin", "type")) or not joints.keeps_range(old, new)
            or name in changes
            and (not new.get("verified") or new.get("hits"))
        ):
            return {}
    checked.update({k: report[k] for k in ("corrections", "correctionView", "worldTransform") if k in report})
    return {
        "interfaces": checked,
        "components": updated,
        "history": [
            {
                "node": "iface",
                "jointParents": changes,
                "before": len(_faults(report)),
                "after": len(_faults(checked)),
            }
        ],
    }


def resolve(state, report, ctx):
    """Publish only corrections whose actual assembled mesh passes another full sweep."""
    reserve = (report.get("joints") or {}).get("motionMargins")
    if (not _faults(report) and not reserve) or report.get("clearanceStatus") != "ready":
        return {}
    assembly = state["assembly"]
    source = Path(assembly["glbPath"])
    bodies = _bodies(source)
    registration = {}
    moves = (
        {}
        if report.get("ok") and not _faults(report)
        else propose(source, report, ctx.check_cancelled, state=state, seconds=18.0, bodies=bodies,
                     registration=registration)
    )
    if not moves and not reserve and not registration:
        return {}
    ctx.check_cancelled()
    # A trial can combine seating, parenting and image alignment into one
    # file. On any inconclusive measurement the ordinary staged checks run.
    try:
        import cv2
        from scipy.spatial import QhullError

        try:
            # Longer witness shifts must not leak into the independent
            # placement path if the combined trial does not verify.
            aligned = _align_static(state, report, ctx, {**registration, **moves}, bodies)
        except (cv2.error, QhullError, np.linalg.LinAlgError) as exc:
            raise ValueError("unreliable projection") from exc
        if aligned:
            return aligned
    except (ValueError, ArithmeticError, OSError) as exc:
        ctx.log(f"placement_fit: combined alignment trial skipped ({str(exc)})")
    if not moves:
        return {}
    # When independent spans also need repair, check the combined candidate
    # before normalizing the assembly. A failed trial retains the ordinary
    # seat-only path. User revisions are never resplit.
    from . import assemble, span_fit
    from ...store import Problem

    if assemble._initial_alignment(state) and state.get("targetLength"):
        try:
            divided = span_fit.repair(state, report, ctx, moves=moves, bodies=bodies)
        except (ValueError, ArithmeticError, OSError, Problem) as exc:
            ctx.log(f"placement_fit: combined span trial skipped ({str(exc)})")
            divided = {}
        if divided:
            return divided
    destination = ctx.new_dir() / "fitted.glb"
    updates, checked, cam, transform = evaluate(state, moves, destination, bodies=bodies)
    if checked["clearanceStatus"] != "ready" or not _faults(checked) < _faults(report):
        return {}
    if not checked["ok"] and not _faults(checked):
        return {}
    if len(checked.get("clearanceGroups") or []) > max(1, len(report.get("clearanceGroups") or [])):
        return {}
    preserved, delta = _preserved(state, source, destination, cam)
    if not preserved:
        return {}
    ctx.check_cancelled()
    saved = assemble.save_stage(ctx, state, destination, "iface")
    offsets = {k: np.round(delta, 7).tolist() for k, delta in moves.items()}
    if transform:
        checked["worldTransform"] = transform
    return {
        "components": updates,
        **({"camera": cam} if transform and cam else {}),
        "interfaces": {**checked, "corrections": offsets, "correctionView": delta},
        "assembly": {**assembly, "assetId": saved["id"], "glbPath": str(destination)},
        "history": [
            {"node": "iface", "moves": offsets, "before": len(_faults(report)), "after": len(_faults(checked))},
            *([{"node": "iface", "worldTransform": transform}] if transform else []),
        ],
    }
