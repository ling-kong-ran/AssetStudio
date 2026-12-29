"""Explicit instance constraints on the placement frames in a component plan.

Anchors are dimensionless fractions of the full local extents relative to the centre.
Offsets are metres in the target frame. Rigid transforms include the placement mirror.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from .component_assembly import placement_rotation

TRANSLATION = ("x", "y", "z")
ROTATION = ("rotationYDeg", "rotationXDeg", "rotationZDeg")
FIELDS = (*TRANSLATION, *ROTATION)
KINDS = ("point", "projection", "plane", "axis")
SURFACES = ("touch", "embed", "gap")

GUIDE = """
An optional member field fitting maps an exact placement ID to {free:[...], mates:[...]}.
A placement ID is the member ID followed by an underscore and the 1-based pose number unless explicitly supplied.
free lists the only adjustable world translation coordinates x,y,z and intrinsic angles rotationYDeg,rotationXDeg,rotationZDeg.
[] locks the pose. Each mate has target (other placement ID), kind, local, remote and offsetM.
local and remote are XYZ points in the two respective local frames, measured from their centres in fractions
of full width, height and depth. offsetM is an XYZ displacement in target local metres added to remote.
kind point brings the points together. projection places local on the plane through the displaced remote with
targetDirection as normal. plane additionally aligns direction with targetDirection. axis aligns both directed
axes through the points, leaving motion along the line free. direction and targetDirection are nonzero XYZ
vectors in the respective local frames before mirroring. Only include directions used by the kind.
An optional surface on a mate requests a mesh test for this exact instance pair. touch requires contact, embed
requires actual intersection, gap requires a positive gapM in metres between surfaces and permits separation.
A mountOn still requires contact for every copy. A free motion here concerns fitting only. joint defines animation.
The solver keeps the authored dimensions. It reports missing targets and conflicting constraints.
"""


def _vector(value, name):
    if (not isinstance(value, list) or len(value) != 3 or
            any(type(x) not in (int, float) or not np.isfinite(x) for x in value)):
        raise ValueError(f"{name} must be three finite numbers")
    return np.asarray(value, dtype=float)


def _unit(value, name):
    v = _vector(value, name)
    length = np.linalg.norm(v)
    if not length or not np.isfinite(length):
        raise ValueError(f"{name} must be a nonzero direction")
    return v / length


def rules(components):
    """Check exact identities, including repeated placements of the same prototype."""
    result = {}
    owners = {p["id"]: key for key, c in components.items() for p in c["placements"]}
    surfaces = {}
    for cid, c in components.items():
        data = c.get("fitting")
        if data is None:
            continue
        if not isinstance(data, dict):
            raise ValueError(f"fitting on {cid} must map placement IDs to constraints")
        for key, item in data.items():
            if owners.get(key) != cid or key in result:
                raise ValueError(f"fitting must name a placement of {cid}, got {key}")
            if not isinstance(item, dict) or set(item) != {"free", "mates"}:
                raise ValueError(f"fitting of {key} requires exactly free and mates")
            free, mates = item["free"], item["mates"]
            if (not isinstance(free, list) or any(k not in FIELDS for k in free) or len(set(free)) != len(free)):
                raise ValueError(f"free on {key} must contain distinct coordinates from {FIELDS}")
            if not isinstance(mates, list):
                raise ValueError(f"mates on {key} must be an array")
            for i, m in enumerate(mates):
                context = f"{key}.mates[{i}]"
                if not isinstance(m, dict) or m.get("kind") not in KINDS:
                    raise ValueError(f"{context} needs kind in {KINDS}")
                target = m.get("target")
                if not isinstance(target, str) or target not in owners or target == key:
                    raise ValueError(f"{context} needs another placement as target, got {target}")
                fields = {"kind", "target", "local", "remote", "offsetM"}
                for name in ("local", "remote", "offsetM"):
                    _vector(m.get(name), f"{context}.{name}")
                if m["kind"] != "point":
                    _unit(m.get("targetDirection"), context + ".targetDirection")
                    fields.add("targetDirection")
                if m["kind"] in ("plane", "axis"):
                    _unit(m.get("direction"), context + ".direction")
                    fields.add("direction")
                if "surface" in m:
                    fields.add("surface")
                    if m["surface"] not in SURFACES:
                        raise ValueError(f"surface on {context} must be one of {SURFACES}")
                    if m["surface"] == "gap":
                        fields.add("gapM")
                        g = m.get("gapM")
                        if type(g) not in (float, int) or not np.isfinite(g) or g <= 0:
                            raise ValueError(f"{context}.gapM must be positive metres")
                        if (owners[target] in (c.get("mountOn") or ()) or cid in (components[owners[target]].get("mountOn") or ())
                                or owners[target] in (c.get("embedIn") or ()) or cid in (components[owners[target]].get("embedIn") or ())):
                            raise ValueError(f"{key} and {target} request both a gap and contact or embedding")
                    pair = tuple(sorted((key, target)))
                    mode = m["surface"], m.get("gapM")
                    if surfaces.setdefault(pair, mode) != mode:
                        raise ValueError(f"conflicting surface requests for {key} and {target}")
                if set(m) != fields:
                    raise ValueError(f"invalid fields on {context}, expected {sorted(fields)}")
            result[key] = item
    return result


def participants(spec):
    return set(spec) | {m["target"] for row in spec.values() for m in row["mates"]}


def fixed_poses(spec):
    """Prove immobility from declared locks and point mates alone.

    With both orientations fixed, coincidence fixes the full translation between
    two frames. Propagate in either direction, including through repeated copies.
    An unanchored cycle, a sliding contact or a free rotation is not proof.
    """
    from collections import defaultdict

    links = defaultdict(set)
    fixed = participants(spec) - {key for key, rule in spec.items() if rule["free"]}
    rotating = {key for key, rule in spec.items() if set(rule["free"]).intersection(ROTATION)}
    for key, rule in spec.items():
        for mate in rule["mates"]:
            target = mate["target"]
            if mate["kind"] == "point" and key not in rotating and target not in rotating:
                links[key].add(target)
                links[target].add(key)
    todo = list(fixed)
    while todo:
        new = links[todo.pop()] - fixed
        todo.extend(new)
        fixed.update(new)
    return fixed


def _frame(p):
    basis = placement_rotation(p)
    if p.get("mirrorX"):
        basis[:, 0] *= -1
    return np.asarray(p["centerYUp"]), basis, np.asarray(p["sizeYUp"])


def _directions(mate, target_basis):
    """Return the displacement rows that must stay zero, in world space."""
    if mate["kind"] == "point":
        return np.eye(3), None
    normal = target_basis @ _unit(mate["targetDirection"], "targetDirection")
    along = np.outer(normal, normal)
    return (np.eye(3) - along if mate["kind"] == "axis" else along), normal


def translation_constraints(poses, spec):
    """Relative translations at fixed orientation, including mirrored target frames."""
    for key, row in spec.items():
        for mate in row["mates"]:
            target = mate["target"]
            yield key, target, _directions(mate, _frame(poses[target])[1])[0]


def _residuals(poses, spec):
    frames = {k: _frame(poses[k]) for k in participants(spec)}
    for key, rule in spec.items():
        a, ra, sa = frames[key]
        for i, m in enumerate(rule["mates"]):
            b, rb, sb = frames[m["target"]]
            delta = a - b + ra @ (sa * m["local"]) - rb @ (sb * m["remote"] + m["offsetM"])
            direction = np.zeros(3)
            projection, normal = _directions(m, rb)
            delta = projection @ delta
            if m["kind"] in ("axis", "plane"):
                direction = ra @ _unit(m["direction"], "direction") - normal
            yield key, i, m, delta, direction


def errors(poses, spec, length):
    """Numeric tolerance is one part per million of the assembly length and a microradian."""
    for key, i, m, delta, direction in _residuals(poses, spec):
        distance = float(np.linalg.norm(delta))
        angle = float(2 * np.arcsin(min(1., np.linalg.norm(direction) / 2)))
        yield {"nodes": [key, m["target"]], "mate": i, "kind": m["kind"], "errorM": distance,
               "errorRad": angle, "ok": distance <= length * 1e-6 and angle <= 1e-6}


def validate(poses, spec, length):
    rejected = [e for e in errors(poses, spec, length) if not e["ok"]]
    if rejected:
        raise ValueError("Conflicting or locked placement constraints. Check free coordinates and anchors. " +
                         " | ".join(f"{e['nodes']} mate {e['mate']} ({e['kind']}): "
                                    f"{e['errorM']:.7g} m, {e['errorRad']:.7g} rad" for e in rejected))


def guard(before, current, length):
    """Reject implicit fitting, scaling, and movement of locked degrees of freedom."""
    if not any(c.get("fitting") for c in before.values()):
        return
    spec = rules(before)
    placements = {p["id"]: p for c in current.values() for p in c["placements"]}
    protected = participants(spec)
    for comp in before.values():
        for p in comp["placements"]:
            name = p["id"]
            if name not in protected:
                continue
            q = placements.get(name)
            if not q or p["sizeYUp"] != q["sizeYUp"] or bool(p.get("mirrorX")) != bool(q.get("mirrorX")):
                raise ValueError(f"{name} has a constrained local frame. Preserve the instance, size and mirror.")
            free = spec[name]["free"] if name in spec else ()
            for axis, key in enumerate(TRANSLATION):
                if key not in free and p["centerYUp"][axis] != q["centerYUp"][axis]:
                    raise ValueError(f"locked {key} on {name}")
            for key in ROTATION:
                if key not in free and p.get(key, 0.) != q.get(key, 0.):
                    raise ValueError(f"locked {key} on {name}")
    validate(placements, spec, length)


def solve(components, length):
    """Return only changes. Solve the linear translation problem directly, including cycles."""
    spec = rules(components)
    if not spec:
        return {}
    poses = {p["id"]: p for c in components.values() for p in c["placements"]}
    selected = participants(spec)
    variables = [(k, field) for k in sorted(spec) for field in FIELDS if field in spec[k]["free"]]
    if not variables or all(e["ok"] for e in errors(poses, spec, length)):
        validate(poses, spec, length)
        return {}
    candidate = {k: deepcopy(poses[k]) for k in selected}

    def residual(values):
        for (k, field), step in zip(variables, values, strict=True):
            if field in TRANSLATION:
                i = TRANSLATION.index(field)
                candidate[k]["centerYUp"][i] = poses[k]["centerYUp"][i] + float(step * length)
            else:
                candidate[k][field] = poses[k].get(field, 0.) + float(np.degrees(step))
        return np.concatenate([np.r_[d / length, v] for _, _, _, d, v in _residuals(candidate, spec)])

    zero = np.zeros(len(variables))
    start = residual(zero)
    if all(field in TRANSLATION for _, field in variables):
        matrix = np.column_stack([residual(e) - start for e in np.eye(len(zero))])
        delta = np.linalg.lstsq(matrix, -start, rcond=None)[0]
    else:
        delta = least_squares(residual, zero, gtol=1e-12, ftol=1e-12, xtol=1e-12).x
    # A rank-deficient linear solve can return roundoff on an already satisfied axis.
    # Keep its original coordinate and mesh bytes. Validate the result after removing it.
    delta[np.abs(delta) <= np.finfo(float).eps * max(1., np.linalg.norm(delta))] = 0.
    residual(delta)
    validate(candidate, spec, length)
    return {k: p for k, p in candidate.items() if p != poses[k]}
