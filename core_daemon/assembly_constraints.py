"""Assembly constraints in metres. Plans use Y-up local axes and world bearing centres."""

from __future__ import annotations

from itertools import product

import numpy as np

from . import joints
from .component_assembly import placement_rotation


def mount_instances(component, name, candidates):
    """Resolve a declared mount without inferring a binding from distance or list order."""
    hosts = set(candidates)
    if len(hosts) <= 1:
        return hosts
    rule = (component.get("fitting") or {}).get(name, {})
    return {m["target"] for m in rule.get("mates", ())
            if m.get("surface") in ("touch", "embed") and m["target"] in hosts}


def joint_axis(component, place):
    spec = component.get("joint") or {}
    if spec.get("type") in (None, "fixed"):
        return None
    axis = spec["axis"]
    direction = np.eye(3)["XYZ".index(axis)] if isinstance(axis, str) else np.array(axis, float)
    if place.get("mirrorX"):
        direction[0] *= -1
        if spec["type"] != "slide":
            direction *= -1  # rotation is an axial vector
    return (placement_rotation(place) @ direction).tolist()


def mounted_planes(components):
    """Centre coordinates already shared at an explicit rigid mount in the submitted layout.

    Only image fitting uses these constraints. A drawing cannot establish that an existing
    registration should be broken. No snapping, matching by proximity or choice between copies.
    An explicit repositioning or a physical repair supplies its own new layout.
    """
    planes = {}
    for component in components.values():
        if component.get("joint"):
            continue
        for key in component.get("mountOn") or ():
            host = components[key]
            if host.get("joint") or len(host["placements"]) != 1:
                continue
            anchor, = host["placements"]
            for place in component["placements"]:
                for axis, (a, b) in enumerate(zip(place["centerYUp"], anchor["centerYUp"], strict=True)):
                    if a == b:
                        planes.setdefault(place["id"], set()).add(axis)
                        planes.setdefault(anchor["id"], set()).add(axis)
    return planes


def frame(p):
    axes = placement_rotation(p)
    half = np.array(p["sizeYUp"], float) / 2
    return np.array(p["centerYUp"], float), axes, half


def signed_gap(a, b):
    """Separation on all 15 OBB axes. Negative means volume overlap."""
    ca, ra, ha = frame(a)
    cb, rb, hb = frame(b)
    cross = np.cross(ra.T[:, None, :], rb.T[None, :, :]).reshape(-1, 3)
    lengths = np.linalg.norm(cross, axis=1)
    valid = lengths > 1.0e-7
    directions = np.vstack((ra.T, rb.T, cross[valid] / lengths[valid, None]))
    return float(
        np.max(np.abs(directions @ (ca - cb)) - np.abs(directions @ ra) @ ha - np.abs(directions @ rb) @ hb)
    )


def face_seat(a, b, tolerance):
    """Infer a seam only where two opposed OBB faces overlap in area.

    A zero SAT gap also occurs at a corner or a pair of skew edges. Neither
    defines a seat for a detailed mesh. Declared interfaces bypass this test.
    """
    ca, ra, ha = frame(a)
    cb, rb, hb = frame(b)
    delta = cb - ca
    align = abs(ra.T @ rb)
    for i, j in zip(*np.where(align > 0.99985)):
        na, nb = ra[:, i], rb[:, j]
        # Test each face centre against the other face's plane. This
        # excludes a long, slightly tilted rail touching only at one end.
        if (
            max(
                abs(abs(delta @ na) - ha[i] - hb[j] * align[i, j]),
                abs(abs(delta @ nb) - hb[j] - ha[i] * align[i, j]),
            )
            > tolerance
        ):
            continue
        # Rectangle SAT on both sets of tangents. A shared edge alone
        # cannot establish an inferred attachment, even on a thin part.
        tangent_a = np.arange(3) != i
        tangent_b = np.arange(3) != j
        span = align[tangent_a][:, tangent_b]
        gap_a = abs(delta @ ra[:, tangent_a]) - ha[tangent_a] - span @ hb[tangent_b]
        gap_b = abs(delta @ rb[:, tangent_b]) - hb[tangent_b] - span.T @ ha[tangent_a]
        inset = min(tolerance * 0.25, ha[tangent_a].min() * 0.2, hb[tangent_b].min() * 0.2)
        if max(gap_a.max(), gap_b.max()) < -inset:
            return True
    return False


def corners(place):
    centre, axes, half = frame(place)
    return centre + (np.asarray(list(product((-1, 1), repeat=3))) * half) @ axes.T


def _parent(anchor, parents):
    return min(parents, key=lambda p: np.linalg.norm(np.subtract(p["centerYUp"], anchor)))["id"]


def parent_choices(components, component, place):
    """An individual bearing can target a different host or a specific copy."""
    parent = place.get("jointParent", (component.get("joint") or {}).get("parent"))
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError(f"jointParent of {place['id']} must name a support")
    if components.get(parent):
        return components[parent]["placements"]
    matches = [p for c in components.values() if c for p in c["placements"] if p["id"] == parent]
    if len(matches) != 1:
        raise ValueError(f"Unknown jointParent {parent} for {place['id']}")
    return matches


def validate_parents(components):
    from .workflow.model3d.assemble import _placement_pivot

    links = {}
    for c in components.values():
        if not c:
            continue
        for p in c["placements"]:
            if not c.get("joint"):
                if "jointParent" in p:
                    raise ValueError(f"jointParent on a non-jointed member {p['id']}")
                continue
            candidates = parent_choices(components, c, p)
            if any(a["id"] == p["id"] for a in candidates):
                raise ValueError(f"A bearing cannot attach to itself: {p['id']}")
            links[p["id"]] = _parent(_placement_pivot(c, p) or p["centerYUp"], candidates)
    resolved = set()
    for start, name in links.items():
        if start in resolved:
            continue
        path = {start}
        while name in links and name not in resolved:
            if name in path:
                raise ValueError(f"Cyclic jointParent at {name}")
            path.add(name)
            name = links[name]
        resolved.update(path)


def bearing_tolerance(length):
    return max(0.002, length * 0.003)


def distant_bearings(components, length):
    """Find impossible seats at blockout. Only a new plan can change the owner."""
    issues = []
    for c in components.values():
        if not c or not c.get("joint"):
            continue
        for p in c["placements"]:
            choices = parent_choices(components, c, p)
            distance = min(signed_gap(p, host) for host in choices)
            if distance <= bearing_tolerance(length):
                continue
            candidates = [
                other["id"]
                for peer in components.values()
                if peer and peer is not c
                for other in peer["placements"]
                if abs(signed_gap(p, other)) <= max(0.002, length * 0.006)
            ]
            owner = p.get("jointParent", c["joint"]["parent"])
            issues.append(
                f"{p['id']} bearing is {distance:.4g} m away from host {owner}. "
                f"Check position and jointParent. Close boxes {candidates[:6]}."
            )
    return issues


def envelopes(components, local_axes=True):
    """Reserve the swept volume of each moving assembly, including all descendants.

    These bounds are planning aids only. The final mesh sweep is authoritative.
    """
    from .workflow.model3d.assemble import _placement_pivot

    placed = {p["id"]: p for c in components.values() for p in c["placements"]}
    nodes = {}
    owner = {}
    for cid, c in components.items():
        joint = c.get("joint")
        if not joint or joint.get("parent") not in components:
            continue
        for p in c["placements"]:
            key = p["id"]
            owner[key] = cid
            origin = _placement_pivot(c, p) or p["centerYUp"]
            axis = joint_axis(c, p) if local_axes else joint.get("axis")
            nodes[key] = {
                **joint,
                "axis": axis,
                "origin": origin,
                "parent": _parent(origin, parent_choices(components, c, p)),
            }
            if joint["type"] == "spin":
                nodes[key].pop("range", None)
            if joint["type"] == "slide":
                nodes[key].pop("origin", None)
    records = joints.declare(nodes, list(placed))
    result = {}
    for r in records:
        if r["type"] == "fixed":
            continue
        key = r["name"]
        members = joints._group(key, records)
        origin = r.setdefault("origin", placed[key]["centerYUp"])
        points = np.vstack([corners(placed[name]) for name in sorted(members)])
        # Sampled extrema with a geometric bound for the arc between samples.
        lo, hi = r["declaredRange"]
        angles = [lo, hi] if r["type"] == "slide" else np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / 10)) + 1))
        transforms = np.stack([joints._matrix(r, x) for x in angles])
        track = (points @ transforms[:, :, :3].transpose(0, 2, 1) + transforms[:, None, :, 3]).reshape(-1, 3)
        radius = np.max(np.linalg.norm(points - np.array(origin), axis=1))
        pad = 0.0 if r["type"] == "slide" else radius * (1 - np.cos(np.deg2rad(5)))
        lower, upper = track.min(0) - pad, track.max(0) + pad
        nearby = []
        for name, p in placed.items():
            if name in members or name == r["parent"]:
                continue
            c, axes, half = frame(p)
            reach = np.abs(axes) @ half
            if (c + reach >= lower).all() and (c - reach <= upper).all():
                nearby.append(name)
        result[key] = {
            "prototype": owner[key],
            "parent": r["parent"],
            "origin": list(origin),
            "axis": list(r["axis"]),
            "members": sorted(members),
            "box": [lower.round(4).tolist(), upper.round(4).tolist()],
            "nearby": nearby,
        }
    return result


def seats(clearance, tol):
    """Record a spanning forest of measured contacts, strongest connections first."""
    parent = {}

    def root(k):
        while k in parent:
            k = parent[k]
        return k

    rows = sorted(
        clearance.get("pairs", []), key=lambda p: (p["distance"], -p.get("smallerVolumePct", 0.0), p["nodes"])
    )
    result = []
    for row in rows:
        if row["distance"] > tol and row["state"] not in ("contained", "penetrating", "crossing"):
            continue
        a, b = row["nodes"]
        x, y = root(a), root(b)
        if x != y:
            parent[x] = y
            result.append([a, b])
    return result


def span_seats(placements, owners, pairs, checks, tolerance):
    """Require both ends of an interrupted run to meet the actual inserted body at every LOD."""
    from .i18n import tr

    for key, pl in placements.items():
        host = pl.get("spanSeat")
        if not host:
            continue
        if not isinstance(host, str) or host == key or key not in owners or host not in owners:
            raise ValueError("invalid span seat")
        pair = pairs.get((key, host)) or {}
        gap = pair.get("distance")
        attached = gap is not None and gap <= tolerance
        # Retain all existing contact, penetration and joint findings. A
        # nearest-neighbour declaration alone can point to a different copy.
        matching = [r for r in checks if set(r["nodes"]) == {key, host}]
        if attached and matching:
            for row in matching:
                row["contactRequired"] = True
            continue
        yield {
            "nodes": [key, host],
            "pair": [owners[key], owners[host]],
            "gapM": gap,
            "penetrationPct": pair.get("smallerVolumePct"),
            "clearanceState": pair.get("state", "distant"),
            "toleranceM": tolerance,
            "contactRequired": True,
            "jointCheck": None,
            "ok": attached,
            "mismatches": [] if attached else [tr("分段组件 {a} 未接触指定的组件 {b}", a=key, b=host)],
        }


def mating_checks(spec, placements, owners, length, observations, tolerance):
    """Check instance datums and the corresponding measured GLB surfaces independently."""
    from . import assembly_alignment
    from .i18n import tr

    for datum in assembly_alignment.errors(placements, spec, length):
        a, b = datum["nodes"]
        req = spec[a]["mates"][datum["mate"]]
        mode = req.get("surface")
        measured = observations.get(tuple(sorted((a, b)))) or {}
        state, gap = measured.get("state"), measured.get("distance")
        ok = datum["ok"]
        allowed = tolerance
        if mode == "touch":
            ok = ok and gap is not None and gap <= tolerance and state in ("clear", "touching")
        elif mode == "embed":
            ok = ok and state in ("contained", "penetrating")
        elif mode == "gap":
            # A positive separation cannot be witnessed by a tolerance band containing zero.
            allowed = min(tolerance, req["gapM"] / 2)
            ok = ok and gap is not None and state == "clear" and abs(gap - req["gapM"]) <= allowed
        evidence = {**datum, "surface": mode, "gapM": gap, "targetGapM": req.get("gapM"),
                    "clearanceState": state, "toleranceM": allowed, "penetrationPct": measured.get("smallerVolumePct")}
        issues = [] if ok else [tr("实例 {a} 和 {b} 的装配约束未满足。{reason}", a=a, b=b,
                                  reason=str({k: v for k, v in evidence.items() if v is not None and k not in ("nodes", "ok")}))]
        yield {**evidence, "ok": ok, "pair": [owners[a], owners[b]], "contactRequired": mode == "touch",
               "jointCheck": None, "mismatches": issues}


def extra_checks(clearance, owners, embedded, checks, tol, max_penetration):
    """Keep a connected physical assembly and check collisions beyond known seats."""
    from .i18n import tr

    if clearance.get("status") == "single":
        return []
    rows = clearance.get("pairs") or []
    seen = {frozenset(c["nodes"]) for c in checks if not c["ok"]}
    roots = {name: name for name in owners}

    def find(name):
        while name != roots[name]:
            name = roots[name]
        return name

    def connect(a, b):
        roots[find(a)] = find(b)

    findings = []

    def flag(row, what):
        a, b = row["nodes"]
        if frozenset((a, b)) not in seen:
            findings.append(
                {
                    "nodes": [a, b],
                    "pair": [owners[a], owners[b]],
                    "gapM": row.get("distance"),
                    "penetrationPct": row.get("smallerVolumePct"),
                    "clearanceState": row["state"],
                    "toleranceM": tol,
                    "contactRequired": False,
                    "jointCheck": None,
                    "ok": False,
                    "mismatches": [what],
                }
            )

    allowed = set()
    for check in checks:
        if check.get("ok") and check.get("surface") == "gap":
            # A verified positive gap is a deliberate relationship, not mesh contact.
            connect(*check["nodes"])
        if check.get("ok") and check.get("surface") == "embed":
            allowed.add(frozenset(check["nodes"]))
    for row in rows:
        a, b = row["nodes"]
        state = row["state"]
        if row["distance"] <= tol or state in ("contained", "penetrating", "crossing"):
            connect(a, b)
        if frozenset((owners[a], owners[b])) in embedded or frozenset((a, b)) in allowed:
            continue
        pct = row.get("smallerVolumePct")
        if state == "contained" or (pct is not None and pct > max_penetration):
            flag(row, tr("组件 {a} 与 {b} 存在非预期穿插", a=a, b=b))
        elif state in ("crossing", "uncertain"):
            flag(row, tr("无法确认组件 {a} 和 {b} 之间的安全间隙", a=a, b=b))
    if clearance.get("status") == "ready":
        for row in sorted(rows, key=lambda r: r["distance"]):
            a, b = row["nodes"]
            if find(a) != find(b):
                flag(
                    row,
                    tr(
                        "装配存在断开的结构，{a} 与 {b} 最小间距为 {gap} 米",
                        a=a,
                        b=b,
                        gap=round(row["distance"], 5),
                    ),
                )
                connect(a, b)
        if len({find(k) for k in owners}) > 1:
            a = next(iter(owners))
            b = next(k for k in owners if find(k) != find(a))
            flag({"nodes": [a, b], "state": "distant"}, tr("装配存在互不相连的结构"))
    return findings
