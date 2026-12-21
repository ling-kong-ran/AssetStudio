"""Fit fixed spans between measured seats without moving either support."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...assembly_constraints import face_seat, frame


def divide(run, insert, suffix, *, allowance=0.0):
    """Return the two installed lengths in the original local axes. No axis-aligned world bounds."""
    ca, ra, ha = frame(run)
    cb, rb, hb = frame(insert)
    rotation = abs(ra.T @ rb)
    if rotation.max(axis=0).min() < 0.99999:
        return []
    center = ra.T @ (cb - ca)
    half = rotation @ hb
    axis = int(ha.argmax())
    cross = np.arange(3) != axis
    if ha[axis] < 3.2 * max(ha[cross]):
        return []
    overlap = np.minimum(ha, center + half) - np.maximum(-ha, center - half)
    coverage = overlap[cross] / (2 * ha[cross])
    if coverage.min() < 0.74 or coverage.max() < 0.98:
        return []
    left, right = center[axis] - half[axis], center[axis] + half[axis]
    lengths = [left + ha[axis], ha[axis] - right]
    if min(lengths) < max(0.37 * ha[axis], 1.7 * min(ha[cross])) or half[axis] < ha[axis] * 0.16:
        return []
    result = []
    for index, (side, size) in enumerate(zip([-1, 1], lengths, strict=True)):
        size += min(allowance, size * 0.02, half[axis] * 0.025)
        offset = side * (ha[axis] - size / 2)
        dims = ha * 2
        dims[axis] = size
        name = run["id"] if index == 0 else suffix
        result.append(
            {
                **{k: v for k, v in run.items() if k not in {"imageBox", "pivotYUp"}},
                "id": name,
                "spanSeat": insert["id"],
                "centerYUp": (ca + offset * ra[:, axis]).tolist(),
                "sizeYUp": dims.tolist(),
            }
        )
    return result


def candidates(parts, report, *, moved=()):
    """Propose only proven penetrations across the interior of a fixed repeating member.

    Never infer a cut from a concept silhouette, component names or box overlap alone.
    Keep the source geometry, its material slots and every other instance unchanged.
    """
    if report.get("clearanceStatus") != "ready" or report.get("ok"):
        return {}
    from .plan import MAX_PLACEMENTS

    placements = {p["id"]: (cid, p) for cid, c in parts.items() for p in c["placements"]}
    # A position correction and an interrupted span can be trialled together
    # only when neither endpoint of that span has moved. The eventual full
    # inspection must still check *all* pairs, including the translated ones.
    failures = [
        x for x in report.get("interfaceChecks", ()) if not x["ok"] and set(x["nodes"]).isdisjoint(moved)
    ]
    if not 1 <= len(failures) <= 3 or len(placements) + len(failures) > MAX_PLACEMENTS:
        return {}
    reserved = {key.casefold() for key in (*placements, *parts)}
    locked = {name for j in report["joints"]["joints"] for name in (j["name"], j["parent"])}
    locked.update(p["spanSeat"] for _, p in placements.values() if p.get("spanSeat"))
    locked.update(p["jointParent"] for _, p in placements.values() if p.get("jointParent"))
    locked.update(c["joint"]["parent"] for c in parts.values() if c.get("joint"))
    edits = {}
    for issue in failures:
        if (
            issue.get("clearanceState") != "penetrating"
            or issue.get("contactRequired")
            or issue.get("jointCheck")
            or not issue.get("penetrationPct")
        ):
            return {}
        a, b = issue["nodes"]
        if not {a, b} <= placements.keys() or {a, b} & locked:
            return {}
        for key, other in ((a, b), (b, a)):
            cid, run = placements[key]
            nid, insert = placements[other]
            c, n = parts[cid], parts[nid]
            if (
                len(c["placements"]) < 2
                or cid == nid
                or c.get("assembly") != n.get("assembly")
                or not c.get("mountOn")
                or not n.get("mountOn")
                or c.get("joint")
                or n.get("joint")
                or c.get("thin")
                or n.get("thin")
                or cid in locked
                or nid in locked
                or run.get("pivotYUp")
                or insert.get("pivotYUp")
                or run.get("spanSeat")
                or insert.get("spanSeat")
                or any(host in (x.get(f) or []) for host, x in ((cid, n), (nid, c)) for f in ("embedIn", "mountOn"))
            ):
                continue
            suffix = key[:50] + "_end"
            if suffix.casefold() in reserved:
                continue
            segments = divide(run, insert, suffix, allowance=0.85 * issue["toleranceM"])
            if not segments:
                continue
            edits[key] = segments
            reserved.add(suffix.casefold())
            locked.update((key, other))
            break
        else:
            return {}
    return edits


def _extend(run, host, back, bodies, tol, length, check):
    """Advance the free end along the member's own axis, fixing the seated end.

    The closest point on a sloping support can lie below the end of the
    member. Advance by *at most* the current separation, then measure
    again. Only the face at the advancing end may supply the witness.
    """
    from .placement_fit import _distance

    centre, axes, half = frame(run)
    axis = int(half.argmax())
    width = 2 * half[axis]
    if width < 3.6 * half.min() or width > 0.30 * length:
        return None
    direction = axes[:, axis]
    delta = np.asarray(host["centerYUp"]) - centre
    if delta @ direction < 0:
        direction = -direction

    def end_seat(p, sign):
        c, basis, h = frame(p)
        gap = (c - centre) @ (direction * sign) - half[axis] - abs(direction @ basis) @ h
        return abs(gap) <= tol and face_seat(run, p, tol)

    if not end_seat(host, 1) or not any(end_seat(p, -1) for p in back):
        return None
    reach = min(0.38 * width, 0.04 * length)
    offset = 0.0
    for _ in range(10):
        check()
        shift = direction * offset
        gap, witness = _distance(bodies[run["id"]], bodies[host["id"]], shift)
        if gap < tol * 0.08:
            break
        if (
            (witness[0] - centre - shift) @ direction < 0.84 * half[axis]
            or (witness[1] - witness[0]) @ direction < 0.6 * gap
            or gap + offset > reach
        ):
            return None
        offset += gap
    else:
        return None
    if offset <= tol:
        return None
    dims = half * 2
    dims[axis] += offset
    return {
        **run,
        "sizeYUp": dims.tolist(),
        "centerYUp": (centre + direction * (offset * 0.5)).tolist(),
        "spanSeat": host["id"],
    }


def extensions(parts, report, bodies, length, check, *, moved=()):
    """Only adjust a fixed filler between two proven, opposing seats."""
    if report.get("clearanceStatus") != "ready" or report.get("ok"):
        return {}
    placements = {p["id"]: (cid, p) for cid, c in parts.items() for p in c["placements"]}
    failures = [r for r in report["interfaceChecks"] if not r["ok"] and set(r["nodes"]).isdisjoint(moved)]
    if not 1 <= len(failures) <= 6 or any(
        not r.get("contactRequired") or r.get("jointCheck") or r.get("clearanceState") != "clear"
        or not r.get("gapM") or r["gapM"] <= r["toleranceM"] for r in failures
    ):
        return {}
    joints = report["joints"]["joints"]
    locked = set(moved) | {k for j in joints for k in (j["name"], j["parent"])}
    locked.update(p["spanSeat"] for _, p in placements.values() if p.get("spanSeat"))
    supports = {k for c in parts.values() for key in ("mountOn", "embedIn") for k in c.get(key) or ()}
    edits = {}
    for row in failures:
        a, b = row["nodes"]
        for key, other in ((a, b), (b, a)):
            cid, run = placements[key]
            nid, host = placements[other]
            c = parts[cid]
            if (
                key in locked or cid in supports or cid == nid or other in edits
                or not c.get("mountOn") or c.get("embedIn") or c.get("thin")
                or c.get("joint") or parts[nid].get("joint")
                or run.get("pivotYUp") or run.get("spanSeat") or run.get("jointParent")
            ):
                continue
            back = [
                placements[n][1]
                for r in report["interfaceChecks"]
                if r["ok"] and r.get("contactRequired") and not r.get("jointCheck")
                and key in r["nodes"] and r.get("gapM") is not None and r["gapM"] <= r["toleranceM"]
                for n in r["nodes"] if n != key and n not in moved and n not in edits
            ]
            updated = _extend(run, host, back, bodies, row["toleranceM"], length, check)
            if updated:
                edits[key] = [updated]
                locked.update((key, other, *(p["id"] for p in back)))
                break
        else:
            return {}
    return edits


def repair(state, report, ctx, *, moves=None, bodies=None):
    from ... import component_assembly, component_parallel_assembly
    from . import assemble, placement_fit, plan

    parts = assemble._active(state)
    edits = candidates(parts, report, moved=moves or ())
    if not edits and any(not r["ok"] and r.get("gapM") for r in report.get("interfaceChecks", ())):
        if bodies is None:
            bodies = placement_fit._bodies(Path(state["assembly"]["glbPath"]))
        edits = extensions(parts, report, bodies, state["targetLength"], ctx.check_cancelled, moved=moves or ())
    if not edits:
        return {}
    ctx.check_cancelled()
    if moves:
        parts = {**parts, **placement_fit.moved_components(parts, moves)}
    revised = {}
    for cid, c in parts.items():
        revised[cid] = {**c, "placements": [s for p in c["placements"] for s in edits.get(p["id"], [p])]}
    plan.check_parts(list(revised.values()), state["targetLength"])
    trial = {**state, "components": revised}
    items, owners, missing = assemble.assembly_items(trial)
    if missing:
        return {}
    dst = ctx.new_dir() / "spans.glb"
    mesh = component_assembly.assemble_components(items, dst, authoring=True)
    ctx.check_cancelled()
    verified = component_parallel_assembly.check_assembly_interfaces(
        dst, assemble.interface_manifest(trial), owners, authoring=True
    )
    if not verified["ok"] or verified.get("clearanceStatus") != "ready" or len(verified["clearanceGroups"]) != 1:
        return {}
    required = {frozenset(row["nodes"]) for row in verified["interfaceChecks"] if row["contactRequired"]}
    for pair in edits.values():
        if any(frozenset([p["id"], p["spanSeat"]]) not in required for p in pair):
            return {}
    old = state["assembly"]
    valid, delta = placement_fit._preserved(state, Path(old["glbPath"]), dst)
    if not valid:
        return {}
    ctx.check_cancelled()
    saved = assemble.save_stage(ctx, state, dst, "iface")
    result = {
        **old,
        "owners": owners,
        "triangles": sum(p["triangles"] for p in mesh["components"]),
        "glbPath": str(dst),
        "assetId": saved["id"],
    }
    for key in ("corrections", "correctionView", "worldTransform"):
        if key in report:
            verified[key] = report[key]
    event = {"node": "iface", "spans": {k: [s["id"] for s in v] for k, v in edits.items()}, "projection": delta}
    if moves:
        offsets = {k: np.round(d, 7).tolist() for k, d in moves.items()}
        verified.update(corrections=offsets, correctionView=delta)
        event.update(moves=offsets, combined=True, before=len(placement_fit._faults(report)), after=0)
    return {
        "components": revised,
        "assembly": result,
        "interfaces": verified,
        "history": [event],
    }
