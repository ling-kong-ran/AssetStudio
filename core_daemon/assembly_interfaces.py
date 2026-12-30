"""Whether the parts of an assembled model meet as their contracts say: fit, gaps, intersections and joint limits, measured on the
model itself."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import assembly_alignment, joints, mesh_clearance
from .assembly_constraints import mount_instances
from .component_contacts import inspect_contacts
from .component_contracts import placement_box
from .i18n import tr
from .quality_render import load_scene
from .store import Problem

MAX_ALLOWED_PENETRATION_PCT = 15.0


def check_assembly_interfaces(
    assembly_glb: Path,
    manifest: dict[str, Any],
    owner_map: dict[str, str],
) -> dict[str, Any]:
    """Check every contract interface on the assembled GLB: fit, gaps, intersections, and joint limits."""
    target_len = float(manifest.get("targetLengthM") or 2.0)
    default_tol = max(0.002, 0.003 * target_len)

    # 1. Convex-hull contact groups
    contacts = inspect_contacts(assembly_glb, default_tol)

    # 2. Exact mesh clearance (gaps + solid penetration / surface crossings)
    owners: list[str] = []
    scene = load_scene(assembly_glb, owners=owners, geometry_only=True)[0]
    components = {c["id"]: c for c in manifest.get("components") or []}
    constraints = assembly_alignment.rules(components) if any(c.get("fitting") for c in components.values()) else {}
    surfaces = {tuple(sorted((k, m["target"]))): m["surface"] for k, rule in constraints.items()
                for m in rule["mates"] if m.get("surface")}
    physical=bool(manifest.get("physicalMounts") or surfaces)
    observed = {}
    clearance = (mesh_clearance.measure(scene, owners, seconds=16.0, observed=observed,
                                       **({"required_pairs": surfaces} if surfaces else {})) if physical
                 else mesh_clearance.measure(scene, owners, seconds=6.0))
    pair_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for pair in clearance.get("pairs") or []:
        nodes = pair.get("nodes") or []
        if len(nodes) == 2:
            a, b = str(nodes[0]), str(nodes[1])
            pair_lookup[(a, b)] = pair
            pair_lookup[(b, a)] = pair

    # Map unique component id -> list of placement node names
    comp_nodes: dict[str, list[str]] = {}
    for pid, cid in owner_map.items():
        comp_nodes.setdefault(cid, []).append(pid)

    placements = {pl["id"]: pl for comp in manifest.get("components") or []
                  for pl in comp.get("placements") or [] if pl.get("id")}
    planned = {pl["id"]: pl for comp in manifest.get("components") or []
               for pl in comp.get("plannedPlacements") or [] if pl.get("id")}

    def nearest(node, candidates):
        def rank(other):
            measured = pair_lookup.get((node, other))
            centers = [placements.get(n, {}).get("centerYUp") for n in (node, other)]
            distance = np.linalg.norm(np.subtract(*centers)) if all(c is not None for c in centers) else 0
            return (float(measured["distance"]) if measured else float("inf"), distance)
        return min(candidates, key=rank)

    # 3. Collect declared moving joints across all contracts
    raw_joints: dict[str, dict[str, Any]] = {}
    joint_owner_comp: dict[str, str] = {}
    for comp in manifest.get("components") or []:
        cid = str(comp["id"])
        for inf in comp.get("interfaces") or []:
            j = inf.get("joint")
            if not isinstance(j, dict):
                continue
            for pid in comp_nodes.get(cid, [cid]):
                spec = dict(j)
                # Legacy manifests serialized an unlimited spin as a full turn.
                if spec.get("type") == "spin" and spec.get("range") == [0, 360]:
                    spec.pop("range")
                pl = placements.get(pid, {})
                override = pl.get("jointParent") if inf.get("source") != "touchUp" else None
                parent_cid = override or spec.get("parent") or inf.get("neighbourId")
                if parent_cid and parent_cid in comp_nodes:
                    spec["parent"] = nearest(pid, comp_nodes[parent_cid])
                elif parent_cid in owner_map:
                    spec["parent"] = parent_cid
                elif override:
                    raise ValueError(f"Missing joint parent {override} of {pid}")
                elif parent_cid not in owner_map:
                    spec.pop("parent", None)
                if pl.get("axisYUp") is not None and inf.get("source")!="touchUp":
                    spec["axis"]=pl["axisYUp"]
                if pl.get("pivotYUp") is not None and spec.get("origin") is not None:
                    spec["origin"] = pl["pivotYUp"]
                if spec.get("type") == "fixed" and not spec.get("parent"):
                    continue
                raw_joints[pid] = spec
                joint_owner_comp[pid] = cid

    joint_report: dict[str, Any] = {"status": "none", "ready": True, "joints": [], "warnings": []}
    if raw_joints:
        try:
            valid_names = joints.part_names(assembly_glb)
            filtered = {k: v for k, v in raw_joints.items() if k in valid_names}
            if filtered:
                declared = joints.declare(filtered, valid_names)
                if physical:
                    margins = {}
                    joint_report = joints.check(assembly_glb, declared, seconds=25., geometry=(scene, owners), margins=margins)
                    if margins:
                        joint_report["motionMargins"] = margins
                else:
                    joint_report = joints.check(assembly_glb, declared, geometry=(scene, owners))
        except (ImportError, OSError, MemoryError):  # an incomplete installation, an unreadable file or too little memory says nothing about the joints
            raise
        except Exception as exc:
            if isinstance(exc, Problem) and exc.status != 422:  # nor does a check that broke: going on repeats it
                raise
            joint_report = {"status": "error", "ready": False, "joints": [], "warnings": [str(exc)]}

    joint_by_node = {r["name"]: r for r in (joint_report.get("joints") or []) if isinstance(r, dict) and r.get("name")}

    # Explicitly declared intersections: exempt from the penetration errors only.
    embedded = {frozenset((str(c["id"]), str(o))) for c in manifest.get("components") or [] for o in c.get("embedIn") or []}
    anchors = {
        str(c["id"]): {str(it["neighbourId"]) for it in c.get("interfaces") or []
                       if it.get("neighbourId") and it.get("source") in ("declared","touchUp")}
        for c in manifest.get("components") or []
    }
    for pid, spec in raw_joints.items():
        parent = spec.get("parent")
        if parent in owner_map and placements.get(pid, {}).get("jointParent"):
            anchors.setdefault(owner_map[pid], set()).add(owner_map[parent])

    def mounted_through(child, ancestor):
        """A child's explicitly declared parent can itself be bolted to a frame.
        A shared envelope with that frame does not create a second mount.
        """
        todo = list(anchors.get(child,set())-{ancestor})
        visited = {child}
        while todo:
            step = todo.pop()
            if step in visited:
                continue
            visited.add(step)
            if ancestor in anchors.get(step,set()):
                return True
            todo.extend(anchors.get(step,set())-visited)
        return False

    def embedded_support(node, surround):
        """A measured attachment on a platform set into a larger body.

        Equal upper box planes can wrongly suggest contact with both. Require
        evidence for this exact copy of the child, platform and surround.
        Declared seams and real penetrations are checked independently.
        """
        for support in anchors.get(owner_map[node], ()):
            if frozenset((support, owner_map[surround])) not in embedded:
                continue
            hosts = comp_nodes.get(support)
            if not hosts:
                continue
            host = nearest(node, hosts)
            seat = pair_lookup.get((node, host)) or observed.get(tuple(sorted((node, host))))
            inset = pair_lookup.get((host, surround)) or observed.get(tuple(sorted((host, surround))))
            if (not seat or not inset or seat.get("state") not in ("touching", "penetrating")
                    or float(seat["distance"]) > default_tol
                    or float(seat.get("smallerVolumePct") or 0) > MAX_ALLOWED_PENETRATION_PCT):
                continue
            if inset.get("state") in ("penetrating", "contained") and (inset.get("smallerVolumePct") or 0) > 0.:
                return True
        return False

    # 4. Evaluate each contract interface pair
    checks: list[dict[str, Any]] = []
    send_backs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for comp in manifest.get("components") or []:
        cid = str(comp["id"])
        for inf in comp.get("interfaces") or []:
            nb = str(inf.get("neighbourId") or "")
            if not nb or nb not in comp_nodes or cid not in comp_nodes:
                continue
            # The reciprocal entry is evidence for the isolated modeller.
            # Only the owning declaration specifies which instances must attach.
            if inf.get("source") == "reciprocal_declared":
                continue
            key = (min(cid, nb), max(cid, nb))
            has_joint = bool(inf.get("joint"))
            declared = inf.get("source") == "declared"
            if not declared and not has_joint and (nb in anchors.get(cid, ()) or cid in anchors.get(nb, ())):
                # An inferred bound on the other part must never make an
                # explicit mount disappear because it happened to sort first.
                continue
            if key in seen_pairs and not has_joint and not declared:
                continue
            seen_pairs.add(key)

            tol = float(inf.get("clearanceToleranceM") or default_tol)
            # A single touching copy cannot clear the other copies of the same part.
            left, right = comp_nodes[cid], comp_nodes[nb]
            owned=has_joint or inf.get("source")=="declared"
            if declared and not has_joint and comp.get("fitting"):
                pairs = []
                for a in left:
                    # A fitting identifies the actual copy. Unbound proximity
                    # is still measured, but cannot authorize a snap.
                    bound = mount_instances(comp, a, right)
                    if bound:
                        pairs.extend((a, b) for b in sorted(bound))
                    else:
                        pairs.append((a, nearest(a, right)))
            else:
                pairs = ([(a, nearest(a, right)) for a in left] if len(left) >= len(right) or owned
                         else [(nearest(b, left), b) for b in right])
            if has_joint:
                # Use the exact owner already checked by the motion solver.
                # Different copies of one prototype need not share a host.
                pairs = [(a, raw_joints.get(a, {}).get("parent") or b) for a,b in pairs]
            for best_nodes in pairs:
                surface = surfaces.get(tuple(sorted(best_nodes)))
                if surface and not has_joint and not declared and inf.get("source") == "derived_bounds":
                    continue  # The exact pair is checked below, without adding a contradictory inferred seat.
                if has_joint:
                    nb = owner_map[best_nodes[1]]
                best_pair_row = pair_lookup.get(best_nodes)
                if best_pair_row is None and physical and not has_joint:
                    # A tested seam can be omitted from the proximity list if
                    # both members also touch another part. Retain the actual
                    # gap for the solver, without changing bearing selection.
                    best_pair_row = observed.get(tuple(sorted(best_nodes)))
                gap_m = float(best_pair_row["distance"]) if best_pair_row is not None else None
                c_state = str(best_pair_row.get("state") or "unknown") if best_pair_row is not None else "distant"
                pen_pct = best_pair_row.get("smallerVolumePct") if best_pair_row is not None else None

                mismatches: list[str] = []
                # Check gap fit
                may_embed = frozenset((cid, nb)) in embedded or surface == "embed"
                # Broad-phase neighbours can be separated by design. Do not turn
                # all copies into mandatory seams just because one copy touches.
                planned_gap = None
                if inf.get("source") == "derived_bounds" and not has_joint:
                    pair = [planned.get(name) or placements.get(name) or {} for name in best_nodes]
                    if all(p.get("centerYUp") and p.get("sizeYUp") for p in pair):
                        (_, _, lo_a, hi_a), (_, _, lo_b, hi_b) = map(placement_box, pair)
                        planned_gap = float(np.linalg.norm(np.maximum(0., np.maximum(lo_a - hi_b, lo_b - hi_a))))
                contact_required = planned_gap is None or planned_gap <= tol
                if physical and planned_gap is not None:
                    from .assembly_constraints import face_seat
                    # Overlapping bounding volumes do not identify mating
                    # faces. Only a planned face seat is a derived seam.
                    # Bearings and explicit mount declarations stay mandatory.
                    contact_required=(face_seat(*pair, tol) and not may_embed
                                      and not (mounted_through(cid,nb) or mounted_through(nb,cid))
                                      and not any(n in raw_joints for n in best_nodes)
                                      and not embedded_support(*best_nodes) and not embedded_support(*best_nodes[::-1]))
                if contact_required and gap_m is not None and gap_m > tol and not (may_embed and c_state in ("contained", "penetrating")):
                    mismatches.append(
                        tr(
                            "组件 {a} 与 {b} 接口间隙 {gap} m 超出容差 {tol} m（接缝形式：{shape}）",
                            a=cid,
                            b=nb,
                            gap=round(gap_m, 4),
                            tol=round(tol, 4),
                            shape=inf.get("matingShape") or "flat_seam",
                        )
                    )
                elif best_pair_row is None and (declared or has_joint or (physical and contact_required)):
                    # Not even within mesh_clearance nearby radius -> large unintended gap
                    mismatches.append(
                        tr("组件 {a} 与 {b} 声明接口未接触（间距超出邻近检测范围）", a=cid, b=nb)
                    )

                # Check excessive intersection / containment
                if c_state == "contained" and not may_embed:
                    mismatches.append(tr("组件 {a} 与 {b} 存在包含式严重穿插", a=cid, b=nb))
                elif c_state == "penetrating" and not may_embed and pen_pct is not None and float(pen_pct) > MAX_ALLOWED_PENETRATION_PCT:
                    mismatches.append(
                        tr("组件 {a} 与 {b} 穿插体积达 {pct}%（上限 {cap}%）", a=cid, b=nb, pct=round(float(pen_pct), 1), cap=MAX_ALLOWED_PENETRATION_PCT)
                    )

                # Check moving joint limits if declared on this interface
                j_info = None
                if has_joint:
                    for na in (best_nodes[0],):
                        jrec = joint_by_node.get(na)
                        if jrec is None:
                            continue
                        j_info = {
                            "node": na,
                            "type": jrec.get("type"),
                            "declaredRange": jrec.get("declaredRange"),
                            "clearRange": jrec.get("range"),
                            "verified": jrec.get("verified"),
                            "hits": jrec.get("hits") or [],
                        }
                        if jrec.get("verified") and jrec.get("hits"):
                            first_hit = jrec["hits"][0]
                            mismatches.append(
                                tr(
                                    "活动关节 {node} 在声明范围 {decl} 内撞击 {other}（无碰撞范围仅 {clear}）",
                                    node=na,
                                    decl=jrec.get("declaredRange"),
                                    other=first_hit.get("with"),
                                    clear=jrec.get("range"),
                                )
                            )

                ok = not mismatches
                entry = {
                    "pair": [cid, nb],
                    "nodes": list(best_nodes),
                    "contactRequired": contact_required,
                    "plannedBoxGapM": planned_gap,
                    "matingShape": inf.get("matingShape"),
                    "toleranceM": tol,
                    "gapM": round(gap_m, 6) if gap_m is not None else None,
                    "clearanceState": c_state,
                    "penetrationPct": round(float(pen_pct), 2) if pen_pct is not None else None,
                    "jointCheck": j_info,
                    "ok": ok,
                    "mismatches": mismatches,
                }
                checks.append(entry)
                if not ok:
                    # Target the component that owns the interface/joint (or the smaller component of the pair)
                    send_backs.append({
                        "componentId": cid,
                        "neighbourId": nb,
                        "nodes": list(best_nodes),
                        "mismatch": "; ".join(mismatches),
                        "measured": {
                            "gapM": entry["gapM"],
                            "toleranceM": tol,
                            "clearanceState": c_state,
                            "penetrationPct": entry["penetrationPct"],
                            "jointCheck": j_info,
                        },
                    })

    if constraints:
        from .assembly_constraints import mating_checks
        for entry in mating_checks(constraints, placements, owner_map, target_len, observed, default_tol):
            checks.append(entry)
            if not entry["ok"]:
                a, b = entry["pair"]
                send_backs.append({"componentId": a, "neighbourId": b, "nodes": entry["nodes"],
                                   "mismatch": entry["mismatches"][0], "measured": entry})
    complete=True
    if physical:
        # Check every close mesh pair, including collisions outside the
        # declared mount graph. A detached group fails even if no particular
        # face was called out as an interface.
        from .assembly_constraints import extra_checks,seats,span_seats
        for entry in span_seats(placements,owner_map,pair_lookup,checks,default_tol):
            checks.append(entry)
            if not entry["ok"]:
                a,b=entry["pair"]
                send_backs.append({"componentId":a,"neighbourId":b,"nodes":entry["nodes"],
                                   "mismatch":entry["mismatches"][0],"measured":entry})
        additional=extra_checks(clearance,owner_map,embedded,checks,default_tol,MAX_ALLOWED_PENETRATION_PCT)
        for entry in additional:
            checks.append(entry)
            a,b=entry["pair"]
            send_backs.append({"componentId":a,"neighbourId":b,"nodes":entry["nodes"],
                               "mismatch":entry["mismatches"][0],"measured":entry})
        complete=(set(owners)==set(owner_map) and set(raw_joints)<=set(joint_by_node)
                  and clearance.get("status") in ("single","ready")) and not any(
            r["type"]!="fixed" and not r.get("verified") for r in joint_report.get("joints",[]))
    all_ok = complete and all(c["ok"] for c in checks) and joint_report.get("ready", True) is not False
    # The spanning forest in seats intentionally drops redundant connections.
    # A bearing with two possible hosts is ambiguous even if it has one edge
    # in the forest. Preserve all close witnesses for failed bearings only.
    unseated = {e["nodes"][0] for e in checks if physical and not e["ok"] and e.get("jointCheck")
                and e.get("clearanceState") == "distant"}
    witnesses = [
        {k: row[k] for k in ("nodes", "distance", "state", "smallerVolumePct") if k in row}
        for row in clearance.get("pairs", ()) if unseated.intersection(row["nodes"]) and row["distance"] <= default_tol
    ] if unseated and complete else []
    return {
        "ok": all_ok,
        **({"bearingContacts": witnesses} if witnesses else {}),
        "interfaceChecks": checks,
        "sendBacks": send_backs,
        "contacts": contacts,
        "clearanceStatus": clearance.get("status"),
        **({"measuredPairs": len(observed), "reusedPairs": clearance.get("reusedPairs", [])} if physical else {}),
        **({"clearanceGroups":clearance.get("groups",[]),"seats":seats(clearance,default_tol)} if physical else {}),
        "joints": joint_report,
    }
