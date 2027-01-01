"""Finishing stage of the 3D graph: `join`, `iface`, `render` and `highpoly`.

`join` and `iface` are the existing assembly and interface checks, wired to the graph state; `highpoly` asks a
reviewer that did not build the model to count every part in a render taken from the concept's camera.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ... import ai, assembly_interfaces, component_assembly, quality_render, solid_surfaces
from ...const import const
from ...i18n import tr
from ...store import Problem, file_digest
from .. import gates, inputs, media_review, procs
from ..types import InterruptRequest, ResumeDecision
from . import blockout, inspection, outline_review, part_views, review_decision
from .state import CONCEPT_INPUTS, concept_context, modelling_brief

logger = logging.getLogger(__name__)

# Of a whole high-poly model. Without a graphics card Cycles needs minutes for it.
FROM_VALUES = ("shape", "mat", "placement")
# Six inspection angles (azimuth, elevation) of the assembled model.
ANGLES = {
    "front": (0, 12), "right": (90, 12), "back": (180, 12), "left": (270, 12),
    "threeQuarter": (40, 30), "top": (0, 80),
}


def _ctx() -> Any:
    return gates.context()


def _max_rework() -> int:
    return _ctx().policy()["maxRework"]


# ---------------------------------------------------------------------------
# join
# ---------------------------------------------------------------------------

def _active(state: dict[str, Any]) -> dict:
    components = state.get("components") or {}
    return {cid: components[cid] for cid in state.get("order", components) if components.get(cid)}


def _placement_pivot(comp: dict, pl: dict) -> list | None:
    if pl.get("pivotYUp") is not None:
        return pl["pivotYUp"]
    origin = (comp.get("joint") or {}).get("origin")
    if origin is None:
        return None
    first = comp["placements"][0]

    source = np.asarray(origin, dtype=float)
    offset = np.linalg.solve(component_assembly.placement_basis(first), source - first["centerYUp"])
    center = np.asarray(pl["centerYUp"], dtype=float)
    delta = component_assembly.placement_basis(pl) @ offset
    point = center + delta
    # Cancellation can magnify round-off at a stationary pivot. Compare at
    # the precision of the coordinates being added, one representable step
    # per axis. Preserve the source JSON number. Explicit pivots bypass this.
    tolerance = np.spacing(np.maximum.reduce([abs(source), abs(center), abs(delta)]))
    same = abs(point - source) <= tolerance
    return [old if keep else float(value) for old, value, keep in zip(origin, point, same, strict=True)]


def _review_instances(state):
    """Report the actual fitted origins, using the current transform of each copy."""
    result = {}
    for cid, comp in _active(state).items():
        frame = ((state.get("built") or {}).get(cid) or {}).get("constructionFrame")
        rows = result[cid] = []
        for place in comp["placements"]:
            item = {k: place[k] for k in ("id", "centerYUp", "sizeYUp", "rotationYDeg", "rotationXDeg",
                                         "rotationZDeg", "mirrorX") if k in place}
            if frame:
                offset = component_assembly.placement_basis(place) @ frame["originFraction"]
                item["operationOriginOffsetYUp"] = offset.round(9).tolist()
                if "scale" in frame:
                    item["operationPercentPerWorldMM"] = component_assembly.operation_displacement(place, frame)
            rows.append(item)
    return result


def assembly_items(state: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Items for `assemble_components`, the placement -> component map and the components without a built model."""
    items, owners, missing = [], {}, []
    for cid, comp in _active(state).items():
        part = (state.get("built") or {}).get(cid) or {}
        path = part.get("glbPath")
        if not path or not Path(path).is_file() or not comp.get("placements"):
            missing.append(cid)
            continue
        for pl in comp.get("placements") or []:
            pivot = _placement_pivot(comp, pl)
            items.append({
                **({"pivotYUp": pivot} if pivot is not None else {}),
                "id": pl["id"], "path": str(path), "centerYUp": list(pl["centerYUp"]), "sizeYUp": list(pl["sizeYUp"]),
                "mirrorX": bool(pl.get("mirrorX", False)), "rotationYDeg": float(pl.get("rotationYDeg") or 0.0),
                **{k:pl[k] for k in ("rotationXDeg","rotationZDeg") if pl.get(k)},
                "batchOpaque": True,
            })
            owners[pl["id"]] = cid
    return items, owners, missing


def run_edits(ctx: Any) -> list[dict[str, Any]]:
    """Enabled touch-up ops stored for this run tree (the person's and the agent's hand edits)."""
    records = getattr(ctx, "records", None)
    if records is None:
        return []
    body = records.edits(ctx.root_run_id)
    ops = body.get("edits", []) if isinstance(body, dict) else body
    return [op for op in ops or [] if op.get("enabled")]


def apply_touch_ups(ctx: Any, glb: Path, owners: dict[str, str]) -> Path:
    """Re-apply the hand edits to a freshly assembled model, so a rerun after rework keeps them."""
    ops = run_edits(ctx)
    if not ops:
        return glb
    from .. import edits

    result = edits.apply_to_glb(glb, ops, ctx.new_dir())
    for note in result.get("notes") or []:
        ctx.log(note)
    by_id = {op["id"]: op for op in ops}
    for op_id in result.get("reconfirm") or []:
        part = (by_id.get(op_id, {}).get("target") or {}).get("part")
        ctx.doubt({"componentId": owners.get(part, ""), "anchor": {"edit": op_id},
                   "what": tr("这处手工修改在新模型上找不到原来的位置，请重新确认"), "nodeId": "join"})
    for op in ops:
        part = (op.get("target") or {}).get("part")
        if op.get("tool") == "part" and (op.get("params") or {}).get("mirrorCopy") and part in owners:
            owners[f"{part}_mirror"] = owners[part]
    return Path(result["path"])


def save_stage(ctx, state, path, node):
    return ctx.store.import_path(path, name=f"{state.get('name') or 'model'}.glb", source="workflow",
                                 parent_id=(state.get("assembly") or {}).get("assetId"),
                                 operation={"type":"workflow", "node":node, "workflowIntermediate":True})


# Any edit of a mesh moves the measured overlap a little. A growth of less than this is the same contact.
_SAME_OVERLAP_PCT = .5


def regressed_contacts(before, after, changed, previous, candidates):
    """Compare each measured interface. A pre-existing conflict on another pair is not a waiver.
    A gap is worse when it grew by more than the distance that counts as touching."""
    def identity(row):
        return (frozenset((row["member"], row["peer"])), row["kind"],
                frozenset(row.get("nodes") or ()), row.get("clearanceState"))

    def extent(row):
        if row["kind"] == "mount_gap":
            return row["gapM"]
        if row["kind"] == "penetration":
            return row["penetrationPct"]
        if row["kind"] == "crossing":
            return 0  # surface crossing has no measured depth
        raise ValueError(f"Unknown contact kind: {row['kind']}")

    baseline = {identity(row): extent(row) for row in before["conflicts"]}
    affected = set()
    for row in after["conflicts"]:
        key = identity(row)
        same = row["toleranceM"] if row["kind"] == "mount_gap" else _SAME_OVERLAP_PCT
        if key not in baseline or extent(row) > baseline[key] + same:
            affected.update(key[0].intersection(changed))
    for cid in tuple(affected):
        old, new = previous.get(cid) or {}, candidates[cid]
        if not old.get("sha256"):
            continue
        if old["sha256"] == new.get("sha256"):
            affected.remove(cid)
        elif new.get("geometrySourceSha256") == old["sha256"]:
            # An identical mesh cannot be the source of a new contact.
            # Verify the actual files before retaining a concurrent repaint.
            from . import part_views

            if (inspection.static_layout(part_views.checked_mesh(cid, old))
                    == inspection.static_layout(part_views.checked_mesh(cid, new))):
                affected.remove(cid)
    return affected


def dry_run_rework(
    state: dict[str, Any],
    *,
    candidate_built: dict[str, Any] | None = None,
    candidate_components: dict[str, Any] | None = None,
    changed_ids: list[str] | set[str] | None = None,
    max_penetration_pct: float = 8.0,
    contact_tol_m: float | None = None,
) -> dict[str, Any]:
    """Pre-check the selected assembly, including contacts between simultaneous revisions.

    Performs fast OBB filtering followed by exact mesh clearance measurement in a scratch directory,
    returning structured conflict reports without Store imports or rendering.
    """
    from ... import mesh_clearance
    from ...assembly_constraints import signed_gap

    base_components = _active(state)
    merged_components = {**base_components, **(candidate_components or {})}
    base_built = dict(state.get("built") or {})
    merged_built = {**base_built, **(candidate_built or {})}

    if changed_ids is not None:
        changed = {str(cid) for cid in changed_ids if str(cid) in merged_components}
    else:
        changed = set()
        for cid in candidate_built or ():
            if cid in merged_components:
                changed.add(cid)
        for cid in candidate_components or ():
            if cid in merged_components:
                changed.add(cid)
        for cid in state.get("rebuild") or ():
            if cid in merged_components:
                changed.add(cid)

    available = {
        cid
        for cid, part in merged_built.items()
        if cid in merged_components
        and isinstance(part, dict)
        and part.get("glbPath")
        and Path(part["glbPath"]).is_file()
    }
    changed &= available
    unchanged = available - changed
    if not changed or len(available) < 2:
        return {
            "ok": True,
            "changedMembers": sorted(changed),
            "unchangedSiblings": sorted(unchanged),
            "conflicts": [],
            "summary": [],
        }

    target_len = float(state.get("targetLength") or 0.0)
    if target_len <= 0.0:
        sizes = [
            max(pl["sizeYUp"])
            for cid in available
            for pl in merged_components[cid].get("placements") or []
            if pl.get("sizeYUp")
        ]
        target_len = max(sizes, default=1.0)
    tol = float(contact_tol_m) if contact_tol_m is not None else max(0.005, target_len * 0.004)

    embedded_pairs: set[frozenset[str]] = set()
    mount_pairs: set[tuple[str, str]] = set()
    for cid, comp in merged_components.items():
        for target in comp.get("embedIn") or []:
            embedded_pairs.add(frozenset((cid, str(target))))
        for target in comp.get("mountOn") or []:
            mount_pairs.add((cid, str(target)))
        j_parent = (comp.get("joint") or {}).get("parent")
        if j_parent:
            mount_pairs.add((cid, str(j_parent)))

    nearby: set[str] = set(changed)
    obb_margin = max(0.05, tol * 10.0)
    for cid in changed:
        for sib in unchanged:
            if sib in nearby:
                continue
            if (cid, sib) in mount_pairs or (sib, cid) in mount_pairs:
                nearby.add(sib)
                continue
            if any(
                signed_gap(pa, pb) <= obb_margin
                for pa in merged_components[cid].get("placements") or []
                for pb in merged_components[sib].get("placements") or []
            ):
                nearby.add(sib)

    conflicts: list[dict[str, Any]] = []
    if len(nearby) >= 2:
        sub_state = {
            "components": {cid: merged_components[cid] for cid in nearby},
            "order": sorted(nearby),
            "built": {cid: merged_built[cid] for cid in nearby},
        }
        items, owners, _ = assembly_items(sub_state)
        if len(items) >= 2:
            with tempfile.TemporaryDirectory(prefix="as_dryrun_rework_") as tmp:
                from ...quality_render import load_scene

                probe = Path(tmp) / "rework_probe.glb"
                component_assembly.assemble_components(items, probe)
                scene_owners: list[str] = []
                scene = load_scene(probe, owners=scene_owners, geometry_only=True)[0]
                with mesh_clearance.inspection():
                    clearance = mesh_clearance.measure(scene, scene_owners)

            pair_dist: dict[tuple[str, str], float] = {}
            for row in clearance.get("pairs") or []:
                a, b = row["nodes"]
                ca, cb = owners.get(a), owners.get(b)
                if not ca or not cb or ca == cb:
                    continue
                if ca not in changed and cb not in changed:
                    continue
                dist = float(row.get("distance", 0.0))
                for k in ((ca, cb), (cb, ca)):
                    pair_dist[k] = min(pair_dist.get(k, float("inf")), dist)
                if frozenset((ca, cb)) in embedded_pairs:
                    continue
                cstate = row.get("state")
                pct = row.get("smallerVolumePct")
                if cstate == "contained" or (pct is not None and float(pct) > max_penetration_pct):
                    member = ca if ca in changed else cb
                    peer = cb if member == ca else ca
                    conflicts.append({
                        "kind": "penetration",
                        "member": member,
                        "peer": peer,
                        "nodes": [a, b],
                        "penetrationPct": round(float(pct), 3) if pct is not None else 100.0,
                        "clearanceState": cstate,
                    })
                elif cstate == "crossing":
                    member = ca if ca in changed else cb
                    peer = cb if member == ca else ca
                    conflicts.append({
                        "kind": "crossing",
                        "member": member,
                        "peer": peer,
                        "nodes": [a, b],
                        "clearanceState": cstate,
                    })

            for child, host in sorted(mount_pairs):
                if child not in nearby or host not in nearby:
                    continue
                if child not in changed and host not in changed:
                    continue
                measured = pair_dist.get((child, host))
                if measured is None:
                    gaps = [
                        signed_gap(pa, pb)
                        for pa in merged_components[child].get("placements") or []
                        for pb in merged_components[host].get("placements") or []
                    ]
                    measured = min(gaps) if gaps else None
                if measured is not None and measured > tol:
                    member = child if child in changed else host
                    peer = host if member == child else child
                    conflicts.append({
                        "kind": "mount_gap",
                        "member": member,
                        "peer": peer,
                        "gapM": round(float(measured), 5),
                        "toleranceM": round(tol, 5),
                    })

    summary = []
    for c in conflicts:
        if c["kind"] == "penetration":
            summary.append(f"rework penetration between {c['member']} and {c['peer']} ({c.get('penetrationPct')}%)")
        elif c["kind"] == "crossing":
            summary.append(f"rework surface crossing between {c['member']} and {c['peer']}")
        elif c["kind"] == "mount_gap":
            summary.append(f"rework mount gap between {c['member']} and {c['peer']} ({c['gapM']}m > {c['toleranceM']}m)")
    return {
        "ok": len(conflicts) == 0,
        "changedMembers": sorted(changed),
        "unchangedSiblings": sorted(unchanged),
        "conflicts": conflicts,
        "summary": summary,
    }


def join(state: dict[str, Any]) -> dict[str, Any]:
    from . import view_placement

    # Speculative local meshes never authorize assembly without the combined
    # check against the exact approved drawing bytes.
    block = state.get("blockout") or {}
    if block.get("pendingOutline"):
        raise Problem(422, tr("四视图轮廓复测尚未完成"), code="WORKFLOW_LAYOUT_MISMATCH")
    if blockout.requires_drawing_evidence(block):
        drawings = {cid: ((state.get("sheets") or {}).get(cid) or {}).get("sha256") for cid in state["order"]}
        if (not drawings or not all(drawings.values()) or not block.get("verifyGeometry")
                or outline_review.requires_repair(block) or (block.get("hull") or {}).get("drawings") != drawings):
            raise Problem(422, tr("四视图轮廓复测尚未完成"), code="WORKFLOW_LAYOUT_MISMATCH")
    ctx = _ctx()
    restored = {}
    if state.get("inputKind") in CONCEPT_INPUTS and not run_edits(ctx):
        restored = view_placement.recover_registration(ctx, state)
        if restored:
            state = {**state, "components": {**state["components"], **restored}}
            ctx.log(tr("已恢复自动拟合前的挂接位置，沿用原网格并重新检查装配。"))
    inspected = []
    if (state.get("masterOnly") or blockout.requires_drawing_evidence(block)
            or (state.get("order") and state.get("sheets") and not state.get("context"))):
        from . import part_views
        inspected = part_views.require_complete(state, placed=True)
    items, owners, missing = assembly_items(state)
    if missing:
        # The part builds stop the run when one of them gives nothing, so this is a file that is gone since.
        raise Problem(422, tr("缺少这些零件的模型文件，无法装配：{names}", names="、".join(
            str(state["components"][cid].get("label") or cid) for cid in missing)), code="WORKFLOW_PART_NOT_BUILT")
    rework_precheck = None
    best_built = (state.get("bestAssembly") or {}).get("built") or {}
    best_comps = (state.get("bestAssembly") or {}).get("components") or {}
    if int(state.get("reviewRound") or 0) > 0 and best_built:
        cur_built = state.get("built") or {}
        cur_comps = _active(state)
        changed = [
            cid
            for cid in cur_comps
            if (cur_built.get(cid) or {}).get("sha256") != (best_built.get(cid) or {}).get("sha256")
            or cur_comps.get(cid) != best_comps.get(cid)
        ]
        if changed:
            rework_precheck = dry_run_rework(state, changed_ids=changed)
            if not rework_precheck["ok"]:
                ctx.log("join: rework dry-run detected contact conflicts: " + "; ".join(rework_precheck["summary"][:4]))
    out = ctx.new_dir() / "assembly.glb"
    report = component_assembly.assemble_components(items, out)
    original = out
    out = apply_touch_ups(ctx, out, owners)
    from .. import applied_edits
    applied = applied_edits.write(original.parent, "applied_edits",
                                  [op for op in run_edits(ctx) if op.get("tool") != "joint"],
                                  base=original if original != out else None)
    triangles = sum(int(c.get("triangles") or 0) for c in report["components"])
    # The viewport review loads the model from the library. Ids come from the content hash, so a rerun after a crash
    # finds the same asset; a rework becomes the next version of the previous assembly.
    saved = save_stage(ctx,state,out,"join")
    assembly = {"glbPath": str(out), "assetId": saved["id"], "owners": owners, "triangles": triangles,
                **({"partViews": inspected} if inspected else {}),
                "procedural": bool(state.get("modulePlan") and original == out),
                "appliedEdits": applied,
                **({"reworkPrecheck": rework_precheck} if rework_precheck is not None else {})}
    return {"assembly": assembly, **({"components": restored,
            "history": [{"node": "join", "restoredMounts": sorted(restored)}]} if restored else {})}


# ---------------------------------------------------------------------------
# iface
# ---------------------------------------------------------------------------

def interface_manifest(state: dict[str, Any], joint_ops: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The contract manifest with `embedIn` of the plan merged in, so that the check can exempt those pairs."""
    path = state.get("manifestPath")
    manifest = json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).is_file() else {}
    components = _active(state)
    modules=state.get("modulePlan") or {}
    if modules:
        manifest["physicalMounts"]=True
        manifest.setdefault("targetLengthM",state.get("targetLength"))
    rows = manifest["components"] = [r for r in manifest.get("components", []) if r["id"] in components]
    known = {str(r["id"]) for r in rows}
    for cid, comp in components.items():
        if cid not in known:
            rows.append({"id": cid, "interfaces": []})
    for row in rows:
        comp = components.get(str(row["id"])) or {}
        if modules and row.get("placements"):
            # Keep the original plan separate. Re-fitting a copy must not
            # turn a neighbour into a required mount or lose a real seam.
            row["plannedPlacements"] = row["placements"]
        row["placements"] = [{**pl, "pivotYUp": _placement_pivot(comp, pl)} for pl in comp.get("placements") or []]
        if comp.get("fitting"):
            row["fitting"] = comp["fitting"]
            manifest["targetLengthM"] = state["targetLength"]
        else:
            row.pop("fitting", None)
        row["embedIn"] = list(comp.get("embedIn") or row.get("embedIn") or [])
        if modules:
            # A resumed archive can outlive its temporary contract file.
            # Preserve all explicit seats, even if an inferred neighbour exists.
            existing = {i.get("neighbourId") for i in row.get("interfaces", ())
                        if i.get("source") == "declared" or i.get("joint")}
            parent = (comp.get("joint") or {}).get("parent")
            for host in comp.get("mountOn") or ():
                if host != parent and host not in existing:
                    row.setdefault("interfaces", []).append({"neighbourId": host, "source": "declared"})
                    existing.add(host)
        if modules and comp.get("joint"):
            spec=comp["joint"]
            if not any(i.get("joint") for i in row.get("interfaces",[])):
                row.setdefault("interfaces",[]).append({"neighbourId":spec["parent"],"source":"declared","joint":spec})
            if modules.get("jointAxes")=="local":
                from ...assembly_constraints import joint_axis
                for placement in row["placements"]:
                    placement["axisYUp"]=joint_axis(comp,placement)
    owners = (state.get("assembly") or {}).get("owners") or {}
    by_id = {str(r["id"]): r for r in rows}
    for op in joint_ops or []:
        part = (op.get("target") or {}).get("part")
        row = by_id.get(owners.get(part, ""))
        if row is not None:
            parent = (op.get("params") or {}).get("parent")
            row.setdefault("interfaces", []).append(
                {"neighbourId": owners.get(parent, ""), "source": "touchUp", "joint": dict(op.get("params") or {})})
    return manifest


def iface(state: dict[str, Any]) -> dict[str, Any]:
    from ... import mesh_clearance
    from . import view_placement
    ctx = _ctx()
    with mesh_clearance.inspection():
        update = _check_interfaces(state)
        if update.get("components") and any(c.get("fitting") for c in state["components"].values()):
            from ... import assembly_alignment
            try:
                assembly_alignment.guard(_active(state), {**state["components"], **update["components"]}, state["targetLength"])
            except ValueError as exc:
                raise Problem(422, str(exc), code="WORKFLOW_BAD_SELECTION") from exc
    update = _refine_camera(state, update, ctx)
    if update.get("components") and any(c.get("fitting") for c in _active(state).values()):
        from ... import assembly_alignment
        try:
            assembly_alignment.guard(_active(state), {**_active(state), **update["components"]}, state["targetLength"])
        except ValueError as exc:
            raise Problem(422, str(exc), code="WORKFLOW_BAD_SELECTION") from exc
    if links := view_placement.record(state, update.get("components")):
        update["history"] = [*update.get("history", ()), {"node": "iface", **links}]
    for contact in (update.get("interfaces") or {}).get("snapped", ()):
        ctx.log(tr("已自动吸附 {pair}，间隙从 {before} mm 变为 {after} mm。",
                   pair=" ↔ ".join(contact["nodes"]), before=round(contact["previousGapM"] * 1000, 3),
                   after=round(contact["gapM"] * 1000, 3)))
    joints = [op for op in run_edits(ctx) if op.get("tool") == "joint"]
    if joints:
        from .. import applied_edits
        update["assembly"] = {**update.get("assembly", state["assembly"]),
                              "appliedJoints": applied_edits.write(ctx.new_dir(), "applied_joints", joints)}
    return update


def _refine_camera(state, update, ctx):
    """Verify the lens on the final assembled coordinates before the first render."""
    report = update.get("interfaces") or {}
    assembly = update.get("assembly", state["assembly"])
    camera = update.get("camera", state.get("camera"))
    if not (state.get("modulePlan") and state.get("inputKind") in CONCEPT_INPUTS and state.get("conceptPath")
            and (state.get("blockout") or {}).get("layout") and assembly.get("procedural")
            and report.get("ok") and report.get("clearanceStatus") == "ready" and camera
            and _initial_alignment(state) and ctx.unattended() and not run_edits(ctx)):
        return update
    try:
        import cv2
        from . import mesh_camera, reference_fit

        try:
            ctx.check_cancelled()
            ref = reference_fit.Reference.load(outline_review.measured_reference(state), 512)
            geo = reference_fit.Triangles.load(Path(assembly["glbPath"]))
            result = mesh_camera.refine(geo, camera, ref, ctx.check_cancelled)
        except cv2.error as exc:
            raise ValueError("unreliable reference image") from exc
    except (ValueError, ArithmeticError, OSError, Problem) as exc:
        logger.warning("Camera check kept the prior lens: %s", str(exc))
        ctx.log(f"iface: camera check kept prior lens ({str(exc)})")
        return update
    if result:
        pose, evidence = result
        update = {**update, "camera": pose, "interfaces": {**report, "meshCamera": evidence},
                  "history": [*update.get("history", []), {"node": "iface", "meshCamera": evidence}]}
    if state["blockout"]["layout"].get("alternative"):
        from . import layout_recheck
        try:
            return layout_recheck.recover(state, update, geo, ref, ctx) or update
        except (cv2.error, ValueError, ArithmeticError, OSError, Problem) as exc:
            logger.warning("Original layout did not verify: %s", str(exc))
            ctx.log(f"iface: original layout did not verify ({str(exc)})")
    return update


def _initial_alignment(state):
    """Allow one attempt when revisions finally make the mesh mechanically valid."""
    if not state.get("reviewRound"):
        return True
    if (state.get("bestAssembly") or {}).get("interfaces", {}).get("ok") is not False:
        return False
    return not any((row.get("node") == "iface" and ("alignment" in row or row.get("alignmentAttempted")
                                                    or "meshCamera" in row))
                   or (row.get("node") == "highpoly" and (row.get("moved") or row.get("decision") == "reposition"))
                   for row in state.get("history") or [])


def _check_interfaces(state: dict[str, Any]) -> dict[str, Any]:
    from . import assembly_review

    ctx = _ctx()
    assembly = state["assembly"]
    joint_ops = [op for op in run_edits(ctx) if op.get("tool") == "joint"]
    report = assembly_interfaces.check_assembly_interfaces(
        Path(assembly["glbPath"]), interface_manifest(state, joint_ops), assembly.get("owners") or {})
    update = _repair_interfaces(ctx, state, assembly, report)
    if verified := assembly_review.snapped(report, update["interfaces"]):
        update["interfaces"] = {**update["interfaces"], "snapped": verified}
    return update


def _repair_interfaces(ctx, state, assembly, report):
    update: dict[str, Any] = {"interfaces": report}
    if (state.get("modulePlan") and assembly.get("procedural") and state.get("inputKind") in CONCEPT_INPUTS
            and not run_edits(ctx) and ctx.unattended()):
        motion = report.get("joints") or {}
        if (not report.get("ok") or any("narrowedFrom" in j for j in motion.get("joints") or [])
                or (_initial_alignment(state) and motion.get("motionMargins"))):
            from . import placement_fit
            try:
                improved = placement_fit.resolve(state,report,ctx)
                if improved:
                    update = improved
                    report = improved["interfaces"]
                    if report.get("alignment"):
                        return improved
            except (ValueError, ArithmeticError, OSError, Problem) as exc:
                logger.warning("Assembly fit did not verify: %s",str(exc))
                ctx.log(f"iface: assembly fit did not verify ({str(exc)})")
            if not report.get("ok") and report.get("bearingContacts"):
                current = {**state, **update, "components": {**state["components"], **update.get("components", {})}}
                try:
                    supports = placement_fit.resolve_supports(current, report, ctx)
                    if supports:
                        report = supports["interfaces"]
                        update = {**update, "interfaces": report,
                                  "components": {**update.get("components", {}), **supports["components"]},
                                  "history": [*update.get("history", []), *supports["history"]]}
                except (ValueError, ArithmeticError, OSError, Problem) as exc:
                    logger.warning("Bearing support did not verify: %s",str(exc))
                    ctx.log(f"iface: bearing support did not verify ({str(exc)})")
        if not report.get("ok") and _initial_alignment(state) and state.get("targetLength"):
            from . import span_fit
            current = {**state, **update, "components": {**state["components"], **update.get("components", {})}}
            try:
                divided = span_fit.repair(current, report, ctx)
                if divided:
                    divided["history"] = [*update.get("history", []), *divided["history"]]
                    update = divided
                    report = update["interfaces"]
            except (ValueError, ArithmeticError, OSError, Problem) as exc:
                logger.warning("Interrupted span did not verify: %s",str(exc))
                ctx.log(f"iface: interrupted span did not verify ({str(exc)})")
        if not report.get("ok") and _initial_alignment(state) and state.get("targetLength"):
            from . import root_fit
            current = {**state, **update, "components": {**state["components"], **update.get("components", {})}}
            try:
                adjusted = root_fit.repair(current, report, ctx)
                if adjusted:
                    adjusted["history"] = [*update.get("history", []), *adjusted["history"]]
                    update = adjusted
                    report = adjusted["interfaces"]
            except (ValueError, ArithmeticError, OSError, Problem) as exc:
                logger.warning("Insert pose did not verify: %s", str(exc))
                ctx.log(f"iface: insert pose did not verify ({str(exc)})")
        # Fit once after the first valid assembly. A later revision or a
        # manual adjustment must never be displaced by an automatic fit.
        if report.get("ok") and _initial_alignment(state) and state.get("conceptPath") and state.get("targetLength"):
            update["history"] = [*update.get("history", []), {"node": "iface", "alignmentAttempted": True}]
            try:
                from . import contour_fit
                import cv2
                from scipy.spatial import QhullError
                current = {**state, **update, "components": {**state["components"], **update.get("components", {})}}
                try:
                    aligned = contour_fit.propose(current, report, ctx)
                except (cv2.error, QhullError, np.linalg.LinAlgError) as exc:
                    raise ValueError("unreliable feature correspondence") from exc
                if aligned:
                    aligned["history"] = [*update.get("history", []), *aligned.get("history", [])]
                    return aligned
            except (ValueError, ArithmeticError, OSError, Problem) as exc:
                # Only the unmodified, independently verified layout is eligible.
                logger.warning("Reference alignment did not verify: %s",str(exc))
                ctx.log(f"iface: reference alignment did not verify ({str(exc)})")
        if state.get("targetLength") and state.get("components") and not report.get("worldTransform"):
            from . import contour_fit
            current={**state,**update,"components":{**state["components"],**update.get("components",{})}}
            try:
                normalized=contour_fit.normalize_world(current,report,ctx)
                if normalized:
                    normalized["history"]=[*update.get("history",[]),*normalized["history"]]
                    update=normalized
                    report=normalized["interfaces"]
            except (ValueError, ArithmeticError, OSError, Problem) as exc:
                logger.warning("Scale and grounding did not verify: %s",str(exc))
                ctx.log(f"iface: scale and grounding did not verify ({str(exc)})")
    # Cache hits depend on whether this worker was restarted. They are diagnostics, never
    # part of the approved assembly, its identity, or an input to another review.
    update["interfaces"] = {k: v for k, v in update["interfaces"].items() if k not in ("measuredPairs", "reusedPairs")}
    for back in report.get("sendBacks") or []:
        ctx.doubt({"componentId": back["componentId"], "what": back["mismatch"], "nodeId": "iface"}) \
            if state.get("reviewRound", 0) >= _max_rework() else None
    return update


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------

def _on_white(rgba: np.ndarray) -> Image.Image:
    alpha = rgba[..., 3:4] / 255.0
    return Image.fromarray((rgba[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8))


def _view(path: Path, modules: bool):
    if modules:
        from ...inspection_rays import Inspector
        inspector = Inspector(path)
        return inspector.frame, inspector
    from functools import partial
    return partial(quality_render.orbit_frame, quality_render.load_scene(path)[0]), None


def light_options(ctx, state, inspector, studio):
    cam = state["camera"]
    opts = {"mode": "concept_preview", "conceptCameraDir": blockout.part_camera_direction(cam, {}), "res": 640, "samples": 12,
            "conceptProjection": blockout.concept_projection(cam), "studioPreview": studio}
    if opts["studioPreview"]:
        from . import studio_light
        try:
            hint = studio_light.estimate(inspector, outline_review.measured_reference(state), cam)
        except (OSError, ValueError, KeyError, ArithmeticError, TypeError) as exc:
            ctx.doubt({"what": tr("参考图光照估计失败，本次使用标准影棚灯光。{reason}", reason=str(exc))})
        else:
            if hint:
                opts["studioKey"] = hint
    return opts


def lit_views(ctx, path_glb, out, opts, *, required=False):
    from ... import blender, material_process

    path = out / "concept_camera.png"
    paths = {}
    failed = None
    try:
        material_process.render_lights(path_glb, out, opts, what=tr("灯光渲染"), store=ctx.store)
    except blender.BlenderError as exc:
        if required:
            raise
        failed = exc
    # The review judges finish and light from this picture. A plain one in its place would be judged as if it were lit.
    why = _unreadable(out / "concept_lit.png", path)
    if why:
        raise failed or Problem(502, tr("概念视角的灯光渲染图读不出来：{reason}", reason=why), code="WORKFLOW_RENDER_FAILED")
    paths["conceptCamera"] = str(path)
    if opts["studioPreview"]:
        why = _unreadable(out / "studio_lit.png", out / "studio.png")
        if why:
            if required:
                raise Problem(502, tr("概念视角的灯光渲染图读不出来：{reason}", reason=why), code="WORKFLOW_RENDER_FAILED")
            ctx.doubt({"nodeId": "render", "what": tr(
                "棚拍灯光下的整机图没有渲染成功，复核时少看了这一张：{reason}", reason=str(failed or why))})
        else:
            paths["studioLight"] = str(out / "studio.png")
    return paths


def render(state: dict[str, Any]) -> dict[str, Any]:
    ctx = _ctx()
    out = ctx.new_dir()
    from ... import finish_layers

    assembly = {k: v for k, v in state["assembly"].items() if k != "finishComparison"}
    updated={}
    profile = (state.get("modulePlan") or {}).get("surfaceProfile")
    if assembly.get("procedural") and not assembly.get("surfaceLayers") and profile:
        from .deliver_steps import _collect_declared_joints
        surface = out / "surface.glb"
        stats = finish_layers.write(Path(assembly["glbPath"]), surface, ctx.check_cancelled,
                                    joints=_collect_declared_joints(state), profile=profile)
        saved=save_stage(ctx,state,surface,"render")
        assembly={**assembly,"assetId":saved["id"],"glbPath":str(surface),"surfaceLayers":stats}
        updated["assembly"]=assembly
    from . import assembly_review
    source = file_digest(Path(assembly["glbPath"])) if state.get("masterOnly") or assembly.get("partViews") else None
    with procs.span("render"):
        view, inspector = _view(Path(assembly["glbPath"]), bool(state.get("modulePlan")))
        paths: dict[str, str] = {}
        for name, (az, el) in ANGLES.items():
            frame = view(az, el, size=512)
            path = out / f"{name}.png"
            _on_white(inspection.neutral(frame)).save(path)
            paths[name] = str(path)
    cam = state.get("camera") or {}
    if cam:
        opts = light_options(ctx, state, inspector, bool(state.get("modulePlan")))
        paths.update(lit_views(ctx, Path(assembly["glbPath"]), out, opts))
        path = Path(paths["conceptCamera"])
        if opts["studioPreview"]:
            from . import material_views
            model = Path(assembly["glbPath"])
            with procs.span("render"):
                viewer = material_views.fitted_image(ctx, model, source or file_digest(model), cam, out, 1024)
            if viewer:
                paths["viewerPbr"] = str(viewer)
                if pair := assembly_review.finish_comparison(ctx, state, model, source or file_digest(model), cam, 1024):
                    assembly = {**assembly, "finishComparison": {**pair, "viewerSha256": file_digest(viewer)}}
        if Path(state["conceptPath"]).is_file():
            paths["compare"] = str(side_by_side(Path(state["conceptPath"]), path, out / "compare.png",
                                                fitted=opts["conceptProjection"] is not None))
    evidence = inspection.preview(ctx, state, assembly, out, inspector)
    updated["assembly"] = {**assembly, "inspection": evidence}
    if source:
        bound = _review_inputs({**state, "assembly": assembly, "renders": paths})
        if bound["modelSha256"] != source:
            raise _review_changed()
        updated["assembly"]["reviewInputs"] = bound
    return {**updated, "renders": paths}


def _review_changed() -> Problem:
    return Problem(422, tr("高模、部件或复核图已改变或不完整，请重新装配并复核"),
                   code="WORKFLOW_MASTER_REVIEW_CHANGED")


def _review_inputs(state):
    """Tie the complete views to the exact GLB, local sources and technical checks being reviewed."""
    paths = state.get("renders") or {}
    assembly = state.get("assembly") or {}
    try:
        if not set(ANGLES).issubset(paths) or not state.get("order"):
            raise _review_changed()
        measurement = {}
        if state.get("measurement") is not None:
            measurement = {"measurementSha256": file_digest(outline_review.measured_reference(state))}
        return {"modelSha256": file_digest(Path(assembly["glbPath"])),
                **measurement,
                "renderSha256": {k: file_digest(Path(v)) for k, v in paths.items()},
                "parts": {cid: state["built"][cid]["sha256"] for cid in state["order"]},
                "interfacesSha256": hashlib.sha256(json.dumps(state["interfaces"], sort_keys=True).encode()).hexdigest()}
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise _review_changed() from exc


def reviewed_master(state, sha):
    """Only the reviewed version on a passed branch may be published automatically."""
    result = _selection_evidence(state, sha)
    return {**result, "passed": state.get("passed") is True and result["passed"]}


def _selection_evidence(state, sha):
    """Validate the exact selection before both standalone release and game delivery."""
    from . import master_features, part_views

    bound = _review_inputs(state)
    verdict = state.get("verdict") or {}
    if (bound["modelSha256"] != sha or bound != state["assembly"].get("reviewInputs")
            or bound != verdict.get("reviewInputs")):
        raise _review_changed()
    entries = part_views.require_complete(state, placed=True)
    for row in entries:
        if row.get("sourceUnchanged"):
            continue
        part = state["built"][row["id"]]
        remaining = master_features.unresolved(state["components"][row["id"]], part)
        if remaining:
            row["unverifiedFeatures"] = remaining
        review = part.get("review") or {}
        # A legacy checklist with no digest supplies no feature evidence. Its missing observations must
        # all have been made against the selected GLB by the camera reviewer. Never ignore a conflicting
        # digest or a negative decision, even when a different reviewer found no remaining fault.
        row["passed"] = bool((part.get("checks") or {}).get("ok") is True and not remaining and not row.get("handedOn")
                             and review_decision.accepted(review)
                             and (review.get("sha256") == part["sha256"]
                                  or ("sha256" not in review and (part.get("viewReview") or {}).get("featureProof")))
                             and all(isinstance(r, dict) and r.get("present") in ("yes", "unsure")
                                     for r in review.get("checklist") or []))
    interface = state["interfaces"]
    connected = bool(interface.get("ok") is True and not interface.get("sendBacks"))
    score = verdict.get("score")
    assembled = bool(type(score) in (int, float) and 0 <= score <= 10
                     and _checked_verdict(state, verdict)["accept"]
                     and set(verdict.get("counts") or {}) == set(bound["parts"])
                     and (verdict.get("mediaReview") or {}).get("decision") == "accept")
    passed = bool(connected and assembled and any(e.get("passed") for e in entries)
                  and all(e.get("passed") or e.get("sourceUnchanged") for e in entries))
    return {"passed": passed, "modelSha256": sha, "reviewScore": verdict.get("score"), "parts": entries,
            "interfacesPassed": connected, "assemblyPassed": assembled}


def _unreadable(source: Path, target: Path) -> str | None:
    """Why there is no lit picture in `source`; None when it was written to `target`, on white."""
    try:
        with Image.open(source) as lit:
            _on_white(np.asarray(lit.convert("RGBA"))).save(target)
    except OSError as exc:
        return str(exc)
    return None


def side_by_side(left: Path, right: Path, target: Path, height: int = 640, *, fitted=False) -> Path:
    """Preserve the projection's framing. A fitted square sensor includes the entire reference plus its border."""
    images = []
    for p in (left, right):
        with Image.open(p) as source:
            im = source.convert("RGB")
        if fitted and not images:
            # Place the reference in the sensor, never crop or resize the result to its subject's bounds.
            scale = height / (max(im.size) * blockout.CONCEPT_SENSOR_MARGIN)
            reference = im.resize(tuple(max(1, round(side * scale)) for side in im.size), Image.Resampling.LANCZOS)
            panel = Image.new("RGB", (height, height), "white")
            panel.paste(reference, ((height - reference.width) // 2, (height - reference.height) // 2))
            images.append(panel)
        else:
            images.append(im.resize((max(1, round(im.width * height / im.height)), height)))
    canvas = Image.new("RGB", (sum(i.width for i in images) + 8, height), (255, 255, 255))
    canvas.paste(images[0], (0, 0))
    canvas.paste(images[1], (images[0].width + 8, 0))
    canvas.save(target)
    return target


# ---------------------------------------------------------------------------
# highpoly
# ---------------------------------------------------------------------------

def part_list(state: dict[str, Any]) -> list[dict[str, Any]]:
    built = state.get("built") or {}
    return [{"id": cid, "label": c.get("label") or cid, "count": len(c.get("placements") or []) or 1,
             "material": c.get("material") or "", "details": list(c.get("details") or []),
             "finishIds": (built.get(cid) or {}).get("finishIds") or []}
            for cid, c in _active(state).items()]


def _instruction(parts: list[dict[str, Any]], has_compare: bool) -> str:
    listing = "\n".join(f"- {p['id']} ({p['label']}): expected {p['count']} placed, material {p['material']!r}"
                        + (f", actual finish IDs on faces: {json.dumps(p['finishIds'])}" if p.get("finishIds") else "")
                        for p in parts)
    picture = ("compare.png shows the concept image (left) next to the assembled model rendered from the same "
               "angle (right). " if has_compare else "")
    return (
        "You review a finished 3D model against its concept image. You did not build it. concept.png is the "
        f"concept. {picture}The six static views show base colour under a fixed diffuse light without emission. "
        "Highlights and glow are missing from them for that reason; they show the geometry.\n"
        f"Parts that must be present:\n{listing}\n\n"
        "Count EVERY listed part. Each required issue goes to whoever changes the part, as you write it.\n"
        'Write JSON: {"visualPass": <boolean>, "parts": {"<part id>": {"seen": <count>, "note": "<short>"}, ...} (every id above),'
        ' "score": <0-10, overall visual correspondence of the assembled model to the concept>, "missing": ["<part id not found at all or too few>"], '
        '"issues": [{"componentId": "<id>", "what": "<what is wrong, concrete>", "from": "shape"|"mat"|"placement"}]}. '
        '"shape" = change specific geometry parameters, "mat" = colour or surface, "placement" = position, size or '
        "rotation in the assembly."
        + review_decision.GUIDE
    )


def make_check(ids: list[str]):
    known = set(ids)

    def check(data: dict[str, Any]) -> dict[str, Any]:
        parts = data.get("parts")
        if not isinstance(parts, dict):
            raise ValueError('"parts" must be an object with one entry for every listed part')
        unmentioned = [i for i in ids if i not in parts]
        if unmentioned:
            raise ValueError("these listed parts are not mentioned in \"parts\": " + ", ".join(unmentioned))
        score = data.get("score")
        if type(score) not in (int, float):
            raise ValueError('"score" must be a number from 0 to 10')
        if not 0 <= score <= 10:
            raise ValueError('"score" must be between 0 and 10')
        visual = review_decision.visual(data)
        if not isinstance(data.get("issues"), list) or not isinstance(data.get("missing"), list):
            raise ValueError('"issues" and "missing" must be arrays, empty when there are none')
        missing = [str(m) for m in data["missing"]]
        bad = [m for m in missing if m not in known]
        if bad:
            raise ValueError('"missing" names unknown parts: ' + ", ".join(bad))
        issues = []
        for row in data["issues"]:
            if (not isinstance(row, dict) or str(row.get("componentId")) not in known
                    or not isinstance(row.get("what"), str) or not row["what"].strip()):
                raise ValueError('every issue needs a listed "componentId" and a "what"')
            origin = str(row.get("from") or "")
            if origin not in FROM_VALUES:
                raise ValueError('"from" of an issue must be one of ' + ", ".join(FROM_VALUES))
            issues.append({"componentId": str(row["componentId"]), "what": str(row["what"]), "from": origin})
        counts = {k: v.get("seen") if isinstance(v, dict) else v for k, v in parts.items() if k in known}
        for cid, seen in counts.items():
            if type(seen) is not int or seen < 0:
                raise ValueError(f"{cid}.seen must be a nonnegative integer")
            if not seen and cid not in missing and not any(i["componentId"] == cid for i in issues):
                missing.append(cid)
        if not visual and not missing and not issues:
            raise ValueError("explain a failed visual review with a concrete issue or missing part")
        return {"visualPass": visual, "score": score, "missing": missing, "issues": issues,
                "accept": visual and not missing and not issues, "counts": counts}

    return check


def _checked_verdict(state: dict, raw: dict) -> dict:
    assembly, interfaces = state.get("assembly") or {}, state.get("interfaces") or {}
    missing = list(raw.get("missing", []))
    issues = list(raw.get("issues") or [])
    for back in interfaces.get("sendBacks") or []:
        issue = {"componentId": back["componentId"], "from": "placement", "what": back["mismatch"]}
        if issue not in issues:
            issues.append(issue)
    for cid, comp in _active(state).items():
        owners = assembly.get("owners")
        if owners and list(owners.values()).count(cid) < len(comp.get("placements") or []):
            if cid not in missing:
                missing.append(cid)
    from . import assembly_review

    accepted = bool(assembly_review.approved(raw) and not missing and not issues and interfaces.get("ok") is not False)
    return {**raw, "accept": accepted, "missing": missing, "issues": issues}


def _placement_updates(state, verdict, changes):
    """Validate corrections of single instances against the exact version the reviewer saw."""
    from .plan import _check_bounds, _placement

    if not isinstance(changes, list):
        raise ValueError("changes must be an array")
    components = _active(state)
    eligible = {i["componentId"] for i in verdict["issues"] if i["from"] == "placement"} - set(verdict.get("missing",[]))
    positions = {p["id"]: (cid, p) for cid in eligible for p in components[cid]["placements"]}
    edits = {}
    for row in changes:
        pid = row.get("id") if isinstance(row, dict) else None
        if not isinstance(pid, str) or pid not in positions or pid in edits:
            raise ValueError("only correct a visible placement once, with a placement issue")
        rotation_keys = ("rotationYDeg", "rotationXDeg", "rotationZDeg")
        if set(row) - {"id", "centerYUp", "sizeYUp", *rotation_keys} or len(row) < 2:
            raise ValueError("only position, size and orientation may change")
        cid, old = positions[pid]
        new = {**old, **_placement({**old, **row}, cid, 0)}
        # Normalisation omits default angles. Explicit zeros must still undo a tilt.
        for key in rotation_keys:
            if key in row:
                new[key] = float(row[key])
        if old.get("pivotYUp") is not None:
            local = {**components[cid], "placements": [old], "joint": {"origin": old["pivotYUp"]}}
            new["pivotYUp"] = _placement_pivot(local, {**new, "pivotYUp": None})
        edits[pid] = new
    updated = {}
    for cid in eligible:
        comp = components[cid]
        places = [edits.get(p["id"], p) for p in comp["placements"]]
        if places == comp["placements"]:
            continue
        updated[cid] = {**comp, "placements": places}
        joint = comp.get("joint") or {}
        if joint.get("origin") is not None:
            updated[cid]["joint"] = {**joint, "origin": _placement_pivot(comp, places[0])}
    _check_bounds(list(updated.values()), state["targetLength"])
    from ... import assembly_alignment
    assembly_alignment.guard(components, {**components, **updated}, state["targetLength"])
    return updated


def _highpoly_schema(
    part_ids: list[str],
    *,
    collective: bool,
    allow_changes: bool,
    allow_palette_patch: bool,
    editable_parts=(),
    assessed_views=(),
    compare=False,
) -> dict[str, Any]:
    part_entry_props: dict[str, Any] = {
        "seen": {"type": "integer", "minimum": 0},
        "note": {"type": "string"},
    }
    part_entry_req = ["seen"]
    if collective:
        part_entry_props["visualPass"] = {"type": "boolean"}
        part_entry_props["score"] = {"type": "number", "minimum": 0, "maximum": 10}
        part_entry_props["features"] = {"type": "string"}
    issue_props: dict[str, Any] = {
        "componentId": {"type": "string", "enum": list(part_ids)} if part_ids else {"type": "string"},
        "what": {"type": "string"},
        "from": {"type": "string", "enum": list(FROM_VALUES)},
    }
    issue_props["kind"] = {"type": "string", "enum": list(review_decision.KINDS)}
    issue_props["priority"] = {"type": "string", "enum": list(review_decision.PRIORITIES)}
    issue_props["optional"] = {"type": "boolean"}
    props: dict[str, Any] = {
        "visualPass": {"type": "boolean"},
        "parts": {
            "type": "object",
            "required": list(part_ids),
            "properties": {
                cid: {"type": "object", "required": part_entry_req, "properties": part_entry_props}
                for cid in part_ids
            },
        },
        "score": {"type": "number", "minimum": 0, "maximum": 10},
        "missing": {"type": "array", "items": {"type": "string"}},
        "issues": {
            "type": "array",
            "items": {"type": "object", "required": ["componentId", "what", "from"], "properties": issue_props},
        },
    }
    required = ["visualPass", "parts", "score", "missing", "issues"]
    if collective:
        from . import assembly_review

        props["grades"] = {
            "type": "object",
            "required": list(assembly_review.AXES),
            "properties": {
                axis: {"type": "number", "minimum": 0, "maximum": 10}
                for axis in assembly_review.AXES
            },
        }
        required.append("grades")
        if assessed_views:
            props["assessment"] = assembly_review.assessment_schema(assessed_views, compare)
            required.append("assessment")
    if allow_changes:
        props["changes"] = {"type": "array", "items": {"type": "object"}}
    if allow_palette_patch:
        props["palettePatch"] = solid_surfaces.patch_schema()
    if editable_parts:
        from . import module_build

        props["shapePatches"] = {"type": "object", "propertyNames": {"enum": list(editable_parts)},
                                 "additionalProperties": module_build.patch_schema(local_finish=True)}
    return {"type": "object", "required": required, "properties": props}


def _best_assembly(state: dict[str, Any]) -> dict[str, Any]:
    """The best scoring assembly since a person last asked for a change; an earlier one is without that change."""
    best = state.get("bestAssembly") or {}
    return best if int(best.get("round") or 0) >= int(state.get("personRound") or 0) else {}


def _turntable(ctx, state, views):
    """A full orbit of the delivered GLB with viewer materials. Keep all six diagnostic views."""
    from contextlib import closing
    from . import material_views
    review = media_review.prepare(ctx, media_review.VIDEO, reviewer=True, program_only=True)
    # A screen clip belongs to one recorded inspection version. A checkpoint
    # predating versioned inspections can still be sent to the reviewer.
    record = state["assembly"].get("inspection")
    if review.skipped and (not record or ctx.unattended()):
        return review.absence()
    fps, seconds = 20, 3  # timing of one presentation turn
    count = fps * seconds
    from ...inspection_rays import Inspector

    model = Path(state["assembly"]["glbPath"])
    digest = file_digest(model)
    if record and record.get("sha256") and digest != record["sha256"]:
        raise Problem(422, tr("模型已变更，请重新渲染后再审片"), code="WORKFLOW_RENDER_FAILED")
    elevation = ANGLES["front"][1]

    @procs.span("render")
    def render_orbit():
        folder = ctx.new_dir()
        scene = Inspector(model)
        poses = scene.turntable((360 * frame / count for frame in range(count)), elevation)
        screen = folder / "orbit.webm" if record else None
        with closing(material_views.turntable(ctx, model, digest, scene, poses, 512)) as pictures:
            path = review.movie(folder / "orbit.mp4", pictures, count, fps, screen=screen)
        files = {"review": path, **({"screen": screen} if screen else {})}
        return {role: {"src": p.relative_to(ctx.run_dir).as_posix(), "sha256": file_digest(p)} for role, p in files.items()}

    # Re-entering this step after receiving an answer must reuse the same
    # bytes, including the original-rate pictures the person can annotate.
    key = f"model-orbit-studio:{digest}:{fps}:{count}:{elevation}:{review.slower}:{bool(review.skipped)}:{bool(record)}"
    files = ctx.kept(key, render_orbit)
    for info in files.values():
        path = ctx.run_dir / info["src"]
        if not path.is_file() or file_digest(path) != info["sha256"]:
            raise Problem(422, tr("审片文件已变更，请重新渲染"), code="WORKFLOW_RENDER_FAILED")
    result = review.assess(ctx.run_dir / files["review"]["src"], count=count, rate=fps, goal=state.get("prompt", ""),
                           references=state.get("pictures"), views=views, parts=_frame_targets(state), stages=("shape", "mat"),
                           scope="The camera orbits the static high-poly assembly at fixed scale around a fixed centre. "
                                 "The orbit shows the GLB with the model viewer's materials and studio lighting. "
                                 "The six fixed diffuse views show geometry and base colour, not optical properties. "
                                 "A concept image is marked concept."
                                 + concept_context(state))
    if "screen" in files:
        result.update(clip={"src": files["screen"]["src"], "count": count, "fps": fps,
                            "version": len(state.get("inspectionVersions") or []) + 1},
                      screenSha256=files["screen"]["sha256"], modelSha256=digest)
    return result


def _independent_reviews(ctx, state, orbit_views, judge, renewed):
    """Two isolated judgements on the same version. Only the graph thread may ask to raise a cap."""
    from concurrent.futures import ThreadPoolExecutor

    record = state["assembly"].get("inspection")
    parallel = bool(record and not ctx.policy().get("spendCap") and ctx.parallel_capacity() > 1)

    def stills():
        key = f"highpoly:{gates.task_id()}"
        if renewed:
            checks = {cid: part["checks"] for cid, part in renewed.items()}
            key += ":" + hashlib.sha256(json.dumps(checks, sort_keys=True).encode()).hexdigest()
        return gates.kept_charge(ctx, key, judge)

    if not parallel:
        movie = _turntable(ctx, state, orbit_views)
        return movie, judge() if movie["decision"] == "skipped" else stills()

    # The media cache is keyed on the movie and every submitted attachment.
    # Keep the still result too, so a failure of either branch only retries that branch.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="assembly-orbit") as pool:
        movie = pool.submit(procs.carried(_turntable), ctx, state, orbit_views)
        verdict = stills()
        return movie.result(), verdict


def highpoly(state: dict[str, Any]) -> dict[str, Any]:
    from . import module_build

    renders = state.get("renders") or {}
    bound_review = state.get("masterOnly") or (state.get("assembly") or {}).get("partViews")
    if bound_review and _review_inputs(state) != state["assembly"].get("reviewInputs"):
        raise _review_changed()
    block = state.get("blockout") or {}
    focus = (block.get("layout") or {}).get("focus")
    recorded = ((state.get("assembly") or {}).get("inspection") or {}).get("outline")
    outline = inspection.review_outline(_ctx(), state) if recorded else None
    if outline is not recorded and outline is not None:
        assembly = state["assembly"]
        state = {**state, "assembly": {**assembly, "inspection": {**assembly["inspection"], "outline": outline}}}
    if (blockout.requires_drawing_evidence(block) and focus and (not outline or not outline.get("difference")
            or not set(focus) <= (outline.get("placements") or {}).keys()
            or not (_ctx().run_dir / outline["difference"]).is_file())):
        raise Problem(422, tr("四视图轮廓复测尚未完成"), code="WORKFLOW_LAYOUT_MISMATCH")
    parts = part_list(state)
    files = {"concept.png": Path(state["conceptPath"])} if state.get("conceptPath") else {}
    for name, path in renders.items():
        files[f"{name}.png"] = Path(path)
    part_ids = [p["id"] for p in parts]
    check = make_check(part_ids)
    from . import assembly_review, part_views
    instruction = _instruction(parts, "compare" in renders)
    background = modelling_brief(state)
    instruction += part_views.opposite_guidance({cid: (state.get("sheets") or {}).get(cid) for cid in part_ids})
    # The movie reviewer gets the original views, never the other reviewer's
    # marked differences, repair operations or conclusions.
    orbit_views = dict(files)
    if block.get("verifyGeometry") and focus:
        instruction += ("\nWhether the following instances are in the right place could not be measured. Only looking at them beside the "
                        "reference tells. A part that is hidden is not missing. "
                        + json.dumps(focus))
    if outline:
        files["geometry_difference.png"] = _ctx().run_dir / outline["difference"]
        instruction += (
            "\nThe difference image traces the actual mesh from the assembly's reference camera. "
            "The box measurement records the earlier blockout in its own camera. "
            "Blue means uncovered reference, red excess, grey overlap. Measurements in each marked window "
            "compare visible instance geometry to all reference foreground in that window, not a segmentation "
            "of the part: another part in front of it changes the numbers too. The axes, references and ranges of the joints are "
            "settled. "
            + json.dumps(outline, ensure_ascii=False))
    if renders.get("studioLight"):
        instruction += ("\nstudioLight.png shows the model from the same camera under directional lights, which make bevels, gloss, "
                        "translucency and depth visible. The light is not that of the concept, so it is no difference of the model.")
    if renders.get("viewerPbr"):
        instruction += ("\nviewerPbr.png is the assembled GLB from the fitted perspective, with the workshop's actual "
                        "materials, studio environment and tone mapping. The backdrop and lights are not part of the asset.")
    collective=(state.get("modulePlan") or {}).get("reviewMode")==assembly_review.MODE
    best = _best_assembly(state)
    previous = assembly_review.baseline(state, best) if collective else None
    if previous:
        files["baseline.png"] = previous
        if (state["assembly"].get("finishComparison") or {}).get("layoutUnchanged"):
            instruction += (
                "\nThe previous and current GLBs have identical static vertex positions, normals, UVs, indices "
                "and node transforms. Only surface data was edited. Silhouette, spatial and geometry grades concern "
                "the current form. Record any previously hidden shape problem visible now, identifying its view. "
                "Surface contrast and transparency can change which details are visible. Material IDs identify "
                "bindings only. A local material copy can differ from the shared source by explicit selection. "
                "Its ID does not establish a visual defect."
            )
    renewed = {}
    if collective:
        from . import visible_review

        evidence = assembly_review.measured(state)
        instruction += visible_review.observations(evidence)
        renewed = module_build.renew_checks(state, _ctx())
        if renewed:
            state = {**state, "built": {**state["built"], **renewed}}
        lists, inspection_prompt = assembly_review.requested(state, files, _ctx())
        instruction += inspection_prompt
        if renders:
            instruction += assembly_review.assessment_instructions(renders, bool(previous))
    has_palette = bool((state.get("modulePlan") or {}).get("palette"))
    if has_palette:
        instruction += (
            "\nWhen a material defect requires refining shared palette colour, roughness, metallic, surface layers, "
            "or optics (clearcoat/transmission/ior/volume), you may include an optional top-level \"palettePatch\" "
            "object. A change applies to every surface explicitly bound to that finish. For a material-only "
            "finding the workflow can render these values directly on the reviewed mesh before asking for "
            "another design. The changed surfaces and the complete assembly are checked again. "
            + solid_surfaces.patch_format()
        )
        instruction += inspection.tile_facts({cid: (state.get("built") or {}).get(cid) for cid in part_ids})
        if state.get("finishLocks"):
            instruction += ("\nThese finish parameters were selected by the user and cannot change in an automatic "
                            "revision: " + json.dumps(state["finishLocks"], ensure_ascii=False))
    conflicts = {cid: [issue for issue in (part.get("review") or {}).get("corrections") or []
                       if state.get("modulePlan") or issue.get("from")=="placement"]
                 for cid, part in (state.get("built") or {}).items()}
    conflicts = {k: notes for k, notes in conflicts.items() if notes and k in _active(state)}
    if conflicts:
        instruction += ("\nEarlier observations may refer to an earlier revision, individual parts or their assembly. "
                        "Verify them on this model. Only differences still visible here are current issues. "
                        + json.dumps(conflicts,ensure_ascii=False))
    correct = bool(state.get("targetLength") and state.get("inputKind") in CONCEPT_INPUTS
                   and int(state.get("reviewRound") or 0) < _max_rework())
    sources = {}
    if correct and collective and not state.get("finishLocks"):
        sources = assembly_review.editable_shapes(state, files, _ctx())
        if sources:
            instruction += (
                "\nFor a visible part with shape issues, assembly_geometry.json lists its current operations "
                "by component ID under parts. The issue text records the observation. Only structured changes "
                "can be executed directly. When the replacement values are known, put the complete local edit "
                "in top-level shapePatches under the affected component ID. " + module_build.PATCH_FIELDS +
                "For simultaneous shape and mat issues, include a finish assignment edit, a nested palettePatch "
                "or a top-level palettePatch that changes a bound finish. A nested patch changes only that part. The top-level "
                "palettePatch changes all bound parts and cannot edit the same finish as a local patch. "
                "Omit the member if it needs separate design or trials. Patches are recompiled and "
                "rechecked against the drawings and assembly. Editable IDs: " + json.dumps(list(sources))
            )
    if correct:
        instances = _review_instances(state)
        if any("operationOriginOffsetYUp" in item for rows in instances.values() for item in rows):
            instruction += (
                "\nAfter fitting all operations to the envelope, the original local [0,0,0] is at "
                "centerYUp + operationOriginOffsetYUp (world metres, including mirror and rotation). "
                "This origin does not imply a required alignment. For an intended world origin with unchanged "
                "geometry, size and orientation, centerYUp equals that target minus the offset.")
        if any("operationPercentPerWorldMM" in item for rows in instances.values() for item in rows):
            instruction += module_build.OPERATION_DISPLACEMENT
        joints = (state.get("interfaces") or {}).get("joints") or {}
        collisions = [{"node": j["name"], "declared": j.get("declaredRange"), "clear": j.get("range"),
                       "obstacle": j["hits"][0].get("with")}
                      for j in joints.get("joints") or [] if j.get("verified") and j.get("hits")]
        if collisions:
            instruction += ("\nMeasured joint collisions: a part cannot move through its whole declared range, because the obstacle is in the "
                            "way. These ranges stay as declared. " + json.dumps(collisions))
        instruction += (
            "\nThese are the actual placements in metres, Y up, +Z front. Use them for counts. "
            "A hidden copy is not missing. When something is in the wrong place, give a placement issue of its component, "
            "and with it, if you know the right place, top-level changes: "
            '"changes":[{"id":"instance_id","centerYUp":[0,1,0]}] with centerYUp, sizeYUp, rotationYDeg, rotationXDeg or rotationZDeg, '
            "as absolute values. They are applied without building the part again: a new sizeYUp stretches the finished part, and a "
            "copy that loses the contact it has now or runs into another part is not moved. "
            + json.dumps(instances, separators=(",", ":")))
        constraints = {k: v["fitting"] for k, v in _active(state).items() if v.get("fitting")}
        if constraints:
            from ... import assembly_alignment
            instruction += assembly_alignment.GUIDE + "\nPlacement constraints: " + json.dumps(constraints)

    from .plan import add_whole_sheet

    # Field repairs can start a clean session. They still need the user's request
    # and the distinction between supplied and generated references.
    background += add_whole_sheet(state, files) + inputs.add_to_question(_ctx().store, state.get("pictures"), files)

    def validate(raw):
        if collective:
            assembly_review.repair_fields(raw,lists,validate)
        result = check(raw)
        if collective:
            if renders:
                result["assessment"] = assembly_review.check_assessment(raw, renders, bool(previous), validate)
            result = assembly_review.validate(raw, result, lists, state=state)
            if renders and (result["assessment"]["brief"]["status"] != "met" or assembly_review.concerns(result)):
                result["accept"] = False
        else:
            assembly_review.partition(raw, result, state)
        if has_palette and "palettePatch" in raw and raw["palettePatch"] != {}:
            result["palettePatch"] = assembly_review.checked_finishes(
                raw, state["modulePlan"]["palette"], state.get("finishLocks") or {}, validate
            )
        if "shapePatches" in raw:
            result["shapePatches"] = assembly_review.shape_proposals(raw, result, sources)
        if correct and raw.get("changes"):
            proposed = _placement_updates(state, result, raw["changes"])
            if not collective or assembly_review.safe_moves(state, proposed):
                result["placementUpdates"] = proposed
            else:
                result["placementRejected"] = "support_clearance"
        return result

    from . import material_source

    ctx = _ctx()

    def judge():
        with material_source.during_review(state, ctx if collective else None):
            return ai.ask(
                ctx, instruction + (
                    "\nThe concept camera image is a neutral Cycles render: it shows the surface finish."
                    if renders.get("conceptCamera") else ""), validate,
                files=files, review=True, agent=True, background=background,
                schema=_highpoly_schema(
                    part_ids,
                    collective=collective,
                    allow_changes=correct,
                    allow_palette_patch=has_palette,
                    editable_parts=sources,
                    assessed_views=renders,
                    compare=bool(previous),
                )).value

    reviewed, verdict = _independent_reviews(ctx, state, orbit_views, judge, renewed)
    ctx.check_cancelled()
    if reviewed.get("modelSha256") and file_digest(Path(state["assembly"]["glbPath"])) != reviewed["modelSha256"]:
        raise _review_changed()
    verdict = _checked_verdict(state, verdict)
    if verdict.get("assessment"):
        photographs = {name: Path(path) for name, path in renders.items()}
        if previous:
            if assembly_review.baseline(state, best) != previous:
                raise _review_changed()
            photographs["baseline"] = previous
            if pair := state["assembly"].get("finishComparison"):
                verdict["finishComparison"] = {"version": pair["source"]["version"],
                                                "layoutUnchanged": pair["layoutUnchanged"]}
        verdict["assessedViews"] = {name: path.relative_to(ctx.run_dir).as_posix()
                                    for name, path in photographs.items()}
    if bound_review:
        bound = _review_inputs(state)
        if bound != state["assembly"].get("reviewInputs"):
            raise _review_changed()
        verdict["reviewInputs"] = bound
    verdict["mediaReview"] = reviewed
    # What only shows while the model turns goes the same way back as what the still views show.
    verdict["issues"] = [*(verdict.get("issues") or []), *(
        {"componentId": row["part"], "from": row["from"], "what": row["what"], "priority": "major"}
        for row in reviewed.get("changes") or [])]
    # A part that went on with open faults is not approved by a look at the whole.
    open_rows = [{"componentId": cid, "from": row["fix"], "what": row["what"], "source": "partReview",
                  **({"priority": row["priority"]} if "priority" in row else {})}
                 for cid, part in (state.get("built") or {}).items()
                 if part and part_views.released(part.get("viewReview") or {}) for row in part["viewReview"]["faults"]]
    if open_rows:
        verdict["issues"] += open_rows
        verdict["accept"] = False
    if reviewed["decision"] in ("revise", "unavailable") or (
            reviewed["decision"] == "skipped" and state["assembly"].get("inspection") and not state.get("masterOnly")):
        verdict["accept"] = False
    round_no = int(state.get("reviewRound") or 0)
    result: dict[str, Any] = {"verdict": verdict}
    if outline is not recorded and outline is not None:
        result["assembly"] = state["assembly"]
    built=state.get("built") or {}
    if collective:
        result["built"]=assembly_review.apply(state,verdict)
        built={**built,**result["built"]}
        if evidence.get("modelSha256") and not assembly_review.still_current(state, evidence):
            raise _review_changed()
        verdict["evidence"] = evidence
        if (evidence.get("modelSha256") and not verdict.get("placementUpdates")
                and not verdict.get("placementRejected") and not verdict.get("missing")
                and any(row["from"] == "placement" for row in verdict["issues"])):
            from . import contour_fit
            import cv2
            from scipy.spatial import QhullError

            try:
                verdict.update(contour_fit.local_placement(state, verdict, ctx))
            except (ValueError, OSError, ArithmeticError, np.linalg.LinAlgError, QhullError, cv2.error) as exc:
                verdict["placementWarning"] = str(exc)
                ctx.log(f"iface: local placement did not verify ({exc})")
            if not assembly_review.still_current(state, evidence):
                raise _review_changed()
    versions = inspection.version(state, verdict, built)
    if versions:
        result["inspectionVersions"] = versions
    candidate={
        "score": verdict["score"] - 10 * len(verdict["missing"]), "assembly": state["assembly"],
        "verdict": verdict, "renders": renders, "round": round_no, "camera":state.get("camera"),
        "referenceSha256": (state.get("conceptSource") or {}).get("sha256"),
        "interfaces":state.get("interfaces") or {},"components":_active(state),
        "built":{cid:{k:v for k,v in part.items() if k!="others"} for cid,part in built.items() if part},
        **({"modulePlan": state["modulePlan"]} if state.get("modulePlan") else {}),
    }
    if best.get("score") is None or assembly_review.prefer(candidate, best):
        result["bestAssembly"]=candidate
    blockers = {(row["componentId"], row["from"]) for row in verdict["issues"]}
    for note in assembly_review.concerns(verdict):
        ctx.doubt({"nodeId": "highpoly", "what": note, "tried": round_no})
    blockers.update((cid, "missing") for cid in verdict["missing"])
    result["history"] = [{"node": "highpoly", "score": verdict["score"], "accept": verdict["accept"],
                          "blockers": [list(pair) for pair in sorted(blockers)],
                          **({"rechecked": list(renewed)} if renewed else {}),
                          **({"measured":verdict["evidence"].get("score"),
                              "selected": "bestAssembly" in result} if collective else {})}]
    return result


def _frame_targets(state):
    return {cid: f"{row['label']} · {cid}" if row.get("label") and row["label"] != cid else cid
            for cid, row in _active(state).items()}


def _orbit_question(state):
    clip = ((state.get("verdict") or {}).get("mediaReview") or {}).get("clip")
    if not clip:
        return {}
    previous = state.get("orbitReview") or {}
    frames = [round(az * clip["count"] / 360) for az, el in ANGLES.values() if el == ANGLES["front"][1]]
    return {"clip": clip, "previousClip": previous.get("clip"), "frames": frames,
            "frameNotes": previous.get("frameNotes", []),
            "frameTargets": [{"id": cid, "label": label} for cid, label in _frame_targets(state).items()]}


def review_highpoly(state: dict[str, Any]) -> InterruptRequest:
    from . import assembly_review, mesh_repair

    verdict = state.get("verdict") or {}
    renders = state.get("renders") or {}
    notes = media_review.notes(verdict)
    if verdict.get("placementWarning"):
        notes.append(verdict["placementWarning"])
    last_action = next((row for row in reversed(state.get("history") or [])
                        if row.get("node") == "highpoly" and row.get("decision")), {})
    finish_review = bool(last_action.get("finishOnly") and not verdict.get("accept"))
    try:
        repair = mesh_repair.available(state)
    except Problem as exc:
        notes.append(str(exc))
        repair = {}
    try:
        finishes = inspection.proposed_finishes(state)
    except Problem as exc:
        # A damaged component must not hide the actions that can repair it.
        notes.append(str(exc))
        finishes = []
    items = [{"id": name, "label": name, "imagePath": path, "status": "pending"} for name, path in renders.items()]
    blocked = (not _checked_verdict(state, verdict)["accept"] and not state.get("masterOnly")
               or media_review.decision(verdict) in ("revise", "unavailable"))
    # Rendering the review panel outside a live run has no automatic rework policy.
    automatic = judge_highpoly(state) if blocked and gates.current() is not None else {}
    needs_decision = blocked and automatic.get("action") != "revise"
    if (blocked and not needs_decision and not automatic.get("selectedParts") and state.get("built")
            and (automatic.get("formValues") or {}).get("applyPlacements") and not verdict.get("palettePatch")):
        checked = dry_run_rework(state, candidate_components=verdict["placementUpdates"])
        if not checked["ok"]:
            needs_decision = True
            notes.append(tr("局部摆放校验失败，保留原位置。{why}", why=" / ".join(checked["summary"])))
    details = assembly_review.breakdown(state)
    if verdict.get("unverifiedParts"):
        notes.append(tr("这些部件未通过复核：{names}", names="、".join(verdict["unverifiedParts"])))
    if needs_decision and gates.current() is not None:
        done = int(state.get("reviewRound") or 0)
        if done >= min(_max_rework(), const("model3d.review_rounds")):
            details["reworkLimitReached"] = done
    local_fit = verdict.get("localFit")
    placement_fit = {}
    if local_fit and verdict.get("placementUpdates"):
        labels = _frame_targets(state)
        placement_fit = {"placementFit": {"members": [labels[cid] for cid in verdict["placementUpdates"]],
                                           "before": local_fit["before"]["iou"], "after": local_fit["after"]["iou"]}}
    return {
        "kind": "viewport_review", "title": tr("整机高模定版"),
        "personOnly": finish_review or needs_decision,
        "summary": tr("整机复核") + " " + (str(verdict["score"]) + "/10" if verdict.get("score") is not None else tr("未评分")),
        "items": items, "assetId": (state.get("assembly") or {}).get("assetId"),
        "options": [{"action": "approve", "label": tr("定版"), "style": "primary"},
                    {"action": "revise", "label": tr("返工选中的件"), "style": "secondary"},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"issues": verdict.get("issues") or [], "missing": verdict.get("missing") or [], "notes": notes,
                 "reviewDetails": details,
                 "partViews": (state.get("assembly") or {}).get("partViews"),
                 **placement_fit,
                 **({"meshRepair": repair} if repair else {}),
                 **_orbit_question(state), "versions": inspection.public_versions(state),
                 "finishes": finishes,
                 **({"shapeRepairs": [{"id": cid, "label": state["components"][cid].get("label") or cid}
                                       for cid in repairs]}
                    if finishes and (repairs := _shape_repairs(state, verdict)) else {}),
                 "glbPath": (state.get("assembly") or {}).get("glbPath")},
    }


def _to_rebuild(verdict: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Components that need a rebuild, with their shape / mat issues. Placement faults cannot be fixed by rebuilding."""
    rows: dict[str, list[dict[str, Any]]] = {}
    for issue in verdict.get("issues") or []:
        if issue["from"] in ("shape", "mat"):
            rows.setdefault(issue["componentId"], []).append(issue)
    for cid in verdict.get("missing") or []:
        rows.setdefault(cid, [{"componentId": cid, "what": "this part is missing or not recognisable in the "
                                                          "assembly", "from": "shape"}])
    return rows


def _shape_repairs(state, verdict):
    """The explicit shape findings that can accompany the displayed finish changes."""
    if (not state.get("modulePlan") or state.get("context") or state.get("inputKind") not in CONCEPT_INPUTS
            or verdict.get("missing") or not (verdict.get("evidence") or {}).get("modelSha256")):
        return []
    return [cid for cid, issues in _to_rebuild(verdict).items()
            if cid in (state.get("components") or {}) and any(item["from"] == "shape" for item in issues)]


def rework_targets(state: dict[str, Any], decision: ResumeDecision, rows: dict[str, Any], *, notes=()) -> list[str]:
    """Part types to rebuild. A person selects placements in the viewport (node names such as tower_1); they are
    mapped to their part type. An empty choice must never fall through to "rebuild everything"."""
    components = state.get("components") or {}
    owners = (state.get("assembly") or {}).get("owners") or {}
    picked = decision.get("selectedParts") or []
    chosen = list(dict.fromkeys(owners.get(p, p) for p in picked if owners.get(p, p) in components))
    if picked and (not chosen or any(owners.get(p, p) not in _active(state) for p in picked)):
        raise Problem(422, tr("选中的部位不属于任何零件，请在视口里重新选择要返工的件"), code="WORKFLOW_BAD_SELECTION")
    # Notes carry component IDs, never placement IDs. Do not remap them
    # through another instance that happens to have the same spelling.
    chosen = list(dict.fromkeys([*chosen, *(row["target"] for row in notes)]))
    chosen = chosen or [c for c in rows if c in components]
    if not chosen:
        raise Problem(422, tr("没有指出要返工哪一件，请在视口里选中要返工的件"), code="WORKFLOW_BAD_SELECTION")
    return chosen


def _within_round(state, verdict, rows, moves):
    """What the next automatic round may still do. Past the usual number of rounds only what no shipped model may have."""
    done, limit = int(state.get("reviewRound") or 0), _max_rework()
    if done >= limit:
        return {}, {}
    if done < const("model3d.review_rounds"):
        return rows, moves
    from . import assembly_review

    rows = {cid: issues for cid, issues in rows.items() if assembly_review.severe(state, verdict, cid, issues)}
    placed = [issue for issue in verdict.get("issues") or [] if issue["from"] == "placement"]
    return rows, moves if (state.get("interfaces") or {}).get("ok") is False or assembly_review._critical(placed) else {}


def judge_highpoly(state: dict[str, Any]) -> ResumeDecision:
    verdict = _checked_verdict(state, state.get("verdict") or {})
    if verdict.get("accept"):
        return {"action": "approve"}
    rows = _to_rebuild(verdict)
    if state.get("modulePlan"):
        # Preserve the total and the assembly round budget. A verified
        # finish transfer did not consume a geometry revision. Older
        # checkpoints without that evidence keep their original accounting.
        limit = _max_rework()
        eligible = {}
        for cid, issues in rows.items():
            part = (state.get("built") or {}).get(cid) or {}
            attempts = int(part.get("attempts") or 0)
            transfers = part.get("finishOnlyAttempts", 0)
            if type(transfers) is not int or transfers < 0 or transfers > max(0, attempts - 1):
                raise Problem(422, tr("部件 {id} 的材质返工记录与制作次数不符，请核对存档。", id=cid))
            if any(issue["from"] == "shape" for issue in issues):
                attempts -= transfers
            used = state["reworks"].get(cid, 0) if "reworks" in state else attempts - 1  # older runs did not count them
            if used < limit:
                eligible[cid] = issues
        rows = eligible
        from . import assembly_review
        if state["modulePlan"].get("reviewMode")==assembly_review.MODE:
            rows=assembly_review.revision_scope(state,verdict,rows)
    moves = verdict.get("placementUpdates") or {}
    if (moves and state.get("modulePlan") and state["modulePlan"].get("reviewMode") == assembly_review.MODE
            and assembly_review.stalled(state) and (state.get("interfaces") or {}).get("ok")
            and not assembly_review._critical(verdict.get("issues") or [])):
        moves = {}
    rows, moves = _within_round(state, verdict, rows, moves)
    if rows or moves:
        # No design change was requested. A known compiler repair uses the same
        # verified sources as the manual action, within this round's budget.
        if (rows and not moves and not verdict.get("palettePatch") and not verdict.get("missing")
                and all(issue.get("source") == "moduleCheck" for issue in verdict["issues"])
                and all((state["built"][cid].get("viewReview") or {}).get("passed") is True
                        and not (state["built"][cid].get("checks", {}).get("dryRunContacts") or {}).get("conflicts")
                        for cid in rows)):
            from . import mesh_repair

            scope = mesh_repair.available(state)
            if scope.keys() == rows.keys():
                return {"action": "revise", "formValues": {"repairMesh": scope}}
        return {"action": "revise", "selectedParts": sorted(rows),
                **({"formValues": {"applyPlacements": True}} if moves else {})}
    return {"action": "approve"}


def _frame_notes(decision, state):
    clip = ((state.get("verdict") or {}).get("mediaReview") or {}).get("clip")
    notes = media_review.frame_notes(decision, clip["count"] if clip and clip.get("src") else None, _frame_targets(state))
    if notes and set(decision["formValues"]) != {"frameNotes"}:
        raise Problem(422, tr("请单独提交审片批注，不能同时恢复版本或应用其他修改"), code="WORKFLOW_BAD_INPUT")
    return notes


def _orbit_changes(state, notes):
    """Read only the film of this decision. Hand each part its own marked views."""
    review = (state.get("verdict") or {}).get("mediaReview") or {}
    clip = review.get("clip")
    if not clip:
        return {}
    result = {"clip": clip, "frameNotes": notes}
    if not notes:
        return result
    from ...vfx import film

    ctx = _ctx()
    screen = ctx.run_dir / clip["src"]
    model = Path(state["assembly"]["glbPath"])
    if not screen.is_file() or file_digest(screen) != review["screenSha256"]:
        raise Problem(422, tr("审片文件已变更，请重新渲染"), code="WORKFLOW_RENDER_FAILED")
    if not model.is_file() or file_digest(model) != review["modelSha256"]:
        raise Problem(422, tr("模型已变更，请重新渲染后再审片"), code="WORKFLOW_RENDER_FAILED")
    wanted = {row["frame"] for row in notes}
    images = film.picked(screen, wanted)
    if images.keys() != wanted:
        raise Problem(422, tr("审片视频中的批注帧无法读取，请重新渲染"), code="WORKFLOW_RENDER_FAILED")
    folder = ctx.new_dir()
    for frame, image in images.items():
        image.save(folder / f"orbit_{frame}.png")
    pictures = {}
    for row in notes:
        name = f"orbit_{row['frame']}.png"
        pictures.setdefault(row["target"], {})[name] = str(folder / name)
    return {**result, "pictures": pictures}


def _check_local_fit(state, verdict):
    from . import assembly_review

    if verdict.get("localFit") and (
            run_edits(_ctx()) or not assembly_review.still_current(state, verdict.get("evidence") or {})):
        raise _review_changed()


def validate_highpoly(decision: ResumeDecision, state: dict[str, Any]) -> None:
    """Circled places go to the workers that build the parts again; without a rework nobody would see them."""
    notes = _frame_notes(decision, state)
    if "applyPlacements" in (decision.get("formValues") or {}):
        if decision["action"] != "revise" or decision["formValues"]["applyPlacements"] is not True:
            raise Problem(422, tr("任务参数无效"))
        _check_local_fit(state, state.get("verdict") or {})
    if {"finishScope", "shapeRepairs"} & (decision.get("formValues") or {}).keys():
        if decision["action"] != "revise":
            raise Problem(422, tr("任务参数无效"))
        apply_highpoly(state, decision)
    if "repairMesh" in (decision.get("formValues") or {}):
        from . import mesh_repair
        if decision["action"] != "revise":
            raise Problem(422, tr("任务参数无效"))
        mesh_repair.request(state, decision, notes)
    if decision["action"] != "revise" or "restore" in (decision.get("formValues") or {}):
        gates.refuse_unused(decision, "viewportSnips")


def _reviewed_finish_trials(state, verdict, rows, chosen, bindings, actual):
    """A selected material finding may already have an executable edit. This is a trial, never an approval."""
    from . import assembly_review, part_views

    evidence = verdict.get("evidence") or {}
    if (state["modulePlan"].get("reviewMode") != assembly_review.MODE or not evidence.get("modelSha256")
            or state.get("context") or state.get("masterOnly") or run_edits(_ctx())):
        return {}
    trials = {}
    for cid in chosen:
        issues = rows.get(cid)
        keys = bindings.get(cid, set()).intersection(actual)
        part = (state.get("built") or {}).get(cid) or {}
        if (not keys or not issues or cid in verdict.get("missing", ())
                or any(row["from"] != "mat" or row.get("source") for row in issues)
                or keys.intersection(state.get("finishLocks") or {})
                or part.get("backend") != "procedural" or (part.get("checks") or {}).get("ok") is not True
                or not part_views.trusted(cid, (state.get("sheets") or {}).get(cid) or {}, part)):
            continue
        trials[cid] = sorted(keys)
    if trials:
        bound = verdict.get("reviewInputs")
        if (not assembly_review.still_current(state, evidence)
                or (bound and (bound != state["assembly"].get("reviewInputs") or bound != _review_inputs(state)))):
            raise _review_changed()
    return trials


def apply_highpoly(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    from . import assembly_review

    notes = _frame_notes(decision, state)
    verdict = _checked_verdict(state, state.get("verdict") or {})
    rows = _to_rebuild(verdict)
    if decision.get("action") == "revise":
        form = decision.get("formValues") or {}
        combined = "shapeRepairs" in form
        if combined:
            # Component IDs here come from the reviewed findings, not viewport
            # instance names. Verify the exact proposal before assigning work.
            if (set(form) != {"shapeRepairs", "palettePatch"} or not form["shapeRepairs"]
                    or form["shapeRepairs"] != _shape_repairs(state, verdict)
                    or decision.get("sourceChannel") == "autopilot" or decision.get("selectedParts")
                    or decision.get("viewportSnips") or gates.in_words(decision) or notes):
                raise Problem(422, tr("任务参数无效"))
            if run_edits(_ctx()) or not assembly_review.still_current(state, verdict["evidence"]):
                raise _review_changed()
            shown = {row["id"]: row["entry"] for row in inspection.proposed_finishes(state)}
            if not shown or form["palettePatch"] != shown:
                raise Problem(422, tr("所选材质与当前部件的表面不匹配，请重新选择"), code="WORKFLOW_BAD_SELECTION")
            rows = {cid: [i for i in rows[cid] if i["from"] == "shape"] for cid in form["shapeRepairs"]}
        if "finishScope" in form and (
            form["finishScope"] != "local" or set(form) != {"finishScope", "palettePatch"}
            or not decision.get("selectedParts") or gates.in_words(decision) or decision.get("viewportSnips")
            or decision.get("sourceChannel") == "autopilot"
        ):
            raise Problem(422, tr("任务参数无效"))
        if "repairMesh" in form:
            from . import mesh_repair
            return mesh_repair.request(state, decision, notes)
        if "restore" in form:
            if set(form) != {"restore"} or decision.get("selectedParts") or not isinstance(form["restore"], dict):
                raise Problem(422, tr("任务参数无效"))
            return inspection.restore(state, form["restore"])
        if form.get("applyPlacements") and not verdict.get("placementUpdates"):
            # A paused review may predate local fitting. A request to apply
            # placements never authorizes rebuilding those prototypes.
            from . import contour_fit

            if not verdict.get("placementRejected") and not verdict.get("missing"):
                verdict.update(contour_fit.local_placement(state, verdict, _ctx()))
            if not verdict.get("placementUpdates"):
                raise Problem(422, tr("没有通过校验的摆放修正，已保留原位置。"), code="WORKFLOW_BAD_SELECTION")
        moves = verdict.get("placementUpdates") if form.get("applyPlacements") else {}
        if moves:
            _check_local_fit(state, verdict)
        had_moves = bool(moves)
        precheck = None
        if moves and (state.get("built") or {}):
            precheck = dry_run_rework(state, candidate_components=moves)
            if not precheck["ok"]:
                moves = {}
        raw_patch = form.get("palettePatch")
        if raw_patch is None and decision.get("sourceChannel") == "autopilot":
            raw_patch = verdict.get("palettePatch")
        if had_moves and not moves and not decision.get("selectedParts") and not rows and not raw_patch:
            raise Problem(422, tr("局部摆放校验失败，保留原位置。{why}", why=" / ".join(precheck["summary"])),
                          code="WORKFLOW_BAD_SELECTION", extra={"reworkPrecheck": precheck})
        exact_palette = "palettePatch" in form and not (combined or gates.in_words(decision) or decision.get("viewportSnips") or moves)
        if combined:
            chosen = list(form["shapeRepairs"])
        elif exact_palette:
            # The material panel sends component IDs, distinct from viewport placements.
            chosen = list(dict.fromkeys(decision.get("selectedParts") or []))
        elif moves and not decision.get("selectedParts"):
            chosen = []
        elif not decision.get("selectedParts") and ("palettePatch" in form or (raw_patch and not rows)):
            chosen = []
        else:
            chosen = rework_targets(state, decision, rows, notes=notes)

        module_plan_update: dict[str, Any] | None = None
        patched_keys: list[str] = []
        transfers = {}
        repaint = {}
        forks = {}
        if raw_patch or "palettePatch" in form:
            if not (state.get("modulePlan") or {}).get("palette"):
                raise Problem(422, tr("当前版本没有可修改的共享材质"), code="WORKFLOW_BAD_SELECTION")
            try:
                new_palette, changed_entries = solid_surfaces.apply_palette_patch(state["modulePlan"]["palette"], raw_patch)
            except ValueError as exc:
                raise Problem(422, str(exc), code="WORKFLOW_BAD_INPUT") from exc
            patched_keys = sorted(changed_entries)
            module_plan_update = {**state["modulePlan"], "palette": new_palette}
            bindings = inspection.bound_finishes(state)
            painted = [cid for cid, used in bindings.items() if used.intersection(changed_entries)]
            if exact_palette:
                # The button applies only the shown values. No model should
                # be asked to invent another change to the approved parts.
                actual = solid_surfaces.palette_changes(state["modulePlan"]["palette"], changed_entries)
                local = form.get("finishScope") == "local"
                if (not painted or set(actual) != set(patched_keys)
                        or not set(chosen) <= set(painted)
                        or (not local and chosen and set(chosen) != set(painted))
                        or set(patched_keys).difference(*(bindings[cid] for cid in (chosen if local else painted)))):
                    raise Problem(422, tr("所选材质与当前部件的表面不匹配，请重新选择"), code="WORKFLOW_BAD_SELECTION")
                if local:
                    forks, changed_entries = inspection.local_finishes(state, bindings, chosen, changed_entries)
                    module_plan_update["palette"] = {**state["modulePlan"]["palette"], **changed_entries}
                    patched_keys = sorted(changed_entries)
                    painted = chosen
                repaint = changed_entries
                # Keep unrelated modelling findings on the whole review, outside this finish-only assignment.
                rows = {cid: [issue for issue in issues if issue["from"] == "mat"] for cid, issues in rows.items()}
            elif not notes and not decision.get("viewportSnips") and (
                    combined or ("palettePatch" in form and decision.get("selectedParts"))
                    or (decision.get("sourceChannel") == "autopilot" and not gates.in_words(decision))):
                # Explicit selections limit the design changes. Propagating a shared finish cannot
                # authorize unrelated corrections on every component that also uses it.
                actual = solid_surfaces.palette_changes(state["modulePlan"]["palette"], changed_entries)
                transfers = {cid: sorted(bindings[cid].intersection(actual)) for cid in painted
                             if cid not in chosen and (cid not in rows or decision.get("selectedParts"))
                             and bindings[cid].intersection(actual)}
                if decision.get("sourceChannel") == "autopilot" and not combined:
                    # The local recheck reads the original material findings from the verdict.
                    # No design request is attached to the unchanged geometry.
                    transfers.update(_reviewed_finish_trials(state, verdict, rows, chosen, bindings, actual))
            chosen = list(dict.fromkeys([*chosen, *painted]))

        from . import visible_review

        orbit = _orbit_changes(state, notes)
        observations = ((verdict.get("evidence") or {}).get("local") or {}).get("members") or {}
        written = gates.in_words(decision)
        feedback = {c: "; ".join(filter(None, [*(i["what"] for i in rows.get(c, [])), written,
                                                visible_review.note(observations.get(c)) if rows.get(c) else None]))
                    for c in chosen if c not in transfers}
        # Only authored changes can supersede the original drawings in later
        # rounds. Findings and camera measurements describe the preceding mesh.
        instructions = dict.fromkeys(feedback, written) if written else {}
        for row in notes:
            cid = row["target"]
            mark = f"User's change for this part in the assembly view orbit_{row['frame']}.png: " + json.dumps(row["note"], ensure_ascii=False)
            feedback[cid] = "\n".join(filter(None, (feedback[cid], mark)))
            instructions[cid] = "\n".join(filter(None, (instructions.get(cid), mark)))
        # A review's material-only finding does not constrain what a person
        # subsequently requests on a particular view of that component.
        starts = {c: "mat" if (repaint or (rows.get(c) and all(i["from"] == "mat" for i in rows[c])) or (not rows.get(c) and patched_keys))
                  and c not in (verdict.get("missing") or []) and c not in orbit.get("pictures", {}) else "shape" for c in chosen}
        starts.update(dict.fromkeys(transfers, "mat"))
        patches = {}
        access = {}
        automatic = decision.get("sourceChannel") == "autopilot"
        # Selecting review items without writing a new request delegates
        # just those findings. It does not delegate the shared palette.
        selected_findings = (decision.get("selectedParts") and state.get("modulePlan")
                             and state.get("inputKind") in CONCEPT_INPUTS and not state.get("context"))
        if ((combined or automatic or selected_findings) and not notes and not decision.get("viewportSnips")
                and not gates.in_words(decision)):
            # A worker correcting an assembly finding does not own the
            # assembly palette. Shared edits go through the explicit patch
            # above. A material finding can still edit this member's copy.
            for cid in chosen:
                if (cid in transfers or cid in verdict.get("missing", []) or cid not in rows
                        or cid in orbit.get("pictures", {}) or repaint):
                    continue
                if scope := assembly_review.finish_access(rows[cid]):
                    access[cid] = scope
            proposals = verdict.get("shapePatches") if automatic else None
            for cid, proposal in (proposals or {}).items():
                if (starts.get(cid) == "shape" and cid in feedback and cid not in verdict.get("missing", [])
                        and cid in access and not state.get("finishLocks")
                        and all(not i.get("source") for i in rows[cid])):
                    patches[cid] = {**proposal, "request": feedback[cid]}
        if (not form and not gates.in_words(decision) and not decision.get("viewportSnips")
                and not patched_keys and not notes and not had_moves):
            from . import seam_repair

            for cid in chosen:
                if seam_repair.requested(state, verdict, cid):
                    starts[cid] = "uv"
                    patches.pop(cid, None)
                    access.pop(cid, None)
        round_no = int(state.get("reviewRound") or 0) + 1
        from . import view_placement

        return {**({"components": moves} if moves else {}),
                **({"modulePlan": module_plan_update} if module_plan_update is not None else {}),
                **({"finishLocks": {**(state.get("finishLocks") or {}), **changed_entries}}
                   if "palettePatch" in form and decision.get("sourceChannel") != "autopilot" else {}),
                **({} if decision.get("sourceChannel") == "autopilot" else {"personRound": round_no}),
                "rebuild": chosen, "buildFeedback": feedback, "buildFromByPart": starts, "circled": decision.get("viewportSnips") or [],
                "assemblyFindings": {cid: [i["what"] for i in rows[cid]] for cid in chosen if rows.get(cid) and cid not in transfers},
                "orbitReview": orbit, "repaint": repaint, "finishTransfers": transfers, "reviewRevisions": True,
                **({"finishBindings": forks} if forks else {}),
                "buildFrom": "shape" if any(s in ("shape", "uv") for s in starts.values()) else "mat",
                "reviewRound": round_no,
                "reworks": {**(state.get("reworks") or {}), **{
                    cid: part_views.spent(state, cid) + 1 if automatic else 0 for cid in chosen if cid not in transfers}},
                "history": [{"node": "highpoly", "decision": "revise" if chosen else ("reposition" if moves else "approve"),
                             "rebuild": chosen, "moved": sorted(moves or {}),
                             **({"localFit": verdict["localFit"]} if moves and verdict.get("localFit") else {}),
                             **({"repairFinishes": access} if access else {}),
                             **({"shapeRepairs": form["shapeRepairs"]} if combined else {}),
                             **({"requestedChanges": instructions} if not automatic else {}),
                             **({"shapePatches": patches} if patches else {}),
                             **view_placement.record(state, moves),
                             **({"palettePatched": patched_keys} if patched_keys else {}),
                             **({"finishOnly": chosen} if repaint else {}),
                             **({"finishSource": source} if repaint and (source := assembly_review.finish_source(state)) else {}),
                             **({"finishBindings": forks} if forks else {}),
                             **({"reworkPrecheck": precheck} if precheck is not None else {})}]}
    approval = {"node": "highpoly", "decision": "approve"}
    if ((state.get("masterOnly") or (state.get("assembly") or {}).get("reviewInputs"))
            and decision.get("action") == "approve"
            and decision.get("sourceChannel") in ("in_app", "desktop_os") and decision.get("interruptId")):
        # Keep a person's choice separate from every automated check. The archive verifies
        # these exact inputs again, including the images the person was shown.
        inputs = _review_inputs(state)
        if inputs != verdict.get("reviewInputs") or inputs != state["assembly"].get("reviewInputs"):
            raise _review_changed()
        approval.update(approvedInputs=inputs, interruptId=decision["interruptId"], channel=decision["sourceChannel"])
    if verdict.get("accept"):
        if not state.get("masterOnly") and (state.get("assembly") or {}).get("partViews"):
            # Game delivery also consumes the selected master. Guard the exact same inputs and
            # independent reviews before allowing the handoff, even on an unattended resume.
            evidence = _selection_evidence(state, (verdict.get("reviewInputs") or {}).get("modelSha256"))
            if not evidence["passed"]:
                unverified = [p["id"] for p in evidence["parts"] if p.get("passed") is False]
                refused = {**verdict, "accept": False, **({"unverifiedParts": unverified} if unverified else {})}
                return {"passed": False, "verdict": refused, "history": [approval]}
        _tell_small(state)
        return {"passed": True, "history": [approval]}
    ctx = _ctx()
    if state.get("masterOnly"):
        from .deliver_steps import say_unseen
        say_unseen(ctx, decision, "highpoly", tr("整机复核"))
    # A person accepts the model in front of them. Only the judge, out of reworks, goes back to the best one, and not to one
    # without a part that a person has accepted since.
    best = _best_assembly(state) if decision.get("sourceChannel") == "autopilot" else {}
    if any(part.get("accepted") and part["glbPath"] != ((best.get("built") or {}).get(cid) or {}).get("glbPath")
           for cid, part in (state.get("built") or {}).items() if part):
        best = {}
    if best.get("assembly") and "interfaces" in best and "built" in best:
        # Report defects of the actual model sent to archive. Findings
        # from discarded revisions remain in the execution history.
        verdict = best["verdict"]
    for issue in verdict.get("issues") or []:
        ctx.doubt({"componentId": issue["componentId"], "what": issue["what"], "tried": int(state.get("reviewRound") or 0),
                   "nodeId": "highpoly"})
    for cid in verdict.get("missing") or []:
        ctx.doubt({"componentId": cid, "what": tr("整机复核没有在渲染图里找到这一件"), "nodeId": "highpoly"})
    update: dict[str, Any] = {"passed": False, "history": [approval]}
    if best.get("assembly"):
        update.update(assembly=best["assembly"], verdict=best["verdict"], renders=best.get("renders") or {})
        if best.get("camera"):
            update["camera"] = best["camera"]
        if best.get("modulePlan"):
            update["modulePlan"] = best["modulePlan"]
        # The delivery material plan and interface evidence must describe the
        # very same model. Older checkpoints may not have captured these yet.
        if "built" in best and "interfaces" in best:
            obsolete = set(state.get("built") or {}) - set(best["built"])
            update["built"] = {**dict.fromkeys(obsolete), **best["built"]}
            update["interfaces"] = best["interfaces"]
            if best.get("components"):
                update["components"] = best["components"]
    _tell_small({**state, **update})
    return update


def _tell_small(state):
    """What did not send anything back is still said: minor differences and ranges that had to be narrowed."""
    rows = [(row["componentId"], row["what"]) for row in (state.get("verdict") or {}).get("suggestions") or [] if row.get("remains")]
    for cid, part in (state.get("built") or {}).items():
        part = part or {}
        rows += [(cid, row["what"]) for row in (part.get("viewReview") or {}).get("minor") or []]
        rows += [(cid, row["what"]) for row in (part.get("review") or {}).get("suggestions") or [] if row.get("remains")]
    told = [(cid, tr("轻微问题，没有为它返工：{what}", what=what)) for cid, what in dict.fromkeys(rows)]
    owners = (state.get("assembly") or {}).get("owners") or {}
    for joint in ((state.get("interfaces") or {}).get("joints") or {}).get("joints") or []:
        if "narrowedFrom" in joint:
            told.append((owners.get(joint["name"], joint["name"]), tr(
                "活动关节 {node} 原定范围 {wide} 会碰到别的部件，已收到不会碰撞的 {clear}",
                node=joint["name"], wide=joint["narrowedFrom"], clear=joint["range"])))
    for cid, what in told:
        _ctx().doubt({"componentId": cid, "what": what, "nodeId": "highpoly"})


def route_highpoly(state: dict[str, Any]) -> str | None:
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == "highpoly" and "decision" in entry:
            if entry["decision"] == "reposition":
                return "join"
            return "wait_parts" if entry["decision"] == "revise" else None
    return None
