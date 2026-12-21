"""Finishing stage of the 3D graph: `join`, `iface`, `render` and `highpoly`.

`join` and `iface` are the existing assembly and interface checks, wired to the graph state; `highpoly` asks a
reviewer that did not build the model to count every part in a render taken from the concept's camera.
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ... import component_assembly, component_parallel_assembly, quality_render, solid_surfaces
from ...i18n import tr
from ...store import MAX_GLB_BYTES, Problem
from .. import gates
from ..types import InterruptRequest, ResumeDecision
from . import agent_step, blockout

logger = logging.getLogger(__name__)

SCORE_GATE = 6.0
DEFAULT_MAX_REWORK = 2
FROM_VALUES = ("shape", "mat", "placement")
# Six inspection angles (azimuth, elevation) of the assembled model.
ANGLES = {
    "front": (0, 12), "right": (90, 12), "back": (180, 12), "left": (270, 12),
    "threeQuarter": (40, 30), "top": (0, 80),
}


def _ctx() -> Any:
    return gates.context()


def _max_rework() -> int:
    try:
        return int(_ctx().policy().get("maxRework", DEFAULT_MAX_REWORK))
    except RuntimeError:
        return DEFAULT_MAX_REWORK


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

    def transform(place):
        scale = np.array(place["sizeYUp"], dtype=float)
        if place.get("mirrorX"):
            scale[0] *= -1
        return component_assembly.placement_rotation(place) * scale

    offset = np.linalg.solve(transform(first), np.asarray(origin) - first["centerYUp"])
    return (np.asarray(pl["centerYUp"]) + transform(pl) @ offset).tolist()


def assembly_items(state: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Items for `assemble_components`, the placement -> component map and the components without a built model."""
    items, owners, missing = [], {}, []
    for cid, comp in _active(state).items():
        part = (state.get("built") or {}).get(cid) or {}
        path = part.get("glbPath")
        if part.get("failed") or not path or not Path(path).is_file() or not comp.get("placements"):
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


def save_stage(ctx, state, path, node, *, authoring=True):
    args = dict(name=f"{state.get('name') or 'model'}.glb", source="workflow",
                parent_id=(state.get("assembly") or {}).get("assetId"),
                operation={"type":"workflow", "node":node, "workflowIntermediate":True})
    if authoring and path.stat().st_size > MAX_GLB_BYTES:
        return ctx.store.import_path(path, **args, _authoring=True)
    return ctx.store.import_bytes(path.read_bytes(), **args)


def dry_run_rework(
    state: dict[str, Any],
    *,
    candidate_built: dict[str, Any] | None = None,
    candidate_components: dict[str, Any] | None = None,
    changed_ids: list[str] | set[str] | None = None,
    max_penetration_pct: float = 8.0,
    contact_tol_m: float | None = None,
) -> dict[str, Any]:
    """Pre-check reworked members or placement moves against unchanged siblings before full join + Cycles render.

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
        and not part.get("failed")
        and part.get("glbPath")
        and Path(part["glbPath"]).is_file()
    }
    changed &= available
    unchanged = available - changed
    if not changed or not unchanged:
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
                component_assembly.assemble_components(items, probe, authoring=True)
                scene_owners: list[str] = []
                scene = load_scene(probe, owners=scene_owners, authoring=True, geometry_only=True)[0]
                with mesh_clearance.inspection():
                    clearance = mesh_clearance.measure(scene, scene_owners, high_poly=True)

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
    ctx = _ctx()
    items, owners, missing = assembly_items(state)
    if not items:
        raise Problem(422, tr("没有一个零件建成，无法装配"), code="WORKFLOW_NOTHING_BUILT")
    for cid in missing:
        ctx.doubt({"componentId": cid, "what": tr("这一件没有做出来，整机里缺这一件"), "nodeId": "join"})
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
    internal = bool(state.get("modulePlan") and not missing and
                    all(state["built"][k].get("backend")=="procedural" for k in _active(state)))
    report = component_assembly.assemble_components(items, out, **({"authoring": True} if internal else {}))
    original = out
    out = apply_touch_ups(ctx, out, owners)
    from .. import applied_edits
    applied = applied_edits.write(original.parent, "applied_edits",
                                  [op for op in run_edits(ctx) if op.get("tool") != "joint"],
                                  base=original if original != out else None)
    triangles = sum(int(c.get("triangles") or 0) for c in report["components"])
    # The viewport review loads the model from the library. Ids come from the content hash, so a rerun after a crash
    # finds the same asset; a rework becomes the next version of the previous assembly.
    saved = save_stage(ctx,state,out,"join",authoring=internal)
    assembly = {"glbPath": str(out), "assetId": saved["id"], "owners": owners, "triangles": triangles,
                "missing": missing, "procedural": bool(state.get("modulePlan") and original == out and not missing),
                "local": internal, "appliedEdits": applied,
                **({"reworkPrecheck": rework_precheck} if rework_precheck is not None else {})}
    return {"assembly": assembly}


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


def _recollect(state, ctx):
    """Older checkpoints could consume failed dependencies and assemble a subset.

    Reattach only missing members from the exact same plan. This is a wait on
    the original worker checkpoints and cannot start a new worker job.
    """
    assembly = state["assembly"]
    missing = {cid for cid in assembly.get("missing") or []
               if ((state.get("built") or {}).get(cid) or {}).get("failed")}
    if not missing or not state.get("modulePlan") or not hasattr(ctx, "records"):
        return {}
    bindings, jobs = {}, []
    for child in reversed(ctx.records.children(ctx.run_id)):
        data = child.get("input") or {}
        if (child["graph"] != "module" or data.get("design") != state["modulePlan"]
                or data.get("conceptPath") != state.get("conceptPath") or data.get("camera") != state.get("camera")):
            continue
        selected = []
        for cid, row in data["members"].items():
            if cid not in missing or cid in bindings:
                continue
            old, current = row["component"], state["components"][cid]
            if all(old.get(k) == current.get(k) for k in old.keys() | current.keys()):
                selected.append(cid)
        if selected:
            jobs.append({"graph":"module", "key":child["child_key"], "required":True,
                         "existingRunId":child["run_id"]})
            bindings.update(dict.fromkeys(selected,child["run_id"]))
    if set(bindings) != missing:
        return {}
    results = {r["runId"]:r.get("output",{}).get("parts",{}) for r in gates.wait_children(jobs)}
    pieces = {}
    for cid, rid in bindings.items():
        part = results[rid].get(cid) or {}
        if not part.get("glbPath") or part.get("failed") or not Path(part["glbPath"]).is_file():
            raise Problem(422,tr("未找到恢复后的模块文件"))
        pieces[cid] = {**part,"failed":False,"error":None}
    rebuilt = join({**state, "built":{**state["built"],**pieces}})
    return {**rebuilt, "built":pieces}


def iface(state: dict[str, Any]) -> dict[str, Any]:
    from ... import mesh_clearance
    ctx = _ctx()
    recovered = _recollect(state, ctx)
    if recovered:
        state = {**state, **recovered, "built": {**state["built"], **recovered["built"]}}
    with mesh_clearance.inspection():
        update = {**recovered, **_check_interfaces(state)}
    update = _refine_camera(state, update, ctx)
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
    if not (state.get("modulePlan") and state.get("inputKind") == "concept" and state.get("conceptPath")
            and (state.get("blockout") or {}).get("layout") and assembly.get("procedural")
            and report.get("ok") and report.get("clearanceStatus") == "ready" and camera
            and _initial_alignment(state) and ctx.unattended() and not run_edits(ctx)):
        return update
    try:
        import cv2
        from . import mesh_camera, reference_fit

        try:
            ctx.check_cancelled()
            ref = reference_fit.Reference.load(Path(state["conceptPath"]), 512)
            geo = reference_fit.Triangles.load(Path(assembly["glbPath"]))
            if len(geo.triangles) > 2_000_000:
                return update
            result = mesh_camera.refine(geo, camera, ref, ctx.check_cancelled)
        except cv2.error as exc:
            raise ValueError("unreliable reference image") from exc
    except (ImportError, ValueError, ArithmeticError, OSError, Problem) as exc:
        logger.warning("Camera check kept the prior lens: %s", str(exc)[:240])
        ctx.log(f"iface: camera check kept prior lens ({str(exc)[:180]})")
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
            logger.warning("Original layout did not verify: %s", str(exc)[:240])
            ctx.log(f"iface: original layout did not verify ({str(exc)[:180]})")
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
    ctx = _ctx()
    assembly = state["assembly"]
    joint_ops = [op for op in run_edits(ctx) if op.get("tool") == "joint"]
    report = component_parallel_assembly.check_assembly_interfaces(
        Path(assembly["glbPath"]), interface_manifest(state, joint_ops), assembly.get("owners") or {},
        **({"authoring": True} if state.get("modulePlan") else {}))
    update: dict[str, Any] = {"interfaces": report}
    if (state.get("modulePlan") and assembly.get("procedural") and state.get("inputKind")=="concept"
            and not run_edits(ctx) and ctx.unattended()):
        if not report.get("ok") or (_initial_alignment(state) and (report.get("joints") or {}).get("motionMargins")):
            from . import placement_fit
            try:
                improved = placement_fit.resolve(state,report,ctx)
                if improved:
                    update = improved
                    report = improved["interfaces"]
                    if report.get("alignment"):
                        return improved
            except (ImportError, ValueError, ArithmeticError, OSError, Problem) as exc:
                logger.warning("Assembly fit did not verify: %s",str(exc)[:240])
                ctx.log(f"iface: assembly fit did not verify ({str(exc)[:180]})")
            if not report.get("ok") and report.get("bearingContacts"):
                current = {**state, **update, "components": {**state["components"], **update.get("components", {})}}
                try:
                    supports = placement_fit.resolve_supports(current, report, ctx)
                    if supports:
                        report = supports["interfaces"]
                        update = {**update, "interfaces": report,
                                  "components": {**update.get("components", {}), **supports["components"]},
                                  "history": [*update.get("history", []), *supports["history"]]}
                except (ImportError, ValueError, ArithmeticError, OSError, Problem) as exc:
                    logger.warning("Bearing support did not verify: %s",str(exc)[:240])
                    ctx.log(f"iface: bearing support did not verify ({str(exc)[:180]})")
        if not report.get("ok") and _initial_alignment(state) and state.get("targetLength"):
            from . import span_fit
            current = {**state, **update, "components": {**state["components"], **update.get("components", {})}}
            try:
                divided = span_fit.repair(current, report, ctx)
                if divided:
                    divided["history"] = [*update.get("history", []), *divided["history"]]
                    update = divided
                    report = update["interfaces"]
            except (ImportError, ValueError, ArithmeticError, OSError, Problem) as exc:
                logger.warning("Interrupted span did not verify: %s",str(exc)[:240])
                ctx.log(f"iface: interrupted span did not verify ({str(exc)[:180]})")
        if not report.get("ok") and _initial_alignment(state) and state.get("targetLength"):
            from . import root_fit
            current = {**state, **update, "components": {**state["components"], **update.get("components", {})}}
            try:
                adjusted = root_fit.repair(current, report, ctx)
                if adjusted:
                    adjusted["history"] = [*update.get("history", []), *adjusted["history"]]
                    update = adjusted
                    report = adjusted["interfaces"]
            except (ImportError, ValueError, ArithmeticError, OSError, Problem) as exc:
                logger.warning("Insert pose did not verify: %s", str(exc)[:240])
                ctx.log(f"iface: insert pose did not verify ({str(exc)[:180]})")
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
            except (ImportError, ValueError, ArithmeticError, OSError, Problem) as exc:
                # Only the unmodified, independently verified layout is eligible.
                logger.warning("Reference alignment did not verify: %s",str(exc)[:240])
                ctx.log(f"iface: reference alignment did not verify ({str(exc)[:180]})")
        if state.get("targetLength") and state.get("components") and not report.get("worldTransform"):
            from . import contour_fit
            current={**state,**update,"components":{**state["components"],**update.get("components",{})}}
            try:
                normalized=contour_fit.normalize_world(current,report,ctx)
                if normalized:
                    normalized["history"]=[*update.get("history",[]),*normalized["history"]]
                    update=normalized
                    report=normalized["interfaces"]
            except (ImportError, ValueError, ArithmeticError, OSError, Problem) as exc:
                logger.warning("Scale and grounding did not verify: %s",str(exc)[:240])
                ctx.log(f"iface: scale and grounding did not verify ({str(exc)[:180]})")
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


def render(state: dict[str, Any]) -> dict[str, Any]:
    ctx = _ctx()
    out = ctx.new_dir()
    from ... import finish_layers

    assembly=state["assembly"]
    updated={}
    profile = (state.get("modulePlan") or {}).get("surfaceProfile")
    if assembly.get("procedural") and not assembly.get("surfaceLayers") and profile:
        from .deliver_steps import _collect_declared_joints
        surface = out / "surface.glb"
        stats = finish_layers.write(Path(assembly["glbPath"]), surface, ctx.check_cancelled, authoring=True,
                                    joints=_collect_declared_joints(state), profile=profile)
        saved=save_stage(ctx,state,surface,"render")
        assembly={**assembly,"assetId":saved["id"],"glbPath":str(surface),"surfaceLayers":stats}
        updated["assembly"]=assembly
    if state.get("modulePlan"):
        from ...inspection_rays import Inspector
        inspector = Inspector(Path(assembly["glbPath"]), authoring=True)
        view = inspector.frame
    else:
        from functools import partial
        scene = quality_render.load_scene(Path(assembly["glbPath"]))[0]
        view = partial(quality_render.orbit_frame,scene,fit_budget=True)
    paths: dict[str, str] = {}
    for name, (az, el) in ANGLES.items():
        frame = view(az, el, size=512)
        path = out / f"{name}.png"
        _on_white(frame.rgba).save(path)
        paths[name] = str(path)
    cam = state.get("camera") or {}
    if cam.get("azimuthDeg") is not None:
        from ... import material_process
        from ...production import ProductionError

        direction = blockout.part_camera_direction(cam, {})
        path = out / "concept_camera.png"
        rendered = False
        if direction and state.get("conceptPath") and cam.get("target") is not None:
            try:
                opts = {"mode": "concept_preview", "conceptCameraDir": direction, "res": 640, "samples": 12,
                        "conceptProjection": blockout.concept_projection(cam), "studioPreview": bool(state.get("modulePlan"))}
                if opts["studioPreview"]:
                    from . import studio_light
                    try:
                        hint = studio_light.estimate(inspector, Path(state["conceptPath"]), cam)
                    except (OSError, ValueError, KeyError, ArithmeticError, TypeError) as exc:
                        logger.info("Using standard studio lighting: %s", str(exc)[:120])
                        ctx.log(f"render: using standard studio lighting ({str(exc)[:120]})")
                    else:
                        if hint:
                            opts["studioKey"] = hint
                material_process._run_local_blender_script(
                    "blender_light_check.py", [str(assembly["glbPath"]), str(out), json.dumps(opts)],
                    cwd=out, timeout=120)
            except (RuntimeError, OSError, ProductionError, subprocess.TimeoutExpired) as exc:
                logger.warning("Assembly lighting incomplete: %s", str(exc)[:240])
                paths["lightingWarning"] = f"Assembly lighting incomplete: {str(exc)[:240]}"
            # A late failure in the optional second view must not discard a
            # successful calibrated frame or label a diffuse fallback as lit.
            for name, output in (("concept", path), ("studio", out / "studio.png")):
                source = out / f"{name}_lit.png"
                if not source.is_file():
                    continue
                try:
                    with Image.open(source) as lit:
                        _on_white(np.asarray(lit.convert("RGBA"))).save(output)
                except OSError as exc:
                    msg = f"Unreadable {name} preview: {str(exc)[:240]}"
                    logger.warning("%s", msg)
                    ctx.log(f"render: {msg}")
                    paths["lightingWarning"] = (
                        f"{paths['lightingWarning']}; {msg}" if paths.get("lightingWarning") else msg
                    )
                    source.unlink(missing_ok=True)
                    continue
                if name == "concept":
                    rendered = True
                else:
                    paths["studioLight"] = str(output)
        if not rendered:
            elevation = cam.get("elevationDeg")
            frame = view(float(cam["azimuthDeg"]), float(elevation if elevation is not None else 30), size=512)
            _on_white(frame.rgba).save(path)
        paths["conceptCamera"] = str(path)
        if state.get("conceptPath") and Path(state["conceptPath"]).is_file():
            paths["compare"] = str(side_by_side(Path(state["conceptPath"]), path, out / "compare.png"))
    return {**updated, "renders": paths}


def side_by_side(left: Path, right: Path, target: Path, height: int = 640) -> Path:
    images = []
    for p in (left, right):
        im = Image.open(p).convert("RGB")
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
    return [{"id": cid, "label": c.get("label") or cid, "count": len(c.get("placements") or []) or 1,
             "material": c.get("material") or "", "details": list(c.get("details") or [])}
            for cid, c in _active(state).items()]


def _instruction(parts: list[dict[str, Any]], has_compare: bool) -> str:
    listing = "\n".join(f"- {p['id']} ({p['label']}): expected {p['count']} placed, material {p['material']!r}"
                        for p in parts)
    picture = ("compare.png shows the concept image (left) next to the assembled model rendered from the same "
               "angle (right). " if has_compare else "")
    return (
        "You review a finished 3D model against its concept image. You did not build it. concept.png is the "
        f"concept. {picture}The six static views are diffuse previews without lighting or emission. "
        "Never infer missing specular highlights or emission from those. Use them for geometry.\n"
        f"Parts that must be present:\n{listing}\n\n"
        "Count EVERY listed part. Keep notes brief. Report concrete discrepancies only, with the smallest "
        "local fix supported by the images. Then judge proportions, seams and appearance as a whole.\n"
        'Write JSON: {"parts": {"<part id>": {"seen": <count>, "note": "<short>"}, ...} (every id above),'
        ' "score": <0-10 for the shape quality>, "missing": ["<part id not found at all or too few>"], '
        '"issues": [{"componentId": "<id>", "what": "<what is wrong, concrete>", "from": "shape"|"mat"|"placement"}]}. '
        '"shape" = change specific geometry parameters, "mat" = colour or surface, "placement" = position, size or '
        "rotation in the assembly."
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
        try:
            score = float(data["score"])
        except (KeyError, TypeError, ValueError):
            raise ValueError('"score" must be a number from 0 to 10') from None
        if not 0 <= score <= 10:
            raise ValueError('"score" must be between 0 and 10')
        missing = [str(m) for m in data.get("missing") or []]
        bad = [m for m in missing if m not in known]
        if bad:
            raise ValueError('"missing" names unknown parts: ' + ", ".join(bad))
        issues = []
        for row in data.get("issues") or []:
            if not isinstance(row, dict) or str(row.get("componentId")) not in known or not row.get("what"):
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
        return {"score": score, "missing": missing, "issues": issues,
                "accept": score >= SCORE_GATE and not missing and not issues, "counts": counts}

    return check


def _checked_verdict(state: dict, raw: dict) -> dict:
    assembly, interfaces = state.get("assembly") or {}, state.get("interfaces") or {}
    missing = list(dict.fromkeys([*raw.get("missing", []), *assembly.get("missing", [])]))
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
    accepted = bool(raw.get("accept") and not missing and not issues and interfaces.get("ok") is not False)
    return {**raw, "accept": accepted, "missing": missing, "issues": issues}


def _placement_updates(state, verdict, changes):
    """Validate small instance corrections against the exact version the reviewer saw."""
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
        delta = np.subtract(new["centerYUp"], old["centerYUp"])
        ratio = np.divide(new["sizeYUp"], old["sizeYUp"])
        # Normalisation omits default angles. Explicit zeros must still undo a tilt.
        for key in rotation_keys:
            if key in row:
                new[key] = float(row[key])
        angle = max(abs(new.get(key,0) - old.get(key, 0)) for key in rotation_keys)
        if np.linalg.norm(delta) > .25 * max(old["sizeYUp"]) or np.any((ratio < .8) | (ratio > 1.2)) or angle > 20:
            raise ValueError("correction exceeds translation, scale or rotation limits")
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
    return updated


def _highpoly_schema(
    part_ids: list[str],
    *,
    collective: bool,
    allow_changes: bool,
    allow_palette_patch: bool,
) -> dict[str, Any]:
    part_entry_props: dict[str, Any] = {
        "seen": {"type": "integer", "minimum": 0},
        "note": {"type": "string"},
    }
    part_entry_req = ["seen"]
    if collective:
        part_entry_props["score"] = {"type": "number", "minimum": 0, "maximum": 10}
        part_entry_props["features"] = {"type": "string"}
    issue_props: dict[str, Any] = {
        "componentId": {"type": "string", "enum": list(part_ids)} if part_ids else {"type": "string"},
        "what": {"type": "string"},
        "from": {"type": "string", "enum": list(FROM_VALUES)},
    }
    if collective:
        issue_props["kind"] = {"type": "string", "enum": ["opening", "penetration", "motion", "texture", "other"]}
        issue_props["priority"] = {"type": "string", "enum": ["critical", "major", "minor"]}
    props: dict[str, Any] = {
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
    required = ["parts", "score", "missing", "issues"]
    if collective:
        props["grades"] = {
            "type": "object",
            "required": ["silhouette", "spatial", "geometry", "materials", "lighting"],
            "properties": {
                axis: {"type": "number", "minimum": 0, "maximum": 10}
                for axis in ("silhouette", "spatial", "geometry", "materials", "lighting")
            },
        }
        required.append("grades")
    if allow_changes:
        props["changes"] = {"type": "array", "items": {"type": "object"}}
    if allow_palette_patch:
        props["palettePatch"] = {"type": "object", "additionalProperties": True}
    return {"type": "object", "required": required, "properties": props}


def highpoly(state: dict[str, Any]) -> dict[str, Any]:
    renders = state.get("renders") or {}
    parts = part_list(state)
    files = {"concept.png": Path(state["conceptPath"])} if state.get("conceptPath") else {}
    for name, path in renders.items():
        files[f"{name}.png"] = Path(path)
    part_ids = [p["id"] for p in parts]
    check = make_check(part_ids)
    from . import assembly_review
    instruction = _instruction(parts, "compare" in renders)
    block = state.get("blockout") or {}
    focus = (block.get("layout") or {}).get("focus")
    if block.get("verifyGeometry") and focus:
        instruction += ("\nThe box projection was inconclusive for the following instances. Inspect their actual "
                        "silhouette, contact, negative spaces and visible area against the reference. Only report "
                        "defects you can still see on the assembled mesh. Occlusion is not a missing part. "
                        + json.dumps(focus))
    if renders.get("studioLight"):
        instruction += ("\nstudioLight.png shows the same camera under directional studio lights for bevels, "
                        "gloss, translucency and depth. Inspect both lit views. Distinguish lighting differences "
                        "from defects in actual geometry and surface finish.")
    collective=(state.get("modulePlan") or {}).get("reviewMode")==assembly_review.MODE
    if collective:
        lists,inspection=assembly_review.requested(state,files)
        instruction+=inspection
    has_palette = bool((state.get("modulePlan") or {}).get("palette"))
    if has_palette:
        instruction += (
            "\nWhen a material defect requires refining shared palette colour, roughness, metallic, surface layers, "
            "or optics (clearcoat/transmission/ior/volume), you may include an optional top-level \"palettePatch\" "
            "object mapping finish keys to updated parameters."
        )
    conflicts = {cid: [issue for issue in (part.get("review") or {}).get("corrections") or []
                       if state.get("modulePlan") or issue.get("from")=="placement"]
                 for cid, part in (state.get("built") or {}).items()}
    conflicts = {k: notes for k, notes in conflicts.items() if notes and k in _active(state)}
    if conflicts:
        instruction += ("\nReassess these local review findings in the assembled context. Include confirmed "
                        "defects in issues. Never request cosmetic rework on an unobservable surface. "
                        "If the assembly resolves a finding, explain why in that part's note. "
                        + json.dumps(conflicts,ensure_ascii=False))
    correct = bool(state.get("targetLength") and state.get("inputKind") == "concept"
                   and int(state.get("reviewRound") or 0) < _max_rework())
    if correct:
        instances = {cid: [{k: p[k] for k in ("id", "centerYUp", "sizeYUp", "rotationYDeg", "rotationXDeg",
                                             "rotationZDeg", "mirrorX") if k in p}
                           for p in c["placements"]] for cid, c in _active(state).items()}
        joints = (state.get("interfaces") or {}).get("joints") or {}
        collisions = [{"node": j["name"], "declared": j.get("declaredRange"), "clear": j.get("range"),
                       "obstacle": j["hits"][0].get("with")}
                      for j in joints.get("joints") or [] if j.get("verified") and j.get("hits")]
        if collisions:
            instruction += ("\nMeasured joint collisions. Check socket clearance and support geometry. "
                            "Do not shorten a requested motion to hide a collision. " + json.dumps(collisions))
        instruction += (
            "\nThese are the actual placements in metres, Y up, +Z front. Use them for counts. "
            "Do not call an occluded copy missing. When only placement is wrong, give a placement issue "
            "and optional top-level changes for that component. Keep attachments and spacing. No edits "
            "for missing types. Shape and placement issues may coexist. Only change fields supported by visible evidence. "
            'Example: "changes":[{"id":"instance_id","centerYUp":[0,1,0]}]. Absolute values, translation '
            "at most 25% of that instance's longest side, sizeYUp per axis within 20%, rotationYDeg/XDeg/ZDeg within "
            "20 degrees of current. If uncertain omit changes. " + json.dumps(instances, separators=(",", ":")))

    def validate(raw):
        if collective:
            assembly_review.repair_fields(raw,lists,validate)
        result = check(raw)
        if collective:
            result=assembly_review.validate(raw,result,lists)
        if has_palette and raw.get("palettePatch"):
            _, changed_entries = solid_surfaces.apply_palette_patch(
                state["modulePlan"]["palette"], raw["palettePatch"]
            )
            result["palettePatch"] = changed_entries
        if correct and raw.get("changes"):
            proposed = _placement_updates(state, result, raw["changes"])
            if not collective or assembly_review.safe_moves(state, proposed):
                result["placementUpdates"] = proposed
            else:
                result["placementRejected"] = "support_clearance"
        return result

    from . import material_source

    with material_source.during_review(state, _ctx() if collective else None):
        verdict = agent_step.ask_json(
            "highpoly", instruction + (
                "\nThe concept camera image is a neutral Cycles render. Use it to assess surface finish."
                if renders.get("conceptCamera") and Path(renders["conceptCamera"]).with_name("concept_lit.png").is_file()
                else "\nThe concept camera preview, if any, is also diffuse-only."), files=files,
            check=validate, cli=state.get("cli"), fresh_reviewer=True,
            output_schema=_highpoly_schema(
                part_ids,
                collective=collective,
                allow_changes=correct,
                allow_palette_patch=has_palette,
            ))
    verdict = _checked_verdict(state, verdict)
    round_no = int(state.get("reviewRound") or 0)
    result: dict[str, Any] = {"verdict": verdict}
    best = state.get("bestAssembly") or {}
    built=state.get("built") or {}
    if collective:
        result["built"]=assembly_review.apply(state,verdict)
        built={**built,**result["built"]}
        verdict["evidence"]=assembly_review.measured(state)
    candidate={
        "score": verdict["score"] - 10 * len(verdict["missing"]), "assembly": state["assembly"],
        "verdict": verdict, "renders": renders, "round": round_no, "camera":state.get("camera"),
        "interfaces":state.get("interfaces") or {},"components":_active(state),
        "built":{cid:{k:v for k,v in part.items() if k!="others"} for cid,part in built.items() if part},
        **({"modulePlan": state["modulePlan"]} if state.get("modulePlan") else {}),
    }
    if (best.get("score") is None or (assembly_review.rank(candidate)>assembly_review.rank(best)
            if collective else candidate["score"]>best["score"])):
        result["bestAssembly"]=candidate
    result["history"] = [{"node": "highpoly", "score": verdict["score"], "accept": verdict["accept"],
                          **({"measured":verdict["evidence"].get("score"),
                              "selected": "bestAssembly" in result} if collective else {})}]
    return result


def review_highpoly(state: dict[str, Any]) -> InterruptRequest:
    verdict = state.get("verdict") or {}
    renders = state.get("renders") or {}
    items = [{"id": name, "label": name, "imagePath": path, "status": "pending"} for name, path in renders.items()]
    return {
        "kind": "viewport_review", "title": tr("整机高模定版"),
        "summary": tr("复核评分 {score}，缺少 {n} 件", score=f"{verdict.get('score', 0):.1f}", n=len(verdict.get("missing") or [])),
        "items": items, "assetId": (state.get("assembly") or {}).get("assetId"),
        "options": [{"action": "approve", "label": tr("定版"), "style": "primary"},
                    {"action": "revise", "label": tr("返工选中的件"), "style": "secondary"},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"issues": verdict.get("issues") or [], "missing": verdict.get("missing") or [],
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


def rework_targets(state: dict[str, Any], decision: ResumeDecision, rows: dict[str, Any]) -> list[str]:
    """Part types to rebuild. A person selects placements in the viewport (node names such as tower_1); they are
    mapped to their part type. An empty choice must never fall through to "rebuild everything"."""
    components = state.get("components") or {}
    owners = (state.get("assembly") or {}).get("owners") or {}
    picked = decision.get("selectedParts") or []
    chosen = list(dict.fromkeys(owners.get(p, p) for p in picked if owners.get(p, p) in components))
    if picked and not chosen:
        raise Problem(422, tr("选中的部位不属于任何零件，请在视口里重新选择要返工的件"), code="WORKFLOW_BAD_SELECTION")
    chosen = chosen or [c for c in rows if c in components]
    if not chosen:
        raise Problem(422, tr("没有指出要返工哪一件，请在视口里选中要返工的件"), code="WORKFLOW_BAD_SELECTION")
    return chosen


def judge_highpoly(state: dict[str, Any]) -> ResumeDecision:
    verdict = _checked_verdict(state, state.get("verdict") or {})
    if verdict.get("accept"):
        return {"action": "approve"}
    rows = _to_rebuild(verdict)
    if state.get("modulePlan"):
        # A member repaired inside its module has already consumed one
        # attempt. Never recreate the child retry loop at the parent.
        limit=_max_rework()
        rows={cid:issues for cid,issues in rows.items()
              if int(((state.get("built") or {}).get(cid) or {}).get("attempts") or 0)<=limit}
        from . import assembly_review
        if state["modulePlan"].get("reviewMode")==assembly_review.MODE:
            rows=assembly_review.revision_scope(state,verdict,rows)
    moves = verdict.get("placementUpdates") or {}
    if (moves and state.get("modulePlan") and state["modulePlan"].get("reviewMode") == assembly_review.MODE
            and assembly_review.stalled(state) and (state.get("interfaces") or {}).get("ok")
            and not assembly_review._critical(verdict.get("issues") or [])):
        moves = {}
    if (rows or moves) and int(state.get("reviewRound") or 0) < _max_rework():
        return {"action": "revise", "selectedParts": sorted(rows),
                **({"formValues": {"applyPlacements": True}} if moves else {})}
    return {"action": "approve"}


def apply_highpoly(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    verdict = _checked_verdict(state, state.get("verdict") or {})
    rows = _to_rebuild(verdict)
    if decision.get("action") == "revise":
        moves = verdict.get("placementUpdates") if (decision.get("formValues") or {}).get("applyPlacements") else {}
        had_moves = bool(moves)
        precheck = None
        if moves and (state.get("built") or {}):
            precheck = dry_run_rework(state, candidate_components=moves)
            if not precheck["ok"]:
                moves = {}
        raw_patch = (decision.get("formValues") or {}).get("palettePatch") or verdict.get("palettePatch")
        if had_moves and not moves and not decision.get("selectedParts") and not rows and not raw_patch:
            return {
                "rebuild": [],
                "buildFeedback": {},
                "buildFromByPart": {},
                "reviewRound": int(state.get("reviewRound") or 0) + 1,
                "history": [{
                    "node": "highpoly",
                    "decision": "approve",
                    "rebuild": [],
                    "moved": [],
                    "reworkPrecheck": precheck,
                    "reworkBlocked": True,
                }],
            }
        if moves and not decision.get("selectedParts"):
            chosen = []
        elif raw_patch and not decision.get("selectedParts") and not rows:
            chosen = []
        else:
            chosen = rework_targets(state, decision, rows)

        module_plan_update: dict[str, Any] | None = None
        patched_keys: list[str] = []
        if raw_patch and (state.get("modulePlan") or {}).get("palette"):
            new_palette, changed_entries = solid_surfaces.apply_palette_patch(
                state["modulePlan"]["palette"], raw_patch
            )
            patched_keys = sorted(changed_entries)
            module_plan_update = {**state["modulePlan"], "palette": new_palette}
            # Ensure any member using a patched finish key is included in mat rework when not already selected.
            if patched_keys:
                key_set = set(patched_keys)
                for cid, comp in _active(state).items():
                    if cid in chosen:
                        continue
                    used_tokens = set(str(comp.get("material") or "").split())
                    if used_tokens & key_set:
                        chosen.append(cid)

        from . import visible_review

        observations = ((verdict.get("evidence") or {}).get("local") or {}).get("members") or {}
        feedback = {c: "; ".join(filter(None, [*(i["what"] for i in rows.get(c, [])), decision.get("note"),
                                                visible_review.note(observations.get(c)) if rows.get(c) else None]))
                    for c in chosen}
        starts = {c: "mat" if ((rows.get(c) and all(i["from"] == "mat" for i in rows[c])) or (not rows.get(c) and patched_keys))
                  and c not in (verdict.get("missing") or []) else "shape" for c in chosen}
        return {**({"components": moves} if moves else {}),
                **({"modulePlan": module_plan_update} if module_plan_update is not None else {}),
                "rebuild": chosen, "buildFeedback": feedback, "buildFromByPart": starts,
                "buildFrom": "shape" if "shape" in starts.values() else "mat",
                "reviewRound": int(state.get("reviewRound") or 0) + 1,
                "history": [{"node": "highpoly", "decision": "revise" if chosen else ("reposition" if moves else "approve"),
                             "rebuild": chosen, "moved": sorted(moves or {}),
                             **({"palettePatched": patched_keys} if patched_keys else {}),
                             **({"reworkPrecheck": precheck} if precheck is not None else {})}]}
    if verdict.get("accept"):
        return {"passed": True, "history": [{"node": "highpoly", "decision": "approve"}]}
    ctx = _ctx()
    best = state.get("bestAssembly") or {}
    if best.get("assembly") and "interfaces" in best and "built" in best:
        # Report defects of the actual model sent to archive. Findings
        # from discarded revisions remain in the execution history.
        verdict = best["verdict"]
    for issue in verdict.get("issues") or []:
        ctx.doubt({"componentId": issue["componentId"], "what": issue["what"], "tried": int(state.get("reviewRound") or 0),
                   "nodeId": "highpoly"})
    for cid in verdict.get("missing") or []:
        ctx.doubt({"componentId": cid, "what": tr("整机复核没有在渲染图里找到这一件"), "nodeId": "highpoly"})
    update: dict[str, Any] = {"passed": False, "history": [{"node": "highpoly", "decision": "approve"}]}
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
    return update


def route_highpoly(state: dict[str, Any]) -> str | None:
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == "highpoly" and "decision" in entry:
            if entry["decision"] == "reposition":
                return "join"
            return "wait_parts" if entry["decision"] == "revise" else None
    return None
