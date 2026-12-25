"""Assembly run in its own isolated context, with deterministic interface checks and targeted send-back.

Obeys all binding launch constraints:
1. Assembly runs in its own scratch directory under `<data>/agent_scratch/asm_*` with its own
   `workdir=` MCP URL; before launch the daemon copies finished component GLBs, contracts,
   concept image, candidate assembly, renders, and `interface_report.json` into that directory.
2. Output (`assembly_result.json` / final GLB) is collected into `<data>/exports/component_parallel`
   and the asset store BEFORE the scratch directory is deleted, and the scratch directory is
   deleted BEFORE marking assembly `done`.
3. Every assembly run passes through `agent_cli.require_cli_allowed`, `build_mcp_command`, and
   `build_isolated_env`.
"""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import agent_cli, agent_files, joints, mesh_clearance
from .component_assembly import assemble_components
from .component_contacts import inspect_contacts
from .component_contracts import isolated_contract_payload, placement_box
from .component_parallel import (
    _STATE_LOCK,
    _register_run,
    _run_isolated_cli_process,
    parallel_export_root,
    run_components_parallel,
    save_parallel_state,
)
from .i18n import tr
from .quality_render import load_scene, orbit_frame
from .store import Problem, Store

DEFAULT_MAX_SEND_BACKS = 2
MAX_ALLOWED_PENETRATION_PCT = 15.0


# ---------------------------------------------------------------------------
# Placement expansion & deterministic interface checks
# ---------------------------------------------------------------------------

def _expand_assembly_items(
    manifest: dict[str, Any],
    state: dict[str, Any],
    placement_overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build `assemble_components()` item list from unique finished components and all their placements.

    Returns `(items, placement_id_to_component_id)`.
    """
    items: list[dict[str, Any]] = []
    owner_map: dict[str, str] = {}
    overrides = placement_overrides or {}
    for comp in manifest.get("components") or []:
        cid = str(comp["id"])
        row = (state.get("components") or {}).get(cid) or {}
        mpath = row.get("masterPath")
        if not mpath or not Path(str(mpath)).is_file():
            raise Problem(422, tr("组件 {cid} 缺少已完成的模型文件，无法装配", cid=cid))
        placements = list(comp.get("placements") or [])
        if not placements:
            b = comp.get("bounds") or {}
            placements = [{
                "id": cid,
                "centerYUp": b.get("centerYUp", [0.0, 0.5, 0.0]),
                "sizeYUp": b.get("sizeYUp", [1.0, 1.0, 1.0]),
                "pivotYUp": b.get("pivotYUp", b.get("centerYUp", [0.0, 0.5, 0.0])),
                "rotationYDeg": 0.0,
                "mirrorX": False,
            }]
        for pl in placements:
            pid = str(pl["id"])
            ov = overrides.get(pid) or {}
            items.append({
                "id": pid,
                "path": str(mpath),
                "centerYUp": list(ov.get("centerYUp") or pl["centerYUp"]),
                "sizeYUp": list(ov.get("sizeYUp") or pl["sizeYUp"]),
                "pivotYUp": list(ov.get("pivotYUp") or pl.get("pivotYUp") or ov.get("centerYUp") or pl["centerYUp"]),
                "mirrorX": bool(ov.get("mirrorX") if "mirrorX" in ov else pl.get("mirrorX", False)),
                "rotationYDeg": float(ov.get("rotationYDeg") if "rotationYDeg" in ov else pl.get("rotationYDeg", 0.0)),
            })
            owner_map[pid] = cid
    return items, owner_map


def check_assembly_interfaces(
    assembly_glb: Path,
    manifest: dict[str, Any],
    owner_map: dict[str, str],
    *, authoring=False,
) -> dict[str, Any]:
    """Check every contract interface on the assembled GLB: fit, gaps, intersections, and joint limits."""
    target_len = float(manifest.get("targetLengthM") or 2.0)
    default_tol = max(0.002, 0.003 * target_len)

    # 1. Convex-hull contact groups
    contacts = inspect_contacts(assembly_glb, default_tol)

    # 2. Exact mesh clearance (gaps + solid penetration / surface crossings)
    owners: list[str] = []
    scene = (load_scene(assembly_glb, owners=owners, authoring=True, geometry_only=True)
             if authoring else load_scene(assembly_glb, owners=owners))[0]
    physical=bool(manifest.get("physicalMounts"))
    triangles = sum(len(p.indices) for p,_ in scene) if authoring else 0
    seconds = min(42.,max(16.,triangles/33_000.))
    observed = {}
    clearance = (mesh_clearance.measure(scene,owners,seconds=seconds,high_poly=True,observed=observed) if physical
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
                    joint_report = joints.check(assembly_glb, declared)
        except Problem as exc:
            if exc.status != 422:  # nothing is known about the joints: the step fails, and going on repeats the check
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
            pairs = ([(a, nearest(a, right)) for a in left] if len(left) >= len(right) or owned
                     else [(nearest(b, left), b) for b in right])
            if has_joint:
                # Use the exact owner already checked by the motion solver.
                # Different copies of one prototype need not share a host.
                pairs = [(a, raw_joints.get(a, {}).get("parent") or b) for a,b in pairs]
            for best_nodes in pairs:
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
                may_embed = frozenset((cid, nb)) in embedded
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
        **({"clearanceGroups":clearance.get("groups",[]),"seats":seats(clearance,default_tol)} if physical else {}),
        "joints": joint_report,
    }


def _render_assembly_views(assembly_glb: Path, out_dir: Path) -> list[Path]:
    """Render compact oblique/front/back inspection views of the candidate assembly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    scene = load_scene(assembly_glb)[0]
    angles = {
        "iso": (42, 26),
        "front": (0, 8),
        "right": (90, 8),
        "back": (180, 18),
    }
    for name, (az, el) in angles.items():
        frame = orbit_frame(scene, az, el, size=512)
        p_col = out_dir / f"assembly_{name}.png"
        Image.fromarray(frame.rgba).save(p_col, compress_level=3)
        rendered.append(p_col)
    return rendered


# ---------------------------------------------------------------------------
# Isolated Assembly Agent Run
# ---------------------------------------------------------------------------

def _build_assembly_instruction(manifest: dict[str, Any], iface_report: dict[str, Any], attempt: int) -> str:
    return "\n".join([
        f"You are the isolated Assembly Reviewer for AssetStudio job `{manifest.get('jobId')}` (attempt {attempt}).",
        "Inspect the files in your working directory ONLY:",
        "- `assembly_contracts.json`: all component contracts, placements, and neighbour interfaces.",
        "- `concept.png`: the original whole concept image.",
        "- `interface_report.json`: deterministic gap, clearance/intersection, and joint motion measurements.",
        "- `renders/`: multi-view renders of `candidate_assembly.glb`.",
        "- `components/*.glb`: each finished unique component.",
        f"- Summary: {manifest.get('uniqueComponentCount')} unique components, {manifest.get('totalInstanceCount')} placed instances, deterministic interface checks ok={iface_report.get('ok')}.",
        "Review the assembled whole against `concept.png` and every interface in `interface_report.json`.",
        "Write `assembly_result.json` in your working directory:",
        '- If everything fits and matches the concept: `{"accept": true, "notes": "..."}` (optionally include `"placement_overrides": {"<placement_id>": {"centerYUp": [...], "rotationYDeg": ...}}` for tiny fit tweaks).',
        '- If any component fails an interface or silhouette requirement, send ONLY that component back with the measured mismatch: `{"accept": false, "send_back": [{"component_id": "<id>", "mismatch": "<measured gap/penetration/joint or visual defect>"}], "notes": "..."}`.',
    ])


def _parse_assembly_result(work_dir: Path, output_text: str) -> dict[str, Any]:
    res_p = work_dir / "assembly_result.json"
    if res_p.is_file():
        try:
            data = json.loads(res_p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Problem(422, tr("装配复核结果文件 assembly_result.json 无效：{err}", err=exc)) from exc
        if not isinstance(data, dict):
            raise Problem(422, tr("装配复核结果文件 assembly_result.json 格式无效"))
        return data
    reply_text, _logs, _err = agent_cli.extract_output_text(output_text)
    for blob in (reply_text, output_text):
        text = str(blob or "").strip()
        start = text.find("{")
        end = text.rfind("}")
        if 0 <= start < end:
            try:
                data = json.loads(text[start : end + 1])
                if isinstance(data, dict) and ("accept" in data or "send_back" in data):
                    return data
            except ValueError:
                continue
    raise Problem(422, tr("装配复核未返回有效的 assembly_result.json 决策结果"))


def _finalize_delivery(
    store: Store,
    *,
    job_id: str,
    manifest: dict[str, Any],
    state: dict[str, Any],
    assembly_glb: Path,
    joint_records: list[dict[str, Any]] | None,
    placement_overrides: dict[str, dict[str, Any]] | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Deliver the assembled model through `build_game_asset` so downstream format is identical to serial mode."""
    from .game_asset import build_game_asset

    cs_id = manifest.get("componentSetId")
    budget = int(manifest.get("overallTriangleBudget") or 8000)
    platform = str(manifest.get("platform") or "pc")
    category = str(manifest.get("category") or "").strip()
    if not category:
        raise Problem(422, tr("装配清单缺少资产类别 category"))
    eff_joints = joint_records if joint_records else None

    if cs_id and not placement_overrides:
        comp_assets = {
            str(cid): {"asset_id": str(row["assetId"])}
            for cid, row in (state.get("components") or {}).items()
            if row.get("assetId")
        }
        return build_game_asset(
            store,
            name=name or f"{job_id}_assembly",
            component_set_id=str(cs_id),
            component_assets=comp_assets,
            budget=budget,
            platform=platform,
            category=category,
            joints=eff_joints,
        )

    return build_game_asset(
        store,
        name=name or f"{job_id}_assembly",
        source_glb_path=str(assembly_glb),
        budget=budget,
        platform=platform,
        category=category,
        joints=eff_joints,
    )


def run_assembly_with_sendback(
    store: Store,
    *,
    job_id: str,
    job_dir: Path,
    manifest: dict[str, Any],
    state: dict[str, Any],
    cli_name: str,
    cli_exe: str,
    mcp_port: int | None = None,
    concept_image_path: Path | None = None,
    concurrency: int | None = None,
    component_timeout_s: float = 900.0,
    assembly_timeout_s: float = 600.0,
    max_send_backs: int = DEFAULT_MAX_SEND_BACKS,
    run_assembly_agent: bool = True,
    post_steps_fn: Callable[..., dict[str, Any]] | None = None,
    run_post_steps: bool = True,
    build_cmd_fn: Callable[..., tuple[list[str], dict[str, str], Path | None]] | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Assemble finished components in an isolated context, check interfaces, and send back mismatches."""
    agent_cli.require_cli_allowed(store, cli_name)
    cancel_event = _register_run(job_id)
    asm_export_dir = parallel_export_root(store, job_id) / "assembly"
    asm_export_dir.mkdir(parents=True, exist_ok=True)
    asm_started = round(time.time(), 3)

    placement_overrides: dict[str, dict[str, Any]] = {}
    send_back_history: list[dict[str, Any]] = list((state.get("assembly") or {}).get("sendBacks") or [])

    for round_idx in range(1, max(0, int(max_send_backs)) + 2):
        if cancel_event.is_set():
            with _STATE_LOCK:
                state["assembly"]["state"] = "cancelled"
                state["stage"] = "cancelled"
                save_parallel_state(job_dir, state)
            return state

        with _STATE_LOCK:
            state["stage"] = "assembling"
            state["assembly"].update(
                state="retrying" if round_idx > 1 else "running",
                attempts=round_idx,
                startedAt=state["assembly"].get("startedAt") or asm_started,
                error=None,
            )
            save_parallel_state(job_dir, state)

        # 1. Place all unique components across all placements into candidate_assembly.glb
        items, owner_map = _expand_assembly_items(manifest, state, placement_overrides)
        candidate_glb = asm_export_dir / f"candidate_r{round_idx}.glb"
        assemble_components(items, candidate_glb)

        # 2. Deterministic interface checks (fit, gaps, clearance/intersections, joint motion limits)
        with _STATE_LOCK:
            state["assembly"]["state"] = "checking"
            save_parallel_state(job_dir, state)
        iface_report = check_assembly_interfaces(candidate_glb, manifest, owner_map)
        (asm_export_dir / f"interface_report_r{round_idx}.json").write_text(
            json.dumps(iface_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        renders = _render_assembly_views(candidate_glb, asm_export_dir / f"renders_r{round_idx}")

        with _STATE_LOCK:
            state["assembly"]["interfaceChecks"] = iface_report["interfaceChecks"]
            save_parallel_state(job_dir, state)

        # 3. Assembly agent review in its own isolated scratch directory (Binding Constraints #1-#3)
        agent_decision: dict[str, Any] = {"accept": iface_report["ok"], "send_back": []}
        if run_assembly_agent:
            work_dir = agent_files.make_scratch_dir(store, f"asm_{job_id}_r{round_idx}_")
            try:
                contracts_clean = {
                    **{k: v for k, v in manifest.items() if k != "components"},
                    "components": [isolated_contract_payload(c) for c in (manifest.get("components") or [])],
                }
                (work_dir / "assembly_contracts.json").write_text(
                    json.dumps(contracts_clean, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                (work_dir / "interface_report.json").write_text(
                    json.dumps(iface_report, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                shutil.copy2(candidate_glb, work_dir / "candidate_assembly.glb")
                if concept_image_path and Path(concept_image_path).is_file():
                    shutil.copy2(Path(concept_image_path), work_dir / "concept.png")
                comp_dir = work_dir / "components"
                comp_dir.mkdir(parents=True, exist_ok=True)
                for cid, row in (state.get("components") or {}).items():
                    mp = row.get("masterPath")
                    if mp and Path(str(mp)).is_file():
                        shutil.copy2(Path(str(mp)), comp_dir / f"{cid}.glb")
                if renders:
                    rdir = work_dir / "renders"
                    rdir.mkdir(parents=True, exist_ok=True)
                    for rp in renders:
                        shutil.copy2(rp, rdir / rp.name)

                instruction = _build_assembly_instruction(manifest, iface_report, round_idx)
                log_path = asm_export_dir / f"assembly_r{round_idx}.log"
                failure, output_text, timed_out = _run_isolated_cli_process(
                    store,
                    job_id=job_id,
                    proc_key=f"asm:r{round_idx}",
                    work_dir=work_dir,
                    instruction=instruction,
                    cli_name=cli_name,
                    cli_exe=cli_exe,
                    mcp_port=mcp_port,
                    timeout_s=assembly_timeout_s,
                    cancel_event=cancel_event,
                    log_path=log_path,
                    build_cmd_fn=build_cmd_fn,
                )
                if cancel_event.is_set():
                    with _STATE_LOCK:
                        state["assembly"]["state"] = "cancelled"
                        state["stage"] = "cancelled"
                        save_parallel_state(job_dir, state)
                    return state
                if timed_out:
                    raise Problem(504, tr("装配复核超时（超过 {sec} 秒）", sec=int(round(assembly_timeout_s))))
                if failure:
                    raise Problem(502, failure)
                # Read result BEFORE deleting scratch directory (Binding Constraint #2)
                agent_decision = _parse_assembly_result(work_dir, output_text)
                (asm_export_dir / f"assembly_result_r{round_idx}.json").write_text(
                    json.dumps(agent_decision, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            finally:
                # Delete scratch directory BEFORE marking done or proceeding (Binding Constraint #2)
                agent_files.remove_work_dir(work_dir)

        # Apply any placement overrides suggested by assembly agent and re-verify
        if isinstance(agent_decision.get("placement_overrides"), dict) and agent_decision["placement_overrides"]:
            placement_overrides.update(agent_decision["placement_overrides"])
            items, owner_map = _expand_assembly_items(manifest, state, placement_overrides)
            assemble_components(items, candidate_glb)
            iface_report = check_assembly_interfaces(candidate_glb, manifest, owner_map)

        # Collect send-backs from assembly agent AND deterministic interface failures
        requested_sendbacks: dict[str, list[str]] = {}
        for sb in agent_decision.get("send_back") or []:
            if not isinstance(sb, dict):
                continue
            cid = str(sb.get("component_id") or "").strip()
            msg = str(sb.get("mismatch") or sb.get("reason") or "").strip()
            if cid and cid in (state.get("components") or {}):
                requested_sendbacks.setdefault(cid, []).append(msg or tr("装配复核要求返工该组件"))

        if not iface_report["ok"]:
            for sb in iface_report.get("sendBacks") or []:
                cid = str(sb.get("componentId") or "").strip()
                msg = str(sb.get("mismatch") or "").strip()
                if cid and cid in (state.get("components") or {}):
                    requested_sendbacks.setdefault(cid, []).append(msg)

        accepted = bool(iface_report.get("ok")) and agent_decision.get("accept", True) is not False and not requested_sendbacks
        if accepted:
            final_glb = asm_export_dir / "final_assembly.glb"
            shutil.copy2(candidate_glb, final_glb)
            joint_recs = (iface_report.get("joints") or {}).get("joints") or None
            delivery = _finalize_delivery(
                store,
                job_id=job_id,
                manifest=manifest,
                state=state,
                assembly_glb=final_glb,
                joint_records=joint_recs,
                placement_overrides=placement_overrides,
                name=name,
            )
            finished_at = round(time.time(), 3)
            with _STATE_LOCK:
                state["assembly"].update(
                    state="done",
                    assetId=(delivery.get("asset") or {}).get("id"),
                    reportPath=delivery.get("reportPath"),
                    delivery={
                        "assetId": (delivery.get("asset") or {}).get("id"),
                        "path": delivery.get("path"),
                        "reportPath": delivery.get("reportPath"),
                        "bundlePath": delivery.get("bundlePath"),
                        "engineBundlePath": delivery.get("engineBundlePath"),
                    },
                    interfaceChecks=iface_report["interfaceChecks"],
                    sendBacks=send_back_history,
                    error=None,
                    finishedAt=finished_at,
                    elapsedSec=round(finished_at - asm_started, 2),
                )
                state["stage"] = "completed"
                state["finishedAt"] = finished_at
                state["error"] = None
                save_parallel_state(job_dir, state)
            return state

        # Need send-back to offending component(s) ONLY
        if not requested_sendbacks:
            joint_warns = [str(w).strip() for w in ((iface_report.get("joints") or {}).get("warnings") or []) if str(w).strip()]
            err = (
                str(agent_decision.get("notes") or "").strip()
                or ("; ".join(joint_warns) if joint_warns else "")
                or tr("装配复核未通过且未指定返工组件")
            )
            finished_at = round(time.time(), 3)
            with _STATE_LOCK:
                state["assembly"].update(
                    state="failed",
                    sendBacks=send_back_history,
                    error=err,
                    finishedAt=finished_at,
                    elapsedSec=round(finished_at - asm_started, 2),
                )
                state["stage"] = "failed"
                state["error"] = err
                state["finishedAt"] = finished_at
                save_parallel_state(job_dir, state)
            return state

        if round_idx > max_send_backs:
            reasons = [f"{cid}: {'; '.join(msgs)}" for cid, msgs in requested_sendbacks.items()]
            err = tr("装配接口在 {n} 轮返工后仍未贴合：{reasons}", n=max_send_backs, reasons=" | ".join(reasons))
            finished_at = round(time.time(), 3)
            with _STATE_LOCK:
                state["assembly"].update(
                    state="failed",
                    sendBacks=send_back_history,
                    error=err,
                    finishedAt=finished_at,
                    elapsedSec=round(finished_at - asm_started, 2),
                )
                state["stage"] = "failed"
                state["error"] = err
                state["finishedAt"] = finished_at
                save_parallel_state(job_dir, state)
            return state

        feedback_map = {cid: "\n".join(msgs) for cid, msgs in requested_sendbacks.items()}
        for cid, fb in feedback_map.items():
            send_back_history.append({
                "round": round_idx,
                "componentId": cid,
                "mismatch": fb,
                "ts": round(time.time(), 3),
            })
        with _STATE_LOCK:
            state["stage"] = "building"
            state["assembly"]["sendBacks"] = send_back_history
            for cid, fb in feedback_map.items():
                state["components"][cid]["state"] = "retrying"
                state["components"][cid]["feedback"] = fb
            save_parallel_state(job_dir, state)

        # Send back ONLY the offending component(s) to their own isolated contexts; keep all others untouched!
        run_components_parallel(
            store,
            job_id=job_id,
            job_dir=job_dir,
            manifest=manifest,
            state=state,
            cli_name=cli_name,
            cli_exe=cli_exe,
            mcp_port=mcp_port,
            concurrency=concurrency,
            component_timeout_s=component_timeout_s,
            only_components=list(feedback_map.keys()),
            feedback_by_component=feedback_map,
            post_steps_fn=post_steps_fn,
            run_post_steps=run_post_steps,
            build_cmd_fn=build_cmd_fn,
        )
        if state.get("stage") in ("cancelled", "failed"):
            return state

    return state


# ---------------------------------------------------------------------------
# End-to-end parallel pipeline entrypoint (plan -> parallel components -> assembly)
# ---------------------------------------------------------------------------

def execute_component_parallel_pipeline(
    store: Store,
    *,
    job_id: str,
    job_dir: Path,
    manifest: dict[str, Any],
    decision: dict[str, Any],
    cli_name: str,
    cli_exe: str,
    mcp_port: int | None = None,
    concept_image_path: Path | None = None,
    concurrency: int | None = None,
    component_timeout_s: float = 900.0,
    assembly_timeout_s: float = 600.0,
    max_attempts: int = 3,
    max_send_backs: int = DEFAULT_MAX_SEND_BACKS,
    resume: bool = False,
    run_assembly_agent: bool = True,
    post_steps_fn: Callable[..., dict[str, Any]] | None = None,
    run_post_steps: bool = True,
    build_cmd_fn: Callable[..., tuple[list[str], dict[str, str], Path | None]] | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Run (or resume) the full parallel component build + isolated assembly pipeline."""
    from .component_contracts import write_component_contracts
    from .component_parallel import init_parallel_state, load_parallel_state

    write_component_contracts(job_dir, manifest, decision=decision)
    existing = load_parallel_state(job_dir) if resume else None
    if existing is not None:
        state = existing
    else:
        state = init_parallel_state(
            job_dir,
            manifest,
            decision=decision,
            concurrency=concurrency or int((decision.get("thresholds") or {}).get("defaultConcurrency") or 3),
            max_attempts=max_attempts,
        )

    run_components_parallel(
        store,
        job_id=job_id,
        job_dir=job_dir,
        manifest=manifest,
        state=state,
        cli_name=cli_name,
        cli_exe=cli_exe,
        mcp_port=mcp_port,
        concurrency=concurrency,
        component_timeout_s=component_timeout_s,
        resume=resume,
        post_steps_fn=post_steps_fn,
        run_post_steps=run_post_steps,
        build_cmd_fn=build_cmd_fn,
    )
    if state.get("stage") in ("cancelled", "failed"):
        return state

    return run_assembly_with_sendback(
        store,
        job_id=job_id,
        job_dir=job_dir,
        manifest=manifest,
        state=state,
        cli_name=cli_name,
        cli_exe=cli_exe,
        mcp_port=mcp_port,
        concept_image_path=concept_image_path,
        concurrency=concurrency,
        component_timeout_s=component_timeout_s,
        assembly_timeout_s=assembly_timeout_s,
        max_send_backs=max_send_backs,
        run_assembly_agent=run_assembly_agent,
        post_steps_fn=post_steps_fn,
        run_post_steps=run_post_steps,
        build_cmd_fn=build_cmd_fn,
        name=name,
    )

