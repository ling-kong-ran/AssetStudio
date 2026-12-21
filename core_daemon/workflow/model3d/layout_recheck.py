"""Revisit the unadjusted layout when solid envelopes were a poor proxy for the mesh."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile

import numpy as np

from ... import component_assembly, component_parallel_assembly
from . import assemble, blockout, contour_fit, layout_fit, mesh_camera, placement_fit, plan, reference_fit as rf


def _parts(state, alternative):
    parts = assemble._active(state)
    if layout_fit.snapshot(parts) != alternative["expected"] or parts.keys() != alternative["original"].keys():
        return None
    # A fitted or user-authored bearing may no longer have the pivot that
    # the planner saw. Never move the child or its support during a rollback.
    bearings = {parent for key, part in parts.items() if part.get("joint")
                for parent in (key, part["joint"]["parent"])}
    result = {}
    for key, part in parts.items():
        old = alternative["original"][key]
        if key in bearings and old != alternative["expected"][key]:
            return None
        result[key] = {**part, "placements": deepcopy(old["placements"])}
    return result


def _pose(geo, current, old):
    """Trial in memory. The compiler maps each instance from its local bounding frame."""
    def poses(parts):
        return {p["id"]: p for c in parts.values() for p in c["placements"]}

    original, wanted = poses(current), poses(old)
    if original.keys() != wanted.keys() or set(geo.owners) != original.keys():
        raise ValueError("layout no longer corresponds to this mesh")
    points = np.empty_like(geo.triangles)
    for i, name in enumerate(geo.owners):
        a, b = original[name], wanted[name]
        if bool(a.get("mirrorX")) != bool(b.get("mirrorX")):
            raise ValueError("layout changed handedness")
        scale = np.divide(b["sizeYUp"], a["sizeYUp"])
        op = (component_assembly.placement_rotation(b) * scale) @ component_assembly.placement_rotation(a).T
        rows = geo.nodes == i
        points[rows] = (geo.triangles[rows] - a["centerYUp"]) @ op.T + b["centerYUp"]
    return rf.Triangles(points, geo.nodes, geo.owners, geo.slots, materials=geo.materials)


def _acceptable(before, original, geo, cam, ref):
    after = contour_fit._metrics(geo, cam, ref)
    if (after["clipped"] or after["iou"] < blockout.THRESHOLDS["IOU_PASS"]
            or not contour_fit._improved(before, after)):
        return None
    signals = mesh_camera._inside(ref, geo, cam, palette=mesh_camera._palette(geo))
    if any(x is not None and (y is None or y < x) for x, y in zip(original, signals, strict=True)):
        return None
    return after


def choose(geo, parts, cam, old, prior, ref, check):
    """Compare independently registered views without applying either edit."""
    before = contour_fit._metrics(geo, cam, ref)
    if before["silhouette"] >= 97 or not mesh_camera._compatible(prior, prior):
        return None
    if abs(cam["elevationDeg"] - prior["elevationDeg"]) > 16 or (
        blockout._angle_gap(cam["azimuthDeg"], prior["azimuthDeg"]) > 16
    ):
        return None
    check()
    trial = _pose(geo, parts, old)
    match = mesh_camera.refine(trial, prior, ref, check)
    pose = match[0] if match else prior
    original = mesh_camera._inside(ref, geo, cam, palette=mesh_camera._palette(geo))
    if not _acceptable(before, original, trial, pose, ref):
        return None
    return trial, pose, before, original


def recover(state, update, geo, ref, ctx):
    """Only publish after an independent rebuild, measured contacts and a second image test."""
    alternative = state["blockout"]["layout"].get("alternative")
    report = update["interfaces"]
    if (not alternative or state.get("reviewRound") or state.get("planFeedback")
            or report.get("corrections") or report.get("alignment") or not state.get("targetLength")
            or not report.get("joints") or not report.get("ok") or report.get("sendBacks")):
        return None
    old = _parts(state, alternative)
    camera = update.get("camera") or state.get("camera")
    if not old or not camera or camera.get("ambiguous") or alternative["camera"].get("ambiguous"):
        return None
    plan.check_parts(list(old.values()), state["targetLength"])
    current = {**assemble._active(state), **update.get("components", {})}
    winner = choose(geo, current, camera, old, alternative["camera"], ref, ctx.check_cancelled)
    if not winner:
        return None
    trial, pose, before, original = winner
    pose, scale = contour_fit._fit_world(old, pose, trial, state["targetLength"])
    plan.check_parts(list(old.values()), state["targetLength"])
    variant = {**state, "components": old, "camera": pose}
    items, owners, missing = assemble.assembly_items(variant)
    if missing or owners != state["assembly"]["owners"]:
        return None
    ctx.check_cancelled()
    folder = ctx.new_dir()
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        path = Path(scratch) / "original.glb"
        component_assembly.assemble_components(items, path, authoring=True)
        after = _acceptable(before, original, rf.Triangles.load(path), pose, ref)
        if not after:
            return None
        ctx.check_cancelled()
        checked = component_parallel_assembly.check_assembly_interfaces(
            path, assemble.interface_manifest(variant), owners, authoring=True
        )
        previous = report.get("worldTransform") or {"scale": 1., "origin": [0., 0., 0.]}
        xyz = trial.triangles.reshape(-1, 3)
        centre = contour_fit._world_origin(xyz.min(0), xyz.max(0))
        origin = (centre - np.asarray(previous["origin"])) * previous["scale"]
        if not placement_fit.verified_frame(report, checked, origin, scale / previous["scale"]):
            return None
        ctx.check_cancelled()
        dst = path.replace(folder / "verified.glb")
    saved = assemble.save_stage(ctx, state, dst, "iface")
    evidence = {"before": before, "after": after, "source": "original"}
    transform = {"origin": centre.tolist(), "scale": scale}
    return {
        **update, "components": old, "camera": {**pose, "meshIoU": after["iou"]},
        "assembly": {**state["assembly"], "assetId": saved["id"], "glbPath": str(dst)},
        "interfaces": {**checked, "layoutComparison": evidence, "worldTransform": transform},
        "history": [*update.get("history", []), {"node": "iface", "layoutComparison": evidence}],
    }
