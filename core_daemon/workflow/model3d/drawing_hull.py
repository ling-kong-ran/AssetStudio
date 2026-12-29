"""Resolve box outline ambiguity using the checked drawings, without carving from the assembly reference.

The three orthographic panels define a local visual hull. The fourth panel is for the independent visual review.
Hold the measured foreground fixed, including its holes. Fit the lens before testing any local translation.
Only accept a move if the assembly improves and the original drawings and contact constraints still hold.
This measurement cannot authorize an unverified drawing or override a structural error.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ... import component_sheets, fidelity, voxel_carving
from ...component_assembly import placement_rotation
from ...i18n import tr
from ...store import Problem, file_digest
from .. import procs
from . import blockout as bo, layout_fit, outline_review, reference_fit, sheets


def signature(camera, placements):
    return hashlib.sha256(json.dumps([camera, placements], sort_keys=True, allow_nan=False).encode()).hexdigest()


def required(state, result, mask, placements, camera):
    """Only a valid camera and layout may proceed to the drawing check. A blocked joint still goes back to planning."""
    if (state.get("inputKind") not in (*bo.CONCEPT_INPUTS, "sheet") or result.get("structural")
            or not state.get("order") or not state.get("targetLength")):
        return False
    layout = result.get("layout") or {}
    if set(layout.get("blockers") or ()) - {layout_fit._OUTLINE_FAILURE, layout_fit._VOID_FAILURE}:
        return False
    obs = layout_fit.Observation(mask)
    metrics = layout.get("after") or {}
    if "worstOpening" not in metrics:
        metrics = obs.measure(camera, placements)[0]
    outline = camera["iou"] < bo.THRESHOLDS["IOU_PASS"]
    if not outline and not layout_fit.gap_blocked(obs, metrics):
        return False
    parts = {cid: state["components"][cid] for cid in state["order"]}
    other = set(layout_fit._blockers(parts, state["targetLength"], camera, metrics, obs))
    return not (other - {layout_fit._OUTLINE_FAILURE, layout_fit._VOID_FAILURE})


def surface(views, *, guide=False):
    """Unit bounds in local XYZ. The oblique panel is never used to infer the geometry."""
    masks = {key: views[key][1] for key in fidelity.ORTHO_VIEWS}
    # Same top-front transform as fidelity.reference_ceiling(top_front="down").
    masks["top"] = np.rot90(masks["top"], -1)
    align = fidelity.hull_alignment(masks, grid=bo.MAX_SIDE, search=False)
    if not align:
        raise ValueError(tr("缺少可定位的正交轮廓"))
    top, side, front = align["masks"]
    cells = top[:, :, None] & side[:, None, :] & front[None, :, :]
    if guide:
        # The guide can illustrate curved sections when the three measured outlines support them.
        # The blocker always uses the full conservative hull above.
        for axis in range(3):
            section = np.moveaxis(cells, axis, 2)
            samples = {k: section.any(axis=i) for i, k in enumerate(("right", "front", "top"))}
            cells = np.moveaxis(voxel_carving._round_sections(section, samples), 2, axis)
    # The registered grid's axes are back, right, up. A modelling placement is right, up, front.
    xyz = np.pad(cells[::-1].transpose(1, 2, 0), 1)
    positions, quads = voxel_carving._extract_surface_nets_quads(
        np.where(xyz, np.float32(-1), np.float32(1)), (0., 0., 0.), (1., 1., 1.))
    if not len(quads) or np.any(np.ptp(positions, axis=0) <= 0):
        raise ValueError(tr("三个正交视图没有共同的立体外形"))
    # The assembly stage fits the local bounds into the declared dimensions before applying the rotation.
    vertices = (positions - positions.min(axis=0)) / np.ptp(positions, axis=0) - .5
    return vertices, quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def _prototype(path: Path, *, support=False):
    vertices, faces = surface(component_sheets.fixed_views(path))
    triangles = vertices[faces]
    labels = np.zeros(len(triangles), np.int32)
    geo = reference_fit.Triangles(triangles, labels, {}, labels)
    return reference_fit.Projection(geo, [bo._BOX]), geo.support(0) if support else None


def _transform(place):
    scale = np.asarray(place["sizeYUp"], float).copy()
    if place.get("mirrorX"):
        scale[0] *= -1
    return np.column_stack((placement_rotation(place) * scale, place["centerYUp"]))


def _reviewed(state, cid, source):
    sheet = (state.get("sheets") or {}).get(cid) or {}
    if not sheets.accepted(sheet, state["components"][cid], source):
        raise Problem(422, tr("部件 {id} 的四视图未完成复核，请重做四视图", id=cid), code="WORKFLOW_SHEET_UNVERIFIED")
    sheets._verify_file(sheet, cid)
    return sheet


def _imprint(ctx, surface, model, transforms, target, pose, size, rays):
    for transform in transforms:
        ctx.check_cancelled()
        sample = model.sample(0, transform, target, pose, size, rays)
        if sample is not None:
            pixels, _, hit = sample
            surface[pixels[hit["primID"] >= 0]] = True


@procs.span("render")
def project(ctx, state, camera, size):
    """A single prototype tree per distinct mesh. Copies consume only a transform and a ray window."""
    target, pose = np.asarray(camera["target"]), reference_fit.camera_values(camera)
    rays = reference_fit._rays(target, pose, size)
    surface = np.zeros(size[0] * size[1], bool)
    digests = {}
    source = sheets._source(state)
    for cid in state["order"]:
        ctx.check_cancelled()
        comp = state["components"][cid]
        sheet = _reviewed(state, cid, source)
        try:
            model, _ = _prototype(Path(sheet["path"]))
            _imprint(ctx, surface, model, map(_transform, comp["placements"]), target, pose, size, rays)
            del model
        except (OSError, ValueError, IndexError, TypeError, KeyError, RuntimeError, ArithmeticError, cv2.error) as exc:
            raise Problem(422, tr("部件 {id} 的四视图无法还原轮廓。{why}", id=cid, why=str(exc)),
                          code="WORKFLOW_HULL_UNAVAILABLE") from exc
        sheets._verify_file(sheet, cid)
        digests[cid] = sheet["sha256"]
    return surface.reshape(size[1], size[0]), digests


def _original(state, camera, previous):
    try:
        record = previous["foreground"]
        mask = Path(record["path"])
        if (previous["pendingOutline"] != signature(camera, bo.placements_of(state))
                or record.get("measurement") != state.get("measurement")
                or record["conceptSha256"] != sheets._source(state) or record["sha256"] != file_digest(mask)):
            raise ValueError("projection")
        with Image.open(mask) as im:
            return np.asarray(im.convert("L")) > 127
    except (KeyError, OSError, ValueError, TypeError) as exc:
        raise Problem(422, tr("粗模的镜头、摆放或前景已变化，请重新测量"), code="WORKFLOW_LAYOUT_MISMATCH") from exc


def _gap_failures(obs, actual):
    projected = cv2.resize(actual.astype(np.uint8), tuple(obs.size), interpolation=cv2.INTER_NEAREST).astype(bool)
    coverage = obs.coverage(projected)
    gaps = layout_fit.openings(obs, surface=projected)
    return gaps, coverage, layout_fit.gap_blocked(obs, coverage)


@procs.span("render")
def _fit_camera(ctx, state, mask, camera):
    """Use intersections with the actual orthographic hulls to disambiguate opposing box views.

    Compare an extent registration with independent principal point and zoom
    refinement. A protrusion on an estimated hull need not determine the zoom
    of every other part. Both use the same exterior and interior edge objective.
    """
    from scipy import optimize

    places = bo.placements_of(state)
    scene = bo._Scene(places)
    target = np.asarray(camera["target"], float)
    width = camera["image"]["aspect"][0]
    ref = reference_fit.Silhouette(mask, width)
    ys, xs = np.nonzero(mask)
    center = np.asarray([xs.min() + xs.max() + 1, ys.min() + ys.max() + 1]) / (2 * mask.shape[1])
    extent = np.array([np.ptp(xs) + 1, np.ptp(ys) + 1]) / mask.shape[1]
    source = sheets._source(state)
    models, supports = [], []
    for cid in state["order"]:
        ctx.check_cancelled()
        sheet = _reviewed(state, cid, source)
        model, support = _prototype(Path(sheet["path"]), support=True)
        transforms = list(map(_transform, state["components"][cid]["placements"]))
        supports.extend(support @ t[:, :3].T + t[:, 3] for t in transforms)
        models.append((model, transforms))
        sheets._verify_file(sheet, cid)
    points = np.vstack(supports)

    def pose_at(angles):
        az, el, inverse = angles
        pose = np.array([az, el, inverse / scene.radius, 1., 0., 0.])
        proj = reference_fit.project(points, target, pose, ref.aspect)
        ratio = np.sqrt(np.prod(extent / np.ptp(proj, axis=0)))
        pose[2] /= ratio
        pose[3] *= ratio
        pose[4:] = (center - (proj.max(0) + proj.min(0)) * .5 * ratio) / [1., ref.aspect]
        return pose

    def loss(pose):
        rays = reference_fit._rays(target, pose, ref.size)
        trial = np.zeros(ref.size[0] * ref.size[1], bool)
        for model, transforms in models:
            _imprint(ctx, trial, model, transforms, target, pose, ref.size, rays)
        if not trial.any():
            return np.inf
        return ref.match(trial.reshape(ref.size[::-1]).astype(np.int8) - 1)[0]

    def cost(angles):
        return loss(pose_at(angles))

    def lens(x):
        values = x.copy()
        values[2] /= scene.radius
        return values

    results = []
    for option in camera.get("candidates") or (camera,):
        start = np.array([option["azimuthDeg"], option["elevationDeg"], scene.radius / option["distance"]])
        simplex = np.vstack([start, start + np.diag([8., -6., .25])])
        fit = optimize.minimize(cost, start, method="Nelder-Mead",
                                bounds=((None, None), (-90., 90.), (1 / bo.RHO_RANGE[1], 1 / bo.RHO_RANGE[0])),
                                options={"initial_simplex": simplex, "xatol": .05, "fatol": 1e-5})
        if np.isfinite(fit.fun):
            results.append((float(fit.fun / width), reference_fit.as_camera(option, pose_at(fit.x))))
    if not camera.get("ambiguous") and len(places) > 1:
        # The original camera already fixes a viewing direction. Refine the
        # six parameters together, without changing an instance or its scale.
        origin = reference_fit.camera_values(camera)
        origin[2] *= scene.radius
        simplex = np.vstack([origin, origin + np.diag([5., -4., .08, .045 * origin[3], .015, .025])])
        fit = optimize.minimize(lambda x: loss(lens(x)), origin, method="Nelder-Mead",
                                bounds=((None, None), (-90., 90.), (1 / bo.RHO_RANGE[1], 1 / bo.RHO_RANGE[0]),
                                        (np.finfo(float).eps, None), (None, None), (None, None)),
                                options={"initial_simplex": simplex, "xatol": .01, "fatol": 1e-5})
        if np.isfinite(fit.fun):
            # Backtrack a step which trades too many local observations for
            # silhouette gain. Stop below the precision of this image.
            step = fit.x - origin
            allowance = len(state["blockout"]["localIssues"])
            while True:
                pose = lens(origin + step)
                candidate = reference_fit.as_camera(camera, pose)
                moved = bo.part_deviations(candidate, places, visibility=bool(state.get("modulePlan")))
                if len(bo.deviation_issues(moved)) <= allowance:
                    results.append((float(loss(pose) / width), candidate))
                    break
                delta = bo.project_boxes(candidate, places) - bo.project_boxes(camera, places)
                if np.max(np.abs(delta)) * max(mask.shape) < .5:
                    break
                step *= .5
    if not results:
        raise ValueError("No drawing projection could be measured in this frame.")
    results.sort(key=lambda item: item[0])
    error = results[0][0]
    near = []
    for distance, candidate in results:
        if distance - error > bo.THRESHOLDS["AMBIGUOUS_GAP"]:
            break
        # Multiple starting views may converge to the same direction. Refresh box evidence for each surviving one.
        if any(not bo.distinct_direction(candidate, saved) for saved in near):
            continue
        refreshed = layout_fit._refresh(mask, places, candidate, {})
        near.append({k: v for k, v in refreshed.items() if not k.startswith("_") and k not in ("ambiguous", "candidates")})
    view = {**near[0], "ambiguous": False, "candidates": []}
    if len(near) > 1:
        view.update(ambiguous=True, candidates=near)
    return view


def _reproject(ctx, state, mask, obs, actual, folder):
    """A position inferred from drawings must also improve the independent full-resolution comparison."""
    previous = state["blockout"]
    original = state["camera"]
    places = bo.placements_of(state)
    candidate = _fit_camera(ctx, state, mask, original)
    parts = {cid: state["components"][cid] for cid in state["order"]}
    metrics = obs.measure(candidate, places)[0]
    other = layout_fit._blockers(parts, state["targetLength"], candidate, metrics, obs)
    if set(other) - {layout_fit._OUTLINE_FAILURE, layout_fit._VOID_FAILURE}:
        return None
    deviations = bo.part_deviations(candidate, places, visibility=bool(state.get("modulePlan")))
    local = bo.deviation_issues(deviations)
    if len(local) > len(previous["localIssues"]):
        return None
    projected, _ = project(ctx, state, candidate, mask.shape[::-1])
    before = {**outline_review.compare_masks(mask, actual), "iou": fidelity._iou(mask, actual)}
    after = {**outline_review.compare_masks(mask, projected), "iou": fidelity._iou(mask, projected)}
    if (not projected.any() or after["iou"] <= before["iou"] or after["boundaryPx"] >= before["boundaryPx"]
            or _gap_failures(obs, projected)[2]):
        return None
    delta = folder / "hull_before.png"
    outline_review.differences(mask, actual, delta)
    with Image.open(state["conceptPath"]) as source:
        overlay = bo.draw_overlay(source, candidate, places, mask, folder / "overlay.png")
    updated = {**previous, **outline_review.measure(state, mask, places, deviations, candidate, folder),
               "projection": candidate, "overlayPath": str(overlay), "iou": candidate["iou"],
               "localIssues": local, "ambiguous": candidate["ambiguous"], "pendingOutline": signature(candidate, places),
               "cameraFit": {"before": original, "beforeHull": before, "afterHull": after,
                             "differencePath": str(delta)}}
    if previous.get("layout"):
        updated["layout"] = {**previous["layout"], "after": metrics,
                             "focus": [r["id"] for r in deviations if bo.deviation_issues([r])]}
    updated.pop("faceEvidence", None)
    if state.get("modulePlan"):
        updated["occlusion"] = {r["id"]: [r["visibleFraction"], bool(r.get("visibleOnly"))]
                                for r in deviations if "visibleFraction" in r}
    ctx.log(tr("按已核对的图纸重新测量镜头，轮廓重合度从 {before} 变为 {after}。各件的尺寸和摆放未改动。",
               before=bo.percentage(before["iou"]), after=bo.percentage(after["iou"])), picture=overlay)
    return updated, candidate, projected


def _align(ctx, state, mask, obs, actual, folder):
    """Try a rigid correction without invalidating any drawing or previously accepted model."""
    previous, camera = state["blockout"], state["camera"]
    parts = {cid: state["components"][cid] for cid in state["order"]}
    places = bo.placements_of(state)
    deviations = bo.part_deviations(camera, places, visibility=True)
    proposed = layout_fit.translate_outliers(parts, state["targetLength"], camera, deviations)
    if proposed is None:
        return None
    revised = {**state, "components": proposed}
    moved = bo.placements_of(revised)
    after = bo.part_deviations(camera, moved, visibility=True)
    if bo.deviation_issues(after) or sheets.pending_sheets(revised):
        return None
    refreshed = layout_fit._refresh(mask, moved, camera, {})
    candidate = {k: v for k, v in refreshed.items() if not k.startswith("_")}
    metrics = obs.measure(candidate, moved)[0]
    issues = layout_fit._blockers(proposed, state["targetLength"], candidate, metrics, obs)
    if (set(issues) - {layout_fit._OUTLINE_FAILURE, layout_fit._VOID_FAILURE}
            or metrics["landmarks"] >= obs.measure(camera, places)[0]["landmarks"]):
        return None
    projected, _ = project(ctx, revised, candidate, mask.shape[::-1])
    if (not projected.any() or fidelity._iou(mask, projected) < bo.THRESHOLDS["IOU_PASS"]
            or fidelity._iou(mask, projected) <= fidelity._iou(mask, actual)
            or _gap_failures(obs, projected)[2]
            or outline_review.compare_masks(mask, projected)["boundaryPx"]
            >= outline_review.compare_masks(mask, actual)["boundaryPx"]):
        return None
    changes = {a["id"]: a["centerYUp"] for a, b in zip(places, moved, strict=True)
               if a["centerYUp"] != b["centerYUp"]}
    with Image.open(state["conceptPath"]) as source:
        colors = bo._mean_colors(np.asarray(source.convert("RGB")), bo.project_boxes(candidate, moved))
        glb = bo.boxes_glb(moved, folder / "blockout.glb", colors)
        overlay = bo.draw_overlay(source, candidate, moved, mask, folder / "aligned.png")
    layout = {k: v for k, v in previous["layout"].items() if k != "alternative"}
    updated = {**previous, **outline_review.measure(revised, mask, moved, after, candidate, folder),
               "layout": {**layout, "after": metrics, "focus": [], "previousCentres": changes},
               "pendingOutline": signature(candidate, moved), "projection": candidate, "iou": candidate["iou"],
               "overlayPath": str(overlay), "glbPath": str(glb), "localIssues": [],
               "occlusion": {r["id"]: [r["visibleFraction"], bool(r.get("visibleOnly"))]
                             for r in after if "visibleFraction" in r}}
    updated.pop("faceEvidence", None)
    ctx.log(tr("仅调整了 {n} 个实例的位置，保留原尺寸和已核准图纸。", n=len(changes)), picture=overlay)
    return updated, candidate, projected, proposed


def correction(state, files):
    """A planning retry sees the actual evidence that blocked it, only for the matching camera and approved drawings."""
    block = state["blockout"]
    hull = block["hull"]
    try:
        path = Path(hull["differencePath"])
        source = sheets._source(state)
        revisions = {cid: _reviewed(state, cid, source)["sha256"] for cid in state["order"]}
        if (file_digest(path) != hull["differenceSha256"] or revisions != hull["drawings"]
                or block["foreground"]["conceptSha256"] != source
                or hull["cameraAndPlacement"] != signature(state["camera"], bo.placements_of(state))):
            raise ValueError("projection")
    except (KeyError, OSError, ValueError, TypeError) as exc:
        raise Problem(422, tr("四视图投影、图纸或镜头已变化，请重新测量"), code="WORKFLOW_LAYOUT_MISMATCH") from exc
    files["drawing_difference.png"] = path
    return ("\ndrawing_difference.png shows the accepted orthographic silhouettes projected together from the same camera. "
            "Blue is foreground missing in this projection, red is extra, grey is shared. This is a conservative outer "
            f"hull of the drawings, not the final mesh. Overlap {bo.percentage(hull['iou'])}. "
            f"Total enclosed area covered {hull['voidCovered']:.2%}.\n")


def measure(ctx, state, folder):
    previous, camera = state["blockout"], state["camera"]
    source = _original(state, camera, previous)
    size = (source.shape[1], source.shape[0])
    actual, digests = project(ctx, state, camera, size)
    if not actual.any():
        raise Problem(422, tr("按粗模镜头投影四视图后没有可见轮廓，请检查零件与摆放"), code="WORKFLOW_LAYOUT_MISMATCH")
    obs = layout_fit.Observation(source)
    faults = []
    updates = {}
    automatic = (not state.get("cameraHint") and (previous.get("layout") or {}).get("selected") != "manual"
                 and not any((state.get("built") or {}).values()))
    if (automatic and (not camera.get("ambiguous") or camera.get("candidates"))
            and (fidelity._iou(source, actual) < bo.THRESHOLDS["IOU_PASS"] or _gap_failures(obs, actual)[2])):
        try:
            if fitted := _reproject(ctx, state, source, obs, actual, folder):
                previous, camera, actual = fitted
        except (ValueError, ArithmeticError, cv2.error) as exc:
            # Keep the failed comparison available for manual mask correction if calibration has no usable edges.
            faults.append(tr("无法用四视图校准镜头。请检查前景蒙版并重新测量。{why}", why=str(exc)))
            ctx.log(faults[-1])
    if (automatic and not faults and previous["localIssues"] and not camera.get("ambiguous")
            and previous.get("layout") and state.get("modulePlan") and not previous.get("structural")):
        try:
            aligned = _align(ctx, {**state, "camera": camera, "blockout": previous}, source, obs, actual, folder)
            if aligned:
                previous, camera, actual, updates["components"] = aligned
        except (ValueError, ArithmeticError, cv2.error) as exc:
            faults.append(tr("局部摆放校验失败，保留原位置。{why}", why=str(exc)))
            ctx.log(faults[-1])
    delta = folder / "hull_difference.png"
    measured = outline_review.differences(source, actual, delta)
    overlap = float(np.count_nonzero(source & actual) / np.count_nonzero(source | actual))
    gaps, coverage, blocked = _gap_failures(obs, actual)
    if overlap < bo.THRESHOLDS["IOU_PASS"]:
        faults.append(f"The projection of the registered drawings overlaps {bo.percentage(overlap)} of the reference "
                      f"(requires {bo.THRESHOLDS['IOU_PASS']:.2%}).")
    if blocked:
        faults.append(f"The projection of the drawings covers {coverage['voidCovered']:.2%} of the enclosed gaps in total. "
                      f"The most obstructed opening larger than {layout_fit._GAP_AREA:.2%} of foreground area is "
                      f"{coverage['worstOpening']:.2%} occupied. Coverage above {layout_fit._GAP_OCCUPIED:.2%} on "
                      "the total or a qualifying opening blocks placement.")
    # Leave the local placement observations intact, including the ones that need a check against the assembled model.
    issues = faults + list(previous["localIssues"])
    hull = {**measured, "iou": overlap, "openings": gaps, **coverage, "drawings": digests, "differencePath": str(delta),
            "differenceSha256": file_digest(delta), "cameraAndPlacement": previous["pendingOutline"]}
    layout = {**(previous.get("layout") or {}), "blockers": faults}
    result = {k: v for k, v in previous.items() if k not in ("pendingOutline", "localIssues")}
    result.update(iou=overlap, passed=not issues, issues=issues, hull=hull, layout=layout, verifyGeometry=True)
    ctx.log(tr("同一镜头下，长方体轮廓重合度 {boxes}，四视图还原轮廓重合度 {actual}。蓝色为漏覆盖，红色为多覆盖。",
               boxes=bo.percentage(previous["iou"]), actual=bo.percentage(overlap)), picture=delta)
    attempt = {"node": "blockout", "passed": not issues, "iou": overlap,
               "camera": {k: camera[k] for k in ("azimuthDeg", "elevationDeg", "fovDeg")},
               "foreground": result["foreground"], "box": measured, "geometry": "drawings", "issues": issues,
               "differencePath": str(delta), "placements": result["placements"]}
    if fit := result.get("cameraFit"):
        # This is one attempt with the same parts and measurement. Recalibration is not a failed planning round.
        attempt["beforeCalibration"] = {
            "differencePath": fit["differencePath"], "camera": {k: fit["before"][k] for k in attempt["camera"]},
            "iou": fit["beforeHull"]["iou"], "box": fit["beforeHull"],
        }
    return {**updates, "blockout": result, "camera": camera, "history": [attempt]}
