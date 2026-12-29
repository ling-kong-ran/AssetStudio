"""Compare one checked drawing with the corresponding isolated GLB, in the component's own axes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from PIL import Image

from ... import ai, component_inspection, component_sheets, fidelity, quality_render
from ...i18n import tr
from ...store import Problem, file_digest
from .. import gates, inputs, procs
from ..types import State
from . import master_features, material_views, sheet_camera, sheets, surface, surface_map
from .state import ConceptSource, concept_context

VIEWS = component_sheets.VIEWS
SIDE = 384


class ViewState(TypedDict, total=False):
    componentId: str
    component: dict[str, Any]
    sheet: dict[str, Any]
    part: dict[str, Any]
    prompt: str
    request: str
    priorFindings: list[str]
    meshComparison: dict[str, Any]
    finishComparison: dict[str, Any]
    finishLocks: dict[str, list]
    conceptPath: str
    conceptSource: ConceptSource
    measurement: dict[str, Any]
    pictures: list[dict[str, Any]]
    pairedReview: dict[str, Any]
    requiredFeatures: list[dict[str, str]]
    report: dict[str, Any]


def _missing(cid: str) -> Problem:
    return Problem(422, tr("部件 {id} 缺少完整的四视图对照结果，请重新检查", id=cid),
                   code="WORKFLOW_VIEWS_INCOMPLETE")


def checked_mesh(cid: str, part: dict[str, Any]) -> Path:
    try:
        if "rendered" in part:
            path = Path(part["rendered"])
            if not part["sha256"] or file_digest(path) != part["renderSha256"]:
                raise ValueError("GLB render")
            return path
        path = Path(part["glbPath"])
        if file_digest(path) != part["sha256"]:
            raise ValueError("GLB")
        return path
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise Problem(422, tr("部件 {id} 的模型缺失或已改变，请重新建模", id=cid),
                      code="WORKFLOW_MODEL_CHANGED") from exc


def _view(scene, low, high, key: str, *, world_span=None, clay=False, projection=None):
    """In the drawings +Z is front. It points down on the top panel and left on the right panel."""
    rgba = component_inspection._passes(scene, None, low, high, key, top_orientation="x_horiz", projection=projection,
                                        size=SIDE if world_span is None else None, world_span=world_span)["clay" if clay else "color"]
    return rgba[:, :, :3], rgba[:, :, 3] > 0


def _canvas(pair, *, registration=None):
    rgb, mask, bounds = fidelity._fit_canvas(*pair, size=SIDE, pad=22)
    if bounds["empty"] or not mask.any():
        raise ValueError(tr("视角缺少可见表面"))
    if registration is not None:
        registration["fit"] = bounds
    rgb[~mask] = (245, 246, 250)
    return rgb.astype(np.uint8), mask


@procs.span("render")
def scene_pictures(ctx, scene, low, high, *, world_span=None, angles=VIEWS, clay=False, registrations=None):
    frames = {}
    if clay:
        scene = component_inspection.opaque_geometry(scene) or scene
    for view in angles:
        ctx.check_cancelled()
        camera = {} if registrations is not None else None
        pair = _view(scene, low, high, view, world_span=world_span, clay=clay, projection=camera)
        registration = None
        if registrations is not None:
            registrations[view] = registration = {"camera": camera}
        frames[view] = _canvas(pair, registration=registration) if world_span is None else pair
    return frames


def _pictures(ctx, cid: str, path: Path, *, angles=VIEWS, clay=False, registrations=None):
    try:
        return scene_pictures(ctx, *quality_render.load_scene(path)[:3], angles=angles, clay=clay,
                              registrations=registrations)
    except (Problem, ValueError, OSError, KeyError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
        raise Problem(422, tr("部件 {id} 的四视图渲染失败。{why}", id=cid, why=str(exc)),
                      code="WORKFLOW_VIEW_RENDER") from exc


def panel(pair):
    rgb, mask = pair
    return Image.fromarray(np.dstack((rgb, mask.astype(np.uint8) * 255)))


def write_sheet(frames, dest: Path) -> None:
    side = frames[VIEWS[0]][1].shape[0]
    image = Image.new("RGBA", (side * 2, side * 2))
    for i, view in enumerate(VIEWS):
        if frames[view][1].shape != (side, side):
            raise ValueError(f"{view}: each camera needs the same square panel")
        image.paste(panel(frames[view]), ((i % 2) * side, (i // 2) * side))
    image.save(dest)


def original(ctx, cid: str, comp: dict, part: dict, source: str, dest: Path) -> dict:
    """Only for the model supplied *before* editing. It establishes an observation, never an acceptance of new work."""
    path = checked_mesh(cid, part)
    write_sheet(_pictures(ctx, cid, path), dest)
    checked_mesh(cid, part)
    return {"path": str(dest), "sha256": file_digest(dest), "componentId": cid, "baseline": part["sha256"],
            "binding": sheets.binding(comp, source), "check": {"ok": True, "origin": "source_mesh"}}


MASK_FACTS = (
    "Each foreground was uniformly fitted and centered independently. IoU is intersection over union of foreground "
    "pixels, of outer silhouettes with holes filled, or of enclosed background pixels alone. Enclosed area is given "
    "in pixels in pair order. If neither mask encloses background, enclosedIoU is null. These measurements cannot "
    "identify a through-opening on their own. Check the images for occlusion, transparency, background segmentation "
    "errors and detail lost at pixel scale."
)

OPPOSITE_FACTS = (
    "For each pair of opposite orthographic cameras the second reference is reflected to the axes of the first. "
    "One opaque shape would project the same silhouette and through-openings in both. Differences here are "
    "between the references themselves, not errors measured on a build. Perspective, stylization, self-occlusion "
    "of details, transparency and background segmentation can affect the comparison. Where the references disagree, "
    "judge the visible evidence against the brief and the whole design. A mask measurement alone cannot "
    "establish a missing detail, require a geometry change or confirm a match. "
)


def _shape_facts(first, second):
    """Measure openings separately. Their displacement can be hidden by a large shared silhouette."""
    outer_a, outer_b = fidelity._fill(first), fidelity._fill(second)
    holes_a, holes_b = outer_a & ~first, outer_b & ~second
    areas = [int(holes_a.sum()), int(holes_b.sum())]
    return {"foregroundIoU": round(fidelity._iou(first, second), 5),
            "outerIoU": round(fidelity._iou(outer_a, outer_b), 5), "enclosedArea": areas,
            "enclosedIoU": round(fidelity._iou(holes_a, holes_b), 5) if any(areas) else None}


def opposite_checks(sheet):
    """The fixed camera axes prescribe the reflection. No search for a best alignment."""
    checks = {}
    paired = {"back": ("front", 1), "left": ("right", 1), "bottom": ("top", 0)}
    extras = sheet.get("extraViews", {})
    if not paired.keys() & extras.keys():
        return checks
    reference = component_sheets.fixed_views(sheet["path"])
    for key, (main, axis) in paired.items():
        if key in extras:
            first = _canvas(reference["side" if main == "right" else main])[1]
            # Reflect before fitting. Centring an odd number of pixels on an even canvas rounds to one side.
            pair = fidelity.load_view(extras[key]["path"], is_ref=True)
            second = _canvas(tuple(np.flip(item, axis) for item in pair))[1]
            checks[f"{main}/{key}"] = {"reflection": "horizontal" if axis == 1 else "vertical",
                                      **_shape_facts(first, second)}
    return checks


def projection_guidance(by_component):
    """Expose the registered sheet dimensions to both the local builder and the camera reviewer."""
    readings = {}
    for cid, sheet in by_component.items():
        if not sheet or sheet.get("baseline"):
            continue
        projection = (sheet.get("check") or {}).get("projection") or {}
        rows = {view: {k: p[k] for k in ("axes", "aspect", "plannedAspect")}
                for view, p in projection.items() if {"axes", "aspect", "plannedAspect"} <= p.keys()}
        if rows:
            if sheet.get("componentId") != cid:
                raise _missing(cid)
            sheets._verify_file(sheet, cid)
            readings[cid] = rows
    if not readings:
        return ""
    return (
        "\nOrthographic width / height by component and view. aspect is the measured drawing silhouette. "
        "plannedAspect is the full local envelope at drawing time, including protrusions. "
        "A procedural component is fitted to its assigned full dimensions on export. Changing internal operations "
        "cannot change that envelope. Distinguish a difference already present between drawing and plan "
        "from differences in local outlines, openings, detail or surface appearance. The original views and "
        "the brief remain the evidence for the requested result. " + json.dumps(readings) + "\n"
    )


def opposite_guidance(by_component, *, explain_masks=True):
    """Re-measure the assigned files, including drawings accepted before these facts were retained."""
    readings = {}
    for cid, sheet in by_component.items():
        if not sheet or not sheet.get("extraViews"):
            continue
        if sheet.get("componentId") != cid:
            raise _missing(cid)
        sheets._verify_file(sheet, cid)
        if checks := opposite_checks(sheet):
            readings[cid] = checks
    if not readings:
        return ""
    intro = MASK_FACTS + " " if explain_masks else ""
    return "\n" + intro + OPPOSITE_FACTS + "Opposite references by component: " + json.dumps(readings) + "\n"


def _studio(ctx, part, mesh, angles, studio, locator=None):
    """One set of cameras for the viewer, the base colour check, and the solid-geometry check."""
    from . import edit_views

    if locator is not None:
        selection = nullcontext((mesh, *locator.load(mesh)))
    else:
        selection = edit_views.isolated(ctx, part) if "rendered" in part else nullcontext(
            (mesh, *quality_render.load_scene(mesh)[:3]))
    frames, projections, geometry = {}, {}, {}
    with selection as (path, scene, low, high):
        solid = component_inspection.opaque_geometry(scene)
        with procs.span("render"):
            for view in angles:
                ctx.check_cancelled()
                projections[view] = {}
                images = component_inspection._passes(scene, solid, low, high, view, top_orientation="x_horiz",
                                                      size=SIDE, projection=projections[view], unlit=True,
                                                      owner_ids=locator.owner_ids if locator is not None else None)
                if locator is not None:
                    locator.base_owners[view] = images["owners"]
                color, clay = images["color"], images["clay"]
                frames[view] = color[:, :, :3], color[:, :, 3] > 0
                geometry[view] = clay[:, :, :3], clay[:, :, 3] > 0
        index = part["mesh"] if "rendered" in part else None
        viewer, materials = material_views.capture(ctx, path, index, part["sha256"], projections, SIDE,
                                                  **({"locator": locator} if locator is not None else {}))
    studio.update(materials=materials, cameras=projections, coverage={})
    if locator is not None:
        studio["surfaceMap"] = locator.rows
    studio["transmissionGrid"] = all(viewer[view][2] is not None for view in angles)
    for view in angles:
        physical = geometry[view][1]
        shown = viewer[view][1]
        if not (physical & shown).any():
            raise ValueError(f"{view}: render has no common geometry with the measured model")
        studio["coverage"][view] = {"solidRegistrationIoU": round(fidelity._iou(physical, shown), 5),
                                    "solidPixels": int(physical.sum()), "basePixels": int(frames[view][1].sum())}
    return frames, viewer, geometry


def compare(ctx, cid: str, sheet: dict, part: dict, dest: Path, *, measurements=None, studio=None,
            clay=False, locator=None, contours=None) -> dict[str, float]:
    """One side-by-side board, one row per view. No rotation search, mirroring or swapping views."""
    if sheet.get("componentId") != cid:
        raise _missing(cid)
    sheets._verify_file(sheet, cid)
    mesh = checked_mesh(cid, part)
    if sheet_camera.from_draft(sheet, part.get("sha256")):
        raise Problem(422, tr("部件 {id} 的图纸草稿不能作为成品，请按通过的四视图独立建模", id=cid),
                      code="WORKFLOW_MODEL_UNVERIFIED")
    rows, metrics = [], {}
    extra = sheet.get("extraViews", {})
    angles = (*VIEWS, *extra)
    try:
        registrations = {} if contours is not None else None
        if contours is not None and (not clay or studio is not None or "rendered" in part):
            raise ValueError("Registered contours require the current opaque mesh render.")
        if studio is not None:
            frames, viewer, geometry = _studio(ctx, part, mesh, angles, studio, locator)
        elif "rendered" in part:
            rendered = component_sheets.fixed_views(mesh)
            frames = {view: _canvas(rendered["side" if view == "right" else view]) for view in VIEWS}
            if extra:
                from . import edit_views
                frames.update(edit_views.supplementary(ctx, part, tuple(extra)))
        else:
            frames = _pictures(ctx, cid, mesh, angles=angles, clay=clay, registrations=registrations)
        reference = component_sheets.fixed_views(sheet["path"])
        reference.update({key: fidelity.load_view(item["path"], is_ref=True) for key, item in extra.items()})
        for view in angles:
            ref, ref_mask = _canvas(reference["side" if view == "right" else view])
            panel = {}
            actual, actual_mask = _canvas(frames[view], registration=panel) if studio is not None else frames[view]
            if studio is not None and locator is not None:
                studio.setdefault("readings", {})[view] = locator.readings(
                    view, panel["fit"], viewer[view], frames[view], (ref, ref_mask))
            if contours is not None:
                from . import view_contours
                contours[view] = view_contours.measure(ref_mask, actual_mask, registrations[view])
            if measurements is not None:
                measurements[view] = _shape_facts(ref_mask, actual_mask)
                if actual_mask.any():
                    left, right, top, bottom = fidelity._bbox(actual_mask)
                    measurements[view]["modelAspect"] = round((right - left) / (bottom - top), 5)
                common = measurements[view]["foregroundIoU"]
            else:
                common = round(fidelity._iou(ref_mask, actual_mask), 5)
            metrics[view] = common
            overlay = fidelity._overlay(ref_mask, actual_mask)
            if studio is None:
                label = "clay" if clay else "GLB"
                rows.append((view, ref, actual, overlay, f"reference            /            {label}            /            silhouette   {common:.1%}"))
            else:
                extra_pass = [viewer[view][2]] if studio["transmissionGrid"] else []
                label = "   /   transmission grid" if extra_pass else ""
                lookup = [locator.panel(view)] if locator is not None else []
                suffix = "   /   surface IDs" if lookup else ""
                rows.append((view, ref, viewer[view][0], *extra_pass, frames[view][0], geometry[view][0], overlay, *lookup,
                             f"reference   /   viewer PBR{label}   /   base colour   /   opaque geometry   /   silhouette   {common:.1%}{suffix}"))
        fidelity._compose_sheet(rows, dest, tile=SIDE)
    except (OSError, ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        raise Problem(422, tr("部件 {id} 的四视图渲染失败。{why}", id=cid, why=str(exc)),
                      code="WORKFLOW_VIEW_RENDER") from exc
    sheets._verify_file(sheet, cid)
    checked_mesh(cid, part)
    return metrics


def geometry_evidence(ctx, cid, sheet, model, path):
    """Registered, camera-specific outlines for a trial GLB or a returned component."""
    from . import view_contours

    measurements, contours = {}, {}
    compare(ctx, cid, sheet, model, path, measurements=measurements, clay=True, contours=contours)
    comparison = {"file": path.name, "comparisonSha256": file_digest(path), "modelSha256": model["sha256"],
                  "sheetSha256": sheet["sha256"], "extraSha256": _extra_hashes(sheet),
                  "componentId": cid, "measurements": measurements,
                  "rows": {key: sheet_camera.camera_description(key) for key in measurements}}
    comparison["contours"] = view_contours.save(ctx, path, comparison, contours)
    return comparison


def observation(key, row):
    if not isinstance(row, dict) or row.get("status") not in ("match", "change", "unclear"):
        raise ValueError(f'{key}: status must be "match", "change" or "unclear".')
    if not isinstance(row.get("note"), str) or not row["note"].strip():
        raise ValueError(f"{key}: describe the evidence for this angle in note.")
    if row["status"] == "unclear":
        raise ValueError(f'{key}: no verdict on this angle ({row["note"]}). Recheck this row.')
    if row["status"] == "change":
        if row.get("fix") not in ("shape", "mat"):
            raise ValueError(f'{key}: a change needs fix="shape" or "mat".')
    elif "fix" in row:
        raise ValueError(f"{key}: only a change may have a fix.")


def verdict(raw: dict, extra=()) -> dict:
    """No global score may override a difference or substitute for a missing angle."""
    views = raw.get("views") if isinstance(raw, dict) else None
    angles = (*VIEWS, *extra)
    if not isinstance(views, dict) or set(views) != set(angles):
        raise ValueError('Give "views" with exactly ' + ", ".join(angles) + ".")
    faults = []
    for key in angles:
        row = views[key]
        observation(key, row)
        if row["status"] == "change":
            faults.append({"view": key, "fix": row["fix"], "what": row["note"]})
    return {"views": views, "faults": faults, "passed": not faults}


def _extra_hashes(sheet):
    return {key: item["sha256"] for key, item in sheet.get("extraViews", {}).items()}


def _file_proof(cid, paths):
    try:
        return {name: file_digest(Path(path)) for name, path in paths.items()}
    except (TypeError, ValueError, OSError) as exc:
        raise _missing(cid) from exc


def observation_evidence(state, part, report):
    """Bind observations to the exact request, approved drawing, delivered mesh and all feature evidence."""
    comp, sheet = state["component"], state["sheet"]
    cid = comp["id"]
    review = part.get("review") or {}
    if (not sheet.get("binding") or part.get("checks", {}).get("ok") is not True
            or not review.get("checklist") or not (part.get("renders") and report.get("studio"))):
        raise _missing(cid)
    pictures = state.get("pictures") or []
    paths = {f"picture_{i}": p["path"] for i, p in enumerate(pictures)}
    if comp.get("cropPath"):
        paths["crop"] = comp["cropPath"]
    return {
        "component": {k: comp[k] for k in ("id", "label", "description", "details", "material") if k in comp},
        "sheet": [sheet["binding"], sheet["sha256"], _extra_hashes(sheet)],
        "model": part["sha256"], "prompt": state.get("prompt") or "", "request": state.get("request"),
        **({"finishLocks": state["finishLocks"]} if state.get("finishLocks") else {}),
        "pictures": pictures, "references": _file_proof(cid, paths),
        "renders": _file_proof(cid, part["renders"]), "features": review,
        "report": {k: v for k, v in report.items() if k not in ("featureSha256", "binding")},
    }


def observation_key(state, part, report):
    data = observation_evidence(state, part, report)
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def verified_pair(state):
    """Validate again when the comparison task starts, including after checkpoint recovery."""
    cid, sheet = state["component"]["id"], state["sheet"]
    checked_mesh(cid, state["part"])
    sheets._verify_file(sheet, cid)
    pair = state["pairedReview"]
    if not isinstance(pair, dict) or not all(isinstance(pair.get(k), dict) for k in ("review", "renders", "checks", "report")):
        raise _missing(cid)
    report = pair["report"]
    part = {**state["part"], "review": pair["review"], "renders": pair["renders"], "checks": pair["checks"]}
    review = part["review"]
    if (not checked_report(cid, state, report)["passed"] or review.get("accept") is not True
            or review.get("issues") or review.get("corrections")
            or not isinstance(review.get("checklist"), list)
            or any(not isinstance(r, dict) or r.get("present") != "yes" for r in review["checklist"])
            or report.get("featureSha256") != observation_key(state, part, report)):
        raise _missing(cid)
    return report


def _evidence_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def _receipt(report):
    return _evidence_hash({k: report.get(k) for k in (
        "inspectionInput", "componentId", "sheetSha256", "extraSha256", "drawingSourceSha256",
        "modelSha256", "comparisonSha256", "views", "featureProof", "surfaceReadings")})


def _reviewed_pixels(state, fingerprint):
    """Reuse only answers about the very same pictures. The new mesh still gets its own checks and evidence."""
    previous = state.get("meshComparison")
    if not previous or fingerprint is None:
        return None
    report = previous["viewReview"]
    if report.get("inspectionInput") != fingerprint:
        return None
    cid = state["component"]["id"]
    checked_mesh(cid, previous)
    if (report.get("inspectionReceipt") != _receipt(report)
            or not checked_report(cid, {**state, "part": previous}, report)["passed"]
            or report.get("binding") != state["sheet"].get("binding")):
        raise _missing(cid)
    proof = report.get("featureProof")
    if proof and proof["shots"]:
        return None
    answer = {"views": report["views"]}
    if proof:
        answer["features"] = [{"id": k, **row} for k, row in proof["responses"].items()]
    return answer


def finish_comparisons(state, built):
    """Show the last accepted studio picture only for the same drawing and exact static geometry.

    Compare the triangles actually used in the opaque columns. Identical source operations
    or triangle counts alone do not establish this after rebuilding a procedural mesh.
    """
    pairs = {}
    for cid, current in built.items():
        old = (state.get("built") or {}).get(cid) or {}
        sheet = (state.get("sheets") or {}).get(cid) or {}
        report = old.get("viewReview") or {}
        if (old.get("backend") != "procedural" or current.get("backend") != "procedural"
                or old.get("sha256") == current.get("sha256") or not report.get("studio")
                or report.get("passed") is not True or not sheet.get("binding")
                or report.get("binding") != sheet["binding"] or report.get("sheetSha256") != sheet.get("sha256")
                or report.get("extraSha256", {}) != _extra_hashes(sheet)
                or report.get("drawingSourceSha256") != sheet.get("draftSource", {}).get("sha256")):
            continue
        previous_report({"component": state["components"][cid], "sheet": sheet, "previous": old,
                         "comparison": report.get("comparison")})
        before, after = (quality_render.load_scene(checked_mesh(cid, item), geometry_only=True)[0]
                         for item in (old, current))
        if (before and len(before) == len(after)
                and all(np.array_equal(a.points, b.points) and np.array_equal(a.indices, b.indices)
                        for (a, _), (b, _) in zip(before, after, strict=True))):
            pairs[cid] = {"componentId": cid, "binding": sheet["binding"], "sheetSha256": sheet["sha256"],
                          "extraSha256": _extra_hashes(sheet), "drawingSourceSha256": report.get("drawingSourceSha256"),
                          "modelSha256": current["sha256"], "previousSha256": old["sha256"],
                          "comparison": report["comparison"], "comparisonSha256": report["comparisonSha256"]}
    return pairs


def inspect(ctx, state: State, extras: dict[str, Path] | None = None, *,
            features: tuple[str, Callable[[dict], dict]] | None = None) -> dict:
    comp, part, sheet = state["component"], state["part"], state["sheet"]
    cid = comp["id"]
    folder = ctx.new_dir()
    board = folder / "comparison.png"
    measurements, studio = {}, {}
    needed = state.get("requiredFeatures")
    items = surface._checklist({"component": comp, "best": part}) if features else needed or ()
    locator = surface_map.Locator(items) if any("surface" in item for item in items) else None
    metrics = compare(ctx, cid, sheet, part, board, measurements=measurements, studio=studio,
                      **({"locator": locator} if locator is not None else {}))
    board_hash = file_digest(board)
    caption = tr("{id} 逐角对照。从左到右为参考、查看器材质{grid}、基色、实体、轮廓差异。红色为参考独有，青色为模型独有。",
                 id=cid, grid=tr("、透光检查") if studio["transmissionGrid"] else "")
    if locator is not None:
        caption += " " + tr("最后一列用编号和颜色标出需要复核的材质表面。")
    ctx.log(caption, picture=board)
    files = {**(extras or {}), "comparison.png": board}
    grid = ("a repeat of the same render over a checkerboard to reveal transmitted light and cutouts, "
            if studio["transmissionGrid"] else "")
    instruction = f"""Review one component independently. Each row of comparison.png compares the same part in local axes.
Rows: {component_sheets.oblique_camera()} (iso), top (+Z down), front, right (+Z left).
Columns: reference, actual GLB in the viewer's studio, {grid}diagnostic base colour with diffuse light, opaque geometry,
silhouette overlap. Red is present only in the reference, cyan only in the GLB. All model columns use one camera.
Only the studio shows PBR, emission and reflections. Its screen-space transmission cannot show other refractive layers
or objects outside this isolated model. The base colour and opaque columns cannot verify optical behaviour.
The opaque column ignores cutouts and transparency. solidRegistrationIoU compares the two renderers' solid masks,
solidPixels and basePixels count projected opaque geometry and base-colour coverage respectively.
All four cameras are orthographic. A camera inconsistency cannot be corrected by deforming the model. If it prevents a
comparison return unclear for that angle.
Use every pair. For each view describe visible evidence and judge whether a correction is needed for this part in light
of the stated request. Respond with a JSON object containing "views" keyed by {', '.join(metrics)}. Each value has
"status" ("match", "change" or "unclear") and "note" (observed details; for a change include the difference and correction).
Only a change also has "fix" ("shape" for geometry or "mat" for surface).
"""
    instruction += MASK_FACTS + " modelAspect is the GLB silhouette width divided by its height. "
    instruction += "(reference/GLB): " + json.dumps(measurements) + "\n"
    instruction += projection_guidance({cid: sheet})
    instruction += opposite_guidance({cid: sheet}, explain_masks=False)
    instruction += "GLB viewer materials and per-view coverage: " + json.dumps(
        {key: studio[key] for key in ("materials", "coverage")}) + "\n"
    if locator is not None:
        instruction += (
            "The final column is a surface ID locator, in the same camera as the viewer. It identifies only "
            "the viewer's frontmost samples after face culling, cutouts and zero-alpha rejection. "
            "Its colours and pixel counts do not measure "
            "appearance, transparency or transmission. Use viewer PBR and the transmission grid when present. "
            'A surface with no samples in a view cannot be verified from it. Include "view":"row name" in each '
            "surface observation. Mark an occluded finish as unclear (unsure for checklist). "
            "IDs, index colours and sample counts: " + json.dumps(locator.rows, ensure_ascii=False) + "\n"
        )
    extra = _extra_hashes(sheet)
    if extra:
        instruction += ("The four required rows are followed by these additional orthographic pairs in order "
                        "(azimuth from +Z toward +X, elevation above horizon, degrees): "
                        + json.dumps({key: sheet_camera.EXTRA[key] for key in extra}) + ".\n")
    if sheet.get("baseline"):
        reference = """The reference is the ORIGINAL source mesh before editing. It is a baseline, not a picture of the
requested result. Requested changes take priority. Compare what should remain and verify what was asked to change.
"""
    else:
        reference = "The reference is this component's verified drawing. Explicit later changes supersede its old details.\n"
    if source := sheet_camera.surface_reference(sheet):
        reference += source + " Check textures against the request and its visual references.\n"
        if "draftSource" in sheet:
            reference += ("The builder had access to the drawing operations. A matching outline can share the same "
                          "mistake. Use the original request, assigned details and concept as independent evidence.\n")
        if state.get("conceptPath"):
            files["concept.png"] = Path(state["conceptPath"])
            reference += "concept.png shows the whole design. " + concept_context(state)
    prior_finish = state.get("finishComparison")
    if prior_finish:
        path = Path(prior_finish["comparison"])
        if (prior_finish["componentId"] != cid or prior_finish["modelSha256"] != part["sha256"]
                or prior_finish["binding"] != sheet["binding"] or prior_finish["sheetSha256"] != sheet["sha256"]
                or prior_finish["extraSha256"] != extra
                or prior_finish["drawingSourceSha256"] != sheet.get("draftSource", {}).get("sha256")
                or not path.is_file() or file_digest(path) != prior_finish["comparisonSha256"]):
            raise _missing(cid)
        files["previous_finish.png"] = path
        # Only the lighting varies. Keep both images separate from the primary
        # comparison so the studio, locator and transmission columns retain their meaning.
        files["current_lighting.png"] = material_views.light_pair(ctx, part, studio["cameras"], folder, SIDE)
        reference += (
            "current_lighting.png shows the current GLB under the viewer's studio and soft lighting, "
            "respectively, with fixed cameras. Light, reflections and exposure affect apparent contrast. "
            "previous_finish.png is the previous four-view comparison of this component. It passed with the same "
            "drawing and identical vertex positions and triangle indices in the opaque geometry views. The studio "
            "appearance can differ, including visibility through transparent areas. Judge comparison.png afresh. "
            "For a change distinguish an appearance difference from an existing geometric discrepancy, identifying "
            "the evidence in the corresponding views. A previous pass does not establish a current match.\n"
        )
    if state.get("finishLocks"):
        reference += ("The user selected these shared finish values after the reference views were made. "
                      "Order: sRGB, roughness, metallic, surface, emission, opacity, variation, optional render flags. "
                      "They override the original values only on explicitly bound surfaces. Verify their visible "
                      "appearance against the brief and concept independently. A setting is not proof of a match.\n"
                      + json.dumps(state["finishLocks"], ensure_ascii=False) + "\n")
    if state.get("priorFindings"):
        reference += ("The previous assembly review reported the following differences for this component. "
                      "Check these observations independently against the brief, concept and current renders. "
                      "They do not override the user's instructions or certify that an edit was made.\n"
                      + json.dumps(state["priorFindings"], ensure_ascii=False) + "\n")
    reference += json.dumps({"component": {k: comp[k] for k in ("id", "label", "description", "details", "material") if k in comp},
                             "brief": state.get("prompt"), "change": state.get("request")}, ensure_ascii=False)
    if features is not None:
        reference += ("\n" + features[0] + "\nReturn one JSON object with all four fields: views, checklist, score, issues. "
                      "They are checked independently. Include every camera and each checklist id exactly once.\n")
    if needed and comp.get("cropPath"):
        files["concept_crop.png"] = Path(comp["cropPath"])
        reference += "\nconcept_crop.png is this part's region of the whole design.\n"
    reference += inputs.add_to_question(ctx.store, state.get("pictures"), files)
    bound = _file_proof(cid, files)

    def check(raw):
        result = verdict(raw, extra)
        if features is not None:
            result["featureReview"] = features[1](raw)
            for row in result["featureReview"]["checklist"]:
                if "surface" in row and row["present"] != "unsure":
                    surface_map.verify(row, row.get("view"), locator.rows)
                    row["projectedPixels"] = locator.rows[row["id"]]["pixels"][row["view"]]
        if needed:
            result["responses"] = master_features.read(raw, needed, tuple(metrics), initial=True)
            for item in needed:
                row = result["responses"][item["id"]]
                if "surface" in item and row["status"] != "unclear":
                    surface_map.verify(item, row["view"], locator.rows)
        return result

    question = instruction + reference + (master_features.instruction(needed) if needed else "")
    key = None
    program = getattr(ctx, "program", None)
    if features is None and sheet.get("binding") and program and (model := ctx.models.get(program)):
        key = _evidence_hash([ctx.root_run_id, program, model, cid, sheet["binding"], sheet["sha256"],
                              extra, sheet.get("draftSource", {}).get("sha256"), question, bound])
    seen = None if gates.retrying() else _reviewed_pixels(state, key)
    if seen is None:
        result = ai.ask(ctx, question, check, files=files, review=True, agent=True).value
    else:
        result = check(seen)
        ctx.log(tr("部件 {id} 的多视角实渲、参考和复核要求均未改变，沿用逐角意见。整机仍需复核。", id=cid))
    responses = result.pop("responses", None)
    report = {**result, "componentId": cid, "sheetSha256": sheet["sha256"], "modelSha256": part["sha256"],
              **({"drawingSourceSha256": sheet["draftSource"]["sha256"]} if "draftSource" in sheet else {}),
              **({"extraSha256": extra} if extra else {}),
              **({"renderSha256": part["renderSha256"]} if "rendered" in part else {}),
              "overlap": metrics, "measurements": measurements, "studio": studio,
              "comparison": str(board), "comparisonSha256": board_hash}
    if prior_finish:
        report["finishComparison"] = prior_finish
        report["lightingPair"] = {"path": str(files["current_lighting.png"]), "sha256": bound["current_lighting.png"]}
    if readings := studio.pop("readings", None):
        report["surfaceReadings"] = surface_map.save_readings(folder, report, readings)
    if needed:
        report = master_features.finish(ctx, state, report, files, reference, needed, responses, folder, locator)
    checked_mesh(cid, part)
    if "concept.png" in files:
        concept_context(state)
    sheets._verify_file(sheet, cid)
    if file_digest(board) != board_hash or bound != _file_proof(cid, files):
        raise _missing(cid)
    if key and report["passed"]:
        report["inspectionInput"] = key
        report["inspectionReceipt"] = _receipt(report)
        if seen is not None:
            report["reviewedFrom"] = state["meshComparison"]["sha256"]
    return report


def compare_views(state: State) -> dict:
    if "pairedReview" in state:
        return {"report": verified_pair(state)}
    return {"report": inspect(gates.context(), state)}


def output(state: State) -> dict:
    return state["report"]


def trusted(cid: str, sheet: dict, part: dict) -> bool:
    record = part.get("viewReview") or {}
    if (not part.get("sha256") or sheet_camera.from_draft(sheet, part["sha256"])
            or record.get("componentId") != cid or record.get("sheetSha256") != sheet.get("sha256")
            or record.get("modelSha256") != part.get("sha256") or record.get("passed") is not True
            or record.get("binding") != sheet.get("binding")):
        return False
    try:
        return checked_report(cid, {"sheet": sheet, "part": part}, record)["passed"]
    except Problem:
        return False


def _needs(state: State) -> dict[str, list[str]]:
    from .. import dependencies

    needs = {cid: state["components"][cid].get("dependsOn") or [] for cid in state["order"]}
    dependencies.validate(needs)
    return needs


def _dependent(request=None):
    changed = "A declared prerequisite changed. Recheck the interface with its verified views."
    return {"stage": "shape", "request": "\n".join(filter(None, [request, changed]))}


def dispatch(state: State) -> tuple[State, dict, list[str]]:
    """Only dispatch independent jobs. Prerequisites complete after their visual checks, not after compilation."""
    from .. import dependencies

    needs = _needs(state)
    queue = dict(state.get("workQueue") or {})
    requested = state.get("rebuild") or []
    if not queue:
        affected = dependencies.affected(needs, requested) if requested else set(needs)
        for cid in needs:
            if cid not in affected:
                continue
            previous = (state.get("built") or {}).get(cid) or {}
            sheet = (state.get("sheets") or {}).get(cid) or {}
            if not requested and trusted(cid, sheet, previous):
                checked_sheet(state, cid)
                checked_mesh(cid, previous)
                continue
            job = {"request": (state.get("buildFeedback") or {}).get(cid),
                   "stage": (state.get("buildFromByPart") or {}).get(cid) or state.get("buildFrom")}
            if requested and cid not in requested:
                job.update(_dependent(job.get("request")))
            if state.get("repaint") and cid in requested:
                job["repaint"] = state["repaint"]
            if cid in requested and (state.get("finishTransfers") or {}).get(cid):
                job["finishTransfer"] = state["finishTransfers"][cid]
            if not requested and not job["stage"]:
                job["stage"] = "shape"
            queue[cid] = job
    active = dependencies.ready(needs, needs.keys() - queue.keys())
    if any(queue[cid].get("stage") == "mesh" for cid in active):
        active = [cid for cid in active if queue[cid].get("stage") == "mesh"]
    # Preserve an explicit finish-only edit when a dependent geometry task becomes ready in the same wave.
    if any(queue[cid].get("repaint") for cid in active):
        active = [cid for cid in active if queue[cid].get("repaint")]
    jobs = {cid: queue.pop(cid) for cid in active}
    work = {**state, "buildFeedback": {cid: item.get("request") for cid, item in jobs.items()},
            "buildFromByPart": {cid: item.get("stage") for cid, item in jobs.items()},
            "finishTransfers": {cid: item["finishTransfer"] for cid, item in jobs.items() if item.get("finishTransfer")},
            "repaint": next((item["repaint"] for item in jobs.values() if item.get("repaint")), {})}
    return work, queue, active


def dependents(state: State, comp: dict) -> dict[str, str]:
    """Hand over only a prerequisite's approved output, never its rejected drafts or conversation."""
    paths = {}
    for cid in comp.get("dependsOn") or []:
        part = (state.get("built") or {}).get(cid) or {}
        sheet = (state.get("sheets") or {}).get(cid) or {}
        checked_mesh(cid, part)
        sheets._verify_file(sheet, cid)
        if (state.get("inputKind") == "edit" and sheet.get("componentId") == cid
                and sheet.get("baseline") == part["sha256"] and not part.get("viewReview")):
            paths[cid] = sheet["path"]
            continue
        if not trusted(cid, sheet, part):
            raise _missing(cid)
        paths[cid] = part["viewReview"]["comparison"]
    return paths


def checked_sheet(state, cid):
    from . import view_placement

    comp = state["components"][cid]
    sheet = (state.get("sheets") or {}).get(cid) or {}
    sheets._verify_file(sheet, cid)
    if sheet.get("baseline"):
        if (state.get("inputKind") != "edit" or sheet.get("componentId") != cid
                or cid in (state.get("editBaselines") or {})):
            raise _missing(cid)
    elif not view_placement.accepted(state, sheet, comp, sheets._source(state)):
        raise _missing(cid)
    return sheet


def require_complete(state, *, placed=False):
    """Verify the last selected files before leaving the review step, including already accepted siblings on resume."""
    evidence = []
    for cid in state["order"]:
        part = state["built"][cid]
        if placed:
            # Placement can scale an instance after its local comparison. Verify the actual, previously bound
            # files instead of recomputing drawing dimensions from the assembled coordinates.
            sheet = (state.get("sheets") or {}).get(cid) or {}
            checked_mesh(cid, part)
            sheets._verify_file(sheet, cid)
            if (sheet.get("componentId") != cid or (not sheet.get("baseline") and
                    (not sheets.verified(sheet, state["components"][cid]) or not sheet.get("binding")
                     or sheet["binding"] != (part.get("viewReview") or {}).get("binding")))):
                raise _missing(cid)
            given = {"part": part, "sheet": sheet}
            if _uses_projection(sheet, part):
                given["requiredFeatures"] = master_features.required(state["components"][cid], part)
        else:
            given = _assignment(state, cid)
            sheet = given["sheet"]
        row = {"id": cid, "modelSha256": part["sha256"], "sheetSha256": sheet["sha256"]}
        if (sheet.get("baseline") == part["sha256"] and not part.get("viewReview")
                and state.get("inputKind") == "edit" and cid not in (state.get("parts") or ())):
            evidence.append({**row, "sourceUnchanged": True, "angles": []})
            continue  # the unchanged, unselected source of an explicit edit
        findings = checked_report(cid, given, part.get("viewReview") or {})
        if not findings["passed"]:
            raise _missing(cid)
        if "featureSha256" in part["viewReview"] and state.get("inputKind") != "edit":
            source = {"component": state["components"][cid], "sheet": sheet,
                      "prompt": state.get("prompt"), "pictures": state.get("pictures"),
                      "request": (state.get("viewRequests") or {}).get(cid)}
            if part["viewReview"]["featureSha256"] != observation_key(source, part, part["viewReview"]):
                raise _missing(cid)
        extra = _extra_hashes(sheet)
        evidence.append({**row, "angles": [*VIEWS, *extra], **({"extraSha256": extra} if extra else {}),
                         **({"drawingSourceSha256": sheet["draftSource"]["sha256"]} if "draftSource" in sheet else {}),
                         "comparisonSha256": part["viewReview"]["comparisonSha256"]})
    return evidence


def _uses_projection(sheet, part):
    return "draftSource" in sheet and part.get("backend") == "procedural"


def _bound_locks(state, part):
    locked = state.get("finishLocks") or {}
    return {key: locked[key] for key in part.get("finishIds", ()) if key in locked}


def _assignment(state, cid):
    if state.get("context"):
        from . import edit_views
        return edit_views.assignment(state, cid)
    comp = state["components"][cid]
    part = (state.get("built") or {}).get(cid) or {}
    checked_mesh(cid, part)
    sheet = checked_sheet(state, cid)
    full = state.get("masterOnly") or _uses_projection(sheet, part)
    needed = [item for item in master_features.required(comp, part) if full or "surface" in item]
    job = (state.get("workQueue") or {}).get(cid) or {}
    request = (state.get("viewRequests") or {}).get(cid)
    comparison = (state.get("meshComparisons") or {}).get(cid)
    notes = (state.get("assemblyFindings") or {}).get(cid)
    if notes or job or (part.get("checks") or {}).get("ok") is not True:
        comparison = None
    elif comparison:
        # The original edit request persists across a UV repair. Both the request and
        # these observations are in the hashed question, so changes still require review.
        notes = comparison.get("priorFindings")
    if proof := job.get("synchronized"):
        if (job.get("stage") != "mat" or proof["modelSha256"] != part["sha256"]
                or proof["sheetSha256"] != sheet["sha256"] or proof["binding"] != sheet["binding"]):
            raise _missing(cid)
        request = job["request"]
    baseline = (state.get("finishComparisons") or {}).get(cid)
    return {"component": comp, "part": {k: part[k] for k in ("glbPath", "sha256")}, "sheet": sheet,
            **({"finishComparison": baseline} if baseline else {}),
            **({"meshComparison": comparison} if comparison else {}),
            **({"requiredFeatures": needed} if needed else {}),
            **({k: state[k] for k in ("conceptPath", "conceptSource", "measurement") if state.get(k)}
               if sheet_camera.projected(sheet) else {}),
            "pictures": state.get("pictures") or [], "prompt": state.get("prompt") or "",
            **({"finishLocks": selected} if (selected := _bound_locks(state, part)) else {}),
            **({"priorFindings": notes} if notes else {}),
            "request": request}


def checked_report(cid: str, given: dict, report: dict) -> dict:
    try:
        extra = _extra_hashes(given["sheet"])
        findings = verdict(report, extra)
        surface_map.checked_readings(report)
        if given.get("finishComparison") and report.get("finishComparison") != given["finishComparison"]:
            raise _missing(cid)
        if report.get("finishComparison"):
            pair = report["lightingPair"]
            if file_digest(Path(pair["path"])) != pair["sha256"]:
                raise _missing(cid)
        if "featureProof" in report:
            findings = master_features.check(report, report["featureProof"], findings)
        if given.get("requiredFeatures") and (report.get("featureProof") or {}).get("items") != given["requiredFeatures"]:
            raise _missing(cid)
        valid = (not sheet_camera.from_draft(given["sheet"], given["part"]["sha256"])
                 and report.get("drawingSourceSha256") == given["sheet"].get("draftSource", {}).get("sha256")
                 and report.get("extraSha256", {}) == extra
                 and report.get("componentId") == cid and report.get("sheetSha256") == given["sheet"]["sha256"]
                 and report.get("modelSha256") == given["part"]["sha256"]
                 and report.get("renderSha256") == given["part"].get("renderSha256")
                 and file_digest(Path(report["comparison"])) == report["comparisonSha256"]
                 and report.get("passed") is findings["passed"] and report.get("faults") == findings["faults"])
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise _missing(cid) from exc
    if not valid:
        raise _missing(cid)
    return findings


def previous_report(state: dict) -> dict:
    """Verify the exact parent-supplied reference, mesh and board, including their relationship."""
    previous = state.get("previous") or {}
    report = previous.get("viewReview") or {}
    cid = state["component"]["id"]
    sheet = state["sheet"]
    if (report.get("comparison") != state["comparison"] or sheet.get("componentId") != cid
            or not sheet.get("binding") or report.get("binding") != sheet["binding"]):
        raise _missing(cid)
    sheets._verify_file(sheet, cid)
    checked_mesh(cid, previous)
    checked_report(cid, {"sheet": sheet, "part": previous}, report)
    return report


def returning_for_comparison(state: dict) -> bool:
    """An explicit rejection goes back to the parent for the next full camera and feature inspection."""
    if not state.get("request") or not state.get("comparison"):
        return False
    return previous_report(state)["passed"] is False


def feedback(faults: list[dict]) -> str:
    return "\n".join(f"{row['view']} ({row['fix']}): {row['what']}" for row in faults)


def _correction(state, cid, report, faults):
    stage = "shape" if any(row["fix"] == "shape" for row in faults) else "mat"
    request = (state.get("viewRequests") or {}).get(cid)
    return {"stage": stage, "request": "\n".join(filter(None, [request, feedback(faults)])),
            **({"finishModelSha256": report["modelSha256"]}
               if stage == "mat" and not request and report.get("modelSha256") else {}),
            "fromComparison": report["comparisonSha256"]}


def offer_recheck(state, queue, built, synchronized):
    """A shared material edit may have fulfilled a still queued technical request. Inspect it before release."""
    from . import inspection

    before = state.get("built") or {}
    for cid in synchronized.intersection(queue):
        job, previous, current = queue[cid], before[cid], built[cid]
        prior = previous.get("viewReview") or {}
        if (job.get("stage") != "mat" or not (state.get("viewRetries") or {}).get(cid)
                or prior.get("passed") is not False or not prior.get("faults")
                or previous["sha256"] == current["sha256"] or not current["checks"].get("ok")):
            continue
        sheet = state["sheets"][cid]
        previous_report({"component": state["components"][cid], "sheet": sheet, "previous": previous,
                         "comparison": prior["comparison"]})
        expected = _correction(state, cid, prior, prior["faults"])
        # Earlier queues did not store both digests. Never ignore a digest that was supplied.
        if job != {k: v for k, v in expected.items() if k in job or k not in ("fromComparison", "finishModelSha256")}:
            continue
        changed = False
        for source in state["components"][cid].get("dependsOn") or []:
            if source not in built:
                continue
            a, b = before.get(source), built[source]
            if a and a.get("sha256") == b["sha256"]:
                continue
            if not a or a.get("backend") != "procedural" or b.get("backend") != "procedural":
                changed = True
                break
            first, last = (inspection.read_recipe(source, draft, with_model=True) for draft in (a, b))
            if any(first.get(k) != last.get(k) for k in (first.keys() | last.keys()) - {"palette"}):
                changed = True
                break
        queue[cid] = {**expected, "synchronized": {"modelSha256": current["sha256"], "sheetSha256": sheet["sha256"],
                                                    "binding": sheet["binding"], "changedInput": changed}}


def _fulfill(state, queue, passed):
    """Only a verified GLB can retire the request. Changes to a named prerequisite still require a fit check."""
    from .. import dependencies

    covered = {cid for cid in passed if (queue.get(cid) or {}).get("synchronized")}
    if not covered:
        return
    changed = {cid for cid, job in queue.items() if job["stage"] == "shape"}
    stale = dependencies.affected(_needs(state), changed | {cid for cid in covered if queue[cid]["synchronized"]["changedInput"]})
    for cid in covered:
        if cid in stale:
            queue[cid] = _dependent((state.get("viewRequests") or {}).get(cid))
        else:
            del queue[cid]


def received_report(cid, given, report):
    """A pending child created before per-feature evidence may finish with only the angle verdict.

    Keep a genuine rejection. A positive old answer cannot certify the missing evidence. Ask another
    isolated reviewer about the same mesh and reference, without re-running any construction worker.
    """
    needed = given.get("requiredFeatures") or []
    if "featureProof" in report and not isinstance(report["featureProof"], dict):
        raise _missing(cid)
    previous = (report.get("featureProof") or {}).get("items", [])
    if needed and previous != needed:
        # A previous reviewer could have been given all the same details but no surface locator.
        # Recheck that exact older contract before retaining a rejection or requesting more evidence.
        legacy = [{k: v for k, v in item.items() if k != "surface"} for item in needed]
        if "featureProof" in report and previous not in (legacy, [i for i in needed if "surface" not in i]):
            raise _missing(cid)
        angles = checked_report(cid, {**given, "requiredFeatures": previous}, report)
        if not angles["passed"]:
            return report, angles
        key = f"features.{cid}"
        result = gates.wait_children([{"graph": "views", "key": key, "required": True,
                                       "title": given["component"].get("label") or cid,
                                       "input": {**given, "componentId": cid}}])
        if len(result) != 1 or result[0]["key"] != key or result[0]["status"] != "completed":
            raise _missing(cid)
        report = result[0].get("output") or {}
    return report, checked_report(cid, given, report)


def _confirm_wider_rework(state, built):
    """A manual mesh-only request authorizes a recheck, not subsequent design changes."""
    last = next((h for h in reversed(state.get("history") or []) if h.get("node") == "highpoly"), {})
    if not last.get("meshRepair") or last.get("channel") not in ("in_app", "desktop_os"):
        return
    items = []
    for cid, part in built.items():
        report = part["viewReview"]
        if cid not in last["meshRepair"] or not report["faults"] or (state.get("viewRetries") or {}).get(cid):
            continue
        items.append({"id": cid, "label": state["components"][cid]["label"], "status": "warning",
                      "imagePath": report["comparison"], "meta": {"audit": feedback(report["faults"])}})
    if items:
        gates.ask_person({
            "kind": "form_confirm", "title": tr("网格修复后逐角复核未通过"),
            "summary": tr("本次只要求修复网格。继续将按下列意见修改造型或材质并复查。"),
            "items": items, "assetId": None, "expiresAt": None,
            "options": [{"action": "approve", "label": tr("按复核意见返工"), "style": "primary"},
                        {"action": "abort", "label": tr("停止"), "style": "danger"}],
            "data": {"fields": []},
        })


def wait_views(state: State) -> dict:
    """The selected mesh after assembly-level material synchronization is the one reviewed."""
    ctx = gates.context()
    specs, early = [], []
    recorded = set(state.get("earlyViews") or [])
    for cid in state["viewBatch"]:
        if cid in recorded:
            early.append({"key": cid, "output": state["built"][cid].get("viewReview")})
            continue
        given = _assignment(state, cid)
        comp = given["component"]
        specs.append({"graph": "views", "key": cid, "title": comp.get("label") or cid,
                      "required": True, "input": given})
    results = [*early, *(gates.wait_children(specs) if specs else [])]
    expected = set(state["viewBatch"])
    if len(results) != len(expected) or {row["key"] for row in results} != expected:
        raise _missing(", ".join(state["viewBatch"]))
    queue = dict(state.get("workQueue") or {})
    attempts = dict(state.get("viewRetries") or {})
    built, reports = {}, {}
    for result in results:
        cid = result["key"]
        given = _assignment(state, cid)
        report, findings = received_report(cid, given, result.get("output") or {})
        if state.get("context"):
            reports[cid] = {**report, **findings}
            continue
        part = {**state["built"][cid], "viewReview": {**report, **findings, "binding": given["sheet"].get("binding")}}
        built[cid] = part
        faults = findings["faults"]
        if not faults:
            continue
        correction = feedback(faults)
        tried = attempts.get(cid, 0)
        if tried >= ctx.policy()["maxRework"] and not gates.retrying():
            raise Problem(422, tr("部件 {id} 返修 {n} 次后仍未通过四视图复核。{why}", id=cid, n=tried, why=correction),
                          code="WORKFLOW_VIEWS_MISMATCH")
        queue[cid] = _correction(state, cid, report, faults)
        attempts[cid] = tried + 1
    if state.get("context"):
        return {"editReports": reports, "viewBatch": []}
    _confirm_wider_rework(state, built)
    _fulfill(state, queue, {cid for cid, part in built.items() if part["viewReview"]["passed"]})
    if not queue:
        require_complete({**state, "built": {**(state.get("built") or {}), **built}})
    return {"built": built, "viewBatch": [], "earlyViews": [], "workQueue": queue, "viewRetries": attempts if queue else {},
            **({"finishComparisons": {}} if state.get("finishComparisons") else {}),
            **({"meshComparisons": {k: v for k, v in state["meshComparisons"].items()
                                    if k not in expected and (queue.get(k) or {}).get("stage") == "mesh"}}
               if state.get("meshComparisons") else {}),
            "rebuild": [cid for cid in queue if cid in state["built"]]}


def route_wait_views(state: State) -> str | None:
    if state.get("context"):
        return "check"
    return "wait_parts" if state.get("workQueue") else None
