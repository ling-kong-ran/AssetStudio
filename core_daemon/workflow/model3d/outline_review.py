"""Versioned foreground and placement evidence, independent of the box acceptance test."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ... import assembly_constraints as constraints
from ...i18n import tr
from ...store import Problem, file_digest


def has_alpha_mask(image):
    return (("A" in image.getbands() or "transparency" in image.info)
            and image.convert("RGBA").getchannel("A").getextrema()[0] < 250)


def foreground(image, *, measurement=None):
    from .blockout import ANALYSE_SIDE
    from ... import blueprint_vision

    k = min(1, ANALYSE_SIDE / max(image.size))
    size = tuple(max(2, round(d * k)) for d in image.size)
    if has_alpha_mask(image):
        if measurement is not None:
            raise ValueError("The foreground mask takes precedence over measurement.")
        alpha = image.convert("RGBA").getchannel("A")
        # Test before resampling. A blank alpha plane must never reveal hidden RGB.
        return np.asarray(alpha.resize(size, Image.Resampling.BOX)) >= 128, "alpha"
    small = image.convert("RGB").resize(size)
    mask = blueprint_vision._foreground_mask(small, is_ref=True).astype(bool)
    if measurement is not None:
        from .plan import _image_box

        if measurement.get("source") != "concept":
            raise ValueError('measurement.source must be "concept".')
        box = _image_box(measurement.get("region"), "measurement.region")
        x0, y0, x1, y1 = np.rint(np.array(box) * [*size, *size]).astype(int)
        mask[:y0] = mask[y1:] = False
        mask[:, :x0] = mask[:, x1:] = False
    return mask, "segmentation"


def measured_reference(state):
    """Keep the planner's frame throughout assembly. Never replace it with a different illustration on resume."""
    concept = Path(state.get("conceptPath") or "")
    measurement = state.get("measurement")
    if measurement is None:
        return concept
    try:
        info = state["blockout"]["foreground"]
        path = Path(info["measurementPath"])
        if (measurement != info["measurement"] or file_digest(concept) != measurement["conceptSha256"]
                or file_digest(path) != info["measurementSha256"] or file_digest(Path(info["path"])) != info["sha256"]):
            raise ValueError("measurement")
    except (KeyError, OSError, ValueError, TypeError) as exc:
        raise Problem(422, tr("粗模的镜头、摆放或前景已变化，请重新测量"), code="WORKFLOW_LAYOUT_MISMATCH") from exc
    return path


def save_mask(state, mask, kind, image, folder):
    path = folder / "foreground.png"
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)
    composite = image.convert("RGB").resize((mask.shape[1], mask.shape[0]))
    rgb = np.asarray(composite).copy()
    rgb[~mask] //= 4
    review = folder / "mask.png"
    Image.fromarray(rgb).save(review)
    source = state.get("foregroundEdit") or {}
    digest = file_digest(Path(state["conceptPath"]))
    scope = {}
    if (spec := state.get("measurement")) is not None:
        if source or spec.get("conceptSha256") != digest or kind != "segmentation":
            raise Problem(422, tr("粗模的镜头、摆放或前景已变化，请重新测量"), code="WORKFLOW_LAYOUT_MISMATCH")
        with Image.open(path) as data:
            rgba = image.convert("RGBA")
            rgba.putalpha(data.resize(rgba.size, Image.Resampling.NEAREST))
            selected = folder / "measured.png"
            rgba.save(selected)
        scope = {"measurement": spec, "measurementPath": str(selected), "measurementSha256": file_digest(selected)}
    return {**scope, "source": source.get("source", kind), "original": source.get("original", state["conceptPath"]),
            "version": source.get("version", 0), "path": str(path), "preview": str(review),
            "sha256": file_digest(path), "conceptSha256": digest, "originalSha256": source.get("originalSha256", digest),
            "size": list(composite.size), "originalSize": list(image.size),
            "scale": [a / b for a, b in zip(composite.size, image.size)]}


def compare_masks(expected, measured):
    """Chamfer distance in analysis pixels including boundaries of holes."""
    def distance(mask):
        inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0)
        edge = mask & ~inner.astype(bool)
        return edge, cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)

    shared = int(np.count_nonzero(expected & measured))
    either = int(np.count_nonzero(expected | measured))
    gap = None
    if expected.any() and measured.any():
        a, da = distance(expected)
        b, db = distance(measured)
        gap = round(float((da[b].mean() + db[a].mean()) / 2), 3)
    return {"iou": round(shared / either, 5) if either else None, "boundaryPx": gap,
            "missingPx": int(expected.sum()) - shared, "extraPx": int(measured.sum()) - shared}


def differences(expected, measured, path, shift=None):
    rgb = np.zeros((*expected.shape, 3), np.uint8)
    rgb[expected & measured] = (84, 107, 121)
    rgb[expected & ~measured] = (40, 186, 246)
    rgb[~expected & measured] = (251, 100, 67)
    if shift is not None:
        rgb[shift] = (255, 205, 40)
    Image.fromarray(rgb).save(path)
    return compare_masks(expected, measured)


def measure(state, mask, placements, deviations, camera, folder):
    from . import blockout as bo
    from .assemble import _placement_pivot

    parts = {p["componentId"]: state["components"][p["componentId"]] for p in placements}
    rows = {r["id"]: r for r in deviations}
    h, w = mask.shape
    projected = bo.project_boxes(camera, placements) * [w, h]
    union = np.zeros_like(mask)
    shifted = np.zeros_like(mask)
    report = []
    for p, corners in zip(placements, projected):
        component = parts[p["componentId"]]
        each = np.zeros_like(mask, dtype=np.uint8)
        cv2.fillConvexPoly(each, cv2.convexHull(np.rint(corners * 8).astype(np.int32)), 1, shift=3)
        actual = each.astype(bool)
        union |= actual
        row = {**p, **rows.get(p["id"], {})}
        for key in ("imageBox", "centerYUp", "sizeYUp"):
            if key in row:
                row[key] = list(map(float, row[key]))
        if p.get("imageBox"):
            # A visible rectangle is not a part segmentation. Restrict foreground
            # to its declared window and label the resulting comparison as such.
            x0, y0, x1, y1 = np.rint(np.array(p["imageBox"]) * [w, h, w, h]).astype(int)
            target = np.zeros_like(mask)
            target[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
            row["window"] = compare_masks(target, actual)
            if row["shift"] > bo.THRESHOLDS["PART_SHIFT"]:
                start = np.rint(corners.mean(axis=0)).astype(int)
                end = ((x0 + x1) // 2, (y0 + y1) // 2)
                cv2.arrowedLine(shifted.view(np.uint8), tuple(start), end, 1, 2)
        if component.get("joint"):
            hosts = constraints.parent_choices(parts, component, p)
            row.update(joint=component["joint"], pivotYUp=_placement_pivot(component, p),
                       axis=constraints.joint_axis(component, p),
                       gapsM={q["id"]: round(constraints.signed_gap(p, q), 6) for q in hosts})
        report.append(row)
    path = folder / "difference.png"
    return {"placements": report, "differencePath": str(path), "box": differences(mask, union, path, shifted),
            "limits": {"iou": bo.THRESHOLDS["IOU_PASS"], "shift": bo.THRESHOLDS["PART_SHIFT"],
                       "ratio": bo.THRESHOLDS["PART_SCALE"],
                       "gapM": constraints.bearing_tolerance(state["targetLength"]) if state.get("targetLength") else None}}


def requires_repair(b):
    return bool(b.get("structural") or (b.get("layout") or {}).get("blockers") or b.get("maskError"))


def _points(points):
    if not isinstance(points, list) or not points:
        raise ValueError("points")
    for pair in points:
        if not isinstance(pair, list) or len(pair) != 2 or not all(
            type(v) in (int, float) and 0 <= v <= 1 for v in pair
        ):
            raise ValueError("points [x, y] ∈ [0, 1]")
    return points


def _paint(state, strokes, folder):
    from .state import concept_context

    concept_context(state)
    info = state["blockout"]["foreground"]
    original = Path(info["original"])
    path = Path(info["path"])
    if (file_digest(path) != info["sha256"] or file_digest(Path(state["conceptPath"])) != info["conceptSha256"]
            or file_digest(original) != info["originalSha256"]):
        raise ValueError("SHA-256")
    with Image.open(original) as im:
        rgba = im.convert("RGBA")
    with Image.open(path) as im:
        edited = im.convert("L")
    draw = ImageDraw.Draw(edited)
    w, h = edited.size
    for stroke in strokes:
        if not isinstance(stroke, dict) or set(stroke) != {"include", "points", "radius"}:
            raise ValueError("include, points, radius")
        r = stroke["radius"]
        if type(r) not in (float, int) or not 0 < r <= 1 or type(stroke["include"]) is not bool:
            raise ValueError("radius ∈ (0, 1], include ∈ {true, false}")
        radius = max(1, round(r * min(w, h)))
        points = [(round(x * (w - 1)), round(y * (h - 1))) for x, y in _points(stroke["points"])]
        fill = 255 if stroke["include"] else 0
        draw.line(points, fill, width=2 * radius + 1, joint="curve")
        for x, y in (points[0], points[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill)
    if edited.getextrema() != (0, 255):
        raise ValueError("0 < foreground < 100%")
    rgba.putalpha(edited.resize(rgba.size, Image.Resampling.NEAREST))
    concept = folder / "masked.png"
    rgba.save(concept)
    edited_sha = file_digest(concept)
    update = {"conceptPath": str(concept), "measurement": None,
              "foregroundEdit": {"source": info["source"], "original": str(original),
                                 "originalSha256": info["originalSha256"], "version": info["version"] + 1, "strokes": strokes}}
    if source := state.get("conceptSource"):
        update["conceptSource"] = {**source, "maskedFrom": info["originalSha256"], "sha256": edited_sha}
    if design := state.get("modulePlan"):
        update["modulePlan"] = {**design, "conceptSha256": edited_sha}
    return update


def _correct(state, form, ctx):
    from . import plan, sheets, view_placement
    from .assemble import _placement_pivot

    if not isinstance(form, dict) or set(form) - {"placement", "joint", "strokes"}:
        raise ValueError("placement, joint, strokes")
    strokes = form.get("strokes", [])
    if not isinstance(strokes, list) or not (strokes or form.get("placement")):
        raise ValueError("strokes / placement")
    parts = {cid: state["components"][cid] for cid in state["order"]}
    if "placement" in form:
        patch = form["placement"]
        fields = {"id", "centerYUp", "sizeYUp", "rotationXDeg", "rotationYDeg", "rotationZDeg", "jointParent"}
        if not isinstance(patch, dict) or set(patch) - fields or "id" not in patch:
            raise ValueError(sorted(fields))
        matches = [(cid, p) for cid, c in parts.items() for p in c["placements"] if p["id"] == patch["id"]]
        if len(matches) != 1:
            raise ValueError(f"placement.id = {patch['id']}")
        cid, item = matches[0]
        comp = parts[cid]
        new = {**item, **patch}
        if new.get("jointParent") == "":
            new.pop("jointParent")
        plan._placement(new, cid, 0)
        updated = {**comp, "placements": [new if p is item else p for p in comp["placements"]]}
        if "joint" in form:
            joint = form["joint"]
            if joint is not None:
                if not isinstance(joint, dict) or set(joint) - {"parent", "type", "axis", "origin", "range", "asked"}:
                    raise ValueError("parent, type, axis, origin, range, asked")
                joint = plan._joint(joint, cid)
            else:
                updated["placements"] = [{k: v for k, v in p.items() if k != "jointParent"}
                                         for p in updated["placements"]]
            updated["joint"] = joint
        elif item is comp["placements"][0] and (comp.get("joint") or {}).get("origin") is not None:
            updated["joint"] = {**comp["joint"], "origin": _placement_pivot(comp, new)}
        parts[cid] = updated
        plan.check_fit({k: state["components"][k] for k in parts}, parts, state["targetLength"])
        constraints.validate_parents(parts)
    elif "joint" in form:
        raise ValueError("placement.id")
    update = _paint(state, strokes, ctx.new_dir()) if strokes else {}
    drawings, drop = plan.invalidated(state, parts, state.get("modulePlan"), new_concept=bool(strokes))
    # Keep only valid siblings. An interrupted first build may not have produced all of them yet.
    retained = state.get("built") or {}
    pending = [k for k in state["order"] if k in drop or not retained.get(k)]
    changed = {k: v for k, v in parts.items() if k in drop or v != state["components"][k]}
    kept = {k: v for k, v in changed.items() if k not in drop and k in retained}
    links = view_placement.record(state, kept)
    update.update(components={k: {**v, "cropPath": None} if k in drawings else v for k, v in changed.items()},
                  built=drop, sheets=drawings, projectionSeeds={} if strokes else sheets.projection_seeds(state, drawings),
                  rebuild=pending if retained else [], buildFrom="shape", buildFromByPart={}, buildFeedback={},
                  inspectionVersions=[], assembly={}, interfaces={}, renders={}, verdict={},
                  manifestPath=None, redraw=list(drawings), layoutPrior=None, bestAssembly={},
                  workQueue={}, viewBatch=[], viewRetries={},
                  history=[{"node": "blockout", "decision": "correct", "invalidated": list(drop),
                            **({"reusedPlacements": list(kept)} if kept else {}), **links}])
    return update


def correct(state, decision, ctx):
    try:
        return _correct(state, decision.get("formValues"), ctx)
    except (OSError, TypeError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
        raise Problem(422, tr("粗模校正无效：{reason}", reason=str(exc)), code="WORKFLOW_BAD_INPUT") from exc
