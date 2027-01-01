"""The drawing child graph: draw, sheetcheck, blueprint (one component per run), and the hidden node that waits for it."""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from ... import ai, component_inspection, component_sheets, fidelity, turnaround
from ...i18n import tr
from ...store import Problem
from .. import gates, inputs, pictures
from ..types import ChildSpec, InterruptRequest, ResumeDecision, State
from . import sheet_camera
from .plan import BACKEND_IDS, _drawing_inputs, _file_sha, builder_meta, expected_builder, reference_ref, representative, size_text
from .state import CONCEPT_INPUTS, DRAWING_CHOICE, concept_context, drawing_method, modelling_brief

CROP_MARGIN = 0.12
CROP_MIN_SIDE = 768
CROP_MAX_SIDE = 2048
STATUSES = ("yes", "no", "unsure")
DETAIL_STATUSES = (*STATUSES, "surface")  # "surface": formed as asked, its finish is not among those a projection is drawn with


def max_rework() -> int:
    return gates.context().policy()["maxRework"]


# ---------------------------------------------------------------- draw


def size_of(component: dict[str, Any]) -> list[float]:
    """Use the same real instance as the contract, even when copies differ in proportion."""
    from .plan import _numbers

    try:
        size = _numbers(representative(component)["sizeYUp"], 3, "sizeYUp")
        if min(size) <= 0:
            raise ValueError("sizeYUp")
        return size
    except (KeyError, ValueError, TypeError) as exc:
        raise Problem(422, tr("绘制四视图需要部件 {id} 的实际尺寸 sizeYUp", id=component["id"]), code="WORKFLOW_BAD_INPUT") from exc


def _crop_box(component: dict[str, Any]) -> list[float] | None:
    return component.get("cropBox") or (
        representative(component).get("imageBox") if component.get("placements") else None
    )


def crop_part(concept: Path, box: list[float], folder: Path) -> Path:
    """Enlarged crop of one part from the concept image, with a margin so that edges are not cut."""
    with Image.open(concept) as im:
        image = im.convert("RGB")
    width, height = image.size
    left, top, right, bottom = box
    pad_x, pad_y = (right - left) * CROP_MARGIN, (bottom - top) * CROP_MARGIN
    region = (
        int(max(0.0, left - pad_x) * width), int(max(0.0, top - pad_y) * height),
        math.ceil(min(1.0, right + pad_x) * width), math.ceil(min(1.0, bottom + pad_y) * height),
    )
    piece = image.crop(region)
    scale = min(CROP_MAX_SIDE / max(piece.size), CROP_MIN_SIDE / min(piece.size))
    if scale > 1.0:
        piece = piece.resize((round(piece.width * scale), round(piece.height * scale)), Image.Resampling.LANCZOS)
    target = folder / "crop.png"
    piece.save(target)
    return target


def _details(component: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(d.strip() for d in component.get("details") or [] if d.strip()))


def _summary(check: dict[str, Any]) -> dict[str, Any]:
    reasons = [component_sheets._failure_reason(check)] if check.get("requiresRegeneration") else []
    reasons += [i["message"] for i in (check.get("projection") or {}).get("issues", [])]
    reasons += [i["message"] for i in (check.get("landmarks") or {}).get("issues", [])]
    return {
        "ok": check.get("requiresRegeneration") is False, "verdict": check.get("verdict"),
        "reasons": [r for r in reasons if r], "geometryCeiling": check.get("geometryCeiling"),
        "worstView": check.get("worstView"),
        "projection": (check.get("projection") or {}).get("views"),
        "similarViews": (check.get("isolation") or {}).get("similarViewPairs", []),
        "aspectErrorPct": check.get("crossViewAspectErrorPct"),
    }


def warn_undrawn(ctx: Any, state: State) -> None:
    """Only picture drawings require an image channel."""
    if not state.get("sheetPath") and pictures.drawer(ctx) is None:
        ctx.log(tr("没有可用的生图渠道。画四视图时可以投影独立草稿，使用图像模型需在「AI 渠道」配置生图渠道。"))


def ask_picture(
    ctx: Any, state: State, task: str, prompt: str, refs: list[Path], check: Callable[[bytes], Any]
) -> Any:
    """One picture of this part that `check` accepts, as `ai.draw` returns it."""
    ctx.check_cancelled()
    drawn = ai.draw(ctx, prompt, task=task, references=refs, check=check)
    pictures.warn(ctx, ai.task_for(ctx, task), drawn.warning, componentId=state["component"]["id"])
    return drawn


def _registration(comp):
    """Only declared projections and mounts are correspondences."""
    facts = {k: comp[k] for k in ("id", "joint", "mountOn", "inferred") if comp.get(k)}
    x, y, z = size_of(comp)
    facts["drawingEnvelope"] = {"sizeYUp": [x, y, z], "unit": "metre", "includesProtrusions": True,
                                "orthographicWidthHeight": {"top": [x, z], "front": [x, y], "right": [z, y]}}
    facts["instances"] = [{k: p[k] for k in ("id", "imageBox", "centerYUp", "sizeYUp", "rotationYDeg",
                                             "rotationXDeg", "rotationZDeg", "mirrorX", "jointParent") if k in p}
                          for p in comp.get("placements") or []]
    return ("\nsizeYUp is the full local exterior envelope in metres, including projecting features. It is measured between "
            "the outermost surfaces along each axis. Individual dimensions in the description and details apply only to "
            "the geometry they identify. The height of relief above its base can differ from the amount beyond adjacent surfaces. "
            "\nThe instances of this part in the model, for its relative scale, axis, visible landmarks and declared interfaces. "
            "An imageBox belongs to its own copy only. Visible concept features are in the placed frame; the sheet is in local axes. "
            "Where the concept is occluded, check the stated design and agreement across the four views. "
            "Placements (metres, Y up): " + json.dumps(facts, ensure_ascii=False))


def _sheet_prompt(comp: dict[str, Any], description: str, concept: Path, cropped: bool) -> str:
    x, y, z = size_of(comp)
    text = (f"{comp.get('label') or comp['id']} - {description}. Details: {'; '.join(_details(comp))}. "
            f"Complete outer dimensions in metres (width, height, depth): {[x, y, z]}. Width to height of the outline: top view {x / z:.2f}, "
            f"front view {x / y:.2f}, right view {z / y:.2f}. These numbers are for you and are not part of the picture.")
    if cropped:
        text += " The second reference is an enlarged crop of this part."
    return component_sheets.sheet_prompt(text, background=turnaround.key_colour(concept), top_front="down")


def _checked(comp: dict[str, Any], picture: Path, source: Path, views: dict[str, Any], out: Path) -> dict[str, Any]:
    """The drawing as a sheet, with the program's findings about it. ValueError when it is no four-view sheet of its own."""
    row: dict[str, Any] = {"warnings": []}
    component_sheets._ingest_agent_sheet(row, {
        "description": str(comp.get("description") or ""), "details": _details(comp), "size_y_up": size_of(comp),
        "top_front": "down", "sheet_path": str(picture),
    }, _file_sha(source), views, out)
    return {"path": row["sheetPath"], "sha256": row["sheetSha256"], "check": _summary(row["check"])}


def binding(comp: dict[str, Any], source: str) -> str:
    """The drawing belongs to a part type, independent of its number of copies and world placement."""
    sizes, *fields = _drawing_inputs(comp)
    data = [comp["id"], source, sorted(sizes), *fields]
    if "editSource" in comp:
        data.append(comp["editSource"])
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _owner(state):
    """Only dimensions and instance transforms can vary on a local reprojection."""
    comp, source = state["component"], _source(state)
    _, _, *fields = _drawing_inputs(comp)
    intent = [comp["id"], source, fields, comp.get("editSource"), comp.get("mountOn"), comp.get("dependsOn"),
              state.get("prompt"), state.get("design"), state.get("measurement"), state.get("pictures"),
              (state.get("before") or {}).get("sha256"),
              _file_sha(Path(state["sheetPath"])) if state.get("sheetPath") else None]
    return {"componentId": comp["id"], "binding": binding(comp, source),
            "intent": hashlib.sha256(json.dumps(intent, sort_keys=True, ensure_ascii=False).encode()).hexdigest()}


def _same_operations(state, recipe, owner):
    """Only a fresh projection may reuse the operations across a change of material parameters."""
    if recipe["intent"] == owner["intent"]:
        return True
    design = state.get("design") or {}
    palette = design.get("palette")
    if not palette or palette.keys() != recipe["palette"].keys():
        return False
    # Reconstruct the archived assignment, preserving the current brief, references,
    # dependencies, finish IDs and style. The new render uses the current palette.
    archived = {**state, "design": {**design, "palette": recipe["palette"]}}
    return recipe["intent"] == _owner(archived)["intent"]


def projection_seeds(state, changed):
    """Keep only checked sources. They cannot satisfy pending_sheets or release a build."""
    seeds = {}
    for cid in changed:
        sheet = (state.get("sheets") or {}).get(cid)
        comp = (state.get("components") or {}).get(cid)
        if (sheet and comp and "draftSource" in sheet and accepted(sheet, comp, _source(state))):
            _verify_file(sheet, cid)
            seeds[cid] = sheet
    return seeds


def _whole(state: State, paths: list[Path]) -> str:
    if not state.get("sheetPath"):
        return ""
    paths.append(Path(state["sheetPath"]))
    return f" Reference {len(paths)} is the person's sheet of the whole assembly. Only the assigned part belongs in this drawing."


def _method(comp, previous):
    """Pre-selection checkpoints were scheduled on the picture channel. Never reinterpret a supplied method."""
    verdict = previous.get("verdict") or {}
    if previous.get("feedback") and "drawingMethod" in verdict:
        return drawing_method(verdict["drawingMethod"])
    if "drawingMethod" in previous:
        return drawing_method(previous["drawingMethod"])
    return drawing_method(comp["drawingMethod"]) if "drawingMethod" in comp else "picture"


def _design(state):
    return "\nCommon design and assigned finishes: " + json.dumps(state["design"], ensure_ascii=False) if state.get("design") else ""


def _supplement(ctx, state, sheet, requested, folder, crop):
    """Draw one image per requested camera. Inspect it again alongside the four-panel board."""
    comp = state["component"]
    cid = comp["id"]
    extras = dict(sheet.get("extraViews", {}))
    for key in requested:
        _verify_file(sheet, cid)
        az, el = sheet_camera.EXTRA[key]
        refs = [Path(sheet["path"]), Path(state["conceptPath"])]
        text = (f"Draw one additional orthographic view of one instance of the part shown in reference 1. "
                f"Reference 1 is its four-view board (oblique, top, front, right). Reference 2 shows the whole asset. "
                f"The camera is {key}: azimuth {az} degrees from local +Z toward +X, elevation {el} degrees "
                "from the horizon. Local up is +Y. At elevation -90°, +Z is up on screen. "
                "The finished model will be rendered from the same camera. "
                "Only the part belongs in the drawing. A single background colour separates its silhouette. "
                f"Local width, height and depth in metres: {size_of(comp)}. {comp.get('description') or ''}. "
                f"Details: {json.dumps(_details(comp), ensure_ascii=False)}."
                + _registration(comp) + _design(state) + modelling_brief(state))
        if crop:
            refs.append(crop)
            text += f" Reference {len(refs)} is the enlarged concept region."
        if before := state.get("before"):
            _verify_file(before, cid)
            refs.append(Path(before["path"]))
            text += f" Reference {len(refs)} shows this part before the requested edit."
        if state.get("sheetPath") and Path(state["sheetPath"]) != refs[0]:
            text += _whole(state, refs)
        if feedback := (state.get("sheet") or {}).get("feedback"):
            text += "\nPrevious findings: " + feedback
        text += inputs.add_to_drawing(ctx.store, state.get("pictures"), refs)

        def check(data, key=key):
            path = folder / f"projection_{key}.png"
            try:
                with Image.open(io.BytesIO(data)) as image:
                    image.save(path)
                digest = _file_sha(path)
                _, mask = fidelity.load_view(path, is_ref=True)
                if not mask.any() or digest == sheet["sha256"]:
                    raise ValueError(tr("需要单独绘制的补充视角：{camera}", camera=component_inspection._views(all_axes=True)[key]))
                return {"path": str(path), "sha256": digest, "drawingMethod": "picture"}
            except OSError as exc:
                raise ValueError(tr("无法读取补充视图：{error}", error=exc)) from exc

        drawn = ask_picture(ctx, state, f"sheet:{cid}:{sheet['attempts']}:{key}:{sheet['sha256']}", text, refs, check)
        extras[key] = drawn.checked
        ctx.log(tr("{id} 的补充视图 · {camera}", id=cid, camera=component_inspection._views(all_axes=True)[key]),
                picture=Path(drawn.checked["path"]))
    updated = {**sheet, "extraViews": extras}
    _verify_file(updated, cid)
    return updated


def _preserved(previous, comp, base, requested):
    if (not previous.get("path") or not requested or (previous.get("check") or {}).get("ok") is not True
            or not sheet_camera.can_keep(previous.get("verdict") or {})):
        raise Problem(422, tr("部件 {id} 的四个规定视角还不能复用，请核对图纸", id=comp["id"]),
                      code="WORKFLOW_SHEET_UNVERIFIED")
    retain = ("componentId", "binding", "given", "path", "sha256", "check", "drawingMethod", "draftSha256",
              "draftSource", "extraViews")
    current = {**base, **{key: previous[key] for key in retain if key in previous}}
    if "drawingMethod" not in current and not current.get("given"):
        # Before independent projection was available, generated drawings only came from the picture channel.
        current["drawingMethod"] = "picture"
    return current


def _changed_regions(before, after):
    """Bounds of actual pixel differences on the original projection grid, including extra cameras."""
    def region(first, last):
        if first.size != last.size:
            return [0, 0, 1, 1]
        box = ImageChops.difference(first.convert("RGB"), last.convert("RGB")).getbbox()
        return [p / n for p, n in zip(box, first.size * 2, strict=True)] if box else None

    with Image.open(before["path"]) as a, Image.open(after["path"]) as b:
        regions = {
            view: region(a.crop(old), b.crop(new))
            for view, old, new in zip(component_sheets.VIEWS, component_sheets.fixed_quadrants(*a.size).values(),
                                      component_sheets.fixed_quadrants(*b.size).values(), strict=True)
        }
    for view, row in after.get("extraViews", {}).items():
        previous = before.get("extraViews", {}).get(view)
        if previous:
            with Image.open(previous["path"]) as a, Image.open(row["path"]) as b:
                regions[view] = region(a, b)
        else:
            regions[view] = [0, 0, 1, 1]
    return regions


def draw(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    comp = state["component"]
    if not state.get("conceptPath"):
        raise Problem(422, tr("画四视图需要一张概念图"), code="WORKFLOW_NO_CONCEPT")
    brief = modelling_brief(state)
    concept, box, folder = Path(state["conceptPath"]), _crop_box(comp), ctx.new_dir()
    crop = crop_part(concept, box, folder) if box else None
    round_no = int(state.get("round") or 0) + 1
    base = {"attempts": round_no, "feedback": None, "cropPath": str(crop) if crop else None}
    previous = state.get("sheet") or {}
    feedback = previous.get("feedback")
    draft = Path(previous["path"]) if feedback and previous.get("path") else None
    selected = previous.get("redrawViews") if draft else None
    if draft:
        _verify_file(previous, comp["id"])
        if (previous.get("componentId") != comp["id"] or previous.get("binding") != binding(comp, _file_sha(concept))
                or (selected and selected != sheet_camera.corrections(previous))):
            raise Problem(422, tr("部件 {id} 的四视图与当前设计不符，请重新生成", id=comp["id"]), code="WORKFLOW_SHEET_UNVERIFIED")
    description = str(comp.get("description") or comp.get("label") or comp["id"])
    if feedback:
        description += f". Fix from the last drawing: {feedback}"
    source = crop or concept
    # Matching the whole concept is expected only when the plan explicitly assigns its entirety.
    # The byte check, independent cameras, part isolation and full blueprint review still apply.
    views = {} if state.get("wholeAsset") else component_sheets._load_source(source, "concept")
    if before := state.get("before"):
        _verify_file(before, comp["id"])
    method = _method(comp, previous)
    response = previous.get("verdict") or {}
    requested = sheet_camera.extra_angles(response.get("extraViews", []))
    existing = (*previous.get("extraViews", {}), *previous.get("awaitingViews", []))
    keep = previous.get("keepPanels") is True
    if keep:
        requested = tuple(key for key in requested if key not in previous.get("extraViews", {}))
    # An older checkpoint may already have passed the rework decision and then failed at the picture request.
    # Only an explicit retry of that draw can revisit the method without waiting for another blueprint.
    retry_draw = method == "picture" and gates.retrying()
    unavailable = bool(state.get("missingChannel") and round_no == 1 and not pictures.drawer(ctx))
    if method == "projection" or previous.get("chooseMethod") or retry_draw or unavailable:
        from . import drawing_draft

        files, given = drawing_draft.references(ctx, state, crop, draft, _registration(comp), brief)
        size = size_of(comp)
        given += f"\nDeclared dimensions [width, height, depth] in metres: {size}."
        if previous.get("chooseMethod") or retry_draw or unavailable:
            choice = drawing_draft.choose(ctx, files, given, response, drawing_failed=retry_draw, unavailable=unavailable)
            method = choice["drawingMethod"]
            keep = choice.get("keepPanels") is True
            requested = sheet_camera.extra_angles(choice.get("extraViews", []))
            # Earlier checkpoints can lack this choice. Only now can we tell which unseen details
            # will receive a separate camera in addition to the localized corrections.
            selected = sheet_camera.corrections(previous, requested=requested)
        if method == "projection":
            def inspect(path):
                digest, result = component_sheets.check_independent_sheet(
                    path, {"size_y_up": size, "top_front": "down"}, _file_sha(source), views,
                )
                return {"path": str(path), "sha256": digest, "check": _summary(result)}

            retained = _preserved(previous, comp, base, requested) if keep else None
            owner = _owner(state)
            original = state.get("projectionSeed") if round_no == 1 else None
            seed = None
            if original:
                if "draftSource" not in original or not verified(original, comp):
                    raise Problem(422, tr("部件 {id} 的四视图未完成复核，请重做四视图", id=comp["id"]),
                                  code="WORKFLOW_SHEET_UNVERIFIED")
            start = original or previous
            if "draftSource" in start:
                recipe = _verify_file(start, comp["id"])
                if original:
                    existing = tuple(original.get("extraViews", {}))
                if recipe["intent"] == owner["intent"] or (original and _same_operations(state, recipe, owner)):
                    seed = recipe
                elif original:
                    raise Problem(422, tr("部件 {id} 的四视图与当前设计不符，请重新生成", id=comp["id"]),
                                  code="WORKFLOW_SHEET_UNVERIFIED")
            proposal = None
            if (seed and draft and not original and not keep and not gates.retrying()
                    and previous.get("applyShapePatch") and response.get("accept") is False
                    and response.get("drawingMethod") == "projection"
                    and response.get("shapeSourceSha256") == previous["draftSource"]["sha256"]
                    and seed["size"] == size):
                proposal = response["shapePatch"]
            data = drawing_draft.draw(ctx, files, given, size, (state.get("design") or {}).get("palette"),
                                      folder / "sheet.png", inspect,
                                      requested if keep else tuple(dict.fromkeys([*existing, *requested])),
                                      owner=owner, only_extra=keep, seed=seed, resize=bool(original), proposal=proposal)
            if original:
                _verify_file(original, comp["id"])
            if owner != _owner(state):
                raise Problem(422, tr("部件 {id} 的四视图与当前设计不符，请重新生成", id=comp["id"]),
                              code="WORKFLOW_SHEET_UNVERIFIED")
            if not keep:
                ctx.log(tr("{id} 的四视图已投影，已保存可编辑的三维草稿。", id=comp["id"]), picture=Path(data["path"]))
            for key, item in data.get("extraViews", {}).items():
                ctx.log(tr("{id} 的补充投影 · {camera}", id=comp["id"], camera=component_inspection._views(all_axes=True)[key]),
                        picture=Path(item["path"]))
            if draft:
                _verify_file(previous, comp["id"])
            if before:
                _verify_file(before, comp["id"])
            if retained:
                retained["extraViews"] = {**retained.get("extraViews", {}), **data["extraViews"]}
                _verify_file(retained, comp["id"])
                return {"sheet": retained, "round": round_no}
            if data.pop("appliedShapePatch", False):
                data["revisionEvidence"] = {
                    "owner": owner, "source": previous["sha256"], "target": data["draftSource"]["sha256"],
                    "regions": _changed_regions(previous, data), "details": response["details"],
                    "issues": [*response["issues"], *response["unsure"]],
                }
            return {"sheet": {**base, **data, "componentId": comp["id"], "drawingMethod": method,
                              "binding": owner["binding"]}, "round": round_no}
    if keep:
        current = _preserved(previous, comp, base, requested)
        return {"sheet": _supplement(ctx, state, current, requested, folder, crop), "round": round_no}
    if previous.get("drawingMethod") == "projection":
        # Replacing a subset with pixels from a different method loses the original scale and provenance.
        selected = None

    def check(data: bytes) -> dict[str, Any]:
        picture = folder / "drawn.png"
        picture.write_bytes(data)
        try:
            if selected:
                _verify_file(previous, comp["id"])
                with Image.open(picture) as image:
                    changed = component_sheets.update_views(draft, image, selected)
                changed.save(picture)
                component_sheets._check_locked_views(draft, picture, selected)
            return _checked(comp, picture, source, views, folder / "sheet.png")
        except (Problem, ValueError, OSError) as exc:
            raise Problem(502, tr("画 {id} 的四视图失败：{errors}", id=comp["id"], errors=exc), code="WORKFLOW_DRAW_FAILED") from exc

    refs = [concept, *([crop] if crop else [])]
    prompt = _sheet_prompt(comp, description, concept, bool(crop)) + brief + _registration(comp) + _design(state) + _whole(state, refs)
    if state.get("wholeAsset"):
        prompt += " The assigned unit is the entire subject of this design."
    if before:
        refs.append(Path(before["path"]))
        prompt += f" Reference {len(refs)} is the same component before editing. Draw the requested changes."
    if draft:
        refs.append(draft)
        prompt += f" Reference {len(refs)} is the last drawing of this sheet, which was refused for the reasons above. Change what they name and keep the rest."
        for key, item in previous.get("extraViews", {}).items():
            refs.append(Path(item["path"]))
            prompt += f" Reference {len(refs)} is the supplementary {key} view of that refused design."
    guide = folder / "cameras.png"
    calibrated = sheet_camera.sources(previous)
    projection = draft if len(calibrated) >= 2 else None
    try:
        sheet_camera.frame(size_of(comp), guide, draft=projection, sources=calibrated)
    except Problem as exc:
        if exc.code != "WORKFLOW_HULL_UNAVAILABLE":
            raise
        ctx.log(tr("{why} 将重新绘制整张图，使用设计尺寸的相机框架。", why=str(exc)), level="notice")
        projection, selected = None, None
        sheet_camera.frame(size_of(comp), guide)
    if draft:
        _verify_file(previous, comp["id"])
    refs.append(guide)
    prompt += (f" Reference {len(refs)} is a camera diagram. It projects the declared local bounds at the same scale in "
               "the four required orthographic cameras. The frame, axes and labels are measurements, not part of the object.")
    if projection and len(calibrated) == 2:
        missing = next(k for k in sheet_camera.ORTHO if k not in calibrated)
        prompt += (f" The diagram fits the previous {' and '.join(calibrated)} drawings to the target dimensions. "
                   f"The ochre region in {missing} is the outer bound implied by these two silhouettes, not surface detail. "
                   "The rejected view was not used to derive it.")
        ctx.log(tr("{id} 的相机参考中，黄色区域是另外两个正交视图允许的最大外形。", id=comp["id"]), picture=guide)
    elif projection:
        prompt += (" The diagram fits the previous top, front and right drawings to the target dimensions. Its upper left "
                   "is a reconstruction at the required camera angle from those three silhouettes. It indicates landmark "
                   "positions and foreshortening. It cannot recover hidden surfaces, seams or fine details.")
        ctx.log(tr("{id} 的斜视角由上一版三个正交轮廓推算，仅作为相机参照。", id=comp["id"]), picture=guide)
    if selected:
        prompt += (f" Only these cells will be replaced from your complete 2x2 sheet: {', '.join(selected)}. "
                   "Other cells will retain their previous pixels, scale and background.")
    if requested:
        prompt += (f" The following additional cameras are drawn separately: {', '.join(requested)}. "
                   "This picture contains only the four specified views.")
    prompt += inputs.add_to_drawing(ctx.store, state.get("pictures"), refs)
    drawn = ask_picture(ctx, state, f"sheet:{comp['id']}:{round_no}", prompt, refs, check)
    current = {**base, **drawn.checked, "componentId": comp["id"], "drawingMethod": method,
               "binding": binding(comp, _source(state))}
    if selected:
        _verify_file(previous, comp["id"])
        retained = {key: item for key, item in previous.get("extraViews", {}).items()
                    if key not in requested and response["copies"][key] == 1 and response["cameras"][key]["status"] == "yes"}
        if retained:
            current["extraViews"] = retained
            existing = tuple(key for key in existing if key not in retained)
    wanted = tuple(dict.fromkeys([*existing, *requested]))
    if wanted:
        if current["check"]["ok"]:
            current = _supplement(ctx, state, current, wanted, folder, crop)
        else:
            current["awaitingViews"] = list(wanted)
    return {"sheet": current, "round": round_no}


# ---------------------------------------------------------------- sheetcheck


def sheetcheck(state: State) -> dict[str, Any]:
    sheet = dict(state.get("sheet") or {})
    _verify_file(sheet, state["component"]["id"])
    if (sheet.get("check") or {}).get("ok") is None:
        try:
            check = _summary(component_sheets._sheet_check(
                Path(sheet["path"]), size_y_up=size_of(state["component"]), top_front="down",
            ))
        except ValueError as exc:
            check = {"ok": False, "verdict": "regenerate", "reasons": [str(exc)]}
        sheet["check"] = check
    _verify_file(sheet, state["component"]["id"])
    return {"sheet": sheet}


def _sheet_item(state: State) -> dict[str, Any]:
    comp, sheet = state.get("component") or {}, state.get("sheet") or {}
    verdict = sheet.get("verdict") or {}
    check = sheet.get("check") or {}
    bad = check.get("ok") is not True or (bool(verdict) and not _confirmed(verdict, sheet, comp))
    warnings = [tr("图面检查：{what}", what=r) for r in check.get("reasons") or []]
    warnings += [tr("核对图纸：{what}", what=r) for r in verdict.get("issues") or []]
    warnings += [tr("不确定：{what}", what=r) for r in verdict.get("unsure") or []]
    image = reference_ref(sheet.get("path"))
    views = []
    if sheet.get("extraViews"):
        views.append({"label": tr("四视图"), "path": image})
        views.extend({"label": _extra_title(key, row), "path": reference_ref(row["path"])}
                     for key, row in sheet["extraViews"].items())
    return {
        "id": comp.get("id", ""), "label": comp.get("label") or comp.get("id", ""),
        "imagePath": sheet.get("path") or "", "imageUrl": image or "",
        "status": "error" if bad else ("warning" if warnings else "pending"),
        "meta": {"size": size_text([representative(comp)] if comp.get("placements") else []), "qty": len(comp.get("placements") or []),
                 "warnings": warnings, "attempts": sheet.get("attempts"), "drawingMethod": sheet.get("drawingMethod"),
                 **({"views": views} if views else {}),
                 **({"issues": [{"what": text, "level": "failed"} for text in dict.fromkeys(warnings)]} if warnings else {}),
                 **builder_meta(comp)},
        "editableFields": {"backend": expected_builder(comp)},
    }


def _extra_title(key, row):
    view = component_inspection._views(all_axes=True)[key]
    if row.get("drawingMethod") == "projection":
        return tr("{view}（独立投影）", view=view)
    if row.get("drawingMethod") == "picture":
        return tr("{view}（图像绘制）", view=view)
    return view


def review_sheetcheck(state: State) -> InterruptRequest:
    return _review(state, tr("图面检查没有通过，请看一下"))


def judge_sheetcheck(state: State) -> ResumeDecision:
    return _judge(state, review=False)


def _confirmed(verdict: dict[str, Any], sheet: dict, comp: dict | None = None) -> bool:
    """A stored acceptance alone cannot stand in for the underlying observations."""
    if not isinstance(verdict, dict):
        return False
    handed_on = verdict.get("handedOn") is True
    if not handed_on and (verdict.get("accept") is not True or verdict.get("issues") or verdict.get("unsure")):
        return False
    details = verdict.get("details")
    if not isinstance(details, list) or not all(isinstance(d, dict) and isinstance(d.get("detail"), str) for d in details):
        return False
    recorded = [d["detail"] for d in details]
    if comp is not None and recorded != _details(comp):
        return False
    # The model answers by ID, while the persisted verdict carries each requirement in design order.
    indexed = [{"id": i, "status": d.get("status"), "note": d.get("note")} for i, d in enumerate(details, 1)]
    try:
        checked = check_blueprint(recorded, sheet.get("extraViews", {}), projection=sheet.get("drawingMethod") == "projection")(
            {**verdict, "details": indexed})
    except ValueError:
        return False
    return verdict_of(checked)["accept"] or (handed_on and sheet.get("drawingMethod") == "projection" and _only_details(checked))


def _ensure(state: State, *, review: bool) -> None:
    sheet = state.get("sheet") or {}
    cid = state["component"]["id"]
    check, verdict = sheet.get("check") or {}, sheet.get("verdict") or {}
    if check.get("ok") is not True or sheet.get("awaitingViews") or (review and not _confirmed(verdict, sheet, state["component"])):
        issues = [*(check.get("reasons") or []), *(verdict.get("issues") or []), *(verdict.get("unsure") or [])]
        if review and not issues:
            issues.append(tr("请逐一核对斜视、俯视、正视和右视的相机方向及投影"))
        raise Problem(422, tr("部件 {id} 的四视图未通过检查，请重新绘制或补充参考图。{why}",
                              id=cid, why="；".join(issues)), code="WORKFLOW_SHEET_UNVERIFIED")


def _judge(state: State, *, review: bool) -> ResumeDecision:
    try:
        _ensure(state, review=review)
    except Problem as exc:
        if _exhausted(state):
            if review and _can_hand_on(state.get("sheet") or {}):
                return {"action": "approve"}
            raise
        sheet = state.get("sheet") or {}
        verdict = sheet.get("verdict") or {}
        # A saved, rejected draft may have the observations but only short labels in its issue list.
        if review and all(k in verdict for k in ("copies", "cameras", "direction", "isolated", "details")):
            observed = verdict_of(verdict)
            if observed["issues"] or observed["unsure"]:
                verdict = observed
        reasons = [*((sheet.get("check") or {}).get("reasons") or []), *(verdict.get("issues") or []), *(verdict.get("unsure") or [])]
        return {"action": "revise", "note": "; ".join(reasons) or str(exc)}
    return {"action": "approve"}


def _revise(state: State, decision: ResumeDecision) -> dict[str, Any] | None:
    sheet = dict(state.get("sheet") or {})
    cid = (state.get("component") or {}).get("id", "")
    mine = (decision.get("itemDecisions") or {}).get(cid) or {}
    if decision.get("action") in ("revise", "replan") or mine.get("accept") is False:
        sheet["feedback"] = gates.wishes(decision, [cid])[cid] or tr("请重画这件的四视图")
        sheet.pop("applyShapePatch", None)
        if (decision.get("sourceChannel") == "autopilot" and not mine
                and (sheet.get("verdict") or {}).get("shapePatch") and not gates.retrying()
                and sheet["feedback"] == judge_blueprint(state).get("note")):
            sheet["applyShapePatch"] = True
        sheet["redrawViews"] = sheet_camera.corrections(sheet) if decision.get("sourceChannel") == "autopilot" else []
        verdict = sheet.get("verdict") or {}
        missing = set(verdict.get("extraViews", [])) - set(sheet.get("extraViews", {}))
        # The designer explicitly selected the missing cameras. No need to recreate a verified
        # board for a visibility question. A change of geometry always invalidates its views.
        supplement = (missing and "keepPanels" not in verdict and "shapePatch" not in verdict
                      and not mine and not gates.retrying() and sheet_camera.can_keep(verdict)
                      and (sheet.get("check") or {}).get("ok") is True
                      and all(row.get("status") == "yes" for row in verdict.get("cameras", {}).values())
                      and all(n == 1 for n in verdict.get("copies", {}).values()))
        if decision.get("sourceChannel") == "autopilot" and (verdict.get("keepPanels") or supplement):
            sheet["keepPanels"] = True
        if decision.get("sourceChannel") == "autopilot" and gates.retrying() and "drawingMethod" not in (sheet.get("verdict") or {}):
            sheet["chooseMethod"] = True
        return {"sheet": sheet}
    return None


def _picked(decision: ResumeDecision, state: State) -> dict[str, Any]:
    """The builder that the person picked on the card of the part, whatever else they said about it."""
    comp = state.get("component") or {}
    backend = ((decision.get("itemDecisions") or {}).get(comp.get("id", "")) or {}).get("backend")
    if backend is None:
        return {}
    if backend not in BACKEND_IDS:
        raise Problem(422, tr("不能用 {name} 建零件，可以是：{names}", name=backend, names=", ".join(BACKEND_IDS)), code="WORKFLOW_BAD_DECISION")
    return {"component": {**comp, "backend": backend, "backendChoice": {"by": "user", "reason": ""}}}


def validate_sheetcheck(decision: ResumeDecision, state: State) -> None:
    _picked(decision, state)
    if decision.get("action") == "approve" and not _revise(state, decision):
        _ensure(state, review=False)


def apply_sheetcheck(state: State, decision: ResumeDecision) -> dict[str, Any] | None:
    validate_sheetcheck(decision, state)
    return {**_picked(decision, state), **(_revise(state, decision) or {})} or None


def route_sheetcheck(state: State) -> str | None:
    return "draw" if (state.get("sheet") or {}).get("feedback") else None


# ---------------------------------------------------------------- blueprint


BLUEPRINT_PROMPT = """Check a drawn four-view sheet of ONE part against the design.
Files: concept.png (the source), crop.png (enlargement, if present), sheet.png (2x2).
Part: {label} - {description}
The GLB will be rendered by four orthographic cameras in local coordinates (+Y up, +Z front).
Top left, iso: {iso}. Top right, top: from +Y, screen right +X, down +Z.
Bottom left, front: from +Z, screen right +X, up +Y. Bottom right, right: from +X, screen right -Z, up +Y.
Return a single JSON object. A check is an object with "status" ("yes", "no" or "unsure") and "note" (observed evidence).
For a discrepancy the note goes to the next drawing task. Identify the affected view and the conflicting landmarks or dimensions.
1. "copies": object with iso, top, front and right, each a count of copies. Each drawing represents one instance.
2. "cameras": object with a check for each of iso, top, front and right. Is this the specified orthographic projection?
Give the visible evidence for each view in its note. Check visible faces, direction of depth, foreshortening, convergence
of parallel edges and how the same landmarks correspond across views. A duplicated or perspective view cannot stand in
for a missing projection. Equal silhouettes can result from symmetry; identify the evidence for that symmetry.
Measurements (no mirroring): {measurement}. Agreement of masks alone does not prove the cameras.
3. "direction": check whether the local front is consistent with the source, design and placement transforms.
4. "isolated": check whether only this part is drawn, without another part or the ground.
5. "details": an array of checks. Each entry contains exactly "id" (the listed integer), "status" and "note".
Use each ID once in any order. The original text is looked up by ID. Give the visual evidence in the note for
whether the sheet shows the detail in the applicable views. If occlusion leaves no visual evidence, report "unsure"
and name the missing evidence. An invisible feature is neither confirmed nor a demonstrated mismatch. Details: {details}
6. If a new drawing is needed, give "drawingMethod" for that attempt.
"""


def _status(raw: Any, what: str, allowed: tuple[str, ...] = STATUSES) -> dict[str, str]:
    if not isinstance(raw, dict) or raw.get("status") not in allowed or not isinstance(raw.get("note"), str):
        raise ValueError(f'"{what}" must be {{"status": {"|".join(json.dumps(x) for x in allowed)}, "note": "..."}}')
    return {"status": raw["status"], "note": raw["note"].strip()}


def check_blueprint(details: list[str], extra=(), *, projection=False):
    expected = (*component_sheets.VIEWS, *extra)
    indexed = dict(enumerate(details, 1))

    def check(raw: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise ValueError("Return the checks as one JSON object.")
        copies = raw.get("copies")
        if not isinstance(copies, dict) or set(copies) != set(expected) or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in copies.values()
        ):
            raise ValueError('"copies" must give a whole number for ' + ", ".join(expected))
        cameras = raw.get("cameras")
        if not isinstance(cameras, dict) or set(cameras) != set(expected):
            raise ValueError('"cameras" must check each separately: ' + ", ".join(expected))
        angles = {k: _status(cameras[k], f"cameras.{k}") for k in expected}
        for key, item in angles.items():
            if not item["note"]:
                raise ValueError(f"cameras.{key}.note: state the visible evidence for this camera.")
        listed = raw.get("details")
        found = {}
        if not isinstance(listed, list):
            raise ValueError('"details" must be a list of checks keyed by integer id.')
        for item in listed:
            if not isinstance(item, dict) or set(item) != {"id", "status", "note"}:
                raise ValueError('Each detail check contains only "id", "status" and "note". Use integer IDs from '
                                 f'{list(indexed)}. The original text is looked up by ID.')
            key = item["id"]
            if type(key) is not int or key not in indexed or key in found:
                raise ValueError(f'Unknown or repeated detail id {key!r}. Give one entry per listed detail: {list(indexed)}.')
            result = _status(item, f"details id {key}", DETAIL_STATUSES if projection else STATUSES)
            if not result["note"]:
                raise ValueError(f"details id {key}: identify visible evidence or what cannot be verified in note.")
            found[key] = {"detail": indexed[key], **result}
        if missing := indexed.keys() - found.keys():
            raise ValueError(f'Give one entry per listed detail. Missing IDs: {sorted(missing)}.')
        reviewed = {
            "copies": copies, "cameras": angles, "direction": _status(raw.get("direction"), "direction"),
            "isolated": _status(raw.get("isolated"), "isolated"),
            "details": [found[key] for key in indexed],
        }
        return {**reviewed, **sheet_camera.retry_choice(raw, reviewed)}

    return check


def verdict_of(answer: dict[str, Any]) -> dict[str, Any]:
    """Every camera needs its own positive observation, including in unattended mode."""
    issues: list[str] = []
    unsure: list[str] = []
    wrong = {view: n for view, n in answer["copies"].items() if n != 1}
    if wrong:
        issues.append(f"the sheet shows {wrong} copies of the part in some views (must be 1 in each)")
    for key, row in answer["cameras"].items():
        if row["status"] == "no":
            issues.append(f"{key} camera is incorrect: {row['note']}")
        elif row["status"] == "unsure":
            unsure.append(f"{key} camera could not be verified: {row['note']}")
    for key, label in (("direction", "the part faces the wrong way"), ("isolated", "other parts or ground are drawn")):
        item = answer[key]
        if item["status"] == "no":
            issues.append(f"{label}: {item['note']}".rstrip(": "))
        elif item["status"] == "unsure":
            unsure.append(f"{key}: {item['note']}".rstrip(": "))
    for item in answer["details"]:
        observed = f"{item['detail']}: {item['note']}".rstrip(": ")
        if item["status"] == "no":
            issues.append(f"detail mismatch: {observed}")
        elif item["status"] == "unsure":
            unsure.append(f"detail unclear: {observed}")
    if requested := [key for key in answer.get("extraViews", []) if key not in answer["cameras"]]:
        unsure.append("Additional views requested: " + ", ".join(requested))
    return {**answer, "accept": not issues and not unsure, "issues": issues, "unsure": unsure}


def _only_details(verdict: dict[str, Any]) -> bool:
    """Whether the cameras, the orientation and the isolation are all confirmed and nothing but listed details is open."""
    return (all(n == 1 for n in verdict["copies"].values()) and all(row["status"] == "yes" for row in verdict["cameras"].values())
            and verdict["direction"]["status"] == verdict["isolated"]["status"] == "yes"
            and any(row["status"] != "yes" for row in verdict["details"]))


def _hand_on(state: State, decision: ResumeDecision) -> State:
    """After the last attempt, a projection whose views are confirmed goes on with its open details. They are named to whoever
    builds the part and to whoever reviews it, and both have the design to settle them by."""
    sheet = state.get("sheet") or {}
    verdict = sheet.get("verdict") or {}
    if (decision.get("sourceChannel") != "autopilot" or decision.get("action") != "approve" or not _exhausted(state)
            or not _can_hand_on(sheet) or verdict.get("accept") is True):
        return state
    return {**state, "sheet": {**sheet, "verdict": {**verdict, "handedOn": True}}}


def _exhausted(state: State) -> bool:
    return int(state.get("round") or 0) > max_rework() and not gates.retrying()


def _can_hand_on(sheet: dict[str, Any]) -> bool:
    verdict = sheet.get("verdict") or {}
    return (sheet.get("drawingMethod") == "projection" and (sheet.get("check") or {}).get("ok") is True
            and not sheet.get("awaitingViews") and all(k in verdict for k in ("copies", "cameras", "direction", "isolated", "details"))
            and _only_details(verdict))


def _confirmed_details(raw, positives):
    """Expand only explicit current observations. Missing or duplicate IDs still fail check_blueprint."""
    if not isinstance(raw, dict) or not isinstance(raw.get("details"), list):
        return raw
    rows = []
    for item in raw["details"]:
        if isinstance(item, dict) and "confirm" in item:
            key = item.get("id")
            if (set(item) != {"id", "confirm"} or item["confirm"] is not True
                    or type(key) is not int or key not in positives):
                raise ValueError("Only a verified prior positive detail can be reconfirmed. Give new evidence for other IDs.")
            item = {"id": key, "status": "yes", "note": positives[key]}
        rows.append(item)
    return {**raw, "details": rows}


def blueprint(state: State) -> dict[str, Any]:
    from . import module_build, part_views

    ctx: Any = gates.context()
    sheet = dict(state.get("sheet") or {})
    comp = state["component"]
    details = _details(comp)
    recipe = _verify_file(sheet, comp["id"])
    _ensure(state, review=False)
    guide = ctx.new_dir() / "cameras.png"
    sheet_camera.frame(size_of(comp), guide)
    aligned = guide.parent / "aligned.png"
    part_views.aligned_reference(Path(sheet["path"]), aligned)
    files = {"sheet.png": Path(sheet["path"]), "cameras.png": guide, "aligned.png": aligned}
    if state.get("conceptPath"):
        files["concept.png"] = Path(state["conceptPath"])
    if sheet.get("cropPath"):
        files["crop.png"] = Path(sheet["cropPath"])
    given = ("\naligned.png uses the final comparison's independent foreground crop, uniform scale and centering per view. "
             "No rotation, reflection or change of aspect ratio is applied. Pixel margins and magnification are independent. "
             "sheet.png retains the original evidence including any markings lost in foreground extraction. "
             "cameras.png projects the declared local bounds to scale with the actual review cameras. "
             "The box is a coordinate frame. It does not represent the shape of the component.\n")
    given += DRAWING_CHOICE + " " + sheet_camera.REDRAW_HELP + _design(state) + modelling_brief(state)
    given += inputs.add_to_question(ctx.store, state.get("pictures"), files)
    if sheet.get("drawingMethod"):
        given += f"\nThe current drawingMethod is {drawing_method(sheet['drawingMethod'])}. Dimensions in metres: {size_of(comp)}."
    given += "\n" + sheet_camera.surface_reference(sheet)
    extra = sheet_camera.attach(files, sheet)
    if extra:
        given += ("\nIn addition to the four required panels, include each of these separate cameras in both "
                  '"copies" and "cameras" and use them for the same detail checks. Compare each additional view '
                  'against the board for direction, silhouette, scale, geometry and visible landmarks of this same part. '
                  "Angles in degrees, azimuth from +Z toward +X, elevation from horizon: "
                  + json.dumps({key: [name, *sheet_camera.EXTRA[key]] for key, name in extra.items()}))
    opposites = part_views.opposite_checks(sheet)
    if opposites:
        given += ("\n" + part_views.OPPOSITE_FACTS + part_views.MASK_FACTS + " Opposite views: " + json.dumps(opposites))
    if before := state.get("before"):
        _verify_file(before, comp["id"])
        files["before.png"] = Path(before["path"])
        given += "\nbefore.png is this component before editing. Changes specified in this request take priority."
    if state.get("sheetPath") and not sheet.get("given"):
        files["assembly.png"] = Path(state["sheetPath"])
        given += "\nassembly.png is the person's four-view sheet of the whole asset."
    measurements = {k: v for k, v in sheet["check"].items()
                    if k in ("projection", "similarViews", "aspectErrorPct", "geometryCeiling", "worstView")}
    source = None
    positives = {}
    prior = sheet.pop("revisionEvidence", None)
    if recipe and recipe["intent"] == _owner(state)["intent"]:
        source = module_build.attach_geometry(files, guide.parent, recipe, sheet["draftSource"]["sha256"])
        if frame := recipe.get("constructionFrame"):
            given += "\n" + module_build.FRAME_GUIDE + json.dumps({"constructionFrame": frame})
        given += (
            "\nThe four panels are orthographic renders of the same archived mesh at one scale, "
            "using the listed cameras. Verify visible geometry and local orientation in each panel. "
            "For a rejected projection you can include shapePatch with drawingMethod=\"projection\". "
            "geometry.json contains the indexed operations in previous and the patch format in fields. "
            "A patch replaces the geometry of the next drawing, so it cannot be combined with keepPanels. "
            "The new projections receive a separate review. Omitting shapePatch leaves the correction to design. "
            "geometry.json is only needed to author a correction. Source operations do not count as visual evidence.\n"
            "The panels are coloured with the finishes assigned to this part. This drawing cannot add one: a new drawing "
            'changes the geometry and which of these finishes each face has. A detail has the status "surface" when its '
            "geometry is as required and only a colour or finish that none of the assigned finishes has is missing. "
            "The note then goes to whoever makes and reviews the surfaces, and the drawing is not redone for it.\n"
        )
        if (prior and prior["owner"] == _owner(state) and prior["target"] == sheet["draftSource"]["sha256"]
                and not gates.retrying() and [item["detail"] for item in prior["details"]] == details):
            positives = {i: item["note"] for i, item in enumerate(prior["details"], 1)
                         if item["status"] == "yes" and item["note"].strip()}
            given += (
                "\nThe last projection was rejected. Inspect the new projection independently, including every camera. "
                "changedPixels gives the bounding rectangle of RGB changes per original panel [left,top,right,bottom] "
                "as fractions from the top left, null if unchanged. The bounds say nothing about correctness. "
                "For a listed positive observation only, if the same evidence is visible now and its entire note "
                'still holds, the details entry may be {"id":integer,"confirm":true}. This records a new visual '
                "confirmation. A changed, hidden or previously unverified detail needs a full status and note. "
                + json.dumps({"priorIssues": prior["issues"], "changedPixels": prior["regions"],
                              "positiveObservations": positives}, ensure_ascii=False)
            )
    inspect = check_blueprint(details, extra, projection=sheet.get("drawingMethod") == "projection")

    def check(raw):
        result = verdict_of(inspect(_confirmed_details(raw, positives)))
        if positives and (confirmed := [r["id"] for r in raw["details"] if r.get("confirm")]):
            result.update(confirmedDetails=confirmed, priorSheetSha256=prior["source"])
        if "shapePatch" in raw and raw["shapePatch"] != {}:
            if (not source or result["accept"] or result.get("drawingMethod") != "projection"
                    or result.get("keepPanels")):
                raise ValueError("shapePatch requires a rejected editable projection without keepPanels.")
            module_build._changes(source["solids"], raw["shapePatch"])
            result.update(shapePatch=raw["shapePatch"], shapeSourceSha256=source["sha256"])
        return result

    answer = ai.ask(
        ctx,
        BLUEPRINT_PROMPT.format(label=comp.get("label") or comp["id"], description=comp.get("description") or "",
                                iso=component_sheets.oblique_camera(), measurement=json.dumps(measurements, ensure_ascii=False),
                                details=json.dumps([{"id": i, "requirement": d} for i, d in enumerate(details, 1)], ensure_ascii=False))
        + _registration(comp) + given,
        check, files=files, review=True, agent=True,
    ).value
    _verify_file(sheet, comp["id"])
    return {"sheet": {**sheet, "verdict": answer,
                      **({"oppositeViews": opposites} if opposites else {})}}


def sheet_of(state: State) -> dict[str, Any]:
    return state.get("sheet") or {}


def _review(state: State, title: str) -> InterruptRequest:
    item = _sheet_item(state)
    return {
        "kind": "gallery_review", "title": title,
        "summary": tr("{label} 的四视图", label=item["label"]), "items": [item], "assetId": None, "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("合格"), "style": "primary"},
            {"action": "revise", "label": tr("打回重画"), "style": "secondary", "requiresNote": False},
        ],
        "data": {"componentId": item["id"],
                 "referenceUrl": reference_ref(sheet_of(state).get("cropPath") or state.get("conceptPath"))},
    }


def review_blueprint(state: State) -> InterruptRequest:
    return _review(state, tr("请审核这一件的四视图"))


def judge_blueprint(state: State) -> ResumeDecision:
    return _judge(state, review=True)


def validate_blueprint(decision: ResumeDecision, state: State) -> None:
    state = _hand_on(state, decision)
    _picked(decision, state)
    if decision.get("action") == "approve" and not _revise(state, decision):
        _ensure(state, review=True)


def apply_blueprint(state: State, decision: ResumeDecision) -> dict[str, Any] | None:
    picked, redrawn = _picked(decision, state), _revise(state, decision)
    if redrawn is not None:
        return {**picked, **redrawn}
    state = _hand_on(state, decision)
    _ensure(state, review=True)
    ctx: Any = gates.context()
    sheet, comp = state.get("sheet") or {}, state.get("component") or {}
    leftover = [*(sheet.get("check") or {}).get("reasons", []), *(sheet.get("verdict") or {}).get("issues", []),
                *(sheet.get("verdict") or {}).get("unsure", []),
                *(f"{d['detail']}: {d['note']}" for d in (sheet.get("verdict") or {}).get("details", []) if d["status"] == "surface")]
    for text in leftover:
        ctx.doubt({
            "componentId": comp.get("id", ""), "anchor": None, "tried": int(state.get("round") or 0), "tool": "",
            "nodeId": "blueprint", "what": tr("{label} 的四视图：{what}，请过目", label=comp.get("label") or "", what=text),
        })
    return {**picked, "sheet": {**sheet, "approved": True, "verified": True}}


def route_blueprint(state: State) -> str | None:
    return route_sheetcheck(state)


# ---------------------------------------------------------------- the child graph's entry and output


def enter_sheet(state: State) -> str:
    """A given sheet is only checked; otherwise the part is drawn first."""
    return "sheetcheck" if (state.get("sheet") or {}).get("path") else "draw"


def sheet_output(state: State) -> dict[str, Any]:
    sheet = state.get("sheet") or {}
    comp = state.get("component") or {}
    return {"sheet": sheet, "cropPath": sheet.get("cropPath"), "backend": comp.get("backend"),
            "backendChoice": comp.get("backendChoice")}


# ---------------------------------------------------------------- hidden node of the main graph


def _verify_file(sheet: dict[str, Any], cid: str) -> dict[str, Any] | None:
    """Verify all the reference bytes, returning the bound operations when present."""
    recipe = None
    try:
        if not sheet.get("path") or not sheet.get("sha256") or _file_sha(Path(sheet["path"])) != sheet["sha256"]:
            raise ValueError("sheet")
        if "drawingMethod" in sheet and drawing_method(sheet["drawingMethod"]) == "projection" and not sheet.get("draftSha256"):
            raise ValueError("draft")
        if "draftSource" in sheet:
            from . import drawing_draft

            recipe = drawing_draft.read(sheet, cid)
        extras = sheet.get("extraViews", {})
        if not isinstance(extras, dict):
            raise ValueError("extraViews")
        for key in sheet_camera.extra_angles(list(extras)):
            source = extras[key]
            if "drawingMethod" in source and drawing_method(source["drawingMethod"]) == "projection" and not source.get("draftSha256"):
                raise ValueError(key)
            if _file_sha(Path(extras[key]["path"])) != extras[key]["sha256"]:
                raise ValueError(key)
        return recipe
    except (KeyError, OSError, ValueError, TypeError) as exc:
        raise Problem(422, tr("部件 {id} 的四视图缺失或已改变，请重做四视图", id=cid),
                      code="WORKFLOW_SHEET_CHANGED") from exc


def accepted(sheet: dict[str, Any] | None, comp: dict[str, Any], source: str) -> bool:
    """A checkpoint is reusable only with the exact verified drawing, part and source."""
    if not sheet or sheet.get("componentId") != comp["id"] or sheet.get("binding") != binding(comp, source):
        return False
    return verified(sheet, comp)


def verified(sheet, comp=None):
    return (sheet.get("approved") is True and sheet.get("verified") is True and not sheet.get("awaitingViews")
            and (sheet.get("check") or {}).get("ok") is True and _confirmed(sheet.get("verdict") or {}, sheet, comp))


def _review_existing(sheet, comp, source):
    """A saved drawing with incomplete observations can enter checking, never construction."""
    return (sheet.get("componentId") == comp["id"] and sheet.get("binding") == binding(comp, source)
            and sheet.get("approved") is True and sheet.get("verified") is True and (sheet.get("check") or {}).get("ok") is True
            and (sheet.get("verdict") or {}).get("accept") is True and not verified(sheet, comp))


def _source(state: State) -> str:
    concept_context(state)
    return _file_sha(Path(state["conceptPath"])) if state.get("conceptPath") else ""


def pending_sheets(state: State, *, source: str | None = None) -> list[str]:
    """One drawing per distinct component, independent of the build strategy or supervision."""
    from . import view_placement
    if source is None:
        source = _source(state)
    pending = []
    for cid in state.get("order") or []:
        if state.get("inputKind") == "edit" and cid not in (state.get("editBaselines") or {}):
            continue
        item = (state.get("sheets") or {}).get(cid)
        if not item or not view_placement.accepted(state, item, state["components"][cid], source):
            pending.append(cid)
        else:
            _verify_file(item, cid)
    return pending


def _whole_asset(state: State) -> bool:
    ids = state.get("order") or []
    return len(ids) == 1 and len(state["components"][ids[0]].get("placements") or []) == 1


def _given(state: State) -> bool:
    """A whole-model sheet identifies one part only when the plan has just that single instance."""
    return bool(state.get("inputKind") == "sheet" and state.get("sheetPath") and _whole_asset(state))


def sheet_children(state: State) -> list[ChildSpec]:
    components = state.get("components") or {}
    children = []
    source = _source(state)
    for cid in pending_sheets(state, source=source):
        comp = components[cid]
        given = {}
        previous = (state.get("sheets") or {}).get(cid) or {}
        if _review_existing(previous, comp, source):
            _verify_file(previous, cid)
            retained = ("path", "sha256", "binding", "componentId", "cropPath", "given",
                        "drawingMethod", "draftSha256", "draftSource", "extraViews")
            given = {k: previous[k] for k in retained if k in previous}
        elif _given(state):
            given = {"path": state["sheetPath"], "given": True, "componentId": cid,
                     "sha256": _file_sha(Path(state["sheetPath"])), "binding": binding(comp, source)}
        data = {"component": comp, "conceptPath": state.get("conceptPath"), "pictures": state.get("pictures") or [],
                **({"wholeAsset": True} if _whole_asset(state) and state.get("inputKind") in CONCEPT_INPUTS else {}),
                **{k: state[k] for k in ("conceptSource", "measurement") if state.get(k)},
                **({"sheetPath": state["sheetPath"]} if state.get("sheetPath") else {}),
                "prompt": state.get("prompt") or "", "sheet": given, "round": 0}
        if design := state.get("modulePlan"):
            assigned = (comp.get("material") or "").split()
            data["design"] = {"style": design.get("style"), "palette": {key: design["palette"][key] for key in assigned}}
        if state.get("context"):
            from .edit_views import drawing_source

            data["before"] = drawing_source(state, cid)
            data["prompt"] = "\n".join(filter(None, [data["prompt"], state.get("editRequest")]))
        elif state.get("inputKind") == "edit":
            data["before"] = state["editBaselines"][cid]
        candidate = (state.get("projectionSeeds") or {}).get(cid) or previous
        if (not given and "draftSource" in candidate and _method(comp, {}) == "projection"
                and candidate.get("componentId") == cid and verified(candidate, comp)):
            recipe = _verify_file(candidate, cid)
            if _same_operations(data, recipe, _owner(data)):
                data["projectionSeed"] = candidate
        children.append({"graph": "sheet", "key": cid, "title": comp.get("label") or cid, "required": True, "input": data})
    return children


def received(state, cid, output, source, *, allow_recheck=False):
    item = output.get("sheet") or {}
    comp = state["components"][cid]
    review = not accepted(item, comp, source)
    if review and (not allow_recheck or ((state.get("sheets") or {}).get(cid) or {}).get("sha256") == item.get("sha256")
                   or not _review_existing(item, comp, source)):
        raise Problem(422, tr("部件 {id} 的四视图未完成复核，请重做四视图", id=cid), code="WORKFLOW_SHEET_UNVERIFIED")
    _verify_file(item, cid)
    return item, {k: output[k] for k in ("cropPath", "backend", "backendChoice") if output.get(k)}, review


def wait_sheets(state: State) -> dict[str, Any]:
    from . import material_line

    ctx: Any = gates.context()
    specs = sheet_children(state)
    samples = material_line.children(state)
    if not specs and not samples:
        return {"redraw": [], **({"projectionSeeds": {}} if state.get("projectionSeeds") else {})}
    missing = [spec["input"] for spec in specs
               if not spec["input"]["sheet"] and _method(spec["input"]["component"], {}) == "picture"]
    if missing and not gates.answering() and not pictures.drawer(ctx):
        if not gates.retrying():
            raise Problem(422, tr("有 {n} 个零件的四视图要由图像模型来画，但没有可用的生图渠道。可在「AI 渠道」配置生图渠道，或重试让设计模型改选图纸来源", n=len(missing)),
                          code="IMAGE_GEN_NOT_CONFIGURED")
        for data in missing:
            data["missingChannel"] = True
    # Independent design and mesh checks do not consume the combined drawing
    # silhouette. The combined measurement stays mandatory before assembly.
    # A pending interrupt must retain its original children and their keys.
    if (specs and state.get("pipelineDrawings") and not gates.answering() and not any((state.get("built") or {}).values())
            and state.get("inputKind") in CONCEPT_INPUTS and state.get("modulePlan")
            and not state.get("context") and not state.get("workQueue") and not state.get("rebuild")
            and not state.get("repaint") and not any(job["input"]["sheet"] for job in specs)):
        from .. import policy, registry

        definition, settings = registry.get(ctx.workflow_id), ctx.policy()
        pending = (state.get("blockout") or {}).get("pendingOutline")
        if not policy.stops_at(settings, definition, "contract") and not (
                pending and policy.stops_at(settings, definition, "blockout")):
            return {"drawingJobs": specs, "redraw": []}
    sheets: dict[str, Any] = {}
    comps: dict[str, Any] = {}
    recheck = []
    results = gates.wait_children([*samples.values(), *specs])
    material = {}
    if samples:
        batches = [r for r in results if r["key"] in samples]
        if len(batches) != len(samples) or {r["key"] for r in batches} != samples.keys():
            raise Problem(422, tr("材质烘焙未完成"), code="WORKFLOW_MATERIAL_SOURCE")
        current = state["modulePlan"]
        for batch in batches:
            current = material_line.received(current, samples[batch["key"]], batch)
        material["modulePlan"] = current
        results = [r for r in results if r["key"] not in samples]
    source = _source(state)
    if {r["key"] for r in results} != {s["key"] for s in specs} or len(results) != len(specs):
        raise Problem(422, tr("收到的四视图与待建零件不一致，请重做四视图"), code="WORKFLOW_SHEET_UNVERIFIED")
    for result in results:
        cid, output = result["key"], result.get("output") or {}
        item, edits, review = received(state, cid, output, source, allow_recheck=True)
        if review:
            recheck.append(cid)
        sheets[cid] = item
        comps[cid] = edits
    return {"sheets": sheets, "components": comps, "redraw": recheck, "projectionSeeds": {}, **material}


def route_wait_sheets(state: State) -> str | None:
    if state.get("redraw"):
        return "wait_sheets"
    if state.get("drawingJobs"):
        return None  # First publish the component contracts, then wait on individual drawings.
    if (state.get("blockout") or {}).get("pendingOutline"):
        return "blockout"
    if state.get("inputKind") == "edit":
        return "wait_parts"
    return "make" if state.get("context") else None
