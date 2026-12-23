"""Nodes of the motion graph. Each one calls the function behind the matching /production/motion/* route; nothing
of the pipeline is re-implemented here."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable

from fastapi import HTTPException
from PIL import Image
from pydantic import ValidationError

from ... import (
    blender,
    character_set,
    motion_doc,
    motion_edit,
    motion_library,
    motion_tools,
    planner,
    production,
    rig_linter,
)
from ...i18n import tr
from ...store import Problem, ProductionError, file_digest
from .. import gates
from ..types import InterruptRequest, ResumeDecision

logger = logging.getLogger(__name__)

DEFAULT_MAX_REWORK = 2
AUDIT_FRAMES = 12
SHEET_COLUMNS = 4
# Linter codes (core_daemon/rig_linter.py) and the existing step that can answer each of them.
REPAIRABLE = frozenset({"SKIRT_ARM_WEIGHT_BLEED"})
CLEAN_FIXABLE = frozenset({"FOOT_SKATING", "GROUND_PENETRATION", "ANGULAR_VELOCITY_SPIKE"})
RETARGET_FIXABLE = frozenset({"FOOT_FLOAT_OR_SINK", "WEAPON_TORSO_CLIP", "FOOT_SKATING", "GROUND_PENETRATION"})
RETARGET_KEYS = (
    "alignRestPose", "groundFeet", "loopBlendFrames", "boneMap", "rigProfile",
    "socketConstraints", "leftHandPose", "rightHandPose", "antiClip",
)
RETARGET_DEFAULTS: dict[str, Any] = {
    "alignRestPose": True, "groundFeet": True, "loopBlendFrames": 0, "boneMap": None, "leftHandPose": None,
    "rightHandPose": None, "antiClip": True,
}


def _ctx() -> Any:
    return gates.context()


def _max_rework() -> int:
    try:
        return int(_ctx().policy().get("maxRework", DEFAULT_MAX_REWORK))
    except RuntimeError:
        return DEFAULT_MAX_REWORK


def _once(ctx: Any, key: str, action: Callable[[], Any]) -> Any:
    """`ctx.once` for local, free steps: when a crash left the step half done there is nothing to look up, so it
    simply runs again."""
    try:
        return ctx.once(key, action)
    except gates.Unsure:
        value = action()
        ctx.records.once_done(ctx.run_id, key, value)
        return value


def _inputs(*parts: Any) -> str:
    """What a step works on, for its key: a rollback resets the counters, so they alone would match an old result."""
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _asset(record: dict[str, Any], how: str) -> dict[str, Any]:
    return {"assetId": record["id"], "name": record.get("name") or record["id"], "how": how}


# ---------------------------------------------------------------- source


def source(state: dict[str, Any]) -> dict[str, Any]:
    """The motion clip: a given asset, or made from a sentence, a catalogue preset or a video."""
    ctx = _ctx()
    store = ctx.store
    kind = state["source"]
    if kind == "motion":
        record = store.asset(state["motionId"])
        return {"motion": _asset(record, "given")}
    if kind == "text":
        from ... import motion_t2m

        prompt = planner.validate_prompt(state["prompt"])
        provider = str(state.get("provider") or "auto")
        root_mode = "in_place" if state.get("rootMotionMode") == "in_place" else "world"

        def _make_text() -> dict[str, Any]:
            req = motion_t2m.T2MRequest(prompt=prompt, root_motion_mode=root_mode)
            try:
                res = motion_t2m.generate_text_motion(req, provider=provider, store=store)
            except motion_t2m.T2MProviderError as exc:
                raise Problem(exc.status_code, str(exc), code="MOTION_T2M_FAILED") from exc
            op: dict[str, Any] = {"kind": "motion_text", "prompt": prompt, "provider": res.provider}
            if res.metadata.get("plan") is not None:
                op["plan"] = res.metadata["plan"]
            if res.metadata.get("kinematics") is not None:
                op["kinematics"] = res.metadata["kinematics"]
            return store.import_bytes(
                res.glb_bytes,
                f"{res.name}.glb",
                source="motion",
                operation=op,
                category="motion_clip",
                skeleton_standard=res.skeleton_standard,
                motion_category=res.motion_category,
            )

        made = _once(ctx, f"source:{_digest_text(prompt, state.get('style'), provider, root_mode)}", _make_text)
        return {"motion": _asset(made, "text")}
    if kind == "preset":
        from ...presets import store as preset_store

        preset_store.check(f"motion.{state['presetId']}")
        made = _once(ctx, f"source:preset:{state['presetId']}", lambda: motion_library.generate_preset_motion(
            store, state["presetId"], target_model_id=None)["asset"])
        return {"motion": _asset(made, "preset")}
    if kind == "generated_video":
        from ... import media, motion_mocap

        try:  # before the video is paid for
            capture = motion_mocap.resolve_backend(state.get("mocapBackend") or "auto", state.get("rootMotionMode") or "auto")
        except motion_mocap.MocapBackendError as exc:
            raise Problem(exc.status_code, str(exc), code="MOCAP_BACKEND") from exc
        prefix = (
            "Single full-body performer against a clean uncluttered background. "
            "Keep full body, hands and feet clearly visible throughout, continuous single take, no cuts. "
            if capture.id == motion_mocap.GVHMRBackend.id
            else "Fixed camera, single full-body performer against a plain background. "
                 "Keep hands and feet visible throughout, no cuts. "
        )
        result = media.video(store, prefix + state["videoPrompt"], seconds=state["seconds"], task="motion-reference")
        clip = _from_video(ctx, {**state, "videoPath": result["path"]})
        return {**clip, "videoPath": result["path"], "videoMedia": result["media"]}
    return _from_video(ctx, state)


def _digest_text(prompt: str, style: str | None, provider: str = "auto", root_mode: str = "world") -> str:
    return hashlib.sha256(f"{prompt}\0{style or ''}\0{provider}\0{root_mode}".encode()).hexdigest()[:16]


def _from_video(ctx: Any, state: dict[str, Any]) -> dict[str, Any]:
    video = Path(state["videoPath"])
    foot_lock = bool(state.get("footLock", True))
    backend = str(state.get("mocapBackend") or "auto")
    root_mode = str(state.get("rootMotionMode") or "auto")
    digest = file_digest(video)

    def make() -> dict[str, Any]:
        name = planner.sanitize_name(state.get("name") or video.stem, "video_motion", max_len=60)
        return production.import_video_motion(
            ctx.store, video, name=name, foot_lock=foot_lock, digest=digest,
            backend=backend, root_motion_mode=root_mode,
        )

    key = f"source:video:v2:{digest}:{backend}:{root_mode}:{int(foot_lock)}"
    return {"motion": _asset(_once(ctx, key, make), "video")}


# ---------------------------------------------------------------- clean


def _should_clean(state: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    raw = state.get("clean")
    if isinstance(raw, dict):
        return bool(raw.get("enabled", True)), raw
    if isinstance(raw, bool):
        return raw, {}
    # Default ON for raw video/generated_video mocap, pass-through for pre-authored assets
    return state.get("source") in ("video", "generated_video"), {}


def clean(state: dict[str, Any]) -> dict[str, Any]:
    """Post-mocap cleaning: angular spike filter, smoothing, and 2-bone foot-contact IK."""
    enabled, opts = _should_clean(state)
    if not enabled:
        return {"cleaned": None}

    ctx = _ctx()
    store = ctx.store
    motion = state["motion"]
    root_mode = str(opts.get("rootMotionMode") or state.get("rootMotionMode") or "world")
    if root_mode in ("auto", "relative_hips"):
        root_mode = "world"
    max_ang = float(opts.get("maxAngularVelDegS", 720.0))
    smooth_win = int(opts.get("smoothWindow", 5))
    foot_ik = bool(opts.get("footContactIk", True))
    loop_blend = max(0, int(opts.get("loopBlendFrames", 0)))

    def make() -> dict[str, Any]:
        src_meta = store.asset(motion["assetId"])
        with store.open_asset_path(motion["assetId"]) as path:
            digest = file_digest(path)
            cleaned_bytes, report = motion_edit.clean_motion_clip(
                path,
                max_angular_vel_deg_s=max_ang,
                smooth_window=smooth_win,
                foot_contact_ik=foot_ik,
                root_motion_mode=root_mode,
                loop_blend_frames=loop_blend,
                store=store,
                asset_id=motion["assetId"],
            )
        out = ctx.new_dir() / "cleaned_motion.glb"
        out.write_bytes(cleaned_bytes)
        stem = Path(str(src_meta.get("name") or "motion")).stem
        record = production._import_asset(
            store,
            out,
            source="motion",
            parent_id=motion["assetId"],
            name=planner.sanitize_name(f"{stem}_clean", "cleaned_motion", max_len=60),
            category=production.motion_asset_category(out), operation={
                "kind": "motion_clean",
                "parentId": motion["assetId"],
                "inputSha256": digest,
                "rootMotionMode": root_mode,
                "spikesFixed": report["spikesFixed"],
                "footContactsLocked": report["footContactsLocked"],
                "before": report["before"],
                "after": report["after"],
                **motion_doc.inherited_loop(store, motion["assetId"], loop_blend),
            },
            origin_presets=store.combined_origin_presets(motion["assetId"]) or None,
            skeleton_standard=src_meta.get("skeletonStandard"),
            motion_category=src_meta.get("motionCategory"),
        )
        motion_doc.copy_rig_profile(store, motion["assetId"], record["id"])
        return {"record": record, "report": report}

    key = f"clean:{_inputs(motion['assetId'], root_mode, max_ang, smooth_win, foot_ik, loop_blend)}"
    res = _once(ctx, key, make)
    return {
        "motion": _asset(res["record"], "clean"),
        "cleaned": res["report"],
        "qualityReport": res["report"]["after"],
    }


# ---------------------------------------------------------------- retarget


def retarget_options(state: dict[str, Any]) -> dict[str, Any]:
    """The request body of /production/motion/retarget: the input's options with the rework overrides on top."""
    return {**RETARGET_DEFAULTS, **(state.get("retarget") or {}), **(state.get("retargetOverrides") or {})}


def retarget(state: dict[str, Any]) -> dict[str, Any]:
    ctx = _ctx()
    store = ctx.store
    motion = state["motion"]
    model_id = state.get("modelId")
    if not model_id:
        return {"rigged": {"assetId": motion["assetId"], "name": motion["name"], "retargeted": False, "params": {}}}
    options = retarget_options(state)
    attempt = int(state.get("attempt") or 0)
    ctx.check_cancelled()

    def make() -> dict[str, Any]:
        model_meta = store.asset(model_id)
        motion_meta = store.asset(motion["assetId"])
        with store.open_asset_path(motion["assetId"]) as motion_path, store.open_asset_path(model_id) as model_path:
            motion_sha, model_sha = file_digest(motion_path), file_digest(model_path)
            try:
                data = production.retarget_motion_bytes(
                    store, motion["assetId"], model_id, motion_path, model_path, options)
            except Problem:
                raise
            except Exception as exc:
                raise ProductionError(tr("动作重定向失败，请确认目标模型包含兼容骨骼"), str(exc)) from exc
        out = ctx.new_dir() / "retargeted_motion.glb"
        out.write_bytes(data)
        model_stem = Path(str(model_meta.get("name") or "model")).stem
        motion_stem = Path(str(motion_meta.get("name") or "motion")).stem
        record = production._import_asset(
            store, out, source="motion", parent_id=model_id, name=planner.sanitize_name(
                f"{model_stem[:32]}_{motion_stem[:24]}", "retargeted_motion", max_len=60),
            category=production.motion_asset_category(out), operation={
                "kind": "motion_retarget", "parentId": model_id, "motionId": motion["assetId"], "modelId": model_id,
                "motionSha256": motion_sha, "modelSha256": model_sha, "alignRestPose": options["alignRestPose"],
                "groundFeet": options["groundFeet"], "loopBlendFrames": max(0, int(options["loopBlendFrames"])),
                **motion_doc.inherited_loop(store, motion["assetId"], int(options["loopBlendFrames"])),
            },
            origin_presets=store.combined_origin_presets(motion["assetId"], model_id) or None,
            skeleton_standard=model_meta.get("skeletonStandard"),
            motion_category=motion_meta.get("motionCategory"),
        )
        motion_doc.copy_rig_profile(store, model_id, record["id"])
        store.update_asset_meta(record["id"], category="character_anim", tags=["IK动作"])
        record["category"] = "character_anim"
        return record

    record = _once(ctx, f"retarget:{attempt}:{_inputs(motion['assetId'], model_id, options)}", make)
    return {"rigged": {**_asset(record, "retarget"), "retargeted": True, "params": options}, "attempt": attempt + 1}


def review_retarget(state: dict[str, Any]) -> InterruptRequest:
    rigged = state.get("rigged") or {}
    return {
        "kind": "viewport_review", "title": tr("重定向结果"),
        "summary": tr("动作已套到角色上，请在视口里看一眼") if rigged.get("retargeted")
        else tr("没有指定角色，动作会套在内置人偶上审片"),
        "items": [], "assetId": rigged.get("assetId"), "expiresAt": None,
        "options": [{"action": "approve", "label": tr("继续审片"), "style": "primary"},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"params": rigged.get("params") or {}},
    }


# ---------------------------------------------------------------- audit


def _frame_numbers(result: dict[str, Any], count: int) -> list[int]:
    """The sampled frames, with the formula the audit script uses to pick them."""
    start, end = int(result.get("startFrame") or 0), int(result.get("endFrame") or 0)
    return [int(round(start + (end - start) * i / max(1, count - 1))) for i in range(count)]


def _tiles(sheet_path: str, count: int) -> list[Image.Image]:
    with Image.open(sheet_path) as sheet:
        sheet.load()
        rows = max(1, math.ceil(count / SHEET_COLUMNS))
        width, height = sheet.width // SHEET_COLUMNS, sheet.height // rows
        return [sheet.crop(((i % SHEET_COLUMNS) * width, (i // SHEET_COLUMNS) * height,
                            (i % SHEET_COLUMNS + 1) * width, (i // SHEET_COLUMNS + 1) * height)) for i in range(count)]


def _frame_items(result: dict[str, Any], folder: Path, linter: dict[str, Any]) -> list[dict[str, Any]]:
    count = max(4, min(16, AUDIT_FRAMES))
    numbers = _frame_numbers(result, count)
    front, side = _tiles(result["frontSheetPath"], count), _tiles(result["sideSheetPath"], count)
    step = abs(numbers[-1] - numbers[0]) / max(1, count - 1)
    foot, clip = linter.get("footDriftFrames") or [], linter.get("weaponClipFrames") or []
    items = []
    for i, frame in enumerate(numbers):
        both = Image.new("RGB", (front[i].width + side[i].width, front[i].height))
        both.paste(front[i], (0, 0))
        both.paste(side[i], (front[i].width, 0))
        path = folder / f"frame_{i:02d}.png"
        both.save(path)
        codes = [code for code, frames in (("FOOT_FLOAT_OR_SINK", foot), ("WEAPON_TORSO_CLIP", clip))
                 if any(abs(frame - f) <= max(step / 2, 0.5) for f in frames)]
        items.append({"id": f"f{i:02d}", "frame": frame, "imagePath": str(path), "issues": codes})
    return items


def audit(state: dict[str, Any]) -> dict[str, Any]:
    ctx = _ctx()
    asset_id = state["rigged"]["assetId"]
    ctx.check_cancelled()
    result = motion_tools.render_motion_audit(
        ctx.store, asset_id, num_frames=AUDIT_FRAMES, make_mp4=True, include_hand_closeup=True, run_linter=True, fps=30,
        mannequin=state.get("mannequin"),
    )
    linter = result.get("linter") or {}
    items = _frame_items(result, ctx.new_dir(), linter)
    warnings = list(result.get("warnings") or [])
    video_error = result.get("videoError")
    for w in warnings:
        ctx.log(f"audit: {w}")
    return {"audit": {
        "assetId": asset_id, "frames": items, "videoPath": result.get("videoPath"),
        **({"videoError": video_error} if video_error else {}),
        **({"warnings": warnings} if warnings else {}),
        "handSheetPath": result.get("handSheetPath"), "frontSheetPath": result["frontSheetPath"],
        "sideSheetPath": result["sideSheetPath"], "startFrame": result.get("startFrame"),
        "endFrame": result.get("endFrame"), "pass": linter.get("pass"), "healthScore": linter.get("healthScore"),
        "issues": linter.get("issues") or [],
    }}


def _issue_text(audit_report: dict[str, Any]) -> str:
    return "; ".join(str(issue.get("message") or issue.get("code")) for issue in audit_report.get("issues") or [])


def review_audit(state: dict[str, Any]) -> InterruptRequest:
    report = state.get("audit") or {}
    notes = {n["frame"]: n["note"] for n in state.get("feedback") or []}
    items = []
    for frame in report.get("frames") or []:
        flagged = bool(frame["issues"])
        items.append({
            "id": frame["id"], "label": tr("第 {n} 帧", n=frame["frame"]), "imagePath": frame["imagePath"],
            "status": "warning" if flagged else "pending",
            "meta": {"frame": frame["frame"], "views": ["front34", "side"], "issues": frame["issues"],
                     **({"note": notes[frame["id"]]} if frame["id"] in notes else {})},
        })
    score = report.get("healthScore")
    verdict = report.get("pass")
    summary = (tr("体检 {score} 分，通过", score=score) if verdict else tr("体检 {score} 分，没有通过：{why}", score=score,
                                                                        why=_issue_text(report))) \
        if verdict is not None else tr("没有体检结果，请看画面")
    return {
        "kind": "gallery_review", "title": tr("穿模与脚步审阅"), "summary": summary, "items": items,
        "assetId": (state.get("rigged") or {}).get("assetId"), "expiresAt": None,
        "options": [{"action": "approve", "label": tr("通过，入库"), "style": "primary"},
                    {"action": "revise", "label": tr("返工"), "style": "secondary"},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"videoPath": report.get("videoPath"), "handSheetPath": report.get("handSheetPath"),
                 **({"videoError": report.get("videoError")} if report.get("videoError") else {}),
                 **({"warnings": report.get("warnings")} if report.get("warnings") else {}),
                 "issues": report.get("issues") or [], "healthScore": score, "pass": verdict,
                 "round": int(state.get("round") or 0), "retarget": (state.get("rigged") or {}).get("params")},
    }


def plan_fix(state: dict[str, Any]) -> dict[str, Any] | None:
    """Only plan repairs for auto-fixable issue codes explicitly named in the structured diagnosis."""
    issues = (state.get("audit") or {}).get("issues") or []
    fixable_codes = {
        issue.get("code")
        for issue in issues
        if isinstance(issue, dict) and issue.get("autoFixable") is not False and issue.get("code")
    }
    plan: dict[str, Any] = {}
    if fixable_codes & REPAIRABLE and state.get("modelId") and not state.get("repaired"):
        plan["repair"] = True
    if fixable_codes & CLEAN_FIXABLE:
        plan["clean"] = True
    if fixable_codes & RETARGET_FIXABLE:
        plan["retarget"] = _flipped_retarget(state)
    return plan or None


def _flipped_retarget(state: dict[str, Any]) -> dict[str, Any]:
    """Foot and clipping faults come from how the rest poses were matched: ground and deflect, and try the other
    way of matching on every odd attempt."""
    base = {**RETARGET_DEFAULTS, **(state.get("retarget") or {})}
    flip = int(state.get("attempt") or 0) % 2 == 1
    return {"groundFeet": True, "antiClip": True, "alignRestPose": (not base["alignRestPose"]) if flip
            else base["alignRestPose"]}


def judge_audit(state: dict[str, Any]) -> ResumeDecision:
    """Unattended: the linter's verdict decides; a failed one goes to the step that answers its issues, at most
    `maxRework` times."""
    report = state.get("audit") or {}
    if report.get("pass") is not False:
        return {"action": "approve"}
    plan = plan_fix(state)
    if plan and int(state.get("round") or 0) < _max_rework():
        return {"action": "revise", "note": _issue_text(report), "formValues": {"fix": plan}}
    return {"action": "approve"}


def _clean_fix(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise Problem(422, tr("返工方案必须是对象"), code="WORKFLOW_BAD_INPUT")
    fix: dict[str, Any] = {}
    if raw.get("retarget"):
        if not isinstance(raw["retarget"], dict) or set(raw["retarget"]) - set(RETARGET_KEYS):
            raise Problem(422, tr("重定向参数无效"), code="WORKFLOW_BAD_INPUT")
        fix["retarget"] = dict(raw["retarget"])
    if raw.get("repair"):
        fix["repair"] = True
    if raw.get("clean"):
        fix["clean"] = True
    if raw.get("edit"):
        fix["edit"] = _clean_edit(raw["edit"])
    return fix


def _clean_edit(raw: Any) -> dict[str, Any]:
    """The checks of /production/motion/edit, answered as a 422 the person can read."""
    if not isinstance(raw, dict):
        raise Problem(422, tr("动作编辑参数必须是对象"), code="WORKFLOW_BAD_INPUT")
    try:
        return production._build_motion_edit_params(production.MotionEditRequest(**raw))
    except ValidationError as exc:
        raise Problem(422, tr("动作编辑参数无效"), code="WORKFLOW_BAD_INPUT") from exc
    except HTTPException as exc:
        raise Problem(422, str(exc.detail), code="WORKFLOW_BAD_INPUT") from exc


def _frame_notes(state: dict[str, Any], decision: ResumeDecision) -> list[dict[str, Any]]:
    found = [{"frame": fid, "note": str(item["note"])} for fid, item in (decision.get("itemDecisions") or {}).items()
             if item.get("note")]
    if decision.get("note"):
        found.append({"frame": "", "note": str(decision["note"])})
    return found


def apply_audit(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    report = state.get("audit") or {}
    round_no = int(state.get("round") or 0)
    notes = [*(state.get("feedback") or []), *_frame_notes(state, decision)]
    if decision.get("action") == "revise" and round_no < _max_rework():
        asked = (decision.get("formValues") or {}).get("fix")
        fix = _clean_fix(asked) if asked else (plan_fix(state) or {"retarget": _flipped_retarget(state)})
        overrides = {**(state.get("retargetOverrides") or {}), **fix.get("retarget", {})}
        again = "fix" if fix.get("repair") or fix.get("edit") or fix.get("clean") else "retarget"
        return {
            "round": round_no + 1, "retargetOverrides": overrides, "feedback": notes,
            "fixPlan": {"repair": bool(fix.get("repair")), "clean": bool(fix.get("clean")), "edit": fix.get("edit")},
            "history": [{"node": "audit", "decision": "revise", "route": again}],
        }
    update: dict[str, Any] = {"feedback": notes, "history": [{"node": "audit", "decision": "approve"}]}
    if report.get("pass") is False or decision.get("action") == "revise":
        _doubts(state, notes, round_no)
        update["passed"] = False
    else:
        update["passed"] = True
    return update


def _doubts(state: dict[str, Any], notes: list[dict[str, Any]], tried: int) -> None:
    ctx = _ctx()
    for issue in (state.get("audit") or {}).get("issues") or []:
        ctx.doubt({"componentId": "", "anchor": None, "tried": tried, "tool": issue.get("code") or "",
                   "nodeId": "audit", "what": tr("动作审片：{what}，请过目", what=issue.get("message") or issue.get("code"))})
    for note in notes:
        ctx.doubt({"componentId": note["frame"], "anchor": None, "tried": tried, "tool": "", "nodeId": "audit",
                   "what": tr("批注没能改掉：{note}", note=note["note"])})


def route_audit(state: dict[str, Any]) -> str | None:
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == "audit" and "decision" in entry:
            return entry.get("route") if entry["decision"] == "revise" else None
    return None


# ---------------------------------------------------------------- fix


def fix(state: dict[str, Any]) -> dict[str, Any]:
    """Edit the clip (/production/motion/edit) and/or repair the character's rig (/production/rig/repair); the
    retarget that follows applies the result."""
    ctx = _ctx()
    store = ctx.store
    plan = state.get("fixPlan") or {}
    update: dict[str, Any] = {"fixPlan": None}
    round_no = int(state.get("round") or 0)
    if plan.get("clean"):
        motion = state["motion"]

        def run_clean() -> dict[str, Any]:
            src_meta = store.asset(motion["assetId"])
            with store.open_asset_path(motion["assetId"]) as path:
                digest = file_digest(path)
                cleaned_bytes, report = motion_edit.clean_motion_clip(
                    path,
                    foot_contact_ik=True,
                    root_motion_mode="in_place" if state.get("rootMotionMode") == "in_place" else "world",
                    store=store,
                    asset_id=motion["assetId"],
                )
            out = ctx.new_dir() / "cleaned_fix_motion.glb"
            out.write_bytes(cleaned_bytes)
            stem = Path(str(src_meta.get("name") or "motion")).stem
            rec = production._import_asset(
                store, out, source="motion", parent_id=motion["assetId"],
                name=planner.sanitize_name(f"{stem}_clean", "cleaned_motion", max_len=60),
                category=production.motion_asset_category(out), operation={"kind": "motion_clean", "parentId": motion["assetId"], "inputSha256": digest,
                           "spikesFixed": report["spikesFixed"], "footContactsLocked": report["footContactsLocked"],
                           **motion_doc.inherited_loop(store, motion["assetId"])},
                skeleton_standard=src_meta.get("skeletonStandard"),
                motion_category=src_meta.get("motionCategory"),
            )
            motion_doc.copy_rig_profile(store, motion["assetId"], rec["id"])
            return {"record": rec, "report": report}

        res = _once(ctx, f"fix:clean:{round_no}:{_inputs(motion['assetId'])}", run_clean)
        update["motion"] = _asset(res["record"], "clean")
        update["cleaned"] = res["report"]
    if plan.get("edit"):
        motion = state["motion"]
        params = plan["edit"]

        def edit() -> dict[str, Any]:
            src_meta = store.asset(motion["assetId"])
            with store.open_asset_path(motion["assetId"]) as path:
                try:
                    data = motion_edit.edit_motion(
                        path, dict(params), clip_index=0, store=store, asset_id=motion["assetId"]
                    )
                except Problem:
                    raise
                except Exception as exc:
                    raise ProductionError(tr("动作编辑处理失败，请检查骨骼与帧参数"), str(exc)) from exc
                digest = file_digest(path)
            out = ctx.new_dir() / "edited_motion.glb"
            out.write_bytes(data)
            stem = Path(str(src_meta.get("name") or "motion")).stem
            rec = production._import_asset(store, out, source="motion", parent_id=motion["assetId"], name=planner.sanitize_name(
                f"{stem}_edit", "edited_motion", max_len=60),
                category=production.motion_asset_category(out), operation={"kind": "motion_edit", "clipIndex": 0, "parentId": motion["assetId"], "inputSha256": digest,
                           "params": params, **motion_doc.inherited_loop(store, motion["assetId"])},
                skeleton_standard=src_meta.get("skeletonStandard"),
                motion_category=src_meta.get("motionCategory"),
            )
            motion_doc.copy_rig_profile(store, motion["assetId"], rec["id"])
            return rec

        update["motion"] = _asset(_once(ctx, f"fix:edit:{round_no}:{_inputs(motion['assetId'], params)}", edit), "edit")
    if plan.get("repair") and state.get("modelId"):
        def repair() -> dict[str, Any]:
            try:
                return rig_linter.repair_asset(store, state["modelId"], clean_skin_weights=True)["asset"]
            except (Problem, ProductionError):
                raise
            except Exception as exc:
                raise ProductionError(tr("骨架蒙皮自动修复失败"), str(exc)) from exc

        update["modelId"] = _once(ctx, f"fix:repair:{round_no}:{_inputs(state['modelId'])}", repair)["id"]
        update["repaired"] = True
    return update


# ---------------------------------------------------------------- pack


def review_pack(state: dict[str, Any]) -> InterruptRequest:
    packed = state.get("packed") or {}
    return {
        "kind": "viewport_review", "title": tr("多片段合集"),
        "summary": tr("已把 {n} 段动作打包进角色，请在视口里看一眼", n=len(packed.get("clips") or [])),
        "items": [], "assetId": packed.get("assetId") or (state.get("rigged") or {}).get("assetId"), "expiresAt": None,
        "options": [{"action": "approve", "label": tr("完成"), "style": "primary"},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"clips": packed.get("clips") or []},
    }


def pack(state: dict[str, Any]) -> dict[str, Any]:
    """All clips retargeted onto the character and packed into one multi-clip GLB (/production/motion/pack-clips).
    Needs a character; without one the retargeted clip itself is what gets delivered."""
    ctx = _ctx()
    model_id = state.get("modelId")
    if not model_id:
        ctx.log(tr("没有指定角色，不做多片段打包"))
        return {"packed": None}
    motion = state["motion"]
    others = state.get("clips") or []
    # The name of the new motion is not known when the others are chosen: number it if one of them has it.
    taken, name, count = {c["name"].casefold() for c in character_set.check_clips(others)}, motion["name"], 1
    while name.casefold() in taken:
        count += 1
        name = f"{motion['name']} {count}"
    specs = [{"name": name, "assetId": motion["assetId"]}, *others]

    def make() -> dict[str, Any]:
        try:
            made = motion_library.pack_clips_into_glb(ctx.store, model_id, specs, name=state.get("packName"))
        except Problem:
            raise
        except Exception as exc:
            raise ProductionError(tr("多 Clip 打包失败"), str(exc)) from exc
        return {**made["asset"], "clips": made["clips"]}

    record = _once(ctx, f"pack:{_inputs(model_id, specs, state.get('packName'))}", make)
    return {"packed": {"assetId": record["id"], "name": record.get("name"), "clips": record.get("clips") or []}}


# ---------------------------------------------------------------- export


def export(state: dict[str, Any]) -> dict[str, Any]:
    """The engine package of /production/motion/export, only when the input asked for one."""
    asked = state.get("export")
    if not asked:
        return {"exported": None}
    from ... import motion_export

    ctx = _ctx()
    ids = [(state.get("rigged") or {}).get("assetId") or state["motion"]["assetId"]]
    try:
        result = motion_export.export_motion_package(
            ctx.store, motion_ids=ids, fmt=asked.get("format", "fbx"),
            skeleton_standard=asked.get("skeletonStandard", "source"), fps=int(asked.get("fps", 30)),
            root_motion_mode=asked.get("rootMotionMode", "in_place"), only_animation=bool(asked.get("onlyAnimation")),
            model_id=asked.get("modelId"), name=asked.get("name"), expected_credits=asked.get("expectedCredits"))
    except blender.BlenderError as exc:
        raise Problem(exc.status, exc.user_message, code=exc.code) from exc
    except ProductionError as exc:
        raise Problem(502, exc.user_message, code="MOTION_EXPORT_FAILED") from exc
    return {"exported": result}
