"""Steps of the workflows that design a motion: open what it starts from, design it, look at it, let a person confirm it,
put it into the library.

Whatever a decision may be refused for is refused in `validate_confirm`, before it is recorded; `apply_confirm` only
turns it into state and names the next step, and `route` only reads that name.
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from ... import designing, motion_doc, motion_edit, production
from ...i18n import tr
from ...motion_design import clips as library, design as planning, look, make, measure
from ...motion_design.rig import FPS, STANDARD
from ...motion_design.schema import longest
from ...store import Problem
from .. import gates, media_review
from ..types import InterruptRequest, ResumeDecision

LOOK = planning.LOOK
CURRENT = "current"  # the clip of a recorded motion that is to be changed
ALONE = 1  # further looks without a person while the measurements still find something


class DesignState(TypedDict, total=False):
    # Input (completed by `prepare`)
    prompt: str
    name: str | None
    pictures: list[dict[str, Any]]  # {"path", "seconds"}: references; None for a still
    videos: list[dict[str, str]]    # {"path", "name"}: their movement is taken over as clips
    referencesPath: str | None
    assetId: str | None             # the motion to change
    modelId: str | None             # the character the result is put on
    focus: dict[str, Any]           # what the person has in view: {"second", "bone"}
    # Progress
    under: str | None               # the motion the person's pose keys lie on, of one that has some
    design: dict[str, Any] | None
    sources: dict[str, dict[str, str]]  # clips the design may take besides those that ship with the app
    facts: dict[str, dict[str, Any]]    # what is measured of them
    given: dict[str, Any] | None    # pictures of the motion to change
    motion: dict[str, Any]          # {"name", "category"}
    plan: dict[str, Any]
    request: str                    # what was asked for first; `change` is what is asked for now
    change: str
    looked: bool                    # the model has seen the current design
    preview: dict[str, Any]
    previousPath: str | None
    rounds: int
    goto: str
    passed: bool
    delivered: dict[str, Any]
    notices: Annotated[list[str], operator.add]
    history: Annotated[list[dict[str, Any]], operator.add]


def _free(name: str, taken) -> str:
    number = 1
    while f"{name}{number}" in taken:
        number += 1
    return f"{name}{number}"


# ------------------------------------------------------------------------------------------------------------ open
def open_sources(state: DesignState) -> dict[str, Any]:
    """The motion to change, as its design or as a clip, and the movement in the attached videos."""
    ctx: Any = gates.context()
    store, sources, facts, notices = ctx.store, {}, {}, []
    out: dict[str, Any] = {}
    ident = state.get("assetId")

    def take(name: str, source: library.Source, shows: str) -> dict[str, Any]:
        clip = library.opened(store, source)
        sources[name], facts[name] = source, library.facts(clip["motion"], clip["loop"], shows)
        return clip

    def notice(said: str) -> None:
        notices.append(said)
        ctx.log(said)

    def recorded(name: str, source: library.Source, shows: str, title: str) -> dict[str, Any]:
        clip = take(name, source, shows)
        if facts[name]["seconds"] > longest():
            notice(tr("「{name}」长 {seconds} 秒，一个动作最长 {limit} 秒，只能用到其中一段。要保留全长，请先剪成几段分别修改",
                      name=title, seconds=f"{facts[name]['seconds']:g}", limit=f"{longest():g}"))
        return clip

    if ident:
        asset, made, keyed = store.asset(ident), make.of_asset(store, ident), motion_doc.kept(store, ident)
        out["under"] = keyed.baseAssetId if keyed else None
        name = made["title"] if made else str(asset.get("name") or ident).removesuffix(".glb")
        if made:
            for key, source in made["clips"].items():
                if "assetId" in source:
                    take(key, source, "recorded motion the current design starts from")
            solved, found = make.checked(made["design"], made["clips"], store)
            if keyed:
                solved, _ = make.with_keys(store, keyed, solved, loop=made["design"]["loop"])
            out.update(design=made["design"], request=made["prompt"], given={
                **make.pictures(made["design"], solved, ctx.new_dir(), "given"), "issues": [one.out() for one in found]})
        else:
            motion = recorded(CURRENT, {"assetId": out["under"] or ident}, "the motion to change", name)["motion"]
            out["given"] = make.pictures(None, library.opened(store, {"assetId": ident})["motion"] if keyed else motion, ctx.new_dir(), "given")
        out["motion"] = {"name": name, "category": asset.get("motionCategory")}
    for video in state.get("videos") or []:
        ctx.check_cancelled()
        ctx.log(tr("正在读取视频里的动作：{name}", name=video["name"]))
        try:
            asset = ctx.kept(f"video:{video['path']}", lambda video=video: make.filmed(store, Path(video["path"]), Path(video["name"]).stem))
            recorded(_free("video", sources), {"assetId": asset["id"]},
                     f"the movement of the person in the attached video {video['name']}, read from its pictures", video["name"])
        except production.NoMovement as exc:  # any other failure says nothing about the video
            notice(tr("没能从「{name}」里读出人的动作，只按画面参考：{reason}", name=video["name"], reason=exc.user_message))
    return {**out, "sources": sources, "facts": facts, "notices": notices}


# ---------------------------------------------------------------------------------------------------------- design
def _shown(state: DesignState) -> dict[str, Any]:
    """The latest pictures and measurements of the motion."""
    return state.get("preview") or state.get("given") or {}


def _pictures(state: DesignState) -> list[designing.Picture]:
    """The references, and the current state once there is one."""
    return [*designing.references(state.get("pictures") or []),
            *(designing.Picture(f"CURRENT at {row['seconds']:.2f} s {row['name']}", Path(row["path"]).read_bytes(), "current") for row in _shown(state).get("moments") or [])]


def _keyed(state: DesignState) -> motion_doc.MotionDocumentModel | None:
    return motion_doc.kept(gates.context().store, state["assetId"]) if state.get("under") else None


def _by_hand(state: DesignState) -> str:
    """The poses a person set, which are in the pictures and in no design."""
    keyed = _keyed(state)
    rows = sorted({(key.frame, key.bone) for key in keyed.overrides}) if keyed else []
    return ("A person has set poses by hand: " + "; ".join(f"{bone} at {frame / keyed.fps:.2f} s" for frame, bone in rows)
            + ". They are not in the design. They are laid over whatever the design gives, and the pictures have them. Leave them to that.") if rows else ""


def _about(state: DesignState, opening: bool) -> str:
    """What the person's words refer to. `opening`: this is the first request of the run. What was in view then belongs to the
    words the run was started with: of a recorded motion they are the request, of a designed one the first change."""
    ident = state.get("under") or state.get("assetId")
    recorded = bool(ident) and (state.get("sources") or {}).get(CURRENT) == {"assetId": ident}
    focus = (state.get("focus") or {}) if recorded or opening else {}
    seen = [f"second {focus['second']:g}" if focus.get("second") is not None else "", f"the bone {focus['bone']}" if focus.get("bone") else ""]
    said = [f"`request` asks to change the recorded motion `{CURRENT}`." if recorded else "",
            f"`{'request' if recorded else 'change'}` was written while looking at {' and '.join(filter(None, seen))} of the motion as it was." if any(seen) else "",
            _by_hand(state)]
    return " ".join(filter(None, said))


def design(state: DesignState) -> dict[str, Any]:
    ctx: Any = gates.context()
    current, change = state.get("design"), (state.get("change") or "").strip()
    request, opening = state.get("request") or state["prompt"], not state.get("preview")
    if opening and current:
        if not state.get("assetId"):  # a design that was handed over
            return {"plan": {"planner": "given"}, "looked": True, "goto": ""}
        change = state["prompt"]
    looking = change == LOOK

    def asked(attempt: int) -> None:
        ctx.check_cancelled()
        ctx.log(tr("方案有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt) if attempt else
                tr("模型正在对照画面检查自己的动作") if looking else tr("正在按意见修改动作") if current else tr("正在设计动作"))

    result = planning.plan(
        ctx.store, request, previous=current, change=change, about=_about(state, opening), looking=looking, clips=state.get("facts") or {},
        pictures=_pictures(state), found=[issue["what"] for issue in _shown(state).get("issues") or []] if current else [], on_call=asked)
    plan = {key: result[key] for key in ("planner", "model", "skill", "calls")}
    plan["goal"] = media_review.goal(state, change, looking)
    if result["kept"]:
        ctx.log(tr("模型看过画面，没有需要改的"))
        return {"plan": plan, "looked": True, "change": "", "goto": "confirm", "notices": result["notices"]}
    ctx.log(tr("方案来自 {planner}", planner=result["model"]))
    known = state.get("motion") or {}
    return {"design": result["design"], "request": request, "motion": {"name": state.get("name") or known.get("name") or result["name"], "category": result["category"]},
            "plan": plan, "looked": looking, "change": "", "goto": "", "passed": False, "delivered": {}, "notices": result["notices"]}


# --------------------------------------------------------------------------------------------------------- preview
def _left(keys: list[motion_doc.PoseKeyOverride]) -> str:
    """What is said of the keys that the new motion has no frame or no joint for."""
    names = {row["canonical"]: row["label"] for row in motion_edit.CORE_HUMANOID_SLOTS}
    rows = [tr("第 {frame} 帧的 {bone}", frame=key.frame, bone=names.get(key.bone, key.bone)) for key in keys]
    return tr("新动作里没有这些关键帧所在的那一帧或那个关节，它们不会带过来，仍留在修改前的版本里：{keys}", keys="、".join(rows)) if rows else ""


def preview(state: DesignState) -> dict[str, Any]:
    """The design as a motion, measured and drawn. Then the model sees once what it designed."""
    ctx: Any = gates.context()
    solved, found = make.checked(state["design"], state.get("sources") or {}, ctx.store)
    keyed, left = _keyed(state), []
    if keyed:
        solved, left = make.with_keys(ctx.store, keyed, solved, loop=state["design"]["loop"])
    folder = ctx.new_dir()
    shown = {**make.pictures(state["design"], solved, folder, "motion"), "issues": [one.out() for one in found],
             "folder": folder.relative_to(folder.parents[2]).as_posix(), "left": _left(left)}
    if left:
        ctx.log(shown["left"])
    for one in found:
        ctx.log(str(one))
    review = media_review.prepare(ctx, media_review.VIDEO, given=state["plan"]["planner"] == "given")
    path, count = folder / "movement.mp4", solved.motion.frames
    if not review.skipped:
        frames = look.sequence(solved.motion, range(count), rods=look.lines(state["design"], solved))
        media_review.movie(ctx, path, frames, count, FPS)
    check = review.assess(path, count=count, rate=FPS, goal=state["plan"].get("goal", state["prompt"]),
                          references=state.get("pictures"), scope="This is the solved motion on a standard skeleton, not the final skinned character. Judge movement only.")
    shown["mediaReview"] = check
    if check["decision"] == "revise":
        shown["issues"].append(measure.Finding("", check["start"], check["end"], check["note"]).out())
    if state["looked"] or (state.get("rounds") and not shown["issues"]):
        return {"preview": shown, "goto": "", "passed": False}
    return {"preview": shown, "change": LOOK, "goto": "design", "passed": False}


# --------------------------------------------------------------------------------------------------------- confirm
def confirm(state: DesignState) -> dict[str, Any]:
    return {}


def review_confirm(state: DesignState) -> InterruptRequest:
    shown, design_ = state["preview"], state["design"]
    issues = shown["issues"]
    views = (("motion", tr("动态预览"), shown["filmPath"]), ("before", tr("修改前"), state.get("previousPath") or (state.get("given") or {}).get("filmPath")),
             ("moments", tr("关键时刻"), shown["sheetPath"]))
    summary = " · ".join([tr("{seconds} 秒", seconds=f"{design_['seconds']:g}"), tr("循环") if design_["loop"] else tr("播放一次"),
                          tr("技术检查通过") if not issues else tr("检查发现 {n} 处问题", n=len(issues))])
    return {
        "kind": "viewport_review", "title": tr("动作确认"), "summary": media_review.summary(summary, shown), "assetId": None,
        "personOnly": media_review.decision(shown) in ("revise", "unavailable") and judge_confirm(state)["action"] != "review",
        "items": [{"id": key, "label": label, "imagePath": path, "status": "pending"} for key, label, path in views if path],
        "options": [
            {"action": "approve", "label": tr("动作满意，入库"), "style": "primary"},
            {"action": "review", "label": tr("让模型对照画面再改一轮"), "style": "secondary"},
            {"action": "revise", "label": tr("按意见修改"), "style": "secondary", "requiresNote": True},
            {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"issues": [{**issue, "from": "preview"} for issue in issues], "previewPath": shown["sheetPath"], "beats": design_["beats"],
                 "motion": state["motion"], "notes": [*(state.get("notices") or []), *filter(None, [shown.get("left")])]},
    }


def validate_confirm(decision: ResumeDecision, state: DesignState) -> None:
    if decision.get("action") not in ("revise", "review"):
        return
    if decision["action"] == "revise" and not (decision.get("note") or "").strip():
        raise Problem(422, tr("请写下修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    designing.check_rounds(state.get("rounds", 0))


def judge_confirm(state: DesignState) -> ResumeDecision:
    """Without a person the model gets one more look while the measurements still find something. What is left then is
    kept for the person as doubts."""
    limit = min(ALONE, int(gates.context().policy()["maxRework"]))
    if state["preview"]["issues"] and state["plan"]["planner"] != "given" and state.get("rounds", 0) < limit:
        return {"action": "review"}
    return {"action": "approve"}


def apply_confirm(state: DesignState, decision: ResumeDecision) -> dict[str, Any]:
    action = decision["action"]
    history = [{"node": "confirm", "decision": action}]
    if action in ("revise", "review"):
        return {"change": LOOK if action == "review" else decision["note"].strip(), "goto": "design", "rounds": state.get("rounds", 0) + 1,
                "previousPath": state["preview"]["filmPath"], "history": history}
    for issue in state["preview"]["issues"]:
        gates.context().doubt({"componentId": issue["part"], "what": issue["what"], "tried": state.get("rounds", 0), "nodeId": "confirm"})
    return {"passed": True, "goto": "", "history": history}


# --------------------------------------------------------------------------------------------------------- deliver
def deliver(state: DesignState) -> dict[str, Any]:
    ctx: Any = gates.context()
    sources = state.get("sources") or {}
    solved, _ = make.checked(state["design"], sources, ctx.store)
    record = make.save(
        ctx.store, state["design"], sources, solved=solved, name=state["motion"]["name"], category=state["motion"]["category"],
        prompt=state.get("request") or state["prompt"], model_id=state.get("modelId"), parent_id=state.get("assetId"),
        made_by={key: state["plan"][key] for key in ("planner", "model") if state["plan"].get(key)}, keyed=_keyed(state))
    return {"delivered": {"assetId": record["id"], "name": record["name"], "skeleton": record.get("skeletonStandard") or STANDARD},
            "notices": [*filter(None, [state["preview"].get("left")])]}


def route(state: DesignState) -> str | None:
    return state.get("goto") or None
