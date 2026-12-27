"""Steps that design a motion: open what it starts from, design it, look at it, let a person confirm it, put it into the
library. What is no design work goes to an agent with the workshop's tools (workshop_steps).

Whatever a decision may be refused for is refused in `validate_confirm`, before it is recorded; `apply_confirm` only
turns it into state and names the next step, and `route` only reads that name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ... import designing, motion_doc, motion_edit, production
from ...i18n import tr
from ...motion_design import clips as library, design as planning, limit, look, make, measure
from ...motion_design.rig import FPS, STANDARD
from ...motion_design.schema import longest
from ...store import Problem
from .. import gates, media_review
from ..types import InterruptRequest, ResumeDecision
from .state import MotionState

LOOK = planning.LOOK
CURRENT = "current"  # the clip of a recorded motion that is to be changed


def _free(name: str, taken) -> str:
    number = 1
    while f"{name}{number}" in taken:
        number += 1
    return f"{name}{number}"


# ------------------------------------------------------------------------------------------------------------ open
def open_sources(state: MotionState) -> dict[str, Any]:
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
            try:
                clip = recorded(CURRENT, {"assetId": out["under"] or ident}, "the motion to change", name)
                seen = library.opened(store, {"assetId": ident}) if keyed else clip
            except (ValueError, Problem) as exc:  # no clip in it, or a skeleton that nobody said the bones of
                if isinstance(exc, Problem) and exc.code != "RIG_MAP_REQUIRED":
                    raise
                notice(tr("「{name}」不能按动作设计来改（{reason}），交给 Agent 用工坊的工具来做", name=name, reason=str(exc)))
                return {"goto": "make", "notices": notices}
            out["given"] = make.pictures(None, seen["motion"], ctx.new_dir(), "given")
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
    return {**out, "sources": sources, "facts": facts, "goto": "", "notices": notices}


# ---------------------------------------------------------------------------------------------------------- design
def _shown(state: MotionState) -> dict[str, Any]:
    """The latest pictures and measurements of the motion."""
    return state.get("preview") or state.get("given") or {}


def _pictures(state: MotionState) -> list[designing.Picture]:
    """The references, and the current state once there is one."""
    return [*designing.references(state.get("pictures") or []),
            *(designing.Picture(f"CURRENT at {row['seconds']:.2f} s {row['name']}", Path(row["path"]).read_bytes(), "current") for row in _shown(state).get("moments") or [])]


def _keyed(state: MotionState) -> motion_doc.MotionDocumentModel | None:
    return motion_doc.kept(gates.context().store, state["assetId"]) if state.get("under") else None


def _by_hand(state: MotionState) -> str:
    """The poses a person set, which are in the pictures and in no design."""
    keyed = _keyed(state)
    rows = sorted({(key.frame, key.bone) for key in keyed.overrides}) if keyed else []
    return ("A person has set poses by hand: " + "; ".join(f"{bone} at {frame / keyed.fps:.2f} s" for frame, bone in rows)
            + ". They are not in the design. They are laid over whatever the design gives, and the pictures have them. Leave them to that.") if rows else ""


def _about(state: MotionState, opening: bool) -> str:
    """What the person's words refer to. `opening`: this is the first request of the run. What was in view then belongs to the
    words the run was started with: of a recorded motion they are the request, of a designed one the first change."""
    ident = state.get("under") or state.get("assetId")
    recorded = bool(ident) and (state.get("sources") or {}).get(CURRENT) == {"assetId": ident}
    second = state.get("second") if recorded or opening else None
    said = [f"`request` asks to change the recorded motion `{CURRENT}`." if recorded else "",
            f"`{'request' if recorded else 'change'}` was written while looking at second {second:g} of the motion as it was." if second is not None else "",
            _by_hand(state)]
    return " ".join(filter(None, said))


def design(state: MotionState) -> dict[str, Any]:
    ctx: Any = gates.context()
    current, change = state.get("design"), (state.get("change") or "").strip()
    request, opening = state.get("request") or state["prompt"], not state.get("preview")
    if opening and current:
        change = state["prompt"]
    looking = change == LOOK

    def asked(attempt: int) -> None:
        ctx.check_cancelled()
        ctx.log(tr("方案有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt) if attempt else
                tr("模型正在对照画面检查自己的动作") if looking else tr("正在按意见修改动作") if current else tr("正在设计动作"))

    result = planning.plan(
        ctx.store, request, previous=current, change=change, about=_about(state, opening), mark=_kept_to(state) if looking else state.get("mark"), tools=opening, looking=looking, clips=state.get("facts") or {},
        pictures=_pictures(state), found=[issue["what"] for issue in _shown(state).get("issues") or []] if current else [], on_call=asked)
    plan = {key: result[key] for key in ("planner", "model", "skill", "calls")}
    plan["goal"] = media_review.goal(state, change, looking)
    if result["kept"]:
        ctx.log(tr("模型看过画面，没有需要改的"))
        return {"plan": plan, "looked": True, "change": "", "goto": "confirm", "notices": result["notices"]}
    if result.get("tools"):
        said = tr("这件事不是设计动作，交给 Agent 用工坊的工具来做：{why}", why=result["tools"])
        ctx.log(said)
        return {"plan": plan, "goto": "make", "notices": [*result["notices"], said]}
    # A look at what went further than the mark puts it right as a whole. Words that ask for more hold to the mark again.
    beyond = result["outside"] or (state.get("beyond") if looking else None)
    ctx.log(tr("方案来自 {planner}", planner=result["model"]))
    known = state.get("motion") or {}
    return {"design": result["design"], "request": request, "motion": {"name": state.get("name") or known.get("name") or result["name"], "category": result["category"]},
            "plan": plan, "looked": looking, "change": "", "goto": "", "beyond": beyond, "passed": False, "delivered": {}, "notices": result["notices"]}


# --------------------------------------------------------------------------------------------------------- preview
def _failing(shown: dict[str, Any]) -> list[dict[str, Any]]:
    """What the design asks for and did not get. The other issues say what is measured of the body, which may be meant that way."""
    return [issue for issue in shown["issues"] if issue["fails"]]


def _kept_to(state: MotionState) -> limit.Mark | None:
    """The mark the current design is limited to."""
    return None if state.get("beyond") else state.get("mark")


def _further(state: MotionState) -> list[str]:
    """What a person is told when the motion is changed beside the mark too."""
    return [tr("选中的部分之外也改了：{why}", why=state["beyond"].strip())] if state.get("beyond") else []


def _named(keys: list[motion_doc.PoseKeyOverride]) -> str:
    names = {row["canonical"]: row["label"] for row in motion_edit.CORE_HUMANOID_SLOTS}
    return "、".join(tr("第 {frame} 帧的 {bone}", frame=key.frame, bone=names.get(key.bone, key.bone)) for key in keys)


def _of_keys(left: list[motion_doc.PoseKeyOverride], held: list[motion_doc.PoseKeyOverride]) -> list[str]:
    """What a person is told of the poses set by hand: `left` have no frame or joint in the new motion, `held` are where the change was asked for."""
    return [
        *([tr("新动作里没有这些关键帧所在的那一帧或那个关节，它们不会带过来，仍留在修改前的版本里：{keys}", keys=_named(left))] if left else []),
        *([tr("选中的部分里有你摆好的姿势，它们保持原样：{keys}。要改它们，请在时间轴上重新摆或删掉", keys=_named(held))] if held else [])]


def preview(state: MotionState) -> dict[str, Any]:
    """The design as a motion, measured and drawn. Then the model sees once what it designed."""
    ctx: Any = gates.context()
    solved, found = make.checked(state["design"], state.get("sources") or {}, ctx.store)
    keyed, mark, left = _keyed(state), _kept_to(state), []
    if mark:
        solved, found = limit.seen(ctx.store, state.get("under") or state["assetId"], state["design"], solved, mark, keyed=keyed)
    if keyed:
        solved, left = make.with_keys(ctx.store, keyed, solved, loop=state["design"]["loop"])
    folder = ctx.new_dir()
    shown = {**make.pictures(state["design"], solved, folder, "motion"), "issues": [one.out() for one in found],
             "folder": folder.relative_to(folder.parents[2]).as_posix(), "keys": _of_keys(left, limit.held(mark, keyed) if mark and keyed else [])}
    for said in shown["keys"]:
        ctx.log(said)
    for one in found:
        ctx.log(str(one))
    review = media_review.prepare(ctx, media_review.VIDEO)
    path, count = folder / "movement.mp4", solved.motion.frames
    if not review.skipped:
        frames = look.sequence(solved.motion, range(count), rods=look.lines(state["design"], solved))
        review.movie(path, frames, count, FPS)
    check = review.assess(path, count=count, rate=FPS, goal=state["plan"].get("goal", state["prompt"]),
                          references=state.get("pictures"), scope="This is the solved motion on a standard skeleton, not the final skinned character. Judge movement only."
                          + (f" Only {limit.named(mark)} may change; everything else in it is as it was before the request and stays so." if mark else ""))
    shown["mediaReview"] = check
    if check["decision"] == "revise":
        shown["issues"].append(measure.Finding("", check["start"], check["end"], check["note"]).out())
    if state["looked"] or (state.get("rounds") and not _failing(shown)):
        return {"preview": shown, "goto": "", "passed": False}
    return {"preview": shown, "change": LOOK, "goto": "design", "passed": False}


# --------------------------------------------------------------------------------------------------------- confirm
def confirm(state: MotionState) -> dict[str, Any]:
    return {}


def review_confirm(state: MotionState) -> InterruptRequest:
    shown, design_ = state["preview"], state["design"]
    issues, failing = shown["issues"], _failing(shown)
    views = (("motion", tr("动态预览"), shown["filmPath"]), ("before", tr("修改前"), state.get("previousPath") or (state.get("given") or {}).get("filmPath")),
             ("moments", tr("关键时刻"), shown["sheetPath"]))
    summary = " · ".join([tr("{seconds} 秒", seconds=f"{design_['seconds']:g}"), tr("循环") if design_["loop"] else tr("播放一次"),
                          tr("技术检查通过") if not failing else tr("检查发现 {n} 处问题", n=len(failing))])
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
                 "motion": state["motion"], "notes": [*(state.get("notices") or []), *_further(state), *shown["keys"]]},
    }


def validate_confirm(decision: ResumeDecision, state: MotionState) -> None:
    if decision.get("action") == "revise" and not gates.in_words(decision):
        raise Problem(422, tr("请写下修改意见"), code="WORKFLOW_NOTE_REQUIRED")


def judge_confirm(state: MotionState) -> ResumeDecision:
    """Without a person the model looks again while the design does not get what it asks for, `maxRework` times at most.
    What is left then is kept for the person as doubts."""
    limit = gates.context().policy()["maxRework"]
    if _failing(state["preview"]) and state.get("rounds", 0) < limit:
        return {"action": "review"}
    return {"action": "approve"}


def apply_confirm(state: MotionState, decision: ResumeDecision) -> dict[str, Any]:
    action = decision["action"]
    history = [{"node": "confirm", "decision": action}]
    if action in ("revise", "review"):
        return {"change": LOOK if action == "review" else gates.in_words(decision), "goto": "design", "rounds": state.get("rounds", 0) + 1,
                "previousPath": state["preview"]["filmPath"], "history": history}
    for issue in _failing(state["preview"]):
        gates.context().doubt({"componentId": issue["part"], "what": issue["what"], "tried": state.get("rounds", 0), "nodeId": "confirm"})
    return {"passed": True, "goto": "", "history": history}


# --------------------------------------------------------------------------------------------------------- deliver
def deliver(state: MotionState) -> dict[str, Any]:
    ctx: Any = gates.context()
    sources = state.get("sources") or {}
    solved, _ = make.checked(state["design"], sources, ctx.store)
    record = make.save(
        ctx.store, state["design"], sources, solved=solved, name=state["motion"]["name"], category=state["motion"]["category"],
        prompt=state.get("request") or state["prompt"], model_id=state.get("modelId"), parent_id=state.get("assetId"), mark=_kept_to(state),
        made_by={key: state["plan"][key] for key in ("planner", "model") if state["plan"].get(key)}, keyed=_keyed(state))
    return {"delivered": {"assetId": record["id"], "name": record["name"], "skeleton": record.get("skeletonStandard") or STANDARD},
            "notices": [*_further(state), *state["preview"]["keys"]]}


def route(state: MotionState) -> str | None:
    return state.get("goto") or None
