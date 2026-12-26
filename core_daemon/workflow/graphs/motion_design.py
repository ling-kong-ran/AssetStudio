"""The motion workshop's input box: a motion from words, pictures and videos, or a change of the one that is open.

The model decides what happens when; a solver makes the body do it and measures the result; the model looks at the
pictures once and corrects them; a person confirms. The tools of the workshop (rigging, retargeting, packing, export)
are the other workflows of this input box, in which an agent works with them (workshops.py)."""

from __future__ import annotations

import functools
from typing import Any

from ... import agent_files, input_checks
from ...i18n import tr
from ...motion_design import clips, schema
from ...store import Problem
from .. import inputs, media_review, registry
from ..motion_steps import design_steps as steps
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition

STAGES = (StageSpec("design", tr("方案")), StageSpec("look", tr("预览与确认")), StageSpec("deliver", tr("入库")))
INPUT = frozenset({"prompt", "attachments", "context", "name", "design"})
WORKED_OUT = frozenset({"pictures", "videos", "referencesPath", "assetId", "modelId", "focus", "motion"})
CONTEXT = frozenset({"targetModelId"})
OF_THE_OPEN_ONE = frozenset({"assetId", "assetName", "currentFrame", "currentTime", "totalFrames", "selectedBone"})

NODES = (
    NodeSpec(id="open_sources", label=tr("读取已有动作"), stage="design", fn=steps.open_sources, next="design",
             saves=tr("当前动作和视频里的动作"), redo=tr("重新读取"), writes=("sources", "facts")),
    NodeSpec(id="design", label=tr("设计动作"), stage="design", by="ai", fn=steps.design, next="preview", route=steps.route, routes=("confirm",),
             saves=tr("分部位、分时刻的动作方案"), redo=tr("重新设计"), guided=True, skills=(steps.planning.GUIDE,), writes=("design", "motion", "plan")),
    NodeSpec(id="preview", label=tr("求解与检查"), stage="look", fn=steps.preview, next="confirm", route=steps.route, routes=("design",),
             saves=tr("动态预览、关键时刻和检查结果"), redo=tr("重新求解"), reads=("design",), writes=("preview",)),
    NodeSpec(id="confirm", label=tr("动作确认"), stage="look", fn=steps.confirm, next="deliver", review=steps.review_confirm, judge=steps.judge_confirm,
             apply=steps.apply_confirm, route=steps.route, routes=("design",), validate_decision=steps.validate_confirm,
             saves=tr("确认的版本"), redo=tr("按意见修改方案并重新预览"), reads=("design", "preview", "motion", "plan"), writes=("passed",)),
    NodeSpec(id="deliver", label=tr("入库"), stage="deliver", fn=steps.deliver, saves=tr("动作资产，指定了角色时已套在角色身上"), redo=tr("重新入库"),
             reads=("design", "motion", "plan"), writes=("delivered",)),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _context(store, raw: Any, edit: bool) -> dict[str, Any]:
    allowed = CONTEXT | (OF_THE_OPEN_ONE if edit else frozenset())
    if raw is not None and (not isinstance(raw, dict) or set(raw) - allowed):
        raise _fail(tr("输入框附带的信息无效，可以有：{names}", names=", ".join(sorted(allowed))))
    context = {key: value for key, value in (raw or {}).items() if value not in (None, "")}
    for key in ("assetId", "targetModelId"):
        if key in context:
            store.check_asset_access(str(context[key]))
    if edit and "assetId" not in context:
        raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key="assetId"))
    second = context.get("currentTime")
    if second is not None and (isinstance(second, bool) or not isinstance(second, (int, float))):
        raise _fail(tr("{field} 必须是数字", field="currentTime"))
    model = context.get("targetModelId")
    if edit and not model and store.asset(context["assetId"]).get("category") == "character_anim":
        model = context["assetId"]  # a character stays the character it is
    return {"context": context, "assetId": context.get("assetId"), "modelId": model,
            "focus": {key: value for key, value in (("second", second), ("bone", context.get("selectedBone"))) if value is not None}}


def prepare(edit: bool, store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    from ...references import workshop_pictures

    completed = inputs.is_completed(raw, INPUT, WORKED_OUT)
    # A video is read twice: as pictures that show what is meant, and for the movement of the person in it.
    files = agent_files.attachment_files(store, raw.get("videos") if completed else raw.get("attachments"))
    pictures = inputs.kept_pictures(store, raw["pictures"]) if completed else workshop_pictures(store, raw.get("attachments"))
    try:
        # A reference says what is wanted as well as words do.
        prompt = "" if not str(raw.get("prompt") or "").strip() and pictures and not edit else input_checks.validate_prompt(raw.get("prompt"))
    except input_checks.InputError as exc:
        raise _fail(exc.user_message) from exc
    name, design = raw.get("name"), raw.get("design")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise _fail(tr("{field} 必须是非空字符串。", field="name"))
    videos = [{"path": str(path), "name": said, "kind": kind} for said, kind, path in files if kind == "video"]
    data: dict[str, Any] = {
        "prompt": prompt, "name": name.strip() if name else None, "pictures": pictures, "videos": videos,
        "referencesPath": inputs.overview(store, pictures), **_context(store, raw.get("context"), edit)}
    if design is not None:
        if edit or name is None:
            raise _fail(tr("自带动作方案时需要写明 name，并且不能同时修改已有动作"))
        found = schema.problems(design, clips.catalogue())
        if found:
            raise _fail(tr("动作方案不符合格式：{problem}", problem="；".join(map(str, found[:20]))))
        data.update(design=design, motion={"name": data["name"], "category": None})
    return data


def digest(state: State) -> dict[str, Any]:
    made, shown, motion = state.get("delivered") or {}, state.get("preview") or {}, state.get("motion") or {}
    issues = [issue["what"] for issue in shown.get("issues") or []]
    passed = bool(made)
    summary = tr("{name}已完成并入库", name=motion["name"]) if passed else tr("动作没有入库")
    summary = media_review.summary(summary, shown)
    return {"assetId": made.get("assetId"), "resultId": made.get("assetId"), "passed": passed, "summary": summary, "issues": issues,
            "notices": state.get("notices") or [], **({} if passed else {"reasons": [summary, *issues[:2]]})}


def _define(ident: str, label: str, summary: str, *, edit: bool) -> WorkflowDefinition:
    return WorkflowDefinition(
        id=ident, domain="motion", starts="edit" if edit else "prompt", target="assetId" if edit else None, default=True, label=label, summary=summary,
        version=2, input_since=2,  # an agent worked with the tools before, on another input
        graphs={"main": GraphSpec(name="main", state=steps.DesignState, entry="design", nodes=NODES, enters=("open_sources",),
                                  enter=lambda state: "open_sources" if state.get("assetId") or state.get("videos") else None)},
        stages=STAGES, key_stops=frozenset({"confirm"}), every_stops=frozenset({"confirm"}), needs=(("agentCli", "dialogueModel"),),
        prepare=functools.partial(prepare, edit), digest=digest)


for _definition in (
    _define("motion.make", tr("设计动作"), tr("按文字、图片或视频设计一段新动作，程序求解身体并检查"), edit=False),
    _define("motion.edit", tr("修改动作"), tr("在选中的动作上修改，没提到的部分保持原样"), edit=True),
):
    registry.register(_definition)
