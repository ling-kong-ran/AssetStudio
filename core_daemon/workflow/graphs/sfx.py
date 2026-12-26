"""The sound workshop's input box: a sound from words, pictures and recordings, or a change of the one that is open.

The model decides what is heard when; a program renders it and measures the result; the model looks at its picture once
and corrects it; a person listens to the takes and keeps the ones that are good."""

from __future__ import annotations

from typing import Any

from ... import agent_files, input_checks
from ...i18n import tr
from ...sound_design import clips, design as planning, library, make, schema
from ...store import Problem
from .. import inputs, media_review, registry, stages
from ..sfx_steps import steps
from ..types import GraphSpec, NodeSpec, State, WorkflowDefinition

INPUT = frozenset({"prompt", "attachments", "context", "name", "category", "design", "takes", "seed"})
WORKED_OUT = frozenset({"pictures", "recordings", "referencesPath", "assetId", "own", "sound", "plan", "looked"})
CONTEXT = frozenset({"assetId", "assetName", "layer"})
TAKES = 4  # when the input does not say how many

NODES = (
    NodeSpec(id="open_sources", label=tr("读取已有声音"), stage="design", fn=steps.open_sources, next="design", when=("change",),
             saves=tr("当前声音和附带的录音"), redo=tr("重新读取"), writes=("sources", "facts", "heard", "drawn")),
    NodeSpec(id="design", label=tr("设计声音"), stage="design", by="ai", fn=steps.design, next="render", when=("new", "change"),
             saves=tr("分层、分时刻的声音方案"), redo=tr("重新设计"), guided=True, skills=(planning.GUIDE,), writes=("design", "sound", "plan")),
    NodeSpec(id="render", label=tr("合成与检查"), stage="look", fn=steps.render, next="confirm", route=steps.route, routes=("design",),
             saves=tr("每一条的声音、画面和检查结果"), redo=tr("重新合成"), reads=("design",), writes=("preview",)),
    NodeSpec(id="confirm", label=tr("试听确认"), stage="look", fn=steps.confirm, next="deliver", review=steps.review_confirm, judge=steps.judge_confirm,
             apply=steps.apply_confirm, route=steps.route, routes=("design", "render"), validate_decision=steps.validate_confirm,
             saves=tr("保留的几条"), redo=tr("按意见修改方案并重新合成"), reads=("design", "preview", "sound", "plan"), writes=("kept", "passed")),
    NodeSpec(id="deliver", label=tr("入库"), stage="deliver", fn=steps.deliver, saves=tr("音效库里的一组声音，带着方案"), redo=tr("重新入库"),
             reads=("design", "sound", "plan", "kept", "preview"), writes=("delivered",)),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _context(store, raw: Any) -> dict[str, Any]:
    """The marked sound and, when one of its layers is marked, what alone may change in it."""
    if raw is not None and (not isinstance(raw, dict) or set(raw) - CONTEXT):
        raise _fail(tr("输入框附带的信息无效，可以有：{names}", names=", ".join(sorted(CONTEXT))))
    context = {key: value for key, value in (raw or {}).items() if value not in (None, "")}
    if "assetId" not in context:
        if context:
            raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key="assetId"))
        return {"context": context, "assetId": None, "own": None}
    ident, layer = library.get(store, str(context["assetId"]))["id"], context.get("layer")
    if layer is None:
        return {"context": context, "assetId": ident, "own": None}
    names = [row["name"] for row in make.to_change(store, ident)["design"]["layers"]]
    if layer not in names:
        raise _fail(tr("选中的声音里没有图层 {name}，它有：{names}", name=str(layer), names="、".join(names)))
    return {"context": context, "assetId": ident, "own": [layer]}


def _count(raw: dict[str, Any], key: str, default: int, low: int, high: int | None = None) -> int:
    value = raw.get(key)
    if value is None:
        return default
    if type(value) is not int or value < low or high is not None and value > high:
        raise _fail(tr("{field} 必须是 {low} 到 {high} 的整数", field=key, low=low, high=high) if high is not None else tr("{field} 必须是不小于 {low} 的整数", field=key, low=low))
    return value


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    from ...references import workshop_pictures

    completed = inputs.is_completed(raw, INPUT, WORKED_OUT)
    # A video says two things: what is seen, and what is heard.
    files = agent_files.attachment_files(store, raw.get("recordings") if completed else raw.get("attachments"))
    heard = [{"path": str(path), "name": name, "kind": kind} for name, kind, path in files if kind in ("audio", "video")]
    pictures = inputs.kept_pictures(store, raw["pictures"]) if completed else workshop_pictures(
        store, [{"path": str(path)} for _, kind, path in files if kind != "audio"])
    marked = _context(store, raw.get("context"))
    try:
        # A recording or a picture says what is wanted as well as words do.
        prompt = "" if not str(raw.get("prompt") or "").strip() and (files or pictures) and not marked["assetId"] else input_checks.validate_prompt(raw.get("prompt"))
    except input_checks.InputError as exc:
        raise _fail(exc.user_message) from exc
    name, category, design = raw.get("name"), raw.get("category"), raw.get("design")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise _fail(tr("{field} 必须是非空字符串。", field="name"))
    data: dict[str, Any] = {
        "prompt": prompt, "name": name.strip() if name else None, "pictures": pictures, "recordings": heard,
        "referencesPath": inputs.overview(store, pictures), **marked,
        "takes": _count(raw, "takes", TAKES, 1), "seed": _count(raw, "seed", 0, 0, make.SEED - 1)}
    if design is None and category is not None:
        raise _fail(tr("category 只和自带的声音方案一起写，否则由模型决定"))
    if design is not None:
        if marked["assetId"] or name is None or category not in planning.CATEGORIES:
            raise _fail(tr("自带声音方案时需要写明 name 和 category（{allowed}），并且不能同时修改已有声音", allowed=", ".join(planning.CATEGORIES)))
        found = schema.problems(design, clips.catalogue())
        if found:
            raise _fail(tr("声音方案不符合格式：{problem}", problem="；".join(map(str, found[:20]))))
        data.update(design=design, category=category, sound={"name": data["name"], "category": category}, plan={"planner": "given"}, looked=True)
    return data


def digest(state: State) -> dict[str, Any]:
    made, sound = state.get("delivered") or {}, state.get("sound") or {}
    kept = state.get("kept") or []
    issues = list(dict.fromkeys(issue["what"] for take in state.get("preview") or [] if take["number"] in kept or not made for issue in take["issues"]))
    passed = bool(made)
    summary = tr("{name}已完成并入库，共 {n} 条", name=sound["name"], n=len(made["audioIds"])) if passed else tr("声音没有入库")
    summary = media_review.summary(summary, *(take for take in state.get("preview") or [] if take["number"] in kept or not made))
    return {"requestedTakes": state.get("takes"), "deliveredTakes": len(made.get("audioIds") or []),
            "assetId": made.get("assetId"), "resultId": made.get("assetId"), "results": made.get("results"), "audioIds": made.get("audioIds") or [],
            "passed": passed, "summary": summary,
            "issues": issues, "notices": state.get("notices") or [], **({} if passed else {"reasons": [summary, *issues[:2]]})}


def _first(state: State) -> str | None:
    if state.get("assetId") or state.get("recordings"):
        return "open_sources"
    return "render" if state.get("design") else None


registry.register(WorkflowDefinition(
    id="sfx.standard", domain="sfx", target="assetId", delivers=lambda given: given.get("design") is not None,
    label=tr("制作声音"), summary=tr("按文字、图片、录音或视频设计声音，或在选中的声音上修改；程序合成并测量，再给出几条供挑选"),
    version=2, input_since=2,  # an agent worked with the tools before, on another input
    graphs={"main": GraphSpec(name="main", state=steps.SoundState, entry="design", nodes=NODES, enters=("open_sources", "render"), enter=_first)},
    stages=(stages.DESIGN, stages.LOOK, stages.DELIVER), key_stops=frozenset({"confirm"}), every_stops=frozenset({"confirm"}),
    needs=(("agentCli", "dialogueModel"),), prepare=prepare, digest=digest,
    options={"takes": f"How many variations of the sound to make; {TAKES} when left out", "name": "Name of the sound in the library"}))
