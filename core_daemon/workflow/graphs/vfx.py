"""The VFX workshop as a workflow: design an effect from words, pictures and videos, make its textures and gas, look at it in the
workshop's own player, let a person confirm or change it, then deliver it as a file and as engine packages."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ... import input_checks, vfx_library, vfx_textures
from ...i18n import tr
from ...store import Problem
from ...vfx import review
from .. import inputs, media_review, registry
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition
from ..vfx_steps import steps
from ..vfx_steps.state import VfxState

DOMAIN = "vfx"
STAGES = (StageSpec("design", tr("方案")), StageSpec("art", tr("贴图与气体")), StageSpec("look", tr("预览与确认")), StageSpec("deliver", tr("交付")))
KEY_STOPS = frozenset({"confirm", "component_confirm"})
EVERY_STOPS = frozenset({"design", "textures", "confirm", "component_design", "component_textures", "component_confirm"})
INPUT = frozenset({"prompt", "graph", "originPreset", "change", "color", "name", "category", "engines", "attachments", "referenceChecks", "assembly", "profile"})
WORKED_OUT = frozenset({"pictures", "referencesPath", "textures", "effect", "sealed",
                        "mediaChannel"})  # runs that began before every step looked for its channel itself still have it


NODES = (
    NodeSpec(id="design", label=tr("设计特效"), stage="design", by="ai", fn=steps.design, next="textures", routes=("design",),
             saves=tr("分阶段、分图层的特效方案"), redo=tr("按意见重新设计方案"), review=steps.review_design, judge=steps.judge_design,
             apply=steps.apply_design, route=steps.route, validate_decision=steps.validate_design,
             writes=("effect", "graph", "sealed", "plan", "replaced", "before"), guided=True, skills=(steps.planning.GUIDE,)),
    NodeSpec(id="textures", label=tr("准备贴图和气体"), stage="art", by="ai", fn=steps.assets, next="preview", routes=("textures",),
             saves=tr("方案要用的贴图和气体录像"), redo=tr("只做还没有的和打回的部分"), review=steps.review_textures, judge=steps.judge_textures,
             apply=steps.apply_textures, route=steps.route, validate_decision=steps.validate_textures,
             reads=("graph", "sealed", "plan", "replaced"), writes=("textures",)),
    NodeSpec(id="preview", label=tr("渲染与检查"), stage="look", fn=steps.preview, next="confirm",
             saves=tr("动态预览、关键时刻、多视角画面和检查结果"), redo=tr("重新渲染预览"),
             reads=("effect", "graph", "sealed", "plan", "textures", "before", "best", "tried"),
             writes=("preview", "looks", "best", "tried", "graph", "sealed", "textures", "plan", "before")),
    NodeSpec(id="confirm", label=tr("效果确认"), stage="look", fn=steps.confirm, next="deliver", routes=("design", "confirm", "deliver", "__end__"),
             saves=tr("确认的版本"), redo=tr("按意见修改方案并重新预览"), review=steps.review_confirm, judge=steps.judge_confirm,
             apply=steps.apply_confirm, route=steps.route, validate_decision=steps.validate_confirm,
             reads=("effect", "graph", "sealed", "plan", "preview", "looks", "best", "tried"), writes=("approved",)),
    NodeSpec(id="deliver", label=tr("入库与导出"), stage="deliver", fn=steps.deliver, saves=tr("可编辑的特效文件和引擎包"),
             redo=tr("重新写出文件"),
             reads=("effect", "graph", "sealed", "textures", "approved"), writes=("delivered",)),
)


def _component_node(ident):
    if not ident or ident == "__end__" or ident == "deliver":
        return "__end__" if ident == "deliver" else ident
    return f"component_{ident}"


def _route_component(state):
    return _component_node(steps.route(state))


COMPONENT = tuple(replace(node, id=_component_node(node.id), next=_component_node(node.next),
                          routes=tuple(dict.fromkeys(map(_component_node, node.routes))),
                          route=_route_component if node.route else None) for node in NODES if node.id != "deliver")
ASSEMBLY = (
    NodeSpec(id="split", label=tr("拆件规划"), stage="design", by="ai", fn=steps.split, next="wait_components",
             saves=tr("组件契约"), redo=tr("重新规划"), guided=True, skills=(steps.planning.GUIDE,), writes=("assembly", "components")),
    NodeSpec(id="wait_components", label=tr("等待各零件建成"), stage="design", hidden=True, fn=steps.wait_components, next="join",
             route=steps.route, routes=("wait_components",), reads=("assembly",), writes=("components",)),
    NodeSpec(id="join", label=tr("装配"), stage="design", fn=steps.join, next="design", saves=tr("分阶段、分图层的特效方案"),
             redo=tr("这一步"), reads=("assembly", "components"), writes=("effect", "graph", "textures", "plan")),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    from ...references import workshop_pictures
    from ...vfx import native, schema

    completed = inputs.is_completed(raw, INPUT, WORKED_OUT)
    if raw.get("sealed") is not None:
        raw = {**raw, **steps.reopened_input(store, raw["sealed"])}
    origin = raw.get("originPreset")
    if origin is not None and (not isinstance(origin, str) or not origin.strip() or raw.get("graph") is None):
        raise _fail(tr("originPreset 是付费预设的 id，说明 graph 里的方案来自哪个预设，要和 graph 一起提供"))
    pictures = inputs.kept_pictures(store, raw["pictures"]) if completed else workshop_pictures(store, raw.get("attachments"), keep_videos=True)
    references = {"pictures": pictures, "referencesPath": inputs.overview(store, pictures)}
    try:
        # A reference says what is wanted as well as words do.
        prompt = "" if raw.get("prompt") == "" and pictures and raw.get("graph") is None else input_checks.validate_prompt(raw.get("prompt"))
        color = None if raw.get("color") is None else input_checks.validate_hex_color(raw["color"])
    except input_checks.InputError as exc:
        raise _fail(exc.user_message) from exc
    category, name, change = raw.get("category"), raw.get("name"), raw.get("change") or ""
    if category is not None and category not in schema.CATEGORIES:
        raise _fail(tr("不支持的特效类别 {value}，可用 {names}", value=str(category), names="、".join(schema.CATEGORIES)))
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise _fail(tr("{field} 必须是非空字符串。", field="name"))
    if not isinstance(change, str):
        raise _fail(tr("{field} 必须是非空字符串。", field="change"))
    engines = raw.get("engines") or []
    if not isinstance(engines, list) or not set(map(str, engines)) <= set(native.TARGETS):
        raise _fail(tr("不支持的引擎 {target}，可用 {names}", target=", ".join(map(str, engines)) if isinstance(engines, list) else str(engines),
                       names="、".join(native.TARGETS)))
    data: dict[str, Any] = {
        "prompt": prompt, "category": category, "color": color, "name": name.strip() if name else None,
        "change": change.strip(), "engines": list(dict.fromkeys(engines)), **references,
    }
    if "profile" in raw:
        try:
            schema.check(raw["profile"], schema.PROFILE, "profile", dict(null=False))
        except schema.SpecError as exc:
            raise _fail(tr("特效方案不符合格式：{problem}", problem=str(exc))) from exc
        data["profile"] = raw["profile"]
    graph = raw.get("graph")
    refs = steps._references(data)
    if "assembly" in raw:
        if graph is not None:
            raise _fail(tr("特效方案不符合格式：{problem}", problem="assembly + graph"))
        if raw["assembly"] != "plan":
            found = steps.assembly_problems(raw["assembly"], {**data, "referenceChecks": raw.get("referenceChecks")})
            if found:
                raise _fail(tr("特效方案不符合格式：{problem}", problem=str(found[0])))
        data["assembly"] = raw["assembly"]
    if "referenceChecks" in raw or (graph and not change and refs and refs.stills):
        try:
            schema.still_checks(raw.get("referenceChecks"), refs.stills if refs else {})
        except schema.SpecError as exc:
            raise _fail(tr("特效方案不符合格式：{problem}", problem=str(exc))) from exc
        data["referenceChecks"] = raw["referenceChecks"]
    if graph is None:
        if data["change"]:
            raise _fail(tr("修改意见需要和现有方案 graph 一起提供"))
        return data
    if category is None or name is None:
        raise _fail(tr("自带特效方案时需要写明 name 和 category"))
    # Textures that were not drawn yet are drawn by the run; everything else has to be right.
    graph = vfx_textures.with_pictures(store, graph)
    found = [*schema.problems(steps.planning.with_blanks(graph)), *steps.places(graph, data)] if isinstance(graph, dict) else [tr("需要对象")]
    if found:
        raise _fail(tr("特效方案不符合格式：{problem}", problem=str(found[0])))
    if data.get("referenceChecks") and not change:
        try:
            schema.still_checks(data["referenceChecks"], refs.stills, graph, steps.compile_design(steps.planning.with_blanks(graph)).header)
        except schema.SpecError as exc:
            raise _fail(tr("特效方案不符合格式：{problem}", problem=str(exc))) from exc
    data["effect"] = {"name": data["name"], "category": category, "color": color or graph["design"]["color"], "description": prompt}
    paid = None if origin is None else vfx_library.paid_origin(origin.strip())
    if paid is None:
        return {**data, **dict(zip(("graph", "textures"), steps.pack(store, graph)))}
    # It stays a paid effect all the way: neither the input nor any step keeps a clear copy of the design.
    data["effect"]["originPreset"] = paid
    return {**data, "sealed": steps.sealed_input(store, data["effect"], graph), "textures": {}}


def digest(state: State) -> dict[str, Any]:
    delivered, preview = state.get("delivered") or {}, state.get("preview") or {}
    passed = bool(state.get("passed") and delivered)
    if passed:
        summary = tr("{name}已完成并入库", name=state["effect"]["name"]) + " · " + review.spending(preview["cost"]["milliseconds"])
    else:
        summary = tr("已保留草稿和检查意见，未入库")
    issues = [issue["what"] for issue in preview.get("issues") or []]
    summary = media_review.summary(summary, preview)
    return {
        "assetId": None, "passed": passed, "summary": summary, "reasons": [] if passed else [summary, *issues[:2]],
        "referenceStatus": preview.get("referenceStatus", "unverified"),
        "checks": [{k: v for k, v in row.items() if k != "path"} for row in preview.get("checks", [])],
        "draft": not passed, "unmetNode": None if passed else "confirm", "issues": issues,
        "notices": [*((state.get("plan") or {}).get("notices") or []), *(steps.compared(state) if passed else [])],
        **({"name": state["effect"]["name"], "category": state["effect"]["category"],
            "originPreset": state["effect"].get("originPreset"), "file": delivered["file"],
            "outputs": [{"id": row["id"], "file": row["file"]} for row in delivered.get("outputs", [])], "preview": preview["folder"], "native": [p["target"] for p in delivered["packages"]],
            "packages": [Path(p["path"]).name for p in delivered["packages"]]} if passed else {"native": []}),
    }


DEFINITION = WorkflowDefinition(
    id="vfx.standard",
    domain=DOMAIN,
    starts="prompt",
    default=True,
    version=2,
    options={"profile": steps.schema.words(steps.schema.PROFILE, 1), "assembly": steps.schema.ASSEMBLY, "referenceChecks": steps.schema.words(steps.schema.STILL_CHECKS, 1),
             "engines": "List of engines to build packages for, any of godot, unity, unreal. The editable effect is "
                        "always delivered."},
    needs=(("agentCli", "dialogueModel"),),
    label=tr("制作特效"),
    summary=tr("按文字、参考图或参考视频设计一个分层特效，确认效果后入库，需要时导出引擎包"),
    graphs={"component": GraphSpec(name="component", state=VfxState, entry="component_design", nodes=COMPONENT,
                                   parent_node="wait_components", output=steps.component_output),
            "main": GraphSpec(name="main", state=VfxState, entry="design", nodes=(*NODES, *ASSEMBLY),
                              enter=lambda state: "split" if state.get("assembly") else "design", enters=("split",),
                              output=lambda state: {"passed": bool(state.get("passed") and state.get("delivered")), "assetId": None})},
    stages=STAGES,
    key_stops=KEY_STOPS,
    every_stops=EVERY_STOPS,
    prepare=prepare,
    digest=digest,
    on_delete=inputs.drop_films,
)

registry.register(DEFINITION)
