"""The effects workshop: draw what words alone ask for, design an effect after words, pictures and videos, as a whole or in components that are made at the same
time and joined, or change the design of the marked one, make its textures and gas, look at it in the workshop's own player, let a
person confirm or change it, then deliver it as a file and as engine packages, or put it back where the marked one stands. A request
about effects as they stand in the scene goes to an agent with the tools of the workshop."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ... import input_checks, vfx_library
from ...i18n import tr
from ...store import Problem
from ...vfx import review
from .. import inputs, media_review, registry, stages, workshop_steps
from ..types import END, GraphSpec, NodeSpec, State, WorkflowDefinition
from ..vfx_steps import steps
from ..vfx_steps.state import VfxState

KEY_STOPS = frozenset({"concept", "confirm", "check", "component_confirm"})
EVERY_STOPS = frozenset({"concept", "design", "textures", "confirm", "check", "component_design", "component_textures", "component_confirm"})
INPUT = frozenset({"prompt", "context", "graph", "originPreset", "color", "name", "category", "engines", "attachments", "cli", "cliModel", "referenceChecks", "assembly", "profile", "modelIds"})
WORKED_OUT = frozenset({"attachments", "pictures", "referencesPath", "textures", "effect", "sealed", "plan", "libraryModels"})
CONTEXT = frozenset({"itemId", "itemName", "frame", "layerId"})
# What only a new effect takes: the marked one has its own, and the pictures of a change are checked after its new design.
NEW_ONLY = ("graph", "originPreset", "color", "name", "category", "referenceChecks", "assembly", "profile", "modelIds")

NODES = (
    NodeSpec(id="open_effect", label=tr("读取选中的特效"), stage="design", fn=steps.open_effect, next="design", route=steps.route, routes=("make",),
             when=("change",), saves=tr("选中的特效现在的方案"), redo=tr("重新读取"), writes=("effect", "graph", "meshFiles", "sealed", "textures", "stood")),
    NodeSpec(id="concept", label=tr("画效果图"), stage="design", by="ai", fn=steps.concept, next="design", routes=("concept", "split"), when=("new",),
             saves=tr("几个关键时刻的效果图"), redo=tr("重新画效果图"), review=steps.review_concept, judge=steps.judge_concept,
             apply=steps.apply_concept, route=steps.route, validate_decision=steps.validate_concept, writes=("concept", "pictures")),
    NodeSpec(id="design", label=tr("设计特效"), stage="design", by="ai", fn=steps.design, next="textures", routes=("design", "make", "split"), when=("new", "change"),
             saves=tr("分阶段、分图层的特效方案"), redo=tr("按意见重新设计方案"), review=steps.review_design, judge=steps.judge_design,
             apply=steps.apply_design, route=steps.route, validate_decision=steps.validate_design,
             writes=("effect", "graph", "meshFiles", "sealed", "plan", "replaced", "own", "before", "members", "assembly", "components"), guided=True, skills=(steps.planning.GUIDE,)),
    *workshop_steps.nodes("vfx"),
    NodeSpec(id="textures", label=tr("准备贴图和气体"), stage="make", by="ai", fn=steps.assets, next="preview", routes=("textures",),
             saves=tr("方案要用的贴图和气体录像"), redo=tr("只做还没有的和打回的部分"), review=steps.review_textures, judge=steps.judge_textures,
             apply=steps.apply_textures, route=steps.route, validate_decision=steps.validate_textures,
             reads=("graph", "meshFiles", "sealed", "plan", "replaced"), writes=("graph", "meshFiles", "sealed", "textures")),
    NodeSpec(id="preview", label=tr("渲染与检查"), stage="look", fn=steps.preview, next="confirm",
             saves=tr("动态预览、关键时刻、多视角画面和检查结果"), redo=tr("重新渲染预览"), screening=steps.screening,
             reads=("effect", "graph", "meshFiles", "sealed", "plan", "textures", "own", "before", "looks", "best", "lost"),
             writes=("preview", "looks", "best", "lost", "graph", "meshFiles", "sealed", "textures", "plan", "own", "before")),
    NodeSpec(id="confirm", label=tr("效果确认"), stage="look", fn=steps.confirm, next="deliver", routes=("design", "confirm", "deliver", "split", END),
             saves=tr("确认的版本"), redo=tr("按意见修改方案并重新预览"), review=steps.review_confirm, judge=steps.judge_confirm,
             apply=steps.apply_confirm, route=steps.route, validate_decision=steps.validate_confirm,
             reads=("effect", "graph", "meshFiles", "sealed", "plan", "preview", "looks", "best", "lost"), writes=("approved",)),
    NodeSpec(id="deliver", label=tr("入库与导出"), stage="deliver", fn=steps.deliver, saves=tr("可编辑的特效文件和引擎包"),
             redo=tr("重新写出文件"),
             reads=("effect", "graph", "meshFiles", "sealed", "textures", "approved", "assembly", "members"), writes=("delivered",)),
)


# The steps in which a component is made, as the whole effect is. It is no request about the scene, and it is delivered with the others.
OF_COMPONENT = ("design", "textures", "preview", "confirm")


def _component_node(ident: str | None) -> str | None:
    """What a step leads to in the graph of a component, which ends where the whole effect is delivered."""
    return f"component_{ident}" if ident in OF_COMPONENT else END if ident in ("deliver", END) else None


def _route_component(state: State) -> str | None:
    return _component_node(steps.route(state))


COMPONENT = tuple(replace(node, id=_component_node(node.id), next=_component_node(node.next), when=("new",),
                          routes=tuple(dict.fromkeys(filter(None, map(_component_node, node.routes)))),
                          route=_route_component if node.route else None) for node in NODES if node.id in OF_COMPONENT)
ASSEMBLY = (
    NodeSpec(id="split", label=tr("安排组件任务"), stage="design", by="ai", fn=steps.split, next="wait_components", when=("new",),
             saves=tr("组件分工与依赖"), redo=tr("重新安排任务"), route=steps.route, routes=("design",),
             reads=("assembly", "components", "members"), writes=("components", "repairs")),
    NodeSpec(id="wait_components", label=tr("制作和复核特效组件"), stage="design", hidden=True, fn=steps.wait_components, next="join", when=("new",),
             route=steps.route, routes=("wait_components",), reads=("assembly", "components", "repairs"), writes=("components", "repairs")),
    NodeSpec(id="join", label=tr("装配"), stage="design", fn=steps.join, next="design", when=("new",), saves=tr("分阶段、分图层的特效方案"),
             redo=tr("这一步"), reads=("assembly", "components"), writes=("effect", "graph", "meshFiles", "textures", "plan", "members", "repairs")),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    from ...references import workshop_pictures
    from ...vfx import api, native, schema

    completed = inputs.is_completed(raw, INPUT, WORKED_OUT)
    if raw.get("sealed") is not None:
        raw = {**raw, **steps.reopened_input(store, raw["sealed"])}
    origin = raw.get("originPreset")
    if origin is not None and (not isinstance(origin, str) or not origin.strip() or raw.get("graph") is None):
        raise _fail(tr("originPreset 是付费预设的 id，说明 graph 里的方案来自哪个预设，要和 graph 一起提供"))
    context, attachments = workshop_steps.context_of(raw.get("context"), CONTEXT), workshop_steps.attachments_of(store, raw.get("attachments"))
    if context and "itemId" not in context:
        raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key="itemId"))
    if context and (given := [key for key in NEW_ONLY if raw.get(key) is not None]):
        raise _fail(tr("修改选中的内容时不能同时给：{names}", names=", ".join(given)))
    pictures = inputs.kept_pictures(store, raw["pictures"]) if completed else workshop_pictures(store, attachments, keep_videos=True)
    references = {"pictures": pictures, "referencesPath": inputs.overview(store, pictures)}
    try:
        # A reference says what is wanted as well as words do.
        prompt = "" if raw.get("prompt") == "" and pictures and raw.get("graph") is None else input_checks.validate_prompt(raw.get("prompt"))
        color = None if raw.get("color") is None else input_checks.validate_hex_color(raw["color"])
    except input_checks.InputError as exc:
        raise _fail(exc.user_message) from exc
    category, name = raw.get("category"), raw.get("name")
    if category is not None and category not in schema.CATEGORIES:
        raise _fail(tr("不支持的特效类别 {value}，可用 {names}", value=str(category), names="、".join(schema.CATEGORIES)))
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise _fail(tr("{field} 必须是非空字符串。", field="name"))
    engines = raw.get("engines") or []
    if not isinstance(engines, list) or not set(map(str, engines)) <= set(native.TARGETS):
        raise _fail(tr("不支持的引擎 {target}，可用 {names}", target=", ".join(map(str, engines)) if isinstance(engines, list) else str(engines),
                       names="、".join(native.TARGETS)))
    data: dict[str, Any] = {
        "prompt": prompt, "category": category, "color": color, "name": name.strip() if name else None,
        "engines": list(dict.fromkeys(engines)), "context": context, "attachments": attachments, **inputs.program_of(raw), **references,
    }
    if "modelIds" in raw:
        if raw.get("graph") is not None:
            raise _fail(tr("自带方案已指定网格，请在方案里引用模型，不要同时传 modelIds"))
        ids = raw["modelIds"]
        if (not isinstance(ids, list) or not ids or any(not isinstance(k, str) or not k.strip() for k in ids)
                or len(set(ids)) != len(ids)):
            raise _fail(tr("modelIds 需要不重复的素材库模型编号列表"))
        chosen = {}
        for i, key in enumerate(ids, 1):
            info = store.check_asset_access(key)
            try:
                chosen[f"model{i}"] = steps.meshes.dimensions(store, key, info["sha256"])
            except (ValueError, IndexError, KeyError, TypeError) as exc:
                raise _fail(tr("模型 {name} 无法用于特效：{reason}", name=key, reason=str(exc))) from exc
        if completed and raw.get("libraryModels") != chosen:
            raise _fail(tr("已选模型与原任务的记录不符，请重新选择"))
        data.update(modelIds=ids, libraryModels=chosen)
    elif "libraryModels" in raw:
        raise _fail(tr("已选模型与原任务的记录不符，请重新选择"))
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
        found = steps.assembly_problems(raw["assembly"], {**data, "referenceChecks": raw.get("referenceChecks")})
        if found:
            raise _fail(tr("特效方案不符合格式：{problem}", problem=str(found[0])))
        data["assembly"] = raw["assembly"]
    if "referenceChecks" in raw or (graph is not None and refs and refs.stills):
        try:
            schema.still_checks(raw.get("referenceChecks"), refs.stills if refs else {})
        except schema.SpecError as exc:
            raise _fail(tr("特效方案不符合格式：{problem}", problem=str(exc))) from exc
        data["referenceChecks"] = raw["referenceChecks"]
    if graph is None:
        return data
    if category is None or name is None:
        raise _fail(tr("自带特效方案时需要写明 name 和 category"))
    # Textures that were not drawn yet are drawn by the run; everything else has to be right.
    graph = api.with_assets(store, graph)
    found = [*schema.problems(steps.planning.with_blanks(graph)), *steps.places(graph, data)] if isinstance(graph, dict) else [tr("需要对象")]
    if found:
        raise _fail(tr("特效方案不符合格式：{problem}", problem=str(found[0])))
    if data.get("referenceChecks"):
        try:
            schema.still_checks(data["referenceChecks"], refs.stills, graph, steps.compile_design(steps.planning.with_blanks(graph)).header)
        except schema.SpecError as exc:
            raise _fail(tr("特效方案不符合格式：{problem}", problem=str(exc))) from exc
    data["effect"] = {"name": data["name"], "category": category, "color": color or graph["design"]["color"], "description": prompt}
    data["plan"] = {"planner": "given", "referenceChecks": data.get("referenceChecks"), "notices": [], "beats": [], "view": None, "closer": []}
    paid = None if origin is None else vfx_library.paid_origin(origin.strip())
    if paid is None:
        return {**data, **dict(zip(("graph", "textures"), steps.pack(store, graph)))}
    # It stays a paid effect all the way: neither the input nor any step keeps a clear copy of the design.
    data["effect"]["originPreset"] = paid
    return {**data, "sealed": steps.sealed_input(store, data["effect"], graph), "textures": {}}


def digest(state: State) -> dict[str, Any]:
    if state.get("goto") == "make":
        return workshop_steps.digest("vfx", state)
    delivered, preview = state.get("delivered") or {}, state.get("preview") or {}
    passed = bool(state.get("passed") and delivered)
    if passed:
        said = tr("{name}已改好", name=state["effect"]["name"]) if state.get("placed") else tr("{name}已完成并入库", name=state["effect"]["name"])
        summary = said + " · " + review.spending(preview["cost"]["milliseconds"])
    else:
        summary = tr("已保留草稿和检查意见，未入库")
    issues = [issue["what"] for issue in preview.get("issues") or []]
    summary = media_review.summary(summary, preview)
    # The marked effect was changed where it stands: there is no new one to add.
    changed = {"itemId": state["context"]["itemId"], "resultId": state["context"]["itemId"]} if passed and state.get("placed") else {}
    new = {"resultId": delivered["itemId"]} if delivered.get("itemId") else {}
    return {
        "assetId": None, **changed, **new, "passed": passed, "summary": summary, "reasons": [] if passed else [summary, *issues[:2]],
        "referenceStatus": preview.get("referenceStatus", "unverified"),
        "mediaDecision": media_review.decision(preview),
        "checks": [{k: v for k, v in row.items() if k != "path"} for row in preview.get("checks", [])],
        "draft": not passed, "unmetNode": None if passed else "confirm", "issues": issues,
        "notices": [*((state.get("plan") or {}).get("notices") or []), *(steps.compared(state) if passed else []), *(state.get("notices") or [])],
        **({"name": state["effect"]["name"], "category": state["effect"]["category"],
            "originPreset": state["effect"].get("originPreset"), "file": delivered["file"],
            "outputs": [{"id": row["id"], "file": row["file"]} for row in delivered.get("outputs", [])], "preview": preview["folder"], "native": [p["target"] for p in delivered["packages"]],
            "packages": [Path(p["path"]).name for p in delivered["packages"]]} if passed else {"native": []}),
    }


def _handed_over(given: dict[str, Any]) -> bool:
    """A finished design came along, that of a paid effect sealed."""
    return given.get("graph") is not None or given.get("sealed") is not None


def _first(state: State) -> str | None:
    if state.get("context"):
        return "open_effect"
    references = state.get("pictures") or state.get("libraryModels")
    if state.get("assembly") and references:
        return "split"
    return "textures" if _handed_over(state) else None if references else "concept"


def _migrate_input(data, version):
    # Older runs requested a planning call with a switch, or carried an explicit contract. Each component in an
    # explicit v6 contract was given the provided references. Record that association so it survives a restart.
    if data.get("assembly") == "plan":
        del data["assembly"]
    elif isinstance(data.get("assembly"), dict):
        contract = data["assembly"]
        sources = list(steps.reference_sources(data))
        data["assembly"] = {**contract, "components": [{**part, "references": sources} for part in contract["components"]]}
    return data


def _accepts_checkpoint(version, given):
    # The v6 single-design nodes, state and review questions are unchanged. A v6 component has no source assignment.
    return version == 6 and "assembly" not in given and "componentContract" not in given


registry.register(WorkflowDefinition(
    id="vfx.standard", domain="vfx", target="itemId", delivers=_handed_over,
    label=tr("制作特效"), summary=tr("按文字、参考图或参考视频设计分层特效，只有文字时先画出效果图；或在选中的特效上修改；确认效果后入库，需要时导出引擎包"),
    version=7, input_since=3, migrate_input=_migrate_input, accepts_checkpoint=_accepts_checkpoint,
    rework="again.effect_look",
    options={"profile": steps.schema.words(steps.schema.PROFILE, 1), "assembly": steps.schema.ASSEMBLY + " " + steps.schema.TASKS, "referenceChecks": steps.schema.words(steps.schema.STILL_CHECKS, 1),
             "modelIds": "For a new design, a list of distinct library model ids to use as actual meshes. "
                         "model1, model2, ... in component references follow that list in order. "
                         "Available for effect tasks, not for a model being built. Omit with a supplied graph.",
             "engines": "List of engines to build packages for, any of godot, unity, unreal. The editable effect is "
                        "always delivered."},
    needs=(("agentCli", "dialogueModel"),), target_needs=(("appWindow",),),
    graphs={"component": GraphSpec(name="component", state=VfxState, entry="component_design", nodes=COMPONENT,
                                   parent_node="wait_components", output=steps.component_output),
            "main": GraphSpec(name="main", state=VfxState, entry="design", nodes=(*NODES, *ASSEMBLY),
                              enters=("open_effect", "concept", "split", "textures"), enter=_first,
                              output=lambda state: {"passed": bool(state.get("passed") and state.get("delivered")), "assetId": None})},
    stages=(stages.DESIGN, stages.MAKE, stages.LOOK, stages.DELIVER), key_stops=KEY_STOPS, every_stops=EVERY_STOPS, prepare=prepare, digest=digest,
    on_delete=inputs.drop_films, inactive_graphs=lambda state: frozenset() if state.get("assembly") else frozenset({"component"})))
