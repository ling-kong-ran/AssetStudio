"""The motion workshop: a motion from words, pictures and videos, a change of the one that is marked, or one that is there
checked on a character and handed over.

The model decides what happens when; a solver makes the body do it and measures the result; the model looks at the pictures
once and corrects them; a person confirms. A request that is work on files and rigs rather than design goes to an agent with
the tools of the workshop. Handing over puts the clip on the character, audits twelve frames of it from two sides and packs it."""

from __future__ import annotations

from typing import Any

from ... import agent_files, blender, character_set, input_checks, motion_tools, production
from ...i18n import tr
from ...motion_design import limit, make
from ...store import Problem, ProductionError
from .. import inputs, media_review, registry, stages, workshop_steps
from ..motion_steps import design_steps, screen, section_steps, steps
from ..motion_steps.state import MotionState
from ..types import GraphSpec, NodeSpec, State, WorkflowDefinition

INPUT = frozenset({"prompt", "attachments", "context", "name", "cli", "cliModel", "deliver"})
WORKED_OUT = frozenset({"attachments", "pictures", "videos", "referencesPath", "assetId", "modelId", "mark", "second"})
CONTEXT = frozenset({"targetModelId", "assetId", "assetName", "currentTime", "joints", "span"})
OF_THE_MARKED = CONTEXT - {"targetModelId"}
DELIVER = frozenset({"assetId", "modelId", "mannequin", "retarget", "clips", "packName", "export"})
DESIGNING = ("new", "change")
DELIVERING = ("deliver",)

NODES = (
    NodeSpec(id="open_sources", label=tr("读取已有动作"), stage="design", fn=design_steps.open_sources, next="design", route=design_steps.route,
             routes=("make",), when=("change",),
             saves=tr("当前动作和视频里的动作"), redo=tr("重新读取"), writes=("sources", "facts")),
    NodeSpec(id="design", label=tr("设计动作"), stage="design", by="ai", fn=design_steps.design, next="preview", route=design_steps.route,
             routes=("confirm", "make", "wait_sections"), when=DESIGNING, saves=tr("全身动作方案与各段的衔接"), redo=tr("重新设计"), guided=True,
             skills=(design_steps.planning.GUIDE,), writes=("design", "motion", "plan", "sections")),
    NodeSpec(id="wait_sections", label=tr("等待各段动作"), stage="design", hidden=True, fn=section_steps.wait, next="preview", when=(),
             route=design_steps.route, routes=("wait_sections",), reads=("sections", "plan"), writes=("sections", "design")),
    *workshop_steps.nodes("motion"),
    NodeSpec(id="preview", label=tr("求解与检查"), stage="look", fn=design_steps.preview, next="confirm", route=design_steps.route, routes=("design",),
             when=DESIGNING, saves=tr("动作视频、关键时刻和检查结果"), redo=tr("重新求解"), reads=("design", "sections"), writes=("preview",),
             screening=screen.screening),
    NodeSpec(id="confirm", label=tr("动作确认"), stage="look", fn=design_steps.confirm, next="deliver", review=design_steps.review_confirm,
             judge=design_steps.judge_confirm, apply=design_steps.apply_confirm, route=design_steps.route, routes=("design",),
             validate_decision=design_steps.validate_confirm, when=DESIGNING,
             saves=tr("确认的版本"), redo=tr("按意见修改方案并重新预览"), reads=("design", "preview", "motion", "plan"), writes=("passed",)),
    NodeSpec(id="deliver", label=tr("入库"), stage="deliver", fn=design_steps.deliver, when=DESIGNING, saves=tr("动作资产，指定了角色时已套在角色身上"),
             redo=tr("重新入库"), reads=("design", "motion", "plan", "preview", "sections"), writes=("delivered",)),
    NodeSpec(id="retarget", label=tr("动作重定向"), stage="make", fn=steps.retarget, next="audit", review=steps.review_retarget, when=DELIVERING,
             saves=tr("套在角色身上的动作"), redo=tr("按新的参数重新套一次"), writes=("rigged",)),
    NodeSpec(id="audit", label=tr("12 帧多角度姿态审计"), stage="look", fn=steps.audit, next="pack", review=steps.review_audit, judge=steps.judge_audit,
             apply=steps.apply_audit, route=steps.route_audit, routes=("fix", "retarget"), validate_decision=steps.validate_audit, when=DELIVERING,
             saves=tr("12 帧正面和侧面的图、体检报告"), redo=tr("返工后重新审计"), reads=("rigged",), writes=("audit",)),
    NodeSpec(id="fix", label=tr("修正动作与骨架"), stage="look", fn=steps.fix, next="retarget", when=(), saves=tr("修改后的动作、修复后的角色"),
             redo=tr("这一步"), reads=("audit",)),
    NodeSpec(id="pack", label=tr("多片段烘焙入库"), stage="deliver", fn=steps.pack, next="export", review=steps.review_pack, when=DELIVERING,
             saves=tr("多片段动作合集"), redo=tr("这一步"), reads=("rigged",), writes=("packed",)),
    NodeSpec(id="export", label=tr("引擎包导出"), stage="deliver", fn=steps.export, when=DELIVERING, saves=tr("FBX、GLB 或 BVH 动作包"), redo=tr("这一步"),
             reads=("rigged",), writes=("exported",)),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


# ---------------------------------------------------------------------------------------- a motion to design or change
def _context(store: Any, raw: Any) -> dict[str, Any]:
    """The marked motion, what alone may change in it, and the character the result is for."""
    if raw is not None and (not isinstance(raw, dict) or set(raw) - CONTEXT):
        raise _fail(tr("输入框附带的信息无效，可以有：{names}", names=", ".join(sorted(CONTEXT))))
    context = {key: value for key, value in (raw or {}).items() if value not in (None, "")}
    ident, model, second = context.get("assetId"), context.get("targetModelId"), context.get("currentTime")
    if not ident and OF_THE_MARKED & set(context):
        raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key="assetId"))
    for key in ("assetId", "targetModelId"):
        if key in context:
            store.check_asset_access(str(context[key]))
    if second is not None and (isinstance(second, bool) or not isinstance(second, (int, float))):
        raise _fail(tr("{field} 必须是数字", field="currentTime"))
    model = make.target(store, ident, model)
    if "targetModelId" in context:
        make.check_target(store, model)
    return {"context": context, "assetId": ident, "modelId": model, "second": second,
            "mark": limit.marked(store, ident, context.get("joints"), context.get("span")) if ident else None}


def _request(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    from ...references import workshop_pictures

    completed = inputs.is_completed(raw, INPUT, WORKED_OUT)
    # A video is read twice: as pictures that show what is meant, and for the movement of the person in it.
    attachments = workshop_steps.attachments_of(store, raw.get("attachments"))
    files = agent_files.attachment_files(store, attachments)
    pictures = inputs.kept_pictures(store, raw["pictures"]) if completed else workshop_pictures(store, attachments)
    marked = _context(store, raw.get("context"))
    try:
        # A reference says what is wanted as well as words do.
        prompt = "" if not str(raw.get("prompt") or "").strip() and pictures and not marked["assetId"] else input_checks.validate_prompt(raw.get("prompt"))
    except input_checks.InputError as exc:
        raise _fail(exc.user_message) from exc
    name = raw.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise _fail(tr("{field} 必须是非空字符串。", field="name"))
    return {"prompt": prompt, "name": name.strip() if name else None, **inputs.program_of(raw), "attachments": attachments, "pictures": pictures,
            "videos": [{"path": str(path), "name": said, "kind": kind} for said, kind, path in files if kind == "video"],
            "referencesPath": inputs.overview(store, pictures), **marked}


# ---------------------------------------------------------------------------------------- a motion to check and hand over
def _asset(store: Any, value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(tr("缺少{what}", what=what))
    try:
        store.check_asset_access(value.strip())
    except Problem as exc:
        if exc.code:
            raise
        raise _fail(tr("找不到{what}：{id}", what=what, id=value)) from exc
    return value.strip()


def _clips(store: Any, raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(c, dict) and (c.get("assetId") or c.get("presetId")) for c in raw):
        raise _fail(tr("每个动作片段需要给出 assetId 或 presetId"))
    for clip in raw:
        if clip.get("assetId"):
            _asset(store, clip["assetId"], tr("动作片段"))
    try:
        character_set.check_clips(raw)  # the packing step comes last, after the work that takes long
    except Problem as exc:
        raise _fail(str(exc)) from exc
    return [dict(c) for c in raw]


def _export(store: Any, raw: Any) -> dict[str, Any] | None:
    from ... import motion_export

    if not raw:
        return None
    if not isinstance(raw, dict):
        raise _fail(tr("导出参数无效"))
    if str(raw.get("format", "fbx")).lower() not in motion_export.ALLOWED_EXPORT_FORMATS:
        raise _fail(tr("不支持的导出格式：{fmt}", fmt=str(raw.get("format"))))
    if str(raw.get("skeletonStandard", "source")).lower() not in motion_export.ALLOWED_SKELETON_STANDARDS:
        raise _fail(tr("不支持的骨骼命名标准：{standard}", standard=str(raw.get("skeletonStandard"))))
    if raw.get("rootMotionMode", "in_place") not in motion_export.ROOT_MOTION_MODES:
        raise _fail(tr("不支持的根运动模式：{mode}", mode=str(raw["rootMotionMode"])))
    if type(raw.get("fps", 30)) is not int:
        raise _fail(tr("导出参数无效"))
    if raw.get("modelId"):
        _asset(store, raw["modelId"], tr("目标角色资产"))
    return dict(raw)


def _can_be_looked_at(store: Any, ident: str, model: str | None, mannequin: str | None) -> None:
    """What the audit needs, asked before any work."""
    try:
        if mannequin:
            production.find_mannequin_glb(mannequin)
        elif not model:
            with store.open_asset_path(ident) as clip:
                if motion_tools.lacks_body(store.asset(ident), clip):
                    raise motion_tools.no_mannequin(assetId=ident)
        blender.executable(store)
    except blender.BlenderError as exc:
        raise Problem(exc.status, exc.user_message, code=exc.code) from exc
    except ProductionError as exc:
        raise Problem(500, exc.user_message) from exc


def _handover(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    asked = raw["deliver"]
    # The input of an earlier run has what was worked out beside it.
    if unknown := set(raw) - {"deliver", "clip", "modelId"}:
        raise _fail(tr("检查并导出已有动作时只写 deliver，不能同时有：{names}", names=", ".join(sorted(unknown))))
    if not isinstance(asked, dict) or set(asked) - DELIVER:
        raise _fail(tr("{where} 有不认识的字段：{fields}。可用字段：{allowed}。", where="deliver",
                       fields=", ".join(sorted(set(asked) - DELIVER)) if isinstance(asked, dict) else "-", allowed=", ".join(sorted(DELIVER))))
    ident = _asset(store, asked.get("assetId"), tr("动作资产"))
    model, mannequin, retarget = asked.get("modelId"), asked.get("mannequin"), asked.get("retarget")
    if mannequin is not None and mannequin not in ("female", "male"):
        raise _fail(tr("无效的人偶参数 {gender}，仅支持 female 或 male", gender=str(mannequin)))
    if retarget is not None:
        options = steps.checked_retarget(retarget)
        if options and not model:
            raise _fail(tr("填写重定向参数时请用 modelId 指定目标角色"))
        asked = {**asked, "retarget": options}
    model = _asset(store, model, tr("目标角色资产")) if model else None
    record = store.asset(ident)
    given = {**asked, "clips": _clips(store, asked.get("clips")), "export": _export(store, asked.get("export"))}
    _can_be_looked_at(store, ident, model, mannequin)
    return {"deliver": given, "clip": {"assetId": ident, "name": record.get("name") or ident, "how": "given"}, "modelId": model}


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    return _handover(store, raw) if raw.get("deliver") is not None else _request(store, raw)


# ---------------------------------------------------------------------------------------- the outcome
def _handed_over(state: State) -> dict[str, Any]:
    packed, rigged = state.get("packed") or {}, state.get("rigged") or {}
    ident, name = packed.get("assetId") or rigged.get("assetId"), packed.get("name") or rigged.get("name") or state["clip"]["name"]
    passed = bool(state.get("passed"))
    summary = tr("{name} 已入库", name=name) if ident else tr("动作没有产出")
    if ident and not passed:
        summary += tr("（审片未达标）")
    return {"assetId": ident, "resultId": ident, "passed": passed, "summary": summary, "issues": (state.get("audit") or {}).get("issues") or []}


def digest(state: State) -> dict[str, Any]:
    if state.get("deliver"):
        return _handed_over(state)
    if state.get("goto") == "make":
        return workshop_steps.digest("motion", state)
    made, shown, motion = state.get("delivered") or {}, state.get("preview") or {}, state.get("motion") or {}
    issues = [issue["what"] for issue in shown.get("issues") or []]
    passed = bool(made)
    summary = media_review.summary(tr("{name}已完成并入库", name=motion["name"]) if passed else tr("动作没有入库"), shown)
    return {"assetId": made.get("assetId"), "resultId": made.get("assetId"), "passed": passed, "summary": summary, "issues": issues,
            "notices": state.get("notices") or [], **({} if passed else {"reasons": [summary, *issues[:2]]})}


def _first(state: State) -> str | None:
    if state.get("deliver"):
        return "retarget"
    return "open_sources" if state.get("assetId") or state.get("videos") else None


def _migrate_input(data, version):
    # v2 and v3 use the same public input. Child plans and media belong to the new run only.
    return dict(data)


SECTION = NodeSpec(id="design_section", label=tr("设计这一段的全身动作"), stage="design", by="ai", fn=section_steps.perform,
                   when=DESIGNING, saves=tr("这段动作的关键帧"), redo=tr("重新设计这一段"), guided=True,
                   skills=(design_steps.planning.GUIDE,), reads=("sectionJob", "sectionPictures"), writes=("sectionResult",))


registry.register(WorkflowDefinition(
    id="motion.standard", domain="motion", target="assetId", delivers=lambda given: given.get("deliver") is not None,
    label=tr("制作动作"), summary=tr("按文字、图片或视频设计动作，或在选中的动作上修改；也能把做好的动作套到角色上检查、入库并导出"),
    version=3, input_since=2, migrate_input=_migrate_input, accepts_checkpoint=lambda version, given: version == 2 and bool(given.get("deliver")),
    options={"context": '{"targetModelId": asset id of the character with bones that the motion is put on; without it the motion is made without one}. '
                        'With a target also {"joints": [names], "span": {"from": seconds, "to": seconds}}: only these joints and this time change'},
    graphs={"main": GraphSpec(name="main", state=MotionState, entry="design", nodes=NODES, enters=("open_sources", "retarget"), enter=_first),
            "section": GraphSpec(name="section", state=MotionState, entry="design_section", nodes=(SECTION,),
                                 parent_node="wait_sections", output=section_steps.output)},
    inactive_graphs=lambda state: frozenset() if state.get("sections") else frozenset({"section"}),
    stages=(stages.DESIGN, stages.MAKE, stages.LOOK, stages.DELIVER),
    key_stops=frozenset({"confirm", "check", "audit"}), every_stops=frozenset({"confirm", "check", "retarget", "audit", "pack"}),
    needs=(("agentCli", "dialogueModel"),), prepare=prepare, digest=digest))
