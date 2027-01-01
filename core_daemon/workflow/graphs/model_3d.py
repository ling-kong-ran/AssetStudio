"""The 3D modelling workshop: a new model goes through planning, drawings, parts and delivery (a main graph, a drawing child graph and
two for building parts), a marked one is changed by an agent with the tools of the workshop, a finished one is only delivered."""

from __future__ import annotations

import base64
import dataclasses
import uuid
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from ... import ai
from ...i18n import tr
from ...store import Problem
from .. import inputs, registry, stages, workshop_steps
from ..model3d import assemble, blockout, build, deliver_steps, edit_views, game_surface, material_line, module_build, part_views, plan, sheets, surface, variant_review
from ..model3d.state import CONCEPT_INPUTS, Model3DState, PartState, SheetState
from ..types import ALWAYS, END, GraphSpec, NodeSpec, RunKind, StageSpec, State, WorkflowDefinition


STAGES = (
    StageSpec("plan", tr("建模规划")), StageSpec("sheets", tr("四视图")), StageSpec("high", tr("高模")),
    StageSpec("final", tr("定版")), StageSpec("delivery", tr("交付")), stages.MAKE, stages.LOOK,
)
KEY_STOPS = frozenset({"blueprint", "highpoly", "check"})
EVERY_STOPS = frozenset({"blueprint", "blockout", "highpoly", "check"})
NEW: tuple[RunKind, ...] = ("new",)
CHANGE: tuple[RunKind, ...] = ("change",)
MODELLING: tuple[RunKind, ...] = (*NEW, *CHANGE)
DELIVER: tuple[RunKind, ...] = ("new", "deliver")
# What a request for a new model, or one that delivers a finished one, may have.
INPUT = frozenset({
    "prompt", "name", "imageBase64", "conceptPath", "sheetPath", "inputKind", "assetType", "sourceAssetId", "parts", "buildFrom", "deriveFromMaster",
    "platform", "engines", "budget", "cli", "cliModel", "projectPath", "attachments", "context", "masterOnly",
    "reviewRunId", "pictures", "referencesPath"})  # the last two: what an earlier run made of the attachments


class ModelRunState(workshop_steps.WorkshopState, Model3DState, total=False):
    """A model on its way from the plan to the engine, or the agent's change of one."""

    snips: list[dict[str, str]]  # the places circled for the change
    referencePath: str | None
    jobId: str | None
    editOriginal: dict[str, Any]
    editPlan: dict[str, Any]
    editRequest: str
    editInspection: dict[str, Any]
    editReports: dict[str, Any]
    replanEdit: bool
    reviewRunId: str
    reviewFiles: dict[str, Any]
    visualReview: dict[str, Any]


def _node(module: ModuleType, node_id: str, label: str, stage: str, *, by: str = "program", saves: str = "",
          redo: str = "", next: str | None = None, routes: tuple[str, ...] = (), hidden: bool = False,
          fn: Callable | None = None, route: Callable | None = None, reads: tuple[str, ...] = (),
          writes: tuple[str, ...] = (), skills: tuple[str, ...] = (), when: tuple[RunKind, ...] = ALWAYS,
          waits: bool = False) -> NodeSpec:
    """A node whose function and optional review, judge, apply and route sit in `module` under the usual names."""
    return NodeSpec(
        id=node_id, label=label, stage=stage, by=by, saves=saves, redo=redo, next=next, routes=routes, hidden=hidden, when=when,
        fn=fn or getattr(module, node_id),
        review=getattr(module, f"review_{node_id}", None), judge=getattr(module, f"judge_{node_id}", None),
        apply=getattr(module, f"apply_{node_id}", None), route=route or getattr(module, f"route_{node_id}", None),
        validate_decision=getattr(module, f"validate_{node_id}", None), reads=reads, writes=writes,
        guided=bool(skills), skills=skills, waits=waits,
    )


def _delivery(node_id: str, label: str, saves: str, redo: str, next: str | None, routes: tuple[str, ...] = (),
              reads: tuple[str, ...] = (), writes: tuple[str, ...] = ()) -> NodeSpec:
    return _node(deliver_steps, node_id, label, "delivery", saves=saves, redo=redo, next=next, routes=routes,
                 reads=reads, writes=writes, when=DELIVER)


# ---------------------------------------------------------------- main graph

_make, _check = workshop_steps.nodes("model_3d", CHANGE)
MAIN_NODES = (
    _node(edit_views, "edit_plan", tr("逐件核对改前模型与修改目标"), "plan", by="ai", when=CHANGE, next="wait_sheets",
          saves=tr("改前模型的四视图与本次修改目标"), redo=tr("重新核对修改目标"), writes=("editOriginal", "editPlan")),
    dataclasses.replace(_make, next="edit_match"),
    _node(edit_views, "edit_match", tr("匹配改后的实际网格"), "look", by="ai", when=CHANGE, next="wait_views",
          saves=tr("实渲四视图与部件对应关系"), redo=tr("重新渲染并核对对应关系"),
          reads=("made", "editPlan"), writes=("editInspection", "viewBatch")),
    dataclasses.replace(_check, fn=edit_views.check, validate_decision=edit_views.validate_check,
                        apply=edit_views.apply_check, route=edit_views.route_check, routes=("make", "edit_plan")),
    _node(plan, "intake", tr("入口分流"), "plan", waits=True, next="split", routes=("wait_parts", "wait_sheets", "arc"), when=DELIVER,
          saves=tr("输入类型、原图"), redo=tr("这一步")),
    _node(plan, "split", tr("确定整体或分件"), "plan", by="ai", next="blockout", routes=("split",),
          when=NEW,
          saves=tr("零件清单"), redo=tr("一次规划"),
          reads=("built", "viewBatch", "finishComparisons", "deferredViews", "viewRetries", "reworks"),
          writes=("components", "order", "targetLength", "measurement", "projectionSeeds", "pipelineDrawings",
                  "drawingJobs", "budget", "built", "viewBatch", "finishComparisons", "deferredViews", "viewRetries", "reworks", "surfaceMatching"),
          skills=("assetstudio-part-sheets/workflow-nodes#split",)),
    _node(blockout, "blockout", tr("搭粗模"), "plan", next="wait_materials", routes=("split", "blockout", "wait_views"),
          when=NEW,
          saves=tr("粗模、对比图"), redo=tr("这一步"),
          reads=("components", "order", "targetLength", "measurement", "sheets"),
          writes=("blockout", "camera", "components", "projectionSeeds")),
    _node(material_line, "wait_materials", tr("等待材质制作"), "plan", hidden=True, next="bind_materials", when=NEW,
          reads=("modulePlan", "components", "order", "surfaceMatching"), writes=("surfaceStudy", "surfaceMatches")),
    _node(material_line, "bind_materials", tr("对应材质与表面"), "plan", waits=True, next="wait_sheets", when=NEW,
          saves=tr("各表面使用的材质版本"), redo=tr("这一步"),
          reads=("modulePlan", "surfaceStudy", "surfaceMatches"), writes=("modulePlan",)),
    _node(sheets, "wait_sheets", tr("等待四视图"), "sheets", hidden=True, next="contract",
          when=MODELLING, routes=("make", "blockout", "wait_parts", "wait_sheets"),
          reads=("components", "order", "projectionSeeds", "pipelineDrawings", "modulePlan"),
          writes=("sheets", "projectionSeeds", "drawingJobs", "modulePlan")),
    _node(plan, "contract", tr("组件契约"), "high", waits=True, next="wait_parts", saves=tr("高模尺寸、接口和运动轴心"),
          when=NEW,
          redo=tr("这一步"),
          reads=("components", "order"), writes=("manifestPath", "planWorkers", "draftWorkers", "pairReviews",
                                                "independentWorkers", "checkEarlyRepairs")),
    _node(plan, "wait_parts", tr("等待各零件建成"), "high", hidden=True, next="wait_views", routes=("blockout",),
          when=NEW,
          reads=("components", "order", "blockout", "sheets", "manifestPath", "planWorkers", "draftWorkers",
                 "modulePlan", "finishLocks", "repaint", "finishBindings", "finishTransfers", "buildFromByPart",
                 "reviewRevisions", "deferredViews", "independentWorkers", "checkEarlyRepairs", "drawingJobs"),
          writes=("built", "earlyViews", "viewBatch", "workQueue", "modulePlan", "reviewRevisions", "finishComparisons",
                  "deferredViews", "finishBindings", "viewRetries", "reworks", "drawingJobs", "sheets", "components", "projectionSeeds", "pipelineDrawings", "blockout", "manifestPath")),
    _node(part_views, "wait_views", tr("等待逐件复核"), "high", hidden=True, next="join", routes=("wait_parts", "check"),
          when=MODELLING, reads=("sheets", "built", "viewBatch", "earlyViews", "meshComparisons", "finishComparisons",
                                 "modulePlan", "finishLocks", "deferredViews"),
          writes=("workQueue", "viewRetries", "reworks", "built", "editReports", "earlyViews", "meshComparisons", "finishComparisons",
                  "modulePlan", "finishLocks", "repaint", "finishBindings", "reviewRevisions", "independentWorkers")),
    _node(assemble, "join", tr("装配"), "final", next="iface", saves=tr("整机模型"), redo=tr("这一步"),
          when=NEW,
          reads=("components", "order", "built"), writes=("assembly", "components")),
    _node(assemble, "iface", tr("接口与关节"), "final", next="render", saves=tr("接口报告"), redo=tr("这一步"),
          when=NEW,
          reads=("components", "order", "built", "assembly"), writes=("interfaces",)),
    _node(assemble, "render", tr("多角度渲染"), "final", next="highpoly", saves=tr("六个角度的图"), redo=tr("这一步"),
          when=NEW,
          reads=("assembly",), writes=("renders",)),
    _node(assemble, "highpoly", tr("整机复核"), "final", by="ai", next="arc", routes=("wait_parts", "join"),
          when=NEW,
          saves=tr("复核结论"), redo=tr("只重跑复核"),
          reads=("assembly", "interfaces", "renders", "modulePlan", "finishLocks"),
          writes=("verdict", "repaint", "finishBindings", "finishTransfers", "finishLocks", "reviewRevisions", "meshComparisons", "reworks"), skills=("assetstudio-modeling/workflow-nodes#highpoly",)),
    _delivery("arc", tr("归档高模"), tr("高模存成第一版母版"), tr("这一步"), "budget", (END,),
          reads=("assembly", "masterOnly", "interfaces", "built", "sheets", "renders", "verdict", "history"), writes=("master", "masterReview")),
    _node(plan, "budget", tr("计算低模面数"), "delivery", next="repair", routes=("split", "wait_sheets"),
          when=DELIVER,
          saves=tr("面数预算"), redo=tr("一次评估"),
          reads=("master", "budget", "platform"), writes=("budget",)),
    _delivery("repair", tr("修复几何"), tr("修好的模型"), tr("这一步"), "retopo",
          reads=("master",), writes=("repaired",)),
    _delivery("retopo", tr("重拓扑"), tr("低模"), tr("这一步"), "low_uv", ("retopo",),
          reads=("master", "repaired", "budget", "qa", "qaRound"), writes=("low", "qa", "qaRound")),
    _node(game_surface,"low_uv",tr("低模 UV 展开"),"delivery",when=DELIVER,saves=tr("材质与烘焙 UV"),redo=tr("这一步"),next="bake",
          reads=("master", "low"), writes=("lowUV",)),
    _delivery("bake", tr("高低模烘焙"), tr("交付贴图"), tr("这一步"), "paint",
          reads=("master", "low", "lowUV"), writes=("baked",)),
    _node(game_surface,"paint",tr("PBR 材质与贴图"),"delivery",when=DELIVER,saves=tr("游戏材质与纹理"),redo=tr("这一步"),next="lod",
          reads=("master", "low", "lowUV", "baked")),
    _delivery("lod", tr("生成 LOD"), tr("LOD 各级"), tr("这一步"), "collider",
          reads=("master", "low", "baked"), writes=("lods",)),
    _delivery("collider", tr("碰撞体"), tr("碰撞体"), tr("这一步"), "qa",
          reads=("master", "budget", "lods"), writes=("colliders",)),
    _delivery("qa", tr("交付体检"), tr("体检报告"), tr("这一步"), "pack", ("retopo",),
          reads=("master", "lods", "colliders", "budget"), writes=("qa", "colliders")),
    _delivery("pack", tr("引擎打包"), tr("引擎包"), tr("这一步"), "engine",
          reads=("master", "lods", "qa"), writes=("package",)),
    _delivery("engine", tr("引擎内验证"), tr("导入报告、截图"), tr("这一步"), None,
          reads=("package",), writes=("engine",)),
    _node(variant_review, "review_frames", tr("同机位渲染"), "final", when=(), next="review_versions",
          saves=tr("多角度渲染"), redo=tr("这一步"),
          reads=("reviewRunId", "sourceAssetId"), writes=("reviewFiles",)),
    _node(variant_review, "review_versions", tr("版本对照"), "final", when=(),
          saves=tr("版本对照"), redo=tr("这一步"),
          reads=("reviewFiles", "reviewRunId", "sourceAssetId"), writes=("visualReview",)),
)

# ---------------------------------------------------------------- drawing child graph

SHEET_NODES = (
    _node(sheets, "draw", tr("画四视图"), "sheets", waits=True, by="ai", next="sheetcheck", when=MODELLING,
          saves=tr("每件的图和校验码"), redo=tr("正在画的那一张"),
          writes=("sheet",)),
    _node(sheets, "sheetcheck", tr("图面检查"), "sheets", waits=True, next="blueprint", when=MODELLING, routes=("draw",),
          saves=tr("检查结果"), redo=tr("这一步"),
          reads=("sheet",)),
    _node(sheets, "blueprint", tr("核对图纸"), "sheets", waits=True, by="ai", routes=("draw",), when=MODELLING,
          saves=tr("核对结论"), redo=tr("正在核对的那一件"),
          reads=("sheet",), skills=("assetstudio-part-sheets/workflow-nodes#blueprint",)),
)

# ---------------------------------------------------------------- part-building child graph


# Owner C writes the nodes, routes and returns of the part graph; the texts people read are written here.
BUILD_TEXTS = {
    "choose": (tr("选建模方式"), "", ""),
    "shape": (tr("建外形"), tr("脚本、网格"), tr("从已保存的脚本接着做")),
    "ready": (tr("确认建模网站可用"), "", ""),
    "picture": (tr("画单件图"), "", ""),
    "website": (tr("在建模网站上生成"), "", ""),
    "uv": (tr("展 UV"), tr("带 UV 的模型"), tr("这一步")),
    "mat": (tr("写材质"), tr("材质配方"), tr("只重写材质")),
    "maps": (tr("生成贴图"), tr("预览贴图、对照结果"), tr("这一步")),
    "partcheck": (tr("单件检查"), tr("检查报告、渲染图"), tr("这一步")),
    "partreview": (tr("独立复核"), tr("复核结论"), tr("只重跑复核")),
}
BUILD_NODES = tuple(
    dataclasses.replace(spec, when=NEW, label=BUILD_TEXTS[spec.id][0], saves=BUILD_TEXTS[spec.id][1],
                        redo=BUILD_TEXTS[spec.id][2])
    for spec in build.part_nodes("high")
)

MODULE_NODES = (
    _node(module_build, "module_shape", tr("模块精细建模"), "high", waits=True, by="ai", next="module_maps", when=NEW,
          redo=tr("这一步"), saves=tr("结构定义与部件网格"),
          writes=("drafts", "members"), skills=("assetstudio-modeling/workflow-nodes#module_shape",)),
    _node(module_build, "module_maps", tr("高模材质预览"), "high", next="module_check", when=NEW, redo=tr("这一步"), saves=tr("预览贴图、对照结果"),
          reads=("drafts",)),
    _node(module_build, "module_check", tr("模块装配检查"), "high", next="module_review", when=NEW, redo=tr("这一步"), saves=tr("检查报告、渲染图"),
          reads=("drafts",), writes=("previews",)),
    _node(module_build, "module_review", tr("汇总模块检查"), "high", routes=("module_shape", END), when=NEW,
          saves=tr("模块检查结果与待复核项"), redo=tr("这一步"),
          reads=("drafts", "previews")),
)

# ---------------------------------------------------------------- concept material child graph

STUDY_NODES = (
    _node(material_line, "study_surfaces", tr("从概念图设计材质"), "plan", waits=True, by="ai", next="study_samples", when=NEW,
          saves=tr("表面参数与命名"), redo=tr("重新设计材质"), writes=("palette", "sources", "round", "revise")),
    _node(material_line, "study_samples", tr("制作材质样片"), "plan", next="study_review", when=NEW,
          saves=tr("可编辑材质、贴图与双光照样片"), redo=tr("重做材质样片"),
          reads=("palette", "sources", "settled"), writes=("palette", "sources", "versions", "settled", "over", "revise")),
    _node(material_line, "study_review", tr("材质验收"), "plan", waits=True, by="ai", when=NEW, routes=("study_samples",),
          saves=tr("验收结论与入库版本"), redo=tr("重新验收"),
          reads=("palette", "sources", "versions", "round", "settled", "over"),
          writes=("palette", "sources", "versions", "round", "revise", "settled", "over")),
)

MATCH_NODES = (
    _node(material_line, "match_surfaces", tr("核对样片与表面"), "plan", waits=True, by="ai", when=NEW,
          saves=tr("各表面对应的样片"), redo=tr("重新对应"), writes=("chosen", "own")),
)


# ---------------------------------------------------------------- input and digest


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _image_file(store: Any, value: Any, what: str) -> str:
    path = store.resolve(str(value)).expanduser()
    if not path.is_file():
        raise _fail(tr("找不到{what}：{path}", what=what, path=str(value)))
    return str(path.resolve())


def _decode_image(store: Any, raw: str) -> str:
    data = raw.split(",", 1)[1] if raw.startswith("data:") and "," in raw else raw
    try:
        blob = base64.b64decode(data, validate=True)
    except ValueError:
        raise _fail(tr("图片内容不是有效的 base64")) from None
    if not blob:
        raise _fail(tr("图片内容是空的，请重新选择"))
    folder = Path(store.root) / "workflow_inputs"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{uuid.uuid4().hex}.png"
    target.write_bytes(blob)
    return str(target)


def _change(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    given = workshop_steps.taken("model_3d", store, raw, frozenset({"assetId"}), workshop_steps.MODEL_INPUT)
    given.update(workshop_steps.model_input(store, raw))
    if not (given["prompt"] or given["attachments"] or given["snips"] or given["referencePath"]):
        raise _fail(tr("请输入指令描述"))
    return given


def _take_pictures(store: Any, data: dict[str, Any]) -> None:
    """What came along beside the picture slot, or was kept of it by an earlier run: with an empty slot the first picture is the concept,
    all others and the moments of videos go along with it to every step."""
    from ... import references

    attachments = data.pop("attachments", None)
    given = references.workshop_pictures(store, attachments)
    still = next((row for row in given if row["seconds"] is None), None)
    if still and not (data.get("conceptPath") or data.get("sheetPath") or data.get("sourceAssetId")):
        given.remove(still)
        first = next(path for path in references.uploaded(store, attachments) if not references.is_video(path))
        data["conceptPath"] = str(references.clean_image(store, first, max_side=plan.CONCEPT_SIDE))
    pictures = [*inputs.kept_pictures(store, data.get("pictures") or []), *given]
    named = [Path(data[key]) for key in ("conceptPath", "sheetPath") if data.get(key)]
    shown = None
    if len(named) + len(pictures) > 1:
        shown = inputs.overview(store, [*({"path": str(references.clean_image(store, path)), "seconds": None} for path in named), *pictures])
    data.update(pictures=pictures, referencesPath=shown)


def _migrate_input(data: dict[str, Any], version: int) -> dict[str, Any]:
    """Old runs can be started anew. The superseded switch no longer changes what the workflow does."""
    if version < 4:
        data = {key: value for key, value in data.items() if key != "forceFourViews"}
    if version < 5:
        # Only the delivery class and physics selection survive a restart.
        data = dict(data)
        options = {k: v for k, v in (data.pop("budget", None) or {}).items()
                   if k in ("category", "includeColliders")}
        data.pop("maxTriangles", None)
        if "category" in data:
            options["category"] = data.pop("category")
        if options and not data.get("context"):
            data["budget"] = options
    return data


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    if raw.get("context") not in (None, {}):
        return _change(store, raw)
    if unknown := set(raw) - INPUT:
        raise _fail(tr("不认识的输入：{names}", names=", ".join(sorted(unknown))))
    data = {key: value for key, value in raw.items() if key != "context"}
    # A paste can race the capability request when the workshop has just mounted.
    if not data.get("cli") or data.get("cli") == "auto":
        preferred = ai.list_programs(store)["preferredCli"]
        if preferred != "auto":
            data["cli"] = preferred
    if data.get("cli") == "codex" and not data.get("cliModel"):
        data.update(ai.named_in_run("codex"))
    data.update(inputs.program_of(data))
    if "reviewRunId" in data:
        if (set(data) - {"reviewRunId", "sourceAssetId", "inputKind", "cli", "cliModel"}
                or data.get("inputKind", "model") != "model"
                or not all(isinstance(data.get(k), str) and data[k].strip() for k in ("reviewRunId", "sourceAssetId"))):
            raise _fail(tr("任务参数无效"))
        return {**data, "inputKind": "model"}
    if data.get("imageBase64"):
        data["conceptPath"] = _decode_image(store, str(data.pop("imageBase64")))
    for key, what in (("conceptPath", tr("概念图")), ("sheetPath", tr("四视图"))):
        if data.get(key):
            data[key] = _image_file(store, data[key], what)
    _take_pictures(store, data)
    if data.get("inputKind") not in (None, *plan.KINDS):
        raise _fail(tr("不支持的输入类型：{kind}", kind=str(data.get("inputKind"))))
    # Absent means: the split planner chooses it for a new model, the source's recorded type is used for an
    # existing one (see plan.intake). A given value must be one of the known types.
    asset_type = plan.requested_asset_type(data.get("assetType"))
    kind = plan.kind_of(data)
    if data.get("budget") is not None and (not isinstance(data["budget"], dict)
            or data["budget"].keys() - {"category", "includeColliders"}
            or type(data["budget"].get("includeColliders", True)) is not bool):
        raise _fail(tr("任务参数无效"))
    if type(data.get("masterOnly", False)) is not bool:
        raise _fail(tr("只交付高模母版需要使用布尔值"))
    if data.get("masterOnly"):
        if kind == "model":
            raise _fail(tr("只交付高模母版适用于新建模型和局部修改，不能用于已有模型的游戏交付"))
        if (data.get("engines") not in (None, ["generic"]) or data.get("projectPath") or data.get("budget")):
            raise _fail(tr("只交付高模母版时不生成低模或引擎包，请去掉交付预算和引擎目标"))
    if type(data.get("deriveFromMaster",False)) is not bool or (data.get("deriveFromMaster") and kind!="model"):
        raise _fail(tr("母版派生需要选择一个已有模型"))
    prompt = data.get("prompt") or ""
    if not isinstance(prompt, str):
        raise _fail(tr("提示词必须是文本"))
    prompt = prompt.strip()
    if data.get("parts") and kind != "edit":
        raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key="context.assetId"))
    if kind == "model" and data["pictures"]:
        raise _fail(tr("从已有模型派生游戏资产时不看参考图，请去掉附件"))
    if kind == "text" and not prompt and not data["pictures"]:
        raise _fail(tr("请写一句话描述要做什么，或者给一张概念图"))
    if kind in ("edit", "model") and not data.get("sourceAssetId"):
        raise _fail(tr("局部修改和导入模型需要给出原模型"))
    if data.get("sourceAssetId") and store.is_protected(str(data["sourceAssetId"])):
        # Every step works on files of the run, and the packages at its end are such files too: none of them is sealed.
        raise Problem(409, tr("「{name}」是付费素材或由付费素材做成，3D 建模工作流的每一步都会在电脑上留下未加密的模型文件，"
                              "所以不能从它开始。可以直接导出它，或在模型工坊里调整它的参数。",
                              name=store.asset(str(data["sourceAssetId"]))["name"]), code="PROTECTED_ASSET")
    if data.get("sourceAssetId"):
        store.check_asset_access(str(data["sourceAssetId"]))
    if kind == "edit" and not data.get("parts"):
        raise _fail(tr("局部修改需要选择要改的零件"))
    if kind == "edit" and (not isinstance(data["parts"], list) or not all(isinstance(i, str) and i for i in data["parts"])):
        raise _fail(tr("选中的零件无效"))
    if data.get("buildFrom") is not None and (kind != "edit" or data["buildFrom"] not in plan.BUILD_FROM):
        raise _fail(tr("局部修改的 buildFrom 只能是 shape、mat 或 maps"))
    if kind == "sheet" and not data.get("sheetPath"):
        raise _fail(tr("请给出四视图图片"))
    platform = data.get("platform") or "pc"
    if platform not in ("pc", "mobile"):
        raise _fail(tr("平台只能是 pc 或 mobile"))
    engines = data.get("engines") or ["generic"]
    if not isinstance(engines, list) or not set(engines) <= set(plan.ENGINES):
        raise _fail(tr("不支持的引擎：{engines}", engines=str(engines)))
    options = data.get("budget") or {}
    if "category" in options and options["category"] not in plan.CATEGORIES:
        raise _fail(tr("不支持的资产类别：{category}（可选 {categories}）", category=str(options["category"]),
                       categories=", ".join(plan.CATEGORIES)))
    if kind == "model" and "category" not in options:
        if asset_type != "organic_character":
            raise _fail(tr("缺少资产预算类别 category"))
        data["budget"] = {**options, "category": "character"}
    data.update(
        inputKind=kind,
        assetType=asset_type,
        platform=platform,
        engines=list(engines),
        name=str(data.get("name") or "").strip(),
    )
    return data


def quality_target(state: State) -> dict[str, Any]:
    """Report quality separately from elapsed time. Grades never decide release."""
    from ..model3d import assembly_review, inspection, quality_card, review_decision

    qa, verdict = state.get("qa") or {}, state.get("verdict") or {}
    package = state.get("package") or {}
    visual = qa.get("visual") or {}
    score = visual.get("score") if package.get("sha256") and visual.get("modelSha256") == package["sha256"] else None
    interface = state.get("interfaces") or {}
    parts = state.get("built") or {}
    active = state.get("order", list(state.get("components") or {}))
    unresolved = []
    for cid in active:
        part = parts.get(cid) or {}
        if not (part.get("checks") or {}).get("ok") or not review_decision.accepted(part.get("review") or {}):
            unresolved.append(cid)
    complete = bool(state.get("passed") and qa.get("passed") and not qa.get("notRun") and not qa.get("faults")
                    and active and not unresolved and assembly_review.approved(verdict)
                    and interface.get("ok") and not interface.get("sendBacks"))
    card = None
    if (state.get("modulePlan") or {}).get("reviewMode") == assembly_review.MODE:
        card = quality_card.assess(state)
        complete = complete and all(card["hardChecks"].values())
    return {"visualScore": score, "reviewScore": verdict.get("score"),
            **({"card": card} if card is not None else {}),
            "inspection": (state.get("lods") or {}).get("inspection"),
            "versions": inspection.public_versions(state),
            "engineVerified": (state.get("engine") or {}).get("verified"),
            "selectedSha256": (state.get("master") or {}).get("sha256"),
            "unresolvedParts": unresolved, "checksPassed": complete,
            "qualityMet": complete and type(score) in (int, float) and 0 <= score <= 100
                          and (card is None or card["passed"]),
            "timeLimitSeconds": 1800}


def digest(state: State) -> dict[str, Any]:
    from ..model3d import assembly_review

    if state.get("reviewRunId"):
        return {"visualReview": state["visualReview"], "summary": tr("版本对照")}
    if state.get("context"):
        return workshop_steps.digest("model_3d", state)
    master = state.get("master") or {}
    low = state.get("low") or {}
    triangles = low.get("triangles") or (state.get("assembly") or {}).get("triangles")
    master_only = bool(state.get("masterOnly"))
    if master_only:
        review = state.get("masterReview") or {}
        passed = bool(state.get("passed") is True and review.get("passed") is True and master.get("assetId")
                      and master.get("sha256") and master["sha256"] == review.get("modelSha256"))
        triangles = (state.get("assembly") or {}).get("triangles")
    else:
        passed = bool(state.get("passed", True))
    name = state.get("name") or tr("模型")
    summary = tr("{name}：{n} 面", name=name, n=triangles) if triangles else tr("{name}已完成", name=name)
    package = {} if master_only else state.get("package") or {}
    approval = (review if master_only else package if package.get("assetId") else master).get("userApproval")
    if (approval and master.get("sha256") and approval["modelSha256"] == master["sha256"]
            and (not master_only or review.get("modelSha256") == master["sha256"])):
        summary += tr("（已人工定版）")
        if not passed:
            summary += " · " + tr("整机复核") + tr("（未达标）")
    elif not passed:
        summary += tr("（未达标）")
    target = quality_target(state) if state.get("conceptPath") and not master_only else None
    if target and target["visualScore"] is not None:
        summary += tr(" · 概念视角 {score}/100", score=target["visualScore"])
    spec = package.get("deliverySpec")
    if not spec and package.get("assetId") and (state.get("budget") or {}).get("maxTriangles"):
        spec = deliver_steps.delivery_spec(state)
    made = package.get("assetId") or master.get("assetId")
    return {"assetId": made, "resultId": made,
            **({"masterReview": {**review, "passed": passed}} if master_only else {}),
            **({"libraryApproval": {**approval, "assetId": made}} if approval and not master_only else {}),
            **({"reviewDetails": assembly_review.breakdown(state)} if state.get("verdict") else {}),
            **({"deliverySpec": spec} if spec else {}),
            "passed": passed, "summary": summary, "triangles": triangles,
            **({"qualityTarget": target} if target else {}),
            "notices": [said] if (said := plan.limit_notice(state)) else [],
            "master": master or None, **({} if passed else {"reasons": unmet_reasons(state)})}


def unmet_reasons(state: State) -> list[str]:
    """Short texts for a result that stays below the bar."""
    from ..model3d import assembly_review

    reasons: list[str] = []
    verdict = state.get("verdict") or {}
    if verdict and verdict.get("accept") is False:
        reasons.append(tr("整机复核没有通过（{score} 分）", score=verdict.get("score", 0)))
        brief = (verdict.get("assessment") or {}).get("brief")
        if brief and brief["status"] != "met":
            reasons.append(brief["note"])
        reasons.extend(assembly_review.concerns(verdict))
    if verdict.get("unverifiedParts"):
        reasons.append(tr("这些部件未通过复核：{names}", names="、".join(verdict["unverifiedParts"])))
    if verdict.get("missing"):
        reasons.append(tr("整机里缺少：{names}", names="、".join(str(m) for m in verdict["missing"])))
    if state.get("masterOnly"):
        review = state.get("masterReview") or {}
        movie = verdict.get("mediaReview") or {}
        if not review.get("assemblyPassed") and movie.get("decision") != "accept":
            reasons.append(movie.get("note") or tr("高模未完成整机复核"))
        if not review.get("interfacesPassed"):
            reasons.append(tr("高模未通过接口检查"))
        if failed := [row["id"] for row in review.get("parts") or [] if row.get("passed") is False]:
            reasons.append(tr("这些部件未通过复核：{names}", names="、".join(failed)))
    qa = state.get("qa") or {}
    if qa.get("passed") is False or qa.get("ok") is False:
        reasons.append(tr("交付体检没有通过"))
    if (state.get("blockout") or {}).get("passed") is False:
        reasons.append(tr("粗模和概念图对不上"))
    return reasons or [tr("没有达到质量门槛，详情见没把握清单")]


# ---------------------------------------------------------------- definition


def _stage_labels(state: State) -> dict[str, str]:
    order = state.get("order")
    if state.get("inputKind") not in CONCEPT_INPUTS or not order:
        return {}
    components = state.get("components") or {}
    if not all((components.get(cid) or {}).get("placements") for cid in order):
        return {}
    return {"plan": plan.inventory_label([components[cid] for cid in order])}


def _inactive_graphs(state: State) -> frozenset[str]:
    inactive = _inactive_builders(state)
    if state.get("inputKind") and not (state.get("surfaceStudy") or material_line.studying(state)
                                       or "surfaces" in (state.get("modulePlan") or {})):
        inactive |= {"study", "match"}
    sources = (state.get("modulePlan") or {}).get("materialSources")
    if (sources and all("version" in src for src in sources.values())) or (not sources and (
            "module" in inactive or state.get("order") or state.get("context") or state.get("inputKind") in ("edit", "model", "sheet"))):
        return inactive | {"materials"}
    return inactive


def _inactive_builders(state: State) -> frozenset[str]:
    """Leave both choices pending until the split has actually selected one."""
    if state.get("context"):
        return frozenset(("build", "module", "sheet")) if state.get("editPlan") and not state.get("order") else frozenset(("build", "module"))
    kind = state.get("inputKind")
    if kind == "model":
        return frozenset(("sheet", "build", "module", "views"))
    if kind == "edit" and state.get("editBaselines"):
        return frozenset(("module",)) if not state.get("modulePlan") else frozenset()
    if state.get("assetType") == "organic_character":
        return frozenset(("module",)) if kind != "edit" else frozenset(("sheet", "module"))
    if kind == "edit":
        # An archived module can still fall back to a legacy part edit.
        return frozenset(("sheet", "module")) if not state.get("modulePlan") else frozenset(("sheet",))
    if kind in CONCEPT_INPUTS and state.get("modulePlan"):
        return frozenset(("build",))
    if state.get("order") and state.get("components"):
        return frozenset(("module",))
    return frozenset()


registry.register(WorkflowDefinition(
    id="model_3d.standard",
    domain="model_3d",
    version=5,
    migrate_input=_migrate_input,
    target="assetId",
    delivers=lambda given: plan.kind_of(given) == "model",
    options={
        "masterOnly": "Boolean. For a new model, stop after component and assembly review and high-poly GLB archival. "
                      "No low-poly model or engine package. Check masterReview.passed before use.",
        "engines": "Delivery targets, any of generic, godot, unity, unreal (default generic). For a new model.",
        "platform": "pc or mobile (default pc).",
        "budget": "Delivery options only. category and includeColliders. For an existing model supply category. "
                  "The program measures triangle counts from the archived mesh.",
    },
    needs=(("agentCli",), ("blender",)),
    inactive_graphs=_inactive_graphs,
    stage_labels=_stage_labels,
    label=tr("制作模型"),
    summary=tr("按文字或参考图从零做一个模型，或修改选中的模型和零件；也能把高模做成交付到引擎的游戏资产"),
    graphs={
        "main": GraphSpec(name="main", state=ModelRunState, entry="intake", nodes=MAIN_NODES,
                          enter=lambda state: "review_frames" if state.get("reviewRunId") else "edit_plan" if state.get("context") else None,
                          enters=("edit_plan", "review_frames")),
        "pair": GraphSpec(name="pair", state=variant_review.PairState, entry="assess_pair",
                          nodes=(_node(variant_review, "assess_pair", tr("版本对照"), "final", by="ai", when=(),
                                       saves=tr("检查结果"), redo=tr("这一步"),
                                       reads=("brief", "files", "views"), writes=("report",)),),
                          output=variant_review.output, parent_node="review_versions"),
        "study": GraphSpec(name="study", state=material_line.StudyState, entry="study_surfaces", nodes=STUDY_NODES,
                           output=material_line.study_output, parent_node="wait_materials", started_by="intake"),
        "match": GraphSpec(name="match", state=material_line.MatchState, entry="match_surfaces", nodes=MATCH_NODES,
                           output=material_line.match_output, parent_node="wait_materials", started_by="split"),
        "materials": GraphSpec(name="materials", state=material_line.MaterialState, entry="sample_materials",
                               nodes=(_node(material_line, "sample_materials", tr("材质样片"), "sheets", when=NEW,
                                            saves=tr("材质版本、双光照样片与表面绑定"), redo=tr("重做材质样片"),
                                            reads=("palette", "sources"), writes=("versions",)),),
                               output=material_line.output, parent_node="wait_sheets"),
        "sheet": GraphSpec(name="sheet", state=SheetState, entry="draw", nodes=SHEET_NODES, enter=sheets.enter_sheet,
                           enters=("sheetcheck",), output=sheets.sheet_output, parent_node="wait_sheets"),
        "build": GraphSpec(name="build", state=PartState, entry="choose", nodes=BUILD_NODES, enter=build.enter,
                           enters=("uv", "mat", "maps"),
                           output=surface.part_output, parent_node="wait_parts"),
        "module": GraphSpec(name="module", state=module_build.ModuleState, entry="module_shape", nodes=MODULE_NODES,
                            output=module_build.module_output, parent_node="wait_parts"),
        "views": GraphSpec(name="views", state=part_views.ViewState, entry="compare_views",
                           nodes=(_node(part_views, "compare_views", tr("成模与四视图逐角核对"), "high", waits=True, by="ai", when=MODELLING,
                                        saves=tr("四视图对照与修改依据"), redo=tr("只复核当前部件"),
                                        reads=("sheet", "part", "finishComparison"), writes=("report",)),),
                           output=part_views.output, parent_node="wait_views", progress_by_component=True),
    },
    stages=STAGES,
    key_stops=KEY_STOPS,
    every_stops=EVERY_STOPS,
    touch_step="join",
    doubts_first=("qa", "retopo"),
    prepare=prepare,
    digest=digest,
))
