"""The VFX workshop as a workflow: plan the layered design, texture its layers, preview it, let a person confirm or
tune it, then bake it into the library and pack it for the engines."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

from ... import planner, vfx_textures
from ...i18n import tr
from ...store import Problem
from .. import gates, registry
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition
from ..vfx_steps import distinct, steps
from ..vfx_steps.state import VfxState

DOMAIN = "vfx"
MODES = ("auto", "local", "ai")

STAGES = (
    StageSpec("design", tr("战斗设计")), StageSpec("layout", tr("动态预演")),
    StageSpec("art", tr("素材与合成")), StageSpec("look", tr("场景验证")), StageSpec("deliver", tr("交付")),
)
KEY_STOPS = frozenset({"blockout", "confirm"})
EVERY_STOPS = frozenset({"design", "blockout", "textures", "confirm"})


def _spec(node_id: str, label: str, stage: str, *, by: str = "program", saves: str = "", redo: str = "",
          next: str | None = None, routes: tuple[str, ...] = ()) -> NodeSpec:
    fn = getattr(steps, node_id)
    return NodeSpec(
        id=node_id, label=label, stage=stage, by=by, fn=fn, saves=saves, redo=redo, next=next, routes=routes,
        review=getattr(steps, f"review_{node_id}", None), judge=getattr(steps, f"judge_{node_id}", None),
        apply=getattr(steps, f"apply_{node_id}", None), route=getattr(steps, f"route_{node_id}", None),
        evaluation=getattr(steps, f"evaluation_{node_id}", None),
    )


def _batch_next(state: State) -> dict[str, Any]:
    """Only the running item exists. Both its interrupt and the unsent briefs live in the checkpointer."""
    index = len(state.get("batchResults") or [])
    item = state["batchItems"][index]
    result, = gates.wait_children([{"graph": "main", "key": f"piece{index + 1:03d}", "title": item["name"],
                                    "input": {**item, "batchFirst": len(state["batchItems"]) if not index else 0}}])
    receipt = result.get("output") or {}
    released = result.get("status") == "completed" and receipt.get("passed") is True and receipt.get("assetId")
    return {"batchResults": [*(state.get("batchResults") or []), {
        "id": result["runId"], "passed": bool(released), "assetId": receipt.get("assetId"),
        "status": result["status"], "name": item["name"],
    }]}


def _continue_batch(state: State) -> str:
    done = state["batchResults"]
    return "batch_next" if done[-1]["passed"] and len(done) < len(state["batchItems"]) else "__end__"


NODES = (
    NodeSpec(id="batch_next", label=tr("等待本件完成"), stage="design", hidden=True,
             fn=_batch_next, route=_continue_batch, routes=("batch_next", "__end__")),
    _spec("intake", tr("技能需求"), "design", next="design", saves=tr("技能需求"),
          redo=tr("重新读取需求")),
    _spec("design", tr("分层与动作设计"), "design", by="ai", next="budget", routes=("design",),
          saves=tr("分层特效方案"), redo=tr("按意见重新设计方案")),
    _spec("budget", tr("时序与预算"), "layout", next="textures", routes=("blockout",),
          saves=tr("图层时序和峰值开销"), redo=tr("重算活跃图层和发射量")),
    _spec("blockout", tr("双视角预演"), "layout", next="textures", routes=("blockout",),
          saves=tr("游戏视角与俯视动态预演"), redo=tr("只重算预演，不生成贴图")),
    _spec("textures", tr("生成图层贴图"), "art", by="ai", next="materials", routes=("textures",), saves=tr("图层贴图"),
          redo=tr("只补没有贴图的图层")),
    _spec("materials", tr("材质依赖检查"), "art", next="combine", saves=tr("图层和材质对应关系"),
          redo=tr("复查已生成的材质")),
    _spec("combine", tr("合成时序"), "art", next="preview", saves=tr("最终时序和改动图层"),
          redo=tr("复用已有贴图重新合成")),
    _spec("preview", tr("视口预览"), "look", next="inspect", saves=tr("视口原图、动态序列、技术检查"),
          redo=tr("重新渲染预览")),
    _spec("inspect", tr("技术检查"), "look", next="confirm",
          saves=tr("六项指标与问题清单"), redo=tr("重新检查已保存的序列")),
    _spec("confirm", tr("效果确认与局部调参"), "look", next="freeze", routes=("design", "textures", "combine", "__end__"),
          saves=tr("确认的特效、调整的参数"), redo=tr("按意见重做，或只改参数后重新预览")),
    _spec("freeze", tr("锁定版本"), "deliver", next="bake",
          saves=tr("锁定版本"), redo=tr("仅核对本次发布版本")),
    _spec("bake", tr("烘焙入库"), "deliver", next="export", routes=("__end__",), saves=tr("特效模型入库"), redo=tr("这一步")),
    _spec("export", tr("引擎包导出"), "deliver", saves=tr("Godot、Unity、Unreal 引擎包"), redo=tr("这一步")),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    from ...vfx_export import KINDS

    from ...flow_media.references import workshop_images

    prompts = raw.get("batch")
    if prompts is not None:
        if (not isinstance(prompts, list) or not 2 <= len(prompts) <= 100
                or raw.get("graph") is not None or not all(isinstance(p, str) for p in prompts)):
            raise _fail(tr("批量制作需要 2 到 100 条新建指令"))
        # Validate all lines before launching even the first. Resolve identical attachments only once.
        base = {k: raw[k] for k in ("mode", "engines", "kind", "category") if k in raw}
        refs = workshop_images(store, raw.get("attachments"))
        items, seen = [], set()
        for line in prompts:
            item = prepare(store, {**base, "prompt": line})
            normalized = "".join(unicodedata.normalize("NFKC", item["prompt"]).casefold().split())
            if normalized in seen:
                raise _fail(tr("有重复指令，请先修改"))
            seen.add(normalized)
            items.append({**item, "references": refs})
        return {"batchItems": items, "batchResults": []}

    # A client may supply an editable graph, never checkpoint data, scores or local file paths.
    public_fields = ("prompt", "graph", "kind", "color", "mode", "engines", "textureLayers", "name", "category")
    data = {k: raw[k] for k in public_fields if k in raw}
    data["references"] = workshop_images(store, raw.get("attachments"))
    graph = data.get("graph")
    if graph is not None:
        data["graph"] = steps.valid_graph(graph)
    try:
        prompt = planner.validate_prompt(data.get("prompt") if data.get("prompt") is not None
                                         else data.get("name"))
    except planner.PlannerValidationError:
        raise _fail(tr("请写一句话描述要做的特效")) from None
    kind = str(data.get("kind") or "auto").strip().lower()
    if kind != "auto" and kind not in KINDS:
        raise _fail(tr("不支持的特效类型：{kind}", kind=kind))
    if graph is not None and kind == "auto":
        raise _fail(tr("自带特效方案时需要指定特效类型"))
    mode = data.get("mode") or "auto"
    if mode not in MODES:
        raise _fail(tr("规划方式只能是 auto、local 或 ai"))
    # Resolve the application image channel first, just like model3d.draw.
    # A run keeps its resolved source for retries. Composer state and incoming
    # provider hints never override project-wide settings.
    from ... import media
    data["mediaChannel"] = "local" if mode == "local" else media.image_route(
        store, allow_agent=graph is None and data.get("textureLayers") is None)
    engines = data.get("engines") or []
    if not isinstance(engines, list) or not set(engines) <= set(steps.ENGINES):
        raise _fail(tr("不支持的引擎：{engines}", engines=str(engines)))
    layers = data.get("textureLayers")
    if layers is not None and (not isinstance(layers, list) or not set(layers) <= set(vfx_textures.LAYER_IDS)):
        raise _fail(tr("贴图图层只能是 form0 到 form9"))
    if data.get("color") is not None:
        try:
            data["color"] = planner.validate_hex_color(data["color"])
        except planner.PlannerValidationError as exc:
            raise _fail(exc.user_message) from exc
    # Only constraints explicitly supplied for a new design survive subsequent Agent revisions.
    # Metadata carried by an editable graph describes the old design.
    data["briefFields"] = {key: data[key] for key in ("kind", "color", "name", "category")
                           if graph is None and data.get(key)}
    if "kind" in data["briefFields"]:
        data["briefFields"]["kind"] = kind
    data.update(prompt=prompt, kind=kind, mode=mode, engines=list(dict.fromkeys(engines)),
                name=str(data.get("name") or "").strip()[:60] or prompt[:40])
    return data


def digest(state: State) -> dict[str, Any]:
    if state.get("batchItems"):
        results = state.get("batchResults") or []
        total = len(state["batchItems"])
        count = sum(1 for item in results if item["passed"])
        text = (tr("已完成 {n} 件特效", n=count) if count == total else
                tr("已暂停后续提交，完成 {n}/{total} 件，剩余 {left} 件未启动",
                   n=count, total=total, left=total-len(results)))
        return {"passed": count == total, "summary": text, "reasons": [] if count == total else [text],
                "batchResults": results, "remaining": total - len(results)}
    baked = state.get("baked") or {}
    passed = bool(state.get("passed") and baked.get("assetId") and steps.accepted(state))
    if passed:
        summary = tr("{name}已烘焙入库", name=state.get("name") or "")
    elif state.get("draft"):
        summary = tr("已保留草稿和检查意见，未烘焙入库")
    else:
        summary = tr("未达标，已保留预览和检查意见，未烘焙入库")
    preview = state.get("preview") or {}
    issues = (preview.get("technical") or {}).get("issues") or []
    return {"assetId": baked.get("assetId") if passed else None, "passed": passed, "summary": summary,
            "reasons": [] if passed else [summary, *issues[:2]],
            "draft": bool(state.get("draft")) and not passed,
            "mechanism": distinct.mechanism(state["graph"]) if passed else None,
            "unmetNode": None if passed else ("confirm" if steps.accepted(state) else "inspect"),
            "previewIndex": Path(preview["heroPath"]).parent.name if passed and preview.get("heroPath") else None,
            "category": state.get("category") if passed else None,
            "technical": (state.get("inspection") or {}).get("technical"),
            "native": [row["target"] for row in state.get("native") or []] if passed else []}


DEFINITION = WorkflowDefinition(
    domain=DOMAIN,
    label=tr("特效"),
    graphs={"main": GraphSpec(name="main", state=VfxState, entry="intake", nodes=NODES,
                              enter=lambda state: "batch_next" if state.get("batchItems") else None,
                              output=lambda state: {"passed": bool(state.get("passed") and steps.accepted(state)),
                                                    "assetId": (state.get("baked") or {}).get("assetId")})},
    stages=STAGES,
    key_stops=KEY_STOPS,
    every_stops=EVERY_STOPS,
    prepare=prepare,
    digest=digest,
)

registry.register(DEFINITION)
