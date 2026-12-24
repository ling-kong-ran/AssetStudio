"""The VFX workshop as a workflow: design an effect from words, pictures and videos, make its textures and gas, look at it in the
workshop's own player, let a person confirm or change it, then deliver it as a file and as engine packages."""

from __future__ import annotations

import tempfile
import unicodedata
from pathlib import Path
from typing import Any

from ... import planner, vfx_library, vfx_textures
from ...i18n import tr
from ...store import Problem
from ...vfx import review
from .. import gates, registry
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition
from ..vfx_steps import steps
from ..vfx_steps.state import VfxState

DOMAIN = "vfx"
STAGES = (StageSpec("design", tr("方案")), StageSpec("art", tr("贴图与气体")), StageSpec("look", tr("预览与确认")), StageSpec("deliver", tr("交付")))
BESIDE = 3  # pieces of a batch under way at once, and so the most that is spent after one of them fails
KEY_STOPS = frozenset({"confirm"})
EVERY_STOPS = frozenset({"design", "textures", "confirm"})
INPUT = frozenset({"prompt", "graph", "originPreset", "change", "color", "name", "category", "engines", "attachments", "batch"})


def _batch_next(state: State) -> dict[str, Any]:
    """The first piece alone, the others a few at a time. Only running items exist: their interrupts and the unsent briefs
    live in the checkpointer."""
    done = state.get("batchResults") or []
    items = state["batchItems"][len(done):len(done) + (BESIDE if done else 1)]
    results = gates.wait_children([
        # `required`: a piece that failed stops the batch as failed, so that it goes on from there once the cause is put right.
        # One that a person gave up ends the batch with what is finished.
        {"graph": "main", "key": f"piece{number:03d}", "title": item["prompt"][:40], "required": True, "abandonable": True,
         "input": {**item, "batchFirst": 0 if done else len(state["batchItems"])}} for number, item in enumerate(items, len(done) + 1)])
    return {"batchResults": [*done, *({
        "id": result["runId"], "passed": result.get("status") == "completed" and (result.get("output") or {}).get("passed") is True,
        "status": result["status"], "name": item["prompt"][:40],
    } for item, result in zip(items, results))]}


def _continue_batch(state: State) -> str:
    done = state["batchResults"]
    return "batch_next" if all(r["passed"] for r in done) and len(done) < len(state["batchItems"]) else "__end__"


NODES = (
    NodeSpec(id="batch_next", label=tr("等待本件完成"), stage="design", hidden=True,
             fn=_batch_next, route=_continue_batch, routes=("batch_next", "__end__")),
    NodeSpec(id="design", label=tr("设计特效"), stage="design", by="ai", fn=steps.design, next="textures", routes=("design",),
             saves=tr("分阶段、分图层的特效方案"), redo=tr("按意见重新设计方案"), review=steps.review_design, judge=steps.judge_design,
             apply=steps.apply_design, route=steps.route, validate_decision=steps.validate_design,
             writes=("effect", "graph", "sealed", "plan"), guided=True, skills=(steps.planning.GUIDE,)),
    NodeSpec(id="textures", label=tr("准备贴图和气体"), stage="art", by="ai", fn=steps.assets, next="preview", routes=("textures",),
             saves=tr("方案要用的贴图和气体录像"), redo=tr("只做还没有的和打回的部分"), review=steps.review_textures, judge=steps.judge_textures,
             apply=steps.apply_textures, route=steps.route, validate_decision=steps.validate_textures,
             reads=("graph", "sealed"), writes=("textures",)),
    NodeSpec(id="preview", label=tr("渲染与检查"), stage="look", fn=steps.preview, next="confirm",
             saves=tr("动态预览、关键时刻、多视角画面和检查结果"), redo=tr("重新渲染预览"),
             reads=("effect", "graph", "sealed", "plan", "textures"), writes=("preview",)),
    NodeSpec(id="confirm", label=tr("效果确认"), stage="look", fn=steps.confirm, next="deliver", routes=("design", "deliver", "__end__"),
             saves=tr("确认的版本"), redo=tr("按意见修改方案并重新预览"), review=steps.review_confirm, judge=steps.judge_confirm,
             apply=steps.apply_confirm, route=steps.route, validate_decision=steps.validate_confirm,
             reads=("effect", "graph", "sealed", "plan", "preview"), writes=("approved",)),
    NodeSpec(id="deliver", label=tr("入库与导出"), stage="deliver", fn=steps.deliver, saves=tr("可编辑的特效文件和引擎包"),
             redo=tr("重新写出文件"),
             reads=("effect", "graph", "sealed", "textures", "approved"), writes=("delivered",)),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _overview(store, pictures) -> str | None:
    """All references with their seconds on one sheet: what the run page shows, so a person sees which moments of a video
    were taken."""
    if len(pictures) < 2:
        return None
    from ...references import clean_image

    rows = [steps.planning.Picture(str(i) if row["seconds"] is None else f"{row['seconds']:g} s", Path(row["path"]).read_bytes())
            for i, row in enumerate(pictures, 1)]
    with tempfile.TemporaryDirectory(dir=store.stage) as folder:
        path = Path(folder) / "references.png"
        path.write_bytes(steps.planning.sheet(rows))
        return str(clean_image(store, path))


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    from ...references import workshop_pictures
    from ...vfx import native, schema

    unknown = sorted(set(raw) - INPUT)
    if unknown:
        raise _fail(tr("{where} 有不认识的字段：{fields}。可用字段：{allowed}。", where="input", fields=", ".join(unknown), allowed=", ".join(sorted(INPUT))))
    prompts, origin = raw.get("batch"), raw.get("originPreset")
    if origin is not None and (not isinstance(origin, str) or not origin.strip() or raw.get("graph") is None):
        raise _fail(tr("originPreset 是付费预设的 id，说明 graph 里的方案来自哪个预设，要和 graph 一起提供"))
    if prompts is not None:
        if (not isinstance(prompts, list) or not 2 <= len(prompts) <= 100 or raw.get("graph") is not None
                or not all(isinstance(p, str) for p in prompts)):
            raise _fail(tr("批量制作需要 2 到 100 条新建指令"))
        # Validate all lines before launching even the first. Resolve identical attachments only once.
        shared = workshop_pictures(store, raw.get("attachments"))
        overview = _overview(store, shared)
        items, seen = [], set()
        for line in prompts:
            item = prepare(store, {**{k: raw[k] for k in ("engines", "category", "color") if k in raw}, "prompt": line})
            normalized = "".join(unicodedata.normalize("NFKC", item["prompt"]).casefold().split())
            if normalized in seen:
                raise _fail(tr("有重复指令，请先修改"))
            seen.add(normalized)
            items.append({**item, "pictures": shared, "referencesPath": overview})
        return {"batchItems": items, "batchResults": []}

    pictures = workshop_pictures(store, raw.get("attachments"))
    try:
        # A reference says what is wanted as well as words do.
        prompt = "" if raw.get("prompt") == "" and pictures and raw.get("graph") is None else planner.validate_prompt(raw.get("prompt"))
        color = None if raw.get("color") is None else planner.validate_hex_color(raw["color"])
    except planner.PlannerValidationError as exc:
        raise _fail(exc.user_message) from exc
    category, name, change = raw.get("category"), raw.get("name"), raw.get("change") or ""
    if category is not None and category not in planner.VFX_PRIMARY_CATEGORIES:
        raise _fail(tr("不支持的特效类别 {value}，可用 {names}", value=str(category), names="、".join(planner.VFX_PRIMARY_CATEGORIES)))
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise _fail(tr("{field} 必须是非空字符串。", field="name"))
    if not isinstance(change, str):
        raise _fail(tr("{field} 必须是非空字符串。", field="change"))
    engines = raw.get("engines") or []
    if not isinstance(engines, list) or not set(map(str, engines)) <= set(native.TARGETS):
        raise _fail(tr("不支持的引擎 {target}，可用 {names}", target=", ".join(map(str, engines)) if isinstance(engines, list) else str(engines),
                       names="、".join(native.TARGETS)))
    data: dict[str, Any] = {
        "prompt": prompt, "category": category, "color": color, "name": name.strip()[:60] if name else None,
        "change": change.strip(), "engines": list(dict.fromkeys(engines)), "pictures": pictures, "referencesPath": _overview(store, pictures),
    }
    graph = raw.get("graph")
    if graph is None:
        if data["change"]:
            raise _fail(tr("修改意见需要和现有方案 graph 一起提供"))
        return data
    if category is None or name is None:
        raise _fail(tr("自带特效方案时需要写明 name 和 category"))
    # Textures that were not drawn yet are drawn by the run; everything else has to be right.
    graph = vfx_textures.with_pictures(store, graph)
    found = schema.problems(steps.planning.with_blanks(graph)) if isinstance(graph, dict) else [tr("需要对象")]
    if found:
        raise _fail(tr("特效方案不符合格式：{problem}", problem=str(found[0])))
    data["effect"] = {"name": data["name"], "category": category, "color": color or graph["design"]["color"], "description": prompt}
    paid = None if origin is None else vfx_library.paid_origin(origin.strip())
    if paid is None:
        return {**data, **dict(zip(("graph", "textures"), steps.pack(store, graph)))}
    # It stays a paid effect all the way: neither the input nor any step keeps a clear copy of the design.
    data["effect"]["originPreset"] = paid
    return {**data, "sealed": steps.sealed_input(store, data["effect"], graph), "textures": {}}


def digest(state: State) -> dict[str, Any]:
    if state.get("batchItems"):
        results = state.get("batchResults") or []
        total = len(state["batchItems"])
        count = sum(1 for item in results if item["passed"])
        text = (tr("已完成 {n} 件特效", n=count) if count == total else
                tr("已暂停后续提交，完成 {n}/{total} 件，剩余 {left} 件未启动", n=count, total=total, left=total - len(results)))
        return {"passed": count == total, "summary": text, "reasons": [] if count == total else [text],
                "batchResults": results, "remaining": total - len(results)}
    delivered, preview = state.get("delivered") or {}, state.get("preview") or {}
    passed = bool(state.get("passed") and delivered)
    if passed:
        summary = tr("{name}已完成并入库", name=state["effect"]["name"]) + " · " + review.spending(preview["cost"]["milliseconds"])
    else:
        summary = tr("已保留草稿和检查意见，未入库")
    issues = [issue["what"] for issue in preview.get("issues") or []]
    return {
        "assetId": None, "passed": passed, "summary": summary, "reasons": [] if passed else [summary, *issues[:2]],
        "draft": not passed, "unmetNode": None if passed else "confirm", "issues": issues,
        "notices": (state.get("plan") or {}).get("notices") or [],
        **({"name": state["effect"]["name"], "category": state["effect"]["category"],
            "originPreset": state["effect"].get("originPreset"), "file": delivered["file"],
            "preview": preview["folder"], "native": [p["target"] for p in delivered["packages"]],
            "packages": [Path(p["path"]).name for p in delivered["packages"]]} if passed else {"native": []}),
    }


DEFINITION = WorkflowDefinition(
    id="vfx.standard",
    domain=DOMAIN,
    starts="prompt",
    default=True,
    options={"engines": "List of engines to build packages for, any of godot, unity, unreal. The editable effect is "
                        "always delivered."},
    needs=(("agentCli", "dialogueModel"),),
    label=tr("制作特效"),
    graphs={"main": GraphSpec(name="main", state=VfxState, entry="design", nodes=NODES, enters=("batch_next",),
                              enter=lambda state: "batch_next" if state.get("batchItems") else None,
                              output=lambda state: {"passed": bool(state.get("passed") and state.get("delivered")), "assetId": None})},
    stages=STAGES,
    key_stops=KEY_STOPS,
    every_stops=EVERY_STOPS,
    prepare=prepare,
    digest=digest,
)

registry.register(DEFINITION)
