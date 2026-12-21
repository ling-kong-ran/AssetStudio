"""Nodes of the VFX workflow. Every node calls the function behind the workshop's HTTP route of the same step:

design   -> POST /production/vfx            planner.plan_vfx
textures -> POST /vfx/textures/generate     vfx_textures.generate_vfx_texture
preview  -> Studio WebGL renderer and technical evidence
bake     -> POST /production/vfx/bake       vfx_export.compile_vfx, store import
export   -> POST /production/vfx/native/*   vfx_native.package behind paid_export.authorize_export
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable

from fastapi import HTTPException

from ... import (
    media,
    planner,
    vfx_native,
    vfx_textures,
)
from ...i18n import tr
from ...store import Problem
from .. import gates
from ..types import InterruptRequest, ResumeDecision
from . import sheet, blocking, production, tuning

logger = logging.getLogger(__name__)

ENGINES = ("godot", "unity", "unreal")
TEXTURE_SIZE = 256


intake = production.intake
budget = production.budget
blockout = blocking.capture
review_blockout = blocking.review
apply_blockout = blocking.apply
materials = production.materials
combine = production.combine


def route_budget(state: dict[str, Any]) -> str | None:
    return "blockout" if production.should_block(state) else None


def route_blockout(state: dict[str, Any]) -> str | None:
    return "blockout" if _last(state, "blockout").get("decision") == "revise" else None


def _ctx() -> Any:
    return gates.context()


def _max_rework() -> int:
    return int(_ctx().policy()["maxRework"])


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _attempt(ctx: Any, key: str, action: Callable[[], Any]) -> Any:
    """`ctx.once` for an action whose failure is known not to have happened, so a retry may run it again."""

    def guarded() -> Any:
        try:
            return action()
        except Exception:
            ctx.records.once_clear(ctx.run_id, key)
            raise

    return ctx.once(key, guarded)


def _bad_input(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _plan_problem(exc: planner.PlannerError) -> Problem:
    status = 422 if isinstance(exc, planner.PlannerValidationError) else 502
    return Problem(status, exc.user_message, code="WORKFLOW_VFX_PLAN")


def valid_graph(graph: Any) -> dict[str, Any]:
    try:
        checked = planner.validate_vfx_graph_input(graph)
    except planner.PlannerValidationError as exc:
        raise _bad_input(exc.user_message) from exc
    if not checked.get("design"):
        raise _bad_input(tr("需要组合特效图"))
    return checked


def _visible(graph: dict[str, Any]) -> list[dict[str, Any]]:
    return [layer for layer in graph["layers"] if layer.get("visible")]


def _light(graph: dict[str, Any]) -> dict[str, Any]:
    """The design without the picture data of its textures, for the screen."""
    shown = copy.deepcopy(graph)
    if "materialAtlas" in shown:
        shown["materialAtlas"].pop("url", None)
        shown["materialAtlas"].pop("thickness", None)
    for layer in shown["layers"]:
        if "texture" in layer:
            layer["texture"] = {k: v for k, v in layer["texture"].items() if k != "url"}
    return shown


# ---------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------


def _plan(store: Any, prompt: str, state: dict[str, Any], graph: dict[str, Any] | None) -> dict[str, Any]:
    try:
        revision = (state.get("revision") or "").strip()
        mode = state.get("mode") or "auto"
        from ... import vfx_direction, vfx_materials

        vfx_direction.require_model(mode)
        constraints = state.get("briefFields", {} if graph else state)
        kind = constraints.get("kind") or "auto"
        category = constraints.get("category")
        use_atlas = (state.get("mediaChannel") in {"google_flow", "image_channel", "codex_image"}
                     and state.get("textureLayers") is None)
        if graph:
            # The source graph, not its title, determines the editable representation.
            use_atlas = any(layer.get("medium") for layer in graph["layers"])
        if use_atlas:
            evidence = (state.get("preview") or {}) if revision else {}
            study, views = evidence.get("sheetPath"), evidence.get("anglesPath")
            return vfx_materials.plan(
                store, prompt, kind, category, revision, graph,
                study_png=Path(study).read_bytes() if study else None,
                views_png=Path(views).read_bytes() if views else None,
            )
        result = planner.plan_vfx(prompt, kind, category, graph,
                                  mode=mode, store=store, revision=revision)
    except planner.PlannerError as exc:
        raise _plan_problem(exc) from exc
    return {key: result.get(key) for key in ("name", "kind", "color", "category", "graph", "checks", "notices",
                                              "planner", "model", "intent", "skill")}


def design(state: dict[str, Any]) -> dict[str, Any]:
    ctx = _ctx()
    note = (state.get("revision") or "").strip()
    supplied = state.get("graph")
    if supplied and not note:
        color = str(state.get("color") or "").strip()
        if not color:
            raise Problem(422, tr("缺少特效颜色 color"), code="VFX_BAD_INPUT")
        return {"graph": valid_graph(supplied), "color": color,
                "plan": {"planner": "given", "notices": [], "checks": []}, "revision": ""}
    ctx.check_cancelled()
    prompt = state["prompt"]
    constraints = state.get("briefFields", {} if supplied else state)
    key = f"plan:{_digest(prompt, note, supplied, constraints.get('kind'), constraints.get('category'), state.get('mode'))}:{state.get('planRound') or 0}"
    # Planning with the local CLI has no media side effects. A killed process
    # may leave this one text-only checkpoint open. Its recovery must never clear
    # or repeat an image/video submission or a paid API call.
    pending = ctx.records.once_get(ctx.run_id, key)
    if pending and pending["state"] == "started":
        from ... import agent_cli, vfx_model
        if state.get("mode") == "local" or (
            state.get("mediaChannel") in {"codex_image","google_flow","image_channel"}
            and not vfx_model.active(ctx.store) and agent_cli.resolve_cli(ctx.store)[0] == "codex"
        ):
            ctx.records.once_clear(ctx.run_id,key)
            ctx.log(tr("上次规划中断，正在重新计算图层参数"))
    result = _attempt(ctx, key, lambda: _plan(ctx.store, prompt, state, supplied))
    graph = valid_graph(result["graph"])
    ctx.log(tr("方案来自 {planner}", planner=str(result.get("planner") or "local")))
    for notice in (result.get("notices") or [])[:2]:
        ctx.log(str(notice)[:200])
    return {
        "graph": graph, "kind": result["kind"], "color": constraints.get("color") or result["color"],
        "category": result.get("category"), "name": constraints.get("name") or result["name"], "revision": "",
        "intent": result.get("intent") or {}, "blocking": {}, "layoutBase": {}, "timingEdits": {},
        "plan": {"planner": result.get("planner"), "notices": result.get("notices") or [],
                 "skill": result.get("skill"), "materials": result.get("materials"),
                 "checks": result.get("checks") or [], "model": result.get("model")},
    }


def _layer_items(graph: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": layer["id"], "label": layer["name"], "status": "pending", "meta": {"shape": layer["shape"]}}
            for layer in _visible(graph)]


def review_design(state: dict[str, Any]) -> InterruptRequest:
    graph = state["graph"]
    plan = state.get("plan") or {}
    return {
        "kind": "form_confirm", "title": tr("特效方案"),
        "summary": tr("{name}：{n} 层，{frames} 帧", name=state.get("name") or "", n=len(_visible(graph)),
                      frames=graph["design"]["frames"]),
        "items": _layer_items(graph), "assetId": None,
        "options": [{"action": "approve", "label": tr("就这样做"), "style": "primary"},
                    {"action": "revise", "label": tr("按意见重新设计"), "style": "secondary", "requiresNote": True},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"notices": plan.get("notices") or [], "planner": plan.get("planner"), "kind": state.get("kind"),
                 "color": state.get("color"), "graph": _light(graph),
                 "intent": state.get("intent"), "skill": plan.get("skill")},
    }


def judge_design(state: dict[str, Any]) -> ResumeDecision:
    return {"action": "approve"}


def apply_design(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    done = int(state.get("planRound") or 0)
    note = (decision.get("note") or "").strip()
    if decision.get("action") != "revise":
        return {"history": [{"node": "design", "decision": "approve"}]}
    if not note:
        raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    if done >= _max_rework():
        _ctx().doubt({"componentId": "", "what": tr("方案已经改到返工上限，保留当前版本"), "tried": done,
                      "nodeId": "design"})
        return {"history": [{"node": "design", "decision": "approve"}]}
    return {"revision": note, "planRound": done + 1, "history": [{"node": "design", "decision": "revise"}]}


def route_design(state: dict[str, Any]) -> str | None:
    last = _last(state, "design")
    return "design" if last.get("decision") == "revise" else None


def _last(state: dict[str, Any], node: str) -> dict[str, Any]:
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == node and "decision" in entry:
            return entry
    return {}


# ---------------------------------------------------------------------------
# textures
# ---------------------------------------------------------------------------


def _texture_targets(state: dict[str, Any], graph: dict[str, Any]) -> list[str]:
    """Only an explicit layer selection can replace an authored layer's material."""
    requested = state.get("textureLayers") or []
    return [layer["id"] for layer in _visible(graph)
            if layer["id"] in requested and not layer.get("locked")
            and not {"texture", "volume", "solid", "art", "atmosphere", "medium"}.intersection(layer)]


def textures(state: dict[str, Any]) -> dict[str, Any]:
    ctx = _ctx()
    graph = copy.deepcopy(state["graph"])
    previous = state.get("textures") or {}
    if state.get("textureLayers") is None:
        redraw = state.get("atlasRedraw") or {}
        if redraw and "materialAtlas" in graph:
            from . import atlas
            art, source = atlas.prepare_slots(ctx, state, redraw)
            if "ground" in redraw:
                atlas.fit_roots(graph, art)
            graph["materialAtlas"] = art
            plan = copy.deepcopy(state.get("plan") or {})
            if isinstance(plan.get("materials"), dict):
                plan["materials"] = {**plan["materials"], **{k: v.strip() for k, v in redraw.items()}}
            return {
                "graph": valid_graph(graph),
                "plan": plan,
                "textures": {"atlas": source},
                "atlasRedraw": {},
                "invalidatedSlots": sorted(redraw),
                "preview": {},
                "inspection": {},
                "frozen": {},
                "passed": False,
                "baked": {},
                "native": [],
            }
        if "materialAtlas" in graph or state.get("mediaChannel") == "local":
            return {"graph": graph, "textures": previous}
        if state.get("mediaChannel") in ("codex_image","google_flow","image_channel") and state.get("plan",{}).get("planner")!="given" and any(l.get("medium") for l in graph["layers"]):
            from . import atlas
            art, source = atlas.prepare(ctx,state)
            atlas.fit_roots(graph, art)
            graph["materialAtlas"] = art
            return {"graph": valid_graph(graph), "textures":{"atlas":source}, "atlasRedraw": {}, "invalidatedSlots": []}
    made = {layer["id"]: previous[layer["id"]] for layer in graph["layers"]
            if layer["id"] in previous and (layer.get("texture") or {}).get("textureId")
            == previous[layer["id"]]["textureId"]}
    prompt = state["prompt"]
    targets = _texture_targets(state, graph)
    for layer in graph["layers"]:
        if layer["id"] not in targets:
            continue
        ctx.check_cancelled()
        refs = tuple(Path(p) for p in state.get("references") or [])
        channel = state.get("mediaChannel", "default")
        key = f"texture:{layer['id']}:{_digest(prompt, state.get('kind'), state.get('color'), refs, channel)}"

        def make(layer=layer, task=key):
            return vfx_textures.generate_vfx_texture(
                ctx.store, prompt=prompt, kind=state.get("kind"), color=state["color"],
                layer_id=layer["id"], size=TEXTURE_SIZE, media_task=task,
                reference_paths=refs, channel=channel)

        # Flow owns a durable receipt. An outer once() would strand a paid download
        # in the 'started' state after a power failure and hide the receipt.
        if channel == "google_flow":
            texture = make()
        elif channel == "image_channel":
            texture = media.once(ctx, key, make)
        else:
            texture = _attempt(ctx, key, make)
        ctx.log(tr("{layer} 贴图来源：{source}", layer=layer["name"], source=texture.get("source","")))
        layer["texture"] = {field: texture[field] for field in vfx_textures.LAYER_TEXTURE_FIELDS}
        made[layer["id"]] = {key: texture[key] for key in ("textureId", "path", "label", "source", "media") if key in texture}
    return {"graph": valid_graph(graph), "textures": made}


def review_textures(state: dict[str, Any]) -> InterruptRequest | None:
    textures_ = state.get("textures") or {}
    if not textures_:
        return None
    atlas_info = textures_.get("atlas")
    if isinstance(atlas_info, dict) and isinstance(atlas_info.get("slots"), dict) and atlas_info["slots"]:
        from ...vfx_direction import SLOTS
        from . import atlas

        labels = atlas.slot_labels()
        graph = state.get("graph") or {}
        consumers = atlas.slot_consumers(graph) if graph else {s: [] for s in SLOTS}
        locked_ids = {l["id"] for l in graph.get("layers") or [] if l.get("visible") and l.get("locked")}
        items = []
        for slot in SLOTS:
            slot_info = atlas_info["slots"].get(slot)
            if not slot_info:
                continue
            items.append(
                {
                    "id": slot,
                    "label": labels[slot],
                    "imagePath": slot_info["path"],
                    "status": "pending",
                    "meta": {
                        "slot": slot,
                        "description": slot_info.get("description", ""),
                        "coverage": slot_info.get("coverage"),
                        "locked": bool(locked_ids.intersection(consumers.get(slot, []))),
                        "consumers": consumers.get(slot, []),
                    },
                }
            )
        return {
            "kind": "gallery_review",
            "title": tr("材质槽位贴图"),
            "summary": tr("共 {n} 个独立材质槽位，可单独重绘任意未锁定槽位", n=len(items)),
            "items": items,
            "assetId": None,
            "options": [
                {"action": "approve", "label": tr("使用这些贴图"), "style": "primary"},
                {"action": "revise", "label": tr("重绘未通过的槽位"), "style": "secondary"},
                {"action": "abort", "label": tr("放弃"), "style": "danger"},
            ],
            "data": {"atlas": True},
        }
    items = [{"id": layer_id, "label": info["label"], "imagePath": info["path"], "status": "pending"}
             for layer_id, info in textures_.items()]
    return {
        "kind": "gallery_review", "title": tr("图层贴图"), "summary": tr("生成了 {n} 张图层贴图", n=len(items)),
        "items": items, "assetId": None,
        "options": [{"action": "approve", "label": tr("使用这些贴图"), "style": "primary"},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {},
    }


def _validate_slot_edits(graph: dict[str, Any], raw_slots: Any, *, error_code: str = "WORKFLOW_BAD_TUNING") -> dict[str, str]:
    from ...vfx_direction import SLOTS
    from . import atlas

    if not isinstance(raw_slots, dict) or not raw_slots:
        raise Problem(422, tr("请指定需要重绘的材质槽位和描述"), code=error_code)
    if "materialAtlas" not in graph:
        raise Problem(422, tr("空间图层缺少材质，请恢复贴图步骤"), code="VFX_MATERIAL_MISSING")
    cleaned: dict[str, str] = {}
    for slot, desc in raw_slots.items():
        if slot not in SLOTS or not isinstance(desc, str) or not desc.strip() or len(desc.strip()) > 440:
            raise Problem(422, tr("材质槽位或描述无效"), code=error_code)
        cleaned[slot] = desc.strip()
    atlas.check_slot_locks(graph, cleaned.keys())
    return cleaned


def apply_textures(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {"atlasRedraw": {}, "history": [{"node": "textures", "decision": "approve"}]}
    raw_slots: dict[str, str] = {}
    item_decisions = decision.get("itemDecisions")
    if isinstance(item_decisions, list):
        for entry in item_decisions:
            if isinstance(entry, dict) and entry.get("accept") is False:
                slot = entry.get("id")
                note = (entry.get("note") or "").strip()
                if not note:
                    raise Problem(422, tr("请为重绘的材质槽位填写修改说明"), code="WORKFLOW_NOTE_REQUIRED")
                raw_slots[str(slot)] = note
    elif isinstance(item_decisions, dict):
        for slot, entry in item_decisions.items():
            if isinstance(entry, dict) and entry.get("accept") is False:
                note = (entry.get("note") or "").strip()
                if not note:
                    raise Problem(422, tr("请为重绘的材质槽位填写修改说明"), code="WORKFLOW_NOTE_REQUIRED")
                raw_slots[str(slot)] = note
    form_slots = (decision.get("formValues") or {}).get("atlasSlots")
    if isinstance(form_slots, dict):
        for slot, desc in form_slots.items():
            raw_slots[str(slot)] = desc
    redraw = _validate_slot_edits(state["graph"], raw_slots, error_code="WORKFLOW_BAD_INPUT")
    return {
        "atlasRedraw": redraw,
        "history": [{"node": "textures", "decision": "revise", "slots": sorted(redraw)}],
    }


def route_textures(state: dict[str, Any]) -> str | None:
    return "textures" if _last(state, "textures").get("decision") == "revise" else None


# ---------------------------------------------------------------------------
# preview
# ---------------------------------------------------------------------------


def _version(state: dict[str, Any]) -> str:
    from .render import signature

    return hashlib.sha256(json.dumps(
        [state["graph"], state["color"], state["prompt"], signature()], sort_keys=True,
        separators=(",",":"), ensure_ascii=False).encode()).hexdigest()


def preview(state: dict[str, Any]) -> dict[str, Any]:
    ctx = _ctx()
    graph = state["graph"]
    ctx.check_cancelled()
    version = _version(state)
    try:
        evidence = sheet.capture(ctx, graph, state["color"])
    except Problem as exc:
        # Recover a transient GPU failure without re-running the planner or media.
        if exc.code != "VFX_RENDER" or not any(
            token in str(exc) for token in ("CONTEXT_LOST", " GL_", "Target crashed", "RENDER_TIMEOUT", "Error creating WebGL context")
        ):
            raise
        ctx.check_cancelled()
        ctx.log(tr("显卡预览已中断，正在重建视口并重新采样"))
        evidence = sheet.capture(ctx, graph, state["color"], software=True)
    evidence["version"] = version
    stats = evidence["technical"]
    ctx.log(tr("视口采样 {frames} 帧 · 技术检查 {score}/30 · 峰值 {calls} 次绘制",
               frames=len(evidence["frames"]), score=stats["points"], calls=stats["calls"]))
    return {"preview": evidence, "inspection": {}, "frozen": {}, "passed": False, "baked": {}, "native": []}


def _metrics(evidence: dict[str, Any]) -> tuple[int, bool]:
    tech = evidence.get("technical") or {}
    axes = tech.get("axes") or {}
    if (not isinstance(axes, dict) or set(axes) != set(sheet.TECHNICAL_AXES)
            or any(type(v) is not int or v not in (0, 3, 5) for v in axes.values())
            or sum(axes.values()) != tech.get("points")):
        raise _bad_input(tr("技术检查未完成"))
    return sum(axes.values()), bool(tech.get("blocked") or min(axes.values()) == 0)


def inspect(state: dict[str, Any]) -> dict[str, Any]:
    evidence = state["preview"]
    if evidence.get("render") != "studio-webgl" or evidence.get("version") != _version(state):
        raise _bad_input(tr("特效已经修改，请重新渲染预览"))
    points, blocked = _metrics(evidence)
    if blocked:
        _ctx().log(tr("技术检查未通过，保留当前预览并返回修订"))
    return {"inspection": {"version": evidence["version"], "technical": points, "blocked": blocked}}


def evaluation_inspect(state: dict[str, Any]) -> dict[str, Any] | None:
    preview = state.get("preview") or {}
    check = state.get("inspection") or {}
    if not check or check.get("version") != preview.get("version"):
        return None
    stats = preview["technical"]
    facts = {
        "coverage": tr("峰值可见面积 {area}%", area=round(stats.get("peakArea", 0) * 100, 1)),
        "framing": tr("触及边界最多 {n} 个像素", n=stats.get("maxBorder", 0)),
        "motion": tr("有效帧 {n} · 相邻画面变化 {m} 次", n=stats.get("activeFrames", 0),
                     m=stats.get("movingPairs", 0)),
        "contrast": tr("高光饱和占比最高 {value}%", value=round(100 * stats.get("hotFraction", 0), 1)),
        "lifecycle": tr("尾帧残留或循环接缝比值 {value}", value=stats.get("residual", 0)),
        "budget": tr("峰值绘制 {n} 次 · 三角面 {m}", n=stats.get("calls", 0), m=stats.get("triangles", 0)),
    }
    return {"round": 1 + int(state.get("reviewRound") or 0),
            "axes": [{"name": label, "score": stats["axes"][key], "max": 5, "evidence": facts[key]}
                     for key, label in sheet.TECHNICAL_AXES.items()],
            "pictures": {key: preview.get(key) for key in ("heroPath", "motionPath", "sheetPath", "anglesPath")},
            "technical": check["technical"], "passed": not check["blocked"],
            "revision": " ".join(stats.get("issues") or [])}


def confirm(state: dict[str, Any]) -> dict[str, Any]:
    return {}


def _issues(state: dict[str, Any]) -> list[dict[str, Any]]:
    errors = (state.get("preview") or {}).get("technical", {}).get("issues", [])
    return [{"what": text, "from": "inspect"} for text in errors]


def accepted(state: dict[str, Any]) -> bool:
    """Local checks are valid only for the graph and renderer actually captured."""
    evidence = state.get("preview") or {}
    check = state.get("inspection") or {}
    if not check or check.get("blocked") is not False or evidence.get("render") != "studio-webgl":
        return False
    try:
        points, blocked = _metrics(evidence)
        return (not blocked and check.get("technical") == points
                and check.get("version") == evidence["version"] == _version(state))
    except (Problem, KeyError, TypeError, ValueError):
        return False


def review_confirm(state: dict[str, Any]) -> InterruptRequest:
    graph = state["graph"]
    preview_ = state.get("preview") or {}
    issues = _issues(state)
    flagged = {row["layerId"] for row in issues if row.get("layerId")}
    # Reuse the captured evidence. Switching views or comparing the previous
    # version is a local read; it never requests another render.
    views = [
        ("motion", tr("动态预览"), preview_.get("motionPath")),
        ("before", tr("修改前"), state.get("previousMotionPath")),
        ("stage", tr("游戏视角"), preview_.get("heroPath")),
        ("angles", tr("多视角"), preview_.get("anglesPath")),
        ("contact-sheet", tr("关键帧"), preview_.get("sheetPath")),
    ]
    items = [{"id": key, "label": label, "imagePath": path, "status": "pending"}
             for key, label, path in views if path]
    for layer in _visible(graph):
        items.append({"id": layer["id"], "label": layer["name"], "status": "warning" if layer["id"] in flagged
                      else "pending", **tuning.describe(layer, graph["design"])})
    points = (state.get("inspection") or {}).get("technical", "—")
    summary = f"{tr('技术检查')} {points}/30"
    can_bake = accepted(state)
    approve = [{"action": "approve", "label": tr("效果满意，烘焙"), "style": "primary"}] if can_bake else []
    first = state.get("batchFirst", 0)
    hold = not can_bake or bool(state.get("manualEdit")) or bool(first)
    if first:
        summary += " · " + tr("首件确认后才会逐件制作余下 {n} 件", n=first - 1)
        if can_bake:
            approve[0]["label"] = tr("烘焙首件并继续批量制作")
    if hold:
        approve.append({"action": "retain", "label": tr("保留草稿，结束本次制作"), "style": "secondary"})
    return {
        "kind": "viewport_review", "personOnly": hold, "title": tr("效果确认"), "summary": summary, "items": items, "assetId": None,
        "options": [*approve,
                    {"action": "revise", "label": tr("按意见或调整的参数重做"), "style": "secondary"},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"issues": issues,
                 "previewPath": preview_.get("sheetPath"), "previewAssetId": None, "frames": preview_.get("frames"),
                 "graph": _light(graph), "color": state.get("color"), "reviewRound": state.get("reviewRound") or 0,
                 **({"atlasSlots": tuning.slot_status(graph)} if "materialAtlas" in graph else {})},
    }


def judge_confirm(state: dict[str, Any]) -> ResumeDecision:
    # Only a person may request another iteration. A failed check is never a new design brief.
    return {"action": "approve" if accepted(state) else "retain"}


def _tune(graph: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Apply a person's parameter changes (`{"layers": {id: {param: value}}, "color": "#rrggbb"}`)."""
    return valid_graph(tuning.apply(graph, values))


def _tuning_color(state: dict[str, Any], values: dict[str, Any]) -> str:
    if values.get("color") is None:
        return state["color"]
    try:
        return planner.validate_hex_color(values["color"])
    except planner.PlannerValidationError as exc:
        raise Problem(422, exc.user_message, code="WORKFLOW_BAD_TUNING") from exc


def _unmet(state: dict[str, Any], tried: int) -> None:
    ctx = _ctx()
    for issue in _issues(state) or [{"what": tr("特效没有达到质量门槛"), "layerId": ""}]:
        ctx.doubt({"componentId": issue.get("layerId") or "", "what": issue["what"], "tried": tried,
                   "nodeId": "confirm"})


def apply_confirm(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    done = int(state.get("reviewRound") or 0)
    if decision.get("action") == "retain":
        if not accepted(state):
            _unmet(state, done)
        return {"passed": False, "draft": True, "history": [{"node": "confirm", "decision": "retain"}]}
    if decision.get("action") == "revise":
        # Local edits re-enter composition and never buy art or call a model.
        # Only a written redesign spends one of the workflow's rework rounds.
        redesigns = sum(bool(h.get("redesign")) for h in state.get("history", []) if h.get("node") == "confirm")
        if not (decision.get("note") or "").strip() or redesigns < _max_rework():
            return _rework(state, decision, done)
        _unmet(state, done)
        return {"passed": False, "draft": True, "history": [{"node": "confirm", "decision": "retain"}]}
    if decision.get("action") == "approve" and accepted(state):
        return {"passed": True, "draft": False, "history": [{"node": "confirm", "decision": "approve"}]}
    _unmet(state, done)
    return {"passed": False, "history": [{"node": "confirm", "decision": "retain"}], "draft": True}


def _rework(state: dict[str, Any], decision: ResumeDecision, done: int) -> dict[str, Any]:
    note = (decision.get("note") or "").strip()
    values = decision.get("formValues") or {}
    atlas_slots = values.get("atlasSlots")
    if not note and not values.get("layers") and values.get("color") is None and atlas_slots is None:
        raise Problem(422, tr("请写下修改意见，或调整参数"), code="WORKFLOW_NOTE_REQUIRED")
    # Re-enter local validation first. A changed graph needs fresh measurements.
    update: dict[str, Any] = {"reviewRound": done + 1, "revision": note, "manualEdit": True,
                              "previousMotionPath": (state.get("preview") or {}).get("motionPath") or "",
                              "inspection": {}, "passed": False, "frozen": {}}
    if values.get("layers"):
        update["graph"] = _tune(state["graph"], values)
    target_graph = update.get("graph", state["graph"])
    if atlas_slots is not None:
        redraw = _validate_slot_edits(target_graph, atlas_slots, error_code="WORKFLOW_BAD_TUNING")
        update["atlasRedraw"] = redraw
    else:
        update["atlasRedraw"] = {}
        update["invalidatedSlots"] = []
    update["color"] = _tuning_color(state, values)
    update["history"] = [{"node": "confirm", "decision": "revise", "redesign": bool(note),
                          "redrawSlots": bool(atlas_slots is not None and not note)}]
    return update


def route_confirm(state: dict[str, Any]) -> str | None:
    last = _last(state, "confirm")
    if last.get("decision") != "revise":
        return None if state.get("passed") and accepted(state) else "__end__"
    if last.get("redesign"):
        return "design"
    if last.get("redrawSlots"):
        return "textures"
    return "combine"


# ---------------------------------------------------------------------------
# bake and export
# ---------------------------------------------------------------------------


def _item(state: dict[str, Any]) -> dict[str, Any]:
    item = {"kind": state["kind"], "name": state["name"], "color": state["color"], "graph": state["graph"]}
    if state.get("category"):
        item["category"] = state["category"]
    return item


def _clean_item(item: dict[str, Any]) -> dict[str, Any]:
    from ...production import _validate_vfx_bake_items

    try:
        return _validate_vfx_bake_items([item])[0]
    except HTTPException as exc:
        raise _bad_input(str(exc.detail)) from exc


def _bake_once(ctx: Any, state: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    from ... import commercial, vfx_export
    from ...planner import sanitize_name
    from ...production import _import_asset

    name = sanitize_name(state["name"], "vfx_baked", max_len=60)
    target = ctx.new_dir() / f"{sanitize_name(name, 'vfx', max_len=40)}.glb"
    licence = commercial.licence_info(ctx.store)
    vfx_export.compile_vfx([item], target, licence=licence["licence"], licence_until=licence["licenceUntil"])
    if not target.is_file() or target.stat().st_size == 0:
        raise Problem(500, tr("特效烘焙未生成有效的输出文件"), code="WORKFLOW_VFX_BAKE")
    operation = {"kind": "vfx_bake", "name": name, "itemCount": 1, "items": [item]}
    record = _import_asset(ctx.store, target, source="vfx", parent_id=None, operation=operation, name=name)
    return {"assetId": record["id"], "glbPath": str(target), "name": name}


def _require_approval(state: dict[str, Any]) -> None:
    if not state.get("passed") or not accepted(state):
        raise _bad_input(tr("当前版本尚未完成所需检查"))


def freeze(state: dict[str, Any]) -> dict[str, Any]:
    _require_approval(state)
    _ctx().log(tr("已锁定当前画面和图层版本"))
    return {"frozen": {"version": state["preview"]["version"]}}


def _require_frozen(state: dict[str, Any]) -> None:
    _require_approval(state)
    if (state.get("frozen") or {}).get("version") != state["preview"]["version"]:
        raise _bad_input(tr("当前版本尚未锁定，请重新确认"))


def bake(state: dict[str, Any]) -> dict[str, Any]:
    _require_frozen(state)
    ctx = _ctx()
    item = _clean_item(_item(state))
    baked = _attempt(ctx, f"bake:{_digest(item)}", lambda: _bake_once(ctx, state, item))
    return {"baked": baked}


def _package(ctx: Any, raw: dict[str, Any], item: dict[str, Any], target: str) -> Path:
    from ... import paid_export

    auth = paid_export.authorize_export(ctx.store, target=f"vfx_{target}", vfx_items=[raw, item])
    content = vfx_native.package(
        item, target, licence=auth.licence, licence_until=auth.licence_until, account_code=auth.account_code,
        perpetual_after_months=0 if auth.contains_paid else auth.perpetual_after_months,
    )
    content = auth.apply_export_bytes(content, family="vfx")
    out = ctx.new_dir() / f"AssetStudio-{target}.zip"
    out.write_bytes(content)
    return out


def route_bake(state: dict[str, Any]) -> str | None:
    # An empty request has no engine package. End on the baked asset so the
    # last completed node and its delivery tray both show the actual output.
    return None if state.get("engines") else "__end__"


def export(state: dict[str, Any]) -> dict[str, Any]:
    _require_frozen(state)
    ctx = _ctx()
    raw = _item(state)
    item = _clean_item(raw)
    packages = []
    for target in state.get("engines") or []:
        ctx.check_cancelled()
        path = _attempt(ctx, f"native:{target}:{_digest(item)}", lambda target=target: str(_package(ctx, raw, item,
                                                                                                    target)))
        packages.append({"target": target, "path": path})
    return {"native": packages}
