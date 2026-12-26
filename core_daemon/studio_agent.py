"""Built-in Studio AI Agent Orchestrator.

Supports:
- OpenAI (/v1/responses)
- OpenAI-compatible (/chat/completions: DeepSeek, Qwen, OpenRouter, SiliconFlow)
- Anthropic Claude (/v1/messages)
- Google Gemini (generateContent)
- Local Ollama / LM Studio
- Local Agent CLI over MCP
"""
from __future__ import annotations

import contextlib
import io
import json
import threading
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from . import agent_files, ai, live_turns, motion_edit, motion_library, projects, scenes
from .const import const
from .i18n import current_locale, tr, use_locale
from .presets import library
from .references import clean_image, seen
from .sound_design import library as sound_library
from .store import Problem, Store


STUDIO_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "list_catalog",
        "description": "查询当前本地资产库中的 3D 模型/动作、音效库里的声音，以及模型预设与动作预设（账号云端目录，需要登录）。",
        "parameters": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["all", "models", "motions", "store", "sounds"],
                    "description": "要查询的范围",
                },
                "search": {"type": "string", "description": "可选：只列出名称、来源、类别或标签里有这些字的本地资产"},
            },
            "required": ["scope"],
        },
    },
    {
        "name": "add_vfx",
        "description": "向当前 3D 场景添加一个云端特效预设（按预设 ID），并可同时设置位置、缩放、颜色、强度与起始帧。账号当前用不了该预设时，结果里会带预设仓库的错误码（需登录、需要联网、需要商业授权等），不会用别的特效代替。",
        "parameters": {
            "type": "object",
            "properties": {
                "assetId": {"type": "string", "description": "用户指定的云端特效预设 ID，以资产目录为准"},
                "x": {"type": "number", "description": "X 坐标（米）"},
                "y": {"type": "number", "description": "Y 坐标（米）"},
                "z": {"type": "number", "description": "Z 坐标（米）"},
                "scale": {"type": "number", "description": "缩放倍数，默认 1.0"},
                "intensity": {"type": "number", "description": "发光与粒子强度，默认 1.0"},
                "color": {"type": "string", "description": "可选覆盖颜色，HEX 如 #38bdf8"},
                "startFrame": {"type": "integer", "description": "触发起始帧，从 0 数起"},
                "name": {"type": "string", "description": "可选自定义实例名"},
            },
            "required": ["assetId"],
        },
    },
    {
        "name": "update_vfx_item",
        "description": "修改场景中已有特效实例的属性（名称、颜色、位置、旋转、缩放、强度、起始帧、显隐）。若不传 id，默认修改当前选中特效。",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "特效实例 id；省略则修改当前选中项"},
                "name": {"type": "string"},
                "color": {"type": "string", "description": "HEX 颜色如 #ff5a1f"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
                "rotation": {"type": "number"},
                "scale": {"type": "number"},
                "intensity": {"type": "number"},
                "startFrame": {"type": "integer"},
                "visible": {"type": "boolean"},
            },
        },
    },
    {
        "name": "set_vfx_layer",
        "description": "修改场景中一个特效的某个图层的一项设置。图层和它现有的设置见工作区上下文的 selectedEffect；值按该项现有的写法给出。改完的设计会先检查，不合格就不生效并返回原因。",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "特效实例 id；省略则修改当前选中项"},
                "layerId": {"type": "string", "description": "图层 id"},
                "field": {"type": "string", "description": "图层里的设置，嵌套的用点隔开，如 opacity、motion.speed"},
                "value": {"type": "string", "description": "新的值，JSON 文本，如 0.5、[0, 1, 0]、\"add\""},
            },
            "required": ["layerId", "field", "value"],
        },
    },
    {
        "name": "remove_vfx_item",
        "description": "删除场景中指定的特效实例。",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    },
    {
        "name": "start_model_task",
        "description": "发起一个基于四视图的 agent 3D 建模任务（等同于点击底部「生成」按钮），由本机已登录的 agent 命令行接管建模、评分迭代与交付。",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "模型描述或补充说明"},
                "refImagePath": {"type": "string", "description": "四视图参考图本地路径（可选）"},
                "imageBase64": {"type": "string", "description": "四视图参考图 base64/dataURL（可选）"},
                "name": {"type": "string", "description": "可选任务与资产名称"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "add_scene_actor",
        "description": "将本地资产库中已有的 3D 模型/角色放到当前 3D 场景中。",
        "parameters": {
            "type": "object",
            "properties": {
                "assetId": {"type": "string"},
                "name": {"type": "string"},
                "role": {"type": "string", "enum": ["character", "prop", "environment"]},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
                "scale": {"type": "number"},
                "rotation": {"type": "number"},
                "startFrame": {"type": "integer"},
            },
            "required": ["assetId", "role"],
        },
    },
    {
        "name": "update_scene_actor",
        "description": "修改场景中已有 3D 模型/角色的位置、旋转、缩放、可见性或动画起始帧与倍速。",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
                "scale": {"type": "number"},
                "rotation": {"type": "number"},
                "visible": {"type": "boolean"},
                "startFrame": {"type": "integer"},
                "speed": {"type": "number"},
            },
            "required": ["id"],
        },
    },
    {
        "name": "generate_motion_preset",
        "description": "把账号云端目录中的一个 30FPS 动作预设导入资产库（需要登录）；如指定 targetModelId，会自动重定向到该绑定角色生成可直接播放的角色动画。",
        "parameters": {
            "type": "object",
            "properties": {
                "presetId": {"type": "string", "description": "内置动作 ID，例如 walk_cycle, sword_3hit_combo, dodge_roll_forward 等，以 list_catalog 为准"},
                "targetModelId": {"type": "string", "description": "可选：目标绑定角色资产 ID"},
            },
            "required": ["presetId"],
        },
    },
    {
        "name": "stylize_motion",
        "description": "对指定动作资产做物理/风格化调节（倍速、幅度、手臂张开度、前倾姿态、原地/根运动切换）。",
        "parameters": {
            "type": "object",
            "properties": {
                "motionId": {"type": "string"},
                "speed": {"type": "number", "description": "速度倍率 0.25-3.0"},
                "amplitude": {"type": "number", "description": "动作幅度 0.3-2.0"},
                "armSpace": {"type": "number", "description": "手臂张开度 -0.3 到 0.6"},
                "posture": {"type": "number", "description": "躯干前倾/后仰 -25 到 25 度"},
            },
            "required": ["motionId"],
        },
    },
    {
        "name": "add_sound",
        "description": "把音效库里已有的一个声音放到当前场景的时间轴上。库里没有合适的，用 start_sound_task 做一个新的。",
        "parameters": {
            "type": "object",
            "properties": {
                "audioId": {"type": "string", "description": "声音 ID，以 list_catalog 的 sounds 为准"},
                "startFrame": {"type": "integer", "description": "从哪一帧开始；省略则放在当前帧"},
                "volume": {"type": "number", "description": "音量 0-1.5，1 为原来的响度"},
            },
            "required": ["audioId"],
        },
    },
    {
        "name": "start_sound_task",
        "description": "发起一个声音设计任务（等同于音效工坊的输入框）：按文字设计一段新声音，做出几条供用户挑选入库。",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "要什么声音"},
                "attachments": {"type": "array", "items": {"type": "string"},
                                "description": "这个声音要配合的图片或视频的路径，来自用户的附件；做声音的模型看不到这段对话，只看得到这里给的。与附件无关时给 []"},
                "name": {"type": "string", "description": "可选：入库的名称"},
            },
            "required": ["prompt", "attachments"],
        },
    },
    {
        "name": "scene_control",
        "description": "控制时间轴跳转帧、切换工作区标签页（scene/model/motion）、重命名场景或新建空白场景。",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["seek", "switch_tab", "rename_scene", "new_scene"]},
                "frame": {"type": "integer"},
                "tab": {"type": "string", "enum": ["scene", "model", "motion"]},
                "name": {"type": "string"},
            },
            "required": ["action"],
        },
    },
)


def _system_prompt(store: Store, context: dict[str, Any]) -> str:
    vfx_brief = context.get("vfxCatalogBrief") or []
    vfx_str = ", ".join(f"{x.get('id')}({x.get('name')})" for x in vfx_brief) if isinstance(vfx_brief, list) else ""
    # Presets this account can use right now (the cloud catalogue; logged out none).
    motion_brief = [f"{p['id']}({p['name']})" for p in library.rows("motion") if p["access"] == "granted"]
    model_brief = [f"{m['id']}({m['name']})" for m in library.rows("model") if m["access"] == "granted"]

    return (
        "你是 AssetStudio 内置的全能 3D 游戏资产与演出 AI 助手。\n"
        "你可以直接通过调用工具来修改 3D 场景、添加/精调特效、发起 agent 3D 建模任务（start_model_task）、"
        "编译/重定向/风格化 30FPS 角色动作、放置音效库里的声音（add_sound）、发起声音设计任务（start_sound_task）以及操控时间轴。\n"
        "原则：\n"
        "1. 当用户提出明确修改需求时，直接调用工具执行，不要只给口头教程。\n"
        "2. 涉及多步组合时，可在同一轮连续发出多个工具调用。\n"
        "3. 回复简洁、中文优先，执行完清晰汇报做了哪些改动。\n\n"
        f"当前工作区上下文：\n{json.dumps(context.get('workspaceSummary') or {}, ensure_ascii=False)}\n\n"
        + "".join(line + "\n" for line in projects.agent_lines(store)) +
        f"可用内置特效 ID ({len(vfx_brief) if isinstance(vfx_brief, list) else 0})：{vfx_str}\n"
        f"可用内置 3D 模型 ID ({len(model_brief)})：{', '.join(model_brief)}\n"
        f"可用内置动作 ID ({len(motion_brief)})：{', '.join(motion_brief)}\n"
    )


def _exec_tool(
    store: Store,
    name: str,
    args: dict[str, Any],
    context: dict[str, Any],
    workspace_commands: list[dict[str, Any]],
    tool_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = context.get("workspaceSummary") or {}
    selected_item_id = summary.get("selectedItemId")

    try:
        if name == "list_catalog":
            scope = str(args.get("scope") or "all").strip()
            if scope not in ("all", "store", "motions", "models", "sounds"):
                return {"ok": False, "error": f"invalid scope {scope!r}; allowed: all, store, motions, models, sounds"}
            out: dict[str, Any] = {}
            if scope in ("all", "store"):
                found, most = store.list_assets(query=str(args.get("search") or "")), const("told.listed")
                out["storeAssets"] = [{"id": a["id"], "name": a["name"], "category": a.get("category")} for a in found[:most]]
                if len(found) > most:
                    out["storeAssetsNotListed"] = f"{len(found) - most} older ones; find them with `search`"
            if scope in ("all", "motions"):
                out["motionPresets"] = [
                    {"id": m["id"], "name": m["name"], "duration": m["duration"]}
                    for m in library.rows("motion")
                ]
            if scope in ("all", "models"):
                out["modelPresets"] = [
                    {"id": m["id"], "name": m["name"], "category": m["category"]}
                    for m in library.rows("model")
                ]
            if scope in ("all", "sounds"):
                out["sounds"], older = sound_library.described(store)
                if older:
                    out["soundsNotListed"] = f"{older} older ones; the user can name one of them, or see them all in the sound workshop"
            tool_logs.append({"tool": name, "ok": True, "summary": tr("查询资产目录 ({scope})", scope=scope)})
            return out

        if name == "add_vfx":
            from . import vfx_library

            asset_id = str(args.get("assetId") or "").strip()
            if not asset_id:
                return {"ok": False, "error": tr("特效 assetId"), "code": "VFX_INPUT"}
            # A cloud preset comes with its design (the placed effect is the user's own scene data). A preset that was
            # asked for by id and cannot be opened now fails with the preset store's code; nothing else is put in its
            # place.
            try:
                cmd: dict[str, Any] = vfx_library.place_command(
                    asset_id, x=float(args.get("x", 0)), y=float(args.get("y", 0)), z=float(args.get("z", 0)))
            except Problem as exc:
                tool_logs.append({"tool": name, "ok": False, "summary": str(exc)})
                return {"ok": False, "error": str(exc), "code": exc.code, **exc.extra}
            patch: dict[str, Any] = {}
            for k in ("scale", "intensity", "color", "startFrame", "name"):
                if k in args and args[k] is not None:
                    patch[k] = args[k]
            if patch:
                cmd["postPatch"] = patch
            workspace_commands.append(cmd)
            tool_logs.append({"tool": name, "ok": True, "summary": tr("添加特效 {asset_id}", asset_id=asset_id)})
            return {"ok": True, "queued": cmd}

        if name == "update_vfx_item":
            target_id = str(args.get("id") or selected_item_id or "").strip()
            if not target_id:
                return {"ok": False, "error": "缺少目标特效 id，且当前没有选中特效实例。"}
            patch = {k: v for k, v in args.items() if k != "id" and v is not None}
            scenes.refuse_origin(patch)
            cmd = {"type": "item.update", "id": target_id, "patch": patch}
            workspace_commands.append(cmd)
            tool_logs.append({"tool": name, "ok": True, "summary": tr("更新特效 {target_id} 属性", target_id=target_id[:8])})
            return {"ok": True, "queued": cmd}

        if name == "set_vfx_layer":
            target_id = str(args.get("id") or selected_item_id or "").strip()
            if not target_id:
                return {"ok": False, "error": "缺少目标特效 id，且当前没有选中特效实例。"}
            layer_id, field = str(args.get("layerId") or ""), str(args.get("field") or "")
            if not layer_id or not field:
                return {"ok": False, "error": "layerId, field"}
            try:
                value = json.loads(args["value"])
            except (KeyError, TypeError, ValueError):
                return {"ok": False, "error": "value: JSON"}
            cmd = {"type": "vfx.layer.set", "id": target_id, "layerId": layer_id, "field": field, "value": value}
            workspace_commands.append(cmd)
            tool_logs.append({"tool": name, "ok": True, "summary": tr("修改特效图层 {layer} 的 {field}", layer=layer_id, field=field)})
            return {"ok": True, "queued": cmd}

        if name == "remove_vfx_item":
            target_id = str(args.get("id") or selected_item_id or "").strip()
            if not target_id:
                return {"ok": False, "error": "未指定要删除的特效 ID"}
            cmd = {"type": "item.remove", "id": target_id}
            workspace_commands.append(cmd)
            tool_logs.append({"tool": name, "ok": True, "summary": tr("删除特效 {target_id}", target_id=target_id[:8])})
            return {"ok": True, "queued": cmd}

        if name == "start_model_task":
            from . import agent_model_jobs

            prompt_val = str(args.get("prompt") or "").strip()
            ref_path = str(args.get("refImagePath") or "").strip() or None
            img_b64 = str(args.get("imageBase64") or "").strip() or None
            custom_name = str(args.get("name") or "").strip() or None
            try:
                job = agent_model_jobs.start_job(
                    store,
                    image_base64=img_b64,
                    ref_image_path=ref_path,
                    prompt=prompt_val,
                    name=custom_name,
                )
            except Problem as exc:
                tool_logs.append({"tool": name, "ok": False, "summary": str(exc)})
                return {"ok": False, "code": exc.code, "error": str(exc), **exc.extra}
            tool_logs.append({"tool": name, "ok": True, "summary": tr("已启动 agent 建模任务：{name}", name=job['name'])})
            return {"ok": True, "job": {"id": job["id"], "name": job["name"], "stage": job["stage"]}}

        if name == "add_scene_actor":
            role = str(args.get("role") or "").strip()
            if role not in ("character", "prop", "environment"):
                return {"ok": False, "error": "role is required and must be one of: character, prop, environment"}
            actor = {
                "assetId": str(args["assetId"]),
                "name": str(args.get("name") or tr("3D模型")),
                "role": role,
                "x": float(args.get("x", 0)),
                "y": float(args.get("y", 0)),
                "z": float(args.get("z", 0)),
                "scale": float(args.get("scale", 1)),
                "rotation": float(args.get("rotation", 0)),
                "startFrame": int(args.get("startFrame", 0)),
            }
            workspace_commands.append({"type": "actor.add", "actor": actor})
            tool_logs.append({"tool": name, "ok": True, "summary": tr("放置 3D 模型 {name}", name=actor['name'])})
            return {"ok": True, "actor": actor}

        if name == "update_scene_actor":
            aid = str(args["id"])
            patch = {k: v for k, v in args.items() if k != "id" and v is not None}
            workspace_commands.append({"type": "actor.update", "id": aid, "patch": patch})
            tool_logs.append({"tool": name, "ok": True, "summary": tr("更新 3D 模型 {aid}", aid=aid[:8])})
            return {"ok": True}

        if name == "generate_motion_preset":
            preset_id = str(args["presetId"]).strip()
            target_id = str(args.get("targetModelId") or "").strip() or None
            res = motion_library.generate_preset_motion(store, preset_id, target_model_id=target_id)
            asset = res["asset"]
            tool_logs.append({"tool": name, "ok": True, "summary": tr("生成 30FPS IK 动作：{name}", name=asset['name'])})
            return {"ok": True, "asset": {"id": asset["id"], "name": asset["name"]}}

        if name == "stylize_motion":
            motion_id = str(args["motionId"]).strip()
            src_path = store.asset_path(motion_id)
            out_bytes = motion_edit.stylize_motion(
                src_path,
                speed=float(args.get("speed", 1.0)),
                amplitude=float(args.get("amplitude", 1.0)),
                arm_space=float(args.get("armSpace", 0.0)),
                posture=float(args.get("posture", 0.0)),
            )
            import tempfile
            from pathlib import Path

            meta = store.asset(motion_id)
            with tempfile.TemporaryDirectory(prefix="as_agent_style_", dir=store.stage) as tmp_str:
                p = Path(tmp_str) / tr("{stem}_AI风格化.glb", stem=Path(meta['name']).stem)
                p.write_bytes(out_bytes)
                archived = store.import_path(
                    p,
                    source="motion",
                    parent_id=motion_id,
                    operation={"kind": "agent_stylize", "args": args},
                    name=p.name,
                    category=meta.get("category") or "motion_clip",
                    tags=["AI精调"],
                )
            tool_logs.append({"tool": name, "ok": True, "summary": tr("风格化动作：{name}", name=archived['name'])})
            return {"ok": True, "asset": {"id": archived["id"], "name": archived["name"]}}

        if name == "add_sound":
            entry = sound_library.get(store, str(args.get("audioId") or ""))
            workspace_commands.append({"type": "audio.add", "audio": {
                **{key: entry[key] for key in ("name", "url", "durationSec", "category", "waveform")}, "audioId": entry["id"],
                "startFrame": int(args.get("startFrame", summary.get("frame", 0))), "volume": float(args.get("volume", 1)), "muted": False}})
            tool_logs.append({"tool": name, "ok": True, "summary": tr("放置声音：{name}", name=entry["name"])})
            return {"ok": True, "audio": {"id": entry["id"], "name": entry["name"]}}

        if name == "start_sound_task":
            from . import production
            from .workflow import api as workflow_api

            wanted = str(args.get("prompt") or "").strip()
            named = {"name": args["name"]} if args.get("name") else {}
            files = [agent_files.confine(store, path, "attachments", assets=True) for path in args.get("attachments") or ()]
            given = {"attachments": [production.stage_attachment(store, file) for file in files]} if files else {}
            started = workflow_api.services(store).runtime.start("sfx.make", {"prompt": wanted, **given, **named}, title=wanted[:40] or None)
            tool_logs.append({"tool": name, "ok": True, "summary": tr("已启动声音设计任务：{name}", name=args.get("name") or wanted[:40])})
            return {"ok": True, "runId": started["run_id"]}

        if name == "scene_control":
            act = str(args.get("action") or "").strip()
            if act == "seek":
                raw_frame = args.get("frame")
                if raw_frame is None or isinstance(raw_frame, bool) or not isinstance(raw_frame, int):
                    return {"ok": False, "error": "frame (integer) is required for scene_control seek"}
                f = raw_frame
                workspace_commands.append({"type": "timeline.seek", "frame": f})
                tool_logs.append({"tool": name, "ok": True, "summary": tr("跳转到第 {f} 帧", f=f)})
            elif act == "switch_tab":
                tab = str(args.get("tab") or "").strip()
                if tab not in ("scene", "model", "motion"):
                    return {"ok": False, "error": f"invalid tab {tab!r}; allowed: scene, model, motion"}
                workspace_commands.append({"type": "tab.switch", "tab": tab})
                tool_logs.append({"tool": name, "ok": True, "summary": tr("切换到 {tab} 工坊", tab=tab)})
            elif act == "rename_scene":
                scene_name = str(args.get("name") or "").strip()
                if not scene_name:
                    return {"ok": False, "error": "name is required for scene_control rename_scene"}
                workspace_commands.append({"type": "scene.rename", "name": scene_name})
                tool_logs.append({"tool": name, "ok": True, "summary": tr("重命名场景")})
            elif act == "new_scene":
                workspace_commands.append({"type": "scene.new"})
                tool_logs.append({"tool": name, "ok": True, "summary": tr("新建空白场景")})
            else:
                return {"ok": False, "error": f"unknown scene_control action {act!r}; allowed: seek, switch_tab, rename_scene, new_scene"}
            return {"ok": True}

        return {"ok": False, "error": f"未知工具：{name}"}
    except Exception as exc:
        tool_logs.append({"tool": name, "ok": False, "summary": str(exc)})
        return {"ok": False, "error": str(exc)}


def _tools(store: Store, context: dict[str, Any], workspace_commands: list[dict[str, Any]], tool_logs: list[dict[str, Any]]) -> list[ai.Tool]:
    """The tools of the assistant for one turn. What they did lands in the two lists."""
    def use(name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        return lambda args: _exec_tool(store, name, args, context, workspace_commands, tool_logs)

    return [ai.Tool(t["name"], t["description"], t["parameters"], use(t["name"])) for t in STUDIO_TOOLS]


def _build_local_cli_assistant_prompt(
    store: Store,
    message: str,
    history: list[dict[str, Any]],
    context: dict[str, Any],
    before: Callable[[Path], list[str]],
    folder: Path,
) -> str:
    """`before`: the lines for the files of earlier messages, which puts what there is to see of them into `folder`."""
    summary = context.get("workspaceSummary") or {}
    ctx_lines = [
        "You are AssetStudio Global AI Assistant connected to local AssetStudio MCP (all domain tools available: model_3d, motion, character_assembly, vfx, sfx, ui, scene, assets, studio_info).",
        f"Workspace context: {json.dumps(summary, ensure_ascii=False)}",
    ]
    if project_lines := projects.agent_lines(store):
        ctx_lines.append("\n".join(project_lines))
    att_lines = agent_files.attachment_lines(store, context.get("attachments"), folder)
    if att_lines:
        ctx_lines.extend(att_lines)
    recent = [
        f"{'User' if m.get('role') == 'user' else 'Assistant'}: {str(m.get('content') or '')}"
        for m in history
        if isinstance(m, dict) and str(m.get("content") or "").strip()
    ]
    if recent:
        ctx_lines.append("The conversation so far:\n" + "\n".join(recent))
    if earlier := before(folder):  # after the lines of this message, which clear the folder first
        ctx_lines.append("\n".join(earlier))
    ctx_lines.append(f"User request: {message or 'Inspect and process the attached file(s).'}")
    ctx_lines.append("Execute via AssetStudio MCP and reply concisely in the user's language.")
    return "\n\n".join(ctx_lines)


# A photo as PNG is too large for some providers; above this it is sent as JPEG.
_PNG_BYTES = 1_500_000


def _picture(store: Store, path: Any) -> bytes:
    """The picture as a provider takes it. Anything but a picture is a `Problem`."""
    png = clean_image(store, path).read_bytes()
    if len(png) <= _PNG_BYTES:
        return png
    packed = io.BytesIO()
    with Image.open(io.BytesIO(png)) as picture:
        Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB").save(packed, "JPEG", quality=92)
    return packed.getvalue()


def _shown(store: Store, path: Path) -> tuple[list[bytes], str]:
    """The pictures there are of the file, none when it is no picture and no video, and what its line says about them."""
    rows = seen(store, path)
    pictures = [_picture(store, row["path"]) for row in rows]
    if rows and rows[0]["seconds"] is not None:
        return pictures, f" (a video, shown as {len(rows)} pictures, at " + ", ".join(f"{row['seconds']:.2f}" for row in rows) + " s)"
    return pictures, ""


def _attached(store: Store, by: ai.Helper, attachments: Any) -> tuple[list[str], list[bytes]]:
    """(prompt lines, pictures) for the attachments a model behind an API key is shown, a video as the pictures of its telling
    moments; its lines still name the paths, for tools that take one. It can open nothing else. A local agent opens the
    files itself, so it only gets the lines."""
    files = agent_files.attachment_files(store, attachments)
    if by.kind == "program":
        return [str(path) for _name, _kind, path in files], []
    lines, pictures, unseen = [], [], []
    for name, _kind, path in files:
        shown, what = _shown(store, path)
        if not shown:
            unseen.append(name)
            continue
        pictures += shown
        lines.append(f"  - {name}: {path}{what}")
    if unseen:
        raise Problem(422, tr(
            "对话模型「{model}」只能看图片（PNG、JPEG、WebP、BMP）和视频，打不开 {names}。请移除后再发送，或在对应工坊的输入框里添加，那里由本地 Agent 打开文件。",
            model=by.model, names=", ".join(unseen)), code="ATTACHMENTS")
    if lines:
        lines.insert(0, "Attached pictures, shown to you in this order. Give a tool the path when it takes a picture:")
    return lines, pictures


def _attached_before(store: Store, by: ai.Helper, history: list[dict[str, Any]], attachments: Any, given: int,
                     folder: Path | None = None) -> tuple[list[str], list[bytes], list[str], list[str]]:
    """(prompt lines, pictures, what to tell the person, pictures no model has answered to) for the files of earlier
    messages. A local agent gets the paths, and in its `folder` the moments of a video. A provider keeps nothing, so every request carries the pictures again: the
    newest first, as many as the settings allow besides the `given` ones of this message. Not those another model has answered to (`shownTo`): this one may take
    no pictures and refuse everything said after them."""
    known = {path for _name, _kind, path in agent_files.attachment_files(store, attachments)}
    most = const("told.chat_pictures")
    lines: list[str] = []
    pictures: list[bytes] = []
    many: list[str] = []
    gone: list[str] = []
    others: list[str] = []
    unanswered: list[str] = []
    for item in reversed(history):
        for name, _kind, path in agent_files.attachment_files(store, item.get("attachments"), gone):
            if path in known:
                continue
            known.add(path)
            what = ""
            if by.kind == "channel":
                shown_to = item.get("shownTo")
                if shown_to and shown_to != {"id": by.id, "model": by.model}:
                    others.append(name)
                    continue
                if given + len(pictures) >= most:
                    many.append(name)
                    continue
                shown, what = _shown(store, path)
                if not shown:
                    gone.append(name)
                    continue
                if given + len(pictures) + len(shown) > most:
                    many.append(name)
                    continue
                pictures += shown
                if not shown_to:
                    unanswered.append(name)
            elif folder:
                what = agent_files.earlier_line(store, path, folder, len(lines) + 1)
            lines.append(f"  - {name}: {path}{what} (came with: {str(item.get('content') or '')[:120]!r})")
    if lines:
        lines.insert(0, "Files of earlier messages (inspect/read/import directly from disk):" if by.kind == "program" else
                     "Pictures of earlier messages, shown to you after any above and in this order:")
    notes = []
    if many:
        notes.append(tr("之前的图片最多带上 {n} 张（可以在「设置 → 运行限制」里改），{names} 这一轮没有发送。需要的话请重新添加", n=most, names=", ".join(many)))
    if gone:
        notes.append(tr("之前的附件 {names} 打不开，这一轮没有发送。需要的话请重新添加", names=", ".join(dict.fromkeys(gone))))
    if others:
        notes.append(tr("之前的附件 {names} 是给别的模型看的，这一轮没有发送。要让「{model}」看，请重新添加", names=", ".join(others), model=by.model))
    if notes:
        lines.append("Files of earlier messages that you are not shown now: " + ", ".join(dict.fromkeys(many + gone + others)))
    return lines, pictures, notes, unanswered


def _answering(ctx: ai.Outside) -> ai.Helper:
    """Who answers the person: the dialogue channel, without one the agent program."""
    try:
        return ai.who(ctx).need("answers")
    except Problem as exc:
        if exc.code != "NO_AGENT_CLI":
            raise
        raise Problem(503, tr("未配置可用的本地 Agent 命令行或对话 API Key，请先在「AI 渠道」中配置 Agent 或填入 API Key。"),
                      code="AGENT_NOT_CONFIGURED") from exc


def run_studio_agent(
    store: Store,
    *,
    message: str,
    history: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """The answer to one message. `mode`: "channel" when a model behind an API key gave it, "program" for an agent program."""
    context, hist = context or {}, history or []
    tool_logs: list[dict[str, Any]] = []

    def not_run(line: dict[str, Any]) -> None:
        """A call the model got wrong; what the tools did, they write down themselves."""
        if line["kind"] == "tool":
            tool_logs.append({"tool": line["tool"], "ok": line["ok"], "summary": line["text"]})

    ctx = ai.Outside(store, say=not_run, **({"stopped": cancel_event.is_set} if cancel_event else {}))
    by = _answering(ctx)
    att_lines, pictures = _attached(store, by, context.get("attachments"))
    clean_msg = message.strip()
    if not clean_msg and not att_lines:
        raise Problem(422, tr("请输入指令内容"))
    lines_before, pictures_before, notes, unanswered = _attached_before(store, by, hist, context.get("attachments"), len(pictures))
    if turn_id:
        for note in notes:
            live_turns.append_event(turn_id, "status", note)
    noted = [{"tool": "attachments", "ok": False, "summary": note} for note in notes]

    if by.kind == "program":
        def before(folder: Path) -> list[str]:
            return _attached_before(store, by, hist, context.get("attachments"), 0, folder)[0]

        said = ai.run_agent(ctx, lambda folder: _build_local_cli_assistant_prompt(store, clean_msg, hist, context, before, folder),
                            scope="all", native_skills=True, session=session_id, turn=turn_id)
        return {
            "ok": True,
            "mode": by.kind,
            "provider": {"id": said.by.id, "name": said.by.label, "model": said.by.id},
            "reply": said.told,
            "workspaceCommands": [],
            "toolLogs": [*noted, *said.tools],
        }

    att_lines += lines_before
    if turn_id:
        live_turns.append_event(turn_id, "status", tr("正在通过 {name} 规划与调用工具…", name=by.label))
    workspace_commands: list[dict[str, Any]] = []
    told = [ai.Message(item["role"], str(item["content"])) for item in hist if item.get("role") in ("user", "assistant") and item.get("content")]
    now = ai.Message("user", "\n\n".join(filter(None, (clean_msg or tr("处理已附加的文件"), "\n".join(att_lines)))), (*pictures, *pictures_before))
    try:
        reply = ai.converse(ctx, _system_prompt(store, context), [*told, now],
                            _tools(store, context, workspace_commands, tool_logs)).text or tr("已完成操作。")
    except Problem as exc:
        if exc.code == "LLM_REQUEST_REFUSED" and unanswered:
            # They may be why it was refused already the first time, and nobody can see that they went along again.
            exc = Problem(exc.status, f"{exc}\n" + tr(
                "这次也带上了之前没有得到回答的图片 {names}。如果模型看不了图片，请换一个能看图片的模型，或清空对话后重新发送。",
                names=", ".join(unanswered)), code=exc.code)
        elif exc.code == "LLM_REQUEST_REFUSED" and told:
            exc = Problem(exc.status, f"{exc}\n" + tr("整段对话每次都会发给模型。如果是内容太长它收不下，请清空对话后重新发送。"), code=exc.code)
        if exc.code == "TURN_CANCELLED" or not any(log["ok"] for log in tool_logs):
            raise exc
        # What the tools made reaches the workspace only with an answer.
        reply = tr("这一轮没有做完：{reason}\n前面已经做好的部分会保留，发送「继续」可以接着做。", reason=str(exc))

    return {
        "ok": True,
        "mode": by.kind,
        "provider": {"id": by.id, "name": by.label, "model": by.model},
        "reply": reply,
        "workspaceCommands": workspace_commands,
        "toolLogs": [*noted, *tool_logs],
    }


def _answer_in_background(store: Store, turn_id: str, cancel_ev: threading.Event, asked: dict[str, Any]) -> None:
    """Answer the message `asked` (of `run_studio_agent`) in a thread. What comes of it, the record of the turn tells."""
    locale = current_locale()

    def work() -> None:
        with use_locale(locale), contextlib.suppress(Problem):
            live_turns.carry_out(turn_id, cancel_ev, lambda: run_studio_agent(store, turn_id=turn_id, cancel_event=cancel_ev, **asked))

    threading.Thread(target=projects.copy_project_context(store).run, args=(work,), daemon=True, name=f"studio-agent-turn-{turn_id}").start()


def start_studio_agent_turn(
    store: Store,
    *,
    message: str,
    history: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Start an async Global AI Assistant turn persisted for session history and failure retry."""
    asked = {"message": message.strip(), "history": history or [], "context": context or {}, "session_id": session_id}
    by = _answering(ai.Outside(store))
    if not _attached(store, by, asked["context"].get("attachments"))[0] and not asked["message"]:
        raise Problem(422, tr("请输入指令内容"))
    turn, cancel_ev = live_turns.create(
        asked["message"] or tr("处理已附加的文件"), store=store, scope="all", cli=by.id, label=by.label, meta={"sessionId": session_id},
        retry_spec={"kind": "assistant", "asked": asked}, allocate_work_dir=False)
    _answer_in_background(store, turn["id"], cancel_ev, asked)
    return turn


def retry_studio_agent_turn(store: Store, turn_id: str) -> dict[str, Any]:
    """Resume a failed/cancelled Global AI Assistant turn."""
    turn, again, cancel_ev = live_turns.reopen(store, turn_id)
    _answer_in_background(store, turn_id, cancel_ev, again["retrySpec"]["asked"])
    return turn
