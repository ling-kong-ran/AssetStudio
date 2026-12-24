"""Built-in Studio AI Agent Orchestrator (BYOK-first, 100% Free & Unlimited).

Supports:
- OpenAI (/v1/responses)
- OpenAI-compatible (/chat/completions: DeepSeek, Qwen, OpenRouter, SiliconFlow)
- Anthropic Claude (/v1/messages)
- Google Gemini (generateContent)
- Local Ollama / LM Studio
- Local Agent CLI over MCP
"""
from __future__ import annotations

import io
import json
from typing import Any, Sequence
from urllib import error as url_error, request as url_request

try:
    import httpx
except ImportError:
    httpx = None

from PIL import Image

from . import ai_keys, motion_edit, motion_library, sfx_classes, sfx_engine
from .flow_media.references import clean_image
from .i18n import tr
from .presets import library
from .store import Problem, Store


STUDIO_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "list_catalog",
        "description": "查询当前本地资产库中的 3D 模型/动作，以及模型预设与动作预设（账号云端目录，需要登录）。",
        "parameters": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["all", "models", "motions", "store"],
                    "description": "要查询的范围",
                }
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
                "startFrame": {"type": "integer", "description": "触发起始帧 0-179"},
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
        "name": "generate_sfx",
        "description": "按显式声音类别（soundClass）、材质（material）与轻重（weight）生成一条游戏音效并加入当前场景时间轴。",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "音效描述（供试听评审参考）"},
                "soundClass": {"type": "string", "enum": list(sfx_classes.SOUND_CLASSES)},
                "material": {
                    "type": "string",
                    "enum": sorted({""} | {m for spec in sfx_classes.SOUND_CLASSES.values() for m in spec["materials"]}),
                    "description": "对应声音类别的材质；explosion 和 ui_click 传空字符串 \"\"",
                },
                "weight": {"type": "string", "enum": list(sfx_classes.WEIGHTS)},
                "category": {"type": "string", "enum": ["sfx", "ambient", "voice"]},
                "durationSec": {"type": "number"},
                "startFrame": {"type": "integer"},
            },
            "required": ["prompt", "soundClass", "material", "weight"],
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
    from . import projects

    vfx_brief = context.get("vfxCatalogBrief") or []
    vfx_str = ", ".join(f"{x.get('id')}({x.get('name')})" for x in vfx_brief[:65]) if isinstance(vfx_brief, list) else ""
    # Presets this account can use right now (the cloud catalogue; logged out none).
    motion_brief = [f"{p['id']}({p['name']})" for p in library.rows("motion") if p["access"] == "granted"]
    model_brief = [f"{m['id']}({m['name']})" for m in library.rows("model") if m["access"] == "granted"]

    return (
        "你是 AssetStudio 内置的全能 3D 游戏资产与演出 AI 助手。\n"
        "你可以直接通过调用工具来修改 3D 场景、添加/精调特效、发起 agent 3D 建模任务（start_model_task）、"
        "编译/重定向/风格化 30FPS 角色动作、合成游戏音效以及操控时间轴。\n"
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
            if scope not in ("all", "store", "motions", "models"):
                return {"ok": False, "error": f"invalid scope {scope!r}; allowed: all, store, motions, models"}
            out: dict[str, Any] = {}
            if scope in ("all", "store"):
                out["storeAssets"] = [
                    {"id": a["id"], "name": a["name"], "category": a.get("category")}
                    for a in store.list_assets()[:50]
                ]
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

        if name == "generate_sfx":
            prompt = str(args.get("prompt") or "").strip()
            sound_class = str(args.get("soundClass") or "").strip()
            if not sound_class:
                return {"ok": False, "error": f"soundClass is required; allowed: {', '.join(sfx_classes.SOUND_CLASSES)}"}
            if "material" not in args:
                return {"ok": False, "error": "material is required (use '' for explosion or ui_click)"}
            if "weight" not in args:
                return {"ok": False, "error": f"weight is required; allowed: {', '.join(sfx_classes.WEIGHTS)}"}
            raw_cat = args.get("category")
            if raw_cat is None or str(raw_cat).strip() == "":
                cat: Any = "ambient" if sfx_classes.is_loop(sound_class) else "sfx"
            else:
                cat = str(raw_cat).strip()
            dur = float(args.get("durationSec", 2.2))
            res = sfx_engine.generate_sfx(
                store,
                prompt=prompt,
                sound_class=sound_class,
                material=args.get("material"),
                weight=args.get("weight"),
                category=cat,
                duration_sec=dur,
            )
            start_frame = int(args.get("startFrame", summary.get("frame", 0)))
            workspace_commands.append(
                {
                    "type": "audio.add",
                    "audio": {
                        "audioId": res["id"],
                        "name": res["name"],
                        "url": res["url"],
                        "startFrame": start_frame,
                        "durationSec": res["durationSec"],
                        "category": res["category"],
                        "waveform": res.get("waveform") or [],
                        "volume": 0.9,
                        "muted": False,
                    },
                }
            )
            tool_logs.append({"tool": name, "ok": True, "summary": tr("合成音效：{name}", name=res['name'])})
            return {"ok": True, "audio": {"id": res["id"], "name": res["name"]}}

        if name == "scene_control":
            act = str(args.get("action") or "").strip()
            if act == "seek":
                raw_frame = args.get("frame")
                if raw_frame is None or isinstance(raw_frame, bool) or not isinstance(raw_frame, int):
                    return {"ok": False, "error": "frame (integer) is required for scene_control seek"}
                f = max(0, min(179, raw_frame))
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


# Models think before they answer. OpenAI and Anthropic wait this long in their own clients.
ANSWER_TIMEOUT = 600.0


def _http_problem(code: int, body: str) -> Problem:
    # The request itself was not taken, as by a model that reads no pictures. Not: no login, no credit, too busy.
    return Problem(502, tr("LLM 接口返回 HTTP {code}：{body}", code=code, body=body[:260]),
                   code="LLM_REQUEST_REFUSED" if code in (400, 404, 413, 415, 422) else None)


def _http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    if httpx is not None:
        with httpx.Client(timeout=httpx.Timeout(ANSWER_TIMEOUT, connect=20.0), follow_redirects=True) as client:
            r = client.post(url, headers=headers, json=payload)
            if r.status_code >= 400:
                raise _http_problem(r.status_code, r.text)
            return r.json()
    req_headers = {"Content-Type": "application/json", **headers}
    req = url_request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=req_headers, method="POST")
    try:
        with url_request.urlopen(req, timeout=ANSWER_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except url_error.HTTPError as exc:
        raise _http_problem(exc.code, exc.read(260).decode("utf-8", errors="replace")) from exc


def _ask(cancel_event: Any, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    answer = _http_post_json(url, headers, payload)
    if cancel_event is not None and cancel_event.is_set():
        raise Problem(409, tr("任务已取消"), code="TURN_CANCELLED")  # before a tool it asks for runs
    return answer


def _with_history(message: str, history: list[dict[str, Any]]) -> str:
    """The request, after what was said before it. Earlier answers are told, not sent as turns of the model: providers
    want such a turn back with the reasoning that belongs to it, and that is not kept."""
    names = {"user": "User", "assistant": "Assistant"}
    said = [f"{names[item['role']]}: {item['content']}" for item in history[-10:] if item.get("role") in names and item.get("content")]
    return "\n".join(["Earlier in this conversation:", *said, "", "The user now says:", message]) if said else message


def _called(store: Store, name: str, raw_args: Any, context: dict[str, Any], workspace_commands: list[dict[str, Any]],
            tool_logs: list[dict[str, Any]]) -> str:
    """The result of a tool whose arguments the model wrote as JSON text."""
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except ValueError as exc:
        problem = f"Invalid JSON arguments for tool {name}: {exc}"
    else:
        if isinstance(args, dict):
            return json.dumps(_exec_tool(store, name, args, context, workspace_commands, tool_logs), ensure_ascii=False)
        problem = f"Tool {name} arguments must be a JSON object"
    tool_logs.append({"tool": name, "ok": False, "summary": problem})
    return json.dumps({"ok": False, "error": problem}, ensure_ascii=False)


def _broken_off(reason: Any) -> Problem:
    return Problem(502, tr("对话模型没有答完（{reason}），这一轮到此为止。可以换个说法，或把要求拆成几步，再发一次。", reason=reason))


# How an answer ends when the model has said all of it, or waits for the tools it asks for. SiliconFlow also writes `eos`.
_WHOLE = {"finish_reason": ("stop", "tool_calls", "eos"), "stop_reason": ("end_turn", "tool_use"), "finishReason": ("STOP",)}


def _whole(answer: dict[str, Any], field: str) -> None:
    """Any other end, or none given, means that something is missing. A tool call in the answer may be cut off too."""
    if answer.get(field) not in _WHOLE[field]:
        raise _broken_off(answer.get(field) or f"{field}: null")


_ROUNDS = 4  # how often a model may ask for tools in one turn


def _out_of_rounds() -> str:
    return tr("这一轮调用工具的次数用完了（最多 {n} 次），要求还没有做完。已经做好的部分会保留，发送「继续」可以接着做。", n=_ROUNDS)


def _last_words(text: str, tool_logs: list[dict[str, Any]]) -> str:
    if not text.strip() and not tool_logs:
        raise Problem(502, tr("LLM 返回结果为空"))
    return text.strip() or tr("已完成操作。")


def _run_openai_loop(
    store: Store,
    cfg: dict[str, Any],
    message: str,
    history: list[dict[str, Any]],
    context: dict[str, Any],
    workspace_commands: list[dict[str, Any]],
    tool_logs: list[dict[str, Any]],
    pictures: Sequence[tuple[str, bytes]] = (),
    cancel_event: Any = None,
) -> str:
    url = cfg["baseUrl"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['apiKey']}"} if cfg.get("apiKey") else {}
    tools_spec = [
        {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
        for t in STUDIO_TOOLS
    ]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _system_prompt(store, context)},
        {"role": "user", "content": ai_keys.user_content("openai", _with_history(message, history), pictures)},
    ]

    for _ in range(_ROUNDS):
        # No `temperature`: models that think refuse it or ignore it.
        resp = _ask(cancel_event, url, headers, {"model": cfg["model"], "messages": messages, "tools": tools_spec, "tool_choice": "auto"})
        choices = resp.get("choices") or []
        if not choices:
            raise Problem(502, tr("LLM 返回结果为空"))
        _whole(choices[0], "finish_reason")
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return _last_words(str(msg.get("content") or ""), tool_logs)
        messages.append(msg)
        for tc in tool_calls:
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            messages.append({
                "role": "tool", "tool_call_id": tc.get("id") or tname,
                "content": _called(store, tname, fn.get("arguments"), context, workspace_commands, tool_logs),
            })
    return _out_of_rounds()


def _run_responses_loop(
    store: Store,
    cfg: dict[str, Any],
    message: str,
    history: list[dict[str, Any]],
    context: dict[str, Any],
    workspace_commands: list[dict[str, Any]],
    tool_logs: list[dict[str, Any]],
    pictures: Sequence[tuple[str, bytes]] = (),
    cancel_event: Any = None,
) -> str:
    """OpenAI itself: since GPT-5.4 its models think and call tools together only here, not in /chat/completions."""
    url = cfg["baseUrl"].rstrip("/") + "/responses"
    headers = {"Authorization": f"Bearer {cfg['apiKey']}"}
    fixed = {
        "model": cfg["model"],
        "instructions": _system_prompt(store, context),
        "tools": [{"type": "function", "name": t["name"], "description": t["description"], "parameters": t["parameters"],
                   "strict": False} for t in STUDIO_TOOLS],
        "store": False,  # the conversation stays here: every request carries all of it, the model's reasoning included
    }
    items: list[dict[str, Any]] = [
        {"role": "user", "content": ai_keys.user_content("responses", _with_history(message, history), pictures)}]

    for _ in range(_ROUNDS):
        resp = _ask(cancel_event, url, headers, {**fixed, "input": items})
        if resp.get("status") != "completed":
            why = resp.get("incomplete_details") or resp.get("error") or {}
            raise _broken_off(why.get("reason") or why.get("message") or resp.get("status"))
        output = resp.get("output") or []
        calls = [item for item in output if item.get("type") == "function_call"]
        if not calls:
            return _last_words("".join(str(part.get("text") or part.get("refusal") or "") for item in output
                                       if item.get("type") == "message" for part in item.get("content") or []), tool_logs)
        items += output
        items += [{"type": "function_call_output", "call_id": call["call_id"],
                   "output": _called(store, str(call.get("name") or ""), call.get("arguments"), context, workspace_commands, tool_logs)}
                  for call in calls]
    return _out_of_rounds()


def _run_anthropic_loop(
    store: Store,
    cfg: dict[str, Any],
    message: str,
    history: list[dict[str, Any]],
    context: dict[str, Any],
    workspace_commands: list[dict[str, Any]],
    tool_logs: list[dict[str, Any]],
    pictures: Sequence[tuple[str, bytes]] = (),
    cancel_event: Any = None,
) -> str:
    url = cfg["baseUrl"].rstrip("/") + "/v1/messages"
    headers = {
        "x-api-key": cfg["apiKey"] or "",
        "anthropic-version": "2023-06-01",
    }
    # Made once: a thinking block that comes back with a changed system prompt or tool list is refused.
    fixed = {
        "model": cfg["model"],
        "max_tokens": 16000,  # thinking counts too
        "system": _system_prompt(store, context),
        "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in STUDIO_TOOLS],
    }
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": ai_keys.user_content("anthropic", _with_history(message, history), pictures)}]

    for _ in range(_ROUNDS):
        resp = _ask(cancel_event, url, headers, {**fixed, "messages": messages})
        _whole(resp, "stop_reason")
        blocks = resp.get("content") or []
        tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
        if not tool_uses:
            return _last_words("\n".join(b["text"] for b in blocks if b.get("type") == "text" and b.get("text")), tool_logs)
        messages.append({"role": "assistant", "content": blocks})
        result_blocks = []
        for tu in tool_uses:
            res = _exec_tool(store, str(tu.get("name") or ""), dict(tu.get("input") or {}), context, workspace_commands, tool_logs)
            result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu.get("id"),
                    "content": json.dumps(res, ensure_ascii=False),
                }
            )
        messages.append({"role": "user", "content": result_blocks})
    return _out_of_rounds()


def _run_gemini_loop(
    store: Store,
    cfg: dict[str, Any],
    message: str,
    history: list[dict[str, Any]],
    context: dict[str, Any],
    workspace_commands: list[dict[str, Any]],
    tool_logs: list[dict[str, Any]],
    pictures: Sequence[tuple[str, bytes]] = (),
    cancel_event: Any = None,
) -> str:
    url = f"{cfg['baseUrl'].rstrip('/')}/v1beta/models/{cfg['model']}:generateContent"
    headers = {"x-goog-api-key": cfg["apiKey"] or ""}
    declarations = [
        {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
        for t in STUDIO_TOOLS
    ]
    fixed = {
        "systemInstruction": {"parts": [{"text": _system_prompt(store, context)}]},
        "tools": [{"functionDeclarations": declarations}],
    }
    contents: list[dict[str, Any]] = [
        {"role": "user", "parts": ai_keys.user_content("gemini", _with_history(message, history), pictures)}]

    for _ in range(_ROUNDS):
        resp = _ask(cancel_event, url, headers, {**fixed, "contents": contents})
        cands = resp.get("candidates") or []
        if not cands:
            raise Problem(502, tr("LLM 返回结果为空"))
        _whole(cands[0], "finishReason")
        parts = (cands[0].get("content") or {}).get("parts") or []
        fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not fn_calls:
            return _last_words("\n".join(p["text"] for p in parts if p.get("text")), tool_logs)
        contents.append({"role": "model", "parts": parts})  # unchanged: the thought signatures in it are checked
        fn_responses = []
        for fc in fn_calls:
            res = _exec_tool(store, str(fc.get("name") or ""), dict(fc.get("args") or {}), context, workspace_commands, tool_logs)
            fn_responses.append({"functionResponse": {**({"id": fc["id"]} if fc.get("id") else {}), "name": fc.get("name"), "response": res}})
        contents.append({"role": "user", "parts": fn_responses})
    return _out_of_rounds()


def _build_local_cli_assistant_prompt(
    store: Store,
    message: str,
    history: list[dict[str, Any]],
    context: dict[str, Any],
    earlier: Sequence[str] = (),
) -> str:
    from . import agent_cli, projects

    summary = context.get("workspaceSummary") or {}
    ctx_lines = [
        "You are AssetStudio Global AI Assistant connected to local AssetStudio MCP (all domain tools available: model_3d, motion, character_assembly, vfx, sfx, ui, scene, assets, studio_info).",
        f"Workspace context: {json.dumps(summary, ensure_ascii=False)}",
    ]
    if project_lines := projects.agent_lines(store):
        ctx_lines.append("\n".join(project_lines))
    att_lines = agent_cli.format_attachments_lines(store, context.get("attachments"))
    if att_lines:
        ctx_lines.extend(att_lines)
    recent = [
        f"{'User' if m.get('role') == 'user' else 'Assistant'}: {str(m.get('content') or '')[:300]}"
        for m in history[-6:]
        if isinstance(m, dict) and str(m.get("content") or "").strip()
    ]
    if recent:
        ctx_lines.append("Recent turns:\n" + "\n".join(recent))
    if earlier:
        ctx_lines.append("\n".join(earlier))
    ctx_lines.append(f"User request: {message or 'Inspect and process the attached file(s).'}")
    ctx_lines.append("Execute via AssetStudio MCP and reply concisely in the user's language.")
    return "\n\n".join(ctx_lines)


# A photo as PNG is too large for some providers; above this it is sent as JPEG.
_PNG_BYTES = 1_500_000


def _picture(store: Store, path: Any) -> tuple[str, bytes]:
    """(media type, bytes) as a provider takes them. Anything but a picture is a `Problem`."""
    png = clean_image(store, path).read_bytes()
    if len(png) <= _PNG_BYTES:
        return "image/png", png
    packed = io.BytesIO()
    with Image.open(io.BytesIO(png)) as picture:
        Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB").save(packed, "JPEG", quality=92)
    return "image/jpeg", packed.getvalue()


def _attached(store: Store, cfg: dict[str, Any] | None, attachments: Any) -> tuple[list[str], list[tuple[str, bytes]]]:
    """(prompt lines, pictures) for the attachments. A local agent opens the files itself. A model behind an API key is
    shown the pictures; its lines still name the paths, for tools that take one. It can open nothing else."""
    from . import agent_cli

    if cfg is None:
        return agent_cli.format_attachments_lines(store, attachments), []
    lines, pictures, unseen = [], [], []
    for name, _kind, path in agent_cli.attachment_files(store, attachments):
        try:
            pictures.append(_picture(store, path))
        except Problem:
            unseen.append(name)
            continue
        lines.append(f"  - {name}: {path}")
    if unseen:
        raise Problem(422, tr(
            "对话模型「{model}」只能看 PNG、JPEG、WebP 和 BMP 图片，打不开 {names}。请移除后再发送，或在对应工坊的输入框里添加，那里由本地 Agent 打开文件。",
            model=cfg["model"], names=", ".join(unseen)), code="ATTACHMENTS")
    if lines:
        lines.insert(0, "Attached pictures, shown to you in this order. Give a tool the path when it takes a picture:")
    return lines, pictures


def _attached_before(store: Store, cfg: dict[str, Any] | None, history: list[dict[str, Any]], attachments: Any
                     ) -> tuple[list[str], list[tuple[str, bytes]], list[str], list[str]]:
    """(prompt lines, pictures, what to tell the person, pictures no model has answered to) for the files of earlier
    messages. A local agent gets the paths. A provider keeps nothing, so every request carries the pictures again: the
    newest first, as many as one message may have. Not those another model has answered to (`shownTo`): this one may take
    no pictures and refuse everything said after them."""
    from . import agent_cli

    seen = {path for _name, _kind, path in agent_cli.attachment_files(store, attachments)}
    room = agent_cli.MAX_ATTACHMENTS - len(seen)
    lines: list[str] = []
    pictures: list[tuple[str, bytes]] = []
    many: list[str] = []
    gone: list[str] = []
    others: list[str] = []
    unanswered: list[str] = []
    for item in reversed(history[-10:]):
        for name, _kind, path in agent_cli.attachment_files(store, item.get("attachments"), gone):
            if path in seen:
                continue
            seen.add(path)
            if cfg is not None:
                shown_to = item.get("shownTo")
                if shown_to and shown_to != {"id": cfg["id"], "model": cfg["model"]}:
                    others.append(name)
                    continue
                if len(pictures) == room:
                    many.append(name)
                    continue
                try:
                    pictures.append(_picture(store, path))
                except Problem:
                    gone.append(name)
                    continue
                if not shown_to:
                    unanswered.append(name)
            lines.append(f"  - {name}: {path} (came with: {str(item.get('content') or '')[:120]!r})")
    if lines:
        lines.insert(0, "Files of earlier messages (inspect/read/import directly from disk):" if cfg is None else
                     "Pictures of earlier messages, shown to you after any above and in this order:")
    notes = []
    if many:
        notes.append(tr("一次最多给模型看 {n} 张图片，之前的 {names} 这一轮没有发送。需要的话请重新添加", n=agent_cli.MAX_ATTACHMENTS, names=", ".join(many)))
    if gone:
        notes.append(tr("之前的附件 {names} 打不开，这一轮没有发送。需要的话请重新添加", names=", ".join(dict.fromkeys(gone))))
    if others:
        notes.append(tr("之前的附件 {names} 是给别的模型看的，这一轮没有发送。要让「{model}」看，请重新添加", names=", ".join(others), model=cfg["model"]))
    if notes:
        lines.append("Files of earlier messages that you are not shown now: " + ", ".join(dict.fromkeys(many + gone + others)))
    return lines, pictures, notes, unanswered


def run_studio_agent(
    store: Store,
    *,
    message: str,
    history: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    provider_id: str | None = None,
    mcp_port: int | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
    resume_id_override: str | None = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    from . import agent_cli

    ctx = context or {}
    cfg = ai_keys.get_active_llm_config(store, provider_id=provider_id)
    att_lines, pictures = _attached(store, cfg, ctx.get("attachments"))
    clean_msg = message.strip()
    if not clean_msg and not att_lines:
        raise Problem(422, tr("请输入指令内容"))
    effective_msg = clean_msg or tr("处理已附加的文件")

    hist = history or []
    workspace_commands: list[dict[str, Any]] = []
    tool_logs: list[dict[str, Any]] = []
    lines_before, pictures_before, notes, unanswered = _attached_before(store, cfg, hist, ctx.get("attachments"))
    if turn_id:
        for note in notes:
            agent_cli.append_turn_event(turn_id, "status", note)
    noted = [{"tool": "attachments", "ok": False, "summary": note} for note in notes]

    if cfg is None:
        cli_caps = agent_cli.list_cli_capabilities(store)
        if mcp_port is not None and cli_caps.get("available") and agent_cli.is_local_mcp_reachable(mcp_port=mcp_port):
            instruction = _build_local_cli_assistant_prompt(store, clean_msg, hist, ctx, lines_before)
            eff_timeout = max(60.0, float(agent_cli.get_cli_settings(store)["timeoutMinutes"]) * 60.0)
            res = agent_cli.run_mcp_turn(
                store,
                instruction,
                timeout=eff_timeout,
                mcp_port=mcp_port,
                scope="all",
                session_id=session_id,
                turn_id=turn_id,
                resume_id_override=resume_id_override,
                cancel_event=cancel_event,
            )
            return {
                "ok": True,
                "mode": "local_cli",
                "provider": {"id": res["cli"], "name": res["label"], "model": res["cli"]},
                "reply": res["reply"],
                "workspaceCommands": [],
                "toolLogs": [*noted, *res["toolLogs"]],
            }

        raise Problem(
            503,
            tr("未配置可用的本地 Agent 命令行或对话 API Key，请先在「AI 渠道」中配置 Agent 或填入 API Key。"),
            code="AGENT_NOT_CONFIGURED",
        )

    protocol = cfg["protocol"]
    att_lines += lines_before
    pictures += pictures_before
    if turn_id:
        agent_cli.append_turn_event(turn_id, "status", tr("正在通过 {name} 规划与调用工具…", name=cfg["name"]))
    llm_msg = f"{effective_msg}\n\n" + "\n".join(att_lines) if att_lines else effective_msg
    if protocol == "openai" and ai_keys.is_openai(cfg["baseUrl"]):
        converse = _run_responses_loop
    elif protocol in ("openai", "ollama"):
        converse = _run_openai_loop
    elif protocol == "anthropic":
        converse = _run_anthropic_loop
    elif protocol == "gemini":
        converse = _run_gemini_loop
    else:
        raise Problem(422, tr("不支持的模型协议：{protocol}", protocol=protocol))
    try:
        reply = converse(store, cfg, llm_msg, hist, ctx, workspace_commands, tool_logs, pictures, cancel_event)
    except Problem as exc:
        if exc.code == "LLM_REQUEST_REFUSED" and unanswered:
            # They may be why it was refused already the first time, and nobody can see that they went along again.
            exc = Problem(exc.status, f"{exc}\n" + tr(
                "这次也带上了之前没有得到回答的图片 {names}。如果模型看不了图片，请换一个能看图片的模型，或清空对话后重新发送。",
                names=", ".join(unanswered)), code=exc.code)
        if exc.code == "TURN_CANCELLED" or not any(log["ok"] for log in tool_logs):
            raise exc
        # What the tools made reaches the workspace only with an answer.
        reply = tr("这一轮没有做完：{reason}\n前面已经做好的部分会保留，发送「继续」可以接着做。", reason=str(exc))

    return {
        "ok": True,
        "mode": "byok_llm",
        "provider": {"id": cfg["id"], "name": cfg["name"], "model": cfg["model"]},
        "reply": reply,
        "workspaceCommands": workspace_commands,
        "toolLogs": [*noted, *tool_logs],
    }


def _spawn_studio_agent_turn_worker(
    store: Store,
    *,
    turn_id: str,
    cancel_ev: Any,
    message: str,
    history: list[dict[str, Any]] | None,
    context: dict[str, Any] | None,
    provider_id: str | None,
    mcp_port: int | None,
    session_id: str | None,
    resume_id: str | None = None,
) -> None:
    import threading
    from . import agent_cli
    from .i18n import current_locale, use_locale

    locale = current_locale()

    def _worker() -> None:
        with use_locale(locale):
            try:
                res = run_studio_agent(
                    store,
                    message=message,
                    history=history,
                    context=context,
                    provider_id=provider_id,
                    mcp_port=mcp_port,
                    session_id=session_id,
                    turn_id=turn_id,
                    resume_id_override=resume_id,
                    cancel_event=cancel_ev,
                )
                agent_cli.finish_live_turn(
                    turn_id,
                    status="completed",
                    reply=res["reply"],
                    tool_logs=res.get("toolLogs") or [],
                    result=res,
                )
            except Problem as exc:
                status = "cancelled" if exc.code == "TURN_CANCELLED" or cancel_ev.is_set() else "failed"
                agent_cli.append_turn_event(turn_id, "error" if status == "failed" else "status", str(exc))
                agent_cli.finish_live_turn(turn_id, status=status, error=str(exc), cleanup_work_on_success=False)
            except Exception as exc:
                msg = str(exc) or tr("执行出错")
                agent_cli.append_turn_event(turn_id, "error", msg)
                agent_cli.finish_live_turn(turn_id, status="failed", error=msg, cleanup_work_on_success=False)

    from . import projects
    threading.Thread(target=projects.copy_project_context(store).run, args=(_worker,), daemon=True, name=f"studio-agent-turn-{turn_id}").start()


def start_studio_agent_turn(
    store: Store,
    *,
    message: str,
    history: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    provider_id: str | None = None,
    mcp_port: int | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Start an async Global AI Assistant turn persisted for session history and failure retry."""
    from . import agent_cli

    clean_msg = str(message or "").strip()
    cfg = ai_keys.get_active_llm_config(store, provider_id=provider_id)
    if not _attached(store, cfg, (context or {}).get("attachments"))[0] and not clean_msg:
        raise Problem(422, tr("请输入指令内容"))
    display_msg = clean_msg or tr("处理已附加的文件")

    cli_caps = agent_cli.list_cli_capabilities(store) if cfg is None else {}
    if cfg is None and not (mcp_port is not None and cli_caps.get("available") and agent_cli.is_local_mcp_reachable(mcp_port=mcp_port)):
        raise Problem(
            503,
            tr("未配置可用的本地 Agent 命令行或对话 API Key，请先在「AI 渠道」中配置 Agent 或填入 API Key。"),
            code="AGENT_NOT_CONFIGURED",
        )
    label = str(cfg["name"]) if cfg is not None else str(cli_caps.get("activeCliLabel") or cli_caps.get("activeCli") or "CLI")
    cli_id = str(cfg["id"]) if cfg is not None else str(cli_caps.get("activeCli") or "cli")

    retry_spec = {
        "kind": "global_assistant",
        "message": clean_msg,
        "history": (history or [])[-10:],
        "context": context or {},
        "providerId": provider_id,
        "sessionId": session_id,
    }
    turn_snapshot, cancel_ev = agent_cli.create_live_turn(
        display_msg,
        store=store,
        scope="all",
        cli=cli_id,
        label=label,
        meta={"sessionId": session_id},
        retry_spec=retry_spec,
        allocate_work_dir=False,
    )
    _spawn_studio_agent_turn_worker(
        store,
        turn_id=turn_snapshot["id"],
        cancel_ev=cancel_ev,
        message=clean_msg,
        history=history,
        context=context,
        provider_id=provider_id,
        mcp_port=mcp_port,
        session_id=session_id,
    )
    return turn_snapshot


def retry_studio_agent_turn(
    store: Store,
    *,
    turn_id: str,
    raw_ctx: dict[str, Any],
    cancel_ev: Any,
    mcp_port: int | None = None,
) -> None:
    """Resume a failed/cancelled Global AI Assistant turn."""
    spec = raw_ctx["retrySpec"]
    _spawn_studio_agent_turn_worker(
        store,
        turn_id=turn_id,
        cancel_ev=cancel_ev,
        message=str(spec.get("message") or ""),
        history=spec.get("history"),
        context=spec.get("context"),
        provider_id=spec.get("providerId"),
        mcp_port=mcp_port,
        session_id=spec.get("sessionId"),
        resume_id=raw_ctx.get("resumeId"),
    )
