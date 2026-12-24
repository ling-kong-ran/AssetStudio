"""AssetStudio Compact 10-Domain MCP Server (Streamable HTTP + stdio).

Design principles:
- 100% UI <-> MCP feature parity across all 5 studios (3D Models, Motion, VFX, SFX, Scene Director).
- Token-optimized: 10 consolidated domain tools (~80-85% fewer schema tokens than 46+ flat tools).
- Cross-model schema stability: flat primitive + Literal arguments only (no deep nested $defs / complex anyOf).
- Compact paginated outputs: summary mode by default, stripping raw waveform arrays & base64 image blobs.
- Live activity telemetry: thread-safe ring buffer exposed to the Desktop UI MCP Hub.
"""
from __future__ import annotations

import asyncio
import base64
from collections import deque
import contextvars
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Literal
import uuid

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ResourceError, ToolError
from mcp.server.transport_security import TransportSecuritySettings
from PIL import Image

from . import agent_skills, blender, frame_notes, mcp_workflows, scenes, sfx_engine, turn_work, ui_vector, vfx_library, vfx_textures
from .i18n import use_locale
from .presets import library
from .publish import bridge_scripts
from .store import Problem, Store


SCHEMA_VERSION = "1"
DEFAULT_PAGE_LIMIT = 25
MAX_PAGE_LIMIT = 100


_SESSION_LOCKS_GUARD = threading.Lock()
_SESSION_LOCKS: dict[str, threading.Lock] = {}
_WIN_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *{f"COM{i}" for i in range(1, 10)},
    *{f"LPT{i}" for i in range(1, 10)},
})


def _get_session_lock(sid: str) -> threading.Lock:
    with _SESSION_LOCKS_GUARD:
        lk = _SESSION_LOCKS.get(sid)
        if lk is None:
            lk = threading.Lock()
            _SESSION_LOCKS[sid] = lk
        return lk


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "y", "on"):
            return True
        if s in ("false", "0", "no", "n", "off", ""):
            return False
    return bool(val)


def _as_int(val: Any, default: int, field: str, lo: int | None = None, hi: int | None = None) -> int:
    if val is None:
        out = default
    elif isinstance(val, bool):
        raise Problem(422, f"Invalid integer for {field}")
    else:
        try:
            out = int(val)
        except (TypeError, ValueError) as exc:
            raise Problem(422, f"Invalid integer for {field}: {val!r}") from exc
    if lo is not None and out < lo:
        out = lo
    if hi is not None and out > hi:
        out = hi
    return out


def _as_float(val: Any, default: float, field: str, lo: float | None = None, hi: float | None = None) -> float:
    if val is None:
        out = default
    elif isinstance(val, bool):
        raise Problem(422, f"Invalid number for {field}")
    else:
        try:
            out = float(val)
        except (TypeError, ValueError) as exc:
            raise Problem(422, f"Invalid number for {field}: {val!r}") from exc
    if not math.isfinite(out):
        raise Problem(422, f"Non-finite number for {field}: {val!r}")
    if lo is not None and out < lo:
        out = lo
    if hi is not None and out > hi:
        out = hi
    return out


def _validate_local_file(raw_path: Any, field: str) -> Path:
    s = str(raw_path or "").strip()
    if not s:
        raise Problem(422, f"Provide {field}")
    if s.startswith("\\\\") or s.startswith("//"):
        raise Problem(422, f"UNC/network paths are not allowed for {field}")
    p = Path(s).expanduser().resolve()
    if not p.is_file():
        raise Problem(404, f"{field} not found: {p}")
    return p


def _defects(critic: dict[str, Any]) -> str:
    return " ".join(f"{n}) {d}" for n, d in enumerate(critic.get("defects", [])[:2], 1))


def _budget(job: dict[str, Any]) -> str:
    """What is left of the job, so the agent does not stop with previews to spare."""
    left = max(0, job["maxPreviews"] - len(job["revisions"]))
    built = [r["buildSeconds"] for r in job["revisions"] if "buildSeconds" in r]
    each = round((sum(built) / len(built) if built else 40) + 30)
    seconds = job["remainingSeconds"]
    return (f"Previews left: {left}; about {seconds}s of the time target remain, room for roughly {min(left, seconds // each)} more "
            f"at about {each}s each with your own work. The time is a target, not a cutoff: keep correcting while previews remain "
            "and the result is not deliverable.")


# Parameters that name a local file to read. For a CLI the app started (url marker `run=app`) they must point
# into a job directory, the asset store or the app's own output folders: what such a run reads is decoded,
# copied into the exports folder the agent can read, or sent on to the user's image and chat model.
_IMAGE_PATH_PARAMS = frozenset({
    "reference", "image_path", "imagePath", "images", "sheet_path", "ref_image_path", "refImagePath",
    "ref_4view_path", "ref4viewPath", "redraw_from", "replacements", "render_views", "views", "reference_image",
})
_PATH_PARAMS = (
    "reference", "image_path", "imagePath", "images", "sheet_path", "ref_image_path", "refImagePath",
    "ref_4view_path", "ref4viewPath", "redraw_from", "replacements", "render_views", "views", "base_glb_path",
    "baseGlbPath", "glb_path", "source_glb_path", "source_path", "filePath", "file_path", "reference_image",
)


def _refuse_own_consent(params: dict[str, Any]) -> None:
    """An agent the app started has nobody to ask: paying for a lost picture again is up to the person's retry in the app."""
    if params.get("charge_again") and mcp_workflows.is_app_run(MCP_CLIENT_INFO.get()):
        raise Problem(403, "charge_again is the user's decision, and in a run that AssetStudio started they make it in the app. "
                           "Report the error of the lost picture and stop.", code="USER_ONLY_ACTION")


def _confine_run_paths(store, p: dict[str, Any]) -> None:
    if not (MCP_CLIENT_INFO.get() or {}).get("appRun"):
        return
    from .agent_cli import confine_agent_file

    def one(value: Any, field: str, *, allow_cli_images: bool = False) -> None:
        if isinstance(value, str) and value.strip() and not value.strip().lower().startswith(("data:", "http:", "https:")):
            confine_agent_file(store, value, f"params.{field}", assets=True, allow_cli_images=allow_cli_images)

    def walk(value: Any, field: str, *, allow_cli_images: bool = False) -> None:
        if isinstance(value, str):
            one(value, field, allow_cli_images=allow_cli_images)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item, field, allow_cli_images=allow_cli_images)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item, field, allow_cli_images=allow_cli_images)

    for key in _PATH_PARAMS:
        if key in p:
            walk(p[key], key, allow_cli_images=(key in _IMAGE_PATH_PARAMS))
    for picture in p.get("pictures") or []:
        if isinstance(picture, dict):
            walk(picture.get("image_path"), "pictures.image_path", allow_cli_images=True)
            walk(picture.get("video_path"), "pictures.video_path")
    for component in p.get("components") or []:
        if isinstance(component, dict):
            for key in ("sheet_path", "image_path", "path"):
                walk(component.get(key), f"components.{key}", allow_cli_images=(key in ("sheet_path", "image_path")))
    mats = p.get("materials")
    if isinstance(mats, dict):
        for part_key, entry in mats.items():
            if isinstance(entry, dict):
                for lyr in entry.get("layers") or []:
                    if isinstance(lyr, dict) and lyr.get("image_path"):
                        walk(lyr.get("image_path"), f"materials.{part_key}.image_path", allow_cli_images=True)
    # A model Blender imports may name other files by URI; the importer follows them anywhere on disk.
    from .gltf_guard import check_model_uris

    for key in ("base_glb_path", "baseGlbPath", "glb_path", "source_glb_path"):
        value = p.get(key)
        if isinstance(value, str) and value.strip():
            check_model_uris(store, Path(value).expanduser().resolve(), f"params.{key}")


def _validate_script_file(store, raw_path: Any, field: str) -> Path:
    """A Blender program file the agent names: it must sit in an agent job directory, not anywhere on disk."""
    from .agent_cli import confine_agent_file

    try:
        return confine_agent_file(store, raw_path, field)
    except Problem as exc:
        if exc.code == "PATH_OUTSIDE_JOB_DIR":
            raise Problem(422, f"{exc} Or pass the code inline as params.script.", code=exc.code) from exc
        raise


def _require_blender_script(store, code, path):
    from .script_check import check_blender_script

    if code is not None:
        if isinstance(code, str) and code.strip() and not path:
            check_blender_script(code)
            return
    elif isinstance(path, str) and path.strip():
        src = _validate_script_file(store, path, "params.script_path")
        with src.open("rb") as stream:
            if any(chunk.strip() for chunk in iter(lambda: stream.read(65536), b"")):
                check_blender_script(src.read_text(encoding="utf-8-sig", errors="replace"))
                return
    raise Problem(422, "Provide exactly one nonempty params.script or params.script_path. No script was executed.")


def _sanitize_shots_list(raw_shots: Any) -> list[dict[str, Any]]:
    if raw_shots is None:
        return []
    if not isinstance(raw_shots, list):
        raise Problem(422, "params.shots must be a list of shot objects")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_shots):
        if not isinstance(item, dict):
            continue
        sh = dict(item)
        raw_n = str(sh.get("name") or f"shot_{idx + 1}")
        safe_n = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw_n)[:40].strip("_") or f"shot_{idx + 1}"
        sh["name"] = safe_n
        out.append(sh)
    return out


MCP_TOOL_SCOPES: dict[str, frozenset[str] | None] = {
    "all": None,
    "model_3d": frozenset({"model_3d", "assets", "studio_info", "provider_browser"}),
    "motion": frozenset({"motion", "character_assembly", "assets", "studio_info"}),
    "vfx": frozenset({"vfx", "assets", "studio_info"}),
    "sfx": frozenset({"sfx", "assets", "studio_info"}),
    "ui": frozenset({"ui", "assets", "studio_info"}),
    "scene": frozenset({"scene", "vfx", "assets", "studio_info"}),
}


# Commands of the app window that change the open workspace (src/commandBus.ts); the others only read, look or move.
WORKSPACE_EDITS = frozenset({
    "scene.new", "scene.load", "scene.rename", "scene.restore", "scene.environment", "scene.camera",
    "history.undo", "history.redo", "history.branch", "history.checkout", "history.replay",
    "vfx.create", "vfx.layer.set", "vfx.texture", "item.add", "item.update", "item.remove", "item.duplicate",
    "actor.add", "actor.update", "actor.remove", "audio.add", "audio.update", "audio.remove",
    "audioCue.merge", "audioCue.remove", "audioCue.clear", "audioCue.fill", "audioCue.applyPlan",
})


def workspace_of(command: dict[str, Any]) -> str:
    """Which of the app's two workspaces a command goes to, by the rule of the app window (src/App.tsx)."""
    kind = str(command["type"])
    staged = kind.startswith(("actor.", "audio.")) or kind in {"scene.load", "scene.environment", "scene.camera"}
    return "scene" if staged or command.get("target") == "scene" else "vfx"


def allowed_tools_for_scope(scope: str | None) -> frozenset[str] | None:
    key = str(scope or "all").strip().lower() or "all"
    from .media import SCOPES
    tools = MCP_TOOL_SCOPES.get(key)
    return tools | {"studio_media"} if tools is not None and key in SCOPES else tools


MCP_CLIENT_INFO: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "mcp_client_info",
    default={"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "all"},
)

_TOOL_TAB_MAP: dict[str, str] = {
    "assets": "models",
    "model_3d": "models",
    "motion": "motion",
    "character_assembly": "motion",
    "vfx": "vfx",
    "sfx": "sfx",
    "ui": "ui",
    "scene": "director",
}

_ACTION_LABELS: dict[tuple[str, str], str] = {
    ("model_3d", "create_asset"): "从单张概念图规划本地游戏资产",
    ("model_3d", "concept_draft"): "提出概念图草稿或查询用户确认状态",
    ("model_3d", "concept_check"): "按出图建议检查概念图",
    ("model_3d", "asset_views"): "为概念图准备四张正交视图",
    ("model_3d", "asset_preview"): "生成可编辑预览并逐视图比对",
    ("model_3d", "asset_status"): "查看单图任务和剩余预算",
    ("model_3d", "asset_deliver"): "复核并交付所选版本",
    ("model_3d", "reconstruct"): "本地重建模型并复核轮廓",
    ("model_3d", "build_game_asset"): "本地重建、逐轮复核并交付游戏模型",
    ("model_3d", "concept_views"): "由图像模型把概念图重画为正、右、俯视图供审核",
    ("model_3d", "component_views"): "用户配置的图像模型从整图逐件生成完整四视图（或接收 Agent 自己画好的 sheet_path），按结构细节复核",
    ("model_3d", "concept_status"): "读取多视图审核进度",
    ("model_3d", "concept_approve"): "确认视图并交付本地模型",
    ("scene", "compose"): "自动组装场景与交付文件",
    ("assets", "import_glb"): "导入 3D 模型到工作区",
    ("assets", "tag"): "更新 3D 模型名称与标签",
    ("assets", "delete"): "删除资产记录",
    ("assets", "publish"): "导出资产到游戏引擎",
    ("assets", "deliveries"): "查看工程里已交付的版本",
    ("model_3d", "inspect"): "检测 3D 网格与材质结构",
    ("model_3d", "joints"): "声明并检查活动部件的关节",
    ("model_3d", "refine"): "Blender 精修 3D 网格与 PBR 材质",
    ("model_3d", "generate_model"): "生成 3D 模型",
    ("model_3d", "blueprint_analyze"): "解析四视图蓝图曲线与语义锚点",
    ("model_3d", "reference_check"): "检查四视图参考图自洽性与几何上限",
    ("model_3d", "reference_parts"): "量测四视图参考图零件尺寸、主色与简化轮廓",
    ("model_3d", "reference_outline"): "按框选区域提取单视图前景轮廓折线",
    ("model_3d", "task_get"): "领取 Agent 建模任务与技能说明",
    ("model_3d", "fidelity_score"): "按几何、外观和轮廓结构评估模型还原度",
    ("model_3d", "delivery_audit"): "检查实际 GLB 的部件轴心、贴图接缝和投影",
    ("model_3d", "blender_session"): "交互式 Blender 建模与自动拟合流水线",
    ("model_3d", "reference_to_3d"): "把生成的模型对齐到四视图并评分",
    ("model_3d", "assemble_components"): "模块化装配多组件 3D 资产",
    ("model_3d", "generate_builtin"): "生成内置 PBR 模型",
    ("model_3d", "generate_variant"): "生成模型材质/形态变体",
    ("model_3d", "blender_build"): "Blender 5.2 定制建模与 Cycles AO 烘焙",
    ("model_3d", "task_start"): "创建 Agent 建模任务",
    ("model_3d", "task_update"): "更新 Agent 建模进度与评分",
    ("model_3d", "task_complete"): "完成 Agent 建模交付",
    ("model_3d", "task_fail"): "标记 Agent 建模失败",
    ("motion", "generate_preset"): "生成角色动作预设",
    ("motion", "keyframe_build"): "自主 K 帧生成骨骼动作",
    ("motion", "retarget"): "重定向 52 骨角色动作",
    ("vfx", "plan"): "AI 规划特效层次",
    ("vfx", "add_to_scene"): "添加实时特效到画布",
    ("sfx", "synthesize"): "合成 4 层游戏音效",
    ("ui", "batch_design"): "构建游戏矢量 UI 画板",
    ("ui", "export"): "导出游戏引擎 UI 代码",
    ("scene", "add_actor"): "向场景导演台添加角色/模型",
    ("scene", "save"): "保存统一场景时间轴",
    ("studio_info", "set_view"): "切换工作区视图",
    ("studio_info", "skill"): "读取内置建模方法技能文档",
    ("studio_info", "skill_lesson"): "记录本地技能经验笔记",
    ("studio_info", "broadcast_progress"): "同步构建阶段进度",
    ("studio_info", "request_review"): "发起应用内审核确认",
    ("studio_info", "review_status"): "查询用户审核确认结果",
}


def _extract_asset_id(tool: str, action: str, res: Any) -> str | None:
    if not isinstance(res, dict):
        return None
    data = res.get("data")
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("assetId"), str) and data["assetId"]:
        return data["assetId"]
    asset = data.get("asset")
    if isinstance(asset, dict) and isinstance(asset.get("id"), str) and asset["id"]:
        return asset["id"]
    job = data.get("job")
    if isinstance(job, dict):
        fid = job.get("finalAssetId") or (job.get("asset") or {}).get("id")
        if isinstance(fid, str) and fid:
            return fid
    if tool in ("assets", "model_3d", "motion") and isinstance(data.get("id"), str) and data["id"].startswith("glb-"):
        return data["id"]
    return None


def _extract_asset_name(res: Any) -> str:
    if not isinstance(res, dict):
        return ""
    data = res.get("data")
    if not isinstance(data, dict):
        return ""
    asset = data.get("asset")
    if isinstance(asset, dict) and asset.get("name"):
        return str(asset["name"])
    return ""


class McpActivityLog:
    """Thread-safe ring buffer + live broadcast tracker for all MCP tool invocations."""

    def __init__(self, maxlen: int = 100) -> None:
        self._lock = threading.Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._active: dict[str, dict[str, Any]] = {}
        self._broadcast: dict[str, Any] | None = None
        self._reviews: dict[str, dict[str, Any]] = {}
        self._pending_review_id: str | None = None
        self._clients: dict[str, dict[str, Any]] = {}
        self._session_clients: dict[str, dict[str, str]] = {}
        self._skill_events: deque[dict[str, Any]] = deque(maxlen=400)
        self._skill_by_job: dict[str, dict[str, list[str]]] = {}
        self._total_calls = 0
        self._seq = 0

    def record_skill(
        self,
        job_key: str,
        name: str,
        *,
        mode: Literal["delivered", "requested"],
        inlined: bool = True,
        tool: str = "",
        action: str = "",
    ) -> dict[str, Any]:
        key = str(job_key or "session:default")[:128]
        ev = {
            "ts": round(time.time(), 3),
            "job": key,
            "skill": name,
            "mode": mode,
            "inlined": bool(inlined),
            "tool": tool,
            "action": action,
        }
        with self._lock:
            self._skill_events.appendleft(ev)
            bucket = self._skill_by_job.setdefault(key, {"delivered": [], "requested": []})
            lst = bucket[mode]
            if name not in lst:
                lst.append(name)
            if len(self._skill_by_job) > 300:
                oldest = next(iter(self._skill_by_job))
                if oldest != key:
                    self._skill_by_job.pop(oldest, None)
        return ev

    @staticmethod
    def _normalize_client_name(raw_name: str, user_agent: str = "") -> str:
        clean = str(raw_name or "").strip()
        if clean:
            low = clean.lower()
            if "antigravity" in low or low == "agy":
                return clean if "cli" in low or "ide" in low else "Antigravity"
            if "claude" in low:
                return "Claude Code" if "code" in low else clean
            if "cursor" in low:
                return "Cursor"
            if "codex" in low:
                return "Codex CLI"
            if "gemini" in low:
                return "Gemini CLI"
            return clean[:64]
        ua = str(user_agent or "").strip()
        if ua:
            ua_low = ua.lower()
            for needle, label in (
                ("antigravity", "Antigravity"),
                ("claude", "Claude Code"),
                ("cursor", "Cursor"),
                ("codex", "Codex CLI"),
                ("gemini", "Gemini CLI"),
                ("windsurf", "Windsurf"),
                ("cline", "Cline"),
                ("opencode", "OpenCode"),
            ):
                if needle in ua_low:
                    return label
            token = ua.split()[0].split("/")[0].strip()
            if token and token.lower() not in ("python-httpx", "python-urllib", "node", "undici", "curl", "mozilla"):
                return token[:48]
        return "MCP Client"

    def touch_client(
        self,
        *,
        session_id: str = "",
        client_name: str = "",
        client_version: str = "",
        user_agent: str = "",
        client_ip: str = "127.0.0.1",
        is_remote: bool = False,
        source: str = "local",
        scope: str = "all",
        turn_id: str = "",
        count_tool_call: bool = False,
    ) -> dict[str, Any]:
        now = round(time.time(), 3)
        sid = str(session_id or "").strip()[:96]
        raw_name = str(client_name or "").strip()
        raw_ver = str(client_version or "").strip()[:32]
        clean_scope = str(scope or "all").strip().lower() or "all"
        clean_ip = str(client_ip or "127.0.0.1").strip()
        clean_src = str(source or "local").strip() or "local"

        with self._lock:
            if sid:
                prev_s = self._session_clients.get(sid)
                if raw_name:
                    self._session_clients[sid] = {"name": raw_name, "version": raw_ver}
                elif prev_s:
                    raw_name = prev_s.get("name", "")
                    raw_ver = raw_ver or prev_s.get("version", "")
                if len(self._session_clients) > 200:
                    oldest = next(iter(self._session_clients))
                    self._session_clients.pop(oldest, None)

            display = self._normalize_client_name(raw_name, user_agent)
            builtin = bool(str(turn_id or "").strip())
            key = f"{display}|{clean_ip}|{clean_src}|{clean_scope}|{'b' if builtin else 'e'}"
            rec = self._clients.get(key)
            if rec is None:
                rec = {
                    "id": key,
                    "name": display,
                    "version": raw_ver,
                    "clientIp": clean_ip,
                    "isRemote": bool(is_remote),
                    "source": clean_src,
                    "scope": clean_scope,
                    "builtin": builtin,
                    "firstSeen": now,
                    "lastSeen": now,
                    "requests": 0,
                    "toolCalls": 0,
                }
                self._clients[key] = rec
            else:
                if raw_ver and not rec.get("version"):
                    rec["version"] = raw_ver
                rec["lastSeen"] = now
            if count_tool_call:
                rec["toolCalls"] = int(rec.get("toolCalls") or 0) + 1
            else:
                rec["requests"] = int(rec.get("requests") or 0) + 1
            if len(self._clients) > 64:
                victim = min(self._clients.items(), key=lambda kv: float(kv[1].get("lastSeen") or 0.0))[0]
                if victim != key:
                    self._clients.pop(victim, None)
            return dict(rec)

    def begin(
        self,
        *,
        tool: str,
        action: str,
        label: str = "",
        client_ip: str = "127.0.0.1",
        is_remote: bool = False,
        source: str = "local",
        client_name: str = "",
        target_tab: str | None = None,
    ) -> str:
        call_id = uuid.uuid4().hex[:10]
        entry = {
            "id": call_id,
            "ts": round(time.time(), 3),
            "tool": tool,
            "action": action,
            "status": "running",
            "label": (label or _ACTION_LABELS.get((tool, action)) or f"{tool}.{action}")[:160],
            "clientIp": client_ip,
            "isRemote": is_remote,
            "source": source,
            "clientName": client_name[:64] if client_name else None,
            "targetTab": target_tab or _TOOL_TAB_MAP.get(tool),
        }
        with self._lock:
            self._active[call_id] = entry
            self._seq += 1
        return call_id

    def finish(
        self,
        call_id: str | None,
        *,
        tool: str,
        action: str,
        ok: bool,
        duration_ms: float,
        summary: str = "",
        error: str | None = None,
        asset_id: str | None = None,
        asset_name: str = "",
        target_tab: str | None = None,
        client_ip: str = "127.0.0.1",
        is_remote: bool = False,
        source: str = "local",
        client_name: str = "",
        mutating: bool = False,
        skill_delivered: str | None = None,
        skill_inlined: bool | None = None,
        job_key: str | None = None,
    ) -> dict[str, Any]:
        label = _ACTION_LABELS.get((tool, action)) or f"{tool}.{action}"
        if asset_name:
            label = f"{label}「{asset_name[:40]}」"
        entry = {
            "id": call_id or uuid.uuid4().hex[:10],
            "ts": round(time.time(), 3),
            "tool": tool,
            "action": action,
            "ok": ok,
            "status": "ok" if ok else "error",
            "label": label[:180],
            "durationMs": round(duration_ms, 1),
            "summary": summary[:220],
            "error": error[:220] if error else None,
            "assetId": asset_id,
            "assetName": asset_name[:120] if asset_name else None,
            "targetTab": target_tab or _TOOL_TAB_MAP.get(tool),
            "clientIp": client_ip,
            "isRemote": is_remote,
            "source": source,
            "clientName": client_name[:64] if client_name else None,
            "mutating": mutating,
        }
        if skill_delivered:
            entry["skillDelivered"] = skill_delivered
            entry["skillInlined"] = bool(skill_inlined)
        if job_key:
            entry["jobKey"] = job_key
        with self._lock:
            if call_id:
                self._active.pop(call_id, None)
            self._total_calls += 1
            self._seq += 1
            entry["seq"] = self._seq
            self._entries.appendleft(entry)
        return entry

    def publish_step(
        self,
        *,
        stage: str,
        message: str,
        progress: int | None = None,
        target_tab: str | None = None,
        asset_id: str | None = None,
        done: bool = False,
        client_ip: str = "127.0.0.1",
        is_remote: bool = False,
        source: str = "local",
    ) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            rec = {
                "seq": self._seq,
                "ts": round(time.time(), 3),
                "stage": stage[:80],
                "message": message[:240],
                "progress": max(0, min(100, int(progress))) if progress is not None else None,
                "targetTab": target_tab,
                "assetId": asset_id,
                "done": bool(done),
                "clientIp": client_ip,
                "isRemote": is_remote,
                "source": source,
            }
            self._broadcast = rec
            return rec

    def record(
        self,
        *,
        tool: str,
        action: str,
        ok: bool,
        duration_ms: float,
        summary: str = "",
        error: str | None = None,
    ) -> dict[str, Any]:
        return self.finish(
            None,
            tool=tool,
            action=action,
            ok=ok,
            duration_ms=duration_ms,
            summary=summary,
            error=error,
        )

    def snapshot(self, limit: int = 30) -> dict[str, Any]:
        cap = max(1, min(100, int(limit)))
        now = time.time()
        with self._lock:
            active_list = list(self._active.values())
            clients_out: list[dict[str, Any]] = []
            for rec in self._clients.values():
                item = dict(rec)
                item["active"] = (now - float(rec.get("lastSeen") or 0.0)) < 300.0
                clients_out.append(item)
            clients_out.sort(key=lambda c: (1 if c["active"] else 0, float(c.get("lastSeen") or 0.0)), reverse=True)
            return {
                "seq": self._seq,
                "totalCalls": self._total_calls,
                "active": active_list,
                "clients": clients_out[:30],
                "broadcast": self._broadcast,
                "items": list(self._entries)[:cap],
                "skills": {
                    "byJob": {k: {"delivered": list(v["delivered"]), "requested": list(v["requested"])} for k, v in self._skill_by_job.items()},
                    "recent": list(self._skill_events)[:cap],
                },
            }

    def create_review(
        self,
        *,
        title: str,
        description: str,
        images: list[dict[str, str]],
        options: list[dict[str, str]] | None = None,
        target_tab: str | None = "models",
        client_ip: str = "127.0.0.1",
        is_remote: bool = False,
        source: str = "local",
    ) -> dict[str, Any]:
        rid = f"rev_{uuid.uuid4().hex[:10]}"
        from .mcp_review import review_options

        clean_opts, option_kinds = review_options(options)
        rec: dict[str, Any] = {
            "id": rid,
            "status": "pending",
            "title": title[:140],
            "description": description[:600],
            "images": images,
            "options": clean_opts,
            "optionKinds": option_kinds,
            "targetTab": target_tab,
            "createdAt": round(time.time(), 3),
            "respondedAt": None,
            "decision": None,
            "selectedOption": None,
            "note": "",
            "clientIp": client_ip,
            "isRemote": is_remote,
            "source": source,
        }
        with self._lock:
            self._reviews[rid] = rec
            self._pending_review_id = rid
            self._seq += 1
        return rec

    def get_review(self, review_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._reviews.get(review_id)
            return dict(rec) if rec else None

    def respond_review(
        self,
        review_id: str,
        *,
        decision: str,
        selected_option: str | None = None,
        note: str = "",
    ) -> dict[str, Any] | None:
        with self._lock:
            rec = self._reviews.get(review_id)
            if not rec:
                return None
            rec["status"] = "responded"
            rec["decision"] = decision
            rec["selectedOption"] = selected_option
            rec["note"] = (note or "").strip()[:500]
            rec["respondedAt"] = round(time.time(), 3)
            if self._pending_review_id == review_id:
                self._pending_review_id = None
            self._seq += 1
            return dict(rec)

    def live_snapshot(self, since_seq: int = 0, limit: int = 12) -> dict[str, Any]:
        cap = max(1, min(50, int(limit)))
        with self._lock:
            changed = self._seq > since_seq
            recent = list(self._entries)[:cap]
            new_events = [e for e in recent if int(e.get("seq") or 0) > since_seq] if since_seq > 0 else recent[:3]
            pending_review = None
            if self._pending_review_id:
                pr = self._reviews.get(self._pending_review_id)
                if pr and pr.get("status") == "pending":
                    pending_review = dict(pr)
            return {
                "seq": self._seq,
                "changed": changed,
                "totalCalls": self._total_calls,
                "active": list(self._active.values()),
                "broadcast": self._broadcast,
                "pendingReview": pending_review,
                "newEvents": new_events,
                "recent": recent,
            }


# Blender's GPU engines (EEVEE / Workbench) crash on virtual or headless GPUs. Once a session runner
# crashes that way, every later run in this process renders its GPU-only passes on the CPU.
_SAFE_RENDER: dict[str, bool] = {"on": os.environ.get("ASSETSTUDIO_SAFE_RENDER") == "1"}


def _looks_like_gpu_crash(exc: BaseException) -> bool:
    text = " ".join(str(x) for x in (exc, getattr(exc, "detail", ""), getattr(exc, "diagnostic", "")) if x)
    text += " " + " ".join(str(a) for a in getattr(exc, "args", ()) if a)
    return any(sig in text for sig in ("EXCEPTION_ACCESS_VIOLATION", "Segmentation fault", "SIGSEGV"))


def _ok(tool: str, action: str, data: Any, next_hint: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": True,
        "schemaVersion": SCHEMA_VERSION,
        "tool": tool,
        "action": action,
        "data": data,
    }
    if next_hint:
        out["nextHint"] = next_hint
    return out


def _err(
    tool: str,
    action: str,
    code: str,
    message: str,
    recovery: str | None = None,
) -> dict[str, Any]:
    err_obj: dict[str, Any] = {"code": code, "message": message}
    if recovery:
        err_obj["recovery"] = recovery
    return {
        "ok": False,
        "schemaVersion": SCHEMA_VERSION,
        "tool": tool,
        "action": action,
        "error": err_obj,
    }


def _clamp_page(limit: int | None, offset: int | None) -> tuple[int, int]:
    lim = DEFAULT_PAGE_LIMIT if limit is None else max(1, min(MAX_PAGE_LIMIT, int(limit)))
    off = 0 if offset is None else max(0, int(offset))
    return lim, off


def _paginate(items: list[Any], limit: int | None = None, offset: int | None = None) -> dict[str, Any]:
    lim, off = _clamp_page(limit, offset)
    total = len(items)
    sliced = items[off : off + lim]
    return {
        "total": total,
        "offset": off,
        "limit": lim,
        "hasMore": (off + lim) < total,
        "items": sliced,
    }


def _score_4view_against_ref(
    tiles_map: dict[str, str],
    ref_sheet_path: str | None,
    ao_baked: bool,
    triangles: int,
    diff_out_path: Path | None = None,
    compare_out_path: Path | None = None,
    ref_views: dict[str, str] | None = None,
    per_view_dir: Path | None = None,
    tag_prefix: str = "",
) -> dict[str, Any] | None:
    """Honest, pixel-level 4-view visual evaluator + Red/Cyan diff + Side-by-Side Comparison Sheet.

    Uses connected-component foreground isolation (dropping cast floor shadows and neighboring-tile bleed)
    or explicit per-view reference images (`ref_views`) for accurate orthographic silhouette registration.
    """
    import numpy as np

    ref_crops: dict[str, Image.Image] = {}
    opened_refs: list[Image.Image] = []
    if isinstance(ref_views, dict) and ref_views:
        for k in ("iso", "top", "front", "side"):
            vp = ref_views.get(k)
            if vp and Path(vp).expanduser().is_file():
                im = Image.open(Path(vp).expanduser()).convert("RGB")
                opened_refs.append(im)
                ref_crops[k] = im
    if len(ref_crops) < 4 and ref_sheet_path:
        ref_p = Path(ref_sheet_path).expanduser().resolve()
        if ref_p.is_file():
            ref_im = Image.open(ref_p).convert("RGB")
            opened_refs.append(ref_im)
            rw, rh = ref_im.size
            mw, mh = rw // 2, rh // 2
            fallback = {
                "iso": ref_im.crop((0, 0, mw, mh)),
                "top": ref_im.crop((mw, 0, rw, mh)),
                "front": ref_im.crop((0, mh, mw, rh)),
                "side": ref_im.crop((mw, mh, rw, rh)),
            }
            for k, crop in fallback.items():
                ref_crops.setdefault(k, crop)

    if not ref_crops:
        return None

    def _largest_central_component(mask: np.ndarray) -> np.ndarray:
        """Keep the main centered object cluster and discard clipped bleed from neighboring quadrant borders."""
        h, w = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        best_score = -1.0
        best_comp: list[tuple[int, int]] = []
        cy, cx = h * 0.5, w * 0.5
        for y in range(h):
            for x in range(w):
                if not mask[y, x] or visited[y, x]:
                    continue
                stack = [(y, x)]
                visited[y, x] = True
                comp: list[tuple[int, int]] = []
                touches_top_edge = False
                while stack:
                    py, px = stack.pop()
                    comp.append((py, px))
                    if py <= 1:
                        touches_top_edge = True
                    for ny, nx in ((py - 1, px), (py + 1, px), (py, px - 1), (py, px + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
                if len(comp) < 25:
                    continue
                ys_c = sum(p[0] for p in comp) / len(comp)
                xs_c = sum(p[1] for p in comp) / len(comp)
                dist_c = ((ys_c - cy) ** 2 + (xs_c - cx) ** 2) ** 0.5
                # Heavily penalize small slivers touching the top border (bleed from upper quadrant)
                edge_pen = 0.25 if (touches_top_edge and len(comp) < h * w * 0.08) else 1.0
                score = (len(comp) * edge_pen) / (1.0 + dist_c / max(h, w))
                if score > best_score:
                    best_score = score
                    best_comp = comp
        out = np.zeros_like(mask, dtype=bool)
        for py, px in best_comp:
            out[py, px] = True
        return out

    def _extract_aligned(im: Image.Image, size: int = 200, drop_shadow: bool = False) -> tuple[np.ndarray, np.ndarray, Image.Image]:
        # Downsample slightly for fast connected-component mask extraction
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        corners = np.stack([arr[4, 4], arr[4, -5], arr[-5, 4], arr[-5, -5]], axis=0)
        bg = np.median(corners, axis=0)
        dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
        if drop_shadow:
            # Drop soft neutral gray studio drop-shadows (high brightness + low chroma)
            lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            sat = arr.max(axis=2) - arr.min(axis=2)
            is_soft_shadow = (lum > 0.72) & (sat < 0.075)
            raw_mask = (dist > 0.105) & (~is_soft_shadow)
        else:
            raw_mask = dist > 0.085
        # Run connected component cleanup at half-res for speed (<15ms)
        mh_s, mw_s = max(32, raw_mask.shape[0] // 2), max(32, raw_mask.shape[1] // 2)
        small_m = np.asarray(Image.fromarray(raw_mask.astype(np.uint8) * 255).resize((mw_s, mh_s), Image.Resampling.NEAREST)) > 127
        clean_small = _largest_central_component(small_m)
        mask = np.asarray(Image.fromarray(clean_small.astype(np.uint8) * 255).resize((raw_mask.shape[1], raw_mask.shape[0]), Image.Resampling.NEAREST)) > 127

        ys, xs = np.where(mask)
        if len(ys) < 40:
            blank = Image.new("RGB", (size, size), tuple(int(c * 255) for c in bg))
            return np.zeros((size, size, 3), dtype=np.float32), np.zeros((size, size), dtype=bool), blank
        y0, y1 = max(0, int(ys.min()) - 4), min(arr.shape[0], int(ys.max()) + 5)
        x0, x1 = max(0, int(xs.min()) - 4), min(arr.shape[1], int(xs.max()) + 5)
        crop_rgb = im.crop((x0, y0, x1, y1))
        crop_m = Image.fromarray((mask[y0:y1, x0:x1].astype(np.uint8) * 255))
        cw, ch = crop_rgb.size
        scale = (size - 16) / max(cw, ch, 1)
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        rgb_sq = Image.new("RGB", (size, size), tuple(int(c * 255) for c in bg))
        m_sq = Image.new("L", (size, size), 0)
        ox, oy = (size - nw) // 2, (size - nh) // 2
        rgb_sq.paste(crop_rgb.resize((nw, nh), Image.Resampling.LANCZOS), (ox, oy))
        m_sq.paste(crop_m.resize((nw, nh), Image.Resampling.NEAREST), (ox, oy))
        return np.asarray(rgb_sq, dtype=np.float32) / 255.0, (np.asarray(m_sq) > 127), rgb_sq

    per_view: dict[str, dict[str, float]] = {}
    ious, colors, edges = [], [], []
    diff_tiles: dict[str, Image.Image] = {}
    compare_rows: list[tuple[Image.Image, Image.Image, Image.Image]] = []
    per_view_compare_paths: dict[str, str] = {}

    for k in ("iso", "top", "front", "side"):
        tp = tiles_map.get(k)
        if not tp or not Path(tp).is_file() or k not in ref_crops:
            continue
        ren_im = Image.open(tp).convert("RGB")
        # Full-resolution uncompressed 768px per panel for crisp visual inspection (zero blurry downsampling!)
        r_rgb, r_m, r_sq = _extract_aligned(ref_crops[k], size=768, drop_shadow=True)
        n_rgb, n_m, n_sq = _extract_aligned(ren_im, size=768, drop_shadow=False)
        ren_im.close()

        inter_m = np.logical_and(r_m, n_m)
        inter = float(inter_m.sum())
        union = float(np.logical_or(r_m, n_m).sum())
        iou = (inter / union) if union > 0 else 0.0

        sz = r_m.shape[0]
        vis = np.full((sz, sz, 3), 24, dtype=np.uint8)
        vis[inter_m] = (235, 240, 248)
        vis[np.logical_and(r_m, ~n_m)] = (235, 70, 70)
        vis[np.logical_and(n_m, ~r_m)] = (50, 200, 235)
        diff_im = Image.fromarray(vis)
        diff_tiles[k] = diff_im
        compare_rows.append((r_sq, n_sq, diff_im))
        if per_view_dir is not None:
            per_view_dir.mkdir(parents=True, exist_ok=True)
            pair_im = Image.new("RGB", (sz * 2 + 12, sz), (20, 23, 32))
            pair_im.paste(r_sq, (0, 0))
            pair_im.paste(n_sq, (sz + 12, 0))
            pv_path = per_view_dir / f"{tag_prefix}cmp_{k}.png"
            pair_im.save(pv_path, compress_level=1)
            pair_im.close()
            per_view_compare_paths[k] = str(pv_path)

        if inter > 20:
            diff = np.linalg.norm(r_rgb[inter_m] - n_rgb[inter_m], axis=1)
            color_sim = float(max(0.0, 1.0 - float(diff.mean()) / 0.65))
        else:
            color_sim = 0.0

        def _grad(rgb_arr: np.ndarray) -> np.ndarray:
            g = 0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]
            gx = np.abs(g[:, 2:] - g[:, :-2])[1:-1, :]
            gy = np.abs(g[2:, :] - g[:-2, :])[:, 1:-1]
            return np.sqrt(gx * gx + gy * gy)

        rg = _grad(r_rgb)
        ng = _grad(n_rgb)
        rg_n = rg - rg.mean()
        ng_n = ng - ng.mean()
        denom = float(np.linalg.norm(rg_n) * np.linalg.norm(ng_n))
        edge_corr = float(max(0.0, float((rg_n * ng_n).sum()) / denom)) if denom > 1e-6 else 0.0

        view_score = round((iou * 45.0 + color_sim * 30.0 + edge_corr * 25.0), 1)
        per_view[k] = {
            "score": view_score,
            "silhouetteIoU": round(iou * 100.0, 1),
            "colorMatch": round(color_sim * 100.0, 1),
            "edgeMatch": round(edge_corr * 100.0, 1),
        }
        ious.append(iou)
        colors.append(color_sim)
        edges.append(edge_corr)

    for im in opened_refs:
        im.close()
    if not ious:
        return None

    diff_sheet_str = None
    if diff_out_path and len(diff_tiles) == 4:
        sz = diff_tiles["iso"].size[0]
        ds = Image.new("RGB", (sz * 2, sz * 2), (16, 18, 24))
        ds.paste(diff_tiles["iso"], (0, 0))
        ds.paste(diff_tiles["top"], (sz, 0))
        ds.paste(diff_tiles["front"], (0, sz))
        ds.paste(diff_tiles["side"], (sz, sz))
        ds.save(diff_out_path)
        diff_sheet_str = str(diff_out_path)

    compare_sheet_str = None
    if compare_out_path and compare_rows:
        sz = compare_rows[0][0].size[0]
        cs = Image.new("RGB", (sz * 3 + 16, sz * len(compare_rows) + 8 * len(compare_rows)), (20, 23, 32))
        for ri, (r_sq, n_sq, d_im) in enumerate(compare_rows):
            y_off = ri * (sz + 8)
            cs.paste(r_sq, (0, y_off))
            cs.paste(n_sq, (sz + 8, y_off))
            cs.paste(d_im, (sz * 2 + 16, y_off))
        cs.save(compare_out_path, compress_level=1)
        compare_sheet_str = str(compare_out_path)

    avg_iou = sum(ious) / len(ious)
    avg_col = sum(colors) / len(colors)
    avg_edge = sum(edges) / len(edges)
    pbr_pts = (10.0 if ao_baked else 3.0) + (5.0 if triangles >= 15000 else 2.0)
    total = round(avg_iou * 40.0 + avg_col * 25.0 + avg_edge * 20.0 + pbr_pts, 1)
    weakest = min(per_view.items(), key=lambda kv: kv[1]["score"])[0]
    return {
        "total": total,
        "silhouetteIoU": round(avg_iou * 100.0, 1),
        "colorMatch": round(avg_col * 100.0, 1),
        "edgeMatch": round(avg_edge * 100.0, 1),
        "pbrAndTopology": round(pbr_pts, 1),
        "aoBaked": ao_baked,
        "weakestView": weakest,
        "perView": per_view,
        "diffSheetPath": diff_sheet_str,
        "compareSheetPath": compare_sheet_str,
        "perViewComparePaths": per_view_compare_paths,
    }


def _summarize_asset(rec: dict[str, Any], detail: str) -> dict[str, Any]:
    if detail == "full":
        return rec
    out = {
        "id": rec.get("id"),
        "name": rec.get("name"),
        "source": rec.get("source"),
        "category": rec.get("category"),
        "tags": rec.get("tags") or [],
        "size": rec.get("size"),
        "parentId": rec.get("parentId"),
    }
    if rec.get("projectId"):
        out["projectId"] = rec["projectId"]
    return out


def _summarize_audio(rec: dict[str, Any], detail: str) -> dict[str, Any]:
    if detail == "full":
        return rec
    compact = {
        "id": rec.get("id"),
        "name": rec.get("name"),
        "category": rec.get("category"),
        "durationSec": rec.get("durationSec"),
        "url": rec.get("url"),
        "soundClass": rec.get("soundClass") or None,
        "engine": rec.get("engine"),
        "source": rec.get("source"),
        "projectId": rec.get("projectId"),
        "gatePass": (rec.get("gate") or {}).get("pass"),
        "gateFailures": [f.get("code") for f in (rec.get("gate") or {}).get("failures") or []] or None,
        "warnings": rec.get("warnings") or None,
        "prompt": (rec.get("prompt") or "")[:120],
    }
    return {k: v for k, v in compact.items() if v is not None}


def _summarize_motion_preset(rec: dict[str, Any], detail: str) -> dict[str, Any]:
    if detail == "full":
        return rec
    return {
        "id": rec.get("id"),
        "name": rec.get("name"),
        "category": rec.get("category"),
        "durationSec": rec.get("duration"),
        "loop": bool(rec.get("loop")),
        "tags": (rec.get("tags") or [])[:5],
        "tagLabels": (rec.get("tagLabels") or [])[:5],
    }


def _summarize_texture(tex: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(tex, dict):
        return None
    out = {k: v for k, v in tex.items() if k != "url"}
    url = tex.get("url")
    if isinstance(url, str) and not url.startswith("data:"):
        out["url"] = url
    return out


def _sanitize_job(job: dict[str, Any]) -> dict[str, Any]:
    """Strip large base64 data URLs from command job results to prevent token bombs."""
    if not isinstance(job, dict):
        return job
    copy_job = dict(job)
    res = copy_job.get("result")
    if isinstance(res, dict):
        from . import scenes

        res = scenes.redact_paid_vfx(res)
        res_copy = dict(res)
        for key in ("screenshotBase64", "imageDataUrl"):
            if isinstance(res_copy.get(key), str) and len(res_copy[key]) > 256:
                res_copy[key] = "<redacted-image-payload>"
        data = res_copy.get("data")
        if isinstance(data, dict):
            data_copy = dict(data)
            for key in ("screenshotBase64", "imageDataUrl"):
                if isinstance(data_copy.get(key), str) and len(data_copy[key]) > 256:
                    data_copy[key] = "<redacted-image-payload>"
            res_copy["data"] = data_copy
        copy_job["result"] = res_copy
    return copy_job


def _command_envelope(
    tool: str,
    action: str,
    job: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
    next_hint: str | None = None,
) -> dict[str, Any]:
    clean_job = _sanitize_job(job)
    status = str(clean_job.get("status") or "")
    res = clean_job.get("result") if isinstance(clean_job.get("result"), dict) else {}
    if status in ("failed", "outcome_unknown") or res.get("ok") is False:
        err_msg = str(res.get("error") or clean_job.get("error") or f"Workspace command ended with status '{status}'")
        err_code = str(res.get("code") or ("WORKSPACE_OUTCOME_UNKNOWN" if status == "outcome_unknown" else "WORKSPACE_COMMAND_FAILED"))
        out = _err(tool, action, err_code, err_msg, "Check desktop UI connection and item IDs.")
        out["data"] = {**(extra or {}), "job": clean_job}
        return out
    payload = {**(extra or {}), "job": clean_job}
    hint = next_hint
    if status in ("queued", "dispatched") and not hint:
        hint = f"Desktop UI pending; poll studio_info(action='command_status', command_id='{clean_job.get('id')}')."
    return _ok(tool, action, payload, next_hint=hint)


def _summarize_scene(rec: dict[str, Any], detail: str) -> dict[str, Any]:
    if detail == "full":
        return rec
    scene_obj = rec.get("scene") if isinstance(rec.get("scene"), dict) else {}
    out = {
        "id": rec.get("id"),
        "name": rec.get("name"),
        "description": rec.get("description") or "",
        "updatedAt": rec.get("updatedAt"),
        "actorCount": len(scene_obj.get("actors") or []) if scene_obj else rec.get("actorCount"),
        "vfxCount": len(scene_obj.get("items") or []) if scene_obj else rec.get("vfxCount"),
        "audioCount": len(scene_obj.get("audioClips") or []) if scene_obj else rec.get("audioCount"),
    }
    if rec.get("projectId"):
        out["projectId"] = rec["projectId"]
    return out


def _check_params(params: dict[str, Any], *allowed: str, field: str = "params") -> None:
    """Refuse the names an action does not read, before it does anything: a misspelled or retired name must not be
    taken for "not given"."""
    unknown = sorted(str(key) for key in params if key not in allowed)
    if unknown:
        raise Problem(422, f"Unknown {field}: {', '.join(unknown)}; allowed: {', '.join(allowed) or 'none'}",
                      code="UNKNOWN_FIELD", extra={"where": field, "fields": unknown})


def _require_str(value: str | None, field_name: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise Problem(422, f"Missing required parameter: {field_name}")
    return cleaned


def create_compact_mcp(
    store: Store,
    *,
    activity_log: McpActivityLog | None = None,
    streamable_http_path: str = "/mcp",
    stateless_http: bool = False,
) -> FastMCP:
    """Create the compact MCP server (Streamable HTTP + stdio)."""
    from .presets import store as preset_store
    from .vfx import gas

    # The vfx tool opens cloud presets through the preset store, which serves one store per process: this one (as
    # create_app does for the HTTP routes), so a server built on its own never reads another store's account.
    # Simulated gas is kept the same way.
    preset_store.attach(store)
    gas.attach(store.root)
    telemetry = activity_log or McpActivityLog()

    instructions = (
        "AssetStudio is a local game-asset workstation controlled via 11 tools: "
        "studio_info, assets, model_3d, motion, character_assembly, vfx, sfx, ui, scene, frame_notes, provider_browser. "
        "For a single concept image with multiple functional parts, start by decomposing it into components with model_3d(component_views, params={'ref_image_path':'...','target_length':<longest side in metres>}) before geometry: group details by functional and spatial relationships, reuse symmetric parts with mirror_of, and generate an isolated 2x2 four-view sheet per unique component (via AssetStudio's configured image API key / Image MCP extension, or your own image generation tool passed via sheet_path). Review each sheet before build_game_asset(component_set_id). For a single-body / whole-turnaround workflow, use model_3d(create_asset) with params.reference, then asset_views, asset_preview and asset_deliver. "
        "Every tool takes `action` and returns {ok, schemaVersion, tool, action, data, nextHint|error}. "
        "Read resource `assetstudio://guide` for workflows and `assetstudio://catalog/summary` for live counts."
    )

    server = FastMCP(
        "AssetStudio",
        instructions=instructions,
        streamable_http_path=streamable_http_path,
        stateless_http=stateless_http,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    server._activity_log = telemetry  # type: ignore[attr-defined]
    skill_tracker = agent_skills.SkillDeliveryTracker(store=store)
    server._skill_tracker = skill_tracker  # type: ignore[attr-defined]

    async def _run_command(command: dict[str, Any], ident: str | None = None, wait_seconds: float = 8.0) -> dict[str, Any]:
        cid = ident or uuid.uuid4().hex
        result = store.submit(cid, command)
        end = time.monotonic() + max(0.0, min(float(wait_seconds), 30.0))
        while result["status"] in ("queued", "dispatched") and time.monotonic() < end:
            await asyncio.sleep(0.08)
            result = store.job(cid)
        # What a turn did in the open workspace: the placed effect it added or changed, or the workspace as a whole.
        done = result.get("result") if isinstance(result.get("result"), dict) else {}
        if done.get("ok") and str(command["type"]) in WORKSPACE_EDITS:
            data = done.get("data") if isinstance(done.get("data"), dict) else {}
            place = workspace_of(command)
            if str(command["type"]) in {"item.add", "item.update", "item.duplicate"}:
                await asyncio.to_thread(turn_work.note, store, f"{place}_item", str(data.get("id") or command.get("id") or ""))
            await asyncio.to_thread(turn_work.note, store, "workspace", place)
        return result

    _READ_ONLY_ACTIONS = {
        "overview", "status", "editor_updates", "providers", "ai_providers", "workspace_state",
        "command_status", "list", "get", "history", "list_presets",
        "task_get", "list_library", "list_saved", "get_saved",
        "list_projects", "get_state", "list_templates", "list_icons", "wait_open",
        "reference_check", "fidelity_score", "concept_status", "reference_parts", "reference_outline",
    }

    def _shape_worker() -> bool:
        from .agent_cli import workflow_work_dir
        folder = workflow_work_dir(store)
        return bool(folder and folder.parent.parent.name == "shape")

    def _run_blender(script: str, args: list[Any], **options: Any) -> str:
        """`blender.run` for an agent, which reads English whatever the language of the app."""
        with use_locale("en"):
            return blender.run(bridge_scripts() / script, args, store=store, **options)

    async def _dispatch(tool_name: str, action: str, fn, *, skill_ctx: dict[str, Any] | None = None) -> dict[str, Any]:
        t0 = time.monotonic()
        cinfo = MCP_CLIENT_INFO.get()
        cip = str(cinfo.get("ip") or "127.0.0.1")
        is_remote = bool(cinfo.get("isRemote"))
        source = str(cinfo.get("source") or "local")
        req_scope = str(cinfo.get("scope") or "all")
        turn_id = str(cinfo.get("turnId") or "").strip()
        client_rec = telemetry.touch_client(
            session_id=str(cinfo.get("sessionId") or ""),
            client_name=str(cinfo.get("clientName") or ""),
            client_version=str(cinfo.get("clientVersion") or ""),
            user_agent=str(cinfo.get("userAgent") or ""),
            client_ip=cip,
            is_remote=is_remote,
            source=source,
            scope=req_scope,
            turn_id=turn_id,
            count_tool_call=True,
        )
        client_name = str(client_rec.get("name") or "")
        allowed = allowed_tools_for_scope(req_scope)
        if _shape_worker() and (tool_name, action) != ("model_3d", "blender_build"):
            return _err(tool_name, action, "TOOL_OUT_OF_SCOPE", "This step only builds the assigned part.")
        if allowed is not None and tool_name not in allowed:
            denied = _err(
                tool_name,
                action,
                "TOOL_OUT_OF_SCOPE",
                f"Tool '{tool_name}' is outside the active MCP scope '{req_scope}'.",
            )
            sref, sinlined, sjob = skill_tracker.attach(tool_name, action, denied, cinfo)
            if sref:
                telemetry.record_skill(sjob, sref, mode="delivered", inlined=sinlined, tool=tool_name, action=action)
            return denied
        call_id = telemetry.begin(
            tool=tool_name,
            action=action,
            client_ip=cip,
            is_remote=is_remote,
            source=source,
            client_name=client_name,
        )
        if turn_id:
            from . import agent_cli

            agent_cli.append_turn_event(
                turn_id,
                "tool",
                f"{tool_name} · {action} …",
                tool=f"{tool_name}.{action}",
                ok=None,
            )
        mutating = action not in _READ_ONLY_ACTIONS
        try:
            with turn_work.use(turn_id):
                res = fn()
                if asyncio.iscoroutine(res):
                    res = await res
            elapsed = (time.monotonic() - t0) * 1000.0
            ok = bool(res.get("ok", True)) if isinstance(res, dict) else True
            sref, sinlined, sjob = ((None, False, "") if _shape_worker() else
                                    skill_tracker.attach(tool_name, action, res, cinfo, ctx=skill_ctx))
            if sref:
                telemetry.record_skill(sjob, sref, mode="delivered", inlined=sinlined, tool=tool_name, action=action)
            err_msg = None
            if not ok and isinstance(res, dict) and isinstance(res.get("error"), dict):
                err_msg = str(res["error"].get("message") or "")
            asset_id = _extract_asset_id(tool_name, action, res)
            asset_name = _extract_asset_name(res)
            if turn_id:
                from . import agent_cli

                detail = f" ({asset_name or asset_id})" if (asset_name or asset_id) else (f" · {err_msg[:120]}" if err_msg else "")
                agent_cli.append_turn_event(
                    turn_id,
                    "tool",
                    f"{tool_name} · {action}{detail}",
                    tool=f"{tool_name}.{action}",
                    ok=ok,
                )
            telemetry.finish(
                call_id,
                tool=tool_name,
                action=action,
                ok=ok,
                duration_ms=elapsed,
                summary=str((res.get("nextHint") or "") if isinstance(res, dict) else ""),
                error=err_msg,
                asset_id=asset_id,
                asset_name=asset_name,
                client_ip=cip,
                is_remote=is_remote,
                source=source,
                client_name=client_name,
                mutating=mutating,
                skill_delivered=sref,
                skill_inlined=sinlined if sref else None,
                job_key=sjob,
            )
            return res
        except Problem as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            recovery = {
                "AUTH_REQUIRED": "Sign in to an AssetStudio account and retry.",
                "ONLINE_REQUIRED": "Paid content requires an active internet connection; reconnect and retry.",
                "NOT_ENTITLED": "Active Commercial subscription required (plus one-time credit unlock if priced); check Plans & Credits.",
                "OFFLINE_NOT_CACHED": "Connect to the internet to download this free preset.",
                "LICENCE_EXPIRED": "Reconnect and sync the account licence in Settings.",
            }.get(exc.code or "", None if exc.code else "Verify asset IDs and required parameters.")
            err_res = _err(tool_name, action, f"HTTP_{exc.status}", str(exc), recovery)
            if exc.code or exc.extra:
                # The stable code of the failure (AUTH_REQUIRED, NOT_ENTITLED, ONLINE_REQUIRED, OFFLINE_NOT_CACHED, ...) with its data.
                err_res["error"]["details"] = {**({"code": exc.code} if exc.code else {}), **exc.extra}
            sref, sinlined, sjob = skill_tracker.attach(tool_name, action, err_res, cinfo)
            if sref:
                telemetry.record_skill(sjob, sref, mode="delivered", inlined=sinlined, tool=tool_name, action=action)
            if turn_id:
                from . import agent_cli

                agent_cli.append_turn_event(
                    turn_id,
                    "tool",
                    f"{tool_name} · {action} · {str(exc)[:140]}",
                    tool=f"{tool_name}.{action}",
                    ok=False,
                )
            telemetry.finish(
                call_id,
                tool=tool_name,
                action=action,
                ok=False,
                duration_ms=elapsed,
                error=str(exc),
                client_ip=cip,
                is_remote=is_remote,
                source=source,
                client_name=client_name,
                mutating=mutating,
                skill_delivered=sref,
                skill_inlined=sinlined if sref else None,
                job_key=sjob,
            )
            return err_res
        except ValueError as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            err_res = _err(tool_name, action, "INVALID_ARGUMENT", str(exc), "Check tool action and parameter values.")
            sref, sinlined, sjob = skill_tracker.attach(tool_name, action, err_res, cinfo)
            if sref:
                telemetry.record_skill(sjob, sref, mode="delivered", inlined=sinlined, tool=tool_name, action=action)
            if turn_id:
                from . import agent_cli

                agent_cli.append_turn_event(
                    turn_id,
                    "tool",
                    f"{tool_name} · {action} · {str(exc)[:140]}",
                    tool=f"{tool_name}.{action}",
                    ok=False,
                )
            telemetry.finish(
                call_id,
                tool=tool_name,
                action=action,
                ok=False,
                duration_ms=elapsed,
                error=str(exc),
                client_ip=cip,
                is_remote=is_remote,
                source=source,
                client_name=client_name,
                mutating=mutating,
                skill_delivered=sref,
                skill_inlined=sinlined if sref else None,
                job_key=sjob,
            )
            return err_res
        except Exception as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            # An agent corrects its script from Blender's log.
            text = exc.detail if isinstance(exc, blender.BlenderError) else str(exc)
            if tool_name == "model_3d" and action in ("asset_preview", "blender_build") and "Expected a unique ASCII node name:" in text:
                err_res = _err(tool_name, action, "INVALID_PART_NAME", text,
                               "Use unique names matching [A-Za-z_][A-Za-z0-9_]* ignoring case. Replace minus signs, spaces and punctuation. Match inventory keys to the corrected names and retry the same job.")
            else:
                err_res = _err(tool_name, action, "EXECUTION_ERROR", text, "Check local service status via studio_info(action='status').")
            sref, sinlined, sjob = skill_tracker.attach(tool_name, action, err_res, cinfo)
            if sref:
                telemetry.record_skill(sjob, sref, mode="delivered", inlined=sinlined, tool=tool_name, action=action)
            if turn_id:
                from . import agent_cli

                agent_cli.append_turn_event(
                    turn_id,
                    "tool",
                    f"{tool_name} · {action} · {str(exc)[:140]}",
                    tool=f"{tool_name}.{action}",
                    ok=False,
                )
            telemetry.finish(
                call_id,
                tool=tool_name,
                action=action,
                ok=False,
                duration_ms=elapsed,
                error=str(exc),
                client_ip=cip,
                is_remote=is_remote,
                source=source,
                client_name=client_name,
                mutating=mutating,
                skill_delivered=sref,
                skill_inlined=sinlined if sref else None,
                job_key=sjob,
            )
            return err_res

    # -----------------------------------------------------------------------
    # MCP Resources (Progressive Discovery)
    # -----------------------------------------------------------------------

    @server.resource("assetstudio://guide")
    def resource_guide() -> str:
        """Concise guide to AssetStudio's MCP domain tools and end-to-end pipelines."""
        from . import concept_guide
        return (
            "# AssetStudio MCP Guide (11 Domain Tools)\n\n"
            "Networking: by default the service binds to 127.0.0.1 only (on Windows this avoids a firewall prompt on first start). "
            "Remote MCP is off by default; when switched on in MCP Hub, a separate /mcp-only listener binds to Tailscale (and optional LAN) addresses with header Bearer token auth, and on Windows the firewall prompt appears only when remote access is switched on.\n\n"
            "Single concept: " + concept_guide.WORKFLOW_ADVICE + " See assetstudio://concept-guide and assetstudio://single-concept. "
            "Multipart default: model_3d(action='component_views',params={'ref_image_path':'C:/art/concept.png','target_length':1.5}) or ref_4view_path; target_length is the object's longest side in metres. Whole turnaround: model_3d(action='create_asset',params={'reference':'C:/art/concept.png','quality':'balanced'}). "
            "Inspect sourceViews and read assetstudio://component-views. Use your vision to name functional components before any geometry. "
            "Choose assemblies from the actual structure and reuse requirements. Use mirror_of for identical symmetric parts and preserve_nodes for separate pivots within a group. "
            "Supply each part's label, description, details list and placement. Generate an isolated 2x2 sheet per unique component via AssetStudio's configured image extension (API key or custom Image MCP) or pass your own image tool's output via sheet_path. "
            "Submit per-view and per-detail findings via component_views before build_game_asset with params.component_set_id. "
            "Never treat colour clusters, a crop or splits of the whole mesh as finished component drawings.\n"
            "For a single indivisible concept use model_3d(action='concept_views', params={'ref_image_path':'C:/art/concept.png','material_plan':{'metallic':0.8,'roughness':0.4}}): "
            "metallic and roughness (0..1) are your reading of the concept's surface and are required. "
            "The configured image model redraws the concept as front, right and top views (the views are its inference). Without an image channel the call is refused: tell the user to set one up in AI Channels. "
            "Optional params.category (small_prop, medium_prop, large_prop, character, vehicle or architecture) with params.platform ('pc' or 'mobile') checks the result against that triangle budget. "
            "Poll concept_status with job_id=data.id. At review, show the user viewPaths, conceptWarnings, and measured parts. "
            "Only after user approval call concept_approve with job_id and optional params.replacements (view names to local paths). "
            "A failed job is run again with concept_views and its job_id, once the cause in data.error is dealt with. Completed jobs contain assetId and path.\n"
            "Game package: model_3d(action='build_game_asset', params={'ref_4view_path':'C:/art/sheet.png','budget':8000,'max_passes':3}). "
            "Also accepts views or existing static GLB by asset_id/source_glb_path. Optional category, platform=pc|mobile for triangle budget. "
            "Automatic passes try geometric separation and per-component pivots. Inspect components and structure. Use method=part_hull to require separated solids from orthographic views. "
            "For flat translation-only named meshes engineBundlePath includes three GLBs and Unity/UE assembly scripts. "
            "Returns best LOD0 from up to three comparisons, masterPath, bundlePath, diagnostic renders and reportPath. Unknown scores are null. "
            "Offline: model_3d(action='reconstruct', params={'ref_4view_path':'C:/art/sheet.png','target_length':1.5,'material_plan':{'metallic':0.8,'roughness':0.4}}) "
            "or params.views with front/right/top file paths. Sheet layout: iso, top / front, right. "
            "Auto tries paired parts on supported symmetric hard-surface shapes. Check audit.method and audit.delivery for final projections, texture coverage and pivots. "
            "Recheck any GLB with model_3d(action='delivery_audit', asset_id=id, params={'ref_4view_path':sheet,'expected_parts':5}). "
            "For custom parts, assign local origins and set preserve_parts=true in blender_build or blender_session bake_export. Only source_glb_path preserves original bytes. "
            "Then scene(action='compose', params={'assetIds':[id], 'audioIds':[], 'vfxIds':[], 'target':'godot'}) "
            "creates a new scene and engine bundle without a viewport. Omit target for save only.\n\n"
            "1. `studio_info`: overview, status, editor_updates, providers, ai_providers, set_view, workspace_state, workspace_command, command_status\n"
            "2. `assets`: list (paginated), get, import_glb, history, tag, delete, publish (blender/godot/unity/unreal), deliveries (versions of a model already in a Godot/Unity/Unreal project)\n"
            "3. `model_3d`: list_presets, generate_builtin, generate_variant, generate_model, inspect, refine, task_get/start/update/complete/fail, "
            "blueprint_analyze, reference_check, fidelity_score, blender_session (op: init/exec/capture/voxel_carve/topo_optimize/topo_audit/silhouette_fit/auto_refine_loop/bake_export ...)\n"
            "   Model and motion presets come from the account's cloud catalogue. list_presets shows access "
            "(granted, plan, credits) and state; paid presets require Commercial subscription and online access. Unavailable presets fail with AUTH_REQUIRED, NOT_ENTITLED, ONLINE_REQUIRED, OFFLINE_NOT_CACHED or LICENCE_EXPIRED: tell the user, do not retry.\n"
            "4. `motion`: list_presets, generate_preset, keyframe_build, import_mocap, extract_video, retarget, apply_hand_pose, stylize, mirror, trim_loop, blend_layers, sequence, pack_clips, export_pack, analyze, get_doc, commit_doc, edit_joint, propose_rig, bind_rig, get_rig_map, update_rig_map, diagnose_rig, repair_rig, audit_quality\n"
            "5. `character_assembly`: list, save, delete, bake\n"
            "6. `vfx`: list_presets, contract, check, plan, add_to_scene, update_item, unlock_preset, generate_texture, set_texture\n"
            "vfx(plan) designs from a brief and optional reference pictures with the configured model; with params.graph and "
            "params.revision it changes that design. To write a design yourself get the format with contract and check it with "
            "check. Pass the returned spec unchanged to add_to_scene. Read assetstudio-vfx/design first.\n"
            "7. `sfx`: status, list_classes, list_library, synthesize (by sound class or description; recipes and sample layering, mastered and gated), auto_foley (cue plan; unfilled cues marked), import_audio, master_audio, delete_audio\n"
            "8. `scene`: list_saved, get_saved, save, load, delete, add_actor, add_audio, bind_vfx_socket, bind_vfx_points, seek_timeline, capture_viewport, set_environment, set_camera, ai_frame_edit, export_bundle\n"
            "9. `frame_notes`: list, add, update_progress, delete, wait_open (supports scope='vfx'|'scene')\n"
            "10. `provider_browser`: open, snapshot, act, generate_web (Tripo / Meshy browser automation)\n"
            "11. `ui`: state, create_project, batch_design, export\n\n"
            "4-view agent modeling workflow: 1) model_3d(task_get) (or task_start) to claim task, budgets, and initial skills (`INDEX.md` + `read-and-split.md`). "
            "2) Start a single concept with create_asset and follow nextHint. For isolated component sheets use component_views. reference_check, reference_parts and reference_outline provide measurements only. "
            "3) blender_session(op='voxel_carve', sdf_smooth_sigma=0) for overall hull, then build clean parts with extrude_outline / revolve_outline / loft_sections / intersect_outlines / hull_section / envelope_check / exec. "
            "4) blender_session(op='fit_iso_camera') ONCE, then iterate up to 10 rounds via op='audit_diff' + task_update (construction views are recorded automatically in construction.json; overallScore scores only held-out iso view; pass when iso >= 90 and orthoGeometry >= min(90, ceiling - 2)). "
            "5) blender_session(op='deliver') for budget-checked quad LOD0, LOD1-LOD3, colliders, engine texture packing, multi-format export + re-import verification, then task_complete. Read skills via `assetstudio://skills/<name>` or `studio_info(action='skill', params={'name': '<name>'})`.\n"
            "Typical pipeline: model_3d -> motion(retarget) -> character_assembly(bake) -> vfx(plan/add_to_scene) -> sfx(synthesize/auto_foley) -> scene(add_actor/add_audio/bind_vfx_socket/capture_viewport/export_bundle).\n"
        )

    def _read_skill_recorded(skill_name: str, chapter: str | None = None, *, job_hint: str | None = None, source_tool: str = "resource") -> tuple[str, str, str, str]:
        canon, sid, cid, content = agent_skills.read_skill(skill_name, chapter=chapter, store=store, record_lesson_delivery=True)
        cinfo = MCP_CLIENT_INFO.get()
        jkey = f"job:{job_hint.strip()}" if (job_hint and job_hint.strip()) else agent_skills.extract_job_key(source_tool, "skill", None, cinfo)
        telemetry.record_skill(jkey, canon, mode="requested", inlined=True, tool=source_tool, action="skill")
        return canon, sid, cid, content

    @server.resource("assetstudio://skills/{name}")
    def resource_modeling_skill(name: str) -> str:
        """Read a built-in AssetStudio skill or legacy modeling chapter by name (e.g. assetstudio-modeling, assetstudio-vfx, materials)."""
        _, _, _, content = _read_skill_recorded(name)
        return content

    @server.resource("assetstudio://skills/{skill}/{chapter}")
    def resource_skill_chapter(skill: str, chapter: str) -> str:
        """Read a specific chapter or reference table inside an AssetStudio skill (e.g. assetstudio-modeling/reference-kernel)."""
        _, _, _, content = _read_skill_recorded(skill, chapter=chapter)
        return content

    @server.resource("assetstudio://catalog/summary")
    def resource_catalog_summary() -> str:
        """Live summary counts across models, motions, VFX, SFX, and saved scenes."""
        from . import assemblies, projects

        proj_state = projects.list_projects(store)
        active_proj = next((p for p in proj_state["projects"] if p["id"] == proj_state["activeProjectId"]), None)
        summary = {
            "activeProject": (
                {
                    "id": active_proj["id"],
                    "name": active_proj["name"],
                    "brief": active_proj["settings"].get("brief", ""),
                    "targetEngine": active_proj["settings"].get("targetEngine", ""),
                    "platform": active_proj["settings"].get("platform", ""),
                }
                if active_proj
                else None
            ),
            "archivedGlbAssets": len(store.list_assets()),
            "builtinModelPresets": len(library.rows("model")),
            "builtinMotionPresets": len(library.rows("motion")),
            "vfxPresets": len(library.rows("vfx")),
            "sfxSoundClasses": len(sfx_engine.list_sound_classes()["classes"]),
            "archivedAudioClips": len(sfx_engine.list_audio(store)),
            "savedAssemblies": len(assemblies.list_assemblies(store)),
            "savedScenes": len(scenes.list_scenes(store)),
            "openFrameNotes": len(frame_notes.list_notes(store, status="open")),
            "sfxEngine": sfx_engine.get_sfx_engine_status(store),
        }
        return json.dumps(summary, ensure_ascii=False, indent=2)

    # -----------------------------------------------------------------------
    # 1. studio_info
    # -----------------------------------------------------------------------

    @server.tool()
    async def studio_media(
        kind: Literal["image", "video"],
        prompt: str,
        seconds: int = 6,
        attachments: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Generate one requested original image or reference video via the studio's global settings.
        Only available in an active local workshop turn. Use returned path directly with the workshop
        tools. Image references are optional uploaded attachments [{path: ...}]. Video is text-only,
        4, 6 or 8 seconds. Do not choose a provider or retry a failed paid submission with a new prompt.
        """
        from .media import workshop

        async def run():
            output = await asyncio.to_thread(
                workshop, store, MCP_CLIENT_INFO.get(), kind, prompt, seconds=seconds, attachments=attachments)
            return _ok("studio_media", kind, output)

        return await _dispatch("studio_media", kind, run)

    @server.tool()
    async def studio_info(
        action: Literal[
            "overview",
            "status",
            "editor_updates",
            "providers",
            "ai_providers",
            "set_view",
            "workspace_state",
            "workspace_command",
            "command_status",
            "broadcast_progress",
            "request_review",
            "review_status",
            "skill",
            "skill_lesson",
        ] = "overview",
        tab: Literal["models", "motion", "vfx", "sfx", "ui", "director"] | None = None,
        director_mode: Literal["normal", "immersive", "split"] | None = None,
        command_id: str | None = None,
        command: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        wait_seconds: float = 8.0,
    ) -> dict[str, Any]:
        """Inspect studio runtime state, active project brief, configured providers, and built-in skills, or coordinate the live desktop UI.
        Use at session start to read the project brief/target engine, check installed editors or AI channels, load skills, or show a user review card. Do not use to create or edit 3D, motion, VFX, SFX, UI, or scene assets; use their workshop tools instead.
        Actions: overview (active project brief, projects, live asset counts), status (Blender/local runtime health), editor_updates (installed vs latest editor versions), providers (3D web/API providers), ai_providers (configured image/LLM channels), set_view (switch desktop tab/director mode), workspace_state (live UI state), workspace_command (raw UI command when no typed tool fits), command_status (poll command id), broadcast_progress (show live step in UI), request_review (open user approval card with images), review_status (poll user decision), skill (list all skills or read one skill/chapter by params.name), skill_lesson (record a short local lesson in params: skill, chapter, situation, lesson, optional job_id).
        Skill: assetstudio-project-brief."""
        async def _run():
            if action == "overview":
                from . import assemblies, projects
                proj_state = projects.list_projects(store)
                active_proj = next((p for p in proj_state["projects"] if p["id"] == proj_state["activeProjectId"]), None)
                return _ok(
                    "studio_info", action,
                    {
                        "schemaVersion": SCHEMA_VERSION,
                        "activeProject": (
                            {
                                "id": active_proj["id"],
                                "name": active_proj["name"],
                                "brief": active_proj["settings"].get("brief", ""),
                                "targetEngine": active_proj["settings"].get("targetEngine", ""),
                                "platform": active_proj["settings"].get("platform", ""),
                            }
                            if active_proj
                            else None
                        ),
                        "projects": [
                            {
                                "id": p["id"],
                                "name": p["name"],
                                "active": p["active"],
                                "archived": p["archived"],
                                "brief": p["settings"].get("brief", ""),
                                "counts": p["counts"],
                            }
                            for p in proj_state["projects"]
                        ],
                        "domains": [
                            "studio_info", "assets", "model_3d", "motion", "character_assembly",
                            "vfx", "sfx", "ui", "scene", "frame_notes", "provider_browser",
                        ],
                        "counts": {
                            "assets": len(store.list_assets()),
                            "audio": len(sfx_engine.list_audio(store)),
                            "scenes": len(scenes.list_scenes(store)),
                            "assemblies": len(assemblies.list_assemblies(store)),
                            "modelPresets": len(library.rows("model")),
                            "motionPresets": len(library.rows("motion")),
                            "vfxPresets": len(library.rows("vfx")),
                            "sfxSoundClasses": len(sfx_engine.list_sound_classes()["classes"]),
                            "uiTemplates": len(ui_vector.UI_TEMPLATES),
                        },
                        "sfxEngine": sfx_engine.get_sfx_engine_status(store),
                    },
                    next_hint="Use assets(action='list'), sfx(action='list_classes'), or scene(action='list_saved') to browse.",
                )
            if action == "status":
                from .production import get_production_status
                return _ok("studio_info", action, await asyncio.to_thread(get_production_status, store))
            if action == "editor_updates":
                # Read-only: installed / latest / supported range for Blender, Godot, Unity, Unreal. Installing is UI/HTTP only.
                from .editor_updates import get_update_status
                refresh = bool((params or {}).get("refresh"))
                return _ok(
                    "studio_info", action,
                    {"editors": await asyncio.to_thread(lambda: get_update_status(store, check=True, force=refresh))},
                    next_hint="Updates are user-triggered in the desktop app (设置 > 运行环境); params.refresh=true bypasses the 12h cache.",
                )
            if action == "skill":
                sp = dict(params or {})
                sname = str(sp.get("name") or "").strip()
                schapter = str(sp.get("chapter") or "").strip() or None
                jhint = str(sp.get("job_id") or "").strip() or None
                if not sname or sname.lower() == "list" or sp.get("list") is True:
                    return _ok("studio_info", action, {"skills": agent_skills.list_skills(store=store)})
                canon, sid, cid, content = _read_skill_recorded(sname, chapter=schapter, job_hint=jhint, source_tool="studio_info")
                return _ok("studio_info", action, {"name": canon, "skill": sid, "chapter": cid, "content": content})
            if action == "skill_lesson":
                cinfo = MCP_CLIENT_INFO.get()
                cname = str(cinfo.get("clientName") or "").strip() or "agent"
                saved = agent_skills.record_lesson_from_mcp(store, params, client_name=cname, activity_log=telemetry)
                return _ok("studio_info", action, {"lesson": saved})
            if action == "providers":
                from . import providers
                return _ok("studio_info", action, {"providers": providers.list_providers(store)})
            if action == "ai_providers":
                from . import ai_keys
                return _ok("studio_info", action, ai_keys.list_ai_providers(store))
            if action == "set_view":
                cmd: dict[str, Any] = {"type": "workspace.view"}
                if tab is not None:
                    cmd["tab"] = tab
                if director_mode is not None:
                    cmd["directorMode"] = director_mode
                job = await _run_command(cmd, wait_seconds=wait_seconds)
                return _command_envelope("studio_info", action, job)
            if action == "workspace_state":
                job = await _run_command({"type": "workspace.read"}, wait_seconds=wait_seconds)
                return _command_envelope("studio_info", action, job)
            if action == "workspace_command":
                if not isinstance(command, dict) or not command.get("type"):
                    raise Problem(422, "command must be an object with a 'type' field")
                job = await _run_command(command, ident=command_id, wait_seconds=wait_seconds)
                return _command_envelope("studio_info", action, job)
            if action == "command_status":
                cid = _require_str(command_id, "command_id")
                return _ok("studio_info", action, _sanitize_job(store.job(cid)))
            if action == "broadcast_progress":
                payload = dict(command or {})
                cinfo = MCP_CLIENT_INFO.get()
                rec = telemetry.publish_step(
                    stage=str(payload.get("stage") or "MCP 构建直播"),
                    message=str(payload.get("message") or ""),
                    progress=payload.get("progress"),
                    target_tab=str(payload.get("tab") or tab or "models"),
                    asset_id=str(payload["assetId"]) if payload.get("assetId") else None,
                    done=bool(payload.get("done", False)),
                    client_ip=str(cinfo.get("ip") or "127.0.0.1"),
                    is_remote=bool(cinfo.get("isRemote")),
                    source=str(cinfo.get("source") or "local"),
                )
                return _ok("studio_info", action, {"broadcast": rec})
            if action == "request_review":
                payload = dict(command or {})
                cinfo = MCP_CLIENT_INFO.get()
                title = str(payload.get("title") or "MCP 阶段成果审核确认")
                description = str(payload.get("description") or "请检查下方预览图后确认是否继续下一步。")
                raw_images = payload.get("images") if isinstance(payload.get("images"), list) else []
                review_root = store.root / "mcp_reviews"
                review_root.mkdir(parents=True, exist_ok=True)
                staged_imgs: list[dict[str, str]] = []
                batch_key = uuid.uuid4().hex[:10]
                batch_dir = review_root / batch_key
                batch_dir.mkdir(parents=True, exist_ok=True)
                for idx, item in enumerate(raw_images[:6]):
                    if not isinstance(item, dict):
                        continue
                    src = str(item.get("path") or "").strip()
                    label = str(item.get("label") or f"视图 {idx + 1}")[:80]
                    if not src:
                        continue
                    fp = Path(src).expanduser().resolve()
                    if not fp.is_file():
                        continue
                    ext = fp.suffix.lower() if fp.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
                    fn = f"img_{idx + 1}{ext}"
                    dst = batch_dir / fn
                    shutil.copy2(fp, dst)
                    dims = ""
                    try:
                        with Image.open(dst) as im:
                            dims = f"{im.width}×{im.height}"
                    except Exception as exc:
                        dst.unlink(missing_ok=True)
                        raise Problem(422, f"Invalid review image '{fp.name}': {exc}") from exc
                    staged_imgs.append(
                        {
                            "label": label,
                            "dims": dims,
                            "url": f"/mcp/review-media/{batch_key}/{fn}",
                        }
                    )
                rec = telemetry.create_review(
                    title=title,
                    description=description,
                    images=staged_imgs,
                    options=payload.get("options"),
                    target_tab=str(payload.get("tab") or tab or "models"),
                    client_ip=str(cinfo.get("ip") or "127.0.0.1"),
                    is_remote=bool(cinfo.get("isRemote")),
                    source=str(cinfo.get("source") or "local"),
                )
                # Optionally block/await user click inside AssetStudio so caller resumes automatically!
                raw_wait = payload.get("waitSeconds")
                if raw_wait is None:
                    raw_wait = wait_seconds if wait_seconds is not None else (120.0 if payload.get("wait") else 0.0)
                auto_wait = max(0.0, min(600.0, float(raw_wait or 0.0)))
                if auto_wait > 0:
                    deadline = time.monotonic() + min(auto_wait, 600.0)
                    while time.monotonic() < deadline:
                        cur = telemetry.get_review(rec["id"])
                        if cur and cur.get("status") == "responded":
                            rec = cur
                            break
                        await asyncio.sleep(0.25)
                return _ok(
                    "studio_info",
                    action,
                    {"review": rec},
                    next_hint=(
                        f"User responded: {rec.get('selectedOption') or rec.get('decision')}"
                        if rec.get("status") == "responded"
                        else f"User review card is now open in AssetStudio UI. Call studio_info(action='review_status', command_id='{rec['id']}', wait_seconds=120) to auto-resume on click."
                    ),
                )
            if action == "review_status":
                rid = _require_str(command_id, "command_id")
                rec = telemetry.get_review(rid)
                if not rec:
                    raise Problem(404, f"Review request not found: {rid}")
                if rec.get("status") == "pending" and wait_seconds > 0:
                    deadline = time.monotonic() + min(float(wait_seconds), 600.0)
                    while time.monotonic() < deadline:
                        cur = telemetry.get_review(rid)
                        if cur and cur.get("status") == "responded":
                            rec = cur
                            break
                        await asyncio.sleep(0.25)
                return _ok("studio_info", action, {"review": rec})
            return _err("studio_info", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("studio_info", action, _run)

    # -----------------------------------------------------------------------
    # 2. assets
    # -----------------------------------------------------------------------

    @server.tool()
    async def assets(
        action: Literal["list", "get", "import_glb", "history", "tag", "delete", "publish", "deliveries"] = "list",
        asset_id: str | None = None,
        asset_ids: list[str] | None = None,
        path: str | None = None,
        source: Literal["local", "tripo", "meshy", "mcp"] | None = None,
        category: str | None = None,
        tag: str | None = None,
        query: str | None = None,
        project: str = "",
        name: str | None = None,
        tags: list[str] | None = None,
        target: Literal["blender", "godot", "unity", "unreal"] | None = None,
        project_path: str | None = None,
        open_engine: bool = False,
        replaces: str | None = None,
        detail: Literal["summary", "full"] = "summary",
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Manage stored GLB assets in the studio library and publish them into external game engines.
        Use to find existing models/motions, import a local GLB, inspect revision lineage, tag or delete entries, or export an asset into Blender, Godot, Unity, or Unreal. Do not use to generate or modify 3D geometry (use model_3d) or manage audio clips (use sfx).
        Actions: list (paginated library query filtered by category, tag, source, query, or project='all'|id), get (full metadata and local GLB path), import_glb (archive a local GLB file), history (revision chain for an asset), tag (rename or update category/tags), delete (remove one or more asset IDs), publish (export and wire asset into blender, godot, unity, or unreal project; unreal: project_path has to hold a .uproject and needs the editor on this computer, without project_path the result is a UE5 bundle to import by hand; except for blender, replaces=<delivered asset id> puts it in the place of that version and keeps the project's references), deliveries (target godot, unity or unreal: other versions of asset_id already in the project, usable as replaces).
        Skill: assetstudio-game-delivery."""
        async def _run():
            if action == "list":
                rows = store.list_assets(category=category, tag=tag, query=query, project=project)
                if source:
                    rows = [r for r in rows if r.get("source") == source]
                page = _paginate([_summarize_asset(r, detail) for r in rows], limit, offset)
                return _ok("assets", action, page)
            if action == "get":
                aid = _require_str(asset_id, "asset_id")
                asset_row = store.check_asset_access(aid)
                payload = {"asset": asset_row}
                if not asset_row.get("protected"):
                    payload["filePath"] = str(store.asset_path(aid))
                return _ok("assets", action, payload)
            if action == "import_glb":
                _confine_run_paths(store, {"filePath": path})
                src_path = _validate_local_file(path, "path")
                rec = await asyncio.to_thread(
                    store.import_path, src_path, source or "mcp", name=name, category=category, tags=tags
                )
                return _ok("assets", action, {"asset": _summarize_asset(rec, detail)})
            if action == "history":
                aid = _require_str(asset_id, "asset_id")
                return _ok("assets", action, {"revisions": store.history(aid)})
            if action == "tag":
                aid = _require_str(asset_id, "asset_id")
                updated = store.update_asset_meta(aid, name=name, category=category, tags=tags)
                return _ok("assets", action, {"asset": _summarize_asset(updated, detail)})
            if action == "delete":
                ids = list(asset_ids or ([] if not asset_id else [asset_id]))
                if not ids:
                    raise Problem(422, "Provide asset_id or asset_ids")
                return _ok("assets", action, store.delete_assets(ids))
            if action == "publish":
                from .publish import publish
                aid = _require_str(asset_id, "asset_id")
                tgt = target or "godot"
                from . import engine_projects

                engine_projects.require_approved(store, project_path)
                res = await asyncio.to_thread(publish, store, aid, tgt, project_path, open_engine=open_engine, replaces=replaces)
                return _ok("assets", action, res)
            if action == "deliveries":
                from . import engine_projects
                from .publish import deliveries

                aid = _require_str(asset_id, "asset_id")
                engine_projects.require_approved(store, project_path)
                found = await asyncio.to_thread(deliveries, store, aid, _require_str(target, "target"), project_path)
                return _ok("assets", action, found)
            return _err("assets", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("assets", action, _run)

    # -----------------------------------------------------------------------
    # 3. model_3d
    # -----------------------------------------------------------------------

    @server.resource("assetstudio://component-views")
    def component_view_guide() -> str:
        from .component_sheets import GUIDE
        return GUIDE

    @server.resource("assetstudio://concept-guide")
    def concept_guide_resource() -> str:
        from . import concept_guide
        return concept_guide.agent_guide()

    @server.resource("assetstudio://single-concept")
    def single_concept_guide() -> str:
        from .single_asset import GUIDE, START
        return START + "\n" + GUIDE

    @server.tool()
    async def model_3d(
        action: Literal[
            "concept_draft",
            "concept_check",
            "create_asset",
            "asset_views",
            "asset_preview",
            "asset_status",
            "asset_deliver",
            "component_views",
            "concept_views",
            "concept_status",
            "concept_approve",
            "reconstruct",
            "build_game_asset",
            "delivery_audit",
            "list_presets",
            "generate_builtin",
            "generate_variant",
            "generate_model",
            "blender_build",
            "blender_session",
            "blueprint_analyze",
            "reference_check",
            "reference_parts",
            "reference_outline",
            "task_get",
            "task_start",
            "task_update",
            "task_complete",
            "task_fail",
            "fidelity_score",
            "reference_to_3d",
            "assemble_components",
            "inspect",
            "joints",
            "refine",
        ] = "list_presets",
        asset_id: str | None = None,
        preset_id: str | None = None,
        prompt: str | None = None,
        operation: str | None = None,
        job_id: str | None = None,
        name: str | None = None,
        params: dict[str, Any] | None = None,
        detail: Literal["summary", "full"] = "summary",
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Create, measure, articulate, refine, audit, and deliver 3D game assets locally in Blender or via configured 3D providers.
        Use for concept checks/drafts, single-concept turnaround modeling, isolated component sheets, parametric modeling, rigid-part joints, and game-ready LOD/engine delivery. Do not use for skeletal character animation (use motion) or browser UI automation on Tripo/Meshy web pages (use provider_browser).
        Actions:
        - Concept: concept_draft (propose/poll user-approved concept images when none exists), concept_check (non-blocking quality check on a concept image).
        - Single-concept turnaround: create_asset (start job from one concept), asset_views (generate or ingest 4 orthographic drawings), asset_preview (build Blender script and score views/oblique/joints), asset_status (poll job and budget), asset_deliver (package and archive approved revision).
        - Part sheets & game package: component_views (plan, generate, and review isolated 2x2 sheets per assembly), build_game_asset (reconstruct/assemble LODs, colliders, engine bundles), reconstruct (offline 4-view/GLB mesh rebuild), delivery_audit (verify GLB parts, pivots, projections), assemble_components (modular Blender assembly).
        - Catalog and provider actions include list_presets/generate_builtin/generate_variant (cloud catalog models), generate_model (Meshy/Tripo API).
        - Blender & 4-view tasks: blender_build (one-shot Blender script), blender_session (stateful carving, outlines, loft, auto_pipeline, audit_diff, deliver), blueprint_analyze/reference_check/reference_parts/reference_outline/fidelity_score/reference_to_3d (4-view measurement and scoring), task_get/task_start/task_update/task_complete/task_fail (tracked modeling tasks), inspect/refine (mesh audit and Blender polish), concept_views/concept_status/concept_approve (redraw single concept into reviewable views).
        - Articulation: joints (declare/check hinge, spin, slide, or fixed joints in glTF +Y up; {} clears).
        Skills: assetstudio-modeling, assetstudio-concept-drafts, assetstudio-part-sheets, assetstudio-joints, assetstudio-game-delivery."""
        async def _run():
            p = dict(params or {})
            _confine_run_paths(store, p)
            if action == "joints":
                from .joints import apply
                if p.keys() - {"joints"}:
                    raise Problem(422, "joints takes params.joints only")
                checked = await asyncio.to_thread(apply, store, _require_str(asset_id, "asset_id"), p.get("joints", {}))
                return _ok("model_3d", action, checked, next_hint=" ".join(checked.get("warnings", [])) or (
                    "Joints cleared." if checked["status"] == "none"
                    else "Every declared joint moves through its range without hitting another part."))
            if action == "concept_check":
                from . import concept_guide
                from .local_reconstruction import local_file
                if p.keys() - {"image_path"}:
                    raise Problem(422, "concept_check accepts params.image_path only")
                img_path = local_file(p.get("image_path"), image=True)
                checked = await asyncio.to_thread(concept_guide.check, img_path, store=store)
                hint = (
                    "The picture meets all measured concept checks. Proceed when the user is ready."
                    if checked["ok"]
                    else "Advisory findings only: tell the user which points differ from the concept advice and offer a clean redraw, or model from theirs if they prefer."
                )
                return _ok("model_3d", action, checked, next_hint=hint)
            if action == "concept_draft":
                from . import concept_drafts
                op = str(operation or p.get("op") or "").strip().lower()
                if op in ("approve", "decline", "another") or any(k in p for k in ("approve", "approved", "decline")):
                    return _err(
                        "model_3d",
                        action,
                        "USER_ONLY_ACTION",
                        "Only the user in the desktop app may approve or decline a concept draft.",
                        "Wait for the user to approve or decline in the desktop app and poll concept_draft(job_id=..., operation='status').",
                    )
                unknown = set(p) - {"op", "description", "notes", "assumption", "images", "image_path", "count", "redraw_from", "source_job_id"}
                if unknown:
                    raise Problem(422, f"Unknown concept_draft params: {sorted(unknown)}")
                has_input = bool(
                    prompt
                    or p.get("description")
                    or p.get("images")
                    or p.get("image_path")
                    or p.get("redraw_from")
                )
                if op == "status" or (job_id and not has_input and op != "propose"):
                    did = _require_str(job_id, "job_id")
                    draft = await asyncio.to_thread(concept_drafts.get_draft, store, did, include_paths=True)
                    if draft["state"] == "approved":
                        hint = (
                            f"User approved candidate {draft['approvedCandidateId']}. "
                            f"Single-asset job {draft['singleAssetJobId']} has been created: continue with "
                            f"model_3d(action='asset_status', job_id='{draft['singleAssetJobId']}') and follow its nextHint."
                        )
                    elif draft["state"] == "declined":
                        hint = (
                            f"User declined the candidates with note: {draft['declineNote']!r}. "
                            f"Revise accordingly and call concept_draft(job_id='{did}', params={{notes:..., images:[...]}}) for the next round."
                        )
                    elif draft["drawError"]:
                        hint = (
                            f"The picture is missing: {draft['drawError']} The desktop app shows this to the user with a button to try again. "
                            "Tell the user and wait, or attach a picture from your own image tool with "
                            f"concept_draft(job_id='{did}', params={{images:['/path/to/image.png']}})."
                        )
                    elif not draft["candidates"] and not draft["channelAvailable"]:
                        hint = (
                            "No image channel is configured. Draw the concept picture yourself using data.prompt and "
                            f"attach it with concept_draft(job_id='{did}', params={{images:['/path/to/image.png']}}), or ask the user for one."
                        )
                    else:
                        hint = "Waiting for the user to inspect the concept draft in the desktop app and approve or send feedback. Do not start modelling yet."
                    return _ok("model_3d", action, draft, next_hint=hint)
                imgs = p.get("images")
                if imgs is None and p.get("image_path"):
                    imgs = [p["image_path"]]
                cur_turn_id = str((MCP_CLIENT_INFO.get() or {}).get("turnId") or "").strip() or None
                draft = await asyncio.to_thread(
                    concept_drafts.propose,
                    store,
                    description=str(p.get("description") or prompt or ""),
                    notes=str(p.get("notes") or ""),
                    assumption=str(p.get("assumption") or ""),
                    images=imgs,
                    count=p.get("count", concept_drafts.DEFAULT_CANDIDATES),
                    draft_id=job_id,
                    redraw_from=p.get("redraw_from"),
                    source_job_id=p.get("source_job_id"),
                    turn_id=cur_turn_id,
                )
                if not draft["candidates"] and not draft["channelAvailable"]:
                    hint = (
                        "No image channel is configured in AssetStudio. Draw the concept picture yourself with your own image tool "
                        f"using data.prompt and attach it via concept_draft(job_id='{draft['id']}', params={{images:['/path/to/image.png']}}), "
                        "or ask the user to upload a picture."
                    )
                else:
                    hint = (
                        f"Concept draft {draft['id']} is waiting for the user to approve by eye in the desktop app. "
                        "Never start modelling before approval. Poll concept_draft(job_id=data.id, operation='status') or wait for user feedback."
                    )
                return _ok("model_3d", action, draft, next_hint=hint)
            if action == "create_asset":
                from .single_asset import START, create
                cur_turn_id = str((MCP_CLIENT_INFO.get() or {}).get("turnId") or "").strip() or None
                created = await asyncio.to_thread(create, store, p, name, turn_id=cur_turn_id)
                return _ok("model_3d", action, created, next_hint=START)
            if action in ("asset_views", "asset_status", "asset_deliver"):
                from .single_asset import GUIDE, START, brief, review_again, run
                _refuse_own_consent(p)
                result = brief(await asyncio.to_thread(run, store, action, job_id, p))
                status = result["turnaround"]["status"]
                guide = (review_again(result) + " " + GUIDE).strip() if status == "ready" else START
                if action == "asset_views" and status == "ready":
                    sheet = result["turnaround"]["consistency"]
                    left_out = [view for view in ("back", "top") if view not in sheet["trusted"]]
                    lead = ""
                    if any(row["leftOut"] is None for row in sheet["conflicts"]):
                        lead += "The front and side drawings contradict each other (turnaround.consistency.conflicts), so a model that matches one will miss the other. Draw the sheet again before modelling. "
                    if "side_mirrored" in sheet["repairs"]:
                        lead += "The side drawing faced the other way from the top drawing and was mirrored. Before modelling, compare turnaround.rulersPath with conceptPath: the object's front belongs at the left of the side view and the bottom of the top view. If both show it at the other end, call asset_views(job_id, params={swap_front_rear:true}). "
                    if left_out:
                        lead += f"Not modelling targets, because they contradict front and side: {', '.join(left_out)}. "
                    if result["staleRevisions"]:
                        lead += "The drawings changed, so the revisions built from the earlier ones (staleRevisions) cannot be delivered. Call asset_preview to build from the new drawings: without a script it rebuilds the selected revision. "
                    guide = lead + guide
                return _ok("model_3d", action, result, next_hint=guide if result["stage"] != "completed" else
                           "Engine readiness scores describe static bundle checks only. Run an actual import and verify pivots, materials and LODs in each target engine before claiming engine verification.")
            if action == "list_presets":
                presets = library.rows("model")
                if p.get("group"):
                    from .model_library import MODEL_GROUPS
                    if p["group"] not in MODEL_GROUPS:
                        raise Problem(422, f"params.group: {p['group']!r} is not a group; one of {', '.join(MODEL_GROUPS)}")
                    presets = [x for x in presets if x["group"] == p["group"]]
                if detail == "summary":
                    presets = [
                        {"id": x.get("id"), "name": x.get("name"), "group": x.get("group"), "tags": (x.get("tags") or [])[:5],
                         "tagLabels": (x.get("tagLabels") or [])[:5]}
                        for x in presets
                    ]
                return _ok("model_3d", action, _paginate(presets, limit, offset))
            if action == "component_views":
                from .component_sheets import component_views, GUIDE
                from . import agent_model_jobs as _amj
                task_id = p.pop("task_id", None)
                if task_id is not None:
                    p = await asyncio.to_thread(_amj.prepare_component_task, store, str(task_id), job_id, p)
                unknown = set(p) - {"ref_image_path", "ref_4view_path", "components", "target_length", "remove",
                                    "inventory", "replan_reason"}
                if unknown:
                    raise Problem(422, f"Unknown component options: {sorted(unknown)}")
                try:
                    result = await asyncio.to_thread(component_views, store, job_id=job_id, **p)
                    if task_id is not None:
                        await asyncio.to_thread(_amj.attach_component_set, store, str(task_id), job_id, result["id"])
                        job_snap = await asyncio.to_thread(_amj.get_job, store, str(task_id))
                        if job_snap.get("parallelDecision"):
                            result["parallelDecision"] = job_snap["parallelDecision"]
                except (OSError, ValueError) as exc:
                    raise Problem(422, str(exc)) from exc
                hint = {
                    "planning": GUIDE,
                    "generating": "Keep this MCP server running. Poll component_views with job_id=data.id, retaining params.task_id on registered tasks. Review each completed sheetPath.",
                    "incomplete": "Inspect errors. Call component_views with job_id and params.components for failed items only.",
                    "review": (
                        "Inspect each pendingReview sheetPath at full size against sourcePath. Reject flat fills, wrong views, leaked neighbours and missing details. "
                        "For targeted fixes use components:[{id,correction,seed}] with the previous generated sheet and full input. "
                        "Group corrections for each unit into one pass. Use redraw_views to lock good angles. "
                        "Inspect check.repairEdges for cuts. If an error repeats, change the strategy before spending another pass. "
                        "Restart a failed part via components:[{id,description,seed}]. Record results for each unit via components:[{id,review:{accept:true/false,sheet_sha256:'<sheetSha256>',views:{iso:'...',top:'...',front:'...',right:'...'},details:['one finding per detail in order']}}] with job_id=data.id. Keep task_id on bound revisions."
                        if result.get("pendingReview") else (
                            "Parallel component mode selected (data.parallelDecision.mode == 'parallel'). Per-component contracts are written. Exit this planning session cleanly so AssetStudio runs each unique component in its own isolated parallel context and assembles them."
                            if (result.get("parallelDecision") or {}).get("mode") == "parallel" else
                            "Build from the reviewed sheets only. For precise hard surfaces create named meshes via blender_build, preserve_parts=true. Call build_game_asset with params.component_set_id=data.id and optional component_assets. See assetstudio://component-views."
                        )
                    )
                }[result["stage"]]
                if result.get("workflow") != "image_model_v1":
                    hint = "Read-only historical set. Start component_views again with the original whole image."
                elif result["stage"] == "review" and (result.get("missingComponents") or result.get("planChanges")):
                    hint = ("The original inventory is incomplete. Check missingComponents and planChanges, "
                            "restore missing units or constraints via components, or revise the inventory "
                            "with replan_reason describing the source evidence. Review all updated sheets.")
                elif not result.get("imageRedrawAvailable") and result["stage"] in {"planning", "incomplete"}:
                    hint = "No server image extension is configured. Configure an image API key or custom Image MCP in AI Channels, or generate isolated 2x2 component sheets with your own image tool and pass sheet_path on each component (never crops or raw source copies)."
                return _ok("model_3d", action, result, next_hint=hint)
            if action in {"concept_views", "concept_status", "concept_approve"}:
                from . import reference_jobs
                _refuse_own_consent(p)
                if action == "concept_views" and job_id:
                    if set(p) - {"charge_again"} or type(p.get("charge_again", False)) is not bool:
                        raise Problem(422, "concept_views with job_id runs a failed job again and accepts only charge_again (true or false)")
                    job = await asyncio.to_thread(reference_jobs.rerun_concept, store, job_id,
                                                  charge_again=p.get("charge_again", False), run_async=True)
                elif action == "concept_views":
                    from .local_reconstruction import local_file
                    source = local_file(p.get("ref_image_path"), image=True)
                    if set(p) - {"ref_image_path", "target_length", "category", "platform", "material_plan"}:
                        raise Problem(422, "concept_views accepts ref_image_path, target_length, category, platform and material_plan")
                    job = await asyncio.to_thread(reference_jobs.start_concept, store, source_path=source,
                                                  name=name, target_length=p.get("target_length"),
                                                  platform=p.get("platform"), category=p.get("category"), material_plan=p.get("material_plan"),
                                                  run_async=True)
                elif action == "concept_status":
                    job = await asyncio.to_thread(reference_jobs.get_job, store, _require_str(job_id, "job_id"))
                else:
                    replacements = p.get("replacements", {})
                    if not isinstance(replacements, dict):
                        raise Problem(422, "params.replacements must map view names to local image files")
                    edits = {k: _validate_local_file(v, f"replacements.{k}") for k, v in replacements.items()}
                    job = await asyncio.to_thread(reference_jobs.approve_concept, store,
                                                  _require_str(job_id, "job_id"), replacements=edits)
                stage = job["stage"]
                hint = {"review": "Show viewPaths and conceptWarnings to the user. Wait for review before concept_approve.",
                        "failed": "Tell the user data.error. No model was delivered, and nothing stands in for the drawings. Once the cause is dealt with, "
                                  "call concept_views with this job_id and no reference: it goes on with this job. With data.errorCode IMAGE_OUTCOME_UNKNOWN "
                                  "the picture may already be charged and data.error says so: only the user can have it drawn and charged again. In a run that "
                                  "AssetStudio started, stop there: when they ask for it again, start a new job from the picture. Otherwise ask them, and pass "
                                  "params.charge_again:true once they agree.",
                        "completed": "Use data.assetId in scene(compose) params.assetIds."}.get(
                            stage, "Poll concept_status with job_id=data.id.")
                return _ok("model_3d", action, job, next_hint=hint)
            if action == "build_game_asset":
                from .game_asset import build_game_asset
                unknown = set(p) - {"ref_4view_path", "source_glb_path", "views", "target_length", "resolution",
                                    "method", "max_passes", "budget", "category", "platform", "component_set_id",
                                    "component_assets", "material_plan"}
                if unknown:
                    raise Problem(422, f"Unknown game asset options: {sorted(unknown)}")
                result = await asyncio.to_thread(build_game_asset, store, asset_id=asset_id, name=name, **p)
                hint = "Use data.path for LOD0, data.bundlePath for Godot, data.asset.id for scene(compose). Inspect renders, assemblyRenders (colour + clay), contactChecks and LODs. Scores do not measure unseen accuracy."
                if result.get("componentSetId"):
                    hint += " Inspect componentModels[].inspectionPath at close range. Fix missing geometry via component_assets. Only when every detail passes call task_complete for registered tasks with params.deliverables.componentReviews={id:{accept:true,masterSha256:'<componentModels[].masterSha256>',details:['one close-up observation per detail, in order']}}. For each uncertain clayRadialCounts view add radialReviews:{front:{count:12,observation:'what you counted on the clay render'}} to the component review."
                return _ok("model_3d", action, result, next_hint=hint)
            if action == "reconstruct":
                from .local_reconstruction import reconstruct
                unknown = set(p) - {"ref_4view_path", "source_glb_path", "views", "target_length", "resolution", "method", "material_plan"}
                if unknown:
                    raise Problem(422, f"Unknown reconstruction options: {sorted(unknown)}")
                result = await asyncio.to_thread(reconstruct, store, name=name, parent_id=asset_id, **p)
                return _ok("model_3d", action, result, next_hint="Check data.audit.delivery.nodes, warnings and data.stats.surfaceEvidence when available. data.parts describes color regions. Use data.asset.id in scene(compose) params.assetIds.")
            if action == "delivery_audit":
                from .local_reconstruction import audit_asset
                unknown = set(p) - {"ref_4view_path", "source_glb_path", "views", "expected_parts", "top_orientation", "flip_top"}
                if unknown:
                    raise Problem(422, f"Unknown audit options: {sorted(unknown)}")
                report = await asyncio.to_thread(audit_asset, store, asset_id=asset_id, **p)
                return _ok("model_3d", action, report, next_hint="Inspect data.structure and data.recommendations. Silhouettes alone cannot verify appearance.")
            if action == "generate_builtin":
                from . import model_library
                pid = _require_str(preset_id, "preset_id")
                res = await asyncio.to_thread(model_library.generate_builtin_model, store, pid, params=p or None, name=name)
                return _ok("model_3d", action, res)
            if action == "task_get":
                from . import agent_model_jobs as _amj

                tid = str(p.get("task_id") or job_id or "").strip()
                if not tid:
                    raise Problem(422, "Provide params.task_id")
                raw_inc = p.get("include_skills")
                inc_skills = _as_bool(raw_inc, True) if raw_inc is not None else None
                res = await asyncio.to_thread(_amj.task_get, store, tid, include_skills=inc_skills)
                return _ok(
                    "model_3d",
                    action,
                    res,
                    next_hint=(
                        "Call component_views with params.task_id and use the latest componentSetId as job_id on revisions. Read assetstudio://component-views."
                        if res.get("componentWorkflow") else
                        "This job uses held-out reference scoring. For a multipart job start a separate task_start with params.component_workflow=true and ref_image_path. Do not bind component_views to this job."
                    ),
                )
            if action == "task_start":
                from . import agent_model_jobs as _amj

                ref_img_p = _validate_local_file(
                    p.get("ref_image_path"),
                    "params.ref_image_path",
                )
                cur_turn_id = str((MCP_CLIENT_INFO.get() or {}).get("turnId") or "").strip() or None
                raw_pmode = p.get("parallel_mode")
                raw_pconc = p.get("parallel_concurrency")
                res = await asyncio.to_thread(
                    _amj.task_start,
                    store,
                    ref_image_path=str(ref_img_p),
                    component_workflow=p.get("component_workflow") is True,
                    prompt=str(p.get("prompt") or prompt or ""),
                    name=(str(p.get("name") or name or "").strip() or None),
                    turn_id=cur_turn_id,
                    parallel_mode=(str(raw_pmode).strip().lower() if raw_pmode is not None else None),
                    parallel_concurrency=(_as_int(raw_pconc, 3, "parallel_concurrency", lo=1, hi=8) if raw_pconc is not None else None),
                )
                if res and res.get("taskId"):
                    from . import projects
                    projects.record_item(store, "model_job", str(res["taskId"]))
                return _ok("model_3d", action, res, next_hint=(
                    "Call component_views with params.task_id=data.taskId to plan from the registered source. Keep task_id on each revision."
                    if p.get("component_workflow") is True else
                    "Use task_get with params.task_id=data.taskId. This job uses held-out reference scoring. To plan independent parts, start a new task_start with params.component_workflow=true."
                ))
            if action == "task_update":
                from . import agent_model_jobs as _amj

                tid = str(p.get("task_id") or job_id or "").strip()
                if not tid:
                    raise Problem(422, "Provide params.task_id")
                raw_prog = p.get("progress")
                prog_val = _as_int(raw_prog, 0, "progress", lo=0, hi=100) if raw_prog is not None else None
                res = await asyncio.to_thread(
                    _amj.task_update,
                    store,
                    tid,
                    stage=(str(p.get("stage")) if p.get("stage") is not None else None),
                    progress=prog_val,
                    message=(str(p.get("message")) if p.get("message") is not None else None),
                    round_data=(p.get("round") if isinstance(p.get("round"), dict) else None),
                    # deliverables are written only by the server's own `deliver` op, never from agent input
                )
                return _ok("model_3d", action, {"job": res})
            if action == "task_complete":
                from . import agent_model_jobs as _amj

                tid = str(p.get("task_id") or job_id or "").strip()
                if not tid:
                    raise Problem(422, "Provide params.task_id")
                aid_t = str(p.get("asset_id") or asset_id or "").strip()
                if not aid_t:
                    raise Problem(422, "Provide params.asset_id")
                res = await asyncio.to_thread(
                    _amj.task_complete,
                    store,
                    tid,
                    asset_id=aid_t,
                    component_reviews=(p["deliverables"].get("componentReviews")
                                       if isinstance(p.get("deliverables"), dict) else None),
                )
                return _ok("model_3d", action, {"job": res})
            if action == "task_fail":
                from . import agent_model_jobs as _amj

                tid = str(p.get("task_id") or job_id or "").strip()
                if not tid:
                    raise Problem(422, "Provide params.task_id")
                reason_t = str(p.get("reason") or p.get("error") or "建模任务失败").strip()
                res = await asyncio.to_thread(_amj.task_fail, store, tid, reason=reason_t)
                return _ok("model_3d", action, {"job": res})
            if action == "generate_variant":
                from . import model_library
                aid = _require_str(asset_id, "asset_id")
                res = await asyncio.to_thread(model_library.generate_asset_variant, store, aid, params=p, name=name)
                return _ok("model_3d", action, res)
            if action == "generate_model":
                from .production import generate_model_asset
                pr = _require_str(prompt, "prompt")
                prov = str(p.get("provider", "meshy_api"))
                res = await asyncio.to_thread(generate_model_asset, store, pr, provider=prov, local_source="mcp")
                return _ok("model_3d", action, res)
            if action in ("blender_build", "asset_preview"):
                from .agent_cli import hand_to_workflow, workflow_work_dir
                from .production import _import_asset, _make_stage_tempdir

                preview_request = p
                if action == "asset_preview":
                    p = {"preserve_parts": True, "bake_ao": False, "bake_pbr": False}

                script_code = p.get("script")
                script_path = p.get("script_path")
                if action == "blender_build":
                    _require_blender_script(store, script_code, script_path)
                preserve_parts = _as_bool(p.get("preserve_parts"))
                # A workflow step builds grey geometry and bakes in later steps; baking here only runs into the time
                # its CLI waits for a tool.
                bake_default = workflow_work_dir(store) is None
                bake_ao = bool(p.get("bake_ao", bake_default))
                bake_pbr = bool(p.get("bake_pbr", bake_default))
                render_4view = bool(p.get("render_4view", True))
                ao_res = int(p.get("ao_resolution", 1536))
                ao_samples = int(p.get("ao_samples", 24))
                ao_strength = float(p.get("ao_strength", 0.0))
                stage_args = list(p.get("stage_args") or [])
                out_name = (name or str(p.get("name") or "blender_mcp_model")).strip()
                from .store import ASSET_CATEGORIES, normalize_category
                raw_cat = str(p.get("category") or "").strip()
                if raw_cat:
                    out_category: str | None = normalize_category(raw_cat)
                elif action == "asset_preview" or workflow_work_dir(store) is not None:
                    out_category = None
                else:
                    raise Problem(422, f"params.category is required (allowed: {', '.join(ASSET_CATEGORIES)})")
                out_tags = list(p.get("tags") or ["blender", "mcp"])
                parent_id = str(p.get("parent_id") or asset_id or "") or None

                def _do_blender_build(controls=None) -> dict[str, Any]:
                    tmp_dir = _make_stage_tempdir(store, "mcp_bbuild_")
                    try:
                        if script_code:
                            src_script = tmp_dir / "user_build.py"
                            src_script.write_text(str(script_code), encoding="utf-8")
                            if controls is not None:
                                from .single_asset import FORMS
                                from .material_process import MATERIALS_JSON
                                shutil.copyfile(FORMS, tmp_dir / "studio_forms.py")
                                for helper_name in ("studio_views.py", "studio_uv.py", "studio_bakes.py", "studio_materials.py", "studio_painted_surface.py"):
                                    hp = FORMS.with_name(helper_name)
                                    if hp.is_file():
                                        shutil.copyfile(hp, tmp_dir / helper_name)
                                if MATERIALS_JSON.is_file():
                                    shutil.copyfile(MATERIALS_JSON, tmp_dir / "materials.json")
                                (tmp_dir / "controls.json").write_text(json.dumps(controls, allow_nan=False), encoding="utf8")
                        else:
                            src_script = _validate_script_file(store, script_path, "params.script_path")
                        # Snapshot before execution. An inline build has no persistent file,
                        # and the agent can edit its script after this tool call.
                        workflow_folder = workflow_work_dir(store)
                        source_bytes = src_script.read_bytes() if workflow_folder else None
                        out_glb = tmp_dir / "output.glb"
                        out_meta = tmp_dir / "meta.json"
                        tiles_dir = tmp_dir / "tiles"
                        opts = {
                            "bake_ao": bake_ao,
                            "bake_pbr": bake_pbr,
                            "ao_resolution": ao_res,
                            "ao_samples": ao_samples,
                            "ao_strength": ao_strength,
                            "preserve_parts": preserve_parts,
                            "preserve_world_coords": _as_bool(p.get("preserve_world_coords"), preserve_parts),
                            # View-based previews are checked by the software renderer, not Cycles tiles.
                            "render_4view": render_4view and "_studio_views" not in (controls or {}),
                            "render_width": int(p.get("render_width", 1024)),
                            "render_height": int(p.get("render_height", 768)),
                            "camera_options": dict(p.get("camera_options") or {}),
                            "tiles_dir": str(tiles_dir),
                            "stage_args": stage_args,
                        }
                        _run_blender(
                            "blender_mcp_runner.py",
                            [src_script, out_glb, out_meta, json.dumps(opts, ensure_ascii=False)],
                            cwd=tmp_dir,
                            what="Blender build",
                            writes=[out_glb, out_meta],
                            timeout=240.0,
                        )
                        meta = json.loads(out_meta.read_text(encoding="utf-8"))
                        if controls is not None:
                            from .single_asset import compact_textures
                            compact_textures(out_glb)
                        rec = _import_asset(
                            store,
                            out_glb,
                            source="mcp",
                            parent_id=parent_id,
                            operation={"kind": "blender_build", "aoBaked": bool(meta.get("aoBaked")),
                                       **({"workflowIntermediate": True} if workflow_folder else {})},
                            name=out_name,
                        )
                        saved_to = hand_to_workflow(store, rec["id"], script=source_bytes)
                        updated = rec if workflow_folder and not rec.get("workflowIntermediate") else (
                            store.update_asset_meta(rec["id"], name=out_name, category=out_category, tags=out_tags))
                        audit_sheet_path = None
                        visual_score = None
                        per_view_render_paths: dict[str, str] = {}
                        tiles_map = meta.get("tiles") or {}
                        ref_4view = p.get("ref_4view_path")
                        ref_views = p.get("ref_views")
                        cap_dir = store.root / "captures"
                        cap_dir.mkdir(parents=True, exist_ok=True)
                        ts_tag = int(time.time())
                        for k in ("iso", "top", "front", "side"):
                            if tiles_map.get(k) and Path(tiles_map[k]).is_file():
                                dst_tile = cap_dir / f"render_{rec['id'][:16]}_{ts_tag}_{k}.png"
                                shutil.copy2(tiles_map[k], dst_tile)
                                per_view_render_paths[k] = str(dst_tile)
                        if (ref_4view or ref_views) and tiles_map:
                            try:
                                diff_p = cap_dir / f"diff_{rec['id'][:16]}_{ts_tag}.png"
                                cmp_p = cap_dir / f"compare_{rec['id'][:16]}_{ts_tag}.png"
                                visual_score = _score_4view_against_ref(
                                    tiles_map,
                                    str(ref_4view) if ref_4view else None,
                                    bool(meta.get("aoBaked")),
                                    int(meta.get("triangles") or 0),
                                    diff_out_path=diff_p,
                                    compare_out_path=cmp_p,
                                    ref_views=ref_views if isinstance(ref_views, dict) else None,
                                    per_view_dir=cap_dir,
                                    tag_prefix=f"{rec['id'][:16]}_{ts_tag}_",
                                )
                            except Exception as exc:
                                visual_score = {"error": f"{type(exc).__name__}: {exc}"}
                        if all(tiles_map.get(k) and Path(tiles_map[k]).is_file() for k in ("iso", "top", "front", "side")):
                            sheet_p = cap_dir / f"bbuild_{rec['id'][:16]}_{ts_tag}.png"
                            imgs = [Image.open(tiles_map[k]) for k in ("iso", "top", "front", "side")]
                            tw, th = imgs[0].size
                            sheet = Image.new("RGB", (tw * 2, th * 2), (235, 238, 246))
                            sheet.paste(imgs[0], (0, 0))
                            sheet.paste(imgs[1], (tw, 0))
                            sheet.paste(imgs[2], (0, th))
                            sheet.paste(imgs[3], (tw, th))
                            sheet.save(sheet_p, compress_level=1)
                            for im in imgs:
                                im.close()
                            audit_sheet_path = str(sheet_p)
                        return {
                            "asset": _summarize_asset(updated, detail),
                            **({"savedTo": saved_to} if saved_to else {}),
                            "meshCount": meta.get("meshCount"),
                            "triangles": meta.get("triangles"),
                            "aoBaked": meta.get("aoBaked"),
                            "pbrBaked": meta.get("pbrBaked"),
                            "normalBaked": meta.get("normalBaked"),
                            "bakedMaps": meta.get("bakedMaps"),
                            "preserveParts": meta.get("preserveParts", False),
                            "partNames": meta.get("partNames", []),
                            "flippedPartsFixed": meta.get("flippedPartsFixed"),
                            "aoError": meta.get("aoError"),
                            "bakedMaterialCount": meta.get("bakedMaterialCount"),
                            "uvLayers": meta.get("uvLayers"),
                            "embeddedImages": meta.get("embeddedImages"),
                            "bounds": meta.get("bounds"),
                            "auditSheetPath": audit_sheet_path,
                            "perViewRenderPaths": per_view_render_paths,
                            "visualScore": visual_score,
                        }
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                if action == "asset_preview":
                    from .single_asset import brief, review_again, run

                    def build(code, controls, title):
                        nonlocal script_code, out_name
                        _require_blender_script(store, code, None)
                        script_code, out_name = code, title
                        result = _do_blender_build(controls)
                        return result, store.asset_path(result["asset"]["id"])

                    result = brief(await asyncio.to_thread(run, store, action, job_id, preview_request, build))
                    latest = next(r for r in result["revisions"] if r["revision"] == result["selectedRevision"])
                    step = result["suggestedStep"]
                    motion = latest["check"].get("joints") or {}
                    moving = ""
                    if motion.get("ready") is False:
                        from .single_asset import _motion_problem
                        moving = ("The moving parts fail: " + _motion_problem(motion) + " Read check.joints.posesPath, "
                                  "then declare joints again with asset_preview(job_id, params={joints:{...}}) and no "
                                  "script: that checks this revision without a build and costs no preview.")
                    elif any(r["type"] != "fixed" for r in motion.get("joints", [])):
                        moving = "Look at check.joints.posesPath to confirm each part moves the way the concept shows."

                    def _say(hint):
                        return _ok("model_3d", action, result, next_hint=hint + (" " + moving if moving else ""))

                    if step == "declare_joints":
                        if latest["revision"] in result["jointsOnlyRevisions"]:
                            return _ok("model_3d", action, result, next_hint="Every other check passes. " + moving)
                        other = result["jointsOnlyRevisions"][-1]
                        return _say(f"Revision {other} passes every check except its joints: declare them again with "
                                    f"asset_preview(job_id, params={{revision:{other}, joints:{{...}}}}), which costs "
                                    "no preview.")
                    critic = latest["check"].get("review") or {}
                    deliver = "call asset_deliver(job_id,params={review:{PartName:'what you verified; what remains inferred'}})."
                    failed = None
                    if critic.get("available") and not critic["pass"]:
                        found = _defects(critic)
                        failed = (f"The independent review scores shape {critic['shape']}/10, below {critic['bar']}, so asset_deliver refuses this revision. "
                                  + (f"Fix these first: {found} " if found else "Compare the oblique renders with the concept part by part. ")
                                  + ("No previews remain. Tell the user what the review found, that every revision stays in the job, and that they can accept one as it is in the desktop panel. Then stop." if step == "report_to_user"
                                     else review_again(result) if result["awaitsReview"]
                                     else "An earlier revision passes both bars: deliver that one with asset_deliver(job_id,params={revision,review:{...}})." if step == "review_and_deliver"
                                     else "Then call asset_preview again."))
                    if critic.get("available"):
                        narrow = critic["shape"] == critic["bar"]
                        verdict = (f" The independent review passes narrowly: shape {critic['shape']} against a bar of {critic['bar']}" if narrow
                                   else f" The independent review passes: shape {critic['shape']}, surface {critic['surface']}, clean {critic['clean']} of 10")
                        found = _defects(critic)
                        verdict += (f"; these are the things a reviewer still sees: {found}" if narrow and found
                                    else f". It still sees: {found}" if found else ".")
                        verdict += "" if verdict.endswith(".") else "."
                    else:
                        verdict = ""
                    compared = latest["check"]["turnaround"]
                    # The review only runs once the outlines agree, so its defects arrive with a ready preview.
                    also = (f" The independent review also scores shape {critic['shape']}/10, below {critic['bar']}: "
                            + (_defects(critic) or "see check.review.")
                            if failed else verdict if critic.get("available") else "")
                    also += "." if also and not also.endswith(".") else ""
                    if compared["ready"] and failed:
                        hint = "The outlines match. " + failed + (" " + _budget(result) if step == "asset_preview" else "")
                    elif compared["ready"] and critic and not critic["available"]:
                        hint = (f"The outlines match, but the independent review could not run ({critic['reason']}), and nothing is delivered without it. "
                                "Fix what you see is wrong with another asset_preview, or call asset_deliver(job_id,params={review:{PartName:'what you verified; what remains inferred'}}): it runs the review again without a preview. "
                                "If the review still cannot run, stop and tell the user the reason. The job keeps this revision.")
                    elif compared["ready"] and not latest["check"]["blockers"]:
                        hint = compared["verdict"] + verdict + " Fix what is wrong with another asset_preview, or " + deliver
                    elif step == "review_and_deliver" and result["awaitsReview"]:
                        hint = "This revision is not ready and asset_deliver refuses it." + also + " " + review_again(result)
                    elif step == "report_to_user":
                        hint = "No previews remain and no revision is ready, so nothing can be delivered. Tell the user which views still differ and where (check.turnaround.views and hints)" + (", what the review found" if failed else "") + ", that every revision stays in the job for them to inspect, and that they can accept one as it is in the desktop panel. Then stop." + also
                    elif step == "review_and_deliver":
                        hint = "This revision is not ready and asset_deliver refuses it." + also + " An earlier revision is ready: deliver that one with asset_deliver(job_id,params={revision,review:{PartName:'what you verified; what remains inferred'}})."
                    else:
                        hint = compared["verdict"] + " asset_deliver refuses this revision until it is ready. Read check.turnaround.sheetPath, correct the boxes in check.turnaround.hints (largest first), check.blockers and check.warnings, then call asset_preview again. If two drawings place the same part differently, replace the drawings with asset_views instead of chasing both." + also + (" There is no independent review yet: it runs once the outlines agree, so work from the per-view differences until then." if not critic else "") + " " + _budget(result)
                    return _say(hint)
                res = await asyncio.to_thread(_do_blender_build)
                return _ok(
                    "model_3d",
                    action,
                    res,
                    next_hint=f"Built & imported '{out_name}' ({res.get('triangles')} tris, AO={res.get('aoBaked')}, PBR={res.get('pbrBaked')}). Inspect perViewRenderPaths & visualScore.perViewComparePaths for uncompressed QA.",
                )
            if action in ("reference_check", "fidelity_score"):
                from . import fidelity as _fid

                ref_img_p = _validate_local_file(
                    p.get("ref_image_path"),
                    "params.ref_image_path",
                )
                quadrants = p.get("quadrants") if isinstance(p.get("quadrants"), dict) else None
                cap_dir = store.root / "captures"
                cap_dir.mkdir(parents=True, exist_ok=True)
                tag = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
                if action == "reference_check":
                    res = await asyncio.to_thread(
                        _fid.reference_check, str(ref_img_p), quadrants=quadrants, out_sheet_path=cap_dir / f"refcheck_{tag}.png"
                    )
                    return _ok(
                        "model_3d",
                        action,
                        res,
                        next_hint=(
                            "Reference is self-consistent; model against it."
                            if res.get("verdict") == "consistent"
                            else "Views contradict each other: fix or regenerate the worst view first, or pick it as the authority. No single 3D shape can exceed geometryCeiling."
                        ),
                    )
                raw_rv = p.get("render_views")
                if not isinstance(raw_rv, dict) or not raw_rv:
                    raise Problem(422, "params.render_views must map top/side/front (and optionally iso) to rendered image paths")
                rv = {}
                for k, v in raw_rv.items():
                    view = str(k).strip().lower()
                    if view not in ("iso", "top", "side", "front") or view in rv:
                        raise Problem(422, f"Invalid or duplicate render view: {k}")
                    rv[view] = str(_validate_local_file(v, f"params.render_views.{k}"))
                caller_cviews = _fid.normalize_construction_views(p.get("construction_views") or [])
                raw_fsid = p.get("session_id")
                fsess_dir = None
                if raw_fsid:
                    fsid = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(raw_fsid).strip())[:64]
                    if fsid.upper() in _WIN_RESERVED_NAMES:
                        fsid = f"s_{fsid}"
                    if fsid:
                        fsess_dir = store.root / "blender_sessions" / fsid
                merged_cviews = _fid.merge_construction_views(fsess_dir, caller_cviews) if fsess_dir is not None else caller_cviews
                res = await asyncio.to_thread(
                    _fid.fidelity_report,
                    str(ref_img_p),
                    rv,
                    quadrants=quadrants,
                    iso_camera_fitted=_as_bool(p.get("iso_camera_fitted"), False),
                    construction_views=merged_cviews or None,
                    with_ceiling=_as_bool(p.get("with_ceiling"), True),
                    out_sheet_path=cap_dir / f"fidelity_{tag}.png",
                )
                return _ok("model_3d", action, res, next_hint="Fix the largest hints first. structureScore only measures silhouette topology. Use delivery_audit for GLB part names, pivots and texture coverage.")
            if action == "reference_parts":
                from . import reference_parts as _rp

                ref_img_p = _validate_local_file(
                    p.get("ref_image_path"),
                    "params.ref_image_path",
                )
                quadrants = p.get("quadrants") if isinstance(p.get("quadrants"), dict) else None
                raw_tl = p.get("target_length")
                target_length = _as_float(raw_tl, 0.0, "target_length", lo=0.001, hi=1000.0) if raw_tl is not None else None
                max_parts = _as_int(p.get("max_parts"), 24, "max_parts", lo=1, hi=128)
                try:
                    res = await asyncio.to_thread(
                        _rp.extract_reference_parts,
                        str(ref_img_p),
                        quadrants=quadrants,
                        target_length=target_length,
                        max_parts=max_parts,
                    )
                except ValueError as exc:
                    raise Problem(422, str(exc)) from exc
                return _ok(
                    "model_3d",
                    action,
                    res,
                    next_hint="These are measurements only. For assemblies use component_views to prepare an isolated four-view drawing for each semantic component before geometry.",
                )
            if action == "reference_outline":
                from . import reference_parts as _rp

                ref_img_p = _validate_local_file(
                    p.get("ref_image_path"),
                    "params.ref_image_path",
                )
                view_name = str(p.get("view") or "").strip().lower()
                if view_name not in ("top", "side", "front"):
                    raise Problem(422, "params.view must be one of top / side / front")
                bbox_val = p.get("bbox")
                if bbox_val is None:
                    raise Problem(422, "Provide params.bbox in view world units")
                quadrants = p.get("quadrants") if isinstance(p.get("quadrants"), dict) else None
                raw_tl = p.get("target_length")
                target_length = _as_float(raw_tl, 0.0, "target_length", lo=0.001, hi=1000.0) if raw_tl is not None else None
                try:
                    res = await asyncio.to_thread(
                        _rp.extract_reference_outline,
                        str(ref_img_p),
                        view_name,
                        bbox_val,
                        quadrants=quadrants,
                        target_length=target_length,
                    )
                except ValueError as exc:
                    raise Problem(422, str(exc)) from exc
                return _ok("model_3d", action, res)
            if action == "blueprint_analyze":
                from .blueprint_vision import (
                    _validate_forward_axis,
                    analyze_4view_blueprint,
                    rectify_4view_blueprint,
                )

                ref_img_p = _validate_local_file(
                    p.get("ref_image_path"),
                    "params.ref_image_path",
                )
                samples_n = _as_int(p.get("samples"), 33, "samples", lo=9, hi=65)
                quadrants = p.get("quadrants") if isinstance(p.get("quadrants"), dict) else None
                target_len_a = _as_float(p.get("target_length"), 2.0, "target_length", lo=0.05, hi=500.0)
                raw_axis_a = p.get("forward_axis") if "forward_axis" in p else "+y"
                try:
                    forward_axis_a = _validate_forward_axis(raw_axis_a)
                except ValueError as exc:
                    raise Problem(422, str(exc)) from exc
                raw_origin_a = p.get("forward_origin")
                forward_origin_a = _as_float(raw_origin_a, -0.5 * target_len_a, "forward_origin", lo=-500.0, hi=500.0)
                z_origin_a = _as_float(p.get("z_origin"), 0.0, "z_origin", lo=-500.0, hi=500.0)
                do_rectify = _as_bool(p.get("rectify_reference"), False)
                cap_dir = store.root / "captures"
                cap_dir.mkdir(parents=True, exist_ok=True)
                rect_info: dict[str, Any] | None = None
                analyze_src = str(ref_img_p)
                analyze_quads = quadrants
                if do_rectify:
                    rect_p = cap_dir / f"bp_rectified_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                    rect_info = await asyncio.to_thread(
                        rectify_4view_blueprint,
                        str(ref_img_p),
                        rect_p,
                        quadrants=quadrants,
                        samples=samples_n,
                        target_length=target_len_a,
                    )
                    if rect_info.get("ok") and rect_info.get("rectifiedPath"):
                        analyze_src = str(rect_info["rectifiedPath"])
                        analyze_quads = None
                dbg_path = cap_dir / f"bp_analyze_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                res = await asyncio.to_thread(
                    analyze_4view_blueprint,
                    analyze_src,
                    quadrants=analyze_quads,
                    samples=samples_n,
                    out_debug_path=str(dbg_path),
                    target_length=target_len_a,
                    forward_axis=forward_axis_a,
                    forward_origin=forward_origin_a,
                    z_origin=z_origin_a,
                )
                if rect_info is not None:
                    res["referenceRectification"] = rect_info
                return _ok(
                    "model_3d",
                    action,
                    res,
                    next_hint="Use views.top/side/front curves, referenceRectification.canonicalCurves, semanticAnchors (world-meter coordinates), cameraAngles & materialPalette to drive Blender geometry & shaders directly, then run model_3d(action='blender_session', params={'op': 'auto_pipeline'|'auto_refine_loop', 'rectify_reference': True, ...}).",
                )
            if action == "reference_to_3d":
                # align a generated model to a 4-view sheet and score it; runs as blender_session op='reference_to_3d'
                p = {**p, "op": "reference_to_3d"}
            if action in ("blender_session", "reference_to_3d"):
                from .blueprint_vision import (
                    build_autofit_ref_bundle,
                    build_microscope_audit_sheet,
                    checked_critic_provider,
                    compute_dual_layer_diff,
                    estimate_reference_camera_angles,
                    estimate_reference_lighting,
                    extract_silhouette_envelope_curves,
                    extract_visual_hull_polygons,
                    prepare_triview_projection_maps,
                    rectify_4view_blueprint,
                    run_adversarial_critic_audit,
                )
                from .production import _import_asset, _make_stage_tempdir

                op = str(p.get("op") or operation or "inspect").strip().lower()
                allowed_ops = (
                    "init",
                    "exec",
                    "capture",
                    "inspect",
                    "audit_interfaces",
                    "audit_diff",
                    "critic_audit",
                    "visual_hull_guide",
                    "voxel_carve",
                    "extrude_outline",
                    "revolve_outline",
                    "loft_sections",
                    "intersect_outlines",
                    "hull_section",
                    "envelope_check",
                    "topo_optimize",
                    "topo_audit",
                    "silhouette_snap",
                    "fit_iso_camera",
                    "auto_fit",
                    "auto_pipeline",
                    "auto_refine_loop",
                    "silhouette_fit",
                    "reference_to_3d",
                    "bake_export",
                    "deliver",
                )
                if op not in allowed_ops:
                    raise Problem(422, f"Unsupported blender_session op: {op} (expected {'|'.join(allowed_ops)})")
                checked_critic_provider(p.get("critic_provider"))
                enable_gpu_geo = _as_bool(p.get("enable_gpu_geometry"), False)
                enable_gpu_pbr = _as_bool(p.get("enable_gpu_pbr"), False)
                gpu_py: str | None = None
                if op == "auto_refine_loop" and (enable_gpu_geo or enable_gpu_pbr):
                    from .gpu_diff_opt import require_gpu_python

                    gpu_py = await asyncio.to_thread(require_gpu_python)
                raw_sid = str(p.get("session_id") or job_id or "default_session").strip()
                sid = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw_sid)[:64] or "default_session"
                if sid.upper() in _WIN_RESERVED_NAMES:
                    sid = f"s_{sid}"
                script_code = p.get("script")
                script_path = p.get("script_path")
                if op == "exec":
                    _require_blender_script(store, script_code, script_path)
                preserve_parts = _as_bool(p.get("preserve_parts"))
                out_name = (name or str(p.get("name") or sid)).strip() or sid
                from .store import ASSET_CATEGORIES, normalize_category
                raw_cat = str(p.get("category") or "").strip()
                if op == "deliver":
                    out_category: str | None = None
                elif raw_cat:
                    out_category = normalize_category(raw_cat)
                elif op == "bake_export" or (
                    op in ("auto_pipeline", "auto_refine_loop", "reference_to_3d")
                    and _as_bool(p.get("bake_export"), True)
                ):
                    raise Problem(422, f"params.category is required for {op} (allowed: {', '.join(ASSET_CATEGORIES)})")
                else:
                    out_category = None
                raw_tags = p.get("tags")
                if raw_tags is None:
                    out_tags = ["blender", "mcp", "interactive-session"]
                elif isinstance(raw_tags, list):
                    out_tags = [str(t) for t in raw_tags]
                else:
                    raise Problem(422, "params.tags must be a list of strings")

                def _std_4view_shots(cam_ang: dict[str, Any] | None, rw: int = 1024, rh: int = 768, include_iso: bool = True) -> list[dict[str, Any]]:
                    front_sh: dict[str, Any] = {"name": "front", "preset": "front", "width": rw, "height": rh}
                    if cam_ang and cam_ang.get("frontElevationDeg"):
                        front_sh["elevation_deg"] = cam_ang["frontElevationDeg"]
                    out_sh: list[dict[str, Any]] = [
                        {"name": "top", "preset": "top", "width": rw, "height": rh},
                        {"name": "side", "preset": "side", "width": rw, "height": rh},
                        front_sh,
                    ]
                    if include_iso:
                        iso_sh: dict[str, Any] = {"name": "iso", "preset": "iso", "width": rw, "height": rh}
                        if cam_ang and cam_ang.get("isoAzimuthDeg") is not None:
                            iso_sh["azimuth_deg"] = cam_ang["isoAzimuthDeg"]
                        if cam_ang and cam_ang.get("isoElevationDeg") is not None:
                            iso_sh["elevation_deg"] = cam_ang["isoElevationDeg"]
                        if cam_ang and cam_ang.get("isoLens") is not None:
                            iso_sh["lens"] = cam_ang["isoLens"]
                        if cam_ang and cam_ang.get("distanceMult") is not None:
                            iso_sh["distance_mult"] = cam_ang["distanceMult"]
                        out_sh.append(iso_sh)
                    return out_sh

                def _build_silhouette_snap_spec(ref_img_p: str, quads_val: dict[str, list[int]] | None, cam_ang: dict[str, Any] | None = None) -> dict[str, Any]:
                    env = extract_silhouette_envelope_curves(str(ref_img_p), quadrants=quads_val, samples=64)
                    spec: dict[str, Any] = {
                        "envelopes": env,
                        "frontElevationDeg": float((cam_ang or {}).get("frontElevationDeg", 0.0)),
                    }
                    raw_str = p.get("snap_strength")
                    if raw_str is not None:
                        spec["strength"] = _as_float(raw_str, 0.65, "snap_strength", lo=0.0, hi=1.0)
                    raw_md = p.get("snap_max_disp_ratio")
                    if raw_md is not None:
                        spec["maxDispRatio"] = _as_float(raw_md, 0.055, "snap_max_disp_ratio", lo=0.01, hi=0.14)
                    raw_ex = p.get("snap_exclude_objects")
                    if raw_ex is not None:
                        if not isinstance(raw_ex, list):
                            raise Problem(422, "params.snap_exclude_objects must be a list of strings")
                        spec["excludeObjects"] = [str(x) for x in raw_ex]
                    raw_rr = p.get("snap_rigid_objects")
                    if raw_rr is not None:
                        if not isinstance(raw_rr, list):
                            raise Problem(422, "params.snap_rigid_objects must be a list of strings")
                        spec["rigidRideObjects"] = [str(x) for x in raw_rr]
                    raw_passes = p.get("snap_passes")
                    if raw_passes is not None:
                        spec["passes"] = _as_int(raw_passes, 2, "snap_passes", lo=1, hi=5)
                    return spec

                def _resolve_proj_view_weights() -> dict[str, float] | None:
                    raw_vw = p.get("proj_view_weights")
                    if isinstance(raw_vw, dict):
                        return {
                            k: _as_float(raw_vw.get(k), 1.0, f"proj_view_weights.{k}", lo=0.0, hi=1.0)
                            for k in ("top", "side", "front", "iso")
                        }
                    raw_pv = p.get("proj_views")
                    if isinstance(raw_pv, str) and raw_pv.strip():
                        toks = {t.strip().lower() for t in raw_pv.split(",") if t.strip()}
                        if "all" in toks:
                            return {"top": 1.0, "side": 1.0, "front": 1.0, "iso": 1.0}
                        if "none" in toks:
                            return {"top": 0.0, "side": 0.0, "front": 0.0, "iso": 0.0}
                        return {k: (1.0 if k in toks else 0.0) for k in ("top", "side", "front", "iso")}
                    if isinstance(raw_pv, list):
                        toks = {str(t).strip().lower() for t in raw_pv if str(t).strip()}
                        return {k: (1.0 if k in toks else 0.0) for k in ("top", "side", "front", "iso")}
                    return None

                def _build_triview_spec(
                    ref_img_p: str,
                    proj_dir: Path,
                    quads_val: dict[str, list[int]] | None,
                    cam_ang: dict[str, Any] | None,
                    lifts_override: dict[str, Any] | None = None,
                    base_maps_spec: dict[str, Any] | None = None,
                ) -> dict[str, Any]:
                    iso_w = _as_float(p.get("proj_iso_weight"), 0.16, "proj_iso_weight", lo=0.0, hi=1.0)
                    if base_maps_spec is not None:
                        spec = dict(base_maps_spec)
                    else:
                        spec = prepare_triview_projection_maps(
                            str(ref_img_p),
                            proj_dir,
                            quadrants=quads_val,
                            blend_strength=_as_float(p.get("proj_blend_strength"), 0.85, "proj_blend_strength", lo=0.0, hi=1.0),
                            delight_strength=_as_float(p.get("proj_delight_strength"), 0.45, "proj_delight_strength", lo=0.0, hi=1.0),
                            include_iso=(iso_w > 1e-3),
                        )
                    spec["albedoLift"] = _as_float(p.get("proj_albedo_lift"), 1.0, "proj_albedo_lift", lo=0.35, hi=2.5)
                    ov = lifts_override or {}
                    spec["liftTop"] = _as_float(ov.get("liftTop", p.get("proj_lift_top")), 1.0, "proj_lift_top", lo=0.4, hi=3.5)
                    spec["liftSide"] = _as_float(ov.get("liftSide", p.get("proj_lift_side")), 1.0, "proj_lift_side", lo=0.4, hi=3.5)
                    spec["liftFront"] = _as_float(ov.get("liftFront", p.get("proj_lift_front")), 1.0, "proj_lift_front", lo=0.4, hi=3.5)
                    spec["liftIso"] = _as_float(ov.get("liftIso", p.get("proj_lift_iso")), 1.0, "proj_lift_iso", lo=0.4, hi=3.5)
                    for rgb_k in ("liftTopRGB", "liftSideRGB", "liftFrontRGB", "liftIsoRGB"):
                        if isinstance(ov.get(rgb_k), (list, tuple)) and len(ov[rgb_k]) == 3:
                            spec[rgb_k] = [float(c) for c in ov[rgb_k]]
                    spec["isoWeight"] = iso_w
                    if cam_ang and iso_w > 1e-3:
                        spec["isoCamera"] = {
                            "isoAzimuthDeg": cam_ang.get("isoAzimuthDeg", 42.0),
                            "isoElevationDeg": cam_ang.get("isoElevationDeg", 28.0),
                            "isoLens": cam_ang.get("isoLens", 56.0),
                            "distanceMult": cam_ang.get("distanceMult", round(1.82 * (float(cam_ang.get("isoLens", 56.0)) / 45.0), 3)),
                        }
                    default_fe = float((cam_ang or {}).get("frontElevationDeg", 0.0))
                    spec["frontElevationDeg"] = _as_float(p.get("proj_front_elevation_deg"), default_fe, "proj_front_elevation_deg", lo=-30.0, hi=30.0)
                    vw_map = _resolve_proj_view_weights()
                    if vw_map is not None:
                        spec["viewWeights"] = vw_map
                        active_views = [k for k, v in vw_map.items() if v > 1e-3]
                        default_np = 7.5 if len(active_views) == 1 else 5.5
                    else:
                        default_np = 5.5
                    spec["normalPower"] = _as_float(p.get("proj_normal_power"), default_np, "proj_normal_power", lo=2.0, hi=14.0)
                    return spec

                def _persist_captures(raw_caps: dict[str, Any], cap_dir: Path, tag_suffix: str) -> dict[str, str]:
                    saved: dict[str, str] = {}
                    for shot_name, raw_fp in (raw_caps or {}).items():
                        src_fp = Path(raw_fp)
                        if src_fp.is_file():
                            safe_s = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(shot_name))[:40]
                            dst_fp = cap_dir / f"sess_{sid}_{tag_suffix}_{safe_s}.png"
                            shutil.copy2(src_fp, dst_fp)
                            saved[shot_name] = str(dst_fp)
                    return saved

                def _extract_std_map(saved_caps: dict[str, str]) -> dict[str, str]:
                    std_map: dict[str, str] = {}
                    for k in ("top", "side", "front", "iso"):
                        if k in saved_caps:
                            std_map[k] = saved_caps[k]
                        else:
                            for sk, sv in saved_caps.items():
                                if sk.lower().startswith(k + "_") or sk.lower() == k:
                                    std_map[k] = sv
                                    break
                    return std_map

                _ceiling_cache: dict[str, dict[str, Any]] = {}
                _sess_dir_ref = store.root / "blender_sessions" / sid
                _iso_cam_file = _sess_dir_ref / "iso_camera.json"

                def _load_saved_iso_camera() -> dict[str, Any] | None:
                    if not _iso_cam_file.is_file():
                        return None
                    d = json.loads(_iso_cam_file.read_text(encoding="utf-8"))
                    if isinstance(d, dict) and d.get("isoAzimuthDeg") is not None:
                        return d
                    return None

                def _save_iso_camera(iso_fit: dict[str, Any] | None) -> None:
                    if not (isinstance(iso_fit, dict) and iso_fit.get("ok")):
                        return
                    rec_cam = {
                        k: iso_fit[k]
                        for k in ("isoAzimuthDeg", "isoElevationDeg", "isoLens", "distanceMult", "frontElevationDeg")
                        if iso_fit.get(k) is not None
                    }
                    if rec_cam.get("isoAzimuthDeg") is not None:
                        _sess_dir_ref.mkdir(parents=True, exist_ok=True)
                        _iso_cam_file.write_text(json.dumps(rec_cam, ensure_ascii=False, indent=2), encoding="utf-8")

                def _record_session_views(op_name: str, views_used: list[str] | tuple[str, ...] | set[str]) -> list[str]:
                    from . import fidelity as _fid
                    return _fid.record_construction_views(_sess_dir_ref, op_name, views_used)

                def _proj_views_from_spec(spec: dict[str, Any] | None) -> list[str]:
                    if not isinstance(spec, dict):
                        return []
                    vw = spec.get("viewWeights")
                    if isinstance(vw, dict):
                        vs = [k for k in ("top", "side", "front", "iso") if float(vw.get(k) or 0.0) > 1e-3]
                    else:
                        vs = ["top", "side", "front"]
                        if float(spec.get("isoWeight") or 0.0) > 1e-3:
                            vs.append("iso")
                    return vs

                def _fidelity_for(std_map_f: dict[str, str], ref_f: str, quads_f: dict[str, list[int]] | None, sheet_f: Path, **score_kw: Any) -> dict[str, Any]:
                    """score_kw: iso_camera_fitted / construction_views, see fidelity.fidelity_report."""
                    from . import fidelity as _fid

                    key = f"{ref_f}|{json.dumps(quads_f, sort_keys=True) if quads_f else ''}"
                    if key not in _ceiling_cache:
                        _ceiling_cache[key] = _fid.reference_check(ref_f, quadrants=quads_f)
                    # M3: union session-recorded construction views with any caller-provided views; caller cannot strip them
                    caller_cv = list(score_kw.pop("construction_views", None) or [])
                    caller_cv.extend(p.get("construction_views") or [])
                    merged_cv = _fid.merge_construction_views(_sess_dir_ref, caller_cv)
                    if "iso_camera_fitted" not in score_kw:
                        score_kw["iso_camera_fitted"] = (
                            _as_bool(p.get("iso_camera_fitted"), False)
                            or (_load_saved_iso_camera() is not None)
                        )
                    rep = _fid.fidelity_report(
                        ref_f,
                        std_map_f,
                        quadrants=quads_f,
                        ceiling=_ceiling_cache[key],
                        out_sheet_path=sheet_f,
                        construction_views=merged_cv or None,
                        **score_kw,
                    )
                    # Authoritative server-side score record; task_update reads rounds from here only.
                    from . import agent_model_jobs as _amj_score

                    return _amj_score.record_server_score(_sess_dir_ref, rep)

                unscored: list[Problem] = []  # the reviewer that was named answered without a score
                only_the_audit = "Everything else is done and kept, see the details. Repeat only the audit: op 'critic_audit'."

                def _kept(cause: Problem, done: dict[str, Any], again: str) -> Problem:
                    """The error of an audit that failed, carrying the work that was done all the same."""
                    return Problem(cause.status, f"{cause} {again}", code=cause.code, extra={
                        **cause.extra, **done, **({"warnings": [*(done.get("warnings") or []), *session_warnings]} if session_warnings else {})})

                def _run_cv_audit_bundle(
                    std_map: dict[str, str],
                    ref_img_p: str,
                    cap_dir: Path,
                    tag_suffix: str,
                    quads_val: dict[str, list[int]] | None,
                    *,
                    run_critic: bool = True,
                    runner_meta: dict[str, Any] | None = None,
                ) -> dict[str, Any]:
                    bundle: dict[str, Any] = {}
                    if not std_map:
                        return bundle
                    rm = runner_meta if isinstance(runner_meta, dict) else {}
                    raw_pid_views = rm.get("partIdViews") if isinstance(rm.get("partIdViews"), dict) else None
                    pid_legend = rm.get("partIdLegend") if isinstance(rm.get("partIdLegend"), dict) else None
                    iface_audit = rm.get("interfaceAudit") if isinstance(rm.get("interfaceAudit"), dict) else None
                    pid_std_map = _extract_std_map(raw_pid_views) if raw_pid_views else None
                    diff_tile = _as_int(p.get("diff_tile_size"), 512, "diff_tile_size", lo=256, hi=768)
                    diff_sheet_p = cap_dir / f"dual_diff_{sid}_{tag_suffix}.png"
                    dd = compute_dual_layer_diff(
                        std_map,
                        str(ref_img_p),
                        diff_sheet_p,
                        quadrants=quads_val,
                        tile_size=diff_tile,
                        part_id_views=pid_std_map,
                        part_id_legend=pid_legend,
                    )
                    bundle["dualDiff"] = dd
                    if iface_audit is not None:
                        bundle["interfaceAudit"] = iface_audit
                    try:
                        fid_res = _fidelity_for(std_map, str(ref_img_p), quads_val, cap_dir / f"fidelity_{sid}_{tag_suffix}.png")
                        bundle["fidelity"] = fid_res
                        bundle["constructionViews"] = list(fid_res.get("constructionViews") or [])
                        bundle["heldOutViews"] = list(fid_res.get("heldOutViews") or [])
                    except Exception as fid_exc:  # the split score must never break the legacy audit
                        bundle["fidelity"] = {"error": f"{type(fid_exc).__name__}: {fid_exc}"}
                    if run_critic:
                        micro_p = cap_dir / f"microscope_4x_{sid}_{tag_suffix}.png"
                        micro_info = build_microscope_audit_sheet(
                            std_map,
                            str(ref_img_p),
                            micro_p,
                            quadrants=quads_val,
                            tile_size=diff_tile,
                        )
                        bundle["microscope"] = micro_info
                        if _as_bool(p.get("use_vlm_critic"), True):
                            raw_cm = p.get("critic_model")
                            try:
                                bundle["criticAudit"] = run_adversarial_critic_audit(
                                    micro_info["microscopeSheetPath"],
                                    dd["dualDiffSheetPath"],
                                    critic_model=str(raw_cm) if raw_cm else None,
                                    critic_provider=p.get("critic_provider"),
                                    store=store,
                                    dual_diff=dd,
                                    microscope=micro_info,
                                    interface_audit=iface_audit,
                                )
                            except Problem as exc:
                                if exc.code != "CRITIC_NO_SCORE":
                                    raise
                                unscored.append(exc)  # raised by the operation, once its other results are saved
                    return bundle

                def _import_baked_export(meta: dict[str, Any], out_glb_p: Path, cap_dir: Path, ts_tag_v: str, ref_4view_v: Any, ref_views_v: Any) -> dict[str, Any]:
                    from .agent_cli import hand_to_workflow, workflow_work_dir

                    if not out_category:
                        raise Problem(422, f"params.category is required (allowed: {', '.join(ASSET_CATEGORIES)})")

                    rec = _import_asset(
                        store,
                        out_glb_p,
                        source="mcp",
                        parent_id=None,
                        operation={"kind": "blender_session_export", "sessionId": sid, "aoBaked": bool(meta.get("aoBaked")),
                                   **({"workflowIntermediate": True} if workflow_work_dir(store) else {})},
                        name=out_name,
                    )
                    saved_to = hand_to_workflow(store, rec["id"])
                    updated = rec if saved_to and not rec.get("workflowIntermediate") else (
                        store.update_asset_meta(rec["id"], name=out_name, category=out_category, tags=out_tags))
                    tiles_map = meta.get("tiles") or {}
                    per_view_render_paths: dict[str, str] = {}
                    for k in ("iso", "top", "front", "side"):
                        if tiles_map.get(k) and Path(tiles_map[k]).is_file():
                            dst_t = cap_dir / f"sess_exp_{rec['id'][:16]}_{ts_tag_v}_{k}.png"
                            shutil.copy2(tiles_map[k], dst_t)
                            per_view_render_paths[k] = str(dst_t)
                    audit_sheet_path = None
                    if all(tiles_map.get(k) and Path(tiles_map[k]).is_file() for k in ("iso", "top", "front", "side")):
                        sheet_p = cap_dir / f"sess_exp_{rec['id'][:16]}_{ts_tag_v}.png"
                        imgs: list[Image.Image] = []
                        try:
                            imgs = [Image.open(tiles_map[k]) for k in ("iso", "top", "front", "side")]
                            tw, th = imgs[0].size
                            sheet = Image.new("RGB", (tw * 2, th * 2), (235, 238, 246))
                            sheet.paste(imgs[0], (0, 0))
                            sheet.paste(imgs[1], (tw, 0))
                            sheet.paste(imgs[2], (0, th))
                            sheet.paste(imgs[3], (tw, th))
                            sheet.save(sheet_p, compress_level=1)
                            audit_sheet_path = str(sheet_p)
                        finally:
                            for im in imgs:
                                try:
                                    im.close()
                                except Exception:
                                    pass
                    visual_score = None
                    if (ref_4view_v or ref_views_v) and tiles_map:
                        try:
                            diff_p = cap_dir / f"diff_{rec['id'][:16]}_{ts_tag_v}.png"
                            cmp_p = cap_dir / f"compare_{rec['id'][:16]}_{ts_tag_v}.png"
                            visual_score = _score_4view_against_ref(
                                tiles_map,
                                str(ref_4view_v) if ref_4view_v else None,
                                bool(meta.get("aoBaked")),
                                int(meta.get("triangles") or 0),
                                diff_out_path=diff_p,
                                compare_out_path=cmp_p,
                                ref_views=ref_views_v if isinstance(ref_views_v, dict) else None,
                                per_view_dir=cap_dir,
                                tag_prefix=f"sess_{rec['id'][:16]}_{ts_tag_v}_",
                            )
                        except Exception as exc:
                            visual_score = {"error": f"{type(exc).__name__}: {exc}"}
                    return {
                        "asset": _summarize_asset(updated, detail),
                        **({"savedTo": saved_to} if saved_to else {}),
                        "meshCount": meta.get("meshCount"),
                        "triangles": meta.get("triangles"),
                        "aoBaked": meta.get("aoBaked"),
                        "pbrBaked": meta.get("pbrBaked"),
                        "normalBaked": meta.get("normalBaked"),
                        "bakedMaps": meta.get("bakedMaps"),
                        "preserveParts": meta.get("preserveParts", False),
                        "partNames": meta.get("partNames", []),
                        "flippedPartsFixed": meta.get("flippedPartsFixed"),
                        "bakeQualityAudit": meta.get("bakeQualityAudit"),
                        "embeddedImages": meta.get("embeddedImages"),
                        "auditSheetPath": audit_sheet_path,
                        "perViewRenderPaths": per_view_render_paths,
                        "visualScore": visual_score,
                    }

                session_warnings: list[str] = []

                def _do_session() -> dict[str, Any]:
                    with _get_session_lock(sid):
                        sess_dir = store.root / "blender_sessions" / sid
                        sess_dir.mkdir(parents=True, exist_ok=True)
                        blend_p = sess_dir / "scene.blend"
                        cap_dir = store.root / "captures"
                        cap_dir.mkdir(parents=True, exist_ok=True)
                        ts_tag = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
                        tmp_dir = _make_stage_tempdir(store, f"mcp_bsess_{op}_")
                        try:
                            resolved_script = None
                            from .script_check import check_blender_script

                            if script_code:
                                check_blender_script(str(script_code))
                                sp = tmp_dir / "patch.py"
                                sp.write_text(str(script_code), encoding="utf-8")
                                resolved_script = str(sp)
                            elif script_path:
                                sp = _validate_script_file(store, script_path, "params.script_path")
                                check_blender_script(sp.read_text(encoding="utf-8-sig", errors="replace"))
                                resolved_script = str(sp)

                            # Tripo / Meshy / External GLB -> Blender Bridge (`base_asset_id` or `base_glb_path`)
                            raw_base_aid = p.get("base_asset_id") or (asset_id if op in ("init", "auto_pipeline") else None)
                            raw_base_glb = p.get("base_glb_path")
                            resolved_base_glb: str | None = None
                            if raw_base_aid:
                                bp_asset = store.asset_path(str(raw_base_aid).strip())
                                resolved_base_glb = str(bp_asset)
                            elif raw_base_glb:
                                resolved_base_glb = str(_validate_local_file(raw_base_glb, "params.base_glb_path"))

                            def _make_base_glb_spec(bundle_info: dict[str, Any] | None) -> dict[str, Any] | None:
                                if not resolved_base_glb:
                                    return None
                                from .blueprint_vision import _validate_forward_axis
                                if p.get("target_length") is None:
                                    raise Problem(422, "params.target_length (the asset's real-world length in metres) is required with a base model")
                                target_len_b = _as_float(p["target_length"], 0.0, "target_length", lo=0.05, hi=500.0)
                                spec: dict[str, Any] = {
                                    "baseGlbPath": resolved_base_glb,
                                    "targetLength": target_len_b,
                                    "exportLength": target_len_b,
                                    "zOrigin": _as_float(p.get("z_origin"), 0.0, "z_origin", lo=-500.0, hi=500.0),
                                    "autoAlign": _as_bool(p.get("base_auto_align"), True),
                                    "hardsurfaceRefine": _as_bool(p.get("base_hardsurface_refine"), True),
                                    "symmetryX": _as_bool(p.get("base_symmetry_x"), False),
                                    "symmetryKeepSide": str(p.get("base_symmetry_keep_side") or "+x"),
                                    "dechromePbr": _as_bool(p.get("base_dechrome_pbr"), False),
                                    "metallicScale": _as_float(p.get("base_metallic_scale"), 0.36, "base_metallic_scale", lo=0.0, hi=1.0),
                                    "metallicMax": _as_float(p.get("base_metallic_max"), 0.34, "base_metallic_max", lo=0.0, hi=1.0),
                                    "roughnessMin": _as_float(p.get("base_roughness_min"), 0.42, "base_roughness_min", lo=0.0, hi=0.95),
                                    "saturationBoost": _as_float(p.get("base_saturation_boost"), 1.12, "base_saturation_boost", lo=0.5, hi=2.0),
                                    "bundleNpzPath": (bundle_info or {}).get("bundleNpzPath"),
                                    "cameraAngles": cam_angles or ((bundle_info or {}).get("cameraAngles") if bundle_info else {}),
                                }
                                if "forward_axis" in p and p.get("forward_axis") is not None:
                                    try:
                                        spec["forwardAxis"] = _validate_forward_axis(p["forward_axis"])
                                    except ValueError as exc:
                                        raise Problem(422, str(exc)) from exc
                                return spec

                            raw_ref = p.get("ref_4view_path")
                            ref_diff_img = str(_validate_local_file(raw_ref, "params.ref_4view_path")) if raw_ref else None
                            quads_arg = p.get("quadrants") if isinstance(p.get("quadrants"), dict) else None
                            cam_angles = None
                            if ref_diff_img and _as_bool(p.get("auto_camera_angles"), True):
                                try:
                                    cam_angles = estimate_reference_camera_angles(ref_diff_img, quadrants=quads_arg)
                                except Exception as exc:
                                    cam_angles = None
                                    session_warnings.append(f"auto_camera_angles failed: {type(exc).__name__}: {exc}")
                            saved_iso_cam = _load_saved_iso_camera()
                            if saved_iso_cam:
                                cam_angles = {**(cam_angles or {}), **saved_iso_cam}
                            studio_lighting = None
                            if ref_diff_img and _as_bool(p.get("auto_studio_lighting"), True):
                                try:
                                    studio_lighting = estimate_reference_lighting(ref_diff_img, quadrants=quads_arg)
                                except Exception as exc:
                                    studio_lighting = None
                                    session_warnings.append(f"auto_studio_lighting failed: {type(exc).__name__}: {exc}")

                            def _invoke_runner(payload: dict[str, Any], tag: str, timeout_s: float = 120.0) -> dict[str, Any]:
                                req_p = tmp_dir / f"req_{tag}.json"
                                meta_p = tmp_dir / f"meta_{tag}.json"

                                def _run_once(pl: dict[str, Any]) -> None:
                                    req_p.write_text(json.dumps(pl, ensure_ascii=False, indent=2), encoding="utf-8")
                                    _run_blender(
                                        "blender_session_runner.py",
                                        [blend_p, req_p, meta_p],
                                        cwd=tmp_dir,
                                        what=f"Blender session ({tag})",
                                        writes=[meta_p],
                                        timeout=max(10.0, float(timeout_s)),
                                    )

                                if _SAFE_RENDER["on"]:
                                    payload = {**payload, "safe_render": True}
                                try:
                                    _run_once(payload)
                                except Exception as exc:
                                    # GPU-only engines (Workbench part-ID pass) crash Blender on virtual / headless GPUs.
                                    # Retry once with the CPU path and keep using it for the rest of this process.
                                    if payload.get("safe_render") or not _looks_like_gpu_crash(exc):
                                        raise
                                    _SAFE_RENDER["on"] = True
                                    _run_once({**payload, "safe_render": True})
                                return json.loads(meta_p.read_text(encoding="utf-8"))

                            # -----------------------------------------------------------------
                            # silhouette_fit: per-vertex orthographic silhouette fit of the session scene to the
                            # reference (core_daemon.silhouette_fit), then capture + split fidelity audit.
                            # Kept only if the fidelity overall score does not drop (unless keep_if_worse=true).
                            # -----------------------------------------------------------------
                            if op == "deliver":
                                from .deliver import deliver_session

                                raw_engs = p.get("engines")
                                eng_list = [str(e) for e in raw_engs] if isinstance(raw_engs, list) else None
                                raw_fmts = p.get("formats")
                                fmt_list = [str(f) for f in raw_fmts] if isinstance(raw_fmts, list) else None
                                raw_tl_d = p.get("target_length")
                                tl_val = _as_float(raw_tl_d, 0.0, "target_length", lo=0.01, hi=500.0) if raw_tl_d is not None else None
                                src_override = Path(resolved_base_glb) if resolved_base_glb else None
                                return deliver_session(
                                    store,
                                    sid,
                                    source_path=src_override,
                                    category=(str(p.get("category")) if p.get("category") else None),
                                    platform=(str(p.get("platform")) if p.get("platform") else None),
                                    engines=eng_list,
                                    formats=fmt_list,
                                    collision=_as_bool(p.get("collision"), True),
                                    target_length=tl_val,
                                    ref_4view_path=ref_diff_img,
                                    name=out_name,
                                    task_id=(str(p.get("task_id") or "").strip() or None),
                                )

                            if op == "silhouette_fit":
                                from .silhouette_fit import fit_npz

                                if not ref_diff_img:
                                    raise Problem(422, "silhouette_fit requires params.ref_4view_path")
                                if not blend_p.is_file():
                                    raise Problem(404, f"Session {sid} has no scene.blend yet; run op='init' first")
                                rw_f = _as_int(p.get("render_width"), 1024, "render_width", lo=512, hi=2048)
                                rh_f = _as_int(p.get("render_height"), 768, "render_height", lo=512, hi=2048)
                                samples_f = _as_int(p.get("samples"), 14, "samples", lo=4, hi=64)
                                shots_f = _std_4view_shots(cam_angles, rw=rw_f, rh=rh_f, include_iso=True)
                                backup_blend = tmp_dir / "before_fit.blend"
                                shutil.copy2(blend_p, backup_blend)
                                base_meta = _invoke_runner(
                                    {"op": "capture", "shots": shots_f, "shots_dir": str(tmp_dir / "fit_before"), "samples": samples_f, "studio_lighting": studio_lighting},
                                    "fit_before",
                                    timeout_s=180.0,
                                )
                                before_caps = _persist_captures(base_meta.get("captures") or {}, cap_dir, f"{ts_tag}_fitbefore")
                                before_fid = _fidelity_for(_extract_std_map(before_caps), ref_diff_img, quads_arg, cap_dir / f"fidelity_{sid}_{ts_tag}_before.png")
                                vin_npz, vout_npz = tmp_dir / "fit_in.npz", tmp_dir / "fit_out.npz"
                                ev_meta = _invoke_runner({"op": "export_diff_geo", "out_mesh_npz": str(vin_npz), "protect_rigid": _as_bool(p.get("protect_rigid"), True)}, "fit_export", timeout_s=90.0)
                                ev_info = ev_meta.get("diffGeoExport") or {}
                                if not ev_info.get("ok"):
                                    raise Problem(500, f"export_diff_geo failed: {ev_info.get('error')}")
                                if ev_info.get("silhouetteModifiers") and not _as_bool(p.get("allow_modifiers"), False):
                                    names = ", ".join(f"{o['name']}({'/'.join(o['modifiers'])})" for o in ev_info["silhouetteModifiers"][:6])
                                    raise Problem(409, f"silhouette_fit edits base-mesh vertices, but these objects change their silhouette through modifiers: {names}. "
                                                       "Apply the modifiers first (op='exec'), or pass allow_modifiers=true to fit anyway.")
                                fit_mode = str(p.get("fit_mode") or "lattice").strip().lower()
                                if fit_mode not in ("lattice", "vertex"):
                                    raise Problem(422, "params.fit_mode must be 'lattice' (multi-part safe, default) or 'vertex' (one-piece meshes)")
                                fit_rep = fit_npz(
                                    str(vin_npz),
                                    str(vout_npz),
                                    ref_diff_img,
                                    quadrants=quads_arg,
                                    iters=_as_int(p.get("iters"), 240, "iters", lo=20, hi=1000),
                                    max_disp_ratio=_as_float(p.get("max_disp_ratio"), 0.06, "max_disp_ratio", lo=0.005, hi=0.3),
                                    smooth_weight=_as_float(p.get("smooth_weight"), 2.0, "smooth_weight", lo=0.0, hi=50.0),
                                    proportions=_as_bool(p.get("match_proportions"), True),
                                    mode=fit_mode,
                                    auto_orient=_as_bool(p.get("auto_orient"), False),
                                    front_elevation_deg=float((cam_angles or {}).get("frontElevationDeg") or 0.0),
                                    time_budget_s=_as_float(p.get("time_budget_s"), 120.0, "time_budget_s", lo=5.0, hi=900.0),
                                )
                                if not fit_rep.get("ok"):
                                    raise Problem(500, f"silhouette fit failed: {fit_rep.get('error')}")
                                try:
                                    av_meta = _invoke_runner(
                                        {"op": "apply_diff_geo", "verts_npz": str(vout_npz), "slices": ev_info.get("slices") or [], "studio_lighting": studio_lighting,
                                         "shots": shots_f, "shots_dir": str(tmp_dir / "fit_after"), "samples": samples_f},
                                        "fit_apply",
                                        timeout_s=240.0,
                                    )
                                    after_caps = _persist_captures(av_meta.get("captures") or {}, cap_dir, f"{ts_tag}_fitafter")
                                    after_fid = _fidelity_for(_extract_std_map(after_caps), ref_diff_img, quads_arg, cap_dir / f"fidelity_{sid}_{ts_tag}_after.png")
                                except Exception:
                                    shutil.copy2(backup_blend, blend_p)  # never leave an unscored fit in the session
                                    raise
                                b_score = float(before_fid.get("overallScore") or 0.0)
                                a_score = float(after_fid.get("overallScore") or 0.0)
                                kept = a_score >= b_score - 0.05 or _as_bool(p.get("keep_if_worse"), False)
                                if not kept:
                                    shutil.copy2(backup_blend, blend_p)
                                else:
                                    _record_session_views("silhouette_fit", ["top", "side", "front"])
                                return {
                                    "sessionId": sid,
                                    "op": "silhouette_fit",
                                    "kept": kept,
                                    "fit": fit_rep,
                                    "fidelityBefore": before_fid,
                                    "fidelityAfter": after_fid,
                                    "constructionViews": _record_session_views("silhouette_fit", []) if not kept else ["top", "side", "front"],
                                    "heldOutViews": list((after_fid if kept else before_fid).get("heldOutViews") or []),
                                    "captures": after_caps if kept else before_caps,
                                    "scene": av_meta.get("scene") if kept else base_meta.get("scene"),
                                    "summary": (
                                        f"轮廓拟合{'已保留' if kept else '已回滚'}：综合 {b_score:.1f} -> {a_score:.1f}，"
                                        f"几何 {float(before_fid.get('geometryScore') or 0):.1f} -> {float(after_fid.get('geometryScore') or 0):.1f}，"
                                        f"轮廓 IoU {fit_rep.get('meanIoUBefore')} -> {fit_rep.get('meanIoUAfter')}。"
                                    ),
                                }

                            # -----------------------------------------------------------------
                            # reference_to_3d: align a generated base model to a 4-view sheet and score it.
                            #   1) reference_check (consistency + geometry ceiling)
                            #   2) Blender init imports the base GLB (Tripo / Meshy, `base_glb_path` or `base_asset_id`),
                            #      aligns it to the three orthographic silhouettes and fits the iso camera
                            #   3) 4-view capture -> fidelity, scored on the views the base was not generated from
                            # The session scene.blend keeps the result: continue with silhouette_fit / exec / bake_export.
                            # -----------------------------------------------------------------
                            if op == "reference_to_3d":
                                from . import fidelity as _fid
                                from .reference_to_3d import canonical_reference, summarize_stage

                                if not ref_diff_img:
                                    raise Problem(422, "reference_to_3d requires params.ref_4view_path (a 2x2 sheet: iso, top / front, side)")
                                if not resolved_base_glb:
                                    raise Problem(422, "reference_to_3d requires params.base_glb_path or base_asset_id: the generated model "
                                                       "(Tripo / Meshy GLB) to align to the sheet and score")
                                budget_r = _as_float(p.get("total_timeout_s"), 900.0, "total_timeout_s", lo=120.0, hi=1800.0)
                                deadline_r = time.monotonic() + budget_r

                                def _left(cap_s: float, label: str) -> float:
                                    rem = deadline_r - time.monotonic()
                                    if rem < 15.0:
                                        raise Problem(504, f"reference_to_3d exceeded total_timeout_s={budget_r:.0f}s before {label}")
                                    return min(cap_s, rem)

                                rw_r = _as_int(p.get("render_width"), 1024, "render_width", lo=512, hi=2048)
                                rh_r = _as_int(p.get("render_height"), 768, "render_height", lo=512, hi=2048)
                                samples_r = _as_int(p.get("samples"), 14, "samples", lo=4, hi=64)
                                t_stage = time.monotonic()
                                timings: dict[str, float] = {}

                                def _tick(name: str) -> None:
                                    nonlocal t_stage
                                    now = time.monotonic()
                                    timings[name] = round(now - t_stage, 1)
                                    t_stage = now

                                chk = _fid.reference_check(ref_diff_img, quadrants=quads_arg, out_sheet_path=cap_dir / f"refcheck_{sid}_{ts_tag}.png")
                                if not chk.get("available"):
                                    raise Problem(422, f"reference_check failed: {chk.get('reason')}")
                                _tick("referenceCheck")
                                # Import the base, align it to the three orthographic silhouettes, fit the iso camera,
                                # render, score.
                                # The views the base was generated from are passed as construction_views (default:
                                # iso, the panel an image-to-3D generator is given); the others decide the score.
                                fl_b = chk.get("flips") or {}
                                flip_b = (bool(fl_b.get("topLengthMirrored")), bool(fl_b.get("frontWidthMirrored")))
                                ref_used = ref_diff_img
                                if any(flip_b):
                                    ref_used = canonical_reference(ref_diff_img, cap_dir / f"canonical_{sid}_{ts_tag}.png", flip_b, quadrants=quads_arg)
                                af_bundle_b = build_autofit_ref_bundle(ref_used, tmp_dir / "r2d_fit_bundle.npz", quadrants=quads_arg, size=256)
                                iso_spec_b = None
                                if _as_bool(p.get("fit_iso_camera"), True):
                                    iso_spec_b = {"bundleNpzPath": af_bundle_b["bundleNpzPath"],
                                                  "cameraAngles": cam_angles or af_bundle_b.get("cameraAngles") or {},
                                                  "maxEvals": _as_int(p.get("iso_max_evals"), 40, "iso_max_evals", lo=12, hi=48)}
                                raw_cviews_b = p.get("construction_views")
                                built_b = _fid.normalize_construction_views(raw_cviews_b)
                                if not built_b:
                                    raise Problem(422, "construction_views must be a non-empty list of view names")
                                base_source_b = re.sub(r"[^a-z0-9_-]", "", str(p.get("base_source") or "external").lower())[:24] or "external"
                                preview_b = tmp_dir / "r2d_base.glb"
                                m_base = _invoke_runner(
                                    {"op": "init", "script_path": None, "base_glb_spec": _make_base_glb_spec(af_bundle_b),
                                     "studio_lighting": studio_lighting, "camera_angles": cam_angles,
                                     "shots": _std_4view_shots(cam_angles, rw=rw_r, rh=rh_r, include_iso=True),
                                     "shots_dir": str(tmp_dir / "r2d_base"), "samples": samples_r, "preview_glb_path": str(preview_b),
                                     **({"iso_camera_spec": iso_spec_b} if iso_spec_b else {})},
                                    "r2d_base",
                                    timeout_s=_left(480.0, "base import"),
                                )
                                iso_fit_b = m_base.get("isoCameraFit") if isinstance(m_base.get("isoCameraFit"), dict) else None
                                _save_iso_camera(iso_fit_b)
                                _record_session_views("reference_to_3d", built_b)
                                caps_b = _persist_captures(m_base.get("captures") or {}, cap_dir, f"{ts_tag}_r2dbase")
                                fid_b = _fidelity_for(_extract_std_map(caps_b), ref_used, quads_arg, cap_dir / f"fidelity_{sid}_{ts_tag}_base.png",
                                                      iso_camera_fitted=bool(iso_fit_b and iso_fit_b.get("ok")), construction_views=built_b)
                                _tick("baseAlignAndCapture")
                                imp_b = m_base.get("baseGlbImport") if isinstance(m_base.get("baseGlbImport"), dict) else {}
                                out_r = {
                                    "sessionId": sid,
                                    "op": "reference_to_3d",
                                    "method": "base_glb",
                                    "baseSource": base_source_b,
                                    "blendPath": str(blend_p),
                                    "referenceCheck": {k: chk.get(k) for k in ("verdict", "geometryCeiling", "summary", "worstView", "crossViewAspectErrorPct", "dimensionsRatio", "sheetPath")},
                                    "baseImport": {**{k: v for k, v in imp_b.items() if not isinstance(v, (list, dict))},
                                                   "alignment": {k: v for k, v in (imp_b.get("alignment") or {}).items()
                                                                 if isinstance(v, (int, float, str, bool)) or v is None}},
                                    "referenceUsed": ref_used,
                                    "stages": {"base": summarize_stage(fid_b)},
                                    "captures": caps_b,
                                    "scene": m_base.get("scene"),
                                    "fidelity": fid_b,
                                    "isoCameraFit": iso_fit_b,
                                }
                                if preview_b.is_file():
                                    rec_b = _import_asset(store, preview_b, source="tripo" if base_source_b.startswith("tripo") else "mcp", parent_id=None,
                                                          operation={"kind": "reference_to_3d", "method": "base_glb", "baseSource": base_source_b,
                                                                     "sessionId": sid, "overallScore": fid_b.get("overallScore")},
                                                          name=out_name)
                                    upd_b = store.update_asset_meta(rec_b["id"], name=out_name, category="draft",
                                                                    tags=["reference-to-3d", base_source_b, "mcp"])
                                    out_r["asset"] = _summarize_asset(upd_b, detail)
                                out_r["timingsS"] = timings
                                out_r["summary"] = (
                                    f"参考图{chk.get('verdict')}（几何上限 {float(chk.get('geometryCeiling') or 0):.1f}）；底模来源 {base_source_b}，"
                                    f"已对齐到四视图。模型没见过的视图（{'、'.join(fid_b.get('heldOutViews') or []) or '无'}）"
                                    f"几何 {float(fid_b.get('geometryScore') or 0):.1f} / 外观 {float(fid_b.get('appearanceScore') or 0):.1f} / "
                                    f"综合 {float(fid_b.get('overallScore') or 0):.1f}；生成所用视图（{'、'.join(built_b)}）自洽度 "
                                    f"{float(fid_b.get('constructionScore') or 0):.1f}，不计入综合。"
                                )
                                return out_r

                            # -----------------------------------------------------------------
                            # Step 3 Product Upgrade: Strict 3-Stage Decoupled `auto_pipeline`!
                            #   Stage 1: Pure Geometry Build + In-Process Joint Auto-Fit (ZERO texture projection)
                            #   Stage 2: Pure Geometry/Ruler Gate Audit (NO texture projection masking geometry!)
                            #   Stage 3: Native Tri-View Texture Projection + 1-Shot Gamma-Aware Auto-Tone Calibration
                            #            + Optional 2048px Full-PBR Bake & Import!
                            # -----------------------------------------------------------------
                            if op == "auto_pipeline":
                                if not ref_diff_img:
                                    raise Problem(422, "auto_pipeline requires params.ref_4view_path")
                                ref_img_str = ref_diff_img
                                raw_tg = p.get("transform_groups")
                                if raw_tg is not None and not isinstance(raw_tg, list):
                                    raise Problem(422, "params.transform_groups must be a list")
                                t_groups = list(raw_tg or [])
                                raw_ps = p.get("param_space")
                                if raw_ps is not None and not isinstance(raw_ps, dict):
                                    raise Problem(422, "params.param_space must be a dict")
                                p_space = dict(raw_ps or {})
                                if p_space and not resolved_script:
                                    raise Problem(422, "params.param_space requires params.script or params.script_path")

                                rw_pipe = _as_int(p.get("render_width"), 1024, "render_width", lo=512, hi=2048)
                                rh_pipe = _as_int(p.get("render_height"), 768, "render_height", lo=512, hi=2048)
                                samples_pipe = _as_int(p.get("samples"), 14, "samples", lo=4, hi=64)
                                total_budget = _as_float(p.get("total_timeout_s"), 360.0, "total_timeout_s", lo=60.0, hi=900.0)
                                deadline_ts = time.monotonic() + total_budget

                                def _stage_timeout(cap_s: float, stage_label: str) -> float:
                                    rem = deadline_ts - time.monotonic()
                                    if rem < 12.0:
                                        raise Problem(504, f"auto_pipeline exceeded total_timeout_s={total_budget:.0f}s before {stage_label}")
                                    return min(cap_s, rem)

                                pipe_out: dict[str, Any] = {
                                    "sessionId": sid,
                                    "op": "auto_pipeline",
                                    "blendPath": str(blend_p),
                                    "cameraAngleEstimate": cam_angles,
                                    "studioLightingEstimate": studio_lighting,
                                }
                                # STAGE 0 (Optional): Cross-View Reference Rectifier & Canonical Hull Curves!
                                bp_curves_s1: dict[str, Any] | None = None
                                if _as_bool(p.get("rectify_reference"), False):
                                    rect_p_pipe = cap_dir / f"rectified_{sid}_{ts_tag}.png"
                                    rect_res_pipe = rectify_4view_blueprint(
                                        ref_img_str,
                                        rect_p_pipe,
                                        quadrants=quads_arg,
                                        target_length=_as_float(p.get("target_length"), 2.0, "target_length", lo=0.05, hi=500.0),
                                    )
                                    if rect_res_pipe.get("ok") and rect_res_pipe.get("rectifiedPath"):
                                        ref_img_str = str(rect_res_pipe["rectifiedPath"])
                                        quads_arg = None
                                        bp_curves_s1 = rect_res_pipe.get("canonicalCurves")
                                        cam_angles = estimate_reference_camera_angles(ref_img_str, quadrants=None)
                                        if studio_lighting is not None:
                                            studio_lighting = estimate_reference_lighting(ref_img_str, quadrants=None)
                                        pipe_out["referenceRectification"] = rect_res_pipe
                                        pipe_out["cameraAngleEstimate"] = cam_angles
                                        pipe_out["studioLightingEstimate"] = studio_lighting

                                # STAGE 1: Pure Geometry Lock + 3D Silhouette FFD Snap + Explicit Auto-Fit + ISO/Front Camera Solver
                                do_snap = _as_bool(p.get("silhouette_snap"), True)
                                do_iso_fit = _as_bool(p.get("fit_iso_camera"), True)
                                cage_af_s1 = _as_bool(p.get("base_cage_autofit"), False)
                                snap_spec_s1 = _build_silhouette_snap_spec(ref_img_str, quads_arg, cam_angles) if do_snap else None
                                af_bundle = None
                                if resolved_base_glb or t_groups or cage_af_s1 or (resolved_script and p_space) or do_iso_fit:
                                    af_bundle = build_autofit_ref_bundle(
                                        ref_img_str,
                                        tmp_dir / "ref_fit_bundle.npz",
                                        quadrants=quads_arg,
                                        size=_as_int(p.get("autofit_size"), 256, "autofit_size", lo=128, hi=384),
                                    )
                                base_glb_spec_s1 = _make_base_glb_spec(af_bundle)
                                iso_spec_s1 = (
                                    {
                                        "bundleNpzPath": af_bundle["bundleNpzPath"],
                                        "cameraAngles": cam_angles or (af_bundle.get("cameraAngles") if af_bundle else {}),
                                        "maxEvals": _as_int(p.get("iso_max_evals"), 32, "iso_max_evals", lo=12, hi=48),
                                    }
                                    if (do_iso_fit and af_bundle)
                                    else None
                                )

                                s1_meta: dict[str, Any] = {}
                                if t_groups or cage_af_s1 or (resolved_script and p_space):
                                    if not resolved_script and not resolved_base_glb and not blend_p.is_file():
                                        raise Problem(422, "auto_pipeline needs params.script/script_path, params.base_asset_id/base_glb_path, or an existing session scene.blend")
                                    af_spec = {
                                        **(af_bundle or {}),
                                        "maxEvals": _as_int(p.get("max_evals"), 32, "max_evals", lo=4, hi=96),
                                        "transformGroups": t_groups,
                                        "cageAutofit": cage_af_s1,
                                        "includeIso": _as_bool(p.get("autofit_include_iso"), True),
                                        "paramSpace": p_space,
                                    }
                                    s1_meta = _invoke_runner(
                                        {
                                            "op": "auto_fit",
                                            "base_glb_spec": base_glb_spec_s1,
                                            "script_path": resolved_script,
                                            "blueprint_curves": bp_curves_s1,
                                            "clear_scene": bool(resolved_script or resolved_base_glb),
                                            "strip_triview_projection": True,
                                            "studio_lighting": studio_lighting,
                                            "silhouette_snap_spec": snap_spec_s1,
                                            "iso_camera_spec": iso_spec_s1,
                                            "autofit_spec": af_spec,
                                            "shots": [],
                                            "shots_dir": str(tmp_dir / "s1_autofit"),
                                        },
                                        "pipe_s1_autofit",
                                        timeout_s=_stage_timeout(240.0, "Stage 1 auto_fit"),
                                    )
                                    af_res = s1_meta.get("autoFit") or {}
                                    if af_res.get("ok") is False:
                                        raise Problem(422, f"Stage 1 auto_fit failed: {af_res.get('error') or 'unknown error'}")
                                    pipe_out["stage1AutoFit"] = af_res
                                elif resolved_script or resolved_base_glb:
                                    s1_meta = _invoke_runner(
                                        {
                                            "op": "init",
                                            "base_glb_spec": base_glb_spec_s1,
                                            "script_path": resolved_script,
                                            "blueprint_curves": bp_curves_s1,
                                            "studio_lighting": studio_lighting,
                                            "silhouette_snap_spec": snap_spec_s1,
                                            "iso_camera_spec": iso_spec_s1,
                                            "shots": [],
                                            "shots_dir": str(tmp_dir / "s1_init_shots"),
                                        },
                                        "pipe_s1_init",
                                        timeout_s=_stage_timeout(180.0, "Stage 1 init"),
                                    )
                                    pipe_out["stage1AutoFit"] = {"skipped": True, "reason": "No transform_groups or param_space provided"}
                                elif not blend_p.is_file():
                                    raise Problem(422, "auto_pipeline needs params.script/script_path, params.base_asset_id/base_glb_path, or an existing session scene.blend")
                                else:
                                    if snap_spec_s1 or iso_spec_s1:
                                        s1_meta = _invoke_runner(
                                            {
                                                "op": "silhouette_snap" if snap_spec_s1 else "fit_iso_camera",
                                                "strip_triview_projection": bool(snap_spec_s1),
                                                "studio_lighting": studio_lighting,
                                                "silhouette_snap_spec": snap_spec_s1,
                                                "iso_camera_spec": iso_spec_s1,
                                                "shots": [],
                                                "shots_dir": str(tmp_dir / "s1_snap_iso"),
                                            },
                                            "pipe_s1_snap_iso",
                                            timeout_s=_stage_timeout(120.0, "Stage 1 snap/iso"),
                                        )
                                    pipe_out["stage1AutoFit"] = {"skipped": True, "reason": "No transform_groups or param_space provided"}

                                if s1_meta.get("baseGlbImport") is not None:
                                    pipe_out["stage1BaseGlbImport"] = s1_meta["baseGlbImport"]

                                if s1_meta.get("silhouetteSnap") is not None:
                                    pipe_out["stage1SilhouetteSnap"] = s1_meta["silhouetteSnap"]
                                iso_fit = s1_meta.get("isoCameraFit")
                                if iso_fit is not None:
                                    pipe_out["stage1IsoCameraFit"] = iso_fit
                                if isinstance(iso_fit, dict) and iso_fit.get("ok"):
                                    cam_angles = dict(cam_angles or {})
                                    cam_angles["isoAzimuthDeg"] = iso_fit["isoAzimuthDeg"]
                                    cam_angles["isoElevationDeg"] = iso_fit["isoElevationDeg"]
                                    cam_angles["isoLens"] = iso_fit["isoLens"]
                                    cam_angles["distanceMult"] = iso_fit.get("distanceMult", round(1.82 * (float(iso_fit["isoLens"]) / 45.0), 3))
                                    if iso_fit.get("frontElevationDeg") is not None:
                                        cam_angles["frontElevationDeg"] = iso_fit["frontElevationDeg"]
                                    pipe_out["cameraAngleEstimate"] = cam_angles

                                # STAGE 2: Pure Geometry & Layer F Ruler Gate (strip any prior __TVP_* nodes!)
                                s2_shots = _std_4view_shots(cam_angles, rw=rw_pipe, rh=rh_pipe, include_iso=True)
                                s2_meta = _invoke_runner(
                                    {
                                        "op": "capture",
                                        "strip_triview_projection": True,
                                        "studio_lighting": studio_lighting,
                                        "shots": s2_shots,
                                        "shots_dir": str(tmp_dir / "s2_shots"),
                                        "samples": samples_pipe,
                                    },
                                    "pipe_s2_gate",
                                    timeout_s=_stage_timeout(120.0, "Stage 2 geometry gate"),
                                )
                                s2_caps = _persist_captures(s2_meta.get("captures") or {}, cap_dir, f"{ts_tag}_s2geom")
                                s2_audit = _run_cv_audit_bundle(
                                    _extract_std_map(s2_caps),
                                    ref_img_str,
                                    cap_dir,
                                    f"{ts_tag}_s2geom",
                                    quads_arg,
                                    run_critic=True,
                                    runner_meta=s2_meta,
                                )
                                if unscored:
                                    raise _kept(unscored[0], {**pipe_out, "haltedAtStage": 2, "scene": s2_meta.get("scene"), "captures": s2_caps, **s2_audit},
                                                "The geometry is kept in the session. When the reviewer answers again, call auto_pipeline without script and base model: it goes on from this scene.")
                                s2_dd = s2_audit.get("dualDiff") or {}
                                s2_cr = s2_audit.get("criticAudit") or {}
                                s2_viols = list(s2_dd.get("contractViolations") or [])
                                raw_s2_sc = s2_cr.get("criticScore") if s2_cr.get("criticScore") is not None else s2_dd.get("overallScore")
                                s2_score = float(raw_s2_sc) if raw_s2_sc is not None else 0.0

                                has_explicit_min = ("min_geometry_score" in p)
                                has_explicit_rzv = ("require_zero_violations" in p)
                                strict_gate = _as_bool(
                                    p.get("strict_geometry_gate"),
                                    default=(has_explicit_min or has_explicit_rzv),
                                )
                                default_min_geom = 85.0 if (strict_gate and not has_explicit_min) else 0.0
                                min_geom_score = _as_float(
                                    p.get("min_geometry_score"),
                                    default_min_geom,
                                    "min_geometry_score",
                                    lo=0.0,
                                    hi=100.0,
                                )
                                req_zero_viol = _as_bool(
                                    p.get("require_zero_violations"),
                                    default=strict_gate,
                                )
                                gate_passed = bool(s2_dd) and (s2_score >= min_geom_score) and (not req_zero_viol or len(s2_viols) == 0)

                                pipe_out["stage2GeometryGate"] = {
                                    "passed": gate_passed,
                                    "strictGate": strict_gate,
                                    "minGeometryScore": min_geom_score,
                                    "requireZeroViolations": req_zero_viol,
                                    "geometryOverallScore": s2_dd.get("overallScore"),
                                    "geometryCriticScore": s2_cr.get("criticScore"),
                                    "contractViolationCount": len(s2_viols),
                                    "contractViolations": s2_viols,
                                    "dualDiffSheetPath": s2_dd.get("dualDiffSheetPath"),
                                    "captures": s2_caps,
                                }
                                pipe_out["scene"] = s2_meta.get("scene")

                                if strict_gate and not gate_passed:
                                    pipe_out["haltedAtStage"] = 2
                                    pipe_out["captures"] = s2_caps
                                    pipe_out.update(s2_audit)
                                    return pipe_out

                                # STAGE 3: Native AI-GLB Tone Calibration + Optional Normal-Gated 4-View / Missing-View Projection!
                                vw_pipe = _resolve_proj_view_weights()
                                skip_proj = _as_bool(p.get("skip_projection"), False)
                                if vw_pipe is not None and all(v <= 1e-3 for v in vw_pipe.values()):
                                    skip_proj = True
                                auto_tone = _as_bool(p.get("auto_tone_calibrate"), True)
                                do_native_pbr_cal = _as_bool(
                                    p.get("native_tone_calibrate"),
                                    bool(resolved_base_glb is not None),
                                )
                                native_pbr_spec: dict[str, Any] | None = None
                                if do_native_pbr_cal and auto_tone:
                                    # Derive exact per-channel RGB gain directly from Stage 2's already-rendered 4-view audit!
                                    pv_s2 = (s2_audit.get("dualDiff") or {}).get("perView") or {}
                                    # Weight non-projected native views (side/front/iso, plus top if not overwritten by TOP projection)
                                    top_projected = (not skip_proj) and (vw_pipe is None or vw_pipe.get("top", 1.0) > 0.4)
                                    src_views = ("side", "front", "iso") if top_projected else ("side", "front", "iso", "top")
                                    ref_acc = [0.0, 0.0, 0.0]
                                    ren_acc = [0.0, 0.0, 0.0]
                                    w_acc_v = 0.0
                                    for vk_n in src_views:
                                        vi_n = pv_s2.get(vk_n) or {}
                                        r_rgb = vi_n.get("refMeanRGB")
                                        o_rgb = vi_n.get("renderMeanRGB")
                                        ov_n = int(vi_n.get("overlapPixels") or 0)
                                        if ov_n > 40 and isinstance(r_rgb, (list, tuple)) and isinstance(o_rgb, (list, tuple)) and len(r_rgb) == 3 and len(o_rgb) == 3:
                                            wv = 1.6 if vk_n == "side" else (1.2 if vk_n == "front" else 1.0)
                                            for ci in range(3):
                                                ref_acc[ci] += wv * float(r_rgb[ci])
                                                ren_acc[ci] += wv * float(o_rgb[ci])
                                            w_acc_v += wv
                                    rgb_gain_n = [1.0, 1.0, 1.0]
                                    if w_acc_v > 0.0:
                                        r_avg = [c / w_acc_v for c in ref_acc]
                                        o_avg = [c / w_acc_v for c in ren_acc]
                                        lum_r = 0.299 * r_avg[0] + 0.587 * r_avg[1] + 0.114 * r_avg[2]
                                        lum_o = 0.299 * o_avg[0] + 0.587 * o_avg[1] + 0.114 * o_avg[2]
                                        lum_ratio = max(0.55, min(2.10, lum_r / max(18.0, lum_o)))
                                        base_g = max(0.45, min(2.80, lum_ratio ** 1.9))
                                        rgb_gain_n = []
                                        for rc, oc in zip(r_avg, o_avg):
                                            ch_r = max(0.80, min(1.30, (rc / max(15.0, oc)) / max(0.25, lum_ratio)))
                                            rgb_gain_n.append(round(max(0.45, min(2.90, base_g * (ch_r ** 1.5))), 3))
                                    native_pbr_spec = {
                                        "enabled": True,
                                        "dechrome": _as_bool(p.get("base_dechrome_pbr"), False),
                                        "metallicScale": _as_float(p.get("base_metallic_scale"), 0.36, "base_metallic_scale", lo=0.0, hi=1.0),
                                        "metallicMax": _as_float(p.get("base_metallic_max"), 0.34, "base_metallic_max", lo=0.0, hi=1.0),
                                        "roughnessMin": _as_float(p.get("base_roughness_min"), 0.42, "base_roughness_min", lo=0.0, hi=0.95),
                                        "saturationBoost": _as_float(p.get("base_saturation_boost"), 1.18, "base_saturation_boost", lo=0.5, hi=2.0),
                                        "rgbGain": rgb_gain_n,
                                    }

                                if not skip_proj:
                                    iso_w_pipe = _as_float(p.get("proj_iso_weight"), 0.16, "proj_iso_weight", lo=0.0, hi=1.0)
                                    if vw_pipe is not None and vw_pipe.get("iso", 1.0) <= 1e-3:
                                        iso_w_pipe = 0.0
                                    init_lifts: dict[str, Any] = {
                                        "liftTop": _as_float(p.get("proj_lift_top"), 1.0, "proj_lift_top", lo=0.4, hi=3.5),
                                        "liftSide": _as_float(p.get("proj_lift_side"), 1.0, "proj_lift_side", lo=0.4, hi=3.5),
                                        "liftFront": _as_float(p.get("proj_lift_front"), 1.0, "proj_lift_front", lo=0.4, hi=3.5),
                                        "liftIso": _as_float(p.get("proj_lift_iso"), 1.0, "proj_lift_iso", lo=0.4, hi=3.5),
                                    }
                                    final_lifts: dict[str, Any] = dict(init_lifts)
                                    tone_log: dict[str, Any] = {"enabled": auto_tone, "initialLifts": dict(init_lifts)}
                                    if native_pbr_spec is not None:
                                        tone_log["nativePbrCalibration"] = dict(native_pbr_spec)
                                    # Build material-aware de-lit, bleed-padded RGBA projection maps (TOP+SIDE+FRONT+ISO) ONCE!
                                    base_proj_maps = prepare_triview_projection_maps(
                                        ref_img_str,
                                        tmp_dir / "triview_proj",
                                        quadrants=quads_arg,
                                        blend_strength=_as_float(p.get("proj_blend_strength"), 0.85, "proj_blend_strength", lo=0.0, hi=1.0),
                                        delight_strength=_as_float(p.get("proj_delight_strength"), 0.45, "proj_delight_strength", lo=0.0, hi=1.0),
                                        include_iso=(iso_w_pipe > 1e-3),
                                    )

                                    if auto_tone:
                                        # Pass 3A: Non-destructive probe (save_blend=False!) at 512x384 to solve per-view RGB lifts!
                                        spec_3a = _build_triview_spec(ref_img_str, tmp_dir / "triview_proj", quads_arg, cam_angles, lifts_override=init_lifts, base_maps_spec=base_proj_maps)
                                        m_3a = _invoke_runner(
                                            {
                                                "op": "exec",
                                                "script_path": None,
                                                "save_blend": False,
                                                "studio_lighting": studio_lighting,
                                                "native_pbr_spec": native_pbr_spec,
                                                "triview_proj_spec": spec_3a,
                                                "shots": _std_4view_shots(cam_angles, rw=512, rh=384, include_iso=(iso_w_pipe > 1e-3)),
                                                "shots_dir": str(tmp_dir / "s3a_shots"),
                                                "samples": 10,
                                            },
                                            "pipe_s3a_tone_probe",
                                            timeout_s=_stage_timeout(120.0, "Stage 3A tone probe"),
                                        )
                                        caps_3a = m_3a.get("captures") or {}
                                        probe_keys = ("top", "side", "front", "iso") if iso_w_pipe > 1e-3 else ("top", "side", "front")
                                        probe_views = {k: caps_3a[k] for k in probe_keys if k in caps_3a and Path(caps_3a[k]).is_file()}
                                        deltas_3a: dict[str, Any] = {}
                                        if probe_views:
                                            dd_3a = compute_dual_layer_diff(
                                                probe_views,
                                                ref_img_str,
                                                tmp_dir / "s3a_probe_diff.png",
                                                quadrants=quads_arg,
                                                tile_size=384,
                                            )
                                            pv_3a = dd_3a.get("perView") or {}
                                            for vk, lk, rgb_k in (
                                                ("top", "liftTop", "liftTopRGB"),
                                                ("side", "liftSide", "liftSideRGB"),
                                                ("front", "liftFront", "liftFrontRGB"),
                                                ("iso", "liftIso", "liftIsoRGB"),
                                            ):
                                                vinfo = pv_3a.get(vk) or {}
                                                d_rgb = vinfo.get("meanToneDeltaRGB")
                                                ref_l = vinfo.get("refMeanLum")
                                                ren_l = vinfo.get("renderMeanLum")
                                                ov_px = int(vinfo.get("overlapPixels") or 0)
                                                if ov_px > 40 and ref_l is not None and ren_l is not None and float(ren_l) > 10.0:
                                                    dL = float(ren_l) - float(ref_l)
                                                    # Gamma-aware linear albedo scaling for Cycles AgX (damped gamma=2.0)
                                                    ratio = max(0.55, min(1.85, float(ref_l) / max(20.0, float(ren_l))))
                                                    base_l = round(max(0.55, min(2.45, float(init_lifts[lk]) * (ratio ** 2.0))), 3)
                                                    final_lifts[lk] = base_l
                                                    # Calibrate RGB gain per channel from the measured reference.
                                                    ref_rgb_m = vinfo.get("refMeanRGB")
                                                    ren_rgb_m = vinfo.get("renderMeanRGB")
                                                    if isinstance(ref_rgb_m, (list, tuple)) and isinstance(ren_rgb_m, (list, tuple)) and len(ref_rgb_m) == 3 and len(ren_rgb_m) == 3:
                                                        rgb_lifts = []
                                                        for rc, oc in zip(ref_rgb_m, ren_rgb_m):
                                                            ch_r = max(0.80, min(1.25, (float(rc) / max(15.0, float(oc))) / max(0.25, ratio)))
                                                            rgb_lifts.append(round(max(0.50, min(2.60, base_l * (ch_r ** 1.6))), 3))
                                                        final_lifts[rgb_k] = rgb_lifts
                                                    deltas_3a[vk] = {
                                                        "meanToneDeltaRGB": d_rgb,
                                                        "refMeanLum": ref_l,
                                                        "renderMeanLum": ren_l,
                                                        "dLum": round(dL, 2),
                                                    }
                                        tone_log["probeToneDeltas"] = deltas_3a
                                        tone_log["calibratedLifts"] = dict(final_lifts)

                                    # Pass 3B: Idempotent final Projection (+ Native PBR Calibration) with calibrated RGB lifts + full 4-view audit!
                                    spec_3b = _build_triview_spec(ref_img_str, tmp_dir / "triview_proj", quads_arg, cam_angles, lifts_override=final_lifts, base_maps_spec=base_proj_maps)
                                    m_3b = _invoke_runner(
                                        {
                                            "op": "exec",
                                            "script_path": None,
                                            "save_blend": True,
                                            "studio_lighting": studio_lighting,
                                            "native_pbr_spec": native_pbr_spec,
                                            "triview_proj_spec": spec_3b,
                                            "shots": _std_4view_shots(cam_angles, rw=rw_pipe, rh=rh_pipe, include_iso=True),
                                            "shots_dir": str(tmp_dir / "s3b_shots"),
                                            "samples": samples_pipe,
                                        },
                                        "pipe_s3b_final",
                                        timeout_s=_stage_timeout(150.0, "Stage 3B final projection"),
                                    )
                                    _record_session_views("project_ref_textures", _proj_views_from_spec(spec_3b))
                                    final_caps = _persist_captures(m_3b.get("captures") or {}, cap_dir, f"{ts_tag}_s3final")
                                    final_audit = _run_cv_audit_bundle(
                                        _extract_std_map(final_caps),
                                        ref_img_str,
                                        cap_dir,
                                        f"{ts_tag}_s3final",
                                        quads_arg,
                                        run_critic=True,
                                        runner_meta=m_3b,
                                    )
                                    pipe_out["stage3ToneCalibration"] = tone_log
                                    if m_3b.get("nativePbrCalibration"):
                                        pipe_out["nativePbrCalibration"] = m_3b.get("nativePbrCalibration")
                                    pipe_out["triviewProjection"] = m_3b.get("triviewProjection")
                                    pipe_out["captures"] = final_caps
                                    pipe_out["scene"] = m_3b.get("scene")
                                    pipe_out.update(final_audit)
                                elif native_pbr_spec is not None:
                                    # Native AI-GLB PBR Tone Calibration WITHOUT projection (keeps 100% sharp native 4K textures!)
                                    m_3n = _invoke_runner(
                                        {
                                            "op": "exec",
                                            "script_path": None,
                                            "save_blend": True,
                                            "studio_lighting": studio_lighting,
                                            "native_pbr_spec": native_pbr_spec,
                                            "shots": _std_4view_shots(cam_angles, rw=rw_pipe, rh=rh_pipe, include_iso=True),
                                            "shots_dir": str(tmp_dir / "s3n_shots"),
                                            "samples": samples_pipe,
                                        },
                                        "pipe_s3_native_tone",
                                        timeout_s=_stage_timeout(150.0, "Stage 3 native PBR tone calibration"),
                                    )
                                    final_caps = _persist_captures(m_3n.get("captures") or {}, cap_dir, f"{ts_tag}_s3native")
                                    final_audit = _run_cv_audit_bundle(
                                        _extract_std_map(final_caps),
                                        ref_img_str,
                                        cap_dir,
                                        f"{ts_tag}_s3native",
                                        quads_arg,
                                        run_critic=True,
                                        runner_meta=m_3n,
                                    )
                                    pipe_out["stage3ToneCalibration"] = {"projectionSkipped": True, "nativePbrCalibration": native_pbr_spec}
                                    pipe_out["nativePbrCalibration"] = m_3n.get("nativePbrCalibration")
                                    pipe_out["captures"] = final_caps
                                    pipe_out["scene"] = m_3n.get("scene")
                                    pipe_out.update(final_audit)
                                else:
                                    pipe_out["stage3ToneCalibration"] = {"skipped": True}
                                    pipe_out["captures"] = s2_caps
                                    pipe_out.update(s2_audit)

                                # Optional Stage 3C: Full 2048px PBR Bake & GLB Import!
                                if _as_bool(p.get("bake_export"), False):
                                    out_glb_pipe = tmp_dir / "exported_pipeline.glb"
                                    tiles_pipe = tmp_dir / "tiles_pipeline"
                                    exp_meta = _invoke_runner(
                                        {
                                            "op": "bake_export",
                                            "strip_triview_projection": skip_proj,
                                            "camera_angles": cam_angles,
                                            "studio_lighting": studio_lighting,
                                            "out_glb": str(out_glb_pipe),
                                            "preserve_parts": preserve_parts,
                                            "tiles_dir": str(tiles_pipe),
                                            "bake_ao": _as_bool(p.get("bake_ao"), True),
                                            "bake_pbr": _as_bool(p.get("bake_pbr"), True),
                                            "ao_resolution": _as_int(p.get("ao_resolution"), 2048, "ao_resolution", lo=512, hi=4096),
                                            "ao_samples": _as_int(p.get("ao_samples"), 32, "ao_samples", lo=8, hi=128),
                                            "ao_strength": _as_float(p.get("ao_strength"), 0.0, "ao_strength", lo=0.0, hi=0.55),
                                            "preserve_world_coords": _as_bool(p.get("preserve_world_coords"), True),
                                            "render_4view": _as_bool(p.get("render_4view"), True),
                                            "render_width": rw_pipe,
                                            "render_height": rh_pipe,
                                        },
                                        "pipe_s3c_bake",
                                        timeout_s=_stage_timeout(240.0, "Stage 3C bake_export"),
                                    )
                                    if not out_glb_pipe.is_file():
                                        raise Problem(500, "Stage 3C bake_export completed without producing an exported GLB")
                                    pipe_out.update(
                                        _import_baked_export(
                                            exp_meta,
                                            out_glb_pipe,
                                            cap_dir,
                                            ts_tag,
                                            ref_img_str,
                                            p.get("ref_views"),
                                        )
                                    )
                                if unscored:
                                    raise _kept(unscored[0], pipe_out, only_the_audit)
                                return pipe_out

                            # -----------------------------------------------------------------
                            # Phase 3: Autonomous GPU-Differentiable Closed-Loop Refinement Engine
                            # (`op="auto_refine_loop"`):
                            #   Round 0: Baseline build/import + strict monotonic checkpoint
                            #   Round 1..K: RTX 5090 D Differentiable 4-View Geometry + Cycles-in-the-Loop
                            #               Inverse-PBR (BaseColor/Normal/Roughness/Metallic) with strict
                            #               monotonic rollback until >= pass_threshold & 0 violations or converged!
                            # -----------------------------------------------------------------
                            if op == "auto_refine_loop":
                                import subprocess

                                if not ref_diff_img:
                                    raise Problem(422, "auto_refine_loop requires params.ref_4view_path")
                                ref_img_str = str(ref_diff_img)
                                rect_res_loop: dict[str, Any] | None = None
                                bp_curves_loop: dict[str, Any] | None = None
                                if _as_bool(p.get("rectify_reference"), False):
                                    rect_p_loop = cap_dir / f"rectified_{sid}_{ts_tag}.png"
                                    rect_res_loop = rectify_4view_blueprint(
                                        ref_img_str,
                                        rect_p_loop,
                                        quadrants=quads_arg,
                                        target_length=_as_float(p.get("target_length"), 2.0, "target_length", lo=0.05, hi=500.0),
                                    )
                                    if rect_res_loop.get("ok") and rect_res_loop.get("rectifiedPath"):
                                        ref_img_str = str(rect_res_loop["rectifiedPath"])
                                        quads_arg = None
                                        bp_curves_loop = rect_res_loop.get("canonicalCurves")
                                        cam_angles = estimate_reference_camera_angles(ref_img_str, quadrants=None)
                                        if studio_lighting is not None:
                                            studio_lighting = estimate_reference_lighting(ref_img_str, quadrants=None)
                                raw_ps_l = p.get("param_space")
                                p_space_l = dict(raw_ps_l) if isinstance(raw_ps_l, dict) else {}
                                pass_thr = _as_float(p.get("pass_threshold"), 99.0, "pass_threshold", lo=50.0, hi=100.0)
                                # accept_metric: "fidelity" (split geometry/appearance/structure score, core_daemon.fidelity) or
                                # "legacy" (dual-diff + local CV critic).
                                accept_metric = str(p.get("accept_metric") or "fidelity").strip().lower()
                                if accept_metric not in ("fidelity", "legacy"):
                                    raise Problem(422, "params.accept_metric must be 'fidelity' or 'legacy'")
                                fid_pass = _as_float(p.get("fidelity_pass_threshold"), 92.0, "fidelity_pass_threshold", lo=50.0, hi=100.0)
                                enable_vertex_fit = _as_bool(p.get("enable_vertex_fit"), True)
                                vfit_iters = _as_int(p.get("vertex_fit_iters"), 240, "vertex_fit_iters", lo=40, hi=800)
                                vfit_max_disp = _as_float(p.get("vertex_fit_max_disp"), 0.06, "vertex_fit_max_disp", lo=0.01, hi=0.2)
                                max_rounds = _as_int(p.get("max_rounds"), 3, "max_rounds", lo=1, hi=6)
                                gpu_geo_steps = _as_int(p.get("gpu_geo_steps"), 120, "gpu_geo_steps", lo=40, hi=300)
                                gpu_pbr_steps = _as_int(p.get("gpu_pbr_steps"), 280, "gpu_pbr_steps", lo=60, hi=600)
                                gpu_tex_res = _as_int(p.get("gpu_tex_res"), 1024, "gpu_tex_res", lo=512, hi=2048)
                                rw_loop = _as_int(p.get("render_width"), 1024, "render_width", lo=512, hi=2048)
                                rh_loop = _as_int(p.get("render_height"), 768, "render_height", lo=512, hi=2048)
                                samples_loop = _as_int(p.get("samples"), 14, "samples", lo=4, hi=64)
                                total_budget = _as_float(p.get("total_timeout_s"), 600.0, "total_timeout_s", lo=90.0, hi=1200.0)
                                deadline_ts = time.monotonic() + total_budget

                                def _loop_timeout(cap_s: float, label: str) -> float:
                                    rem = deadline_ts - time.monotonic()
                                    if rem < 15.0:
                                        raise Problem(504, f"auto_refine_loop exceeded total_timeout_s={total_budget:.0f}s before {label}")
                                    return min(cap_s, rem)

                                repo_root = Path(__file__).resolve().parent.parent

                                def _run_gpu_opt(mode_g: str, req_payload: dict[str, Any], tag_g: str) -> dict[str, Any]:
                                    r_p = tmp_dir / f"gpu_req_{tag_g}.json"
                                    o_p = tmp_dir / f"gpu_out_{tag_g}.json"
                                    r_p.write_text(json.dumps(req_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                                    proc = subprocess.run(
                                        [gpu_py, "-m", "core_daemon.gpu_diff_opt", mode_g, str(r_p), str(o_p)],
                                        cwd=str(repo_root),
                                        capture_output=True,
                                        text=True,
                                        timeout=max(20.0, _loop_timeout(180.0, f"gpu_{mode_g}")),
                                    )
                                    if o_p.is_file():
                                        try:
                                            parsed_out = json.loads(o_p.read_text(encoding="utf-8"))
                                        except (OSError, ValueError) as exc:
                                            return {
                                                "ok": False,
                                                "error": f"gpu_diff_opt({mode_g}) produced unreadable/corrupt JSON ({exc}); exit={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}",
                                            }
                                        if not isinstance(parsed_out, dict):
                                            return {"ok": False, "error": f"gpu_diff_opt({mode_g}) output JSON was not an object"}
                                        return parsed_out
                                    return {"ok": False, "error": f"gpu_diff_opt({mode_g}) exit={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}"}

                                def _fid_of(aud: dict[str, Any]) -> dict[str, Any]:
                                    f_rep = aud.get("fidelity") if isinstance(aud.get("fidelity"), dict) else {}
                                    return {} if f_rep.get("error") else f_rep

                                def _require_scores(aud: dict[str, Any]) -> None:
                                    """Without the scores that were asked for the loop stops: another measure does not decide in their place."""
                                    cause = unscored[0] if unscored else None
                                    if cause is None and accept_metric == "fidelity" and _fid_of(aud).get("overallScore") is None:
                                        reason = (aud.get("fidelity") or {}).get("error") or "no views were rendered"
                                        cause = Problem(422, f"The fidelity score of this scene cannot be computed: {reason}.", code="FIDELITY_NO_SCORE")
                                    if cause is not None:
                                        raise _kept(cause, {"sessionId": sid, "op": op, "blendPath": str(blend_p), "roundHistory": round_history,
                                                            "captures": best_caps, "scene": best_scene, **best_audit},
                                                    "The best scene so far is kept in the session. With the cause removed, call auto_refine_loop without script and base model: it goes on from this scene.")

                                def _score_tuple(aud: dict[str, Any]) -> tuple[float, float, float, int]:
                                    dd_s = float((aud.get("dualDiff") or {}).get("overallScore") or 0.0)
                                    cv_s = float((aud.get("criticAudit") or {}).get("criticScore") or 0.0)
                                    viol_n = len((aud.get("dualDiff") or {}).get("contractViolations") or [])
                                    comp = round(0.50 * dd_s + 0.50 * cv_s, 3)
                                    if accept_metric == "fidelity":
                                        # legacy ruler violations do not gate the fidelity metric
                                        return round(float(aud["fidelity"]["overallScore"]), 3), dd_s, cv_s, 0
                                    return comp, dd_s, cv_s, viol_n

                                def _reached(aud: dict[str, Any]) -> bool:
                                    if accept_metric == "fidelity":
                                        f_rep = _fid_of(aud)
                                        if f_rep.get("geometryScore") is None:
                                            return False
                                        ceil = float(((f_rep.get("reference") or {}).get("geometryCeiling")) or 100.0)
                                        # the ceiling is orthographic: compare like with like
                                        g_cmp = f_rep.get("orthoGeometryScore", f_rep["geometryScore"])
                                        return float(g_cmp) >= min(fid_pass, ceil - 1.0)
                                    _c, dd_s, cv_s, viol_n = _score_tuple(aud)
                                    return dd_s >= pass_thr and cv_s >= pass_thr and viol_n == 0

                                af_bundle_l = build_autofit_ref_bundle(
                                    ref_img_str,
                                    tmp_dir / "loop_ref_bundle.npz",
                                    quadrants=quads_arg,
                                    size=_as_int(p.get("autofit_size"), 256, "autofit_size", lo=128, hi=384),
                                )
                                iso_spec_l = {
                                    "bundleNpzPath": af_bundle_l["bundleNpzPath"],
                                    "cameraAngles": cam_angles or (af_bundle_l.get("cameraAngles") if af_bundle_l else {}),
                                    "maxEvals": _as_int(p.get("iso_max_evals"), 28, "iso_max_evals", lo=12, hi=48),
                                }

                                # Round 0: Establish clean baseline checkpoint (either build/import fresh or audit existing scene.blend!)
                                if resolved_script or resolved_base_glb or not blend_p.is_file():
                                    if not resolved_script and not resolved_base_glb:
                                        raise Problem(422, "auto_refine_loop needs existing scene.blend, params.script/script_path, or params.base_asset_id/base_glb_path")
                                    snap_l = _build_silhouette_snap_spec(ref_img_str, quads_arg, cam_angles) if _as_bool(p.get("silhouette_snap"), True) else None
                                    base_glb_l = _make_base_glb_spec(af_bundle_l)
                                    cage_af_l = _as_bool(p.get("base_cage_autofit"), False)
                                    raw_tg_l = p.get("transform_groups")
                                    tg_l = list(raw_tg_l) if isinstance(raw_tg_l, list) else []
                                    if tg_l or cage_af_l or p_space_l:
                                        m0 = _invoke_runner(
                                            {
                                                "op": "auto_fit",
                                                "base_glb_spec": base_glb_l,
                                                "script_path": resolved_script,
                                                "blueprint_curves": bp_curves_loop,
                                                "clear_scene": True,
                                                "strip_triview_projection": True,
                                                "studio_lighting": studio_lighting,
                                                "silhouette_snap_spec": snap_l,
                                                "iso_camera_spec": iso_spec_l,
                                                "autofit_spec": {
                                                    **(af_bundle_l or {}),
                                                    "maxEvals": _as_int(p.get("max_evals"), 36, "max_evals", lo=4, hi=96),
                                                    "transformGroups": tg_l,
                                                    "cageAutofit": bool(cage_af_l and not p_space_l and not tg_l),
                                                    "paramSpace": p_space_l,
                                                    "includeIso": True,
                                                },
                                                "shots": _std_4view_shots(cam_angles, rw=rw_loop, rh=rh_loop, include_iso=True),
                                                "shots_dir": str(tmp_dir / "r0_shots"),
                                                "samples": samples_loop,
                                            },
                                            "loop_r0_autofit",
                                            timeout_s=_loop_timeout(240.0, "Round 0 auto_fit"),
                                        )
                                    else:
                                        m0 = _invoke_runner(
                                            {
                                                "op": "init",
                                                "base_glb_spec": base_glb_l,
                                                "script_path": resolved_script,
                                                "blueprint_curves": bp_curves_loop,
                                                "studio_lighting": studio_lighting,
                                                "silhouette_snap_spec": snap_l,
                                                "iso_camera_spec": iso_spec_l,
                                                "shots": _std_4view_shots(cam_angles, rw=rw_loop, rh=rh_loop, include_iso=True),
                                                "shots_dir": str(tmp_dir / "r0_shots"),
                                                "samples": samples_loop,
                                            },
                                            "loop_r0_init",
                                            timeout_s=_loop_timeout(180.0, "Round 0 init"),
                                        )
                                else:
                                    # Existing session: fit ISO camera once & capture baseline!
                                    m0 = _invoke_runner(
                                        {
                                            "op": "fit_iso_camera",
                                            "studio_lighting": studio_lighting,
                                            "iso_camera_spec": iso_spec_l,
                                            "shots": _std_4view_shots(cam_angles, rw=rw_loop, rh=rh_loop, include_iso=True),
                                            "shots_dir": str(tmp_dir / "r0_shots"),
                                            "samples": samples_loop,
                                        },
                                        "loop_r0_existing",
                                        timeout_s=_loop_timeout(120.0, "Round 0 capture"),
                                    )

                                if isinstance(m0.get("isoCameraFit"), dict) and m0["isoCameraFit"].get("ok"):
                                    _save_iso_camera(m0["isoCameraFit"])
                                    cam_angles = dict(cam_angles or {})
                                    for ck in ("isoAzimuthDeg", "isoElevationDeg", "isoLens", "distanceMult", "frontElevationDeg"):
                                        if m0["isoCameraFit"].get(ck) is not None:
                                            cam_angles[ck] = m0["isoCameraFit"][ck]
                                if _as_bool(p.get("silhouette_snap"), True) or _as_bool(p.get("enable_vertex_fit"), True):
                                    _record_session_views("auto_refine_loop", ["top", "side", "front"])

                                r0_caps = _persist_captures(m0.get("captures") or {}, cap_dir, f"{ts_tag}_r0base")
                                r0_audit = _run_cv_audit_bundle(_extract_std_map(r0_caps), ref_img_str, cap_dir, f"{ts_tag}_r0base", quads_arg, run_critic=True, runner_meta=m0)
                                round_history: list[dict[str, Any]] = []
                                best_caps = r0_caps
                                best_audit = r0_audit
                                best_scene = m0.get("scene")
                                _require_scores(r0_audit)
                                best_comp, best_dd, best_cv, best_viol = _score_tuple(r0_audit)
                                best_blend_ckpt = tmp_dir / "best_scene.blend"
                                shutil.copy2(blend_p, best_blend_ckpt)

                                round_history.append(
                                    {
                                        "round": 0,
                                        "pass": "baseline",
                                        "kept": True,
                                        "composite": best_comp,
                                        "dualDiff": best_dd,
                                        "local_cv": best_cv,
                                        "violations": best_viol,
                                        "fidelityGeometry": _fid_of(r0_audit).get("geometryScore"),
                                        "fidelityOverall": _fid_of(r0_audit).get("overallScore"),
                                    }
                                )
                                loop_warnings: list[str] = []

                                def _accept_or_rollback(
                                    tag_step: str,
                                    cand_caps: dict[str, str],
                                    cand_audit: dict[str, Any],
                                    cand_scene: Any,
                                    extra_log: dict[str, Any],
                                ) -> bool:
                                    nonlocal best_comp, best_dd, best_cv, best_viol, best_caps, best_audit, best_scene
                                    _require_scores(cand_audit)
                                    c_comp, c_dd, c_cv, c_viol = _score_tuple(cand_audit)
                                    improved = (c_comp > best_comp + 0.15) or (c_viol < best_viol and c_comp >= best_comp - 0.8)
                                    rec_entry = {
                                        "pass": tag_step,
                                        "kept": improved,
                                        "composite": c_comp,
                                        "dualDiff": c_dd,
                                        "local_cv": c_cv,
                                        "violations": c_viol,
                                        "fidelityGeometry": _fid_of(cand_audit).get("geometryScore"),
                                        "fidelityOverall": _fid_of(cand_audit).get("overallScore"),
                                        "deltaComposite": round(c_comp - best_comp, 3),
                                        **extra_log,
                                    }
                                    round_history.append(rec_entry)
                                    if improved:
                                        best_comp, best_dd, best_cv, best_viol = c_comp, c_dd, c_cv, c_viol
                                        best_caps, best_audit, best_scene = cand_caps, cand_audit, cand_scene
                                        shutil.copy2(blend_p, best_blend_ckpt)
                                        return True
                                    # Monotonic rollback: restore exact best checkpoint!
                                    shutil.copy2(best_blend_ckpt, blend_p)
                                    return False

                                stalled_rounds = 0
                                vfit_blocked = False
                                last_opt_pbr_maps: dict[str, str] | None = None
                                last_uv_layer: str | None = None

                                for r_idx in range(1, max_rounds + 1):
                                    if _reached(best_audit):
                                        break
                                    if (deadline_ts - time.monotonic()) < 35.0:
                                        break
                                    round_progressed = False

                                    # Pass A: GPU Differentiable 4-View 3D Lattice Geometry (Round 1 when silhouette/rulers need work!)
                                    if enable_gpu_geo and r_idx == 1:
                                        pv_now = (best_audit.get("dualDiff") or {}).get("perView") or {}
                                        ortho_sil = [float((pv_now.get(k) or {}).get("silhouetteIoU") or 0.0) for k in ("top", "side", "front") if k in pv_now]
                                        iso_sil = float((pv_now.get("iso") or {}).get("silhouetteIoU") or 0.0)
                                        if best_viol > 0 or (ortho_sil and sum(ortho_sil) / len(ortho_sil) < 97.0) or iso_sil < 92.0:
                                            mesh_npz = tmp_dir / f"r{r_idx}_geo_in.npz"
                                            verts_out_npz = tmp_dir / f"r{r_idx}_geo_out.npz"
                                            eg_meta = _invoke_runner(
                                                {"op": "export_diff_geo", "out_mesh_npz": str(mesh_npz), "protect_rigid": True},
                                                f"loop_r{r_idx}_expgeo",
                                                timeout_s=_loop_timeout(60.0, f"R{r_idx} export_diff_geo"),
                                            )
                                            eg_info = eg_meta.get("diffGeoExport") or {}
                                            if eg_info.get("ok") and mesh_npz.is_file():
                                                g_opt = _run_gpu_opt(
                                                    "geometry",
                                                    {
                                                        "mesh_npz": str(mesh_npz),
                                                        "out_verts_npz": str(verts_out_npz),
                                                        "ref_4view_path": ref_img_str,
                                                        "quadrants": quads_arg,
                                                        "camera_angles": cam_angles or {},
                                                        "steps": gpu_geo_steps,
                                                        "symmetry_x": _as_bool(p.get("base_symmetry_x"), False),
                                                        "max_disp_ratio": _as_float(p.get("gpu_geo_max_disp"), 0.036, "gpu_geo_max_disp", lo=0.015, hi=0.06),
                                                    },
                                                    f"r{r_idx}_geo",
                                                )
                                                if g_opt.get("ok") and verts_out_npz.is_file():
                                                    ag_meta = _invoke_runner(
                                                        {
                                                            "op": "apply_diff_geo",
                                                            "verts_npz": str(verts_out_npz),
                                                            "slices": eg_info.get("slices") or [],
                                                            "studio_lighting": studio_lighting,
                                                            "iso_camera_spec": iso_spec_l,
                                                            "shots": _std_4view_shots(cam_angles, rw=rw_loop, rh=rh_loop, include_iso=True),
                                                            "shots_dir": str(tmp_dir / f"r{r_idx}_geo_shots"),
                                                            "samples": samples_loop,
                                                        },
                                                        f"loop_r{r_idx}_appgeo",
                                                        timeout_s=_loop_timeout(150.0, f"R{r_idx} apply_diff_geo"),
                                                    )
                                                    if isinstance(ag_meta.get("isoCameraFit"), dict) and ag_meta["isoCameraFit"].get("ok"):
                                                        cand_cam = dict(cam_angles or {})
                                                        for ck in ("isoAzimuthDeg", "isoElevationDeg", "isoLens", "distanceMult", "frontElevationDeg"):
                                                            if ag_meta["isoCameraFit"].get(ck) is not None:
                                                                cand_cam[ck] = ag_meta["isoCameraFit"][ck]
                                                    else:
                                                        cand_cam = cam_angles
                                                    g_caps = _persist_captures(ag_meta.get("captures") or {}, cap_dir, f"{ts_tag}_r{r_idx}geo")
                                                    g_audit = _run_cv_audit_bundle(_extract_std_map(g_caps), ref_img_str, cap_dir, f"{ts_tag}_r{r_idx}geo", quads_arg, run_critic=True, runner_meta=ag_meta)
                                                    kept_g = _accept_or_rollback(
                                                        f"r{r_idx}_gpu_geometry",
                                                        g_caps,
                                                        g_audit,
                                                        ag_meta.get("scene"),
                                                        {"round": r_idx, "gpuDevice": g_opt.get("device"), "gpuSec": g_opt.get("elapsedSec"), "maxDispM": g_opt.get("maxDisplacementM")},
                                                    )
                                                    if kept_g:
                                                        cam_angles = cand_cam
                                                        round_progressed = True
                                                else:
                                                    g_err = str(g_opt.get("error") or "gpu geometry optimization did not produce output vertices")
                                                    round_history.append({"round": r_idx, "pass": f"r{r_idx}_gpu_geometry", "kept": False, "error": g_err})
                                                    loop_warnings.append(f"r{r_idx}_gpu_geometry: {g_err}")

                                    # Pass A2: per-vertex orthographic silhouette fit (core_daemon.silhouette_fit, NumPy on CPU)
                                    if enable_vertex_fit and not vfit_blocked and not _reached(best_audit) and (deadline_ts - time.monotonic()) >= 60.0:
                                        vin_npz = tmp_dir / f"r{r_idx}_vfit_in.npz"
                                        vout_npz = tmp_dir / f"r{r_idx}_vfit_out.npz"
                                        ev_meta = _invoke_runner(
                                            {"op": "export_diff_geo", "out_mesh_npz": str(vin_npz), "protect_rigid": True},
                                            f"loop_r{r_idx}_vfit_exp",
                                            timeout_s=_loop_timeout(60.0, f"R{r_idx} vertex-fit export"),
                                        )
                                        ev_info = ev_meta.get("diffGeoExport") or {}
                                        if ev_info.get("silhouetteModifiers"):
                                            vfit_blocked = True
                                            round_history.append({"pass": f"r{r_idx}_vertex_silhouette_fit", "kept": False, "skipped": "objects with mirror/array/boolean/... modifiers; apply them to enable the vertex fit", "objects": ev_info["silhouetteModifiers"][:6]})
                                        elif ev_info.get("ok") and vin_npz.is_file():
                                            from .silhouette_fit import fit_npz

                                            vf = fit_npz(
                                                str(vin_npz),
                                                str(vout_npz),
                                                ref_img_str,
                                                quadrants=quads_arg,
                                                iters=vfit_iters,
                                                max_disp_ratio=vfit_max_disp,
                                                front_elevation_deg=float((cam_angles or {}).get("frontElevationDeg") or 0.0),
                                                auto_orient=False,
                                                time_budget_s=max(15.0, min(150.0, deadline_ts - time.monotonic() - 50.0)),
                                            )
                                            if vf.get("ok") and vout_npz.is_file() and float(vf.get("meanIoUAfter", 0.0)) > float(vf.get("meanIoUBefore", 0.0)) + 0.2:
                                                av_meta = _invoke_runner(
                                                    {
                                                        "op": "apply_diff_geo",
                                                        "verts_npz": str(vout_npz),
                                                        "slices": ev_info.get("slices") or [],
                                                        "studio_lighting": studio_lighting,
                                                        "shots": _std_4view_shots(cam_angles, rw=rw_loop, rh=rh_loop, include_iso=True),
                                                        "shots_dir": str(tmp_dir / f"r{r_idx}_vfit_shots"),
                                                        "samples": samples_loop,
                                                    },
                                                    f"loop_r{r_idx}_vfit_apply",
                                                    timeout_s=_loop_timeout(150.0, f"R{r_idx} vertex-fit apply"),
                                                )
                                                v_caps = _persist_captures(av_meta.get("captures") or {}, cap_dir, f"{ts_tag}_r{r_idx}vfit")
                                                v_audit = _run_cv_audit_bundle(_extract_std_map(v_caps), ref_img_str, cap_dir, f"{ts_tag}_r{r_idx}vfit", quads_arg, run_critic=True, runner_meta=av_meta)
                                                if _accept_or_rollback(
                                                    f"r{r_idx}_vertex_silhouette_fit",
                                                    v_caps,
                                                    v_audit,
                                                    av_meta.get("scene"),
                                                    {
                                                        "round": r_idx,
                                                        "fitIoUBefore": vf.get("meanIoUBefore"),
                                                        "fitIoUAfter": vf.get("meanIoUAfter"),
                                                        "fitSec": vf.get("elapsedSec"),
                                                        "fitProportions": vf.get("proportions"),
                                                        "fitMaxDisplacementRatio": vf.get("maxDisplacementRatio"),
                                                    },
                                                ):
                                                    round_progressed = True
                                            else:
                                                round_history.append({"pass": f"r{r_idx}_vertex_silhouette_fit", "kept": False, "skipped": "fit did not improve silhouettes", "fit": {k: vf.get(k) for k in ("ok", "error", "meanIoUBefore", "meanIoUAfter")}})

                                    if _reached(best_audit):
                                        break

                                    # Pass B: GPU Differentiable 4-View Cycles-in-the-Loop Inverse-PBR (`Albedo + Normal + Roughness + Metallic`)
                                    if enable_gpu_pbr and (deadline_ts - time.monotonic()) >= 35.0:
                                        gbuf_npz = tmp_dir / f"r{r_idx}_gbuf.npz"
                                        init_alb_p = tmp_dir / f"r{r_idx}_init_alb.png"
                                        init_nrm_p = tmp_dir / f"r{r_idx}_init_nrm.png"
                                        gb_meta = _invoke_runner(
                                            {
                                                "op": "export_gbuf_4view",
                                                "out_gbuf_npz": str(gbuf_npz),
                                                "init_albedo_path": str(init_alb_p),
                                                "init_normal_path": str(init_nrm_p),
                                                "studio_lighting": studio_lighting,
                                                "shots": _std_4view_shots(cam_angles, rw=512, rh=384, include_iso=True),
                                                "shots_dir": str(tmp_dir / f"r{r_idx}_gbuf_work"),
                                                "samples": 10,
                                            },
                                            f"loop_r{r_idx}_expgbuf",
                                            timeout_s=_loop_timeout(150.0, f"R{r_idx} export_gbuf_4view"),
                                        )
                                        gb_info = gb_meta.get("gbufExport") or {}
                                        if gb_info.get("ok") and gbuf_npz.is_file():
                                            # If export_gbuf created a new UV atlas on multi-mesh Pure Blender, sync best checkpoint's UV layer!
                                            if gb_info.get("createdAtlas"):
                                                shutil.copy2(blend_p, best_blend_ckpt)
                                            last_uv_layer = gb_info.get("uvLayer") or last_uv_layer
                                            pbr_out_dir = tmp_dir / f"r{r_idx}_opt_pbr"
                                            pbr_opt = _run_gpu_opt(
                                                "inverse_pbr",
                                                {
                                                    "gbuf_npz": str(gbuf_npz),
                                                    "ref_4view_path": ref_img_str,
                                                    "out_dir": str(pbr_out_dir),
                                                    "quadrants": quads_arg,
                                                    "camera_angles": cam_angles or {},
                                                    "tex_res": gpu_tex_res,
                                                    "export_res": 2048,
                                                    "steps": gpu_pbr_steps if r_idx == 1 else max(140, gpu_pbr_steps // 2),
                                                    "lr": 0.028 if r_idx == 1 else 0.016,
                                                    "init_albedo_path": (last_opt_pbr_maps or {}).get("baseColor") or gb_info.get("initAlbedoPath"),
                                                    "init_normal_path": (last_opt_pbr_maps or {}).get("normal") or gb_info.get("initNormalPath"),
                                                    "residual_mode": (r_idx > 1),
                                                },
                                                f"r{r_idx}_pbr",
                                            )
                                            if pbr_opt.get("ok") and isinstance(pbr_opt.get("maps"), dict):
                                                ap_meta = _invoke_runner(
                                                    {
                                                        "op": "apply_opt_pbr",
                                                        "studio_lighting": studio_lighting,
                                                        "opt_pbr_spec": {
                                                            "maps": pbr_opt["maps"],
                                                            "uvLayer": last_uv_layer,
                                                            "normalStrength": _as_float(p.get("opt_normal_strength"), 0.85, "opt_normal_strength", lo=0.0, hi=2.0),
                                                        },
                                                        "shots": _std_4view_shots(cam_angles, rw=rw_loop, rh=rh_loop, include_iso=True),
                                                        "shots_dir": str(tmp_dir / f"r{r_idx}_pbr_shots"),
                                                        "samples": samples_loop,
                                                    },
                                                    f"loop_r{r_idx}_apppbr",
                                                    timeout_s=_loop_timeout(150.0, f"R{r_idx} apply_opt_pbr"),
                                                )
                                                p_caps = _persist_captures(ap_meta.get("captures") or {}, cap_dir, f"{ts_tag}_r{r_idx}pbr")
                                                p_audit = _run_cv_audit_bundle(_extract_std_map(p_caps), ref_img_str, cap_dir, f"{ts_tag}_r{r_idx}pbr", quads_arg, run_critic=True, runner_meta=ap_meta)
                                                kept_p = _accept_or_rollback(
                                                    f"r{r_idx}_gpu_inverse_pbr",
                                                    p_caps,
                                                    p_audit,
                                                    ap_meta.get("scene"),
                                                    {"round": r_idx, "gpuDevice": pbr_opt.get("device"), "gpuSec": pbr_opt.get("elapsedSec"), "seenUvPct": pbr_opt.get("seenUvCoveragePct"), "residualMode": (r_idx > 1)},
                                                )
                                                if kept_p:
                                                    last_opt_pbr_maps = pbr_opt["maps"]
                                                    round_progressed = True
                                            else:
                                                p_err = str(pbr_opt.get("error") or "gpu inverse_pbr optimization did not produce maps")
                                                round_history.append({"round": r_idx, "pass": f"r{r_idx}_gpu_inverse_pbr", "kept": False, "error": p_err})
                                                loop_warnings.append(f"r{r_idx}_gpu_inverse_pbr: {p_err}")

                                    if not round_progressed:
                                        stalled_rounds += 1
                                        if stalled_rounds >= 2:
                                            break
                                    else:
                                        stalled_rounds = 0

                                # Guarantee final saved scene.blend is the strictly best checkpoint!
                                shutil.copy2(best_blend_ckpt, blend_p)
                                loop_out: dict[str, Any] = {
                                    "sessionId": sid,
                                    "op": "auto_refine_loop",
                                    "blendPath": str(blend_p),
                                    "gpuPython": gpu_py,
                                    "passThreshold": pass_thr,
                                    "reachedTarget": bool(_reached(best_audit)),
                                    "acceptMetric": accept_metric,
                                    "fidelityPassThreshold": fid_pass,
                                    "cameraAngleEstimate": cam_angles,
                                    "studioLightingEstimate": studio_lighting,
                                    "referenceRectification": rect_res_loop,
                                    "roundHistory": round_history,
                                    **({"warnings": loop_warnings} if loop_warnings else {}),
                                    "captures": best_caps,
                                    "scene": best_scene,
                                }
                                loop_out.update(best_audit)

                                if _as_bool(p.get("bake_export"), False):
                                    out_glb_l = tmp_dir / "exported_loop.glb"
                                    exp_meta = _invoke_runner(
                                        {
                                            "op": "bake_export",
                                            "out_glb": str(out_glb_l),
                                            "preserve_parts": preserve_parts,
                                            "tiles_dir": str(tmp_dir / "loop_tiles"),
                                            "bake_ao": _as_bool(p.get("bake_ao"), True),
                                            "ao_resolution": _as_int(p.get("ao_resolution"), 2048, "ao_resolution", lo=512, hi=4096),
                                            "ao_samples": _as_int(p.get("ao_samples"), 32, "ao_samples", lo=8, hi=128),
                                            "bake_pbr": _as_bool(p.get("bake_pbr"), True),
                                            "bake_normal": _as_bool(p.get("bake_normal"), True),
                                            "studio_lighting": studio_lighting,
                                            "camera_angles": cam_angles,
                                            "render_width": rw_loop,
                                            "render_height": rh_loop,
                                        },
                                        "loop_bake_export",
                                        timeout_s=_loop_timeout(240.0, "loop bake_export"),
                                    )
                                    if not out_glb_l.is_file():
                                        raise Problem(500, "auto_refine_loop bake_export completed without producing an exported GLB")
                                    loop_out.update(
                                        _import_baked_export(
                                            exp_meta,
                                            out_glb_l,
                                            cap_dir,
                                            ts_tag,
                                            ref_img_str,
                                            p.get("ref_views"),
                                        )
                                    )
                                return loop_out

                            # -----------------------------------------------------------------
                            # Standard single-op dispatch (init, exec, capture, inspect,
                            # audit_diff, critic_audit, visual_hull_guide, auto_fit, bake_export)
                            # -----------------------------------------------------------------
                            shots_tmp = tmp_dir / "shots"
                            tiles_tmp = tmp_dir / "tiles"
                            preview_glb = (tmp_dir / "preview.glb") if (op in ("init", "exec") and _as_bool(p.get("live_preview"), False)) else None
                            out_glb = (tmp_dir / "exported.glb") if op == "bake_export" else None

                            runner_op = "capture" if op in ("audit_diff", "critic_audit") else op
                            shots_list = _sanitize_shots_list(p.get("shots"))
                            rw_std = _as_int(p.get("render_width"), 1024, "render_width", lo=256, hi=2048)
                            rh_std = _as_int(p.get("render_height"), 768, "render_height", lo=256, hi=2048)
                            if op in ("audit_diff", "critic_audit", "auto_fit") and not shots_list:
                                shots_list = _std_4view_shots(cam_angles, rw=rw_std, rh=rh_std, include_iso=True)
                            elif cam_angles and shots_list:
                                for sh in shots_list:
                                    pr = str(sh.get("preset") or "").lower()
                                    if pr == "front" and "elevation_deg" not in sh and cam_angles.get("frontElevationDeg") is not None:
                                        sh["elevation_deg"] = cam_angles["frontElevationDeg"]
                                    elif pr == "iso":
                                        if "azimuth_deg" not in sh and cam_angles.get("isoAzimuthDeg") is not None:
                                            sh["azimuth_deg"] = cam_angles["isoAzimuthDeg"]
                                        if "elevation_deg" not in sh and cam_angles.get("isoElevationDeg") is not None:
                                            sh["elevation_deg"] = cam_angles["isoElevationDeg"]
                                        if "lens" not in sh and cam_angles.get("isoLens") is not None:
                                            sh["lens"] = cam_angles["isoLens"]
                                        if "distance_mult" not in sh and cam_angles.get("distanceMult") is not None:
                                            sh["distance_mult"] = cam_angles["distanceMult"]

                            vh_spec = None
                            voxel_carve_spec = None
                            if op in ("visual_hull_guide", "voxel_carve"):
                                from .voxel_carving import carve_multiview_voxel_mesh

                                raw_views = p.get("views") if isinstance(p.get("views"), dict) else None
                                validated_views = None
                                if raw_views:
                                    validated_views = {
                                        str(vk): str(_validate_local_file(vv, f"params.views.{vk}"))
                                        for vk, vv in raw_views.items()
                                    }
                                use_voxel = (op == "voxel_carve") or (validated_views is not None) or (str(p.get("mode") or "voxel").lower() != "boolean")
                                if use_voxel:
                                    if not validated_views and not ref_diff_img:
                                        raise Problem(422, f"{op} requires params.views (2..6 view paths) or params.ref_4view_path")
                                    vox_npz = tmp_dir / "carved_voxel_mesh.npz"
                                    raw_taubin = p.get("taubin_iters")
                                    carve_meta = carve_multiview_voxel_mesh(
                                        views=validated_views,
                                        ref_4view_path=ref_diff_img,
                                        quadrants=quads_arg,
                                        resolution=_as_int(p.get("resolution"), 96, "resolution", lo=24, hi=192),
                                        target_extent=_as_float(p.get("target_length"), 2.0, "target_length", lo=0.05, hi=500.0),
                                        z_origin=_as_float(p.get("z_origin"), 0.0, "z_origin", lo=-500.0, hi=500.0),
                                        sdf_smooth_sigma=_as_float(p.get("sdf_smooth_sigma"), 0.85, "sdf_smooth_sigma", lo=0.0, hi=4.0),
                                        taubin_iters=(_as_int(raw_taubin, 3, "taubin_iters", lo=0, hi=12) if raw_taubin is not None else None),
                                        top_orientation=str(p.get("top_orientation") or "auto"),
                                        fill_2d_holes=_as_bool(p.get("fill_2d_holes"), False),
                                        out_npz_path=vox_npz,
                                    )
                                    carve_meta.pop("_verts", None)
                                    carve_meta.pop("_quads", None)
                                    carve_meta.pop("_projection", None)
                                    carve_meta["voxelMeshNpz"] = str(vox_npz)
                                    carve_meta["asBaseMesh"] = (op == "voxel_carve") or _as_bool(p.get("as_base_mesh"), False)
                                    if p.get("object_name"):
                                        carve_meta["objectName"] = str(p["object_name"])
                                    if op == "voxel_carve":
                                        voxel_carve_spec = carve_meta
                                    else:
                                        vh_spec = carve_meta
                                else:
                                    if not ref_diff_img:
                                        raise Problem(422, "visual_hull_guide requires params.ref_4view_path")
                                    vh_spec = extract_visual_hull_polygons(ref_diff_img, quadrants=quads_arg, samples=_as_int(p.get("samples"), 48, "samples", lo=16, hi=96))

                            topo_optimize_spec = None
                            if op == "topo_optimize":
                                topo_optimize_spec = {
                                    "object_names": list(p.get("object_names") or []),
                                    "target_surface_object": p.get("target_surface_object"),
                                    "fair_iters": _as_int(p.get("fair_iters"), 8, "fair_iters", lo=1, hi=32),
                                    "equalize_iters": _as_int(p.get("equalize_iters"), 6, "equalize_iters", lo=0, hi=32),
                                    "fair_strength": _as_float(p.get("fair_strength"), 0.45, "fair_strength", lo=0.05, hi=0.85),
                                    "equalize_strength": _as_float(p.get("equalize_strength"), 0.32, "equalize_strength", lo=0.05, hi=0.75),
                                    "preserve_sharp_deg": _as_float(p.get("preserve_sharp_deg"), 42.0, "preserve_sharp_deg", lo=5.0, hi=175.0),
                                    "pin_boundaries": _as_bool(p.get("pin_boundaries"), True),
                                    "pin_vgroups": list(p.get("pin_vgroups") or []) or None,
                                    "guide_curves": p.get("guide_curves"),
                                    "guide_radius": _as_float(p.get("guide_radius"), 0.08, "guide_radius", lo=0.001, hi=5.0),
                                    "max_drift_ratio": p.get("max_drift_ratio"),
                                    "joint_zones": p.get("joint_zones"),
                                    "render_audit": _as_bool(p.get("render_audit"), True),
                                    "samples": _as_int(p.get("samples"), 8, "samples", lo=4, hi=32),
                                }

                            topo_audit_spec = None
                            if op == "topo_audit":
                                topo_audit_spec = {
                                    "object_names": list(p.get("object_names") or []),
                                    "joint_zones": p.get("joint_zones"),
                                    "render_views": _as_bool(p.get("render_views"), True),
                                    "width": _as_int(p.get("render_width"), 640, "render_width", lo=256, hi=1536),
                                    "height": _as_int(p.get("render_height"), 640, "render_height", lo=256, hi=1536),
                                    "samples": _as_int(p.get("samples"), 8, "samples", lo=4, hi=32),
                                    "wire_width": _as_float(p.get("wire_width"), 0.042, "wire_width", lo=0.01, hi=0.15),
                                    "mark_bad_poles": _as_bool(p.get("mark_bad_poles"), True),
                                }

                            autofit_spec = None
                            af_bundle_std = None
                            if op == "auto_fit":
                                if not ref_diff_img:
                                    raise Problem(422, "auto_fit requires params.ref_4view_path")
                                raw_tg = p.get("transform_groups")
                                if raw_tg is not None and not isinstance(raw_tg, list):
                                    raise Problem(422, "params.transform_groups must be a list")
                                raw_ps = p.get("param_space")
                                if raw_ps is not None and not isinstance(raw_ps, dict):
                                    raise Problem(422, "params.param_space must be a dict")
                                if raw_ps and not resolved_script:
                                    raise Problem(422, "params.param_space requires params.script or params.script_path")
                                cage_af_std = _as_bool(p.get("base_cage_autofit"), False)
                                if not raw_tg and not raw_ps and not cage_af_std:
                                    raise Problem(422, "auto_fit requires explicit params.transform_groups, params.param_space (with script), or params.base_cage_autofit=true")
                                af_bundle_std = build_autofit_ref_bundle(
                                    ref_diff_img,
                                    tmp_dir / "ref_fit_bundle.npz",
                                    quadrants=quads_arg,
                                    size=_as_int(p.get("autofit_size"), 256, "autofit_size", lo=128, hi=384),
                                )
                                autofit_spec = {
                                    **af_bundle_std,
                                    "maxEvals": _as_int(p.get("max_evals"), 32, "max_evals", lo=4, hi=96),
                                    "transformGroups": list(raw_tg or []),
                                    "cageAutofit": cage_af_std,
                                    "includeIso": _as_bool(p.get("autofit_include_iso"), True),
                                    "paramSpace": dict(raw_ps or {}),
                                }

                            silhouette_snap_spec = None
                            if op == "silhouette_snap" or _as_bool(p.get("silhouette_snap"), False):
                                if not ref_diff_img:
                                    raise Problem(422, "silhouette_snap requires params.ref_4view_path")
                                silhouette_snap_spec = _build_silhouette_snap_spec(ref_diff_img, quads_arg, cam_angles)

                            iso_camera_spec = None
                            if op == "fit_iso_camera" or _as_bool(p.get("fit_iso_camera"), False):
                                if not ref_diff_img:
                                    raise Problem(422, "fit_iso_camera requires params.ref_4view_path")
                                if af_bundle_std is None:
                                    af_bundle_std = build_autofit_ref_bundle(
                                        ref_diff_img,
                                        tmp_dir / "ref_fit_bundle.npz",
                                        quadrants=quads_arg,
                                        size=_as_int(p.get("autofit_size"), 256, "autofit_size", lo=128, hi=384),
                                    )
                                iso_camera_spec = {
                                    "bundleNpzPath": af_bundle_std["bundleNpzPath"],
                                    "cameraAngles": cam_angles or af_bundle_std.get("cameraAngles") or {},
                                    "maxEvals": _as_int(p.get("iso_max_evals"), 32, "iso_max_evals", lo=12, hi=48),
                                }

                            triview_proj_spec = None
                            if _as_bool(p.get("project_ref_textures"), False):
                                if not ref_diff_img:
                                    raise Problem(422, "project_ref_textures=True requires params.ref_4view_path")
                                triview_proj_spec = _build_triview_spec(ref_diff_img, tmp_dir / "triview_proj", quads_arg, cam_angles)

                            if resolved_base_glb and ref_diff_img and af_bundle_std is None and _as_bool(p.get("base_auto_align"), True):
                                af_bundle_std = build_autofit_ref_bundle(
                                    ref_diff_img,
                                    tmp_dir / "ref_fit_bundle.npz",
                                    quadrants=quads_arg,
                                    size=_as_int(p.get("autofit_size"), 256, "autofit_size", lo=128, hi=384),
                                )
                            base_glb_spec_std = _make_base_glb_spec(af_bundle_std)

                            geo_spec = None
                            if op == "extrude_outline":
                                pid_g = str(p.get("part_id") or "").strip()
                                if not pid_g:
                                    raise Problem(422, "extrude_outline requires params.part_id")
                                view_g = str(p.get("view") or "").strip().lower()
                                if view_g not in ("top", "side", "front"):
                                    raise Problem(422, "extrude_outline params.view must be top / side / front")
                                outline_g = p.get("outline")
                                if not isinstance(outline_g, list) or len(outline_g) < 3:
                                    raise Problem(422, "extrude_outline requires params.outline with at least 3 [a, b] points")
                                depth_g = p.get("depth")
                                if not isinstance(depth_g, (list, tuple)) or len(depth_g) != 2:
                                    raise Problem(422, "extrude_outline requires params.depth as [start, end]")
                                geo_spec = {
                                    "part_id": pid_g,
                                    "view": view_g,
                                    "outline": outline_g,
                                    "depth": [float(depth_g[0]), float(depth_g[1])],
                                    "bevel": _as_float(p.get("bevel"), 0.0, "bevel", lo=0.0, hi=10.0),
                                    "holes": list(p.get("holes") or []),
                                    "replace": _as_bool(p.get("replace"), False),
                                }
                            elif op == "revolve_outline":
                                pid_g = str(p.get("part_id") or "").strip()
                                if not pid_g:
                                    raise Problem(422, "revolve_outline requires params.part_id")
                                axis_g = str(p.get("axis") or "").strip().lower()
                                if axis_g not in ("x", "y", "z"):
                                    raise Problem(422, "revolve_outline params.axis must be x / y / z")
                                center_g = p.get("center") or [0.0, 0.0]
                                if not isinstance(center_g, (list, tuple)) or len(center_g) != 2:
                                    raise Problem(422, "revolve_outline params.center must be [a, b]")
                                prof_g = p.get("profile")
                                if not isinstance(prof_g, list) or len(prof_g) < 2:
                                    raise Problem(422, "revolve_outline requires params.profile with at least 2 [r, h] points")
                                geo_spec = {
                                    "part_id": pid_g,
                                    "axis": axis_g,
                                    "center": [float(center_g[0]), float(center_g[1])],
                                    "profile": prof_g,
                                    "segments": _as_int(p.get("segments"), 32, "segments", lo=8, hi=128),
                                    "replace": _as_bool(p.get("replace"), False),
                                }
                            elif op == "loft_sections":
                                pid_g = str(p.get("part_id") or "").strip()
                                if not pid_g:
                                    raise Problem(422, "loft_sections requires params.part_id")
                                axis_g = str(p.get("axis") or "").strip().lower()
                                if axis_g not in ("x", "y", "z"):
                                    raise Problem(422, "loft_sections params.axis must be x / y / z")
                                secs_g = p.get("sections")
                                if not isinstance(secs_g, list) or len(secs_g) < 2:
                                    raise Problem(422, "loft_sections requires params.sections with at least 2 {t, outline} items")
                                geo_spec = {
                                    "part_id": pid_g,
                                    "axis": axis_g,
                                    "sections": secs_g,
                                    "closed_ends": _as_bool(p.get("closed_ends"), True),
                                    "samples": (_as_int(p.get("samples"), 16, "samples", lo=8, hi=256) if p.get("samples") is not None else None),
                                    "replace": _as_bool(p.get("replace"), False),
                                }
                            elif op == "intersect_outlines":
                                pid_g = str(p.get("part_id") or "").strip()
                                if not pid_g:
                                    raise Problem(422, "intersect_outlines requires params.part_id")
                                outlines_g = p.get("outlines")
                                if not isinstance(outlines_g, dict):
                                    raise Problem(422, "intersect_outlines requires params.outlines dict with at least 2 of top/side/front")
                                valid_ov = {
                                    vk: outlines_g[vk]
                                    for vk in ("top", "side", "front")
                                    if isinstance(outlines_g.get(vk), list) and len(outlines_g[vk]) >= 3
                                }
                                if len(valid_ov) < 2:
                                    raise Problem(422, "intersect_outlines requires at least 2 view outlines among top/side/front")
                                mode_g = str(p.get("mode") or "boolean").strip().lower()
                                if mode_g not in ("boolean", "voxel"):
                                    raise Problem(422, "intersect_outlines params.mode must be 'boolean' or 'voxel'")
                                voxel_npz_g = None
                                if mode_g == "voxel":
                                    import numpy as _np
                                    from PIL import ImageDraw as _ImageDraw
                                    from .voxel_carving import carve_multiview_voxel_mesh

                                    res_g = _as_int(p.get("resolution"), 64, "resolution", lo=24, hi=192)
                                    smooth_g = _as_float(p.get("smooth"), 0.0, "smooth", lo=0.0, hi=4.0)

                                    def _axis_range(vals_list: list[list[float]]) -> tuple[float, float]:
                                        # Intersect bounds when two views observe the same axis, fall back to union
                                        rngs = [(min(v), max(v)) for v in vals_list if v]
                                        if not rngs:
                                            return (0.0, 1.0)
                                        lo = max(r[0] for r in rngs)
                                        hi = min(r[1] for r in rngs)
                                        if hi - lo <= 1e-6:
                                            lo = min(r[0] for r in rngs)
                                            hi = max(r[1] for r in rngs)
                                        return (float(lo), float(hi))

                                    x_vals = [([float(pt[0]) for pt in valid_ov[v]]) for v in ("top", "front") if v in valid_ov]
                                    y_vals = [([float(pt[1]) for pt in valid_ov["top"]] if v == "top" else [float(pt[0]) for pt in valid_ov["side"]]) for v in ("top", "side") if v in valid_ov]
                                    z_vals = [([float(pt[1]) for pt in valid_ov[v]]) for v in ("side", "front") if v in valid_ov]
                                    xr = _axis_range(x_vals)
                                    yr = _axis_range(y_vals)
                                    zr = _axis_range(z_vals)
                                    cx_v = 0.5 * (xr[0] + xr[1])
                                    cy_v = 0.5 * (yr[0] + yr[1])
                                    cz_v = 0.5 * (zr[0] + zr[1])
                                    span_w = max(1e-4, xr[1] - xr[0])
                                    span_l = max(1e-4, yr[1] - yr[0])
                                    span_h = max(1e-4, zr[1] - zr[0])
                                    longest_v = max(span_w, span_l, span_h)

                                    mask_sz = max(256, min(512, res_g * 4))
                                    mc = mask_sz * 0.5
                                    px_per_u = (mask_sz - 32.0) / longest_v
                                    vox_views: dict[str, _np.ndarray] = {}
                                    for vk, poly in valid_ov.items():
                                        im_m = Image.new("L", (mask_sz, mask_sz), 0)
                                        dr_m = _ImageDraw.Draw(im_m)
                                        if vk == "top":
                                            # u=+Y, v=+X
                                            pts_px = [(mc + (float(pt[1]) - cy_v) * px_per_u, mc + (float(pt[0]) - cx_v) * px_per_u) for pt in poly]
                                        elif vk == "side":
                                            # u=+Y, v=-Z
                                            pts_px = [(mc + (float(pt[0]) - cy_v) * px_per_u, mc - (float(pt[1]) - cz_v) * px_per_u) for pt in poly]
                                        else:
                                            # front: u=+X, v=-Z
                                            pts_px = [(mc + (float(pt[0]) - cx_v) * px_per_u, mc - (float(pt[1]) - cz_v) * px_per_u) for pt in poly]
                                        dr_m.polygon(pts_px, fill=255)
                                        vox_views["right" if vk == "side" else vk] = _np.asarray(im_m) > 127

                                    part_npz = tmp_dir / f"intersect_{pid_g}.npz"
                                    c_res = carve_multiview_voxel_mesh(
                                        views=vox_views,
                                        resolution=res_g,
                                        target_extent=longest_v,
                                        z_origin=zr[0],
                                        sdf_smooth_sigma=smooth_g,
                                        taubin_iters=0 if smooth_g <= 1e-4 else 2,
                                        top_orientation="y_horiz",
                                        out_npz_path=part_npz,
                                    )
                                    # Shift X/Y back to the exact world center of the input outlines
                                    verts_v = c_res["_verts"].copy()
                                    quads_v = c_res["_quads"]
                                    verts_v[:, 0] += cx_v
                                    verts_v[:, 1] += cy_v
                                    _np.savez_compressed(part_npz, verts=verts_v.astype(_np.float32), quads=quads_v.astype(_np.int32))
                                    voxel_npz_g = str(part_npz)

                                geo_spec = {
                                    "part_id": pid_g,
                                    "outlines": valid_ov,
                                    "mode": mode_g,
                                    "voxel_npz": voxel_npz_g,
                                    "replace": _as_bool(p.get("replace"), False),
                                }
                            elif op == "hull_section":
                                axis_g = str(p.get("axis") or "").strip().lower()
                                if axis_g not in ("x", "y", "z"):
                                    raise Problem(422, "hull_section params.axis must be x / y / z")
                                if p.get("at") is None:
                                    raise Problem(422, "hull_section requires params.at")
                                obj_g = p.get("object")
                                if not obj_g or not str(obj_g).strip():
                                    raise Problem(422, "hull_section requires params.object (exact mesh object name)")
                                geo_spec = {
                                    "axis": axis_g,
                                    "at": _as_float(p.get("at"), 0.0, "at"),
                                    "object": str(obj_g).strip(),
                                }
                            elif op == "envelope_check":
                                hull_obj_g = p.get("hull_object")
                                if not hull_obj_g or not str(hull_obj_g).strip():
                                    raise Problem(422, "envelope_check requires params.hull_object (exact mesh object name)")
                                raw_parts_g = p.get("parts")
                                if raw_parts_g is not None and not isinstance(raw_parts_g, list):
                                    raise Problem(422, "envelope_check params.parts must be a list of object names")
                                geo_spec = {
                                    "hull_object": str(hull_obj_g).strip(),
                                    "parts": [str(x) for x in raw_parts_g] if raw_parts_g else None,
                                    "resolution": _as_int(p.get("resolution"), 48, "resolution", lo=16, hi=96),
                                }

                            req_payload = {
                                "op": runner_op,
                                "geo_spec": geo_spec,
                                "base_glb_spec": base_glb_spec_std,
                                "script_path": resolved_script,
                                "clear_scene": _as_bool(p.get("clear_scene"), False),
                                "strip_triview_projection": _as_bool(p.get("strip_triview_projection"), op == "auto_fit"),
                                "save_blend": _as_bool(p.get("save_blend"), True),
                                "camera_angles": cam_angles,
                                "studio_lighting": studio_lighting,
                                "shots": shots_list,
                                "shots_dir": str(shots_tmp),
                                "samples": _as_int(p.get("samples"), 14, "samples", lo=4, hi=64),
                                "preview_glb_path": str(preview_glb) if preview_glb else None,
                                "out_glb": str(out_glb) if out_glb else None,
                                "preserve_parts": preserve_parts,
                                "tiles_dir": str(tiles_tmp),
                                "bake_ao": _as_bool(p.get("bake_ao"), True),
                                "bake_pbr": _as_bool(p.get("bake_pbr"), True),
                                "ao_resolution": _as_int(p.get("ao_resolution"), 1536, "ao_resolution", lo=512, hi=4096),
                                "ao_samples": _as_int(p.get("ao_samples"), 22, "ao_samples", lo=8, hi=64),
                                "ao_strength": _as_float(p.get("ao_strength"), 0.0, "ao_strength", lo=0.0, hi=0.55),
                                "preserve_world_coords": _as_bool(p.get("preserve_world_coords"), True),
                                "render_4view": _as_bool(p.get("render_4view"), True),
                                "render_width": rw_std,
                                "render_height": rh_std,
                                "visual_hull_spec": vh_spec,
                                "voxel_carve_spec": voxel_carve_spec,
                                "topo_optimize_spec": topo_optimize_spec,
                                "topo_audit_spec": topo_audit_spec,
                                "optimize_topology": _as_bool(p.get("optimize_topology"), False),
                                "run_topo_audit": _as_bool(p.get("run_topo_audit"), op == "voxel_carve"),
                                "glb_path": str(_validate_local_file(p.get("glb_path"), "params.glb_path")) if p.get("glb_path") else None,
                                "silhouette_snap_spec": silhouette_snap_spec,
                                "iso_camera_spec": iso_camera_spec,
                                "autofit_spec": autofit_spec,
                                "triview_proj_spec": triview_proj_spec,
                                "target_length": _as_float(p.get("target_length"), 2.0, "target_length", lo=0.05, hi=500.0),
                                "z_origin": _as_float(p.get("z_origin"), 0.0, "z_origin", lo=-500.0, hi=500.0),
                            }
                            meta = _invoke_runner(
                                req_payload,
                                op,
                                # importing + aligning a base GLB or fitting the iso camera adds dozens of renders,
                                # which on the Cycles CPU fallback alone can pass two minutes
                                timeout_s=240.0 if (op in ("bake_export", "auto_fit") or base_glb_spec_std or iso_camera_spec) else 120.0,
                            )
                            if op == "auto_fit" and isinstance(meta.get("autoFit"), dict) and meta["autoFit"].get("ok") is False:
                                raise Problem(422, f"auto_fit failed: {meta['autoFit'].get('error') or 'unknown error'}")
                            if op == "fit_iso_camera" and isinstance(meta.get("isoCameraFit"), dict) and meta["isoCameraFit"].get("ok") is False:
                                raise Problem(422, f"fit_iso_camera failed: {meta['isoCameraFit'].get('error') or 'unknown error'}")

                            # M3: automatically record construction views used by this op (append-only)
                            if op == "voxel_carve":
                                vc_used = (voxel_carve_spec or {}).get("viewsUsed") or ["top", "side", "front"]
                                _record_session_views("voxel_carve", vc_used)
                            elif op == "intersect_outlines" and isinstance(geo_spec, dict):
                                _record_session_views("intersect_outlines", list((geo_spec.get("outlines") or {}).keys()))
                            elif op == "extrude_outline" and isinstance(geo_spec, dict) and geo_spec.get("view"):
                                _record_session_views("extrude_outline", [str(geo_spec["view"])])
                            if silhouette_snap_spec is not None:
                                _record_session_views("silhouette_snap", ["top", "side", "front"])
                            if triview_proj_spec is not None:
                                _record_session_views("project_ref_textures", _proj_views_from_spec(triview_proj_spec))

                            # Persist captured uncompressed close-up PNGs in captures/
                            saved_captures = _persist_captures(meta.get("captures") or {}, cap_dir, ts_tag)

                            out_data: dict[str, Any] = {
                                "sessionId": sid,
                                "op": op,
                                "blendPath": str(blend_p),
                                "scene": meta.get("scene"),
                                "captures": saved_captures,
                            }
                            if meta.get("baseGlbImport") is not None:
                                out_data["baseGlbImport"] = meta["baseGlbImport"]
                            if meta.get("visualHull") is not None:
                                out_data["visualHull"] = meta.get("visualHull")
                            if meta.get("voxelCarve") is not None:
                                out_data["voxelCarve"] = meta["voxelCarve"]
                            if meta.get("part") is not None:
                                out_data["part"] = meta["part"]
                            if meta.get("hullSection") is not None:
                                out_data["hullSection"] = meta["hullSection"]
                            if meta.get("envelopeCheck") is not None:
                                out_data["envelopeCheck"] = meta["envelopeCheck"]
                            if meta.get("topoOptimize") is not None:
                                out_data["topoOptimize"] = meta["topoOptimize"]
                            if isinstance(meta.get("topoAudit"), dict):
                                ta = dict(meta["topoAudit"])
                                if isinstance(ta.get("views"), dict) and ta["views"]:
                                    ta["views"] = _persist_captures(ta["views"], cap_dir, f"{ts_tag}_topo")
                                sp_raw = ta.get("sheetPath")
                                if sp_raw and Path(str(sp_raw)).is_file():
                                    dst_sheet = cap_dir / f"{ts_tag}_topo_6view_sheet.png"
                                    shutil.copy2(sp_raw, dst_sheet)
                                    ta["sheetPath"] = str(dst_sheet)
                                out_data["topoAudit"] = ta
                            if meta.get("silhouetteSnap") is not None:
                                out_data["silhouetteSnap"] = meta.get("silhouetteSnap")
                            iso_fit_std = meta.get("isoCameraFit")
                            if iso_fit_std is not None:
                                out_data["isoCameraFit"] = iso_fit_std
                                if isinstance(iso_fit_std, dict) and iso_fit_std.get("ok"):
                                    _save_iso_camera(iso_fit_std)
                                    cam_angles = dict(cam_angles or {})
                                    cam_angles["isoAzimuthDeg"] = iso_fit_std["isoAzimuthDeg"]
                                    cam_angles["isoElevationDeg"] = iso_fit_std["isoElevationDeg"]
                                    cam_angles["isoLens"] = iso_fit_std["isoLens"]
                                    cam_angles["distanceMult"] = iso_fit_std.get("distanceMult", round(1.82 * (float(iso_fit_std["isoLens"]) / 45.0), 3))
                                    if iso_fit_std.get("frontElevationDeg") is not None:
                                        cam_angles["frontElevationDeg"] = iso_fit_std["frontElevationDeg"]
                            if meta.get("autoFit") is not None:
                                out_data["autoFit"] = meta.get("autoFit")
                            if meta.get("triviewProjection") is not None:
                                out_data["triviewProjection"] = meta.get("triviewProjection")
                            if cam_angles is not None:
                                out_data["cameraAngleEstimate"] = cam_angles
                            if studio_lighting is not None:
                                out_data["studioLightingEstimate"] = studio_lighting

                            # Automatic Multi-Layer Visual Diff + Optional 4x Microscope & Zero-LLM Critic!
                            if meta.get("interfaceAudit") is not None:
                                out_data["interfaceAudit"] = meta.get("interfaceAudit")
                            if ref_diff_img and saved_captures:
                                std_map = _extract_std_map(saved_captures)
                                if std_map:
                                    audit_bundle = _run_cv_audit_bundle(
                                        std_map,
                                        ref_diff_img,
                                        cap_dir,
                                        ts_tag,
                                        quads_arg,
                                        run_critic=(op in ("critic_audit", "auto_fit") or _as_bool(p.get("run_critic"), False)),
                                        runner_meta=meta,
                                    )
                                    out_data.update(audit_bundle)

                            if preview_glb and preview_glb.is_file():
                                rec = _import_asset(
                                    store,
                                    preview_glb,
                                    source="mcp",
                                    parent_id=None,
                                    operation={"kind": "blender_session_preview", "sessionId": sid},
                                    name=f"{out_name}_preview",
                                )
                                updated = store.update_asset_meta(rec["id"], name=f"{out_name}_preview", category="draft", tags=[*out_tags, "preview"])
                                out_data["asset"] = _summarize_asset(updated, detail)

                            if op == "bake_export":
                                if not out_glb or not out_glb.is_file():
                                    raise Problem(500, "bake_export completed without producing an exported GLB")
                                out_data.update(
                                    _import_baked_export(
                                        meta,
                                        out_glb,
                                        cap_dir,
                                        ts_tag,
                                        ref_diff_img,
                                        p.get("ref_views"),
                                    )
                                )
                            if unscored:
                                raise _kept(unscored[0], out_data, only_the_audit)
                            return out_data
                        except Problem:
                            # A refine loop that stops halfway leaves the best state it scored, not the step it was judging.
                            if (tmp_dir / "best_scene.blend").is_file():
                                shutil.copy2(tmp_dir / "best_scene.blend", blend_p)
                            raise
                        finally:
                            shutil.rmtree(tmp_dir, ignore_errors=True)

                res = await asyncio.to_thread(_do_session)
                if session_warnings and isinstance(res, dict):
                    res["warnings"] = [*list(res.get("warnings") or []), *session_warnings]
                return _ok(
                    "model_3d",
                    action,
                    res,
                    next_hint=f"blender_session('{sid}', op='{op}') done. Inspect captures/dualDiff/criticAudit (or stage1AutoFit/stage2GeometryGate/stage3ToneCalibration) and iterate before bake_export.",
                )
            if action == "assemble_components":
                from .production import _import_asset, _make_stage_tempdir

                raw_comps = p.get("components")
                if not isinstance(raw_comps, list) or not raw_comps:
                    raise Problem(422, "Provide params.components: [{asset_id, label?, offset?, rotation_deg?, scale?}, ...]")
                out_name = (name or str(p.get("name") or "assembled_modular_model")).strip()
                from .store import ASSET_CATEGORIES, normalize_category
                raw_cat = str(p.get("category") or "").strip()
                if not raw_cat:
                    raise Problem(422, f"params.category is required (allowed: {', '.join(ASSET_CATEGORIES)})")
                out_category = normalize_category(raw_cat)
                out_tags = list(p.get("tags") or ["blender", "mcp", "modular-assembly"])
                render_4view = bool(p.get("render_4view", True))

                def _do_assemble() -> dict[str, Any]:
                    tmp_dir = _make_stage_tempdir(store, "mcp_assemble_")
                    try:
                        resolved_comps = []
                        for idx, c in enumerate(raw_comps):
                            if not isinstance(c, dict):
                                raise Problem(422, f"components[{idx}] must be an object")
                            _check_params(c, "asset_id", "label", "offset", "rotation_deg", "scale", field=f"components[{idx}]")
                            cid = str(c.get("asset_id") or "").strip()
                            if not cid:
                                raise Problem(422, f"components[{idx}] missing asset_id")
                            glb_p = store.asset_path(cid)
                            resolved_comps.append({
                                "asset_id": cid,
                                "glb_path": str(glb_p),
                                "label": str(c.get("label") or f"part_{idx+1}"),
                                "offset": list(c.get("offset") or [0.0, 0.0, 0.0]),
                                "rotation_deg": list(c.get("rotation_deg") or [0.0, 0.0, 0.0]),
                                "scale": list(c.get("scale") or [1.0, 1.0, 1.0]),
                            })
                        manifest_p = tmp_dir / "manifest.json"
                        out_glb = tmp_dir / "assembled.glb"
                        out_meta = tmp_dir / "meta.json"
                        tiles_dir = tmp_dir / "tiles"
                        manifest = {
                            "components": resolved_comps,
                            "render_4view": render_4view,
                            "render_width": int(p.get("render_width", 1024)),
                            "render_height": int(p.get("render_height", 768)),
                            "camera_options": dict(p.get("camera_options") or {}),
                            "tiles_dir": str(tiles_dir),
                        }
                        manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                        _run_blender(
                            "blender_assemble_runner.py",
                            [manifest_p, out_glb, out_meta],
                            cwd=tmp_dir,
                            what="Assembly",
                            writes=[out_glb, out_meta],
                            timeout=240.0,
                        )
                        meta = json.loads(out_meta.read_text(encoding="utf-8"))
                        rec = _import_asset(
                            store,
                            out_glb,
                            source="mcp",
                            parent_id=None,
                            operation={
                                "kind": "assemble_components",
                                "componentAssetIds": [c["asset_id"] for c in resolved_comps],
                            },
                            name=out_name,
                        )
                        updated = store.update_asset_meta(rec["id"], name=out_name, category=out_category, tags=out_tags)
                        cap_dir = store.root / "captures"
                        cap_dir.mkdir(parents=True, exist_ok=True)
                        ts_tag = int(time.time())
                        tiles_map = meta.get("tiles") or {}
                        per_view_render_paths: dict[str, str] = {}
                        for k in ("iso", "top", "front", "side"):
                            if tiles_map.get(k) and Path(tiles_map[k]).is_file():
                                dst_tile = cap_dir / f"asm_{rec['id'][:16]}_{ts_tag}_{k}.png"
                                shutil.copy2(tiles_map[k], dst_tile)
                                per_view_render_paths[k] = str(dst_tile)
                        audit_sheet_path = None
                        if all(tiles_map.get(k) and Path(tiles_map[k]).is_file() for k in ("iso", "top", "front", "side")):
                            sheet_p = cap_dir / f"asm_{rec['id'][:16]}_{ts_tag}.png"
                            imgs = [Image.open(tiles_map[k]) for k in ("iso", "top", "front", "side")]
                            tw, th = imgs[0].size
                            sheet = Image.new("RGB", (tw * 2, th * 2), (235, 238, 246))
                            sheet.paste(imgs[0], (0, 0))
                            sheet.paste(imgs[1], (tw, 0))
                            sheet.paste(imgs[2], (0, th))
                            sheet.paste(imgs[3], (tw, th))
                            sheet.save(sheet_p, compress_level=1)
                            for im in imgs:
                                im.close()
                            audit_sheet_path = str(sheet_p)
                        visual_score = None
                        ref_4view = p.get("ref_4view_path")
                        ref_views = p.get("ref_views")
                        if (ref_4view or ref_views) and tiles_map:
                            try:
                                diff_p = cap_dir / f"diff_{rec['id'][:16]}_{ts_tag}.png"
                                cmp_p = cap_dir / f"compare_{rec['id'][:16]}_{ts_tag}.png"
                                visual_score = _score_4view_against_ref(
                                    tiles_map,
                                    str(ref_4view) if ref_4view else None,
                                    True,
                                    int(meta.get("triangles") or 0),
                                    diff_out_path=diff_p,
                                    compare_out_path=cmp_p,
                                    ref_views=ref_views if isinstance(ref_views, dict) else None,
                                    per_view_dir=cap_dir,
                                    tag_prefix=f"asm_{rec['id'][:16]}_{ts_tag}_",
                                )
                            except Exception as exc:
                                visual_score = {"error": f"{type(exc).__name__}: {exc}"}
                        return {
                            "asset": _summarize_asset(updated, detail),
                            "componentCount": meta.get("componentCount"),
                            "components": meta.get("components"),
                            "meshCount": meta.get("meshCount"),
                            "triangles": meta.get("triangles"),
                            "embeddedImages": meta.get("embeddedImages"),
                            "bounds": meta.get("bounds"),
                            "auditSheetPath": audit_sheet_path,
                            "perViewRenderPaths": per_view_render_paths,
                            "visualScore": visual_score,
                        }
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                res = await asyncio.to_thread(_do_assemble)
                return _ok(
                    "model_3d",
                    action,
                    res,
                    next_hint=f"Assembled '{out_name}' from {res.get('componentCount')} components ({res.get('triangles')} tris, {len(res.get('embeddedImages') or [])} embedded textures).",
                )
            if action == "inspect":
                from .production import inspect_model_asset
                aid = _require_str(asset_id, "asset_id")
                return _ok("model_3d", action, await asyncio.to_thread(inspect_model_asset, store, aid))
            if action == "refine":
                from .production import (
                    ALLOWED_REFINE_OPS,
                    RefineRequest,
                    _bake_revision_metadata,
                    _build_refine_args,
                    _import_asset,
                    _make_stage_tempdir,
                    _prepare_refine_payload,
                    _quad_suffix,
                    _refine_timeout,
                )
                aid = _require_str(asset_id, "asset_id")
                op_raw = _require_str(operation, "operation")
                op = op_raw.strip().lower()
                if op not in ALLOWED_REFINE_OPS:
                    raise ValueError(f"Unsupported refine operation: {op_raw} (allowed: {', '.join(sorted(ALLOWED_REFINE_OPS))})")
                source_path = store.asset_path(aid)
                payload = _build_refine_args(RefineRequest(**{**p, "operation": op}))

                def _do_refine():
                    tmp_dir = _make_stage_tempdir(store, "mcp_refine_")
                    try:
                        out_path = tmp_dir / "output.glb"
                        bridge_args = _prepare_refine_payload(payload, source_path, tmp_dir, store=store, asset_id=aid)
                        stdout = _run_blender(
                            "blender_refine.py",
                            [source_path, out_path, json.dumps(bridge_args, ensure_ascii=False)],
                            cwd=tmp_dir,
                            what="Refining",
                            writes=[out_path],
                            **_refine_timeout(payload),
                        )
                        revision = {"kind": "refine", "parentId": aid, "params": payload, **_bake_revision_metadata(stdout)}
                        out_name = name or (
                            f"{source_path.stem[:42]}_{_quad_suffix(payload)}"
                            if op == "quad_retopo"
                            else f"{source_path.stem}_{op}"
                        )
                        return _import_asset(store, out_path, source="mcp", parent_id=aid, category=store.asset(aid)["category"], operation=revision, name=out_name)
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("model_3d", action, await asyncio.to_thread(_do_refine))
            return _err("model_3d", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("model_3d", action, _run, skill_ctx={"op": (params or {}).get("op")} if action == "blender_session" else None)

    # -----------------------------------------------------------------------
    # 4. motion
    # -----------------------------------------------------------------------

    @server.tool()
    async def motion(
        action: Literal[
            "list_presets",
            "generate_preset",
            "keyframe_build",
            "import_mocap",
            "extract_video",
            "retarget",
            "apply_hand_pose",
            "stylize",
            "mirror",
            "trim_loop",
            "blend_layers",
            "sequence",
            "pack_clips",
            "export_pack",
            "analyze",
            "get_doc",
            "commit_doc",
            "edit_joint",
            "propose_rig",
            "bind_rig",
            "get_rig_map",
            "update_rig_map",
            "diagnose_rig",
            "repair_rig",
            "audit_quality",
        ] = "list_presets",
        asset_id: str | None = None,
        target_model_id: str | None = None,
        overlay_asset_id: str | None = None,
        preset_id: str | None = None,
        prompt: str | None = None,
        file_path: str | None = None,
        name: str | None = None,
        category: str | None = None,
        params: dict[str, Any] | None = None,
        items: list[dict[str, Any]] | None = None,
        detail: Literal["summary", "full"] = "summary",
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Author, import, retarget, edit, diagnose, and export skeletal character animations for humanoid rigs.
        Use to generate clips from presets, explicit IK/FK keyframes, mocap, or video, retarget clips onto a character GLB, fix rig/bone maps, edit joints or curves, or pack multi-clip exports. Do not use for rigid mechanical hinges/spins on static props (use model_3d action='joints') or for saving/baking reusable character presets (use character_assembly).
        Actions:
        - Generate & import: list_presets (browse cloud CC0 motions), generate_preset (create clip from explicit preset_id), keyframe_build (build clip from explicit IK/FK poses at fps), import_mocap (import BVH/FBX/GLB mocap), extract_video (extract pose motion from video).
        - Rig a static humanoid: propose_rig (read joint positions from the shape of asset_id; params.front is the axis its face points to: +Z, -Z, +X or -X; saves nothing), bind_rig (save a skinned version; params.joints, params.skeletonStandard, params.front all required). Check every joint whose source is not "measured" and all warnings before binding. No fingers, faces, clothes or four-legged bodies.
        - Rig & retarget: retarget (52-bone retarget onto target_model_id), apply_hand_pose (solve left/right hand pose), get_rig_map/update_rig_map (inspect or save bone mapping), diagnose_rig/repair_rig (lint and fix skeleton issues), audit_quality (render audit frames/video + linter).
        - Edit & pack: analyze (clip stats/duration), get_doc/commit_doc (read and bake keyframe curve doc), edit_joint (adjust single joint track), stylize (speed, amplitude, posture, root motion), mirror (flip left/right), trim_loop (trim and blend seamless loop), blend_layers (mask-blend overlay clip), sequence (chain clips with transitions), pack_clips (embed multiple clips on one rig GLB; items as clips of character_assembly), export_pack (export engine motion package).
        Skill: assetstudio-motion."""
        async def _run():
            p = dict(params or {})
            if action == "list_presets":
                presets = library.rows("motion")
                if category:
                    presets = [x for x in presets if str(x.get("category") or "").lower() == category.lower()]
                return _ok("motion", action, _paginate([_summarize_motion_preset(x, detail) for x in presets], limit, offset))
            if action == "generate_preset":
                from . import motion_library
                pid = _require_str(preset_id, "preset_id")
                _check_params(p, "leftHandPose", "rightHandPose", "antiClip")
                raw_lp = p.get("leftHandPose")
                raw_rp = p.get("rightHandPose")
                res = await asyncio.to_thread(
                    motion_library.generate_preset_motion,
                    store,
                    pid,
                    target_model_id=target_model_id,
                    left_hand_pose=None if raw_lp is None else str(raw_lp),
                    right_hand_pose=None if raw_rp is None else str(raw_rp),
                    anti_clip=bool(p.get("antiClip", True)),
                )
                return _ok("motion", action, res)
            if action == "keyframe_build":
                from . import ik_solver, motion_doc, motion_edit, motion_engine
                from .planner import PlannerValidationError, get_humanoid_joints, sanitize_name, validate_motion_plan
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result

                raw_plan = dict(p.get("plan") if isinstance(p.get("plan"), dict) else p)
                raw_clip_name = str(name or raw_plan.get("name") or "").strip()
                if not raw_clip_name:
                    raise Problem(
                        422,
                        "keyframe_build requires an explicit clip name (pass name or params.name)",
                        code="CLIP_NAME_REQUIRED",
                    )
                raw_plan["name"] = raw_clip_name
                if not raw_plan.get("fps"):
                    raw_plan["fps"] = 30
                allowed = get_humanoid_joints()
                clean_name = sanitize_name(raw_clip_name, raw_clip_name, max_len=48)
                use_ik = isinstance(raw_plan.get("keyframes"), list) and len(raw_plan.get("keyframes") or []) > 0
                if use_ik:
                    kfs_in = raw_plan["keyframes"]
                    norm_kfs: list[dict[str, Any]] = []
                    for idx, kf in enumerate(kfs_in):
                        if not isinstance(kf, dict) or "time" not in kf:
                            raise Problem(422, f"IK keyframe #{idx} must be a dict with 'time' and 'pose'")
                        try:
                            kf_t = float(kf["time"])
                        except (TypeError, ValueError) as exc:
                            raise Problem(422, f"IK keyframe #{idx} has invalid time") from exc
                        pose_in = kf.get("pose") if isinstance(kf.get("pose"), dict) else {
                            k: v for k, v in kf.items() if k not in ("time", "ease")
                        }
                        raw_ease = kf.get("ease")
                        ease_v = "smooth" if raw_ease is None or str(raw_ease).strip() == "" else str(raw_ease).strip().lower()
                        if ease_v not in ("smooth", "snap_in", "snap_out", "linear"):
                            raise Problem(
                                422,
                                f"IK keyframe #{idx} has invalid ease {ease_v!r}; allowed: smooth, snap_in, snap_out, linear",
                                code="INVALID_EASE",
                            )
                        norm_kfs.append({"time": max(0.0, kf_t), "ease": ease_v, "pose": dict(pose_in)})
                    norm_kfs.sort(key=lambda item: item["time"])
                    max_t = max((item["time"] for item in norm_kfs), default=1.0)
                    dur_v = float(raw_plan.get("duration") or max(max_t, 0.2))
                    fps_v = max(1, min(120, int(round(float(raw_plan.get("fps") or 30)))))
                    plan = {
                        "name": clean_name,
                        "fps": fps_v,
                        "duration": max(0.1, min(120.0, dur_v)),
                        "keyframes": norm_kfs,
                    }
                    pose_count = len(norm_kfs)
                    build_mode = "ik"
                else:
                    poses_in = raw_plan.get("poses")
                    if isinstance(poses_in, list):
                        for idx, pose_item in enumerate(poses_in):
                            if isinstance(pose_item, dict) and pose_item.get("ease") is not None:
                                ev = str(pose_item["ease"]).strip().lower()
                                if ev and ev not in ("smooth", "snap_in", "snap_out", "linear"):
                                    raise Problem(
                                        422,
                                        f"FK pose #{idx} has invalid ease {ev!r}; allowed: smooth, snap_in, snap_out, linear",
                                        code="INVALID_EASE",
                                    )
                    if not raw_plan.get("duration") and isinstance(poses_in, list) and poses_in:
                        try:
                            max_t = max(float(item.get("time", 0.0)) for item in poses_in if isinstance(item, dict))
                            if max_t > 0:
                                raw_plan["duration"] = max_t
                        except (TypeError, ValueError) as exc:
                            raise Problem(422, f"FK pose has invalid time: {exc}") from exc
                    try:
                        plan = validate_motion_plan(raw_plan, allowed_joints=allowed, fallback_name=clean_name)
                    except PlannerValidationError as exc:
                        raise Problem(422, f"{exc} (allowed joints: {', '.join(allowed)})") from exc
                    pose_count = len(plan["poses"])
                    build_mode = "fk"

                def _kf_build():
                    tmp_dir = _make_stage_tempdir(store, "mcp_motion_kf_")
                    try:
                        glb_raw = (
                            ik_solver.compile_ik_motion_glb(plan)
                            if build_mode == "ik"
                            else motion_engine.text_motion_glb(plan)
                        )
                        out_path = _write_glb_result(glb_raw, tmp_dir / "motion.glb", "关键帧动作生成")
                        if target_model_id:
                            target_meta = store.asset(target_model_id)
                            model_path = store.asset_path(target_model_id)
                            retargeted = motion_edit.retarget_motion(
                                out_path,
                                model_path,
                                align_rest_pose=True,
                                ground_feet=True,
                                loop_blend_frames=6,
                                store=store,
                                target_asset_id=target_model_id,
                                source_skeleton_standard="assetstudio_engine",
                            )
                            out_path = _write_glb_result(retargeted, tmp_dir / "motion_retargeted.glb", "关键帧动作重定向")
                            rec = _import_asset(
                                store, out_path, source="mcp", parent_id=target_model_id, category="character_anim",
                                operation={"kind": "motion_keyframes_retarget", "mode": build_mode, "modelId": target_model_id, "plan": plan},
                                name=f"{Path(target_meta['name']).stem}_{plan['name']}.glb",
                                skeleton_standard=target_meta.get("skeletonStandard"),
                            )
                            motion_doc.copy_rig_profile(store, target_model_id, rec["id"])
                            return {
                                "asset": rec,
                                "mode": build_mode,
                                "duration": plan["duration"],
                                "poseCount": pose_count,
                                "joints": list(allowed),
                            }
                        return {
                            "asset": _import_asset(
                                store, out_path, source="mcp", parent_id=asset_id,
                                category="motion_clip",
                                operation={"kind": "motion_keyframes_ik" if build_mode == "ik" else "motion_keyframes", "mode": build_mode, "plan": plan},
                                name=plan["name"],
                                skeleton_standard="assetstudio_engine",
                            ),
                            "mode": build_mode,
                            "duration": plan["duration"],
                            "poseCount": pose_count,
                            "joints": list(allowed),
                        }
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_kf_build))
            if action == "import_mocap":
                from . import motion_library
                src = Path(_require_str(file_path, "file_path")).expanduser().resolve()
                return _ok("motion", action, await asyncio.to_thread(motion_library.import_mocap_file, store, src, name=name))
            if action == "extract_video":
                from .production import import_video_motion
                _check_params(p, "footLock")
                src = Path(_require_str(file_path, "file_path")).expanduser().resolve()
                if not src.is_file():
                    raise Problem(404, f"Video file not found: {src}")
                asset = await asyncio.to_thread(
                    import_video_motion, store, src, source="mcp", name=name or f"{src.stem}_mocap.glb",
                    foot_lock=bool(p.get("footLock", True)),
                )
                return _ok("motion", action, {"asset": asset})
            if action == "retarget":
                from . import motion_doc, motion_edit
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result, motion_asset_category
                mid = _require_str(asset_id, "asset_id")
                tgt = _require_str(target_model_id, "target_model_id")
                _check_params(p, "leftHandPose", "rightHandPose", "alignRestPose", "groundFeet", "loopBlendFrames", "boneMap",
                              "rigProfile", "antiClip")

                def _do_retarget():
                    motion_path = store.asset_path(mid)
                    model_path = store.asset_path(tgt)
                    target_meta = store.asset(tgt)
                    motion_meta = store.asset(mid)
                    raw_lp = p.get("leftHandPose")
                    raw_rp = p.get("rightHandPose")
                    l_pose = motion_edit.validate_hand_pose(raw_lp, "leftHandPose") if raw_lp is not None else None
                    r_pose = motion_edit.validate_hand_pose(raw_rp, "rightHandPose") if raw_rp is not None else None
                    tmp_dir = _make_stage_tempdir(store, "mcp_retarget_")
                    try:
                        glb_bytes = motion_edit.retarget_motion(
                            motion_path,
                            model_path,
                            align_rest_pose=bool(p.get("alignRestPose", True)),
                            ground_feet=bool(p.get("groundFeet", True)),
                            loop_blend_frames=max(0, int(p.get("loopBlendFrames", 0))),
                            bone_map=p.get("boneMap"),
                            rig_profile=p.get("rigProfile"),
                            left_hand_pose=l_pose,
                            right_hand_pose=r_pose,
                            anti_clip=bool(p.get("antiClip", True)),
                            store=store,
                            source_asset_id=mid,
                            target_asset_id=tgt,
                        )
                        out_path = _write_glb_result(glb_bytes, tmp_dir / "retargeted.glb", "动作重定向")
                        rec = _import_asset(
                            store, out_path, source="mcp", parent_id=tgt,
                            category=motion_asset_category(out_path), operation={"kind": "retarget", "modelId": tgt, "motionId": mid, "leftHandPose": l_pose, "rightHandPose": r_pose,
                                                                                      **motion_doc.inherited_loop(store, mid)},
                            name=name or f"{target_meta['name'].removesuffix('.glb')}_retargeted",
                            skeleton_standard=target_meta.get("skeletonStandard"),
                            motion_category=motion_meta.get("motionCategory"),
                        )
                        motion_doc.copy_rig_profile(store, tgt, rec["id"])
                        return {"asset": rec}
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_do_retarget))
            if action == "apply_hand_pose":
                from . import motion_doc, motion_edit
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result, motion_asset_category
                aid = _require_str(asset_id, "asset_id")
                _check_params(p, "leftHandPose", "rightHandPose")
                raw_lp = p.get("leftHandPose")
                raw_rp = p.get("rightHandPose")
                if raw_lp is None and raw_rp is None:
                    raise Problem(
                        422,
                        f"apply_hand_pose requires explicit leftHandPose and/or rightHandPose; allowed: {', '.join(motion_edit.HAND_POSE_PRESETS)}",
                        code="HAND_POSE_REQUIRED",
                    )
                lp = motion_edit.validate_hand_pose(raw_lp, "leftHandPose")
                rp = motion_edit.validate_hand_pose(raw_rp, "rightHandPose")

                def _hp():
                    src_meta = store.asset(aid)
                    tmp_dir = _make_stage_tempdir(store, "mcp_handpose_")
                    try:
                        glb_bytes = motion_edit.apply_hand_pose_to_glb(
                            store.asset_path(aid), left_pose=lp, right_pose=rp, store=store, asset_id=aid
                        )
                        out_path = _write_glb_result(glb_bytes, tmp_dir / "hand_pose.glb", "52骨手势求解")
                        rec = _import_asset(
                            store, out_path, source="mcp", parent_id=aid,
                            category=motion_asset_category(out_path), operation={"kind": "hand_pose", "leftHandPose": lp, "rightHandPose": rp,
                                                                                      **motion_doc.inherited_loop(store, aid)},
                            name=name or f"{Path(str(src_meta.get('name') or 'anim')).stem}_{lp or 'source'}_{rp or 'source'}",
                            skeleton_standard=src_meta.get("skeletonStandard"),
                            motion_category=src_meta.get("motionCategory"),
                        )
                        motion_doc.copy_rig_profile(store, aid, rec["id"])
                        return {"asset": rec}
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_hp))
            if action == "stylize":
                from . import motion_doc, motion_edit
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result, motion_asset_category
                aid = _require_str(asset_id, "asset_id")
                _check_params(p, "speed", "amplitude", "armSpace", "posture", "rootMotionMode")

                def _sty():
                    src_meta = store.asset(aid)
                    tmp_dir = _make_stage_tempdir(store, "mcp_stylize_")
                    try:
                        glb_bytes = motion_edit.stylize_motion(
                            store.asset_path(aid),
                            speed=float(p.get("speed", 1.0)),
                            amplitude=float(p.get("amplitude", 1.0)),
                            arm_space=float(p.get("armSpace", 0.0)),
                            posture=float(p.get("posture", 0.0)),
                            root_motion_mode=str(p.get("rootMotionMode", "in_place")),
                            store=store,
                            asset_id=aid,
                        )
                        out_path = _write_glb_result(glb_bytes, tmp_dir / "stylized.glb", "动作风格化")
                        rec = _import_asset(
                            store, out_path, source="mcp", parent_id=aid,
                            category=motion_asset_category(out_path), operation={"kind": "stylize", **p, **motion_doc.inherited_loop(store, aid)},
                            name=name or f"{Path(str(src_meta.get('name') or 'motion')).stem}_stylized",
                            skeleton_standard=src_meta.get("skeletonStandard"),
                            motion_category=src_meta.get("motionCategory"),
                        )
                        motion_doc.copy_rig_profile(store, aid, rec["id"])
                        return {"asset": rec}
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_sty))
            if action == "mirror":
                from . import motion_doc, motion_edit
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result, motion_asset_category
                aid = _require_str(asset_id, "asset_id")

                def _mir():
                    src_meta = store.asset(aid)
                    tmp_dir = _make_stage_tempdir(store, "mcp_mirror_")
                    try:
                        out_path = _write_glb_result(
                            motion_edit.mirror_motion(store.asset_path(aid), store=store, asset_id=aid),
                            tmp_dir / "mirrored.glb", "动作镜像",
                        )
                        rec = _import_asset(
                            store, out_path, source="mcp", parent_id=aid,
                            category=motion_asset_category(out_path), operation={"kind": "motion_mirror", "parentId": aid, **motion_doc.inherited_loop(store, aid)},
                            name=name or f"{src_meta['name'].removesuffix('.glb')}_mirrored",
                            skeleton_standard=src_meta.get("skeletonStandard"),
                            motion_category=src_meta.get("motionCategory"),
                        )
                        motion_doc.copy_rig_profile(store, aid, rec["id"])
                        return {"asset": rec}
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_mir))
            if action == "trim_loop":
                from . import motion_doc, motion_edit
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result, motion_asset_category
                aid = _require_str(asset_id, "asset_id")
                _check_params(p, "startFrame", "endFrame", "loopBlendFrames")

                def _trim():
                    src_meta = store.asset(aid)
                    tmp_dir = _make_stage_tempdir(store, "mcp_trim_")
                    try:
                        sf = max(0, int(p.get("startFrame", 0)))
                        ef_raw = p.get("endFrame")
                        ef = None if ef_raw is None else max(1, int(ef_raw))
                        lbf = max(0, int(p.get("loopBlendFrames", 8)))
                        out_path = _write_glb_result(
                            motion_edit.trim_and_loop_motion(
                                store.asset_path(aid),
                                start_frame=sf,
                                end_frame=ef,
                                loop_blend_frames=lbf,
                                store=store,
                                asset_id=aid,
                            ),
                            tmp_dir / "trimmed.glb", "动作裁切",
                        )
                        rec = _import_asset(
                            store, out_path, source="mcp", parent_id=aid,
                            category=motion_asset_category(out_path), operation={"kind": "motion_trim", "startFrame": sf, "endFrame": ef, "loopBlendFrames": lbf},
                            name=name or f"{src_meta['name'].removesuffix('.glb')}_loop",
                            skeleton_standard=src_meta.get("skeletonStandard"),
                            motion_category=src_meta.get("motionCategory"),
                        )
                        motion_doc.copy_rig_profile(store, aid, rec["id"])
                        return {"asset": rec}
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_trim))
            if action == "blend_layers":
                from . import motion_library
                base_id = _require_str(asset_id, "asset_id")
                ov_id = _require_str(overlay_asset_id, "overlay_asset_id")
                res = await asyncio.to_thread(
                    motion_library.blend_motion_layers,
                    store, base_id, ov_id,
                    mask=p.get("mask", "upper_body"),
                    weight=float(p.get("weight", 1.0)),
                    name=name,
                )
                return _ok("motion", action, res)
            if action == "sequence":
                from . import motion_doc, motion_edit
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result, motion_asset_category
                _check_params(p, "loopBlendFrames")
                seq_specs = list(items or [])
                if not seq_specs:
                    raise Problem(422, "Provide items=[{assetId, clipIndex?, speed?, blendFrames?}, ...]")
                for spec_i, spec in enumerate(seq_specs):
                    if not isinstance(spec, dict):
                        raise Problem(422, f"items[{spec_i}] must be an object")
                    _check_params(spec, "assetId", "clipIndex", "speed", "blendFrames", field=f"items[{spec_i}]")

                def _seq():
                    seq_tuples = []
                    rig_specs = []
                    first_cid = ""
                    for spec in seq_specs:
                        cid = _require_str(str(spec.get("assetId") or ""), "items[].assetId")
                        if not first_cid:
                            first_cid = cid
                        seq_tuples.append((
                            store.asset_path(cid),
                            int(spec.get("clipIndex", 0)),
                            float(spec.get("speed", 1.0)),
                            int(spec.get("blendFrames", 8)),
                        ))
                        rig_specs.append({"store": store, "asset_id": cid})
                    clip_name = name or "Sequenced_Motion"
                    glb_bytes = motion_edit.sequence_motions(
                        seq_tuples,
                        loop_blend_frames=int(p.get("loopBlendFrames", 0)),
                        name=clip_name,
                        rig_specs=rig_specs,
                    )
                    tmp_dir = _make_stage_tempdir(store, "mcp_seq_")
                    try:
                        out_path = _write_glb_result(glb_bytes, tmp_dir / "sequenced.glb", "动作序列拼接")
                        rec = _import_asset(
                            store, out_path, source="mcp", parent_id=None,
                            category=motion_asset_category(out_path), operation={
                                "kind": "motion_sequence",
                                "clipCount": len(seq_tuples),
                                "mode": glb_bytes.mode,
                                "fingersDropped": glb_bytes.fingers_dropped,
                            },
                            name=f"{clip_name}.glb",
                            skeleton_standard=glb_bytes.skeleton_standard,
                        )
                        if glb_bytes.mode == "lossless" and first_cid:
                            motion_doc.copy_rig_profile(store, first_cid, rec["id"])
                        return {
                            "asset": rec,
                            "mode": glb_bytes.mode,
                            "fingersDropped": glb_bytes.fingers_dropped,
                        }
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_seq))
            if action == "pack_clips":
                from . import motion_library
                rig_id = _require_str(target_model_id or asset_id, "target_model_id")
                _check_params(p)
                clip_specs = list(items or [])
                if not clip_specs:
                    raise Problem(422, "Provide items=[{assetId, name} or {assetId, role}, ...] to pack")
                res = await asyncio.to_thread(motion_library.pack_clips_into_glb, store, rig_id, clip_specs, name=name)
                return _ok("motion", action, res)
            if action == "export_pack":
                from . import motion_export
                raw_ids = [str(x) for x in (p.get("motionIds") or ([] if not asset_id else [asset_id]))]
                if not raw_ids:
                    raise Problem(422, "Provide asset_id or params.motionIds")
                res = await asyncio.to_thread(
                    motion_export.export_motion_package,
                    store,
                    motion_ids=raw_ids,
                    fmt=str(p.get("format", "glb")),
                    skeleton_standard=str(p.get("skeletonStandard", "source")),
                    fps=int(p.get("fps", 30)),
                    root_motion_mode=str(p.get("rootMotionMode", "in_place")),
                    only_animation=bool(p.get("onlyAnimation", False)),
                    model_id=target_model_id,
                    name=name,
                )
                return _ok("motion", action, res)
            if action == "analyze":
                from . import motion_edit
                aid = _require_str(asset_id, "asset_id")
                return _ok(
                    "motion",
                    action,
                    await asyncio.to_thread(
                        motion_edit.analyze_motion_clip,
                        store.asset_path(aid),
                        clip_index=int(p.get("clipIndex", 0)),
                        store=store,
                        asset_id=aid,
                    ),
                )
            if action == "get_doc":
                from . import motion_doc, motion_edit
                aid = _require_str(asset_id, "asset_id")
                _check_params(p, "clipIndex")
                clip_idx = max(0, int(p.get("clipIndex", 0)))
                source_plan: dict[str, Any] | None = None
                source_mode: str | None = None
                for rev in store.history(aid):
                    op = rev.get("operation")
                    if isinstance(op, dict) and isinstance(op.get("plan"), dict):
                        source_plan = op["plan"]
                        source_mode = "ik" if isinstance(source_plan.get("keyframes"), list) else "fk"
                        break
                saved = motion_doc.load_doc(store, aid, clip_idx)
                if saved is not None:
                    res_doc: dict[str, Any] = {"doc": saved.model_dump()}
                else:
                    doc_model = await asyncio.to_thread(
                        motion_edit.default_motion_document, store.asset_path(aid), aid, clip_idx, store=store
                    )
                    res_doc = {"doc": doc_model.model_dump()}
                if source_plan is not None:
                    res_doc["sourcePlan"] = source_plan
                    res_doc["sourceMode"] = source_mode
                return _ok("motion", action, res_doc)
            if action == "commit_doc":
                from . import motion_doc, motion_edit
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result, motion_asset_category
                aid = _require_str(asset_id, "asset_id")
                doc_payload = dict(p.get("doc") if isinstance(p.get("doc"), dict) else p)
                if not isinstance(doc_payload, dict) or not doc_payload:
                    raise Problem(422, "Provide params.doc motion document payload")
                clip_idx = max(0, int(doc_payload.get("clipIndex", p.get("clipIndex", 0))))
                doc_payload["assetId"] = aid
                doc_payload["clipIndex"] = clip_idx

                def _commit():
                    src_meta = store.asset(aid)
                    src_path = store.asset_path(aid)
                    glb_bytes = motion_edit.apply_motion_document(src_path, doc_payload, store=store, asset_id=aid)
                    rev = motion_doc.save_doc(store, doc_payload)
                    tmp_dir = _make_stage_tempdir(store, "mcp_doc_")
                    try:
                        out_path = _write_glb_result(glb_bytes, tmp_dir / "doc_commit.glb", "关键帧文档烘焙")
                        rec = _import_asset(
                            store, out_path, source="mcp", parent_id=aid,
                            category=motion_asset_category(out_path), operation={"kind": "motion_doc_commit", "parentId": aid, "revision": rev,
                                                                                      **motion_doc.inherited_loop(store, aid)},
                            name=name or f"{src_meta['name'].removesuffix('.glb')}_edited",
                            skeleton_standard=src_meta.get("skeletonStandard"),
                            motion_category=src_meta.get("motionCategory"),
                        )
                        motion_doc.copy_rig_profile(store, aid, rec["id"])
                        return {"revision": rev, "asset": rec}
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_commit))
            if action == "edit_joint":
                from . import motion_doc, motion_edit
                from .production import _import_asset, _make_stage_tempdir, _write_glb_result, motion_asset_category
                aid = _require_str(asset_id, "asset_id")

                def _ej():
                    src_meta = store.asset(aid)
                    glb_bytes = motion_edit.edit_motion(
                        store.asset_path(aid), p, clip_index=int(p.get("clipIndex", 0)), store=store, asset_id=aid
                    )
                    tmp_dir = _make_stage_tempdir(store, "mcp_joint_")
                    try:
                        out_path = _write_glb_result(glb_bytes, tmp_dir / "joint_edit.glb", "关节编辑")
                        rec = _import_asset(
                            store, out_path, source="mcp", parent_id=aid,
                            category=motion_asset_category(out_path), operation={"kind": "motion_edit", "params": p, **motion_doc.inherited_loop(store, aid)},
                            name=name or f"{src_meta['name'].removesuffix('.glb')}_joint",
                            skeleton_standard=src_meta.get("skeletonStandard"),
                            motion_category=src_meta.get("motionCategory"),
                        )
                        motion_doc.copy_rig_profile(store, aid, rec["id"])
                        return {"asset": rec}
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                return _ok("motion", action, await asyncio.to_thread(_ej))
            if action == "propose_rig":
                from . import auto_rig
                aid = _require_str(asset_id, "asset_id")
                _check_params(p, "front")
                front = _require_str(p.get("front"), "params.front")
                return _ok("motion", action, await asyncio.to_thread(auto_rig.propose_for_asset, store, aid, front=front))
            if action == "bind_rig":
                from . import auto_rig
                aid = _require_str(asset_id, "asset_id")
                _check_params(p, "joints", "skeletonStandard", "front")
                standard = _require_str(p.get("skeletonStandard"), "params.skeletonStandard")
                front = _require_str(p.get("front"), "params.front")
                return _ok("motion", action, await asyncio.to_thread(
                    auto_rig.rig_asset, store, aid, joints=p.get("joints"), skeleton_standard=standard, front=front, name=name,
                ))
            if action == "get_rig_map":
                from . import motion_edit
                mid = _require_str(target_model_id or asset_id, "target_model_id")
                info = await asyncio.to_thread(
                    motion_edit.inspect_target_rig, store.asset_path(mid), store=store, asset_id=mid
                )
                return _ok("motion", action, {"modelId": mid, **info})
            if action == "update_rig_map":
                from . import motion_doc, motion_edit
                mid = _require_str(target_model_id or asset_id, "target_model_id")
                _check_params(p, "skeletonStandard", "boneMap", "rigProfile")
                skel_std_in = p.get("skeletonStandard")
                maps = [key for key in ("boneMap", "rigProfile") if p.get(key) is not None]
                if len(maps) > 1 or (not maps and skel_std_in is None):
                    raise Problem(422, "Provide params.skeletonStandard and/or one of params.boneMap, params.rigProfile")
                if maps and not isinstance(p[maps[0]], dict):
                    raise Problem(422, f"params.{maps[0]} must be an object")
                if skel_std_in is not None:
                    cleaned_std = str(skel_std_in).strip()
                    if cleaned_std and cleaned_std not in motion_edit.KNOWN_SKELETON_STANDARDS:
                        raise Problem(
                            422,
                            f"Unknown skeletonStandard {cleaned_std!r}; allowed: {', '.join(sorted(motion_edit.KNOWN_SKELETON_STANDARDS))}",
                            code="INVALID_SKELETON_STANDARD",
                        )
                    store.update_asset_meta(mid, skeleton_standard=cleaned_std)
                if maps:
                    motion_doc.save_bone_map(store, mid, dict(p[maps[0]]))
                info = await asyncio.to_thread(
                    motion_edit.inspect_target_rig, store.asset_path(mid), store=store, asset_id=mid
                )
                return _ok("motion", action, {"modelId": mid, **info})
            if action == "diagnose_rig":
                from . import rig_linter
                aid = _require_str(asset_id, "asset_id")
                return _ok(
                    "motion",
                    action,
                    await asyncio.to_thread(
                        rig_linter.diagnose_asset,
                        store,
                        aid,
                        fps=int(p.get("fps", 30)),
                        mannequin=p.get("mannequin"),
                    ),
                )
            if action == "repair_rig":
                from . import rig_linter
                aid = _require_str(asset_id, "asset_id")
                return _ok(
                    "motion",
                    action,
                    await asyncio.to_thread(
                        rig_linter.repair_asset,
                        store,
                        aid,
                        remove_mesh_names=p.get("removeMeshNames"),
                        clean_skin_weights=bool(p.get("cleanSkinWeights", True)),
                        name=name,
                    ),
                )
            if action == "audit_quality":
                from . import motion_tools
                aid = _require_str(asset_id, "asset_id")
                res = await asyncio.to_thread(
                    motion_tools.render_motion_audit,
                    store, aid,
                    num_frames=int(p.get("numFrames", 12)),
                    make_mp4=bool(p.get("makeMp4", True)),
                    include_hand_closeup=bool(p.get("includeHandCloseup", True)),
                    run_linter=bool(p.get("runLinter", True)),
                    mannequin=p.get("mannequin"),
                )
                return _ok("motion", action, res)
            return _err("motion", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("motion", action, _run)

    # -----------------------------------------------------------------------
    # 5. character_assembly
    # -----------------------------------------------------------------------

    @server.tool()
    async def character_assembly(
        action: Literal["list", "save", "delete", "bake"] = "list",
        assembly_id: str | None = None,
        name: str | None = None,
        rig_asset_id: str | None = None,
        clips: list[dict[str, Any]] | None = None,
        tags: list[str] | None = None,
        replace_previous_bake: bool = True,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Save and bake reusable Character Assemblies that combine a rigged character GLB and motion clips into one game-ready multi-clip GLB.
        Use once a character rig and its retargeted motion clips exist and you want a single packaged character asset. Do not use to author or retarget individual motion clips (use motion) or to stage multiple actors, audio, and cameras (use scene).
        Actions: list (paginated saved assemblies), save (create or update an assembly from rig_asset_id, clips, and tags), delete (remove an assembly record), bake (compile the assembly into an archived multi-clip GLB; tell the user its warnings).
        clips: [{assetId or presetId, role, speed?}] with role idle (required) | walk | run | jump | attack | hit | death, or {assetId, role: "action", name} for any other one-off move. Publishing a baked character with roles to Godot or Unity also creates its state machine, a character scene/prefab and a playable test scene. Choose each role from what the clip shows, never from its name. {assetId, name} without role only packs the clip.
        Skill: assetstudio-character-assembly."""
        async def _run():
            from . import assemblies
            if action == "list":
                rows = assemblies.list_assemblies(store)
                return _ok("character_assembly", action, _paginate(rows, limit, offset))
            if action == "save":
                nm = _require_str(name, "name")
                rid = _require_str(rig_asset_id, "rig_asset_id")
                rec = assemblies.save_assembly(
                    store, name=nm, rig_asset_id=rid, clips=clips, tags=tags, assembly_id=assembly_id,
                )
                return _ok("character_assembly", action, {"assembly": rec})
            if action == "delete":
                aid = _require_str(assembly_id, "assembly_id")
                return _ok("character_assembly", action, assemblies.delete_assembly(store, aid))
            if action == "bake":
                aid = _require_str(assembly_id, "assembly_id")
                return _ok("character_assembly", action, await asyncio.to_thread(
                    assemblies.bake_assembly, store, aid, replace_previous_bake=replace_previous_bake,
                ))
            return _err("character_assembly", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("character_assembly", action, _run)

    # -----------------------------------------------------------------------
    # 6. vfx
    # -----------------------------------------------------------------------

    @server.tool()
    async def vfx(
        action: Literal[
            "list_presets",
            "contract",
            "check",
            "plan",
            "add_to_scene",
            "update_item",
            "unlock_preset",
            "generate_texture",
            "set_texture",
        ] = "list_presets",
        preset_id: str | None = None,
        item_id: str | None = None,
        prompt: str | None = None,
        category: str | None = None,
        texture: str | None = None,
        target: Literal["vfx", "scene"] = "vfx",
        params: dict[str, Any] | None = None,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Design, check, place, change, texture and unlock real-time game effects in the VFX workshop or Scene Director.
        Do not use to place actors/audio/cameras (use scene) or manage review notes (use frame_notes).
        Actions: list_presets (finished effects with access and price, by category or params.search), contract (the design format: every field, range and unit), check (params.graph: every problem of a design with its place, and what the compiler notes), plan (design from prompt, which a reference picture or video may replace, optional category, params.color, params.pictures [{image_path or video_path, shows: 'reference'|'current', seconds? for an image}], a video is split into its telling moments; with params.graph and params.revision it changes that design; returns a spec and the textures still to be drawn), add_to_scene (params.spec {name, category, color, graph} or preset_id into target; params x, y, z, rotation, scale, intensity, startFrame), update_item (params.patch: fields of a placed effect such as x, scale, color, startFrame, visible, or vfx with a whole design), unlock_preset (with plan or credits), generate_texture (draw prompt as a white on black pattern, params.grid [columns, rows] for a flipbook), set_texture (the same from params.image_path or image_base64, prompt says what it shows). Texture actions return an entry with its textureId for graph.textures and, with item_id and texture (its name in the design), put it into the placed effect; the server fills in the bytes.
        Skill: assetstudio-vfx."""
        from .vfx import api as effects
        from .vfx import design as designing

        async def _change(command, wait_seconds):
            return await _run_command({**command, "target": target}, wait_seconds=wait_seconds)

        def _failed(job):
            return job.get("status") == "failed" or (job.get("result") or {}).get("ok") is False

        async def _run():
            p = dict(params or {})
            _confine_run_paths(store, p)
            wait_seconds = float(p.pop("waitSeconds", 8.0))
            if action == "list_presets":
                # What ships with the app and the cloud catalogue, as the workshop library shows it: access (granted, plan,
                # credits), state (ready, download, locked, offline, or login when nobody is signed in) and price.
                all_rows = await asyncio.to_thread(library.rows, "vfx")
                keys = ("id", "name", "category", "tags", "tagLabels", "phases", "markers", "points", "tier", "price", "yourPrice",
                        "planFree", "access", "state")
                rows = [{k: r[k] for k in keys} for r in all_rows]
                if category:
                    rows = [r for r in rows if r["category"] == category]
                if prompt:
                    q = prompt.strip().lower()
                    rows = [r for r in rows if q in r["name"].lower() or q in r["id"].lower() or any(q in t.lower() for t in r["tags"])]
                return _ok("vfx", action, _paginate(rows, limit, offset))
            if action == "contract":
                from .vfx.schema import contract
                return _ok("vfx", action, {"contract": contract()})
            if action == "check":
                _check_params(p, "graph")
                graph = await asyncio.to_thread(vfx_textures.with_pictures, store, p.get("graph"))
                found = await asyncio.to_thread(effects.report, designing.with_blanks(graph) if isinstance(graph, dict) else graph)
                missing = designing.missing_textures(graph) if found["ok"] else {}
                return _ok("vfx", action, {**found, "texturesToDraw": missing})
            if action == "plan":
                _check_params(p, "color", "graph", "revision", "pictures")
                rows = []
                for row in p.get("pictures") or []:
                    if not isinstance(row, dict):
                        raise Problem(422, "params.pictures: a list of {image_path, shows, seconds?}")
                    _check_params(row, "image_path", "video_path", "shows", "seconds")
                    if row.get("shows") not in ("reference", "current"):
                        raise Problem(422, "params.pictures[].shows must be reference or current")
                    if (row.get("image_path") is None) == (row.get("video_path") is None):
                        raise Problem(422, "params.pictures[]: either image_path or video_path")
                    if row.get("video_path") is not None:
                        path = _validate_local_file(row["video_path"], "params.pictures[].video_path")
                        rows += [{"shows": row["shows"], **moment} for moment in await asyncio.to_thread(effects.moments, path)]
                        continue
                    path = _validate_local_file(row["image_path"], "params.pictures[].image_path")
                    rows.append({"shows": row["shows"], "seconds": row.get("seconds"),
                                 "image": vfx_textures.data_url(path.read_bytes())})
                previous = p.get("graph")
                if previous is not None:
                    previous = effects.checked(await asyncio.to_thread(vfx_textures.with_pictures, store, previous))
                out = await asyncio.to_thread(
                    effects.planned, store, prompt=effects.words(prompt or "", rows, previous), category=category, color=p.get("color"),
                    revision=p.get("revision") or "", previous=previous, pictures=effects.as_pictures(rows),
                    measured=await asyncio.to_thread(effects.counted, rows))
                spec = {**{k: out[k] for k in ("name", "category", "color")}, "graph": designing.without_pictures(out["graph"])}
                return _ok("vfx", action, {"spec": spec, "texturesToDraw": designing.missing_textures(out["graph"]),
                                           "notices": [*out["notices"], *await asyncio.to_thread(designing.unsimulated, out["graph"])],
                                           **{k: out[k] for k in ("beats", "planner", "model")}})
            if action == "add_to_scene":
                place = {k: float(p.pop(k, 0.0)) for k in ("x", "y", "z")}
                spec = p.pop("spec", None)
                _check_params(p, "scale", "intensity", "color", "startFrame", "rotation")
                if spec is not None:
                    from .vfx.item import SOURCE, source
                    if not isinstance(spec, dict):
                        raise Problem(422, "params.spec: an object with name, category, color and graph")
                    _check_params(spec, *SOURCE)
                    item = source({**spec, "graph": await asyncio.to_thread(vfx_textures.with_pictures, store, spec.get("graph"))})
                    creation = await _change({"type": "vfx.create", **item}, wait_seconds)
                    pid = ((creation.get("result") or {}).get("data") or {}).get("assetId")
                    if not pid:
                        return _command_envelope("vfx", action, creation)
                    cmd: dict[str, Any] = {"type": "item.add", "assetId": pid, **place}
                else:
                    # A preset (for a cloud one session, licence and entitlement are checked here: AUTH_REQUIRED,
                    # NOT_ENTITLED, OFFLINE_NOT_CACHED as for any preset). A free preset travels with its design; a
                    # paid one only as a reference, the app fetches the design with its own session and the agent
                    # never sees it.
                    cmd = await asyncio.to_thread(vfx_library.place_command, _require_str(preset_id, "preset_id"), **place)
                job = await _change(cmd, wait_seconds)
                if _failed(job):
                    return _command_envelope("vfx", action, job)
                created_id = ((job.get("result") or {}).get("data") or {}).get("id")
                if p and not created_id:
                    return _command_envelope("vfx", action, job, next_hint="The effect is not placed yet, so "
                                             f"{', '.join(sorted(p))} were not applied. Set them with update_item once it is.")
                if p:
                    changed = await _change({"type": "item.update", "id": created_id, "patch": p}, wait_seconds)
                    if _failed(changed):
                        return _command_envelope("vfx", action, changed, extra={"itemId": created_id})
                return _command_envelope("vfx", action, job, extra={"itemId": created_id})
            if action == "update_item":
                _check_params(p, "patch")
                patch = p.get("patch")
                if not isinstance(patch, dict) or not patch:
                    raise Problem(422, "params.patch: an object with the fields to change")
                if "vfx" in patch:
                    patch = {**patch, "vfx": effects.checked(await asyncio.to_thread(vfx_textures.with_pictures, store, patch["vfx"]))}
                return _command_envelope("vfx", action, await _change(
                    {"type": "item.update", "id": _require_str(item_id, "item_id"), "patch": patch}, wait_seconds))
            if action == "unlock_preset":
                expected = p.get("expectedCredits")
                asset_id = f"{vfx_library.FAMILY}.{_require_str(preset_id, 'preset_id')}"
                await asyncio.to_thread(library.get, asset_id)
                return _ok("vfx", action, await asyncio.to_thread(library.unlock, asset_id, int(expected) if expected is not None else None))
            if action in ("generate_texture", "set_texture"):
                if (item_id is None) != (texture is None):
                    raise Problem(422, "item_id and texture (its name in the design) belong together")
                shows = _require_str(prompt, "prompt")
                if action == "generate_texture":
                    _check_params(p, "grid")
                    tex = await asyncio.to_thread(vfx_textures.generate_vfx_texture, store, prompt=shows, grid=p.get("grid"))
                else:
                    _check_params(p, "image_path", "image_base64")
                    tex = await asyncio.to_thread(vfx_textures.import_vfx_texture, store, prompt=shows,
                                                  image_path=p.get("image_path"), image_base64=p.get("image_base64"))
                shown = {"texture": _summarize_texture(tex), "entry": {k: tex[k] for k in ("textureId", "prompt")}}
                if item_id is None:
                    return _ok("vfx", action, shown)
                job = await _change({"type": "vfx.texture", "id": item_id, "name": texture, "texture": vfx_textures.entry(tex)}, wait_seconds)
                return _command_envelope("vfx", action, job, extra=shown)
            return _err("vfx", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("vfx", action, _run)

    # -----------------------------------------------------------------------
    # 7. sfx
    # -----------------------------------------------------------------------

    @server.tool()
    async def sfx(
        action: Literal["status", "list_classes", "list_library", "synthesize", "auto_foley", "import_audio", "master_audio", "delete_audio"] = "list_classes",
        sound_class: str | None = None,
        material: str | None = None,
        weight: str | None = None,
        source: Literal["recipe", "library"] | None = None,
        audio_id: str | None = None,
        prompt: str | None = None,
        category: str | None = None,
        name: str | None = None,
        params: dict[str, Any] | None = None,
        detail: Literal["summary", "full"] = "summary",
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Synthesize, layer, plan auto-foley for, import, master, and manage game sound effects by explicit sound class, material, and weight (no static presets).
        Use to create one-shot or looping game audio with explicit sound_class/material/weight/variation control, generate an auto-foley cue plan from explicit contact frames and row sound specs, or master imported WAV files. Do not use to place audio clips on a scene timeline (use scene action='add_audio').
        Actions: status (check active audio synthesis/layering sources), list_classes (list all 14 sound classes with materials, lengths, and loudness targets), list_library (browse archived clips by category, sound_class, or project), synthesize (render an explicit sound_class + material + weight with optional layers, source='recipe'|'library' (that source only, SFX_NO_SOURCE when it cannot make the sound), and up to 4 round-robin variations; or plan from prompt via the configured planner), auto_foley (build a scene cue plan from explicit contactFrames/surface/footstepWeight and row sound specs), import_audio (archive a local WAV or base64 clip), master_audio (apply loudness and true-peak mastering for an explicit sound_class), delete_audio (remove a stored clip).
        Skill: assetstudio-sfx."""
        async def _run():
            p = dict(params or {})
            _confine_run_paths(store, p)
            if action == "status":
                return _ok("sfx", action, sfx_engine.get_sfx_engine_status(store))
            if action == "list_classes":
                return _ok("sfx", action, sfx_engine.list_sound_classes())
            if action == "list_library":
                proj_filter = str(p.get("project") or "").strip() or None
                rows, unreadable = await asyncio.to_thread(lambda: sfx_engine.read_library(store, project=proj_filter))
                if category:
                    rows = [r for r in rows if r.get("category") == category]
                if sound_class:
                    rows = [r for r in rows if r.get("soundClass") == sound_class]
                page = _paginate([_summarize_audio(r, detail) for r in rows], limit, offset)
                # Left out of the list above; delete_audio still takes their ids.
                return _ok("sfx", action, {**page, "unreadable": unreadable} if unreadable else page)
            if action == "synthesize":
                _check_params(p, "material", "weight", "source", "params", "layers", "seed", "variations", "durationSec")
                eff_mat = material if material is not None else p.get("material")
                eff_wt = weight if weight is not None else p.get("weight")
                eff_src = source if source is not None else p.get("source")
                eff_cls = sound_class
                clean_prompt = (prompt or "").strip()
                if not eff_cls:
                    if not clean_prompt:
                        raise Problem(422, "Provide explicit sound_class, material, and weight (or a prompt when the planner is available)")
                    from . import planner
                    await asyncio.to_thread(sfx_engine.usable_sources, eff_src)
                    try:
                        planned = await asyncio.to_thread(planner.plan_sound, clean_prompt, store=store)
                    except planner.PlannerError as exc:
                        status = 422 if isinstance(exc, planner.PlannerValidationError) else (
                            503 if isinstance(exc, planner.PlannerUnavailableError) else 502
                        )
                        raise Problem(status, exc.user_message, code="SFX_PLAN") from exc
                    eff_cls = planned["soundClass"]
                    eff_mat = eff_mat if eff_mat is not None else planned["material"]
                    eff_wt = eff_wt if eff_wt is not None else planned["weight"]
                kwargs: dict[str, Any] = {
                    "material": eff_mat, "weight": eff_wt, "source": eff_src, "params": p.get("params"),
                    "layers": p.get("layers"), "seed": p.get("seed"), "name": name, "category": category,
                    "variations": max(1, min(4, int(p.get("variations", 1)))),
                    "duration_sec": p.get("durationSec"),
                }
                res = await asyncio.to_thread(sfx_engine.synthesize, store, sound_class=eff_cls,
                                              description=clean_prompt, **kwargs)
                if detail == "summary":
                    out = {
                        "engine": res.get("engine"),
                        "audio": _summarize_audio(res["audio"], "summary"),
                        "variations": [_summarize_audio(v, "summary") for v in res.get("variations") or []],
                        "roundRobin": res.get("roundRobin"),
                    }
                    return _ok("sfx", action, out, next_hint="Attach to timeline via scene(action='add_audio', audio_id=...).")
                return _ok("sfx", action, res)
            if action == "auto_foley":
                payload = dict(p.get("scene") or p)
                res = await asyncio.to_thread(sfx_engine.plan_auto_foley, store, payload)
                if detail == "summary":
                    res = {**res, "clips": [{k: v for k, v in c.items() if k != "waveform"} for c in res["clips"]]}
                return _ok("sfx", action, res)
            if action == "import_audio":
                _check_params(p, "wavBase64", "filePath")
                b64 = p.get("wavBase64")
                nm = name
                fp = p.get("filePath")
                if fp:
                    def _read_bounded_b64():
                        path_obj = Path(str(fp)).expanduser().resolve()
                        if not path_obj.is_file():
                            raise Problem(404, f"WAV file not found: {path_obj}")
                        with path_obj.open("rb") as fh:
                            raw = fh.read(sfx_engine.MAX_AUDIO_BYTES + 1)
                        if len(raw) == 0 or len(raw) > sfx_engine.MAX_AUDIO_BYTES:
                            raise Problem(413, f"Audio file size must be between 1 byte and {sfx_engine.MAX_AUDIO_BYTES} bytes")
                        return base64.b64encode(raw).decode("ascii"), path_obj.stem
                    b64, stem = await asyncio.to_thread(_read_bounded_b64)
                    nm = nm or stem
                b64_clean = _require_str(b64, "params.filePath or params.wavBase64")
                if category is not None and str(category).strip() != "":
                    cat_str = str(category).strip()
                    if cat_str not in sfx_engine.CATEGORIES:
                        raise Problem(422, f"invalid category {cat_str!r}; allowed: {', '.join(sfx_engine.CATEGORIES)}")
                    cat: Any = cat_str
                else:
                    cat = "sfx"
                rec = await asyncio.to_thread(sfx_engine.import_audio, store, wav_base64=b64_clean, name=nm or "导入音效", category=cat)
                return _ok("sfx", action, {"audio": _summarize_audio(rec, detail)})
            if action == "master_audio":
                aid = _require_str(audio_id, "audio_id")
                cls = _require_str(sound_class, "sound_class")
                res = await asyncio.to_thread(sfx_engine.master_audio, store, aid, cls)
                if detail == "summary":
                    res = {**res, "audio": _summarize_audio(res["audio"], "summary")}
                return _ok("sfx", action, res)
            if action == "delete_audio":
                aid = _require_str(audio_id, "audio_id")
                return _ok("sfx", action, await asyncio.to_thread(sfx_engine.delete_audio, store, aid))
            return _err("sfx", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("sfx", action, _run)

    # -----------------------------------------------------------------------
    # 8. scene
    # -----------------------------------------------------------------------

    @server.tool()
    async def scene(
        action: Literal[
            "compose",
            "list_saved",
            "get_saved",
            "save",
            "load",
            "delete",
            "add_actor",
            "add_audio",
            "bind_vfx_socket",
            "bind_vfx_points",
            "seek_timeline",
            "capture_viewport",
            "set_environment",
            "set_camera",
            "ai_frame_edit",
            "apply_patches",
            "export_bundle",
        ] = "list_saved",
        scene_id: str | None = None,
        asset_id: str | None = None,
        audio_id: str | None = None,
        item_id: str | None = None,
        name: str | None = None,
        frame: int | None = None,
        instruction: str | None = None,
        params: dict[str, Any] | None = None,
        detail: Literal["summary", "full"] = "summary",
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Compose, direct, preview, and export multi-asset 3D scenes combining models, characters, VFX, audio, environments, and cameras.
        Use for headless scene assembly and engine export (compose/export_bundle) or live Scene Director staging, timeline seeking, socket binding, and viewport capture. Do not use to create raw 3D models, motions, VFX graphs, or audio clips from scratch (use model_3d, motion, vfx, or sfx first).
        Actions: compose (headlessly build and optionally export a new scene from assetIds/audioIds/vfxIds or actors/items/audioClips), list_saved (browse saved scenes), get_saved (fetch full scene payload), save (store or update a named scene), load (open a saved scene in the live viewport), delete (a saved scene), add_actor (place a model/character on timeline frames 0..179), add_audio (place a library audio clip on the timeline), bind_vfx_socket (attach a VFX item to an actor bone), bind_vfx_points (params.pointBindings: bones that move its outside points), seek_timeline (frame 0..179), capture_viewport (PNG of the live viewport), set_environment (lighting/sky preset), set_camera (preset), ai_frame_edit (plan and apply structured scene patches from an instruction), apply_patches (apply explicit patches: [{targetId, field, op, value}] or [{addSound: {soundClass, material, weight, name, frame}}]), export_bundle (scene package for Unity/Godot/Unreal/Blender; refused with SCENE_INCOMPLETE and a list when it cannot hold every effect or sound, params.leaveOut=["effects","sounds"] goes without them, only after the user agreed).
        Skill: assetstudio-scene."""
        async def _run():
            p = dict(params or {})
            if action == "compose":
                from .scene_compose import compose_scene
                if scene_id:
                    raise Problem(422, "compose creates a new scene; omit scene_id")
                result = await asyncio.to_thread(compose_scene, store, p, name=name, asset_id=asset_id, audio_id=audio_id)
                return _ok("scene", action, result)
            wait_seconds = float(p.get("waitSeconds", 8.0))
            if action == "list_saved":
                proj_filter = str(p.get("project") or "").strip() or None
                rows = scenes.list_scenes(store, project=proj_filter)
                return _ok("scene", action, _paginate([_summarize_scene(r, detail) for r in rows], limit, offset))
            if action == "get_saved":
                sid = _require_str(scene_id, "scene_id")
                return _ok("scene", action, {"scene": scenes.get_scene(store, sid)})
            if action == "save":
                nm = _require_str(name, "name")
                _check_params(p, "scene", "description", "waitSeconds")
                sdata = p.get("scene")
                if not isinstance(sdata, dict):
                    raise Problem(422, "Missing required parameter: params.scene (object)")
                rec = scenes.save_scene(store, name=nm, scene=sdata, scene_id=scene_id, description=str(p.get("description", "")))
                return _ok("scene", action, {"scene": _summarize_scene(rec, detail)})
            if action == "load":
                sid = _require_str(scene_id, "scene_id")
                saved = scenes.get_scene(store, sid)
                # Paid effects are references: the app fetches their designs with its own session.
                job = await _run_command({"type": "scene.load", "name": saved["name"], "scene": scenes.reference_only(saved["scene"])}, wait_seconds=wait_seconds)
                return _command_envelope("scene", action, job, extra={"sceneId": sid})
            if action == "delete":
                sid = _require_str(scene_id, "scene_id")
                return _ok("scene", action, scenes.delete_scene(store, sid))
            if action == "add_actor":
                aid = _require_str(asset_id, "asset_id")
                role = str(p.get("role") or "").strip()
                if role not in ("character", "prop", "environment"):
                    raise Problem(422, "params.role is required and must be one of: character, prop, environment")
                rec = store.asset(aid)
                cmd = {
                    "type": "actor.add",
                    "actor": {
                        "assetId": aid,
                        "name": name or rec["name"],
                        "role": role,
                        "x": float(p.get("x", 0.0)), "y": float(p.get("y", 0.0)), "z": float(p.get("z", 0.0)),
                        "rotation": float(p.get("rotation", 0.0)), "scale": float(p.get("scale", 1.0)),
                        "startFrame": max(0, min(179, int(p.get("startFrame", frame or 0)))),
                        "speed": float(p.get("speed", 1.0)), "loop": bool(p.get("loop", True)),
                        "clipIndex": int(p.get("clipIndex", 0)), "visible": True,
                    },
                }
                return _command_envelope("scene", action, await _run_command(cmd, wait_seconds=wait_seconds))
            if action == "add_audio":
                aid = _require_str(audio_id, "audio_id")
                clip = sfx_engine.get_audio(store, aid)
                cmd = {
                    "type": "audio.add",
                    "audio": {
                        "audioId": clip["id"],
                        "name": name or clip["name"],
                        "url": clip["url"],
                        "startFrame": max(0, min(179, int(p.get("startFrame", frame or 0)))),
                        "durationSec": clip["durationSec"],
                        "volume": max(0.0, min(1.5, float(p.get("volume", 0.85)))),
                        "muted": False,
                        "category": clip["category"],
                        "prompt": clip.get("prompt", ""),
                        "waveform": clip.get("waveform") or [],
                    },
                }
                return _command_envelope("scene", action, await _run_command(cmd, wait_seconds=wait_seconds))
            if action == "bind_vfx_socket":
                iid = _require_str(item_id, "item_id")
                _check_params(p, "actorId", "boneName", "mode", "x", "y", "z", "waitSeconds")
                actor_id = p.get("actorId")
                binding: dict[str, Any] | None = None
                if actor_id:
                    bone_name = _require_str(p.get("boneName"), "params.boneName")
                    mode = str(p.get("mode", "follow")).strip()
                    if mode not in ("follow", "detach_at_start"):
                        raise Problem(422, f"invalid params.mode {mode!r}; allowed: follow, detach_at_start")
                    binding = {"actorId": str(actor_id), "boneName": bone_name, "mode": mode}
                patch = {
                    "socketBinding": binding,
                    "x": float(p.get("x", 0.0)), "y": float(p.get("y", 0.0)), "z": float(p.get("z", 0.0)),
                }
                return _command_envelope("scene", action, await _run_command({"type": "item.update", "id": iid, "patch": patch, "target": "scene"}, wait_seconds=wait_seconds))
            if action == "bind_vfx_points":
                iid = _require_str(item_id, "item_id")
                _check_params(p, "pointBindings", "waitSeconds")
                rows = p.get("pointBindings")
                scenes.check_point_rows(rows, "params.pointBindings")
                return _command_envelope("scene", action, await _run_command(
                    {"type": "item.update", "id": iid, "patch": {"pointBindings": rows}, "target": "scene"}, wait_seconds=wait_seconds))
            if action == "seek_timeline":
                f = 0 if frame is None else max(0, min(179, int(frame)))
                return _command_envelope("scene", action, await _run_command({"type": "timeline.seek", "frame": f, "itemId": item_id}, wait_seconds=wait_seconds))
            if action == "capture_viewport":
                f = None if frame is None else max(0, min(179, int(frame)))
                cmd = {"type": "viewport.capture", "target": str(p.get("target", "scene")), "frame": f, "itemId": item_id, "maxWidth": max(256, min(int(p.get("maxWidth", 960)), 1920))}
                job = await _run_command(cmd, wait_seconds=max(wait_seconds, 10.0))
                if job["status"] != "succeeded":
                    return _command_envelope("scene", action, job, next_hint="UI offline or capture pending; poll studio_info(action='command_status').")
                res_obj = job.get("result") or {}
                if res_obj.get("ok") is False:
                    return _command_envelope("scene", action, job)
                data = res_obj.get("data") or {}
                image_url = data.get("imageDataUrl")
                if not isinstance(image_url, str):
                    raise Problem(502, "Viewport capture missing image data URL")
                actual_frame = int(data.get("frame", f or 0))
                rev = res_obj.get("revision")

                def _archive():
                    path = frame_notes.save_viewport_capture(store, image_url, frame=actual_frame)
                    with Image.open(path) as png:
                        out: dict[str, Any] = {"frame": actual_frame, "width": png.width, "height": png.height, "path": str(path)}
                    if rev:
                        out["revision"] = rev
                    if p.get("includeDataUrl"):
                        out["imageDataUrl"] = image_url
                    return out

                return _ok("scene", action, await asyncio.to_thread(_archive))
            if action == "set_environment":
                from . import scene_director
                _check_params(p, "environment", "waitSeconds")
                env = _require_str(p.get("environment"), "params.environment").strip().lower()
                if env not in scene_director.ENVIRONMENTS:
                    raise Problem(422, f"unknown environment {env!r}; allowed: {', '.join(scene_director.ENVIRONMENTS)}")
                return _command_envelope("scene", action, await _run_command({"type": "scene.environment", "environment": env}, wait_seconds=wait_seconds))
            if action == "set_camera":
                from . import scene_director
                _check_params(p, "preset", "waitSeconds")
                cam = _require_str(p.get("preset"), "params.preset").strip()
                if cam not in scene_director._CAMERAS:
                    raise Problem(422, f"unknown camera preset {cam!r}; allowed: {', '.join(scene_director._CAMERAS)}")
                return _command_envelope("scene", action, await _run_command({"type": "scene.camera", "preset": cam}, wait_seconds=wait_seconds))
            if action == "ai_frame_edit":
                from . import planner, scene_director
                payload = dict(p)
                if scene_id:
                    saved = scenes.get_scene(store, scene_id)
                    payload = {**saved["scene"], **payload}
                if item_id:
                    payload["selectedItemId"] = item_id
                if frame is not None:
                    payload["frame"] = int(frame)
                if instruction:
                    payload["instruction"] = instruction
                try:
                    res = await asyncio.to_thread(scene_director.ai_edit_scene_frame, store, payload)
                except planner.PlannerError as exc:
                    status = 422 if isinstance(exc, planner.PlannerValidationError) else (
                        503 if isinstance(exc, planner.PlannerUnavailableError) else 502
                    )
                    raise Problem(status, exc.user_message, code="SCENE_EDIT_PLAN") from exc
                return _ok("scene", action, res)
            if action == "apply_patches":
                from . import scene_director
                payload = dict(p)
                patches = payload.pop("patches", None)
                if scene_id:
                    saved = scenes.get_scene(store, scene_id)
                    payload = {**saved["scene"], **payload}
                target_frame = int(frame) if frame is not None else payload.get("frame")
                return _ok(
                    "scene",
                    action,
                    await asyncio.to_thread(
                        scene_director.apply_scene_frame_patches,
                        payload,
                        target_frame,
                        patches,
                        store=store,
                    ),
                )
            if action == "export_bundle":
                from . import scene_director
                payload = dict(p)
                if scene_id:
                    payload["sceneId"] = scene_id
                if name:
                    payload["name"] = name
                return _ok("scene", action, await asyncio.to_thread(scene_director.export_scene_bundle, store, payload))
            return _err("scene", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("scene", action, _run)

    # -----------------------------------------------------------------------
    # 9. frame_notes
    # -----------------------------------------------------------------------

    @server.tool()
    async def frame_notes_tool(
        action: Literal["list", "add", "update_progress", "delete", "wait_open"] = "list",
        note_id: str | None = None,
        frame: int | None = None,
        comment: str | None = None,
        status: frame_notes.NoteStatus | None = None,
        scope: Literal["vfx", "scene", "all"] = "all",
        project: str = "",
        item_id: str | None = None,
        item_name: str | None = None,
        layer_id: str | None = None,
        layer_name: str | None = None,
        step_message: str = "",
        reply: str | None = None,
        timeout_seconds: float = 20.0,
        wait_seconds: float = 4.0,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Read, create, update, delete, or wait for timeline frame review notes pinned to frames 0..179 in VFX Lab or Scene Director.
        Use to collaborate on frame-specific visual feedback while iterating on a VFX item or scene shot; scope isolates 'vfx' and 'scene' notes cleanly. Do not use for modal user approval dialogs with image choices (use studio_info action='request_review').
        Actions: list (paginated notes filtered by status, scope, or project), add (pin a new note at frame 0..179 with optional item/layer metadata), update_progress (set note status, step_message, or reply and broadcast live agent status to the UI), delete (remove a note within its scope), wait_open (block up to timeout_seconds until an open note arrives).
        Skill: assetstudio-scene."""
        async def _run():
            scope_arg: frame_notes.NoteScope | None = None if scope == "all" else scope
            if action == "list":
                rows = await asyncio.to_thread(
                    lambda: frame_notes.list_notes(store, status=status, scope=scope_arg, project=project)
                )
                page = _paginate(rows, limit, offset)
                page["notes"] = page["items"]
                return _ok("frame_notes", action, page)
            if action == "add":
                if frame is None:
                    raise Problem(422, "Missing required parameter: frame (0..179)")
                cm = _require_str(comment, "comment")
                note = await asyncio.to_thread(
                    frame_notes.create_note,
                    store,
                    frame=int(frame),
                    comment=cm,
                    item_id=item_id,
                    item_name=item_name,
                    layer_id=layer_id,
                    layer_name=layer_name,
                    scope=scope_arg or "vfx",
                )
                return _ok("frame_notes", action, {"note": note})
            if action == "update_progress":
                nid = _require_str(note_id, "note_id")
                st = status or "in_progress"
                note = await asyncio.to_thread(
                    frame_notes.update_note,
                    store,
                    nid,
                    status=st,
                    progress=step_message or None,
                    step_message=step_message or None,
                    reply=reply,
                    scope=scope_arg,
                )
                live_cmd = {
                    "type": "ai.live.status",
                    "active": st == "in_progress",
                    "noteId": note["id"],
                    "scope": note.get("scope", "vfx"),
                    "frame": note["frame"],
                    "itemId": note["itemId"],
                    "layerId": note["layerId"],
                    "step": step_message or note.get("progress") or "",
                }
                job = await _run_command(live_cmd, wait_seconds=wait_seconds)
                return _ok("frame_notes", action, {"note": note, "liveJob": _sanitize_job(job)})
            if action == "delete":
                nid = _require_str(note_id, "note_id")
                return _ok("frame_notes", action, await asyncio.to_thread(frame_notes.delete_note, store, nid, scope=scope_arg))
            if action == "wait_open":
                deadline = time.monotonic() + max(0.5, min(float(timeout_seconds), 60.0))
                while True:
                    notes = await asyncio.to_thread(frame_notes.list_notes, store, status="open", scope=scope_arg)
                    if notes:
                        page = _paginate(notes, limit, offset)
                        page["notes"] = page["items"]
                        page["timedOut"] = False
                        return _ok("frame_notes", action, page)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return _ok("frame_notes", action, {"total": 0, "offset": 0, "limit": limit, "hasMore": False, "items": [], "notes": [], "timedOut": True})
                    await asyncio.sleep(min(0.25, remaining))
            return _err("frame_notes", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("frame_notes", action, _run, skill_ctx={"scope": scope})

    # Register tool under exact public name `frame_notes` (avoiding collision with imported module name)
    for t in list(server._tool_manager._tools.values()):  # type: ignore[attr-defined]
        if t.name == "frame_notes_tool":
            server._tool_manager._tools.pop("frame_notes_tool", None)  # type: ignore[attr-defined]
            t.name = "frame_notes"
            server._tool_manager._tools["frame_notes"] = t  # type: ignore[attr-defined]
            break

    # -----------------------------------------------------------------------
    # 10. provider_browser
    # -----------------------------------------------------------------------

    @server.tool()
    async def provider_browser(
        action: Literal["open", "snapshot", "act", "generate_web"] = "snapshot",
        provider: Literal["tripo", "meshy"] = "tripo",
        browser_action: Literal[
            "click", "double_click", "hover", "type", "fill",
            "upload", "press_key", "scroll", "navigate", "wait", "wait_download",
        ] = "click",
        prompt: str = "",
        url: str | None = None,
        file_path: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Automate authenticated Tripo or Meshy web sessions inside AssetStudio's embedded browser panel.
        Use when the user wants web-UI generation on Tripo or Meshy, or during hybrid component assembly to generate sculpted/organic/irregular 3D component base meshes (GLB) that are then bound via build_game_asset(component_assets=...). Do not use for local Blender/turnaround modeling (use model_3d) or general web browsing.
        Actions: open (open the Tripo or Meshy web panel at an optional URL), snapshot (capture DOM elements and save a local screenshotPath), act (execute browser_action such as click, fill, upload, press_key, scroll, navigate, wait, or wait_download), generate_web (queue automated web prompt/image generation on the selected provider).
        Skill: provider-browser-3d."""
        async def _run():
            p = dict(params or {})
            wait_seconds = float(p.get("waitSeconds", 20.0))
            if action == "open":
                cmd: dict[str, Any] = {"type": "provider.browser", "provider": provider, "action": "open"}
                if url:
                    cmd["url"] = url
                return _ok("provider_browser", action, {"job": await _run_command(cmd, wait_seconds=wait_seconds)})
            if action == "snapshot":
                cmd = {
                    "type": "provider.browser",
                    "provider": provider,
                    "action": "snapshot",
                    "includeScreenshot": bool(p.get("includeScreenshot", True)),
                    "maxWidth": max(480, min(int(p.get("maxWidth", 1280)), 1920)),
                }
                job = await _run_command(cmd, wait_seconds=wait_seconds)
                if job["status"] != "succeeded" or not isinstance(job.get("result"), dict):
                    return _ok("provider_browser", action, {"job": job})
                result = dict(job["result"])
                b64 = result.pop("screenshotBase64", None)
                mime = result.pop("screenshotMime", "image/jpeg")
                if isinstance(b64, str) and b64:
                    def _save_cap():
                        folder = store.root / "browser_captures"
                        folder.mkdir(parents=True, exist_ok=True)
                        ext = ".png" if "png" in str(mime) else ".jpg"
                        out = folder / f"{provider}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}{ext}"
                        out.write_bytes(base64.b64decode(b64))
                        return str(out)
                    result["screenshotPath"] = await asyncio.to_thread(_save_cap)
                return _ok("provider_browser", action, result)
            if action == "act":
                cmd = {
                    "type": "provider.browser",
                    "provider": provider,
                    "action": browser_action,
                    "clear": bool(p.get("clear", True)),
                    "waitMs": int(p.get("waitMs", 650)),
                    "timeoutMs": int(p.get("timeoutMs", 25000)),
                }
                for src_k, dst_k in (("index", "index"), ("x", "x"), ("y", "y"), ("text", "text"), ("key", "key"), ("deltaY", "deltaY")):
                    if p.get(src_k) is not None:
                        cmd[dst_k] = p[src_k]
                if url is not None:
                    cmd["url"] = url
                fp = file_path or p.get("filePath")
                if fp is not None:
                    from .agent_cli import confine_agent_file

                    cmd["filePath"] = str(confine_agent_file(store, fp, "file_path", assets=True, allow_cli_images=True))
                return _ok("provider_browser", action, {"job": await _run_command(cmd, wait_seconds=wait_seconds)})
            if action == "generate_web":
                if not prompt.strip() and not (file_path and file_path.strip()):
                    raise Problem(422, "Provide prompt or file_path")
                cmd = {"type": "provider.automate", "provider": provider, "prompt": prompt}
                if file_path and file_path.strip():
                    from .agent_cli import confine_agent_file

                    cmd["imagePath"] = str(confine_agent_file(store, file_path, "file_path", assets=True, allow_cli_images=True))
                return _ok("provider_browser", action, {"job": await _run_command(cmd, wait_seconds=wait_seconds)})
            return _err("provider_browser", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("provider_browser", action, _run)

    # -----------------------------------------------------------------------
    # 11. ui — Game UI Vector Studio (Declarative Scene Graph + Auto-Layout + Engine Exporters)
    # -----------------------------------------------------------------------

    @server.tool()
    async def ui(
        action: Literal[
            "state",
            "list_projects",
            "create_project",
            "switch_project",
            "duplicate_project",
            "rename_project",
            "delete_project",
            "list_templates",
            "apply_template",
            "append_template",
            "list_themes",
            "apply_theme",
            "list_icons",
            "get_tree",
            "set_tokens",
            "batch_design",
            "undo",
            "redo",
            "capture",
            "export",
        ] = "state",
        project_id: str | None = None,
        project_name: str | None = None,
        game_tag: str | None = None,
        template_id: str | None = None,
        theme_id: str | None = None,
        artboard_id: str | None = None,
        export_format: Literal["svg", "ue5", "unity", "godot", "json"] = "svg",
        tokens: dict[str, Any] | None = None,
        operations: list[dict[str, Any]] | None = None,
        detail: Literal["summary", "full"] = "summary",
        wait_seconds: float = 8.0,
    ) -> dict[str, Any]:
        """Create, edit, preview, and export multi-artboard game UI documents (HUDs, inventories, radial wheels, tech trees, crafting screens) in UI Vector Studio.
        Use for declarative vector UI layouts, design tokens, themes, icons, and game-engine UI exports. Do not use for 3D scene staging (use scene) or controlling AssetStudio's own desktop tabs (use studio_info).
        Actions:
        - Documents: state (current UI document summary or full tree), list_projects (all UI documents), create_project (new UI document from template/theme), switch_project/duplicate_project/rename_project/delete_project (manage UI documents).
        - Templates & styling: list_templates/apply_template/append_template (load or append built-in game UI kits), list_themes/apply_theme (browse or apply color/typography themes), list_icons (available vector icon IDs), set_tokens (update design tokens).
        - Editing & output: get_tree (inspect artboard node hierarchy), batch_design (apply atomic token/node/artboard operations), undo/redo (step document history), capture (render artboard screenshot), export (write SVG, Unity UIElements, UE5 UMG Python, Godot .tscn, or JSON).
        Skill: assetstudio-ui."""
        async def _notify_ui_sync(rev: int) -> str | None:
            try:
                job = await _run_command({"type": "ui.sync", "revision": rev}, wait_seconds=0.8)
            except Exception as exc:
                return f"ui.sync failed: {exc}"
            if isinstance(job, dict) and job.get("status") not in ("succeeded", None):
                return f"ui.sync status={job.get('status')}: {job.get('error') or 'UI client did not acknowledge sync'}"
            return None

        def _with_sync_warning(payload: dict[str, Any], sync_warn: str | None) -> dict[str, Any]:
            if sync_warn:
                return {**payload, "syncWarning": sync_warn}
            return payload

        async def _run():
            if action == "state":
                doc = await asyncio.to_thread(ui_vector.load_document, store, project_id)
                data = doc if detail == "full" else ui_vector.summarize_document(doc)
                if detail != "full":
                    data["projects"] = (await asyncio.to_thread(ui_vector.list_projects, store))["projects"]
                return _ok("ui", action, data, next_hint="Use ui(action='list_projects'), ui(action='create_project'), or ui(action='batch_design', operations=[...]).")
            if action == "list_projects":
                return _ok("ui", action, await asyncio.to_thread(ui_vector.list_projects, store))
            if action == "create_project":
                pname = _require_str(project_name, "project_name")
                tid = _require_str(template_id, "template_id")
                th = _require_str(theme_id, "theme_id")
                res = await asyncio.to_thread(
                    ui_vector.create_project,
                    store,
                    name=pname,
                    template_id=tid,
                    theme_id=th,
                    game_tag=game_tag or "",
                )
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning({"project": ui_vector.summarize_document(res["document"]), "totalProjects": res["total"]}, sync_warn))
            if action == "switch_project":
                pid = _require_str(project_id, "project_id")
                res = await asyncio.to_thread(ui_vector.switch_project, store, pid)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning({"activeProjectId": res["activeProjectId"], "project": ui_vector.summarize_document(res["document"])}, sync_warn))
            if action == "duplicate_project":
                pid = _require_str(project_id, "project_id")
                res = await asyncio.to_thread(ui_vector.duplicate_project, store, pid, name=project_name)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning({"project": ui_vector.summarize_document(res["document"]), "totalProjects": res["total"]}, sync_warn))
            if action == "rename_project":
                pid = _require_str(project_id, "project_id")
                res = await asyncio.to_thread(ui_vector.rename_project, store, pid, name=project_name, game_tag=game_tag)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning({"project": ui_vector.summarize_document(res["document"])}, sync_warn))
            if action == "delete_project":
                pid = _require_str(project_id, "project_id")
                res = await asyncio.to_thread(ui_vector.delete_project, store, pid)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning({"deletedProjectId": pid, "activeProjectId": res["activeProjectId"], "totalProjects": res["total"]}, sync_warn))
            if action == "list_templates":
                return _ok("ui", action, {"templates": list(ui_vector.UI_TEMPLATES.values())})
            if action == "list_themes":
                items = [{"id": t["id"], "name": t["name"], "desc": t["desc"], "accent": t["tokens"]["accent"], "bg": t["tokens"]["bg"]} for t in ui_vector.UI_THEMES.values()]
                return _ok("ui", action, {"themes": items})
            if action == "list_icons":
                return _ok("ui", action, {"icons": sorted(ui_vector.VECTOR_ICONS.keys()), "count": len(ui_vector.VECTOR_ICONS)})
            if action == "apply_template":
                tid = _require_str(template_id, "template_id")
                th = _require_str(theme_id, "theme_id")
                res = await asyncio.to_thread(ui_vector.apply_template_to_project, store, tid, theme_id=th, project_id=project_id)
                saved = res["document"]
                sync_warn = await _notify_ui_sync(saved["revision"])
                return _ok("ui", action, _with_sync_warning(ui_vector.summarize_document(saved), sync_warn), next_hint="Use ui(action='capture') to visually verify or ui(action='export', export_format='ue5').")
            if action == "append_template":
                tid = _require_str(template_id, "template_id")
                res = await asyncio.to_thread(ui_vector.append_template_to_project, store, tid, project_id=project_id)
                saved = res["document"]
                sync_warn = await _notify_ui_sync(saved["revision"])
                return _ok("ui", action, _with_sync_warning({"addedArtboardIds": res["addedArtboardIds"], **ui_vector.summarize_document(saved)}, sync_warn))
            if action == "apply_theme":
                th = _require_str(theme_id, "theme_id")
                res = await asyncio.to_thread(ui_vector.apply_operations, store, [{"op": "apply_theme", "themeId": th}], project_id=project_id)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning(ui_vector.summarize_document(res["document"]), sync_warn))
            if action == "set_tokens":
                if not isinstance(tokens, dict) or not tokens:
                    raise Problem(422, "tokens must be a non-empty object")
                res = await asyncio.to_thread(ui_vector.apply_operations, store, [{"op": "set_tokens", "tokens": tokens}], project_id=project_id)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning({"revision": res["document"]["revision"], "tokens": res["document"]["tokens"]}, sync_warn))
            if action == "get_tree":
                doc = await asyncio.to_thread(ui_vector.load_document, store, project_id)
                abs_list = doc.get("artboards") or []
                if artboard_id:
                    target = next((a for a in abs_list if a.get("id") == artboard_id), None)
                    if not target:
                        raise Problem(404, f"Artboard not found: {artboard_id}")
                    return _ok("ui", action, {"artboard": target, "tokens": doc.get("tokens")})
                return _ok("ui", action, {"artboards": abs_list, "tokens": doc.get("tokens")})
            if action == "batch_design":
                if not isinstance(operations, list) or not operations:
                    raise Problem(422, "operations must be a non-empty list of UI AST operations")
                res = await asyncio.to_thread(ui_vector.apply_operations, store, operations, project_id=project_id)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok(
                    "ui",
                    action,
                    _with_sync_warning(
                        {
                            "applied": res["applied"],
                            "summary": ui_vector.summarize_document(res["document"]),
                            "canUndo": res.get("canUndo", False),
                            "canRedo": res.get("canRedo", False),
                        },
                        sync_warn,
                    ),
                    next_hint="Use ui(action='capture') to inspect visual layout or ui(action='export', export_format='svg'|'ue5'|'unity'|'godot').",
                )
            if action == "undo":
                res = await asyncio.to_thread(ui_vector.undo_project, store, project_id)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning({"summary": ui_vector.summarize_document(res["document"]), "canUndo": res["canUndo"], "canRedo": res["canRedo"]}, sync_warn))
            if action == "redo":
                res = await asyncio.to_thread(ui_vector.redo_project, store, project_id)
                sync_warn = await _notify_ui_sync(res["document"]["revision"])
                return _ok("ui", action, _with_sync_warning({"summary": ui_vector.summarize_document(res["document"]), "canUndo": res["canUndo"], "canRedo": res["canRedo"]}, sync_warn))
            if action == "capture":
                cmd: dict[str, Any] = {"type": "ui.capture"}
                if artboard_id:
                    cmd["artboardId"] = artboard_id
                job = await _run_command(cmd, wait_seconds=wait_seconds)
                # Taken back, so a window that opens later does not run a screenshot nobody waits for.
                if store.withdraw(job["id"], "nobody waits for this screenshot any more"):
                    raise Problem(503, "The screenshot is taken by the AssetStudio app, and no window of it answered. Open the app on the UI page and repeat the call. "
                                       "The vector file needs no app: ui(action='export', export_format='svg').", code="UI_PAGE_NOT_OPEN")
                answer = job.get("result") or {}
                if job["status"] != "succeeded":
                    raise Problem(502, f"The AssetStudio app took no screenshot: {answer.get('error') or 'it has not answered yet, repeat the call with a larger wait_seconds'}", code="UI_CAPTURE_FAILED")
                shot = dict(answer.get("data") or {})
                data_url = shot.pop("dataUrl", None)
                if not isinstance(data_url, str) or "," not in data_url:
                    raise Problem(502, "The AssetStudio app answered without a picture", code="UI_CAPTURE_FAILED")

                def _save_png():
                    folder = store.root / "ui_captures"
                    folder.mkdir(parents=True, exist_ok=True)
                    out = folder / f"ui-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}.png"
                    out.write_bytes(base64.b64decode(data_url.split(",", 1)[1]))
                    return str(out)

                return _ok("ui", action, {**shot, "screenshotPath": await asyncio.to_thread(_save_png)})
            if action == "export":
                exp = await asyncio.to_thread(ui_vector.export_ui, store, fmt=export_format, artboard_id=artboard_id, project_id=project_id)
                preview = exp["content"] if detail == "full" else exp["content"][:1800]
                return _ok(
                    "ui",
                    action,
                    {
                        "format": exp["format"],
                        "filename": exp["filename"],
                        "path": exp["path"],
                        "bytes": exp["bytes"],
                        "files": exp.get("files", []),
                        "archivePath": exp.get("archivePath"),
                        "preview": preview,
                        "truncated": detail != "full" and len(exp["content"]) > 1800,
                    },
                )
            return _err("ui", action, "UNKNOWN_ACTION", f"Unsupported action: {action}")

        return await _dispatch("ui", action, _run)

    @server.tool()
    async def workflow(
        action: Literal["list", "run", "runs", "status", "cancel"] = "list",
        workshop: Literal["model_3d", "vfx", "motion", "sfx", "ui", "scene"] | None = None,
        prompt: str | None = None,
        attachments: list[str] | None = None,
        image: str | None = None,
        options: dict[str, Any] | None = None,
        workflow: str | None = None,
        target: str | None = None,
        run_id: str | None = None,
        detail: bool = False,
        wait_seconds: float = 0.0,
        limit: int = 30,
    ) -> dict[str, Any]:
        """Use AssetStudio's workshops through their input boxes and follow the runs.
        list: the environment checks, each workshop with ready/missing, what its input box accepts and the workflows it
        can start (with their options), paid ones included.
        run: submit a request to one workshop's input box (prompt, optional local file paths as attachments, and image,
        workflow, options and, to change something that exists, target); returns a runId. Runs go on in parallel.
        runs: every run of the open project, newest first, optionally of one workshop, including runs started in the app.
        status: one run by run_id; detail=true adds its stages and steps, parts, review questions, intermediate files
        per step, doubts, spend and the live feed. Waits up to wait_seconds (max 30) while the run is running.
        cancel: stop a run. A run that stops for a review waits for the person in the AssetStudio app."""
        async def _run():
            if action == "list":
                checks = await asyncio.to_thread(mcp_workflows.environment, store)
                listed: dict[str, Any] = {"environment": checks}
                try:
                    paid = await asyncio.to_thread(mcp_workflows.paid)
                except Problem as exc:
                    paid, listed["paidWorkflowsError"] = [], str(exc)
                listed["workshops"] = mcp_workflows.listing(checks, paid)
                return _ok("workflow", action, listed)
            if action == "runs":
                return _ok("workflow", action, {"runs": await asyncio.to_thread(mcp_workflows.runs, store, workshop, limit)})
            if action == "run":
                if workshop is None:
                    return _err("workflow", action, "MISSING_ARGUMENT", "workshop is required.",
                                "Call workflow(action='list') for the workshops.")
                try:
                    started = await asyncio.to_thread(mcp_workflows.run, store, workshop, prompt, attachments, image,
                                                    options, target, workflow=workflow)
                except mcp_workflows.NotReady as exc:
                    return _err("workflow", action, "NOT_READY", str(exc),
                                "The person sets this up in AssetStudio's settings; workflow(action='list') shows it.")
                return _ok("workflow", action, started,
                           "Follow it with workflow(action='status', run_id=..., wait_seconds=30).")
            if not run_id:
                return _err("workflow", action, "MISSING_ARGUMENT", "run_id is required.",
                            "workflow(action='runs') lists the runs.")
            if action == "cancel":
                return _ok("workflow", action, await asyncio.to_thread(mcp_workflows.cancel, store, run_id))
            return _ok("workflow", action, await mcp_workflows.wait_status(store, run_id, wait_seconds, full=detail))

        return await _dispatch("workflow", action, _run)

    # The protocol handlers decide what a client sees. Python callers inside the daemon use the server directly.
    low = server._mcp_server

    def _surface_info() -> dict[str, Any]:
        return MCP_CLIENT_INFO.get() or {}

    _orig_init_options = low.create_initialization_options

    def _init_options(*args, **kwargs):
        options = _orig_init_options(*args, **kwargs)
        if not mcp_workflows.is_app_run(_surface_info()):
            options.instructions = mcp_workflows.PUBLIC_INSTRUCTIONS
        return options

    low.create_initialization_options = _init_options  # type: ignore[method-assign]

    async def _surface_call_tool(name: str, arguments: dict[str, Any]):
        if not mcp_workflows.visible(name, _surface_info()):
            raise ToolError(f"Unknown tool: {name}")
        return await server.call_tool(name, arguments)

    low.call_tool(validate_input=False)(_surface_call_tool)

    async def _surface_list_resources():
        return await server.list_resources() if mcp_workflows.is_app_run(_surface_info()) else []

    async def _surface_list_templates():
        return await server.list_resource_templates() if mcp_workflows.is_app_run(_surface_info()) else []

    async def _surface_read_resource(uri):
        if not mcp_workflows.is_app_run(_surface_info()):
            raise ResourceError(f"Unknown resource: {uri}")
        return await server.read_resource(uri)

    low.list_resources()(_surface_list_resources)
    low.list_resource_templates()(_surface_list_templates)
    low.read_resource()(_surface_read_resource)

    _orig_list_tools = server.list_tools

    async def _scoped_list_tools():
        tools = await _orig_list_tools()
        info = MCP_CLIENT_INFO.get()
        if info.get("isRemote") or not info.get("turnId") or info.get("scope") in {None, "all"}:
            tools = [item for item in tools if item.name != "studio_media"]
        allowed = allowed_tools_for_scope(info.get("scope"))
        if _shape_worker():
            if allowed is not None and "model_3d" not in allowed:
                return []
            part = next(tool for tool in tools if tool.name == "model_3d").model_copy(deep=True)
            part.inputSchema["properties"]["action"]["enum"] = ["blender_build"]
            part.description = "Build the assigned Blender part. Pass inline Python in params.script."
            return [part]
        if allowed is None:
            return tools
        return [tool for tool in tools if tool.name in allowed]

    server.list_tools = _scoped_list_tools  # type: ignore[method-assign]

    async def _surface_list_tools():
        info = _surface_info()
        return [tool for tool in await _scoped_list_tools() if mcp_workflows.visible(tool.name, info)]

    server._mcp_server.list_tools()(_surface_list_tools)

    return server
