"""BYOK (Bring Your Own Key) Capability-Based AI Engine & Model Hub.

Design principles:
- Permanently 100% FREE & unlimited (zero paywall, zero usage cap, zero markup).
- Organized by CAPABILITY SCENARIO (NOT raw vendor protocol names):
    1. `dialogue`   — 智能对话与导演引擎（驱动 AI 抽屉、场景编排与参数精修）
    2. `model3d`    — 3D 资产生成引擎（Tripo3D / Meshy / 自定义 3D 生成接口）
    3. `multimodal` — 多模态与扩展服务（视觉识图、动作/音效外部 API）
- Supports custom channels (add/edit/delete), protocol selector inside each channel
  (`openai`, `anthropic`, `gemini`, `ollama`, `tripo`, `meshy`), Windows DPAPI local encryption,
  live latency test, AND one-click live remote model-list fetching (`fetch_provider_models`).
"""
from __future__ import annotations

import base64
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Sequence
from urllib import error as url_error, request as url_request
from urllib.parse import urlsplit

try:
    import httpx
except ImportError:
    httpx = None

from . import damaged_files
from . import providers as legacy_providers
from .i18n import tr
from .store import Problem, Store, default_root


CAPABILITY_GROUPS: tuple[dict[str, str], ...] = (
    {
        "id": "dialogue",
        "label": "智能对话与导演",
        "desc": "驱动全局 AI 助手、特效与动作规划（未配 Key 时默认走本地 Agent 命令行）",
    },
    {
        "id": "image",
        "label": "图像与四视图生成",
        "desc": "只有文字描述时先绘制白底四视图、概念图与参考素材",
    },
    {
        "id": "model3d",
        "label": "3D 资产生成",
        "desc": "直连文生/图生 3D 模型生成与绑骨贴图引擎",
    },
    {
        "id": "multimodal",
        "label": "视觉与多模态扩展",
        "desc": "视觉审图、外部动作生成或音频合成扩展接口",
    },
)

VALID_CAPABILITIES = ("dialogue", "image", "model3d", "multimodal")
VALID_PROTOCOLS = ("openai", "anthropic", "gemini", "ollama", "tripo", "meshy", "openai_image", "gemini_image", "mcp_image")
# What the person may set an image channel to draw at. Unset: media.preferred_image_size decides.
IMAGE_SIZES = ("1024x1024", "2048x2048", "4096x4096")

# The model a channel starts with, by service. Every id was read on the provider's own pages on 2026-12-23; providers
# switch models off, so look there again before changing one.
DEFAULT_MODELS = {
    "deepseek": "deepseek-flash",
    "siliconflow": "Qwen/Qwen2.5-72B-Instruct",
    "dashscope": "qwen3.7-plus",
    "zhipu": "glm-5.4",
    "openrouter": "anthropic/claude-opus-5.6",
    "openrouter_vision": "google/gemini-helium",
    "openai": "gpt-6-luna",
    "anthropic": "claude-opus-5-6",
    "gemini": "gemini-helium",
    "ollama": "qwen2.5:14b",
    "openai_image": "gpt-image-2.6-sunburst",
    "gemini_image": "gemini-nano-banana-3",
    "tripo": "v3.1-20260211",
    "meshy": "latest",
}

CHANNEL_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "templateId": "deepseek",
        "label": "DeepSeek 官方",
        "capability": "dialogue",
        "protocol": "openai",
        "baseUrl": "https://api.deepseek.com/v1",
        "model": DEFAULT_MODELS["deepseek"],
        "requiresKey": True,
        "placeholder": "sk-...",
    },
    {
        "templateId": "siliconflow",
        "label": "硅基流动 SiliconFlow",
        "capability": "dialogue",
        "protocol": "openai",
        "baseUrl": "https://api.siliconflow.cn/v1",
        "model": DEFAULT_MODELS["siliconflow"],
        "requiresKey": True,
        "placeholder": "sk-...",
    },
    {
        "templateId": "dashscope",
        "label": "阿里云通义千问",
        "capability": "dialogue",
        "protocol": "openai",
        "baseUrl": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": DEFAULT_MODELS["dashscope"],
        "requiresKey": True,
        "placeholder": "sk-...",
    },
    {
        "templateId": "zhipu",
        "label": "智谱 GLM",
        "capability": "dialogue",
        "protocol": "openai",
        "baseUrl": "https://open.bigmodel.cn/api/paas/v4",
        "model": DEFAULT_MODELS["zhipu"],
        "requiresKey": True,
        "placeholder": "...",
    },
    {
        "templateId": "openrouter",
        "label": "OpenRouter 聚合",
        "capability": "dialogue",
        "protocol": "openai",
        "baseUrl": "https://openrouter.ai/api/v1",
        "model": DEFAULT_MODELS["openrouter"],
        "requiresKey": True,
        "placeholder": "sk-or-...",
    },
    {
        "templateId": "openai_official",
        "label": "OpenAI / 兼容接口",
        "capability": "dialogue",
        "protocol": "openai",
        "baseUrl": "https://api.openai.com/v1",
        "model": DEFAULT_MODELS["openai"],
        "requiresKey": True,
        "placeholder": "sk-...",
    },
    {
        "templateId": "anthropic_official",
        "label": "Anthropic 接口",
        "capability": "dialogue",
        "protocol": "anthropic",
        "baseUrl": "https://api.anthropic.com",
        "model": DEFAULT_MODELS["anthropic"],
        "requiresKey": True,
        "placeholder": "sk-ant-...",
    },
    {
        "templateId": "gemini_official",
        "label": "Google AI Studio",
        "capability": "dialogue",
        "protocol": "gemini",
        "baseUrl": "https://generativelanguage.googleapis.com",
        "model": DEFAULT_MODELS["gemini"],
        "requiresKey": True,
        "placeholder": "AIza...",
    },
    {
        "templateId": "local_ollama",
        "label": "本机离线推理（Ollama / LM Studio）",
        "capability": "dialogue",
        "protocol": "ollama",
        "baseUrl": "http://127.0.0.1:11434/v1",
        "model": DEFAULT_MODELS["ollama"],
        "requiresKey": False,
        "placeholder": "本地无需密钥",
    },
    {
        "templateId": "vision_compat",
        "label": "多模态识图接口（OpenAI 兼容）",
        "capability": "multimodal",
        "protocol": "openai",
        "baseUrl": "https://api.openai.com/v1",
        "model": DEFAULT_MODELS["openai"],
        "requiresKey": True,
        "placeholder": "sk-...",
    },
    {
        "templateId": "openai_image_official",
        "label": "OpenAI 图像接口（/images/generations）",
        "capability": "image",
        "protocol": "openai_image",
        "baseUrl": "https://api.openai.com/v1",
        "model": DEFAULT_MODELS["openai_image"],
        "requiresKey": True,
        "placeholder": "sk-...",
    },
    {
        "templateId": "gemini_image_official",
        "label": "Google Gemini 图像模型",
        "capability": "image",
        "protocol": "gemini_image",
        "baseUrl": "https://generativelanguage.googleapis.com",
        "model": DEFAULT_MODELS["gemini_image"],
        "requiresKey": True,
        "placeholder": "AIza...",
    },
    {
        "templateId": "mcp_image_custom",
        "label": "自定义生图 MCP 扩展（HTTP / stdio）",
        "capability": "image",
        "protocol": "mcp_image",
        "baseUrl": "http://127.0.0.1:8188/mcp",
        "model": "generate_image",
        "requiresKey": False,
        "placeholder": "可选 Bearer Token（无需鉴权可留空）",
    },
)

# Built-in default channels (organized by capability; backward-compatible IDs preserved!)
DEFAULT_CHANNELS: tuple[dict[str, Any], ...] = (
    {
        "id": "openai_compatible",
        "name": "主对话渠道（兼容 DeepSeek / 通义 / 硅基 / OpenAI 接口）",
        "shortName": "主对话渠道",
        "capability": "dialogue",
        "kind": "llm",
        "protocol": "openai",
        "requiresKey": True,
        "defaultBaseUrl": "https://api.deepseek.com/v1",
        "defaultModel": DEFAULT_MODELS["deepseek"],
        "envKey": "OPENAI_COMPAT_API_KEY",
        "placeholder": "sk-...",
        "hint": "支持所有 OpenAI 协议渠道，填完 Key 可直接点「一键获取模型列表」",
        "builtin": True,
    },
    {
        "id": "local_engine",
        "name": "本机离线对话（Ollama / LM Studio）",
        "shortName": "本机离线推理",
        "capability": "dialogue",
        "kind": "llm",
        "protocol": "ollama",
        "requiresKey": False,
        "defaultBaseUrl": "http://127.0.0.1:11434/v1",
        "defaultModel": DEFAULT_MODELS["ollama"],
        "envKey": "",
        "placeholder": "本地服务无需密钥",
        "hint": "连接本机运行的离线模型，点击一键获取可自动扫描已拉取的本地模型",
        "builtin": True,
    },
    {
        "id": "tripo_api",
        "name": "Tripo3D 建模 API",
        "shortName": "Tripo3D API",
        "capability": "model3d",
        "kind": "3d",
        "protocol": "tripo",
        "requiresKey": True,
        "defaultBaseUrl": "https://openapi.tripo3d.ai/v3",
        "defaultModel": DEFAULT_MODELS["tripo"],
        "envKey": "TRIPO_API_KEY",
        "placeholder": "tsk_...",
        "hint": "直连 Tripo3D 商用开放接口生成高精度 PBR 3D 模型",
        "builtin": True,
    },
    {
        "id": "meshy_api",
        "name": "Meshy 3D 建模 API",
        "shortName": "Meshy API",
        "capability": "model3d",
        "kind": "3d",
        "protocol": "meshy",
        "requiresKey": True,
        "defaultBaseUrl": "https://api.meshy.ai/openapi/v2",
        "defaultModel": DEFAULT_MODELS["meshy"],
        "envKey": "MESHY_API_KEY",
        "placeholder": "msy_...",
        "hint": "同步给 3D 模型工坊的 Meshy 文本/图像生 3D 接口",
        "builtin": True,
    },
    {
        "id": "vision_reviewer",
        "name": "视觉审图与多模态分析接口",
        "shortName": "视觉多模态",
        "capability": "multimodal",
        "kind": "multimodal",
        "protocol": "openai",
        "requiresKey": True,
        "defaultBaseUrl": "https://openrouter.ai/api/v1",
        "defaultModel": DEFAULT_MODELS["openrouter_vision"],
        "envKey": "VISION_API_KEY",
        "placeholder": "sk-...",
        "hint": "用于 3D 截图质量审阅、参考图风格解析与多模态辅助",
        "builtin": True,
    },
    {
        "id": "openai_image",
        "name": "OpenAI 兼容生图渠道（/images/generations）",
        "shortName": "OpenAI 生图",
        "capability": "image",
        "kind": "image",
        "protocol": "openai_image",
        "requiresKey": True,
        "defaultBaseUrl": "https://api.openai.com/v1",
        "defaultModel": DEFAULT_MODELS["openai_image"],
        "envKey": "OPENAI_IMAGE_API_KEY",
        "placeholder": "sk-...",
        "hint": "用于文字生四视图、概念图与参考素材（支持 OpenAI 兼容图像接口）",
        "builtin": True,
    },
    {
        "id": "gemini_image",
        "name": "Google Gemini 生图渠道",
        "shortName": "Gemini 生图",
        "capability": "image",
        "kind": "image",
        "protocol": "gemini_image",
        "requiresKey": True,
        "defaultBaseUrl": "https://generativelanguage.googleapis.com",
        "defaultModel": DEFAULT_MODELS["gemini_image"],
        "envKey": "GEMINI_IMAGE_API_KEY",
        "placeholder": "AIza...",
        "hint": "Google AI Studio 原生图像生成接口，用于绘制白底四视图",
        "builtin": True,
    },
    {
        "id": "mcp_image",
        "name": "自定义生图 MCP 扩展",
        "shortName": "生图 MCP",
        "capability": "image",
        "kind": "image",
        "protocol": "mcp_image",
        "requiresKey": False,
        "defaultBaseUrl": "",
        "defaultModel": "generate_image",
        "envKey": "MCP_IMAGE_TOKEN",
        "placeholder": "可选 Bearer Token（本地无需密钥）",
        "hint": "接入任意文生图/图生图 MCP Server：地址填 HTTP URL（http://.../mcp）或本地命令（stdio:python -m ...），模型栏填工具名",
        "builtin": True,
    },
)

# Legacy ID aliases so any existing saved config (`openai`, `anthropic`, `gemini`, `ollama`) migrates cleanly
_LEGACY_META: dict[str, dict[str, Any]] = {
    "openai": {
        "name": "OpenAI 官方渠道",
        "shortName": "OpenAI 渠道",
        "capability": "dialogue",
        "kind": "llm",
        "protocol": "openai",
        "requiresKey": True,
        "defaultBaseUrl": "https://api.openai.com/v1",
        "defaultModel": DEFAULT_MODELS["openai"],
        "envKey": "OPENAI_API_KEY",
        "placeholder": "sk-proj-...",
        "hint": "兼容标准 OpenAI 协议，可一键拉取账号下全部模型",
    },
    "anthropic": {
        "name": "Anthropic 对话渠道",
        "shortName": "Anthropic 渠道",
        "capability": "dialogue",
        "kind": "llm",
        "protocol": "anthropic",
        "requiresKey": True,
        "defaultBaseUrl": "https://api.anthropic.com",
        "defaultModel": DEFAULT_MODELS["anthropic"],
        "envKey": "ANTHROPIC_API_KEY",
        "placeholder": "sk-ant-...",
        "hint": "原生 Anthropic Messages 协议，支持多步工具调用",
    },
    "gemini": {
        "name": "Google Gemini 对话渠道",
        "shortName": "Gemini 渠道",
        "capability": "dialogue",
        "kind": "llm",
        "protocol": "gemini",
        "requiresKey": True,
        "defaultBaseUrl": "https://generativelanguage.googleapis.com",
        "defaultModel": DEFAULT_MODELS["gemini"],
        "envKey": "GEMINI_API_KEY",
        "placeholder": "AIza...",
        "hint": "Google AI Studio 原生接口，支持一键拉取全部 Gemini 模型",
    },
    "ollama": {
        "name": "本机离线对话（Ollama）",
        "shortName": "本机 Ollama",
        "capability": "dialogue",
        "kind": "llm",
        "protocol": "ollama",
        "requiresKey": False,
        "defaultBaseUrl": "http://127.0.0.1:11434/v1",
        "defaultModel": DEFAULT_MODELS["ollama"],
        "envKey": "",
        "placeholder": "本地无需密钥",
        "hint": "连接本机 Ollama / LM Studio",
    },
}

_BUILTIN_BY_ID: dict[str, dict[str, Any]] = {c["id"]: c for c in DEFAULT_CHANNELS}
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{2,48}$")


def _keys_file(store: Store | None) -> Path:
    root = store.root if store is not None else default_root()
    return root / "ai_keys.json"


def _default_capability_modes() -> dict[str, str]:
    return {cap: "byok" for cap in VALID_CAPABILITIES}


def _read_raw(store: Store | None) -> dict[str, Any]:
    path = _keys_file(store)
    if not path.is_file():
        return {"activeLlm": None, "providers": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("无法读取 AI 密钥配置文件：{exc}", exc=exc)) from exc
    if not isinstance(data, dict):
        raise Problem(500, tr("AI 密钥配置文件格式无效"))
    data.setdefault("activeLlm", None)
    data.setdefault("providers", {})
    return data


def _write_raw(store: Store, data: dict[str, Any]) -> None:
    target = _keys_file(store)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".ai-keys-", suffix=".tmp")
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def _protect_secret(secret: str) -> dict[str, str]:
    raw = secret.strip()
    if os.name == "nt":
        try:
            import win32crypt  # type: ignore

            enc = win32crypt.CryptProtectData(raw.encode("utf-8"), None, None, None, None, 1)
            return {"protectedKey": base64.b64encode(enc).decode("ascii")}
        except Exception as exc:
            raise Problem(500, tr("无法使用本机 DPAPI 加密保存 API Key：{exc}", exc=exc)) from exc
    return {"apiKey": raw}


def _unprotect_secret(entry: dict[str, Any]) -> str | None:
    if not isinstance(entry, dict):
        return None
    if entry.get("protectedKey"):
        try:
            import win32crypt  # type: ignore

            enc = base64.b64decode(entry["protectedKey"], validate=True)
            return win32crypt.CryptUnprotectData(enc, None, None, None, 1)[1].decode("utf-8").strip() or None
        except Exception as exc:
            raise Problem(500, tr("当前用户无法解密已保存的 API Key，请重新配置")) from exc
    val = entry.get("apiKey")
    return str(val).strip() if isinstance(val, str) and val.strip() else None


def mask_key(key: str | None) -> str | None:
    if not key:
        return None
    clean = key.strip()
    if len(clean) <= 8:
        return "****" + clean[-2:]
    prefix = clean[:4] if clean[:3].isalpha() else clean[:2]
    return f"{prefix}****{clean[-4:]}"


def _resolve_spec(provider_id: str, entry: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if provider_id in _BUILTIN_BY_ID:
        return _BUILTIN_BY_ID[provider_id]
    if provider_id in _LEGACY_META:
        return {"id": provider_id, "builtin": False, **_LEGACY_META[provider_id]}
    if isinstance(entry, dict) and entry.get("custom"):
        cap = str(entry.get("capability") or "dialogue")
        proto = str(entry.get("protocol") or "openai")
        name = str(entry.get("name") or provider_id)
        return {
            "id": provider_id,
            "name": name,
            "shortName": str(entry.get("shortName") or name)[:24],
            "capability": cap,
            "kind": "llm" if cap == "dialogue" else ("3d" if cap == "model3d" else ("image" if cap == "image" else "multimodal")),
            "protocol": proto,
            "requiresKey": proto != "ollama",
            "defaultBaseUrl": str(entry.get("baseUrl") or "https://api.openai.com/v1"),
            "defaultModel": str(entry.get("model") or ""),
            "envKey": "",
            "placeholder": "本地无需密钥" if proto == "ollama" else "sk-...",
            "hint": "用户自定义 API 渠道，支持一键拉取远端模型列表",
            "builtin": False,
        }
    return None


def get_decrypted_key(store: Store | None, provider_id: str) -> str | None:
    raw = _read_raw(store)
    entry = raw.get("providers", {}).get(provider_id, {})
    spec = _resolve_spec(provider_id, entry if isinstance(entry, dict) else None)
    if not spec:
        return None
    if provider_id == "meshy_api":
        legacy_k = legacy_providers._key(store)
        if legacy_k:
            return legacy_k
    env_name = spec.get("envKey") or ""
    if env_name:
        env_val = os.getenv(env_name, "").strip()
        if env_val:
            return env_val
    return _unprotect_secret(entry)


def list_ai_providers(store: Store | None) -> dict[str, Any]:
    raw = _read_raw(store)
    saved = raw.get("providers", {})
    active_llm = raw.get("activeLlm")
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _append_channel(pid: str, spec: dict[str, Any], entry: dict[str, Any]) -> None:
        seen.add(pid)
        key_error: str | None = None
        try:
            key = get_decrypted_key(store, pid)
        except Problem as exc:
            key = None
            key_error = str(exc)
        protocol = str(entry.get("protocol") or spec["protocol"])
        requires_key = protocol not in ("ollama", "mcp_image") and bool(spec.get("requiresKey", True))
        base_url = str(entry.get("baseUrl") or spec["defaultBaseUrl"]).strip()
        model = str(entry.get("model") or spec["defaultModel"]).strip()
        cached_models = [str(m) for m in (entry.get("cachedModels") or []) if isinstance(m, str) and m.strip()]
        enabled = bool(entry.get("enabled", bool(key) if requires_key else bool(base_url) if protocol == "mcp_image" else False))
        configured = (
            bool(key)
            if requires_key
            else (bool(base_url) if protocol == "mcp_image" else bool(entry.get("enabled") or entry.get("baseUrl")))
        )
        cap = str(entry.get("capability") or spec.get("capability") or "dialogue")
        items.append(
            {
                "id": pid,
                "name": str(entry.get("name") or spec["name"]),
                "shortName": str(entry.get("shortName") or entry.get("name") or spec["shortName"])[:24],
                "capability": cap,
                "kind": "llm" if cap == "dialogue" else ("3d" if cap == "model3d" else ("image" if cap == "image" else "multimodal")),
                "protocol": protocol,
                "requiresKey": requires_key,
                "configured": configured,
                "enabled": enabled,
                "maskedKey": mask_key(key),
                **({"keyError": key_error} if key_error else {}),
                "baseUrl": base_url,
                "defaultBaseUrl": spec["defaultBaseUrl"],
                "model": model,
                "defaultModel": spec["defaultModel"],
                "imageSize": str(entry.get("imageSize") or ""),
                "cachedModels": cached_models[:200],
                "placeholder": spec["placeholder"],
                "hint": spec["hint"],
                "builtin": bool(spec.get("builtin", False)),
                "isActive": pid == active_llm,
            }
        )

    for spec in DEFAULT_CHANNELS:
        pid = spec["id"]
        entry = saved.get(pid, {}) if isinstance(saved.get(pid), dict) else {}
        _append_channel(pid, spec, entry)

    for pid, entry in saved.items():
        if pid in seen or not isinstance(entry, dict):
            continue
        spec = _resolve_spec(pid, entry)
        if spec:
            _append_channel(pid, spec, entry)

    if not active_llm:
        for item in items:
            if item["capability"] == "dialogue" and item["configured"]:
                active_llm = item["id"]
                item["isActive"] = True
                break

    return {
        "byokUnlimited": True,
        "activeLlm": active_llm,
        "groups": list(CAPABILITY_GROUPS),
        "templates": list(CHANNEL_TEMPLATES),
        "imageSizes": list(IMAGE_SIZES),
        "providers": items,
    }


def configure_ai_provider(
    store: Store,
    provider_id: str,
    *,
    api_key: str | None = None,
    clear_key: bool = False,
    base_url: str | None = None,
    model: str | None = None,
    enabled: bool | None = None,
    set_active: bool = False,
    name: str | None = None,
    capability: str | None = None,
    protocol: str | None = None,
    cached_models: list[str] | None = None,
    image_size: str | None = None,
) -> dict[str, Any]:
    """Every argument left None keeps what is saved; an empty `image_size` goes back to the default."""
    if image_size and image_size not in IMAGE_SIZES:
        raise Problem(422, tr("不支持的图片尺寸：{size}（可选：{allowed}）", size=image_size, allowed=", ".join(IMAGE_SIZES)))
    raw = damaged_files.for_saving(store, _keys_file(store), lambda: _read_raw(store))
    provs = raw.setdefault("providers", {})
    existing_entry = provs.get(provider_id) if isinstance(provs.get(provider_id), dict) else {}
    spec = _resolve_spec(provider_id, existing_entry)

    # Support creating a brand-new custom channel on the fly
    if spec is None:
        clean_pid = (provider_id or "").strip() or f"ch_{uuid.uuid4().hex[:8]}"
        if not _SAFE_ID_RE.match(clean_pid):
            clean_pid = f"ch_{uuid.uuid4().hex[:8]}"
        provider_id = clean_pid
        cap_val = capability if capability in VALID_CAPABILITIES else "dialogue"
        proto_val = protocol if protocol in VALID_PROTOCOLS else ("openai_image" if cap_val == "image" else "openai")
        existing_entry = {
            "custom": True,
            "name": (name or tr("自定义接口渠道")).strip()[:48],
            "shortName": (name or tr("自定义渠道")).strip()[:24],
            "capability": cap_val,
            "protocol": proto_val,
            "baseUrl": (base_url or "https://api.openai.com/v1").strip().rstrip("/"),
            "model": (model or "").strip(),
        }
        spec = _resolve_spec(provider_id, existing_entry)
        assert spec is not None

    entry = dict(existing_entry)
    if name is not None and name.strip():
        entry["name"] = name.strip()[:48]
        entry["shortName"] = name.strip()[:24]
    if capability in VALID_CAPABILITIES:
        entry["capability"] = capability
    if protocol in VALID_PROTOCOLS:
        entry["protocol"] = protocol

    active_proto = str(entry.get("protocol") or spec["protocol"])
    requires_key = active_proto != "ollama" and bool(spec.get("requiresKey", True))

    if clear_key:
        entry.pop("protectedKey", None)
        entry.pop("apiKey", None)
        entry["enabled"] = False
        if provider_id == "meshy_api":
            legacy_providers.configure_provider(store, "meshy_api", None)
    elif api_key is not None and api_key.strip():
        clean_key = api_key.strip()
        if len(clean_key) < 4 or len(clean_key) > 512:
            raise Problem(422, tr("API Key 长度无效"))
        entry.pop("protectedKey", None)
        entry.pop("apiKey", None)
        entry.update(_protect_secret(clean_key))
        entry["enabled"] = True
        if provider_id == "meshy_api":
            legacy_providers.configure_provider(store, "meshy_api", clean_key)

    if base_url is not None:
        clean_url = base_url.strip().rstrip("/")
        if clean_url and not (clean_url.startswith("http://") or clean_url.startswith("https://")):
            raise Problem(422, tr("Base URL 必须以 http:// 或 https:// 开头"))
        entry["baseUrl"] = clean_url or spec["defaultBaseUrl"]
    elif not entry.get("baseUrl"):
        entry["baseUrl"] = spec["defaultBaseUrl"]

    if model is not None:
        entry["model"] = model.strip() or spec["defaultModel"]
    elif not entry.get("model"):
        entry["model"] = spec["defaultModel"]

    if image_size is not None:
        entry["imageSize"] = image_size

    if cached_models is not None:
        entry["cachedModels"] = [m.strip() for m in cached_models if isinstance(m, str) and m.strip()][:200]

    if enabled is not None:
        entry["enabled"] = bool(enabled)
    elif not requires_key and (base_url is not None or model is not None or set_active):
        entry["enabled"] = True

    provs[provider_id] = entry

    cap_now = str(entry.get("capability") or spec.get("capability") or "dialogue")
    if set_active and cap_now == "dialogue":
        raw["activeLlm"] = provider_id
    elif cap_now == "dialogue" and not raw.get("activeLlm"):
        has_secret = bool(_unprotect_secret(entry)) or (not requires_key and entry.get("enabled"))
        if has_secret:
            raw["activeLlm"] = provider_id
    elif clear_key and raw.get("activeLlm") == provider_id:
        raw["activeLlm"] = None

    _write_raw(store, raw)
    return list_ai_providers(store)


def delete_ai_provider(store: Store, provider_id: str) -> dict[str, Any]:
    if provider_id in _BUILTIN_BY_ID:
        raise Problem(422, tr("内置默认渠道不可删除，可使用「清除密钥」重置"))
    raw = damaged_files.for_saving(store, _keys_file(store), lambda: _read_raw(store))
    raw.get("providers", {}).pop(provider_id, None)
    if raw.get("activeLlm") == provider_id:
        raw["activeLlm"] = None
    _write_raw(store, raw)
    from .flow_media.config import forget_image_source
    forget_image_source(store, provider_id)
    return list_ai_providers(store)


def get_active_llm_config(store: Store | None, provider_id: str | None = None) -> dict[str, Any] | None:
    listing = list_ai_providers(store)
    chosen_id = provider_id or listing.get("activeLlm")
    candidates = [p for p in listing["providers"] if p["capability"] == "dialogue"]
    chosen = next((p for p in candidates if p["id"] == chosen_id and p["configured"]), None)
    if chosen is None:
        chosen = next((p for p in candidates if p["configured"]), None)
    return _dialogue_config(store, chosen) if chosen else None


def get_reviewer_config(store: Store | None) -> dict[str, Any] | None:
    """Who looks at pictures for a review: the vision channel that is set up, or the active dialogue model without one."""
    chosen = next((p for p in list_ai_providers(store)["providers"]
                   if p["capability"] == "multimodal" and p["configured"] and p["enabled"]), None)
    return _dialogue_config(store, chosen) if chosen else get_active_llm_config(store)


def _dialogue_config(store: Store | None, chosen: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": chosen["id"],
        "name": chosen["shortName"],
        "protocol": chosen["protocol"],
        "baseUrl": chosen["baseUrl"],
        "model": chosen["model"],
        "apiKey": get_decrypted_key(store, chosen["id"]),
    }


def _http_get_json(url: str, headers: dict[str, str], timeout: float = 15.0) -> tuple[int, Any, str]:
    if httpx is not None:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url, headers=headers)
            try:
                body = resp.json()
            except ValueError:
                body = None
            return resp.status_code, body, resp.text[:400]
    req = url_request.Request(url, headers=headers, method="GET")
    try:
        with url_request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(text)
            except ValueError:
                body = None
            return resp.status, body, text[:400]
    except url_error.HTTPError as exc:
        text = exc.read(400).decode("utf-8", errors="replace")
        return exc.code, None, text


def _extract_models_from_payload(protocol: str, payload: Any) -> list[str]:
    models: list[str] = []
    if protocol in ("openai", "ollama"):
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            for item in payload["data"]:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    models.append(item["id"].strip())
        elif isinstance(payload, dict) and isinstance(payload.get("models"), list):
            for item in payload["models"]:
                if isinstance(item, dict):
                    mid = item.get("name") or item.get("model") or item.get("id")
                    if isinstance(mid, str):
                        models.append(mid.strip())
                elif isinstance(item, str):
                    models.append(item.strip())
        elif isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    models.append(item["id"].strip())
                elif isinstance(item, str):
                    models.append(item.strip())
    elif protocol == "anthropic":
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            for item in payload["data"]:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    models.append(item["id"].strip())
    elif protocol == "gemini":
        if isinstance(payload, dict) and isinstance(payload.get("models"), list):
            for item in payload["models"]:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    mname = item["name"].strip()
                    if mname.startswith("models/"):
                        mname = mname[len("models/"):]
                    methods = item.get("supportedGenerationMethods") or []
                    if not methods or "generateContent" in methods:
                        models.append(mname)
    # Deduplicate preserving clean alphabetical order
    unique = sorted({m for m in models if m})
    return unique[:300]


def fetch_provider_models(
    store: Store,
    provider_id: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    protocol: str | None = None,
) -> dict[str, Any]:
    """One-click live model discovery across OpenAI-compatible, Anthropic, Gemini, and Ollama endpoints."""
    listing = list_ai_providers(store)
    entry = next((p for p in listing["providers"] if p["id"] == provider_id), None) if provider_id else None
    proto = str(protocol or (entry["protocol"] if entry else "openai"))
    url_base = str(base_url or (entry["baseUrl"] if entry else "")).strip().rstrip("/")
    key = (api_key or "").strip() or (get_decrypted_key(store, provider_id) if provider_id else None)

    if proto in ("tripo", "meshy"):
        presets = (
            [DEFAULT_MODELS["tripo"], "v3.0-20250812"]  # v1.x / v2.x were retired on 2026-12-01
            if proto == "tripo"
            else [DEFAULT_MODELS["meshy"], "meshy-7.5", "meshy-7.1", "meshy-6-lite"]  # meshy-5 and older are retired
        )
        return {
            "ok": True,
            "providerId": provider_id,
            "models": presets,
            "count": len(presets),
            "latencyMs": 1,
            "message": tr("已加载 {n} 个官方 3D 建模引擎版本", n=len(presets)),
        }

    if not url_base:
        raise Problem(422, tr("请先填写接口地址（Base URL）"))
    if proto != "ollama" and not key:
        raise Problem(422, tr("请先填写 API Key 再一键获取模型列表"))

    t0 = time.monotonic()
    try:
        if proto in ("openai", "openai_image"):
            probe_url = url_base if url_base.endswith("/models") else f"{url_base}/models"
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            status, payload, snippet = _http_get_json(probe_url, headers)
        elif proto == "ollama":
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            # Try OpenAI-compatible /v1/models first, then native Ollama /api/tags
            probe_url = f"{url_base}/models" if url_base.endswith("/v1") else f"{url_base}/v1/models"
            status, payload, snippet = _http_get_json(probe_url, headers)
            models = _extract_models_from_payload("ollama", payload) if 200 <= status < 300 else []
            if not models:
                native_root = url_base[:-3] if url_base.endswith("/v1") else url_base
                status, payload, snippet = _http_get_json(f"{native_root}/api/tags", headers)
        elif proto == "anthropic":
            headers = {"x-api-key": key or "", "anthropic-version": "2023-06-01"}
            probe_url = f"{url_base}/v1/models" if not url_base.endswith("/v1") else f"{url_base}/models"
            status, payload, snippet = _http_get_json(probe_url, headers)
        elif proto in ("gemini", "gemini_image"):
            status, payload, snippet = _http_get_json(f"{url_base}/v1beta/models", {"x-goog-api-key": key or ""})
        elif proto == "mcp_image":
            tools = _mcp_image_list_tools(url_base, key)
            latency_ms = int((time.monotonic() - t0) * 1000)
            cache_warning: str | None = None
            if provider_id and entry is not None and tools:
                try:
                    configure_ai_provider(store, provider_id, cached_models=tools)
                except Exception as exc:
                    cache_warning = tr("模型列表缓存保存失败：{exc}", exc=exc)
            return {
                "ok": True,
                "providerId": provider_id,
                "models": tools,
                "count": len(tools),
                "latencyMs": latency_ms,
                **({"warnings": [cache_warning]} if cache_warning else {}),
                "message": tr("成功拉取 {n} 个可用模型（耗时 {latency_ms} ms）", n=len(tools), latency_ms=latency_ms)
                if tools
                else tr("接口连通（{latency_ms} ms），但未返回标准模型列表，请手动填写模型名", latency_ms=latency_ms),
            }
        else:
            raise Problem(422, tr("暂不支持协议 {proto} 拉取模型列表", proto=proto))
    except Problem:
        raise
    except Exception as exc:
        return {
            "ok": False,
            "providerId": provider_id,
            "models": [],
            "count": 0,
            "latencyMs": int((time.monotonic() - t0) * 1000),
            "message": tr("无法连接接口：{exc}", exc=exc),
        }

    latency_ms = int((time.monotonic() - t0) * 1000)
    if not (200 <= status < 300):
        return {
            "ok": False,
            "providerId": provider_id,
            "models": [],
            "count": 0,
            "latencyMs": latency_ms,
            "message": tr("拉取失败（HTTP {status}）：{detail}", status=status, detail=snippet[:160]),
        }

    extract_proto = "openai" if proto == "openai_image" else ("gemini" if proto == "gemini_image" else proto)
    models = _extract_models_from_payload(extract_proto, payload)
    cache_warning: str | None = None
    if provider_id and entry is not None and models:
        try:
            configure_ai_provider(store, provider_id, cached_models=models)
        except Exception as exc:
            cache_warning = tr("模型列表缓存保存失败：{exc}", exc=exc)

    return {
        "ok": True,
        "providerId": provider_id,
        "models": models,
        "count": len(models),
        "latencyMs": latency_ms,
        **({"warnings": [cache_warning]} if cache_warning else {}),
        "message": tr("成功拉取 {n} 个可用模型（耗时 {latency_ms} ms）", n=len(models), latency_ms=latency_ms)
        if models
        else tr("接口连通（{latency_ms} ms），但未返回标准模型列表，请手动填写模型名", latency_ms=latency_ms),
    }


def test_ai_provider(
    store: Store,
    provider_id: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    protocol: str | None = None,
) -> dict[str, Any]:
    listing = list_ai_providers(store)
    entry = next((p for p in listing["providers"] if p["id"] == provider_id), None)
    if not entry:
        raise Problem(404, tr("未找到该渠道配置"))
    proto = str(protocol or entry["protocol"])
    url_base = str(base_url or entry["baseUrl"]).strip().rstrip("/")
    key = (api_key or "").strip() or get_decrypted_key(store, provider_id)

    if proto in ("openai", "ollama", "anthropic", "gemini", "openai_image", "gemini_image", "mcp_image"):
        return fetch_provider_models(store, provider_id, api_key=key, base_url=url_base, protocol=proto)

    if not key:
        return {"ok": False, "providerId": provider_id, "message": tr("尚未填写 API Key")}
    t0 = time.monotonic()
    try:
        if proto == "tripo":
            from .tripo_client import _normalize_base_url

            status, _, snippet = _http_get_json(f"{_normalize_base_url(url_base)}/account/balance", {"Authorization": f"Bearer {key}"})
        elif proto == "meshy":
            status, _, snippet = _http_get_json(f"{url_base}/text-to-3d?page_size=1", {"Authorization": f"Bearer {key}"})
        else:
            return {"ok": False, "providerId": provider_id, "message": tr("不支持的协议：{proto}", proto=proto)}
        ms = int((time.monotonic() - t0) * 1000)
        if 200 <= status < 300:
            return {"ok": True, "providerId": provider_id, "latencyMs": ms, "message": tr("连接成功（{ms} ms）", ms=ms)}
        return {"ok": False, "providerId": provider_id, "latencyMs": ms, "message": tr("返回 HTTP {status}：{detail}", status=status, detail=snippet[:140])}
    except Exception as exc:
        return {"ok": False, "providerId": provider_id, "message": tr("网络无法连通：{exc}", exc=exc)}


# ---------------------------------------------------------------------------
# Image Generation (BYOK openai_image / gemini_image + Hosted Gateway Routing)
# ---------------------------------------------------------------------------

def _http_post_json(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 90.0,
) -> tuple[int, Any, str]:
    req_headers = {"Content-Type": "application/json", **headers}
    if httpx is not None:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.post(url, json=body, headers=req_headers)
            try:
                parsed = resp.json()
            except ValueError:
                parsed = None
            return resp.status_code, parsed, resp.text[:500]
    raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = url_request.Request(url, data=raw_bytes, headers=req_headers, method="POST")
    try:
        with url_request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            return resp.status, parsed, text[:500]
    except url_error.HTTPError as exc:
        text = exc.read(500).decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        return exc.code, parsed, text


def get_active_image_config(store: Store | None, provider_id: str | None = None) -> dict[str, Any] | None:
    if provider_id in (None, "google_flow"):
        from .flow_media.config import preferences
        flow = preferences(store)
        if flow.images:
            return {"id":"google_flow","name":"Google Flow","protocol":"google_flow","model":flow.imageModel,
                    "baseUrl":"https://flow.google.com/","apiKey":""}
        if provider_id == "google_flow" or flow.imageSource == "agent":
            return None
        if flow.imageSource not in ("auto", "configured"):
            provider_id = flow.imageSource
    listing = list_ai_providers(store)
    candidates = [p for p in listing["providers"] if p["capability"] == "image" and p["configured"] and p["enabled"]]
    if not candidates:
        candidates = [p for p in listing["providers"] if p["capability"] == "image" and p["configured"]]
    if provider_id:
        chosen = next((p for p in listing["providers"] if p["id"] == provider_id
                       and p["capability"] == "image" and p["configured"]), None)
        if chosen is None:
            raise Problem(422, tr("不支持的贴图渠道"), code="MEDIA_SOURCE")
    else:
        chosen = candidates[0] if candidates else None
    if chosen is None:
        return None
    return {
        "id": chosen["id"],
        "name": chosen["shortName"],
        "protocol": chosen["protocol"],
        "baseUrl": chosen["baseUrl"],
        "model": chosen["model"],
        "imageSize": chosen["imageSize"],
        "apiKey": get_decrypted_key(store, chosen["id"]),
    }


def is_image_generation_configured(store: Store | None) -> bool:
    """True when a user-configured image API key or image MCP extension is ready."""
    return get_active_image_config(store) is not None


def get_image_generation_info(store: Store | None) -> dict[str, Any]:
    byok_cfg = get_active_image_config(store)
    if byok_cfg and byok_cfg.get("protocol")=="google_flow":
        return {"configured":True,"source":"google_flow","byokConfigured":False,"providerName":"Google Flow"}
    active_source = "byok" if byok_cfg is not None else "none"
    return {
        "configured": byok_cfg is not None,
        "source": active_source,
        "byokConfigured": byok_cfg is not None,
        "providerName": byok_cfg["name"] if byok_cfg else "",
    }


def _run_coro_sync(coro):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _parse_mcp_stdio(endpoint: str) -> tuple[str, list[str]]:
    import shlex

    raw = endpoint[len("stdio:") :].strip()
    parts = shlex.split(raw, posix=(os.name != "nt"))
    if not parts:
        raise Problem(422, tr("生图 MCP stdio 命令不能为空"))
    return parts[0], parts[1:]


async def _mcp_image_session_call(
    endpoint: str,
    api_key: str,
    action: str,
    *,
    tool_name: str = "",
    prompt: str = "",
    size: str = "",
    reference_b64s: list[str] | None = None,
):
    import tempfile
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamable_http_client

    ep = str(endpoint or "").strip()
    if not ep:
        raise Problem(422, tr("生图 MCP 扩展缺少服务地址或 stdio 命令"))

    async def _interact(session: ClientSession):
        await session.initialize()
        listed = await session.list_tools()
        tools = list(getattr(listed, "tools", []) or [])
        names = [str(getattr(tool, "name", "") or "") for tool in tools if getattr(tool, "name", None)]
        if action == "list":
            return names
        chosen = None
        if tool_name:
            chosen = next((tool for tool in tools if getattr(tool, "name", "") == tool_name), None)
        if chosen is None and tools:
            chosen = next(
                (tool for tool in tools if any(k in str(getattr(tool, "name", "")).lower() for k in ("image", "draw", "gen", "edit", "render"))),
                tools[0],
            )
        if chosen is None:
            raise Problem(502, tr("生图 MCP 服务未暴露任何可用工具"))
        selected_name = str(chosen.name)
        schema = getattr(chosen, "inputSchema", None) or {}
        props = schema.get("properties") if isinstance(schema, dict) else {}
        if not isinstance(props, dict):
            props = {}
        with tempfile.TemporaryDirectory(prefix="as_mcp_img_") as tmp:
            ref_paths: list[str] = []
            for idx, b64_item in enumerate(reference_b64s or ()):
                p = Path(tmp) / f"ref_{idx}.png"
                p.write_bytes(base64.b64decode(b64_item))
                ref_paths.append(str(p))

            call_args: dict[str, Any] = {}
            for key_name in ("prompt", "text", "description", "instruction"):
                if key_name in props:
                    call_args[key_name] = prompt
                    break
            else:
                call_args["prompt"] = prompt

            if "size" in props:
                call_args["size"] = size
            elif "width" in props and "height" in props and "x" in size:
                try:
                    w_s, h_s = size.lower().split("x", 1)
                    call_args["width"], call_args["height"] = int(w_s), int(h_s)
                except ValueError as exc:
                    raise Problem(422, tr("无效的图像尺寸格式：{size}（需为 宽x高，例如 1024x1024）", size=size)) from exc

            if ref_paths:
                if "reference_images" in props:
                    call_args["reference_images"] = ref_paths
                elif "image_paths" in props:
                    call_args["image_paths"] = ref_paths
                elif "reference_image" in props:
                    call_args["reference_image"] = ref_paths[0]
                elif "image_path" in props:
                    call_args["image_path"] = ref_paths[0]
                elif "input_image" in props:
                    call_args["input_image"] = ref_paths[0]
                elif "referenceImages" in props:
                    call_args["referenceImages"] = list(reference_b64s or ())
                elif "images" in props:
                    call_args["images"] = ref_paths
                elif "image" in props:
                    call_args["image"] = ref_paths[0]

            reply = await session.call_tool(selected_name, call_args)
            return selected_name, _extract_mcp_image(reply)

    if ep.lower().startswith("stdio:"):
        cmd, args = _parse_mcp_stdio(ep)
        params = StdioServerParameters(command=cmd, args=args, env={**os.environ, "PYTHONUTF8": "1"})
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                return await _interact(session)

    if not re.match(r"^https?://", ep, re.I):
        raise Problem(422, tr("生图 MCP 地址须以 http://、https:// 或 stdio: 开头"))
    if httpx is None:
        raise Problem(500, tr("缺少 httpx，无法连接 HTTP MCP 服务"))
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(180.0, connect=20.0)) as client:
        async with streamable_http_client(ep, http_client=client) as (reader, writer, _get_sid):
            async with ClientSession(reader, writer) as session:
                return await _interact(session)


def _extract_mcp_image(reply) -> dict[str, str]:
    """The picture as `imageBase64`, or the `address` it lies at."""
    if getattr(reply, "isError", False):
        msg = ""
        for blk in getattr(reply, "content", None) or ():
            if getattr(blk, "type", None) == "text":
                msg += str(getattr(blk, "text", ""))
        raise Problem(502, tr("生图 MCP 工具返回错误：{detail}", detail=msg[:200] or "unknown"), code="IMAGE_REFUSED")

    def _inline(b64: str) -> dict[str, str]:
        return {"imageBase64": f"data:image/png;base64,{b64}"}

    def _from_dict(obj: dict[str, Any]) -> dict[str, str] | None:
        for k in ("imageBase64", "image_base64", "b64_json", "image"):
            val = obj.get(k)
            if isinstance(val, str) and val.strip():
                s = val.strip()
                return _inline(s.split(",", 1)[1] if ("," in s and s.lower().startswith("data:")) else s)
        for k in ("path", "image_path", "file_path", "output_path", "imagePath", "filePath"):
            val = obj.get(k)
            if isinstance(val, str) and val.strip():
                p = Path(val.strip())
                if p.is_file():
                    return _inline(base64.b64encode(p.read_bytes()).decode("ascii"))
        url = obj.get("url")
        if isinstance(url, str) and re.match(r"^https?://", url.strip(), re.I):
            return {"address": url.strip()}
        for nested in ("data", "result"):
            sub = obj.get(nested)
            if isinstance(sub, dict):
                found = _from_dict(sub)
                if found:
                    return found
        return None

    structured = getattr(reply, "structuredContent", None)
    if isinstance(structured, dict):
        found = _from_dict(structured)
        if found:
            return found

    for blk in getattr(reply, "content", None) or ():
        btype = getattr(blk, "type", None)
        if btype == "image" and getattr(blk, "data", None):
            return _inline(str(blk.data).strip())
        if btype == "text" and getattr(blk, "text", None):
            txt = str(blk.text).strip()
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    found = _from_dict(parsed)
                    if found:
                        return found
            except ValueError:
                p = Path(txt)
                if p.is_file():
                    return _inline(base64.b64encode(p.read_bytes()).decode("ascii"))
    raise Problem(502, tr("生图 MCP 响应中未找到有效图片数据"))


def _mcp_image_list_tools(endpoint: str, api_key: str = "") -> list[str]:
    return list(_run_coro_sync(_mcp_image_session_call(endpoint, api_key, "list")))


def _call_mcp_image_direct(
    endpoint: str,
    api_key: str,
    tool_name: str,
    prompt: str,
    *,
    size: str,
    reference_b64s: list[str] | None = None,
) -> dict[str, Any]:
    selected_name, drawn = _run_coro_sync(
        _mcp_image_session_call(
            endpoint,
            api_key,
            "call",
            tool_name=tool_name,
            prompt=prompt,
            size=size,
            reference_b64s=reference_b64s,
        )
    )
    return {
        **drawn,
        "model": f"mcp:{selected_name}",
        "protocol": "mcp_image",
    }


def is_openai(base_url: str) -> bool:
    """OpenAI's own service, not one that only speaks its protocol."""
    host = urlsplit(base_url).hostname or ""
    return host == "api.openai.com" or host.endswith(".api.openai.com")


def user_content(protocol: str, text: str, pictures: Sequence[tuple[str, bytes]] = ()) -> Any:
    """What a user message holds in this protocol: the text, and pictures given as (media type, bytes)."""
    encoded = [(kind, base64.b64encode(data).decode("ascii")) for kind, data in pictures]
    if protocol == "anthropic":
        return [*({"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}} for kind, data in encoded),
                {"type": "text", "text": text}]
    if protocol == "responses":
        return [{"type": "input_text", "text": text},
                *({"type": "input_image", "image_url": f"data:{kind};base64,{data}"} for kind, data in encoded)]
    if protocol == "gemini":
        return [{"text": text}, *({"inline_data": {"mime_type": kind, "data": data}} for kind, data in encoded)]
    if not encoded:
        return text
    return [{"type": "text", "text": text},
            *({"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}} for kind, data in encoded)]


# One picture. OpenAI names up to two minutes for a complex one, and one that is given up on may still be billed.
IMAGE_TIMEOUT = 300.0


def _refused(status: int, text: str) -> Problem:
    """No login, no credit and a rate limit have nothing to do with the size asked for; the other answers may."""
    return Problem(502 if status >= 500 else status, text, code="IMAGE_REFUSED" if status in (400, 422) or status >= 500 else None)


FETCH_PAUSES = (2.0, 6.0)  # before the second and the third try


def fetch_picture(address: str) -> bytes:
    """The picture a provider made and answered with an address. `PICTURE_LOST`: the address is refused for good.
    `PICTURE_WAITING`: the picture may still be there, so it can be fetched later."""
    if not re.match(r"^https?://", address, re.I):
        raise Problem(502, address[:80], code="PICTURE_LOST")
    for pause in (*FETCH_PAUSES, None):
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                answer = client.get(address)
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
        else:
            if 200 <= answer.status_code < 300:
                return answer.content
            reason = f"HTTP {answer.status_code}"
            if answer.status_code in (403, 404, 410):
                raise Problem(502, reason, code="PICTURE_LOST")
        if pause is not None:
            time.sleep(pause)
    raise Problem(502, reason[:200], code="PICTURE_WAITING")


def generate_image_direct(
    *,
    protocol: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    size: str,
    reference_images: list[str] | None = None,
) -> dict[str, Any]:
    """Execute a direct image-generation (or reference-conditioned edit) call via `openai_image`, `gemini_image`, or `mcp_image`.

    The picture is asked for at `size` once. A provider that does not draw it answers with its own error, code
    IMAGE_REFUSED when the size may be the reason. One that answers with the `address` of the picture is told apart from
    one that answers with the picture: it is made and may be billed, and `fetch_picture` gets it."""
    proto = str(protocol or "openai_image").strip().lower()
    url_base = str(base_url or "").strip().rstrip("/")
    key = str(api_key or "").strip()
    mdl = str(model or "").strip()
    if not url_base or (proto != "mcp_image" and not key):
        raise Problem(422, tr("生图渠道缺少接口地址或 API Key"))
    if not mdl and proto != "mcp_image":
        raise Problem(422, tr("这个生图渠道没有填模型。请在「设置 → AI 模型与密钥」里给它填上模型，再重试。"))

    ref_b64s: list[str] = []
    for raw_ref in reference_images or ():
        s = str(raw_ref or "").strip()
        if not s:
            continue
        if "," in s and s.lower().startswith("data:"):
            s = s.split(",", 1)[1].strip()
        ref_b64s.append(s)

    if proto == "mcp_image":
        return _call_mcp_image_direct(
            url_base,
            key,
            mdl,
            prompt,
            size=size,
            reference_b64s=ref_b64s,
        )

    if proto in ("openai_image", "openai"):
        if ref_b64s:
            if httpx is None:
                raise Problem(500, tr("缺少 httpx，无法执行参考图生图请求"))
            ep = url_base if url_base.endswith("/images/edits") else f"{url_base}/images/edits"
            files: list[tuple[str, tuple[str, bytes, str]]] = []
            field_name = "image" if len(ref_b64s) == 1 else "image[]"
            for idx, b64_item in enumerate(ref_b64s):
                files.append((field_name, (f"ref_{idx}.png", base64.b64decode(b64_item), "image/png")))
            with httpx.Client(timeout=IMAGE_TIMEOUT, follow_redirects=True) as client:
                resp = client.post(
                    ep,
                    headers={"Authorization": f"Bearer {key}"},
                    data={"model": mdl, "prompt": prompt, "size": size, "n": "1"},
                    files=files,
                )
            status = resp.status_code
            snippet = resp.text[:300]
            try:
                parsed = resp.json()
            except Exception:
                parsed = None
        else:
            ep = url_base if url_base.endswith("/images/generations") else f"{url_base}/images/generations"
            # No `response_format`: OpenAI's current models refuse it. An answer with an address is read below.
            status, parsed, snippet = _http_post_json(
                ep,
                {"model": mdl, "prompt": prompt, "n": 1, "size": size},
                headers={"Authorization": f"Bearer {key}"},
                timeout=IMAGE_TIMEOUT,
            )
        if not (200 <= status < 300):
            raise _refused(status, tr("OpenAI 生图接口失败（HTTP {status}）：{detail}", status=status, detail=snippet[:180]))
        data_arr = parsed.get("data") if isinstance(parsed, dict) else None
        if not isinstance(data_arr, list) or not data_arr:
            raise Problem(502, tr("OpenAI 生图接口未返回图像数据"))
        item = data_arr[0] if isinstance(data_arr[0], dict) else {}
        b64 = item.get("b64_json")
        if not b64 and item.get("url"):
            return {"address": str(item["url"]), "model": mdl, "protocol": "openai_image"}
        if not b64:
            raise Problem(502, tr("OpenAI 生图响应缺少 b64_json 或 url"))
        return {"imageBase64": f"data:image/png;base64,{b64}", "model": mdl, "protocol": "openai_image"}

    if proto in ("gemini_image", "gemini"):
        ep = f"{url_base}/v1beta/models/{mdl}:generateContent"
        parts_req: list[dict[str, Any]] = [
            {"inlineData": {"mimeType": "image/png", "data": b64_item}}
            for b64_item in ref_b64s
        ]
        parts_req.append({"text": prompt})
        gen_cfg: dict[str, Any] = {"responseModalities": ["IMAGE", "TEXT"]}
        img_tier = None
        if isinstance(size, str) and size.strip():
            parts_sz = size.strip().lower().split("x", 1)
            try:
                if len(parts_sz) != 2:
                    raise ValueError("missing x")
                w_dim, h_dim = int(parts_sz[0]), int(parts_sz[1])
                if w_dim <= 0 or h_dim <= 0:
                    raise ValueError("non-positive")
                max_dim = max(w_dim, h_dim)
                if max_dim >= 4096:
                    img_tier = "4K"
                elif max_dim >= 2048:
                    img_tier = "2K"
            except ValueError as exc:
                raise Problem(422, tr("无效的图像尺寸格式：{size}（需为 宽x高，例如 1024x1024）", size=size)) from exc
        if img_tier:
            gen_cfg["imageConfig"] = {"imageSize": img_tier}
        req_body = {"contents": [{"parts": parts_req}], "generationConfig": gen_cfg}
        status, parsed, snippet = _http_post_json(ep, req_body, headers={"x-goog-api-key": key}, timeout=IMAGE_TIMEOUT)
        if not (200 <= status < 300):
            raise _refused(status, tr("Gemini 生图接口失败（HTTP {status}）：{detail}", status=status, detail=snippet[:180]))
        b64 = None
        mime = "image/png"
        if isinstance(parsed, dict):
            for cand in parsed.get("candidates") or []:
                parts = ((cand.get("content") or {}).get("parts") or []) if isinstance(cand, dict) else []
                for pt in parts:
                    if not isinstance(pt, dict) or pt.get("thought"):
                        continue  # a sketch the model made on its way to the picture
                    inl = pt.get("inlineData") or pt.get("inline_data")
                    if isinstance(inl, dict) and inl.get("data"):
                        b64 = str(inl["data"])
                        mime = str(inl.get("mimeType") or inl.get("mime_type") or "image/png")
                        break
                if b64:
                    break
        if not b64:
            raise Problem(502, tr("Gemini 生图接口未返回图像内容"))
        return {"imageBase64": f"data:{mime};base64,{b64}", "model": mdl, "protocol": "gemini_image"}

    raise Problem(422, tr("不支持的生图协议：{proto}", proto=proto))


def generate_conditioned_image(
    store: Store,
    prompt: str,
    reference_paths: list[Path | str],
    *,
    size: str,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Server-owned reference-conditioned image generation via user-configured image API key or MCP extension."""
    import io
    from PIL import Image

    cfg = get_active_image_config(store)
    if cfg and cfg.get("protocol")=="google_flow":
        from .flow_media.provider import image
        art = image(store,prompt,size=size,task=task_id,references=reference_paths)
        return {"source":"google_flow","imageBytes":art.path.read_bytes(),"model":art.details["model"],
                "channelName":"Google Flow","media":art.details}
    if cfg is None or (cfg.get("protocol") != "mcp_image" and not cfg.get("apiKey")):
        raise Problem(
            422,
            tr("未配置生图渠道。请在「AI 渠道」→「图像与四视图生成」填写 API Key 或配置生图 MCP 扩展。"),
            code="IMAGE_GEN_NOT_CONFIGURED",
        )
    ref_b64s: list[str] = []
    for raw_p in reference_paths:
        p = Path(raw_p)
        with Image.open(p) as im:
            buf = io.BytesIO()
            im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(buf, format="PNG")
            ref_b64s.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    res = generate_image_direct(
        protocol=cfg["protocol"],
        base_url=cfg["baseUrl"],
        api_key=cfg["apiKey"],
        model=cfg["model"],
        prompt=prompt,
        size=size,
        reference_images=ref_b64s,
    )
    data_uri = str(res.get("imageBase64") or "")
    b64 = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    return {
        "source": "byok",
        **({"address": res["address"]} if res.get("address") else {"imageBytes": base64.b64decode(b64)}),
        "model": str(res.get("model") or cfg.get("model") or "image-model"),
        "channelName": str(cfg.get("name") or cfg.get("id") or "BYOK"),
    }
