"""The channels for models and pictures that the person set up: saved, chosen, tested, with their lists of models.

They are grouped by what they are for, not by vendor: `dialogue` (the assistant, planning and scenes), `image` (pictures
and four views), `multimodal` (looking at pictures, services for motion and sound). Channels can be added, changed and
deleted, each with its protocol (`VALID_PROTOCOLS`). The keys are encrypted by `local_secrets`.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from . import net
from .. import damaged_files, local_secrets
from ..i18n import tr
from ..store import Problem, Store, default_root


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
        "id": "multimodal",
        "label": "视觉与多模态扩展",
        "desc": "视觉审图、外部动作生成或音频合成扩展接口",
    },
)

VALID_CAPABILITIES = ("dialogue", "image", "multimodal")
VALID_PROTOCOLS = ("openai", "anthropic", "gemini", "ollama", "openai_image", "gemini_image", "mcp_image")
# What the person may set an image channel to draw at. Unset: `pictures.SIZE`.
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
        "label": "自定义生图 MCP 扩展（HTTP）",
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
        "id": "vision_reviewer",
        "name": "视觉审图与多模态分析接口",
        "shortName": "视觉多模态",
        "capability": "multimodal",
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
        "protocol": "mcp_image",
        "requiresKey": False,
        "defaultBaseUrl": "",
        "defaultModel": "generate_image",
        "envKey": "MCP_IMAGE_TOKEN",
        "placeholder": "可选 Bearer Token（本地无需密钥）",
        "hint": "接入任意文生图/图生图 MCP Server：地址填它的 HTTP URL（如 http://127.0.0.1:8188/mcp），模型栏填工具名",
        "builtin": True,
    },
)

# Legacy ID aliases so any existing saved config (`openai`, `anthropic`, `gemini`, `ollama`) migrates cleanly
_LEGACY_META: dict[str, dict[str, Any]] = {
    "openai": {
        "name": "OpenAI 官方渠道",
        "shortName": "OpenAI 渠道",
        "capability": "dialogue",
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


def _resolve_spec(provider_id: str, entry: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if provider_id in _BUILTIN_BY_ID:
        return _BUILTIN_BY_ID[provider_id]
    if provider_id in _LEGACY_META:
        return {"id": provider_id, "builtin": False, **_LEGACY_META[provider_id]}
    if isinstance(entry, dict) and entry.get("custom"):
        cap = str(entry.get("capability") or "dialogue")
        proto = str(entry.get("protocol") or "openai")
        if cap not in VALID_CAPABILITIES or proto not in VALID_PROTOCOLS:
            return None  # saved for something this version does not do: left out like any other id it does not know
        name = str(entry.get("name") or provider_id)
        return {
            "id": provider_id,
            "name": name,
            "shortName": str(entry.get("shortName") or name)[:24],
            "capability": cap,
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
    env_name = spec.get("envKey") or ""
    if env_name:
        env_val = os.getenv(env_name, "").strip()
        if env_val:
            return env_val
    return local_secrets.unprotect(entry)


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
                "protocol": protocol,
                "requiresKey": requires_key,
                "configured": configured,
                "enabled": enabled,
                "maskedKey": local_secrets.mask(key),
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
            if item["capability"] == "dialogue" and item["configured"] and item["enabled"]:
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
    if capability is not None and capability not in VALID_CAPABILITIES:
        raise Problem(422, tr("不支持的渠道类别：{capability}（可选：{allowed}）", capability=capability,
                              allowed=", ".join(VALID_CAPABILITIES)))
    if protocol is not None and protocol not in VALID_PROTOCOLS:
        raise Problem(422, tr("不支持的渠道协议：{protocol}（可选：{allowed}）", protocol=protocol,
                              allowed=", ".join(VALID_PROTOCOLS)))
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
        cap_val = capability or "dialogue"
        proto_val = protocol or ("openai_image" if cap_val == "image" else "openai")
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
    if capability:
        entry["capability"] = capability
    if protocol:
        entry["protocol"] = protocol

    active_proto = str(entry.get("protocol") or spec["protocol"])
    requires_key = active_proto not in ("ollama", "mcp_image") and bool(spec.get("requiresKey", True))

    if clear_key:
        entry.pop("protectedKey", None)
        entry.pop("apiKey", None)
        if requires_key:
            entry["enabled"] = False
    elif api_key is not None and api_key.strip():
        clean_key = api_key.strip()
        if len(clean_key) < 4 or len(clean_key) > 512:
            raise Problem(422, tr("API Key 长度无效"))
        if not (clean_key.isascii() and clean_key.isprintable()):  # it could not be sent
            raise Problem(422, tr("API Key 里有换行、中文或其他密钥里不会有的字符，请重新复制"))
        entry.pop("protectedKey", None)
        entry.pop("apiKey", None)
        entry.update(local_secrets.protect(clean_key))
        entry["enabled"] = True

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
        has_secret = bool(local_secrets.unprotect(entry)) or (not requires_key and entry.get("enabled"))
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
    from .flow.config import forget_image_source
    forget_image_source(store, provider_id)
    return list_ai_providers(store)


def get_active_llm_config(store: Store | None, provider_id: str | None = None) -> dict[str, Any] | None:
    """The dialogue channel the person chose, or the first one that is set up when none was chosen; None when there is none.
    One that was chosen and cannot be used is an error: nobody else answers in its place."""
    listing = list_ai_providers(store)
    chosen_id = provider_id or listing["activeLlm"]
    if not chosen_id:
        return None
    chosen = next((p for p in listing["providers"] if p["capability"] == "dialogue" and p["id"] == chosen_id), None)
    if chosen is None:
        raise Problem(503, tr("选用的对话渠道已经不在了，请在「AI 渠道」里重新选择"), code="CHANNEL_UNUSABLE")
    return _dialogue_config(store, chosen)


def get_reviewer_config(store: Store | None) -> dict[str, Any] | None:
    """Who looks at pictures for a review: the vision channel that is set up, or the active dialogue model without one."""
    chosen = next((p for p in list_ai_providers(store)["providers"]
                   if p["capability"] == "multimodal" and p["enabled"] and (p["configured"] or p.get("keyError"))), None)
    return _dialogue_config(store, chosen) if chosen else get_active_llm_config(store)


def _dialogue_config(store: Store | None, chosen: dict[str, Any]) -> dict[str, Any]:
    if chosen.get("keyError"):
        raise Problem(503, chosen["keyError"], code="CHANNEL_UNUSABLE")
    if chosen["requiresKey"] and not chosen["configured"]:
        raise Problem(503, tr("选用的对话渠道「{name}」没有密钥，请在「AI 渠道」里填写，或者换一个", name=chosen["shortName"]), code="CHANNEL_UNUSABLE")
    if not chosen["enabled"]:
        raise Problem(503, tr("选用的对话渠道「{name}」已停用，请在「AI 渠道」里启用它，或者换一个", name=chosen["shortName"]), code="CHANNEL_UNUSABLE")
    return {
        "id": chosen["id"],
        "name": chosen["shortName"],
        "protocol": chosen["protocol"],
        "baseUrl": chosen["baseUrl"],
        "model": chosen["model"],
        "apiKey": get_decrypted_key(store, chosen["id"]),
    }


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

    if not url_base:
        raise Problem(422, tr("请先填写接口地址（Base URL）"))
    if proto != "ollama" and not key:
        raise Problem(422, tr("请先填写 API Key 再一键获取模型列表"))

    def listed(address: str, headers: dict[str, str]) -> tuple[int, Any, str]:
        reply = net.send(None, "GET", address, key=key or "", headers=headers, timeout=15.0)
        return reply.status, reply.body, reply.said

    t0 = time.monotonic()
    try:
        if proto in ("openai", "openai_image"):
            probe_url = url_base if url_base.endswith("/models") else f"{url_base}/models"
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            status, payload, said = listed(probe_url, headers)
        elif proto == "ollama":
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            # Try OpenAI-compatible /v1/models first, then native Ollama /api/tags
            probe_url = f"{url_base}/models" if url_base.endswith("/v1") else f"{url_base}/v1/models"
            status, payload, said = listed(probe_url, headers)
            models = _extract_models_from_payload("ollama", payload) if 200 <= status < 300 else []
            if not models:
                native_root = url_base[:-3] if url_base.endswith("/v1") else url_base
                status, payload, said = listed(f"{native_root}/api/tags", headers)
        elif proto == "anthropic":
            headers = {"x-api-key": key or "", "anthropic-version": "2023-06-01"}
            probe_url = f"{url_base}/v1/models" if not url_base.endswith("/v1") else f"{url_base}/models"
            status, payload, said = listed(probe_url, headers)
        elif proto in ("gemini", "gemini_image"):
            status, payload, said = listed(f"{url_base}/v1beta/models", {"x-goog-api-key": key or ""})
        elif proto == "mcp_image":
            from .image_channels import tool_names

            tools = tool_names(url_base, key or "")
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
    except Exception as exc:
        if isinstance(exc, Problem) and exc.code != "CHANNEL_UNUSABLE":
            raise
        return {
            "ok": False,
            "providerId": provider_id,
            "models": [],
            "count": 0,
            "latencyMs": int((time.monotonic() - t0) * 1000),
            "message": str(exc) if isinstance(exc, Problem) else tr("无法连接接口：{exc}", exc=net.without_key(str(exc), key)),
        }

    latency_ms = int((time.monotonic() - t0) * 1000)
    if not (200 <= status < 300):
        return {
            "ok": False,
            "providerId": provider_id,
            "models": [],
            "count": 0,
            "latencyMs": latency_ms,
            "message": tr("拉取失败（HTTP {status}）：{detail}", status=status, detail=said[:160]),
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
    if not any(p["id"] == provider_id for p in list_ai_providers(store)["providers"]):
        raise Problem(404, tr("未找到该渠道配置"))
    return fetch_provider_models(store, provider_id, api_key=api_key, base_url=base_url, protocol=protocol)


def get_active_image_config(store: Store | None, provider_id: str | None = None) -> dict[str, Any] | None:
    if provider_id in (None, "google_flow"):
        from .flow.config import preferences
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
