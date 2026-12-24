"""Single-turn creative and visual calls, using the selected dialogue model without agent tools."""

import os

from . import planner
from .ai import channels, chat, net
from .i18n import tr
from .store import Problem


# Where the answer of a service says what the request used.
USED = {
    "openai": ("usage", ("total_tokens",)),
    "ollama": ("usage", ("total_tokens",)),
    "anthropic": ("usage", ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")),
    "gemini": ("usageMetadata", ("totalTokenCount",)),
}


def _spent(protocol, response):
    """Counts the request against the cap of the run it belongs to. A service that reports no numbers cannot be counted."""
    from .workflow import gates

    ctx, (place, names) = gates.current(), USED[protocol]
    used = response.get(place)
    if ctx is None or not isinstance(used, dict):
        return
    if tokens := sum(used[name] for name in names if isinstance(used.get(name), int)):
        ctx.spend("tokens", tokens)


def require_model(mode="auto"):
    if mode == "local" or not planner._should_use_agy():
        raise Problem(503, tr("文字设计需要已连接的模型，请检查 Agent 设置"), code="AI_OFFLINE")


def plan_model():
    return (
        os.getenv("ASSET_STUDIO_VFX_MODEL") or os.getenv("ASSET_STUDIO_AGY_MODEL") or ""
    ).strip() or "gemini-4-neon-low"


def design_model():
    """For the one call that decides how an effect looks: the strong model, unless the user chose one."""
    return (
        os.getenv("ASSET_STUDIO_VFX_MODEL") or os.getenv("ASSET_STUDIO_AGY_MODEL") or ""
    ).strip() or "gemini-4-neon-high"


def active(store):
    if store is None or not planner._should_use_agy():
        return None
    return channels.get_active_llm_config(store)


def request(config, instruction, *, timeout, study_png=None, store=None, max_tokens=16000, model=None):  # thinking counts too
    if not config:
        if study_png is None:
            return planner._invoke_agy_json(
                instruction, timeout=timeout, model=model or plan_model(), store=store
            )
        return planner._invoke_agy_json(
            instruction, timeout=timeout, study_png=study_png, model=model, store=store
        )

    protocol = config["protocol"]
    url = config["baseUrl"].rstrip("/")
    model = config["model"]
    key = config.get("apiKey") or ""
    pictures = [("image/png", study_png)] if study_png else []
    if pictures:
        instruction = instruction.replace(
            "Use view_file to inspect the supplied ./study.png in the current directory.",
            "Inspect the attached image.",
        )
    if protocol in ("openai", "ollama"):
        url += "/chat/completions"
        headers = {"Authorization": "Bearer " + key} if key else {}
        body = {"model": model, "messages": [{"role": "user", "content": chat.user_content(protocol, instruction, pictures)}]}
    elif protocol == "anthropic":
        url += "/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": chat.user_content(protocol, instruction, pictures)}],
        }
    elif protocol == "gemini":
        url += f"/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": key}
        body = {"contents": [{"parts": chat.user_content(protocol, instruction, pictures)}]}
    else:
        raise Problem(503, tr("当前模型不能用来做设计，请在设置里换一个"), code="CHANNEL_UNUSABLE")

    def unusable(status, said):
        if key:
            said = said.replace(key, "***")  # some providers repeat the key they refuse
        return Problem(503, tr("LLM 接口返回 HTTP {code}：{body}", code=status, body=said[:260]), code="CHANNEL_UNUSABLE")

    try:
        status, response, said = net.post_json(url, body, headers, timeout=timeout)
    except Exception as exc:
        raise Problem(503, tr("无法连接接口：{exc}", exc=str(exc) or type(exc).__name__), code="CHANNEL_UNUSABLE") from exc
    if not 200 <= status < 300:
        raise unusable(status, said)
    try:
        _spent(protocol, response)
        if protocol == "anthropic":
            answer = "".join(p.get("text", "") for p in response["content"])
        elif protocol == "gemini":
            answer = "".join(
                p.get("text", "") for p in response["candidates"][0]["content"]["parts"]
            )
        else:
            answer = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise unusable(status, said) from exc
    if not answer:
        raise unusable(status, said)
    return planner._strip_fences_and_parse_json(answer)
