"""Single-turn creative and visual calls, using the selected dialogue model without agent tools."""

import base64
import os

from . import ai_keys, planner
from .i18n import tr


def require_model(mode="auto"):
    if mode == "local" or not planner._should_use_agy():
        raise planner.PlannerUnavailableError(tr("文字设计需要已连接的模型，请检查 Agent 设置"))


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
    return ai_keys.get_active_llm_config(store)


def request(config, instruction, *, timeout, study_png=None, store=None, max_tokens=4096, model=None):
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
    pixels = base64.b64encode(study_png).decode("ascii") if study_png else None
    if pixels:
        instruction = instruction.replace(
            "Use view_file to inspect the supplied ./study.png in the current directory.",
            "Inspect the attached image.",
        )
    if protocol in ("openai", "ollama"):
        url += "/chat/completions"
        headers = {"Authorization": "Bearer " + key} if key else {}
        content = instruction
        if pixels:
            content = [
                {"type": "text", "text": instruction},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + pixels},
                },
            ]
        body = {"model": model, "messages": [{"role": "user", "content": content}]}
    elif protocol == "anthropic":
        url += "/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        content = [{"type": "text", "text": instruction}]
        if pixels:
            content.insert(
                0,
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": pixels,
                    },
                },
            )
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
    elif protocol == "gemini":
        url += f"/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": key}
        parts = [{"text": instruction}]
        if pixels:
            parts.append({"inline_data": {"mime_type": "image/png", "data": pixels}})
        body = {"contents": [{"parts": parts}]}
    else:
        raise planner.PlannerUnavailableError("当前模型不支持特效规划")
    try:
        status, response, _ = ai_keys._http_post_json(
            url, body, headers, timeout=timeout
        )
        if not 200 <= status < 300:
            raise planner.PlannerUnavailableError("模型未返回可用的特效结果")
        if protocol == "anthropic":
            answer = "".join(p.get("text", "") for p in response["content"])
        elif protocol == "gemini":
            answer = "".join(
                p.get("text", "") for p in response["candidates"][0]["content"]["parts"]
            )
        else:
            answer = response["choices"][0]["message"]["content"]
    except planner.PlannerError:
        raise
    except Exception as exc:
        # Never relay upstream URLs, headers, provider text or credentials to the UI.
        raise planner.PlannerUnavailableError("特效模型服务不可用") from exc
    return planner._strip_fences_and_parse_json(answer)
