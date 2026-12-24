"""Listening judge: a multimodal model hears the candidates for one sound and scores them blind.

Opt-in through ASSET_STUDIO_SFX_JUDGE=model, because every generation then waits for a model call: the user's
configured dialogue model judges when its protocol is Gemini (audio sent inline). Once it is switched on, a
sound it gave no score for does not pass: the request stops with `SFX_JUDGE_FAILED`."""
from __future__ import annotations

import base64
import logging
import os
from typing import Any

from . import planner, vfx_model
from .ai import net
from .i18n import tr
from .store import Problem

logger = logging.getLogger(__name__)
MODE_ENV = "ASSET_STUDIO_SFX_JUDGE"
TIMEOUT = 240
SCORES = ("realism", "fit", "production", "usable")
PROMPT = """You are a senior game audio designer reviewing sound effects by ear.

The current directory contains {n} audio files: {names}. Each is a candidate for the same sound in a game:
"{want}". They come from different makers; you do not know which is which.

Listen to every file fully (open the audio files themselves). Do not run code to analyse them and do not judge
from file size or name: this is a listening review. If you cannot actually hear a file, say so in its `heard`
field instead of guessing.

Answer with ONE JSON object and nothing else, mapping each file name to:
{{"heard": "what you actually hear, concretely, in one or two sentences",
  "events": <how many separate sound events you hear, an integer>,
  "realism": <1-10>, "fit": <1-10, does it match the requested sound>,
  "production": <1-10, clean start and end, dynamics, tone, no artefacts>,
  "usable": <1-10, could a game ship with this file as it is>,
  "defects": ["up to three concrete problems, most serious first"]}}
5 is a passable stock sound, 8 is professional library quality, 2 is clearly synthetic or wrong. Be strict."""


def _names(n: int) -> list[str]:
    return [f"clip_{chr(97 + i)}.wav" for i in range(n)]


def valid_score(raw: Any) -> dict[str, Any] | None:
    """The judge's answer about one sound, or None when a score is missing or out of range."""
    if not isinstance(raw, dict) or not all(
        isinstance(raw.get(k), (int, float)) and not isinstance(raw[k], bool) and 1 <= raw[k] <= 10 for k in SCORES
    ):
        return None
    defects = [str(d)[:200] for d in (raw.get("defects") or []) if isinstance(d, str)][:3]
    return {**{k: raw[k] for k in SCORES}, "defects": defects, "heard": str(raw.get("heard") or "")[:300]}


def _failed(reason: str) -> Problem:
    return Problem(503, tr("试听评分没有结果：{reason}。请重试，或者关掉试听评分（环境变量 {env}）。", reason=reason, env=MODE_ENV),
                   code="SFX_JUDGE_FAILED")


def listen(judge, cands: list[dict[str, Any]], want: str) -> list[dict[str, Any]]:
    """One score per candidate, or `SFX_JUDGE_FAILED`."""
    try:
        got = judge(cands, want)
    except Exception as exc:
        logger.warning("sfx listening judge failed", exc_info=True)
        raise _failed(f"{type(exc).__name__}: {exc}") from exc
    scores = [valid_score(row) for row in got] if isinstance(got, list) else []
    if len(scores) != len(cands) or None in scores:
        raise _failed(tr("返回的评分不完整"))
    return scores


def _gemini(config: dict[str, Any]):
    def judge(cands: list[dict[str, Any]], want: str) -> list[dict[str, Any] | None]:
        names = _names(len(cands))
        parts: list[dict[str, Any]] = [{"text": PROMPT.format(n=len(names), names=", ".join(names), want=want)
                                        .replace("The current directory contains", "Attached, in order, are")}]
        for name, c in zip(names, cands):
            parts += [{"text": name}, {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(c["wav"]).decode()}}]
        url = config["baseUrl"].rstrip("/") + f"/v1beta/models/{config['model']}:generateContent"
        status, response, _ = net.post_json(url, {"contents": [{"parts": parts}]},
                                                      {"x-goog-api-key": config.get("apiKey") or ""}, timeout=TIMEOUT)
        if not 200 <= status < 300:
            raise RuntimeError(f"listening judge HTTP {status}")
        text = "".join(p.get("text", "") for p in response["candidates"][0]["content"]["parts"])
        reply = planner._strip_fences_and_parse_json(text)
        return [reply.get(name) if isinstance(reply, dict) else None for name in names]
    return judge


def available(store=None):
    """The judge, or None when it is switched off. Switched on without a model that can listen: `SFX_JUDGE_FAILED`."""
    mode = os.environ.get(MODE_ENV, "").strip().lower()
    if mode in ("", "off"):
        return None
    if mode != "model":
        raise _failed(tr("{env} 只能是 {names}，现在是「{value}」", env=MODE_ENV, names="off、model", value=mode[:40]))
    try:
        config = vfx_model.active(store)
    except Exception as exc:
        raise _failed(f"{type(exc).__name__}: {exc}") from exc
    if not config or config.get("protocol") != "gemini":
        raise _failed(tr("当前的对话模型听不了声音，需要在设置里选用 Gemini 协议的模型"))
    return _gemini(config)


def status(store=None) -> dict[str, Any]:
    out: dict[str, Any] = {"mode": os.environ.get(MODE_ENV, "").strip().lower() or "off", "available": False}
    try:
        out["available"] = available(store) is not None
    except Problem as exc:
        out["error"] = str(exc)
    return out
