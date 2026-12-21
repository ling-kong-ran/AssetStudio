"""Listening judge: a multimodal model hears the candidates for one sound and scores them blind.

Opt-in through ASSET_STUDIO_SFX_JUDGE=model, because every generation then waits for a model call: the user's
configured dialogue model judges when its protocol is Gemini (audio sent inline). Configuration or request
errors are returned to the caller so the run can continue unjudged with a note."""
from __future__ import annotations

import base64
import os
from typing import Any

from . import ai_keys, planner, vfx_model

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


def _parse(reply: Any, names: list[str]) -> list[dict[str, Any] | None]:
    out: list[dict[str, Any] | None] = []
    for name in names:
        r = reply.get(name) if isinstance(reply, dict) else None
        if not isinstance(r, dict) or not all(type(r.get(k)) is int and 1 <= r[k] <= 10 for k in SCORES):
            out.append(None)
            continue
        defects = [str(d)[:200] for d in (r.get("defects") or []) if isinstance(d, str)][:3]
        out.append({**{k: r[k] for k in SCORES}, "defects": defects, "heard": str(r.get("heard") or "")[:300]})
    return out


def _gemini(config: dict[str, Any]):
    def judge(cands: list[dict[str, Any]], want: str) -> list[dict[str, Any] | None]:
        names = _names(len(cands))
        parts: list[dict[str, Any]] = [{"text": PROMPT.format(n=len(names), names=", ".join(names), want=want)
                                        .replace("The current directory contains", "Attached, in order, are")}]
        for name, c in zip(names, cands):
            parts += [{"text": name}, {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(c["wav"]).decode()}}]
        url = config["baseUrl"].rstrip("/") + f"/v1beta/models/{config['model']}:generateContent"
        status, response, _ = ai_keys._http_post_json(url, {"contents": [{"parts": parts}]},
                                                      {"x-goog-api-key": config.get("apiKey") or ""}, timeout=TIMEOUT)
        if not 200 <= status < 300:
            raise RuntimeError(f"listening judge HTTP {status}")
        text = "".join(p.get("text", "") for p in response["candidates"][0]["content"]["parts"])
        return _parse(planner._strip_fences_and_parse_json(text), names)
    return judge


def available(store=None):
    """The configured judge, or None when not enabled/configured."""
    mode = os.environ.get("ASSET_STUDIO_SFX_JUDGE", "").strip().lower()
    if mode == "model":
        config = vfx_model.active(store)
        if config and config.get("protocol") == "gemini":
            return _gemini(config)
    return None


def resolve(store=None) -> tuple[Any | None, str | None]:
    """Return (judge_callable_or_None, error_message_or_None) without silently dropping failures."""
    try:
        return available(store), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def status(store=None) -> dict[str, Any]:
    mode = os.environ.get("ASSET_STUDIO_SFX_JUDGE", "").strip().lower()
    fn, err = resolve(store)
    out: dict[str, Any] = {"mode": mode or "off", "available": fn is not None}
    if err:
        out["error"] = err
    return out
