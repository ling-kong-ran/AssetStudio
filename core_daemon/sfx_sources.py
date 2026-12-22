"""Candidate sources for a requested sound class, and the choice between them.

Each source (the procedural recipes, sample layering from a source library) renders candidates; every
candidate goes through the same finishing stage (brightness tilt, distance), mastering and the technical
gate. A listening judge, when configured, scores candidates against the request; otherwise an explicit
caller source (`recipe` | `library`) selects, or the recipe source is used and reported as `unjudged`."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from . import sfx_layering, sfx_master, sfx_procedural, sfx_quality
from .sfx_classes import SOUND_CLASSES, is_loop

SOURCES = ("recipe", "layered")
CALLER_SOURCES = ("recipe", "library")
_SOURCE_MAP = {"recipe": "recipe", "library": "layered", "layered": "layered"}

# A judge gets the candidates (each with "wav" bytes, "source", "soundClass") and the request text and returns
# one score dict per candidate ({"usable": 1-10, "fit": 1-10, "defects": [...]}) or None where it could not hear.
Judge = Callable[[list[dict[str, Any]], str], list[dict[str, Any] | None]]


def finish(audio: np.ndarray, sr: int, params: dict[str, Any] | None) -> np.ndarray:
    """Knobs that mean the same for every source, applied at the mastering rate."""
    p = sfx_layering.clamp_params(params)
    x = sfx_master.resample(sfx_quality.as_frames(audio), sr, sfx_master.MASTER_RATE)
    x = sfx_layering.tilt(x, p["brightness"] / 100 * 6)
    if p["distance"] > 1:
        x = sfx_layering._filter(x, None, 20000 * (3500 / 20000) ** (p["distance"] / 100))
    return x


def _render(source: str, sound_class: str, **kw: Any) -> dict[str, Any]:
    if source == "recipe":
        take = sfx_procedural.render(sound_class, **kw)
        x = finish(take["audio"], take["sampleRate"], kw.get("params"))
        audio, report = sfx_master.master(x, sfx_master.MASTER_RATE, sound_class,
                                          loop_len_s=take.get("loopSec") if is_loop(sound_class) else None)
        gate = sfx_quality.check(audio, sfx_master.MASTER_RATE, sound_class, measured=report["after"],
                                 loop_report=report.get("loop"))
        top = max((float(li["peaks"].max()) for li in take["layers"]), default=1.0) or 1.0
        layers = []
        for li in take["layers"]:
            chunks = np.array_split(li.pop("peaks"), 64)
            layers.append({**li, "waveform": [round(float(c.max()) / top, 3) for c in chunks]})
        return {"source": "recipe", "recipe": take["recipe"], "audio": audio, "layers": layers,
                "master": report, "gate": gate, "warnings": []}
    if source == "layered":
        take = sfx_layering.render(sound_class, **kw)
        return {"source": "layered", "recipe": "", "audio": take["audio"], "layers": take["layers"],
                "master": take["master"], "gate": take["gate"], "warnings": take["warnings"]}
    raise KeyError(source)


def available_sources() -> tuple[str, ...]:
    return tuple(s for s in SOURCES if s != "layered" or sfx_layering.library_manifest_exists())


def can_render(source: str, sound_class: str, material: str, weight: str) -> bool:
    """Whether `source` has what it takes to make this sound, without rendering it."""
    if source == "recipe":
        return (sound_class, material, weight) in sfx_procedural.CLASS_RECIPES
    if source == "layered":
        return sfx_layering.can_render(sound_class, material, weight)
    raise KeyError(source)


def normalize_source_choice(source: str | None) -> str | None:
    if source is None or str(source).strip() == "":
        return None
    key = str(source).strip().lower()
    if key not in _SOURCE_MAP:
        raise ValueError(f"unknown source {source!r}; allowed: {', '.join(CALLER_SOURCES)}")
    return _SOURCE_MAP[key]


def candidates(sound_class: str, *, sources: tuple[str, ...] | None = None, **kw: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """One candidate per available source. Returns (candidates, {source: reason}) for sources that could not render."""
    if sound_class not in SOUND_CLASSES:
        raise KeyError(sound_class)
    out, skipped = [], {}
    for source in sources or available_sources():
        try:
            out.append(_render(source, sound_class, **kw))
        except sfx_layering.SourceUnavailable as exc:
            skipped[source] = exc.detail or exc.code
        except sfx_procedural.UnsupportedRecipeError as exc:
            skipped[source] = str(exc)
    return out, skipped


def select(
    cands: list[dict[str, Any]],
    sound_class: str,
    description: str = "",
    judge: Judge | None = None,
    *,
    source: str | None = None,
    judge_error: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Best candidate and how it was chosen: gate-passing candidates first, then listening judge if
    available, else explicit caller `source` (`recipe` | `library`), else recipe marked `unjudged`."""
    preferred = normalize_source_choice(source)
    if not cands:
        out: dict[str, Any] = {"method": "none", "basis": "unjudged"}
        if judge_error:
            out["judgeError"] = judge_error
        return None, out

    scores: list[dict[str, Any] | None] = [None] * len(cands)
    err = judge_error
    if judge is not None:
        try:
            wavs = [{"wav": sfx_master.encode_wav(c["audio"], sfx_master.MASTER_RATE, 16), "source": c["source"],
                     "soundClass": sound_class} for c in cands]
            got = judge(wavs, description)
            if isinstance(got, list) and len(got) == len(cands):
                scores = got
            else:
                err = "judge returned malformed score list"
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            scores = [None] * len(cands)

    for i, s in enumerate(scores):
        cands[i]["judge"] = s

    tie_order = (preferred, "recipe", "layered") if preferred else ("recipe", "layered")

    def tie_rank(idx: int) -> int:
        src = cands[idx]["source"]
        return tie_order.index(src) if src in tie_order else len(tie_order)

    usable = {i: float(s["usable"]) for i, s in enumerate(scores) if isinstance(s, dict) and s.get("usable") is not None}
    if usable:
        order = sorted(
            range(len(cands)),
            key=lambda i: (
                not cands[i]["gate"]["pass"],
                len(cands[i]["gate"]["failures"]),
                -(usable[i] if i in usable else -1.0),
                tie_rank(i),
            ),
        )
        meta: dict[str, Any] = {"method": "judge", "basis": "judged", "order": [cands[i]["source"] for i in order]}
    elif preferred is not None:
        order = sorted(
            range(len(cands)),
            key=lambda i: (
                cands[i]["source"] != preferred,
                not cands[i]["gate"]["pass"],
                len(cands[i]["gate"]["failures"]),
                tie_rank(i),
            ),
        )
        meta = {
            "method": "explicit",
            "basis": "unjudged" if err else "explicit",
            "source": "library" if preferred == "layered" else preferred,
            "order": [cands[i]["source"] for i in order],
        }
    else:
        order = sorted(
            range(len(cands)),
            key=lambda i: (
                not cands[i]["gate"]["pass"],
                len(cands[i]["gate"]["failures"]),
                tie_rank(i),
            ),
        )
        meta = {"method": "recipe", "basis": "unjudged", "order": [cands[i]["source"] for i in order]}

    if err:
        meta["judgeError"] = err
    return cands[order[0]], meta
