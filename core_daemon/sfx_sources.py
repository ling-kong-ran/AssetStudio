"""Candidate sources for a requested sound class, and the choice between them.

Each source (the procedural recipes, sample layering from a source library) renders candidates; every
candidate goes through the same finishing stage (brightness tilt, distance), mastering and the technical
gate. A request that names its source (`recipe` | `library`) gets that one and no other. Otherwise the
listening judge, when switched on, scores the candidates against the request, or the recipe source is used
and reported as `unjudged`."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from . import sfx_judge, sfx_layering, sfx_master, sfx_procedural, sfx_quality
from .sfx_classes import SOUND_CLASSES, is_loop

SOURCES = ("recipe", "layered")
CALLER_SOURCES = ("recipe", "library")
_SOURCE_MAP = {"recipe": "recipe", "library": "layered"}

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
                "master": report, "gate": gate}
    if source == "layered":
        take = sfx_layering.render(sound_class, **kw)
        return {"source": "layered", "recipe": "", "audio": take["audio"], "layers": take["layers"],
                "master": take["master"], "gate": take["gate"]}
    raise KeyError(source)


def available_sources() -> tuple[str, ...]:
    return tuple(s for s in SOURCES if s != "layered" or sfx_layering.library_manifest_exists())


def obstacle(source: str, sound_class: str, material: str, weight: str, *, layers: dict[str, Any] | None = None,
             distance: float = 0.0) -> str | None:
    """Why `source` cannot make this sound, found without rendering it. None when it can."""
    try:
        if source == "recipe":
            sfx_procedural.recipe_for(sound_class, material, weight)
        elif source == "layered":
            sfx_layering.check(sound_class, material, weight, layers=layers, distance=distance)
        else:
            raise KeyError(source)
    except (sfx_layering.SourceUnavailable, sfx_procedural.UnsupportedRecipeError) as exc:
        return str(exc)
    return None


def can_render(source: str, sound_class: str, material: str, weight: str) -> bool:
    return obstacle(source, sound_class, material, weight) is None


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
        except (sfx_layering.SourceUnavailable, sfx_procedural.UnsupportedRecipeError) as exc:
            skipped[source] = str(exc)
    return out, skipped


def select(cands: list[dict[str, Any]], sound_class: str, description: str = "", judge: Judge | None = None, *,
           named: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """The best candidate and how it was chosen: the technical gate decides first, then the judge's score, then the
    order of `SOURCES`. `named`: the request named its source, and `cands` holds only what that one made."""
    if judge is not None:
        heard = sfx_judge.listen(judge, [
            {"wav": sfx_master.encode_wav(c["audio"], sfx_master.MASTER_RATE, 16), "source": c["source"],
             "soundClass": sound_class} for c in cands], description)
        for c, score in zip(cands, heard):
            c["judge"] = score
    order = sorted(cands, key=lambda c: (
        not c["gate"]["pass"], len(c["gate"]["failures"]), -float(c["judge"]["usable"]) if judge is not None else 0.0,
        SOURCES.index(c["source"])))
    method, basis = ("judge", "judged") if judge is not None else ("explicit", "explicit") if named else ("recipe", "unjudged")
    return order[0], {"method": method, "basis": basis, "source": order[0]["source"], "order": [c["source"] for c in order]}
