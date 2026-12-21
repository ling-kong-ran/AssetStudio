"""Candidate sources for a requested sound class, and the choice between them.

Each source (the procedural recipes, sample layering from a source library, later generative models)
renders candidates; every candidate goes through the same finishing stage (brightness tilt, distance),
mastering and the technical gate. A listening judge, when one is configured, scores the candidates against
the request; without one the choice falls back to the gate and a fixed per-class source preference that
records which source listeners preferred (blind test, December 2026)."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from . import sfx_layering, sfx_master, sfx_procedural, sfx_quality
from .sfx_classes import SOUND_CLASSES, is_loop

SOURCES = ("recipe", "layered")
# Which source to prefer when nothing can listen, by "class:material" or "class". From blind listening rounds
# (December 2026, CC0 development library, four listens per clip): the procedural recipes won where the
# library only had thin or synthetic files (explosion, fire, gunshot, charge, UI click, coins, punches, stone
# steps); recorded sources won for latches, metal clashes, breaking glass and grass steps. Swings were a tie.
# Anything missing prefers the recipe, which always exists.
PREFERENCE: dict[str, tuple[str, ...]] = {
    "mechanism": ("layered", "recipe"), "impact:metal": ("layered", "recipe"), "shatter:glass": ("layered", "recipe"),
    "footstep:grass": ("layered", "recipe"), "footstep:snow": ("layered", "recipe"), "footstep:wood": ("layered", "recipe"),
    "footstep:carpet": ("layered", "recipe"),
}
# One judge call per candidate set disagreed with itself by up to 4 points on near-identical clips; it only
# overrides the preference when it hears a clear difference.
JUDGE_MARGIN = 2.0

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
    return tuple(s for s in SOURCES if s != "layered" or sfx_layering.library() is not None)


def candidates(sound_class: str, *, sources: tuple[str, ...] | None = None, **kw: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """One candidate per available source. Returns (candidates, {source: reason}) for sources that could not render."""
    if sound_class not in SOUND_CLASSES:
        raise KeyError(sound_class)
    out, skipped = [], {}
    for source in sources or available_sources():
        try:
            out.append(_render(source, sound_class, **kw))
        except sfx_layering.SourceUnavailable as exc:
            skipped[source] = exc.code
    return out, skipped


def preference(sound_class: str, material: str = "") -> tuple[str, ...]:
    return PREFERENCE.get(f"{sound_class}:{material}") or PREFERENCE.get(sound_class) or ("recipe", "layered")


def select(cands: list[dict[str, Any]], sound_class: str, description: str = "",
           judge: Judge | None = None, material: str = "") -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Best candidate and how it was chosen: gate-passing candidates first, then the source preference; a judge
    replaces the preferred candidate only when it scores another one at least JUDGE_MARGIN higher."""
    if not cands:
        return None, {"method": "none"}
    scores: list[dict[str, Any] | None] = [None] * len(cands)
    if judge is not None:
        try:
            wavs = [{"wav": sfx_master.encode_wav(c["audio"], sfx_master.MASTER_RATE, 16), "source": c["source"],
                     "soundClass": sound_class} for c in cands]
            got = judge(wavs, description)
            if isinstance(got, list) and len(got) == len(cands):
                scores = got
        except Exception:
            scores = [None] * len(cands)
    pref = preference(sound_class, material)
    order = sorted(range(len(cands)), key=lambda i: (not cands[i]["gate"]["pass"], len(cands[i]["gate"]["failures"]),
                                                     pref.index(cands[i]["source"]) if cands[i]["source"] in pref else len(pref)))
    for i, s in enumerate(scores):
        cands[i]["judge"] = s
    method = "preference"
    usable = {i: float(s["usable"]) for i, s in enumerate(scores) if s}
    if order[0] in usable:
        rival = max((i for i in usable if cands[i]["gate"]["pass"] or not cands[order[0]]["gate"]["pass"]),
                    key=lambda i: usable[i], default=order[0])
        method = "judge"
        if usable[rival] - usable[order[0]] >= JUDGE_MARGIN:
            order.remove(rival)
            order.insert(0, rival)
    return cands[order[0]], {"method": method, "order": [cands[i]["source"] for i in order], "preference": list(pref)}
