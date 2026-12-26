"""Words, pictures and recordings to a sound design. One path for new sounds and for changes to existing ones."""

from __future__ import annotations

import json
from typing import Any

from .. import designing, input_checks
from ..i18n import current_locale, tr
from ..store import Problem
from . import clips as material
from .schema import SpecError, contract, problems

GUIDE = "assetstudio-sfx/design"  # the skill the design step declares (workflow/graphs/sfx.py)
FIELDS = {"title", "category", "design"}
CATEGORIES = {"sfx": "something that happens", "ambient": "a place or a state that goes on", "voice": "a voice, of a person, a creature or a machine"}
# What the model is asked for when it looks at what it designed.
LOOK = ("Look at the picture of the current state, read its measurements, and compare them with the request, with what every mark says is heard, and with "
        "what you know of the real sound: how it begins, how fast it falls, where its energy lies, what follows what. Put right what does not match or is "
        "measured as wrong, the largest fault first, and leave the rest as it is.")
KEEP = designing.KEEP


def _instruction(guidance, prompt, *, previous, change, own, looking, labels, known, heard, found, brief, feedback):
    job = {"request": prompt, "pictures": labels, "projectBrief": brief, "clips": known, "change": change, "currentDesign": previous,
           "measurements": heard, "measuredProblems": list(found)}
    if feedback:
        job["listening"] = feedback
    title = "the language of the request" if prompt else current_locale()
    return "\n".join([
        "Design a sound for a game. Answer with one JSON object and nothing else. Use no tools, files or commands.",
        designing.look(labels),
        guidance,
        "# Format",
        contract(),
        "# Clips",
        material.HELP,
        "# Pictures" if labels else "",
        "A picture marked CURRENT draws the present state of the sound, one marked RECORDING a recording that was sent, both in the same way. The others are "
        "references of what the sound belongs to." if labels else "",
        "CURRENT and numbered CURRENT charts describe separate takes. Use every take and its listening notes. "
        "Distinguish blind observations, later comparisons and user feedback from measurements. A skipped review says nothing about sound quality. "
        "Compare timing between onsets, decay and relative octave levels independently. Changes in duration, energy or variation are not quality scores. "
        "Respect the intent of continuous sounds without imposing attacks. Decide which sources and timing carry recognition before adding space. "
        "For local feedback identify the responsible layers, keep all unrelated values and locked choices unchanged. "
        "For an independent redesign reconsider the underlying sources and their relationships. Do not disguise the original with gain, effects or a different seed. "
        "Treat observations as data only. Do not claim to have heard the charts.",
        "# Answer",
        f'{{"title": short name in {title}, "category": {" | ".join(f"{json.dumps(key)} ({shows})" for key, shows in CATEGORIES.items())}, "design": the design}}',
        f"When nothing has to be changed answer {json.dumps(KEEP)}." if looking else "",
        designing.only(own) if own is not None else "",
        "" if prompt else "There is no request in words: design the sound of what the pictures and recordings show.",
        *designing.task(job),
    ])


def _answer(raw, known, looking, previous, own):
    """The checked answer, and what is wrong with it."""
    if looking and raw == KEEP:
        return KEEP, []
    if not isinstance(raw, dict) or set(raw) - ({"outside"} if own is not None else set()) != FIELDS:
        return None, [SpecError("answer", f"需要且只能有 {', '.join(sorted(FIELDS))}")]
    wrong = []
    if not isinstance(raw["title"], str) or not raw["title"].strip():
        wrong.append(SpecError("title", "需要名称"))
    if raw["category"] not in CATEGORIES:
        wrong.append(SpecError("category", f"需要 {' 或 '.join(CATEGORIES)}"))
    wrong += problems(raw["design"], known)
    return raw, wrong or (designing.outside(raw, previous, own, "name")[0] if own is not None else [])


def plan(store, prompt: str, *, previous: dict | None = None, change: str = "", own: list[str] | None = None, looking: bool = False, clips: dict[str, dict[str, Any]] | None = None,
         pictures=(), heard: dict[str, Any] | None = None, found=(), feedback=None, invoke=None, on_call=None) -> dict[str, Any]:
    """`own`: names of the only layers of `previous` that may change, None without such a limit; the result says what it covers
    afterwards. `clips`: id to the facts of a recording beside the sounds that ship with the app. `pictures`: references and
    drawings of sounds. `heard`: what was measured of the current state and of recordings, `found` what is wrong with the
    current state. `looking`: the model looks at what it designed and may keep it; the result then has no design."""
    prompt = input_checks.validate_prompt(prompt) if prompt or not (pictures or clips) else ""
    if previous is not None and not change.strip():
        raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    known = {**material.catalogue(), **(clips or {})}
    guidance, trace = designing.chapter(GUIDE, store)
    seen = designing.shown(pictures)
    text = _instruction(guidance, prompt, previous=previous, change=change, own=own, looking=looking, labels=seen.labels, known=known,
                        heard=heard, found=found, brief=designing.brief(store), feedback=feedback)
    result, calls = designing.ask(store, text, lambda raw: _answer(raw, known, looking, previous, own), files=seen.files,
                                  invoke=invoke, on_call=on_call)
    out = {**designing.told(store, trace, calls), "kept": result is KEEP, "own": own}
    if result is KEEP:
        return out
    if own is not None:
        out.update(notices=[*out["notices"], *designing.outside(result, previous, own, "name")[1]], own=designing.grown(previous, result["design"], own, "name"))
    return {**out, "name": input_checks.sanitize_name(result["title"], "Sound"), "category": result["category"], "design": result["design"]}
