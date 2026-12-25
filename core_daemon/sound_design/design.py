"""Words, pictures and recordings to a sound design. One path for new sounds and for changes to existing ones."""

from __future__ import annotations

import json
from typing import Any

from .. import designing, planner, vfx_model
from ..i18n import current_locale, tr
from ..store import Problem
from . import clips as material, make
from .schema import SpecError, contract, problems

GUIDE = "assetstudio-sfx/design"  # the skill the design step declares (workflow/graphs/sfx.py)
FIELDS = {"title", "category", "design"}
CATEGORIES = {"sfx": "something that happens", "ambient": "a place or a state that goes on", "voice": "a voice, of a person, a creature or a machine"}
# What the model is asked for when it looks at what it designed.
LOOK = ("Look at the picture of the current state, read its measurements, and compare them with the request, with what every mark says is heard, and with "
        "what you know of the real sound: how it begins, how fast it falls, where its energy lies, what follows what. Put right what does not match or is "
        "measured as wrong, the largest fault first, and leave the rest as it is.")
KEEP = {"keep": True}  # the answer when nothing has to be changed after a look


def _instruction(guidance, prompt, *, previous, change, looking, labels, known, heard, found, brief):
    job = {"request": prompt, "pictures": labels, "projectBrief": brief, "clips": known, "change": change, "currentDesign": previous,
           "measurements": heard, "measuredProblems": list(found)}
    title = "the language of the request" if prompt else current_locale()
    return "\n".join([
        "Design a sound for a game. Answer with one JSON object and nothing else. Use no tools, files or commands.",
        designing.LOOK if labels else "",
        guidance,
        "# Format",
        contract(),
        "# Clips",
        material.HELP,
        "# Pictures" if labels else "",
        "A picture marked CURRENT draws the present state of the sound, one marked RECORDING a recording that was sent, both in the same way. The others are "
        "references of what the sound belongs to." if labels else "",
        "# Answer",
        f'{{"title": short name in {title}, "category": {" | ".join(f"{json.dumps(key)} ({shows})" for key, shows in CATEGORIES.items())}, "design": the design}}',
        f"When nothing has to be changed answer {json.dumps(KEEP)}." if looking else "",
        "" if prompt else "There is no request in words: design the sound of what the pictures and recordings show.",
        *designing.task(job),
    ])


def _answer(raw, known, looking):
    """The checked answer, and what is wrong with it."""
    if looking and raw == KEEP:
        return KEEP, []
    if not isinstance(raw, dict) or set(raw) != FIELDS:
        return None, [SpecError("answer", f"需要且只能有 {', '.join(sorted(FIELDS))}")]
    wrong = []
    if not isinstance(raw["title"], str) or not raw["title"].strip():
        wrong.append(SpecError("title", "需要名称"))
    if raw["category"] not in CATEGORIES:
        wrong.append(SpecError("category", f"需要 {' 或 '.join(CATEGORIES)}"))
    return raw, [*wrong, *problems(raw["design"], known)]


def plan(store, prompt: str, *, previous: dict | None = None, change: str = "", looking: bool = False, clips: dict[str, dict[str, Any]] | None = None,
         pictures=(), heard: dict[str, Any] | None = None, found=(), invoke=None, on_call=None) -> dict[str, Any]:
    """`clips`: id to the facts of a recording beside the sounds that ship with the app. `pictures`: references and
    drawings of sounds. `heard`: what was measured of the current state and of recordings, `found` what is wrong with the
    current state. `looking`: the model looks at what it designed and may keep it; the result then has no design."""
    vfx_model.require_model()
    prompt = planner.validate_prompt(prompt) if prompt or not (pictures or clips) else ""
    if previous is not None and not change.strip():
        raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    known = {**material.catalogue(), **(clips or {})}
    guidance, trace = designing.chapter(GUIDE, store)
    text = _instruction(guidance, prompt, previous=previous, change=change, looking=looking, labels=[p.label for p in pictures], known=known,
                        heard=heard, found=found, brief=designing.brief(store))
    result, calls = designing.ask(store, text, lambda raw: _answer(raw, known, looking), study=designing.sheet(list(pictures)),
                                  invoke=invoke, on_call=on_call)
    _, cli, model = designing.channel(store)
    notices = [tr("方案退回修改了 {n} 次才符合格式", n=calls - 1)] if calls > 1 else []
    out = {"skill": trace, "notices": notices, "calls": calls, "planner": cli, "model": model, "kept": result is KEEP}
    return out if result is KEEP else {
        **out, "name": planner.sanitize_name(result["title"], "Sound", max_len=make.NAME), "category": result["category"], "design": result["design"]}
