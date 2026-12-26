"""Words, pictures and recorded clips to a motion design. One path for new motions and for changes to existing ones."""

from __future__ import annotations

import json
from typing import Any

from .. import designing, input_checks
from ..i18n import current_locale, tr
from ..store import MOTION_CATEGORIES, Problem
from . import clips as library
from . import limit
from .rig import FPS
from .schema import SpecError, contract, problems

GUIDE = "assetstudio-motion/design"  # the skill the design step declares (workflow/graphs/motion.py)
FIELDS = {"title", "category", "design"}
# What the model is asked for when it looks at what it designed.
LOOK = ("Look at the pictures of the current state and compare them with the request and with what every beat says it shows. Put right what does not "
        "match, looks unnatural or is measured as wrong, the largest fault first, and leave the rest as it is.")
KEEP = designing.KEEP
TOOLS = ("work on files and rigs: giving a model bones or repairing its skin, putting a motion that exists on a character, cutting, mirroring, "
         "joining or packing recorded clips as they are, exporting them")


def _instruction(guidance, prompt, *, previous, change, about, mark, tools, looking, labels, known, found, brief):
    job = {"request": prompt, "about": about, "pictures": labels, "projectBrief": brief, "clips": known, "change": change, "currentDesign": previous,
           "measuredProblems": list(found)}
    title = "the language of the request" if prompt else current_locale()
    return "\n".join([
        f"Design a motion of a human body for a game. {designing.RULES}",
        designing.look(labels),
        guidance,
        "# Format",
        contract(),
        "# Clips",
        library.HELP,
        "# Pictures" if labels else "",
        "Pictures marked CURRENT are drawings of the current state: the left half from in front, the right half from its right side, one grid square is "
        "0.5 m. The left arm and leg are blue, the right ones orange, the nose is red, lines are green." if labels else "",
        "# Answer",
        f'{{"title": short name in {title}, "category": {" | ".join(json.dumps(c) for c in MOTION_CATEGORIES)}, "design": the design}}',
        f"When nothing has to be changed answer {json.dumps(KEEP)}." if looking else "",
        limit.said(mark) if mark else "",
        designing.by_tools(TOOLS) if tools else "",
        "" if prompt else "There is no request in words: design the motion that the pictures marked REFERENCE show.",
        *designing.task(job),
    ])


def _answer(raw, known, looking, mark, tools):
    """The checked answer, and what is wrong with it."""
    if looking and raw == KEEP:
        return KEEP, []
    if tools and designing.for_tools(raw):
        return raw, []
    if not isinstance(raw, dict) or set(raw) - ({"outside"} if mark else set()) != FIELDS:
        return None, [SpecError("answer", f"需要且只能有 {', '.join(sorted(FIELDS))}")]
    wrong = []
    if not isinstance(raw["title"], str) or not raw["title"].strip():
        wrong.append(SpecError("title", "需要名称"))
    if raw["category"] not in MOTION_CATEGORIES:
        wrong.append(SpecError("category", f"需要 {' 或 '.join(MOTION_CATEGORIES)}"))
    wrong += problems(raw["design"], known)
    if "outside" in raw:
        if not isinstance(raw["outside"], str) or not raw["outside"].strip():
            wrong.append(SpecError("outside", "写明还要改什么和原因，不需要时去掉这个字段"))
    elif mark and not wrong and abs(raw["design"]["seconds"] - mark["seconds"]) > 1.5 / FPS:
        wrong.append(SpecError("design.seconds", f"只改选中的部分时长度必须是 {mark['seconds']:g}；非改不可时在 outside 里写明原因"))
    return raw, wrong


def plan(store, prompt: str, *, previous: dict | None = None, change: str = "", about: str = "", mark: dict[str, Any] | None = None,
         tools: bool = False, looking: bool = False, clips: dict[str, dict[str, Any]] | None = None, pictures=(), found=(), invoke=None, on_call=None) -> dict[str, Any]:
    """`about`: what the person's words `prompt` and `change` refer to, said beside them. `mark`: all that is taken from the
    design (limit.py), unless the result says in `outside` why everything has to be. `tools`: the model may say that the request
    is no design work; the result then only has that, as `tools`. `clips`: id to the facts of a recorded
    clip beside those that ship with the app. `pictures`: references and drawings of the current state. `found`: what the
    measurements say about it. `looking`: the model looks at what it designed and may keep it; the result then has no design."""
    prompt = input_checks.validate_prompt(prompt) if prompt or not pictures else ""
    if previous is not None and not change.strip():
        raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    known = {**library.catalogue(), **(clips or {})}
    guidance, trace = designing.chapter(GUIDE, store)
    seen = designing.shown(pictures)
    text = _instruction(guidance, prompt, previous=previous, change=change, about=about, mark=mark, tools=tools, looking=looking, labels=seen.labels,
                        known=known, found=found, brief=designing.brief(store))
    result, calls = designing.ask(store, text, lambda raw: _answer(raw, known, looking, mark, tools), files=seen.files,
                                  invoke=invoke, on_call=on_call)
    out = {**designing.told(store, trace, calls), "kept": result is KEEP}
    if result is KEEP:
        return out
    if why := tools and designing.for_tools(result):
        return {**out, "tools": why}
    return {
        **out, "outside": result.get("outside"), "name": input_checks.sanitize_name(result["title"], "Motion"), "category": result["category"], "design": result["design"]}
