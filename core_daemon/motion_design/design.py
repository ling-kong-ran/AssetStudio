"""Words, pictures and recorded clips to a motion design. One path for new motions and for changes to existing ones."""

from __future__ import annotations

import json
from typing import Any

from .. import designing, input_checks
from ..i18n import current_locale, tr
from ..store import MOTION_CATEGORIES, Problem
from . import clips as library
from . import limit, program, sections
from .rig import FPS
from .schema import SpecError, contract, problems

GUIDE = "assetstudio-motion/design"  # the skill the design step declares (workflow/graphs/motion.py)
FIELDS = {"title", "category", "design"}
# What the model is asked for when it looks at what it designed.
LOOK = ("The pictures show the motion as it is now. Compare them with the request, with what every beat says it shows and with `measuredProblems`, and change what does not match. "
        "Copy the rest as it is.")
KEEP = designing.KEEP
TOOLS = ("work on files and rigs: giving a model bones or repairing its skin, putting a motion that exists on a character, cutting, mirroring, "
         "joining or packing recorded clips as they are, exporting them")


def _instruction(guidance, prompt, *, previous, change, about, mark, tools, looking, labels, known, found, brief, split, jobs, section_times):
    job = {"request": prompt, "about": about, "pictures": labels, "projectBrief": brief, "clips": known, "change": change, "currentDesign": previous,
           "measuredProblems": list(found), "currentSections": jobs}
    if section_times is not None:
        job["sectionTimes"] = section_times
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
        "CURRENT shows the motion from in front on the left and from the side on the right. The grid is fixed in world space at 0.5 m. "
        "TARGET shows the delivered character after retargeting, partial edits and hand keys. In skeleton drawings only, left limbs are blue, "
        "right orange and nose red. Green guide lines in TARGET stills overlay the surface even when behind it. "
        "Timed observations are measurements, not judgements about what is intended." if labels else "",
        "# Answer",
        f'{{"title": short name in {title}, "category": {" | ".join(json.dumps(c) for c in MOTION_CATEGORIES)}, "design": the design}}',
        program.help_for("design"),
        sections.explain(bool(jobs)) if split else "",
        "Instead of design you can give changes, an object containing only changed design fields. A list replaces that whole track. "
        "null removes an existing optional field. Unmentioned fields remain identical." if previous and not jobs else "",
        f"When nothing has to be changed answer {json.dumps(KEEP)}." if looking else "",
        limit.said(mark) if mark else "",
        designing.by_tools(TOOLS) if tools else "",
        "" if prompt else "There is no request in words: design the motion that the pictures marked REFERENCE show.",
        *designing.task(job),
    ])


def _changed(before, changes):
    if not isinstance(changes, dict) or not changes:
        return None, [SpecError("changes", "写出要修改的字段")]
    changed = dict(before)
    for name, value in changes.items():
        if value is None:
            if name not in changed:
                return None, [SpecError(f"changes.{name}", "没有这个字段，不能删除")]
            del changed[name]
        else:
            changed[name] = value
    return changed, []


def _scope(raw, mark, design):
    """Replacing shared fields must respect the same selection as a new full design."""
    if "outside" in raw:
        if not isinstance(raw["outside"], str) or not raw["outside"].strip():
            return [SpecError("outside", "写明还要改什么和原因，不需要时去掉这个字段")]
    elif mark and abs(design["seconds"] - mark["seconds"]) > 1.5 / FPS:
        return [SpecError("design.seconds", f"只改选中的部分时长度必须是 {mark['seconds']:g}；非改不可时在 outside 里写明原因")]
    return []


def _answer(raw, known, looking, mark, tools, *, previous, split, prior=None):
    """The checked answer, and what is wrong with it."""
    jobs = prior["jobs"] if prior else None
    if looking and raw == KEEP:
        return KEEP, []
    if tools and designing.for_tools(raw):
        return raw, []
    scope = {"outside"} if mark else set()
    edits = raw.keys() - scope if isinstance(raw, dict) else set()
    if jobs and edits and edits <= {"retouch", "changes"}:
        if "retouch" in raw and (wrong := sections.problems(raw["retouch"], previous["seconds"], before=jobs)):
            return None, wrong
        if "changes" not in raw:
            return raw, _scope(raw, mark, prior["shared"])
        shared, wrong = _changed(prior["shared"], raw["changes"])
        if wrong or (wrong := problems(shared, known)) or (wrong := sections.problems(jobs, shared["seconds"])):
            return None, wrong
        retouch = raw.get("retouch", [])
        kept = sections.revise(prior, retouch, shared=shared)["done"]
        # Retained keys are immutable. A new shared key colliding with one must be fixed before starting any jobs.
        merged = sections.merge(shared, kept.values())
        answer = {"retouch": retouch, "shared": shared}
        if "outside" in raw:
            answer["outside"] = raw["outside"]
        return answer, problems(merged, known) or _scope(raw, mark, merged)
    if previous and not jobs and isinstance(raw, dict) and "changes" in raw and "design" not in raw:
        raw = dict(raw)
        raw["design"], wrong = _changed(previous, raw.pop("changes"))
        if wrong:
            return None, wrong
    optional = scope | ({"sections"} if split else set())
    if not isinstance(raw, dict) or set(raw) - optional != FIELDS:
        return None, [SpecError("answer", f"需要且只能有 {', '.join(sorted(FIELDS))}")]
    wrong = []
    if not isinstance(raw["title"], str) or not raw["title"].strip():
        wrong.append(SpecError("title", "需要名称"))
    if raw["category"] not in MOTION_CATEGORIES:
        wrong.append(SpecError("category", f"需要 {' 或 '.join(MOTION_CATEGORIES)}"))
    wrong += problems(raw["design"], known)
    if not wrong and "sections" in raw:
        wrong += sections.problems(raw["sections"], raw["design"]["seconds"], current=jobs)
    if not wrong:
        wrong += _scope(raw, mark, raw["design"])
    return raw, wrong


def plan(store, prompt: str, *, previous: dict | None = None, change: str = "", about: str = "", mark: dict[str, Any] | None = None,
         tools: bool = False, looking: bool = False, clips: dict[str, dict[str, Any]] | None = None, pictures=(), found=(), invoke=None, on_call=None,
         split: bool = False, prior: dict | None = None) -> dict[str, Any]:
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
    jobs = prior["jobs"] if prior else None
    text = _instruction(guidance, prompt, previous=previous, change=change, about=about, mark=mark, tools=tools, looking=looking, labels=seen.labels,
                        known=known, found=found, brief=designing.brief(store), split=split, jobs=jobs, section_times=sections.ownership(prior) if prior else None)

    def validate(raw):
        optional = ({"outside"} if mark else set()) | ({"sections"} if split else set())
        answer, wrong = program.expanded(store, raw, variable="design", before=previous, other=FIELDS - {"design"}, optional=optional)
        return (None, wrong) if wrong else _answer(answer, known, looking, mark, tools, previous=previous, split=split, prior=prior)

    result, calls = designing.ask(store, text, validate, files=seen.files, invoke=invoke, on_call=on_call)
    out = {**designing.told(store, trace, calls), "kept": result is KEEP}
    if result is KEEP:
        return out
    if why := tools and designing.for_tools(result):
        return {**out, "tools": why}
    if "retouch" in result:
        return {**out, **result}
    return {
        **out, "outside": result.get("outside"), "name": input_checks.sanitize_name(result["title"], "Motion"), "category": result["category"],
        "design": result["design"], "sections": result.get("sections")}


def section(store, job, *, pictures, on_call=None, invoke=None):
    """A fresh planning session. Only the shared motion and explicitly requested outputs enter its context."""
    guidance, trace = designing.chapter(GUIDE, store)
    seen = designing.shown(pictures)
    text = "\n".join([
        f"Design keys for one interval of the same body. {designing.RULES}", designing.look(seen.labels), guidance, contract(),
        'Answer with {"keys": {track: list of added keys}}. The only writable tracks are ' + ", ".join(sections.TRACKS) + ".",
        program.help_for("keys"),
        "Time is absolute in the shared motion. New keys must be strictly between the section boundaries. "
        "Only air keys can be added for feet. The shared keys, path, clips, contacts, jumps and other sections' keys remain. "
        "Boundaries describe the shared pose and velocity at the exact section times, including travel. Frame is the nearest sample. "
        "rotation is a world quaternion [x,y,z,w] relative to rest. degreesPerSecond is angular velocity about the world axes. "
        "All tracks are solved together. "
        "previousKeys, when present, are replaced by this answer. dependencies contains the finished keys of the requested sections.",
        *designing.task({**job, "pictures": seen.labels, "projectBrief": designing.brief(store)})])

    def validate(raw):
        answer, wrong = program.expanded(store, raw, variable="keys", before=job.get("previousKeys"), other=())
        return (None, wrong) if wrong else sections.checked(answer, job["section"], job["shared"], job["clips"], job["dependencies"])

    keys, calls = designing.ask(store, text, validate, files=seen.files, on_call=on_call, invoke=invoke)
    return {"keys": keys, "plan": designing.told(store, trace, calls)}
