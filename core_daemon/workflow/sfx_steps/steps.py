"""Steps of the workflows that design a sound: open what it starts from, design it, render its takes, let a person listen
and choose, put the chosen ones into the library.

Whatever a decision may be refused for is refused in `validate_confirm`, before it is recorded; `apply_confirm` only
turns it into state and names the next step, and `route` only reads that name.
"""

from __future__ import annotations

import hashlib
import itertools
import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from ... import designing
from ...i18n import tr
from ...sound_design import clips as library, design as planning, look, make, measure
from ...sound_design.files import RATE
from ...store import Problem
from .. import gates, media_review
from ..types import InterruptRequest, ResumeDecision

LOOK = planning.LOOK
ALONE = 1  # further looks without a person while the measurements still find something


class SoundState(TypedDict, total=False):
    # Input (completed by `prepare`)
    prompt: str
    name: str | None
    pictures: list[dict[str, Any]]    # {"path", "seconds"}: references; None for a still
    recordings: list[dict[str, str]]  # {"path", "name", "kind"}: recordings, and videos for their sound
    referencesPath: str | None
    assetId: str | None               # the sound to change
    takes: int
    seed: int
    # Progress
    design: dict[str, Any] | None
    sources: dict[str, dict[str, str]]  # clips the design may take besides those that ship with the app
    facts: dict[str, dict[str, Any]]    # what a designer has to know of them
    heard: dict[str, dict[str, Any]]    # what was measured of them
    drawn: list[dict[str, str]]         # {"label", "path"}: their pictures
    given: dict[str, Any] | None        # the sound to change, as a take
    sound: dict[str, Any]               # {"name", "category"}
    plan: dict[str, Any]
    request: str                        # what was asked for first; `change` is what is asked for now
    change: str
    looked: bool                        # the model has seen the current design
    preview: list[dict[str, Any]]       # the takes
    previous: dict[str, Any] | None     # the first take before the last change
    rounds: int
    goto: str
    kept: list[int]                     # numbers of the takes to deliver
    passed: bool
    delivered: dict[str, Any]
    notices: Annotated[list[str], operator.add]
    history: Annotated[list[dict[str, Any]], operator.add]


def _relative(path: Path) -> str:
    """Below the folder of the run tree, which the run's file route serves."""
    return path.relative_to(path.parents[3]).as_posix()


def _take(design_: dict[str, Any], clips: dict[str, Any], seed: int, number: int, folder: Path) -> tuple[dict[str, Any], Any]:
    """One take as files and measurements, and its samples."""
    sound, found = make.take(design_, clips, seed=seed, number=number)
    picture, audio = folder / f"take_{number + 1}.png", folder / f"take_{number + 1}.wav"
    picture.write_bytes(make.picture(design_, sound))
    audio.write_bytes(make.file(sound))
    return {"number": number, "seconds": round(len(sound.audio) / RATE, 2), "picturePath": str(picture), "audioPath": _relative(audio),
            "heard": make.heard(sound), "issues": [one.out() for one in found]}, sound


# ------------------------------------------------------------------------------------------------------------ open
def open_sources(state: SoundState) -> dict[str, Any]:
    """The sound to change with its design, and the recordings that came along, measured and drawn."""
    ctx: Any = gates.context()
    store, folder = ctx.store, ctx.new_dir()
    out: dict[str, Any] = {"sources": {}, "facts": {}, "heard": {}, "drawn": [], "notices": []}

    def take(name: str, source: library.Source, shows: str, called: str) -> None:
        whole = library.opened(store, source)
        samples = whole[:round(library.HEARD * RATE)]
        if len(samples) < len(whole):
            shows += f"; its picture and its measurements are those of the first {library.HEARD:g} s"
            out["notices"].append(tr("「{name}」有 {whole} 秒，都可以用；模型看到的画面和测量只到前 {n} 秒，后面要用哪一段请在要求里写明",
                                     name=called, whole=round(len(whole) / RATE), n=round(library.HEARD)))
        path = folder / f"{name}.png"
        path.write_bytes(look.picture(samples, onsets=measure.onsets(samples)))
        out["sources"][name] = source
        out["facts"][name] = {"seconds": round(len(whole) / RATE, 2), "loop": False, "shows": shows}
        out["heard"][name] = measure.facts(samples)
        out["drawn"].append({"label": f"RECORDING {name}", "path": str(path)})

    if state.get("assetId"):
        made = make.to_change(store, state["assetId"])
        for name, source in made["clips"].items():
            if "presetId" not in source:
                take(name, source, "the recording the current design is made of", name)
        entry, _ = _take(made["design"], make.checked(made["design"], made["clips"], store), made["seed"], made["take"], folder)
        out.update(design=made["design"], given=entry, seed=made["seed"], request=made["prompt"],
                   sound={"name": made["title"], "category": made["category"]})
    for i, row in enumerate(state.get("recordings") or [], 1):
        ctx.check_cancelled()
        try:
            source = library.keep(store, Path(row["path"]))
        except Problem as exc:
            if row["kind"] != "video" or exc.status != 422:
                raise
            out["notices"].append(tr("没能读出视频「{name}」里的声音，只按画面参考：{reason}", name=row["name"], reason=str(exc)))
            continue
        name = next(name for name in (f"recording{n}" for n in itertools.count(i)) if name not in out["sources"])
        take(name, source, f"the sound of the attached {row['kind']} {row['name']}", row["name"])
    for said in out["notices"]:
        ctx.log(said)
    return out


# ---------------------------------------------------------------------------------------------------------- design
def _current(state: SoundState) -> dict[str, Any] | None:
    """The take the model sees as the current state."""
    return state["preview"][0] if state.get("preview") else state.get("given")


def _pictures(state: SoundState) -> list[designing.Picture]:
    rows = [(row["label"], row["path"]) for row in state.get("drawn") or []]
    current = _current(state)
    if current:
        rows.append(("CURRENT", current["picturePath"]))
    return [*designing.references(state.get("pictures") or []), *(designing.Picture(label, Path(path).read_bytes()) for label, path in rows)]


def design(state: SoundState) -> dict[str, Any]:
    ctx: Any = gates.context()
    current, change = state.get("design"), (state.get("change") or "").strip()
    request = state.get("request") or state["prompt"]
    if not state.get("preview") and current:
        if not state.get("assetId"):  # a design that was handed over
            return {"plan": {"planner": "given"}, "looked": True}
        change = state["prompt"]
    looking, shown = change == LOOK, _current(state)

    def asked(attempt: int) -> None:
        ctx.check_cancelled()
        ctx.log(tr("方案有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt) if attempt else
                tr("模型正在对照频谱和测量检查自己的声音") if looking else tr("正在按意见修改声音") if current else tr("正在设计声音"))

    result = planning.plan(
        ctx.store, request, previous=current, change=change, looking=looking, clips=state.get("facts") or {}, pictures=_pictures(state),
        heard={**(state.get("heard") or {}), **({"CURRENT": shown["heard"]} if shown else {})},
        found=list(dict.fromkeys(issue["what"] for take in state.get("preview") or filter(None, [shown]) for issue in take["issues"])), on_call=asked)
    plan = {key: result[key] for key in ("planner", "model", "skill", "calls")}
    plan["goal"] = media_review.goal(state, change, looking)
    if result["kept"]:
        ctx.log(tr("模型看过画面，没有需要改的"))
        return {"plan": plan, "looked": True, "change": "", "notices": result["notices"]}
    ctx.log(tr("方案来自 {planner}", planner=result["model"]))
    known = state.get("sound") or {}
    return {"design": result["design"], "request": request, "sound": {"name": state.get("name") or known.get("name") or result["name"], "category": result["category"]},
            "plan": plan, "looked": looking, "change": "", "passed": False, "delivered": {}, "notices": result["notices"]}


# ---------------------------------------------------------------------------------------------------------- render
def render(state: SoundState) -> dict[str, Any]:
    """Submit every distinct rendition to a listening channel. A still-only review uses the first take's chart."""
    ctx: Any = gates.context()
    clips, folder = make.checked(state["design"], state.get("sources") or {}, ctx.store), ctx.new_dir()
    first, sound = _take(state["design"], clips, state["seed"], 0, folder)
    for issue in first["issues"]:
        ctx.log(issue["what"])
    review = media_review.prepare(ctx, media_review.AUDIO, given=state["plan"]["planner"] == "given")
    look_again = not state["looked"] and (not state.get("rounds") or _failing(first))
    if look_again and review.skipped:
        return {"preview": [first], "change": LOOK, "goto": "design", "passed": False}
    takes, sounds, notices = [first], [sound], []
    for number in range(1, state["takes"]):
        ctx.check_cancelled()
        one, sound = _take(state["design"], clips, state["seed"], number, folder)
        if one["heard"] == first["heard"] and make.file(sound) == make.file(sounds[0]):
            notices.append(tr("方案里没有会变化的地方，每一条都一样，所以只留一条"))
            ctx.log(notices[-1])
            break
        takes.append(one)
        sounds.append(sound)
    if not state["design"]["loop"]:
        first["issues"] += [one.out() for one in measure.alike(sounds)]
    for take, sound in zip(takes, sounds, strict=True):
        check = review.assess(folder / Path(take["audioPath"]).name, count=len(sound.audio), rate=RATE,
                              goal=state["plan"].get("goal", state["prompt"]),
                              references=state.get("pictures"), scope="Listen to this rendered sound.",
                              position=take["number"])
        take["mediaReview"] = check
        if check["decision"] == "revise":
            finding = tr("第 {n} 条：{note}", n=take["number"] + 1, note=check["note"])
            take["issues"].append(measure.Finding("", check["start"], finding).out())
    if look_again:
        return {"preview": takes, "change": LOOK, "goto": "design", "passed": False}
    return {"preview": takes, "goto": "", "passed": False, "notices": notices}


def _failing(take: dict[str, Any]) -> list[dict[str, Any]]:
    return [issue for issue in take["issues"] if issue["fails"]]


# --------------------------------------------------------------------------------------------------------- confirm
def confirm(state: SoundState) -> dict[str, Any]:
    return {}


def review_confirm(state: SoundState) -> InterruptRequest:
    takes, design_ = state["preview"], state["design"]
    bad = sum(bool(_failing(take)) for take in takes)
    before = state.get("previous") or state.get("given")
    summary = " · ".join([tr("{seconds} 秒", seconds=f"{design_['seconds']:g}"), tr("循环") if design_["loop"] else tr("播放一次"),
                          tr("技术检查通过") if not bad else tr("{n} 条检查没通过", n=bad)])
    unresolved = not _eligible(takes)
    return {
        "kind": "audio_review", "title": tr("试听确认"), "summary": summary, "assetId": None,
        "personOnly": unresolved and not _again(state),
        "items": [{"id": str(take["number"] + 1), "label": tr("第 {n} 条", n=take["number"] + 1), "imagePath": take["picturePath"],
                   "status": "warning" if _failing(take) else "pending",
                   "meta": {"audioPath": take["audioPath"], "durationSec": take["seconds"], "loudness": take["heard"].get("loudness"),
                            "issues": [*[issue["what"] for issue in take["issues"]], *media_review.notes(take)]}} for take in takes],
        "options": [
            {"action": "approve", "label": tr("保留选中的，入库"), "style": "primary"},
            {"action": "review", "label": tr("让模型对照画面再改一轮"), "style": "secondary"},
            {"action": "revise", "label": tr("按意见修改"), "style": "secondary", "requiresNote": True},
            {"action": "replan", "label": tr("同一方案换一组随机"), "style": "secondary"},
            {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"issues": [{**issue, "from": f"take {take['number'] + 1}"} for take in takes for issue in take["issues"]],
                 "marks": design_.get("marks") or [], "sound": state["sound"], "notes": [*(state.get("notices") or []), *media_review.notes(*takes)],
                 "before": {"audioPath": before["audioPath"], "seconds": before["seconds"]} if before else None},
    }


def _kept(state: SoundState, decision: ResumeDecision) -> list[int]:
    """The takes a decision keeps: the accepted ones, all of them when it says nothing about single takes."""
    said = decision.get("itemDecisions") or {}
    return [take["number"] for take in state["preview"] if not said or (said.get(str(take["number"] + 1)) or {}).get("accept") is True]


def validate_confirm(decision: ResumeDecision, state: SoundState) -> None:
    action = decision.get("action")
    if action == "approve":
        if set(decision.get("itemDecisions") or {}) - {str(take["number"] + 1) for take in state["preview"]}:
            raise Problem(422, tr("请从列出的结果里选一个"), code="WORKFLOW_BAD_DECISION")
        if not _kept(state, decision):
            raise Problem(422, tr("请至少选一条要保留的"), code="WORKFLOW_BAD_DECISION")
    if action not in ("revise", "review", "replan"):
        return
    if action == "revise" and not (decision.get("note") or "").strip():
        raise Problem(422, tr("请写下修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    limit = int(gates.context().policy()["maxRework"])
    if state.get("rounds", 0) >= limit:
        raise Problem(422, tr("这一步已经返工 {n} 次，达到设置的上限。可以调高返工上限，或使用当前版本", n=limit), code="WORKFLOW_REWORK_LIMIT")


def _again(state: SoundState) -> bool:
    limit = min(ALONE, int(gates.context().policy()["maxRework"]))
    return (state["plan"]["planner"] != "given" and state.get("rounds", 0) < limit
            and any(map(_failing, state["preview"])))


def _eligible(takes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    good = [take for take in takes if not _failing(take) and media_review.decision(take) not in ("revise", "unavailable")]
    if good or any(media_review.decision(take) not in (None, "skipped") for take in takes):
        return good
    # Preserve offline draft delivery, with its unresolved technical findings still listed as doubts.
    return [min(takes, key=lambda take: len(_failing(take)))]


def judge_confirm(state: SoundState) -> ResumeDecision:
    """Without a person the model gets one more look while the measurements still find something. Then the takes nothing is
    wrong with are kept, or the one with the least; what is left is kept for the person as doubts."""
    takes = state["preview"]
    if _again(state):
        return {"action": "review"}
    good = _eligible(takes)
    if not good:
        raise Problem(422, tr("本组没有同时通过技术检查和听审的声音，请试听后选择"), code="WORKFLOW_BAD_DECISION")
    return {"action": "approve", "itemDecisions": {str(take["number"] + 1): {"accept": take in good} for take in takes}}


def apply_confirm(state: SoundState, decision: ResumeDecision) -> dict[str, Any]:
    action = decision["action"]
    history = [{"node": "confirm", "decision": action}]
    if action in ("revise", "review", "replan"):
        again = {"seed": state["seed"] + 1, "goto": "render"} if action == "replan" else \
            {"change": LOOK if action == "review" else decision["note"].strip(), "goto": "design"}
        return {**again, "rounds": state.get("rounds", 0) + 1, "previous": state["preview"][0], "history": history}
    kept = _kept(state, decision)
    for issue in {issue["what"]: issue for take in state["preview"] if take["number"] in kept for issue in _failing(take)}.values():
        gates.context().doubt({"componentId": issue["part"], "what": issue["what"], "tried": state.get("rounds", 0), "nodeId": "confirm"})
    return {"kept": kept, "passed": True, "goto": "", "history": history}


# --------------------------------------------------------------------------------------------------------- deliver
def deliver(state: SoundState) -> dict[str, Any]:
    ctx = gates.context()
    # Cut off half way it is done again, and what it had saved by then is taken over.
    group = hashlib.sha256(f"{ctx.run_id}:{gates.task_id()}".encode()).hexdigest()[:16]

    def save() -> dict[str, Any]:
        records = make.save(
            ctx.store, state["design"], state.get("sources") or {}, name=state["sound"]["name"], category=state["sound"]["category"],
            prompt=state.get("request") or state["prompt"], seed=state["seed"], takes=state["kept"],
            made_by={key: state["plan"][key] for key in ("planner", "model") if state["plan"].get(key)}, group=group)
        return {"assetId": records[0]["id"], "audioIds": [record["id"] for record in records], "group": group}

    return {"delivered": ctx.kept(f"save:{gates.task_id()}", save)}


def route(state: SoundState) -> str | None:
    return state.get("goto") or None
