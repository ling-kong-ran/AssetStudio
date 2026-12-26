"""The steps in which an agent works with a workshop's own tools: look, make, check.

All workshops share them, as the way a run takes for what no designing model can do. A workshop differs only in its
`Workshop` entry below: which skills its agent gets, what counts as made, and how the result is checked. The agent's session
is the body of the `make` step, so stopping, continuing, answering and going back work as in every other step.
"""

from __future__ import annotations

import hashlib
import operator
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from .. import (
    agent_files, ai, delivery_audit, live_turns, model_limit, motion_quality, motion_tools, references, rig_linter, scenes, turn_work,
)
from ..i18n import tr
from ..motion_design import clips as motion_clips
from ..motion_design import limit as motion_limit
from ..motion_design import make as motion_make
from ..motion_design import measure as motion_measure
from ..motion_design.rig import STANDARD, write_clip
from ..sound_design import library as sounds
from ..store import Problem, inspect_glb_bytes_meta
from ..vfx import api as vfx_api
from ..vfx import design as effect_design
from . import gates, inputs, open_work, stages, workshop_instructions
from .motion_steps import steps as motion_steps
from .scene_steps import steps as scene_steps
from .types import Cancelled, InterruptRequest, NodeSpec, ResumeDecision, RunKind, State


class Finding(TypedDict):
    """One thing a check found. `code` says what kind it is, so that it can be recognised in another version."""

    code: str
    text: str


class Report(TypedDict, total=False):
    problems: list[Finding]
    # What the item had already before this run touched it.
    known: list[Finding]
    # False: the check gave no result, `problems` says why. Another try of the agent would not help.
    checked: bool
    items: list[dict[str, Any]]
    # Results that are not there any more: an agent throws attempts away.
    gone: list[str]
    # What changed besides the marked part of the item, and why nobody can tell.
    strayed: list[str]
    unseen: str


class WorkshopState(TypedDict, total=False):
    """What these steps need in the state of a workshop's graph."""

    prompt: str
    attachments: list[dict[str, Any]]
    # What the box sends along with the text, the marked item under the key Workshop.target.
    context: dict[str, Any]
    cli: str | None
    # What the open workspace had before the agent touched it.
    before: list[Finding]
    made: dict[str, Any]
    report: Report
    corrections: str
    corrected: int
    again: bool
    passed: bool
    notices: Annotated[list[str], operator.add]


def _finding(code: str, text: Any) -> Finding:
    return {"code": code, "text": str(text)}


# ---------------------------------------------------------------- what a turn made


def _present(ids: list[str], there: Callable[[str], Any]) -> list[str]:
    """Without the ones that are gone again: an agent throws attempts away."""
    found = []
    for ident in ids:
        try:
            if there(ident):
                found.append(ident)
        except Problem as exc:
            if exc.status != 404:
                raise
    return found


# Where to look for what a turn made, by the kind it is recorded as. The other kinds are in the window of the app.
KEPT: dict[str, Callable[[Any, str], Any]] = {
    "asset": lambda store, ident: store.asset(ident),
    "audio": sounds.get,
    "scene": scenes.summary,
}


def _so_far(store: Any, turn_id: str) -> list[str]:
    """What a session that goes on has already made or changed, without what was thrown away since."""
    return [f"{kind}: {ident}" for kind, ident in turn_work.all_of(store, turn_id)
            if kind != "command" and (kind not in KEPT or _present([ident], lambda ident, kind=kind: KEPT[kind](store, ident)))]


def _models(store: Any, turn_id: str, key: str) -> list[str]:
    return _present(turn_work.of(store, turn_id, "asset"), lambda ident: store.asset(ident) and inspect_glb_bytes_meta(
        store.read_asset_bytes(ident, purpose="internal"))[key])


# ---------------------------------------------------------------- the checks


def _beside_the_mark(ctx: Any, target: str, compare: Callable[[], list[str]]) -> Report:
    """What changed besides the marked part of `target`, or why nobody can tell: the original may be deleted since."""
    if not _present([target], ctx.store.asset):
        return {"unseen": tr("修改前的那一份已经从资产库里删除")}
    return {"strayed": compare()}


def _check_motion(ctx: Any, ids: list[str], state: State) -> Report:
    marked, target = state.get("mark"), edited("motion", state.get("context") or {})
    beside = _beside_the_mark(ctx, target, lambda: motion_limit.strayed(ctx.store, target, ids[0], marked)) \
        if marked and target and target != ids[0] else {}
    return {**_motion_report(ctx, ids[0]), **beside}


def _motion_report(ctx: Any, ident: str) -> Report:
    data = ctx.store.read_asset_bytes(ident, purpose="internal")
    if not inspect_glb_bytes_meta(data)["mesh_count"]:
        # A clip without a body is measured and drawn on the library's own.
        motion = motion_clips.opened(ctx.store, {"assetId": ident})["motion"]
        kin = motion_quality.evaluate_glb_kinematics(write_clip(motion, "check"), skeleton_standard=STANDARD)
        slides = [i for i in rig_linter.motion_issues(kin) if i["code"] == "FOOT_SKATING"]  # the rest the body's own check sees
        shown = motion_make.pictures(None, motion, ctx.new_dir(), "motion")
        return {"checked": True, "problems": [
            *(_finding(f"{f.part}:{f.what}", str(f)) for f in motion_measure.body(motion)),
            *(_finding(i["code"], i["message"]) for i in slides)],
            "items": [{"id": f"m{n:02d}", "label": tr("{n} 秒", n=f"{row['seconds']:.2f}"), "imagePath": row["path"], "status": "pending"}
                      for n, row in enumerate(shown["moments"])]}
    result = motion_tools.render_motion_audit(
        ctx.store, ident, num_frames=motion_steps.AUDIT_FRAMES, make_mp4=False, include_hand_closeup=False,
        run_linter=True)
    linter = result.get("linter") or {}
    for warning in result.get("warnings") or []:
        ctx.log(str(warning))
    items = [{"id": f["id"], "label": tr("第 {n} 帧", n=f["frame"]), "imagePath": f["imagePath"],
              "status": "warning" if f["issues"] else "pending", "meta": {"frame": f["frame"], "issues": f["issues"]}}
             for f in motion_steps._frame_items(result, ctx.new_dir(), linter)]
    if linter.get("pass") is None:
        return {"checked": False, "problems": [_finding("not_checked", tr("动作体检没有给出结论"))], "items": items}
    problems = [] if linter["pass"] else [_finding(i["code"], i.get("message") or i["code"]) for i in linter["issues"]]
    return {"checked": True, "problems": problems, "items": items}


def _check_model(ctx: Any, ids: list[str], state: State) -> Report:
    with ctx.store.open_asset_path(ids[0]) as path:
        found = delivery_audit.audit_delivery(path)
    problems = [
        _finding(f"{group}.{row['name']}", row.get("detail") or row["name"])
        for group in ("scalePivots", "topology", "uvQuality") for row in (found[group] or {}).get("checks") or []
        if not row["passed"] and row["name"] != "triangle_budget"  # of a guessed category; the asked budget is below
    ]
    limit = (state.get("budget") or {}).get("maxTriangles")
    if limit and found["triangles"] > limit:
        problems.append(_finding("budget", tr("有 {n} 个三角面，超过预算 {limit}", n=found["triangles"], limit=limit)))
    source, parts = edited("model_3d", state.get("context") or {}), state.get("parts")

    def compare() -> list[str]:
        with ctx.store.open_asset_path(source) as before, ctx.store.open_asset_path(ids[0]) as after:
            return model_limit.strayed(before, after, parts)

    beside: Report = {}
    if parts and source and source != ids[0]:
        try:
            beside = _beside_the_mark(ctx, source, compare)
        except (ValueError, KeyError) as exc:  # the models cannot be compared; any other failure says nothing about them
            beside = {"unseen": str(exc)}
    return {"checked": True, "problems": problems, "items": [], **beside}


def placed_effect(ctx: Any, ident: str) -> dict[str, Any]:
    """The effect with this id in the open scene of the effects workshop."""
    for item in open_work.read(ctx, "vfx")["scene"]["items"]:
        if item["id"] == ident:
            return item
    raise _fail(tr("找不到要修改的特效"))


def opened_effect(ctx: Any, ident: str) -> dict[str, Any]:
    """The same effect to change its design. That of a paid preset is opened for this step alone, which takes the account's
    leave: `vfx` is None without it, and `unavailable` says why."""
    item = placed_effect(ctx, ident)
    if not item.get(scenes.WITHHELD):
        return item
    return scenes.opened_item(open_work.answer(ctx, {"type": "item.read", "target": "vfx", "id": ident}, sealed=True))


def _check_effects(ctx: Any, ids: list[str], state: State) -> Report:
    placed = {item["id"]: item for item in open_work.read(ctx, "vfx")["scene"]["items"]}
    problems, strayed, unseen, target = [], [], "", edited("vfx", state.get("context") or {})
    if state.get("own") is not None and target in ids and target in placed:
        if placed[target].get("vfx") and "graph" in state:
            strayed = effect_design.strayed(state["graph"], placed[target]["vfx"], state["own"])
        else:
            unseen = tr("付费特效的方案不公开")
    for item in (placed[i] for i in ids if i in placed):
        if not item.get("vfx"):
            continue  # a cloud preset that is only named; its design was checked when it was published
        problems += [_finding(f"{item['id']}:{p['path']}", f"{item['name']} · {p['path']}: {p['message']}")
                     for p in vfx_api.report(item["vfx"])["problems"]]
    return {"checked": True, "problems": problems, "gone": [i for i in ids if i not in placed], "strayed": strayed, "unseen": unseen}


def _scene_findings(ctx: Any) -> list[Finding]:
    scene = open_work.read(ctx, "scene")["scene"]
    issues, warnings, _, _ = scene_steps._run_existing_checks(ctx.store, scene, scene["items"], [0])
    for warning in warnings:
        ctx.log(warning)
    return [
        _finding(f"{i['code']}:{i['targetId']}", i["what"] if i["targetId"] in i["what"] else f"{i['targetId']}: {i['what']}")
        for i in issues if i["code"] != "SCENE_EMPTY"  # nothing to export is no fault: clearing the scene may be the request
    ]


def _check_scene(ctx: Any, ids: list[str], state: State) -> Report:
    return {"checked": True, "problems": _scene_findings(ctx)}


# ---------------------------------------------------------------- is the item to change still there


def _need_asset(store: Any, _ctx: Any, ident: str) -> None:
    store.check_asset_access(ident)


def _need_effect(_store: Any, ctx: Any, ident: str) -> None:
    if ctx:
        placed_effect(ctx, ident)


# ---------------------------------------------------------------- the workshops


@dataclass(frozen=True)
class Workshop:
    # What the agent's instructions hold: whole skills or chapters (agent_skills.workflow_guidance).
    skills: tuple[str, ...]
    # The ids of what a turn made or changed and is still there, the latest first.
    made: Callable[[Any, str], list[str]]
    check: Callable[[Any, list[str], State], Report]
    # What the review looks like (types.InterruptKind).
    review: str
    # The key of the context that names the marked item.
    target: str | None = None
    # Refuses a change of something that is gone: before the run, without a `ctx`, and once more before the agent is paid.
    need: Callable[[Any, Any, str], None] | None = None
    # The results are entries of the library: every version stays, and the original of a change can be checked afterwards. In the
    # other workshops the agent changes what is open in the window (open_work).
    library: bool = False
    # A picture or a video the agent has ordered is something made, also when that is all.
    media: bool = True


WORKSHOPS: dict[str, Workshop] = {
    "motion": Workshop(
        skills=("assetstudio-motion", "assetstudio-character-assembly"),
        made=lambda store, turn: _models(store, turn, "animation_count"), check=_check_motion, review="gallery_review",
        target="assetId", need=_need_asset, library=True),
    "scene": Workshop(
        skills=("assetstudio-scene", "assetstudio-scene/direct-and-export", "assetstudio-vfx"),
        made=lambda store, turn: [p for p in turn_work.of(store, turn, "workspace") if p == "scene"],
        check=_check_scene, review="viewport_review"),
    "vfx": Workshop(
        skills=("assetstudio-vfx", "assetstudio-vfx/design"),
        made=lambda store, turn: turn_work.of(store, turn, "vfx_item"),
        check=_check_effects, review="viewport_review", target="itemId", need=_need_effect),
    "model_3d": Workshop(
        skills=("assetstudio-modeling/edit-model", "assetstudio-modeling/geometry-and-forms"),
        made=lambda store, turn: _models(store, turn, "mesh_count"), check=_check_model, review="viewport_review",
        target="assetId", need=_need_asset, library=True, media=False),
}


# ---------------------------------------------------------------- nodes


def look(state: State) -> dict[str, Any]:
    """What the open scene has to complain about before the agent changes it. Stops here when no window is open:
    the agent could do nothing in it."""
    ctx: Any = gates.context()
    open_work.put_back(ctx, None)
    return {"before": _scene_findings(ctx)}


def make(state: State) -> dict[str, Any]:
    """The agent's session. It belongs to this execution of the step: continuing after a stop or a crash goes on with
    it, and one that finished does not run twice."""
    ctx: Any = gates.context()
    store, shop = ctx.store, WORKSHOPS[ctx.domain]
    turn_id = "turn_" + hashlib.sha256(f"{ctx.run_id}:{gates.task_id()}".encode()).hexdigest()[:12]
    earlier = (state.get("made") or {}).get("id") if state.get("corrections") else None
    context = dict(state.get("context") or {})
    if earlier and shop.target:
        context.update(edit_context(shop.target, earlier))
    target = edited(ctx.domain, context)
    if shop.target and not target:  # the scene director always works in the scene that is open
        context["createNew"] = True

    known = live_turns.get(turn_id, store=store)
    if known and known["status"] == "completed":
        result = known["result"]
    else:
        if not shop.library:
            open_work.put_back(ctx, (state.get("made") or {}).get("turnId"), turn_id)
        if target:
            shop.need(store, ctx, target)
        if not shop.library:
            open_work.begin(ctx, turn_id, ctx.domain)
        if known:
            live_turns.reopen(store, turn_id, cancel_event=ctx.cancel)
        else:
            by = ai.who(ctx).need("agent")
            live_turns.create(
                state.get("prompt") or tr("处理已附加的文件"), store=store, scope=ctx.domain, cli=by.id, label=by.label,
                meta={**context, "runId": ctx.root_run_id, "skills": list(ctx.skills()[0])},
                retry_spec={"kind": "workflow", "runId": ctx.root_run_id, "cli": by.id}, allocate_work_dir=True,
                turn_id=turn_id, cancel_event=ctx.cancel)
        work_dir = agent_files.turn_folder(store, turn_id) / "work"
        work_dir.mkdir(parents=True, exist_ok=True)

        def work() -> dict[str, Any]:
            instruction = workshop_instructions.text(
                ctx, state, context, work_dir, again=bool(known), so_far=_so_far(store, turn_id) if known else [])
            said = ai.run_agent(ctx, instruction, scope=ctx.domain, native_skills=False, folder=work_dir, turn=turn_id)
            made = shop.made(store, turn_id)
            changed = bool(made or shop.media and said.media or turn_work.of(store, turn_id, "workspace"))
            return {"cli": said.by.id, "label": said.by.label, "toolLogs": said.tools, "media": said.media, "reply": said.told,
                    "made": made, "changed": changed, "assetId": made[0] if made and shop.library else None, "createdNewAsset": bool(made)}

        try:
            result = live_turns.carry_out(turn_id, ctx.cancel, work)
        except Problem as exc:
            if ctx.cancel.is_set() or exc.code == "TURN_CANCELLED":
                raise Cancelled() from exc
            raise
        finally:
            if not shop.library:
                open_work.end(ctx, turn_id)
    ids = result["made"]
    # A round that only answered keeps what the round before it made.
    return {"made": {"id": ids[0] if ids else earlier, "ids": ids or ([earlier] if earlier else []),
                     "changed": result["changed"], "reply": result["reply"], "turnId": turn_id},
            "again": False}


def check(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    shop, made, target = WORKSHOPS[ctx.domain], state["made"], edited(ctx.domain, state.get("context") or {})
    if not shop.library:
        open_work.put_back(ctx, made["turnId"])
    if not made["ids"]:
        # A picture was drawn or something was taken away: done, but nothing is left to look at.
        nothing = [] if made["changed"] else [_finding("nothing_made", tr("Agent 没有做出或改动任何内容"))]
        return {"report": {"checked": True, "problems": nothing, "known": [], "items": []}}
    if shop.library:  # both can have been deleted while the run stood still
        ids = _present(made["ids"], ctx.store.asset)
        target = target if target and _present([target], ctx.store.asset) else None
        made = {**made, "ids": ids, "id": ids[0] if ids else None}
        if not ids:
            return {"made": made, "report": {"checked": False, "known": [], "items": [], "problems": [
                _finding("gone", tr("做出来的结果已经从资产库里删除，没有检查；重做「{step}」可以再做一个", step=tr("Agent 制作")))]}}
    try:
        report = shop.check(ctx, made["ids"], state)
        old = state.get("before") or []
        if report["problems"] and report["checked"] and shop.library and target and target not in made["ids"]:
            old = shop.check(ctx, [target], {**state, "budget": None})["problems"]
    except Problem as exc:
        if exc.status != 422:  # nothing is known about the work: the step fails, and going on repeats the check alone
            raise
        return {"made": made, "report": {"checked": False, "known": [], "items": [], "problems": [
            _finding("not_checked", tr("没能检查结果：{reason}", reason=str(exc)))]}}
    before = {f["code"] for f in old}
    notices = [tr("选中的部分之外也变了：{places}", places="、".join(report["strayed"]))] if report.get("strayed") else []
    if report.get("unseen"):
        notices.append(tr("没能核对选中的部分之外有没有变：{why}", why=report["unseen"]))
    out: dict[str, Any] = {"made": made, "report": {
        "checked": report["checked"], "items": report.get("items") or [],
        "problems": [f for f in report["problems"] if f["code"] not in before],
        "known": [f for f in report["problems"] if f["code"] in before],
    }, "notices": notices}
    if report.get("gone"):  # neither a correction nor a later request can be about these
        ids = [i for i in made["ids"] if i not in report["gone"]]
        out["made"] = {**made, "ids": ids, "id": ids[0] if ids else None}
    return out


def review_check(state: State) -> InterruptRequest | None:
    ctx: Any = gates.context()
    shop, made, report = WORKSHOPS[ctx.domain], state["made"], state["report"]
    if not shop.library:
        open_work.put_back(ctx, made["turnId"])
    if not made["ids"]:
        return None  # the agent only answered: there is nothing to accept
    problems = report["problems"]
    items = report["items"]
    return {
        "kind": shop.review, "title": tr("确认 Agent 的结果"),
        "summary": "；".join(f["text"] for f in problems) or tr("检查没有发现问题"),
        "items": items, "assetId": made["id"] if shop.library and shop.review == "viewport_review" else None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("就用这个"), "style": "primary"},
            {"action": "revise", "label": tr("按意见修改"), "style": "secondary", "requiresNote": True},
            {"action": "abort", "label": tr("放弃"), "style": "danger"},
        ],
        "data": {"reply": made["reply"], "notes": state.get("notices") or []},
    }


def judge_check(state: State) -> ResumeDecision:
    """Unattended: what the check found goes back to the agent, at most `maxRework` times."""
    report = state["report"]
    if (state["made"]["ids"] and report["checked"] and report["problems"]
            and int(state.get("corrected") or 0) < int(gates.context().policy()["maxRework"])):
        return {"action": "revise", "note": "\n".join(f"- {f['text']}" for f in report["problems"])}
    return {"action": "approve"}


def apply_check(state: State, decision: ResumeDecision) -> dict[str, Any]:
    said = decision.get("itemDecisions") or {}
    if decision["action"] == "revise":
        labels = {item["id"]: item["label"] for item in state["report"]["items"]}
        notes = [f"- {labels.get(key, key)}: {row['note']}" for key, row in said.items() if row.get("note")]
        # Places circled in the result belong to this correction. The parts of the request stay marked until others are picked.
        pointed = {"parts": decision.get("selectedParts") or state.get("parts") or [],
                   "snips": [{"label": f"place {i}", "image": path} for i, path in enumerate(decision.get("viewportSnips") or [], 1)]}
        return {"corrections": "\n".join([*filter(None, [decision.get("note")]), *notes]), **(pointed if gates.context().domain == "model_3d" else {}),
                "corrected": int(state.get("corrected") or 0) + 1, "again": True}
    accepted = decision.get("sourceChannel") != "autopilot" and bool(state["made"]["ids"])
    update: dict[str, Any] = {"again": False, "passed": accepted or not state["report"]["problems"]}
    picked = next((key for key, row in said.items() if row.get("pick")), None)
    if picked:
        update["made"] = {**state["made"], "id": picked}
    return update


def validate_check(decision: ResumeDecision, state: State) -> None:
    picked = [key for key, row in (decision.get("itemDecisions") or {}).items() if row.get("pick")]
    if len(picked) > 1 or not set(picked) <= set(state["made"]["ids"]):
        raise Problem(422, tr("请从列出的结果里选一个"), code="WORKFLOW_BAD_DECISION")
    if decision["action"] == "revise" and not decision.get("note") and not any(
            row.get("note") for row in (decision.get("itemDecisions") or {}).values()):
        raise Problem(422, tr("请写下要改什么"), code="WORKFLOW_BAD_DECISION")
    if gates.context().domain != "model_3d":
        gates.refuse_unused(decision, "selectedParts", "viewportSnips")


def route_check(state: State) -> str | None:
    return "make" if state.get("again") else None


def nodes(domain: str, when: tuple[RunKind, ...] = ()) -> tuple[NodeSpec, NodeSpec]:
    """The agent's step and the check of its work, for the graph of a workshop. `when` is empty where only the answer of the
    designing model leads there."""
    return (
        NodeSpec(id="make", label=tr("Agent 制作"), stage=stages.MAKE.id, by="ai", fn=make, guided=True, skills=WORKSHOPS[domain].skills, next="check", when=when,
                 saves=tr("Agent 做出的内容和它的说明"), redo=tr("重新制作"), writes=("made",)),
        NodeSpec(id="check", label=tr("检查结果"), stage=stages.LOOK.id, fn=check, review=review_check, judge=judge_check, apply=apply_check,
                 route=route_check, routes=("make",), validate_decision=validate_check, when=when,
                 saves=tr("检查报告"), redo=tr("只重新检查，不重新制作"), reads=("made",), writes=("made", "report", "passed")))


# ---------------------------------------------------------------- input and outcome


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def picture_of(store: Any, raw: Any, what: str) -> str:
    """A picture from the box, kept with the run's inputs: sent as data, or already kept by an earlier start."""
    folder = Path(store.root) / "workflow_inputs"
    if isinstance(raw, str) and not raw.startswith("data:"):
        path = store.resolve(raw).resolve()
        if path.is_relative_to(folder.resolve()) and path.is_file():
            return str(path)
        raise _fail(tr("找不到{what}：{path}", what=what, path=raw))
    try:
        picture = references.sent_picture(str(raw or ""))
    except Exception as exc:
        raise _fail(tr("{what}无法读取：{reason}", what=what, reason=exc)) from exc
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.png"
    picture.save(path, format="PNG")
    return str(path)


MODEL_INPUT = frozenset({"parts", "snips", "imageBase64", "referencePath", "jobId", "budget"})


def model_input(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """What goes with a change of a model beside its `context`, checked."""
    parts, snips, budget = raw.get("parts") or [], raw.get("snips") or [], raw.get("budget")
    reference = raw.get("imageBase64") or raw.get("referencePath")
    if not isinstance(parts, list) or not all(isinstance(p, str) and p.strip() for p in parts):
        raise _fail(tr("选中的零件无效"))
    if not isinstance(snips, list) or not all(
            isinstance(s, dict) and s.get("label") and s.get("image") for s in snips):
        raise _fail(tr("每张局部截图都要有名称和图片"))
    if budget is not None and not isinstance(budget, dict):
        raise _fail(tr("面数预算无效"))
    return {
        "parts": parts, "jobId": raw.get("jobId"), "budget": budget,
        "snips": [{"label": str(s["label"]), "image": picture_of(store, s["image"], tr("局部截图"))} for s in snips],
        "referencePath": picture_of(store, reference, tr("参考图")) if reference else None,
    }


def attachments_of(store: Any, raw: Any) -> list[dict[str, Any]]:
    agent_files.attachment_files(store, raw)  # refuses what is not there
    return [dict(row) for row in raw or []]


def taken(domain: str, store: Any, raw: dict[str, Any], keys: frozenset[str], more: frozenset[str] = frozenset()) -> dict[str, Any]:
    """What the box sent for the agent, checked. `keys` are those its `context` may have, `more` further fields of the input that
    the caller checks. Where a workshop has a target it has to be there."""
    if unknown := {key for key in set(raw) - {"prompt", "attachments", "context", "cli", "cliModel"} - more if raw[key] is not None}:
        raise _fail(tr("修改选中的内容时不能同时给：{names}", names=", ".join(sorted(unknown))) if WORKSHOPS[domain].target
                    else tr("不认识的输入：{names}", names=", ".join(sorted(unknown))))
    context, prompt = context_of(raw.get("context"), keys), raw.get("prompt")
    if prompt is not None and not isinstance(prompt, str):
        raise _fail(tr("提示词必须是文本"))
    if WORKSHOPS[domain].target:
        target = edited(domain, context)
        if not target:
            raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key=WORKSHOPS[domain].target))
        WORKSHOPS[domain].need(store, None, target)
    return {**inputs.program_of(raw), "prompt": (prompt or "").strip(), "attachments": attachments_of(store, raw.get("attachments")), "context": context}


def context_of(raw: Any, keys: frozenset[str]) -> dict[str, Any]:
    if raw is not None and (not isinstance(raw, dict) or set(raw) - keys or not all(
            value is None or isinstance(value, (str, int, float)) for value in raw.values())):
        raise _fail(tr("输入框附带的信息无效，可以有：{names}", names=", ".join(sorted(keys))))
    return {key: value for key, value in (raw or {}).items() if value not in (None, "")}


def edited(domain: str, context: dict[str, Any]) -> str | None:
    """What the box had selected for an edit, written as in the `resultId` of a run; None for something new."""
    key = WORKSHOPS[domain].target
    return str(context.get(key) or "") or None if key else None


def edit_context(key: str, target: str) -> dict[str, str]:
    """The context the box would send with `target`, an asset id or the `resultId` of a finished run, selected. `key` is
    the workflow's `target`."""
    project, _, board = target.partition("/") if key == "artboardId" else ("", "", target)
    context = {**({"projectId": project} if key == "artboardId" else {}), key: board}
    # The box leaves out what is empty, and a request without its target makes something new.
    for name, value in context.items():
        if not value.strip():
            raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key=name))
    return context


def digest(domain: str, state: State) -> dict[str, Any]:
    shop, made, report = WORKSHOPS[domain], state.get("made") or {}, state.get("report") or {}
    passed = bool(state.get("passed"))
    ident = made.get("id")
    reply = str(made.get("reply") or "")
    out: dict[str, Any] = {
        "assetId": ident if shop.library else None, "resultId": ident, "passed": passed, "reply": reply,
        "summary": reply.splitlines()[0][:160] if reply else tr("Agent 没有留下说明"),
        "notices": [text for text in [reply, *(state.get("notices") or []), *(tr("原来就有的问题：{what}", what=f["text"]) for f in report.get("known") or [])] if text],
    }
    if domain == "vfx" and ident:
        out["itemId"] = ident
    if not passed:
        out["reasons"] = [f["text"] for f in report.get("problems") or []]
    return out

