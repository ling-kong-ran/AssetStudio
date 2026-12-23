"""The steps of the workflows in which an agent works with a workshop's own tools: look, make, check.

All workshops share them. A workshop differs only in its `Workshop` entry below: which skills its agent gets, what
counts as made, and how the result is checked. The agent's session is the body of the `make` step, so stopping,
continuing, answering and going back work as in every other workflow.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypedDict

from langgraph.errors import GraphBubbleUp

from .. import agent_cli, agent_model_jobs, delivery_audit, motion_tools, sfx_engine, turn_work, ui_vector
from ..i18n import tr
from ..store import Problem, inspect_glb_bytes_meta
from ..vfx import api as vfx_api
from . import gates
from .motion_steps import steps as motion_steps
from .scene_steps import steps as scene_steps
from .sfx_steps import steps as sfx_steps
from .types import Cancelled, InterruptRequest, ResumeDecision, State

WINDOW_WAIT_S = 20.0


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


class WorkshopState(TypedDict, total=False):
    prompt: str
    attachments: list[dict[str, Any]]
    # What the box sends along with the text (Workshop.context / .target).
    context: dict[str, Any]
    cli: str | None
    # The item an edit is about.
    target: str | None
    parts: list[str]
    snips: list[dict[str, str]]
    referencePath: str | None
    jobId: str | None
    budget: dict[str, Any] | None
    # What the open workspace had before the agent touched it.
    before: list[Finding]
    made: dict[str, Any]
    report: Report
    corrections: str
    round: int
    again: bool
    passed: bool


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


def _models(store: Any, turn_id: str, key: str) -> list[str]:
    return _present(turn_work.of(store, turn_id, "asset"), lambda ident: store.asset(ident) and inspect_glb_bytes_meta(
        store.read_asset_bytes(ident, purpose="internal"))[key])


def _artboard(store: Any, ref: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    project, _, board = ref.partition("/")
    doc = ui_vector.load_document(store, project)
    return doc, next((ab for ab in doc.get("artboards") or [] if ab.get("id") == board), None)


# ---------------------------------------------------------------- the checks


def _check_motion(ctx: Any, ids: list[str], state: State) -> Report:
    result = motion_tools.render_motion_audit(
        ctx.store, ids[0], num_frames=motion_steps.AUDIT_FRAMES, make_mp4=False, include_hand_closeup=False,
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
    return {"checked": True, "problems": problems, "items": []}


def _check_sound(ctx: Any, ids: list[str], state: State) -> Report:
    gate = sfx_engine.get_audio(ctx.store, ids[0]).get("gate")
    if not gate:
        return {"checked": False, "problems": [_finding("not_checked", tr("这段声音没有质量检测结果"))]}
    return {"checked": True, "problems": [] if gate["pass"] else [
        _finding(f["code"], tr("技术检查未过：{names}", names=sfx_steps._failure_label(f["code"]))) for f in gate["failures"]]}


def _check_ui(ctx: Any, ids: list[str], state: State) -> Report:
    problems, items, folder = [], [], ctx.new_dir()
    for index, ref in enumerate(ids):
        doc, board = _artboard(ctx.store, ref)
        name = str(board.get("name") or board["id"])
        _, drawn = ui_vector.export_artboard_svg(doc, board["id"])
        picture = folder / f"artboard_{index}.svg"
        picture.write_text(drawn, encoding="utf-8")
        items.append({"id": ref, "label": name, "imagePath": str(picture), "status": "pending"})
        for engine in ("unity", "godot", "unreal"):
            try:
                if engine == "unreal":
                    ui_vector.export_ue5_umg_python(doc, board["id"])
                else:
                    ui_vector._engine_files(doc, board["id"], engine)
            except Exception as exc:  # what the engine export refuses is the finding
                items[-1]["status"] = "warning"
                problems.append(_finding(f"export.{engine}", tr("画板“{name}”导出到 {engine} 失败：{reason}", name=name,
                                                               engine=engine, reason=exc)))
    return {"checked": True, "problems": problems, "items": items}


def read_workspace(ctx: Any, place: str) -> dict[str, Any]:
    """What is open in the app window: only the window has it."""
    ident = uuid.uuid4().hex
    job = ctx.store.submit(ident, {"type": "workspace.read", "target": place})
    deadline = time.monotonic() + WINDOW_WAIT_S
    while job["status"] in ("queued", "dispatched") and time.monotonic() < deadline:
        ctx.check_cancelled()
        time.sleep(0.2)
        job = ctx.store.job(ident)
    ctx.store.withdraw(ident, "no window took it")
    result = job.get("result") or {}
    if job["status"] != "succeeded" or not result.get("ok"):
        raise Problem(409, result.get("error") or tr("读不到打开的工作区，请先打开 AssetStudio 窗口"), code="WORKSPACE_UNREAD")
    return result["data"]


def _check_effects(ctx: Any, ids: list[str], state: State) -> Report:
    placed = {item["id"]: item for item in read_workspace(ctx, "vfx").get("items") or []}
    problems = []
    for item in (placed[i] for i in ids if i in placed):
        if not item.get("vfx"):
            continue  # a cloud preset that is only named; its design was checked when it was published
        problems += [_finding(f"{item['id']}:{p['path']}", f"{item['name']} · {p['path']}: {p['message']}")
                     for p in vfx_api.report(item["vfx"])["problems"]]
    return {"checked": True, "problems": problems}


def _scene_findings(ctx: Any) -> list[Finding]:
    issues, warnings, _, _ = scene_steps._run_existing_checks(ctx.store, read_workspace(ctx, "scene"), [0])
    for warning in warnings:
        ctx.log(warning)
    return [
        _finding(f"{i['code']}:{i['targetId']}", i["what"] if i["targetId"] in i["what"] else f"{i['targetId']}: {i['what']}")
        for i in issues if i["code"] != "SCENE_EMPTY"  # nothing to export is no fault: clearing the scene may be the request
    ]


def _check_scene(ctx: Any, ids: list[str], state: State) -> Report:
    return {"checked": True, "problems": _scene_findings(ctx)}


# ---------------------------------------------------------------- the workshops


@dataclass(frozen=True)
class Workshop:
    skills: tuple[str, ...]
    # The ids of what a turn made or changed and is still there, the latest first.
    made: Callable[[Any, str], list[str]]
    check: Callable[[Any, list[str], State], Report]
    # What the review looks like (types.InterruptKind).
    review: str
    # The keys the box may send for a new request, and besides them for an edit; `target` names the item to edit.
    context: frozenset[str] = frozenset()
    edits: frozenset[str] = frozenset()
    target: str | None = None
    # The results are entries of the library: every version stays, and an edit's original can be checked afterwards.
    library: bool = False


_COMMON = ("assetstudio-project-brief",)

WORKSHOPS: dict[str, Workshop] = {
    "motion": Workshop(
        skills=("assetstudio-motion", "assetstudio-character-assembly", "assetstudio-joints", *_COMMON),
        made=lambda store, turn: _models(store, turn, "animation_count"), check=_check_motion, review="gallery_review",
        context=frozenset({"targetModelId"}),
        edits=frozenset({"assetId", "assetName", "currentFrame", "currentTime", "totalFrames", "selectedBone"}),
        target="assetId", library=True),
    "sfx": Workshop(
        skills=("assetstudio-sfx", *_COMMON),
        made=lambda store, turn: _present(turn_work.of(store, turn, "audio"), lambda i: sfx_engine.get_audio(store, i)),
        check=_check_sound, review="audio_review",
        edits=frozenset({"assetId", "assetName", "soundClass", "material", "weight"}), target="assetId", library=True),
    "ui": Workshop(
        skills=("assetstudio-ui", *_COMMON),
        made=lambda store, turn: _present(turn_work.of(store, turn, "ui_artboard"), lambda ref: _artboard(store, ref)[1]),
        check=_check_ui, review="gallery_review", context=frozenset({"projectId"}),
        edits=frozenset({"artboardId", "artboardName", "nodeId", "nodeName"}), target="artboardId"),
    "scene": Workshop(
        skills=("assetstudio-scene", "assetstudio-vfx", *_COMMON),
        made=lambda store, turn: [p for p in turn_work.of(store, turn, "workspace") if p == "scene"],
        check=_check_scene, review="viewport_review",
        context=frozenset({"frame", "selectedActorId", "selectedItemId", "selectedAudioId", "selectedName"})),
    "vfx": Workshop(
        skills=("assetstudio-vfx", *_COMMON),
        made=lambda store, turn: turn_work.of(store, turn, "vfx_item"),
        check=_check_effects, review="viewport_review",
        edits=frozenset({"itemId", "itemName", "frame", "layerId"}), target="itemId"),
    "model_3d": Workshop(
        skills=("assetstudio-modeling", "assetstudio-concept-drafts", "assetstudio-part-sheets", "assetstudio-joints",
                "assetstudio-character-assembly", "assetstudio-game-delivery", "provider-browser-3d", *_COMMON),
        made=lambda store, turn: _models(store, turn, "mesh_count"), check=_check_model, review="viewport_review",
        edits=frozenset({"assetId"}), target="assetId", library=True),
}


# ---------------------------------------------------------------- nodes


def look(state: State) -> dict[str, Any]:
    """What the open scene has to complain about before the agent changes it. Stops here when no window is open:
    the agent could do nothing in it."""
    return {"before": _scene_findings(gates.context())}


def _sink(ctx: Any) -> Callable[[dict[str, Any]], None]:
    def sink(event: dict[str, Any]) -> None:
        if event.get("kind") == "tool":
            ctx.tool(str(event.get("tool") or "tool"), str(event.get("text") or ""), event.get("ok"))
        elif event.get("text") and not event.get("append"):  # pieces of a sentence come again as a whole
            ctx.log(str(event["text"])[:300])

    return sink


def make(state: State) -> dict[str, Any]:
    """The agent's session. It belongs to this execution of the step: continuing after a stop or a crash goes on with
    it, and one that finished is not paid for twice."""
    ctx: Any = gates.context()
    store, shop = ctx.store, WORKSHOPS[ctx.domain]
    turn_id = "turn_" + hashlib.sha256(f"{ctx.run_id}:{gates.task_id()}".encode()).hexdigest()[:12]
    earlier = (state.get("made") or {}).get("id") if state.get("corrections") else None
    target = earlier or state.get("target")
    context = dict(state.get("context") or {})
    if earlier and shop.target and ctx.domain != "ui":
        context.pop("createNew", None)
        context[shop.target] = earlier
    elif earlier and ctx.domain == "ui":
        context.pop("createNew", None)
        context["projectId"], _, context["artboardId"] = earlier.partition("/")

    known = agent_cli.get_live_turn(turn_id, store=store)
    if known and known["status"] == "completed":
        result = known["result"]
    else:
        if known:
            _, raw, _ = agent_cli.reopen_live_turn_for_retry(store, turn_id, cancel_event=ctx.cancel)
        else:
            cli, _ = agent_cli.resolve_cli(store, state.get("cli"))
            agent_cli.create_live_turn(
                state.get("prompt") or tr("处理已附加的文件"), store=store, scope=ctx.domain, cli=cli,
                label=agent_cli.active_cli_label(store, cli), meta={**context, "runId": ctx.root_run_id},
                retry_spec={"kind": "workflow", "runId": ctx.root_run_id, "cli": cli}, allocate_work_dir=True,
                turn_id=turn_id, cancel_event=ctx.cancel)
            raw = {"cli": cli, "resumeId": None}
        work_dir = agent_cli._turn_dir(store, turn_id) / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        session = {
            "prompt": state.get("prompt") or "", "turn_id": turn_id, "attachments": state.get("attachments") or [],
            "cancel_event": ctx.cancel, "work_dir": work_dir, "cli": raw["cli"], "skills": ctx.skills()[0],
            "corrections": state.get("corrections") or "", "resume_id": raw["resumeId"], "is_retry": bool(known),
            "on_event": _sink(ctx),
        }

        def work() -> dict[str, Any]:
            if ctx.domain == "model_3d":
                done = agent_model_jobs.model_turn(
                    store, asset_id=target, parts=state.get("parts") or (), snips=state.get("snips") or (),
                    reference_path=state.get("referencePath"), job_id=state.get("jobId"), budget=state.get("budget"),
                    **session)
            else:
                done = agent_cli.workshop_turn(store, scope=ctx.domain, context=context, **session)
            made = shop.made(store, turn_id)
            changed = bool(made or done["media"] or turn_work.of(store, turn_id, "workspace"))
            return {**done, "made": made, "changed": changed, "assetId": made[0] if made and shop.library else None,
                    "createdNewAsset": bool(made)}

        try:
            result = agent_cli.carry_out_turn(turn_id, ctx.cancel, work)
        except Problem as exc:
            if ctx.cancel.is_set() or exc.code == "TURN_CANCELLED":
                raise Cancelled() from exc
            raise
    ids = result["made"]
    # A round that only answered keeps what the round before it made.
    return {"made": {"id": ids[0] if ids else earlier, "ids": ids or ([earlier] if earlier else []),
                     "changed": result["changed"], "reply": result["reply"], "turnId": turn_id},
            "again": False}


def check(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    shop, made, target = WORKSHOPS[ctx.domain], state["made"], state.get("target")
    if not made["ids"]:
        # A picture was drawn or something was taken away: done, but nothing is left to look at.
        nothing = [] if made["changed"] else [_finding("nothing_made", tr("Agent 没有做出或改动任何内容"))]
        return {"report": {"checked": True, "problems": nothing, "known": [], "items": []}}
    try:
        report = shop.check(ctx, made["ids"], state)
        old = state.get("before") or []
        if report["problems"] and report["checked"] and shop.library and target and target not in made["ids"]:
            old = shop.check(ctx, [target], {**state, "budget": None})["problems"]
    except (Cancelled, GraphBubbleUp):
        raise
    except Exception as exc:  # no result is not a pass; the work itself stays
        return {"report": {"checked": False, "known": [], "items": [], "problems": [
            _finding("not_checked", tr("没能检查结果：{reason}", reason=str(exc) or type(exc).__name__))]}}
    before = {f["code"] for f in old}
    return {"report": {
        "checked": report["checked"], "items": report.get("items") or [],
        "problems": [f for f in report["problems"] if f["code"] not in before],
        "known": [f for f in report["problems"] if f["code"] in before],
    }}


def review_check(state: State) -> InterruptRequest | None:
    ctx: Any = gates.context()
    shop, made, report = WORKSHOPS[ctx.domain], state["made"], state["report"]
    if not made["ids"]:
        return None  # the agent only answered: there is nothing to accept
    problems = report["problems"]
    items = report["items"]
    if shop.review == "audio_review":
        items = []
        for ident in made["ids"]:
            clip = sfx_engine.get_audio(ctx.store, ident)
            items.append({"id": ident, "label": clip["name"], "status": "pending" if (clip.get("gate") or {}).get("pass") else "warning",
                          "meta": {"audioUrl": clip["url"], "durationSec": clip["durationSec"],
                                   "recommended": ident == made["id"]}})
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
        "data": {"reply": made["reply"]},
    }


def judge_check(state: State) -> ResumeDecision:
    """Unattended: what the check found goes back to the agent, at most `maxRework` times."""
    report = state["report"]
    if (state["made"]["ids"] and report["checked"] and report["problems"]
            and int(state.get("round") or 0) < int(gates.context().policy()["maxRework"])):
        return {"action": "revise", "note": "\n".join(f"- {f['text']}" for f in report["problems"])}
    return {"action": "approve"}


def apply_check(state: State, decision: ResumeDecision) -> dict[str, Any]:
    said = decision.get("itemDecisions") or {}
    if decision["action"] == "revise":
        labels = {item["id"]: item["label"] for item in state["report"]["items"]}
        notes = [f"- {labels.get(key, key)}: {row['note']}" for key, row in said.items() if row.get("note")]
        return {"corrections": "\n".join([*filter(None, [decision.get("note")]), *notes]),
                "round": int(state.get("round") or 0) + 1, "again": True}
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


def route_check(state: State) -> str | None:
    return "make" if state.get("again") else None


# ---------------------------------------------------------------- input and outcome


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def picture_of(store: Any, raw: Any, what: str) -> str:
    """A picture from the box, kept with the run's inputs: sent as data, or already kept by an earlier start."""
    folder = Path(store.root) / "workflow_inputs"
    if isinstance(raw, str) and not raw.startswith("data:"):
        path = Path(raw).resolve()
        if path.is_relative_to(folder.resolve()) and path.is_file():
            return str(path)
        raise _fail(tr("找不到{what}：{path}", what=what, path=raw))
    try:
        picture = agent_model_jobs._decode_image(str(raw or ""))
    except Exception as exc:
        raise _fail(tr("{what}无法读取：{reason}", what=what, reason=exc)) from exc
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.png"
    picture.save(path, format="PNG")
    return str(path)


def _model_input(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    parts, snips, budget = raw.get("parts") or [], raw.get("snips") or [], raw.get("budget")
    reference = raw.get("imageBase64") or raw.get("referencePath")
    if not isinstance(parts, list) or len(parts) > 24 or not all(isinstance(p, str) and p.strip() for p in parts):
        raise _fail(tr("选中的零件无效"))
    if not isinstance(snips, list) or len(snips) > 4 or not all(
            isinstance(s, dict) and s.get("label") and s.get("image") for s in snips):
        raise _fail(tr("局部截图最多 4 张，每张都要有名称和图片"))
    if budget is not None and not isinstance(budget, dict):
        raise _fail(tr("面数预算无效"))
    return {
        "parts": parts, "jobId": raw.get("jobId"), "budget": budget,
        "snips": [{"label": str(s["label"]), "image": picture_of(store, s["image"], tr("局部截图"))} for s in snips],
        "referencePath": picture_of(store, reference, tr("参考图")) if reference else None,
    }


def attachments_of(store: Any, raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > 12 or not all(isinstance(row, dict) and row.get("path") for row in raw):
        raise _fail(tr("附件最多 12 个，每个都要有文件路径"))
    if len(agent_cli.attachment_files(store, raw)) != len(raw):
        raise _fail(tr("有附件已经不在了，请重新添加"))
    return [dict(row) for row in raw]


def prepare(domain: str, *, edit: bool, store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Check what the box sent and complete it. Takes its own result too: a run is started over with its stored input."""
    shop = WORKSHOPS[domain]
    raw = {key: value for key, value in raw.items() if key != "target"}
    allowed = {"prompt", "attachments", "context", "cli"}
    if domain == "model_3d":
        allowed |= {"parts", "snips", "imageBase64", "referencePath", "jobId", "budget"}
    if set(raw) - allowed:
        raise _fail(tr("不认识的输入：{names}", names=", ".join(sorted(set(raw) - allowed))))
    context = raw.get("context") or {}
    if isinstance(context, dict):
        context = {key: value for key, value in context.items() if key != "createNew"}
    keys = shop.context | (shop.edits if edit else frozenset())
    if not isinstance(context, dict) or set(context) - keys or not all(
            value is None or isinstance(value, (str, int, float)) for value in context.values()):
        raise _fail(tr("输入框附带的信息无效，可以有：{names}", names=", ".join(sorted(keys)) or "-"))
    data = {"cli": raw.get("cli"), "prompt": str(raw.get("prompt") or "").strip(), "attachments": attachments_of(store, raw.get("attachments")),
            "context": {key: value for key, value in context.items() if value not in (None, "")},
            **(_model_input(store, raw) if domain == "model_3d" else {})}
    if not (data["prompt"] or data["attachments"] or data.get("snips") or data.get("referencePath")):
        raise _fail(tr("请输入指令描述"))
    if edit:
        target = str(data["context"].get(shop.target) or "")
        if not target:
            raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key=shop.target))
        if domain in ("motion", "model_3d"):
            store.check_asset_access(target)
        elif domain == "sfx":
            sfx_engine.get_audio(store, target)
        elif domain == "ui":
            target = f"{data['context'].get('projectId') or ''}/{target}"
            if _artboard(store, target)[1] is None:
                raise _fail(tr("找不到要修改的画板"))
        data["target"] = target
    elif shop.target:  # the scene director always works in the scene that is open
        data["context"]["createNew"] = True
    return data


def edit_context(domain: str, target: str) -> dict[str, str]:
    """The context the box would send with `target`, an asset id or the `resultId` of a finished run, selected."""
    if domain == "ui":
        project, _, board = target.partition("/")
        return {"projectId": project, "artboardId": board}
    return {str(WORKSHOPS[domain].target): target}


def digest(domain: str, state: State) -> dict[str, Any]:
    shop, made, report = WORKSHOPS[domain], state.get("made") or {}, state.get("report") or {}
    passed = bool(state.get("passed"))
    ident = made.get("id")
    reply = str(made.get("reply") or "")
    out: dict[str, Any] = {
        "assetId": ident if shop.library else None, "resultId": ident, "passed": passed, "reply": reply,
        "summary": reply.splitlines()[0][:160] if reply else tr("Agent 没有留下说明"),
        "notices": [text for text in [reply, *(tr("原来就有的问题：{what}", what=f["text"]) for f in report.get("known") or [])] if text],
    }
    if domain == "ui" and ident:
        out["projectId"], _, out["artboardId"] = ident.partition("/")
    if domain == "vfx" and ident:
        out["itemId"] = ident
    if not passed:
        out["reasons"] = [f["text"] for f in report.get("problems") or []]
    return out

