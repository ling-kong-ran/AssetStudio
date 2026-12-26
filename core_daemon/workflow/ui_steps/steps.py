"""Steps of the workflows that design interface screens: read the project, lay the screens out, have each drawn in a run of
its own (screen.py), let a person confirm them, put them into the project.

Whatever a decision may be refused for is refused in the `validate_…` functions, before it is recorded; the `apply_…`
functions only turn it into state and name the next step, and `route` only reads that name.
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from ... import designing, ui_vector
from ...i18n import tr
from ...store import Problem
from ...ui_design import layout as planning, look, make, measure, scope
from .. import gates, open_work
from ..types import InterruptRequest, ResumeDecision
from .screen import ALWAYS, NEVER, WHEN_WRONG

SAMPLES = 2  # pictures of what is there already, for a look that fits
ALONE = 1  # further rounds without a person while something is not drawn or measured as failed


class UiState(TypedDict, total=False):
    # Input (completed by `prepare`)
    prompt: str
    name: str | None
    pictures: list[dict[str, Any]]    # {"path", "seconds"}: references; None for a still
    referencesPath: str | None
    projectId: str | None
    artboardId: str | None            # the artboard to change, or an empty one to fill
    nodes: list[str]                  # only these may change
    document: dict[str, Any] | None   # a document that is ready: it is only looked at and delivered
    # Progress
    base: dict[str, Any]              # tables and components of the project, without artboards
    neighbours: list[dict[str, str]]  # {"id", "name"}: artboards of the project
    samples: list[dict[str, str]]     # {"label", "path"}: pictures of some of them
    only: dict[str, Any] | None       # the empty artboard to fill
    origin: dict[str, Any] | None     # the artboard to change, as the person knows it
    before: dict[str, Any] | None     # its pictures and measurements
    fixed: dict[str, list[str]]       # what of the project shows elsewhere too
    files: dict[str, dict[str, Any]]  # pictures a design may place
    title: str
    plan: dict[str, Any]
    layout: dict[str, Any] | None
    drawn: dict[str, Any]             # one document with every artboard that is drawn so far
    screens: dict[str, dict[str, Any]]  # what is known of each: "seen", "operations", "without", "words", "plan", "error", "stopped", "failed", "previousPath"
    todo: list[dict[str, Any]]        # {"id", "change"?, "looking"?, "opening"?, "earlier"?}: "earlier" is the picture of a screen that is drawn anew
    change: str                       # what a person wants to have changed in the layout
    rounds: int
    goto: str
    passed: bool
    delivered: dict[str, Any]
    notices: Annotated[list[str], operator.add]
    history: Annotated[list[dict[str, Any]], operator.add]


# ------------------------------------------------------------------------------------------------------------ open
def read_project(state: UiState) -> dict[str, Any]:
    """What is there already: the artboard to change with its pictures, or the names and the look new screens have to fit."""
    ctx: Any = gates.context()
    open_work.put_document_back(ctx)
    store, pictures, ident, board_id = ctx.store, state.get("pictures") or [], state.get("projectId"), state.get("artboardId")
    if given := state.get("document"):
        return {"drawn": given, "base": make.empty(), "title": state.get("name") or given["name"], "screens": {}, "files": make.usable(store, pictures, given),
                "todo": [{"id": board["id"]} for board in given["artboards"]], "goto": "wait_screens"}
    if ident is None:
        return {"base": make.empty(), "files": make.usable(store, pictures), "goto": ""}
    document = ui_vector.load_document(store, ident)
    board = next((board for board in document["artboards"] if board["id"] == board_id), None)
    if board_id and board is None:
        raise Problem(404, tr("没有画板 {id}", id=board_id), code="UI_ARTBOARD")
    if board and not make.is_empty(board):
        origin = scope.alone(document, board_id)
        before = make.shown(store, origin, board_id, ctx.new_dir(), check_cancelled=ctx.check_cancelled)
        return {"origin": origin, "drawn": origin, "before": before, "fixed": scope.elsewhere(document, board_id, state.get("nodes") or []), "title": board["name"],
                "files": make.usable(store, pictures, origin), "screens": {board_id: {"seen": before}},
                "todo": [{"id": board_id, "change": state["prompt"], "opening": True}], "goto": "wait_screens"}
    others = [one for one in document["artboards"] if one is not board]
    return {"base": scope.alone(ui_vector.begun(document, board_id)), "neighbours": [{"id": one["id"], "name": one["name"]} for one in others],
            "samples": _samples(ctx, document, [one for one in others if not make.is_empty(one)][:SAMPLES]),
            "only": {name: board[name] for name in ("id", *scope.FRAME) if name in board} if board else None,
            "files": make.usable(store, pictures, document), "goto": ""}


def _samples(ctx, document, boards) -> list[dict[str, str]]:
    if not boards:
        return []
    folder, out = ctx.new_dir(), []
    with look.view(ctx.store, document, check_cancelled=ctx.check_cancelled) as view:
        for board in boards:
            path = folder / f"{board['id']}.png"
            path.write_bytes(view.draw(board["id"]))
            gone = measure.lacking(ctx.store, document, board)
            out.append({"label": (board["name"] or board["id"]) + (f" (drawn without: {'; '.join(gone)})" if gone else ""), "path": str(path)})
    return out


# ---------------------------------------------------------------------------------------------------------- layout
def _project(state: UiState) -> dict[str, Any] | None:
    """What of the project a layout has to know."""
    base = state["base"]
    rows = {**{table: base[table] for table in (*planning.LOOKS, "fonts")}, "languages": sorted(base["texts"]),
            "components": [{"id": part["id"], "name": part["name"]} for part in base["components"]], "artboards": state.get("neighbours")}
    return {name: value for name, value in rows.items() if value} or None


def _tables(state: UiState, layout: dict[str, Any]) -> dict[str, Any]:
    """What every screen draws with: the tables of the project and of the look, and the components of the project."""
    base = state["base"]
    return {**base, **{table: {**base[table], **layout["look"].get(table, {})} for table in planning.LOOKS}}


def _with(document: dict[str, Any], tables: dict[str, Any]) -> dict[str, Any]:
    """The document with what no screen shows yet, for the next one."""
    parts = {part["id"] for part in document["components"]}
    return {**document, **{table: {**tables[table], **document[table]} for table in (*planning.LOOKS, "fonts")},
            "components": [*document["components"], *(part for part in tables["components"] if part["id"] not in parts)]}


def lay_out(state: UiState) -> dict[str, Any]:
    ctx: Any = gates.context()
    previous, change = state.get("layout"), (state.get("change") or "").strip()

    def asked(attempt: int) -> None:
        ctx.check_cancelled()
        ctx.log(tr("方案有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt) if attempt else tr("正在按意见修改界面结构") if previous else tr("正在规划界面结构"))

    result = planning.plan(
        ctx.store, state["prompt"], previous=previous, change=change, project=_project(state), only=state.get("only"), files=state.get("files"), on_call=asked,
        pictures=[*designing.references(state.get("pictures") or []),
                  *(designing.Picture(f"PROJECT {row['label']}", Path(row["path"]).read_bytes()) for row in state.get("samples") or []),
                  *(_drawn_so_far(state) if previous else [])])
    layout = result["layout"]
    ctx.log(tr("结构里有 {n} 个画板：{names}", n=len(layout["screens"]), names="、".join(screen["name"] for screen in layout["screens"])))
    if previous:
        drawn, screens, todo = _kept(state, previous, layout, change)
    else:
        drawn, screens, todo = _tables(state, layout), {}, [{"id": screen["id"]} for screen in layout["screens"]]
    return {"layout": layout, "title": state.get("name") or result["name"], "plan": {key: result[key] for key in ("planner", "model", "skill", "calls")},
            "drawn": drawn, "screens": screens, "todo": todo, "change": "", "goto": "", "notices": result["notices"]}


def _drawn_so_far(state: UiState) -> list[designing.Picture]:
    """The screens as the person sees them who asks for another layout. None before the first drawing."""
    names, screens = _names(state), state.get("screens") or {}
    return [designing.Picture(f"CURRENT {names[name]}", Path(screens[name]["seen"]["previewPath"]).read_bytes()) for name in names if "seen" in screens.get(name, {})]


def _kept(state: UiState, previous: dict[str, Any], layout: dict[str, Any], change: str) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """What a changed layout leaves as it was drawn, and what is to do. New values of the look go into every screen, without
    drawing it again."""
    def made_from(one, screen):
        parts = {part["id"]: part for part in one.get("parts", [])}
        return screen, [parts.get(name) for name in planning.parts_of(screen)], one["look"]["idea"], one.get("languages")

    old = {screen["id"]: made_from(previous, screen) for screen in previous["screens"]}
    drawn, screens = state["drawn"], state.get("screens") or {}
    keep = [screen["id"] for screen in layout["screens"] if old.get(screen["id"]) == made_from(layout, screen) and "seen" in screens.get(screen["id"], {})]
    for name in [board["id"] for board in drawn["artboards"] if board["id"] not in keep]:
        drawn = scope.without(drawn, name)
    restyled = make.restyled(drawn, previous["look"], layout["look"])
    changed = any(restyled[table] != drawn[table] for table in planning.LOOKS)
    earlier = {name: {"earlier": row["seen"]["previewPath"]} for name, row in screens.items() if "seen" in row}
    todo = [{"id": screen["id"]} if screen["id"] in keep else {"id": screen["id"], "change": change, **earlier.get(screen["id"], {})} for screen in layout["screens"] if changed or screen["id"] not in keep]
    return _with(restyled, _tables(state, layout)), {name: screens[name] for name in keep}, todo


def review_layout(state: UiState) -> InterruptRequest:
    layout = state["layout"]
    return {
        "kind": "form_confirm", "title": tr("结构确认"), "summary": layout["look"]["idea"], "assetId": None,
        "items": [{"id": screen["id"], "label": f"{screen['name']} {screen['width']:g}×{screen['height']:g}", "meta": {"tag": screen["purpose"]}} for screen in layout["screens"]],
        "options": [
            {"action": "approve", "label": tr("按这个结构绘制"), "style": "primary"},
            {"action": "replan", "label": tr("按意见修改结构"), "style": "secondary", "requiresNote": True},
            {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"itemsLabel": tr("画板"), "layout": layout, "notes": state.get("notices") or []},
    }


def _note(decision: ResumeDecision) -> str:
    return (decision.get("note") or "").strip()


def validate_layout(decision: ResumeDecision, state: UiState) -> None:
    if decision.get("action") != "replan":
        return
    if not _note(decision):
        raise Problem(422, tr("请写下修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    designing.check_rounds(state.get("rounds", 0))


def judge_layout(state: UiState) -> ResumeDecision:
    return {"action": "approve"}


def apply_layout(state: UiState, decision: ResumeDecision) -> dict[str, Any]:
    history = [{"node": "layout", "decision": decision["action"]}]
    if decision["action"] == "replan":
        return {"change": _note(decision), "goto": "layout", "rounds": state.get("rounds", 0) + 1, "history": history}
    return {"goto": "", "history": history}


# --------------------------------------------------------------------------------------------------------- screens
def _wave(state: UiState) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """What can be drawn side by side now, and what waits. The first screen that needs a part draws it, so another one that
    needs it as well waits until it is there."""
    layout, made = state.get("layout"), {part["id"] for part in state["drawn"]["components"]}
    needs = {screen["id"]: set(planning.parts_of(screen)) - made for screen in layout["screens"]} if layout else {}
    now, later, under_way = [], [], set()
    for row in state["todo"]:
        parts = needs.get(row["id"], set())
        if parts & under_way:
            later.append(row)
        else:
            under_way |= parts
            now.append(row)
    return now, later


def _job(state: UiState, row: dict[str, Any]) -> dict[str, Any]:
    """The input of the run of one screen."""
    name, layout, drawn, known = row["id"], state.get("layout"), state["drawn"], state["screens"].get(row["id"], {})
    document = scope.alone(drawn, name)
    there = bool(document["artboards"])
    then = ALWAYS if not there or row.get("opening") else WHEN_WRONG if row.get("change") and not row.get("looking") else NEVER
    job: dict[str, Any] = {
        "request": state["prompt"], "screenId": name, "document": document, "origin": state.get("origin"), "nodes": state.get("nodes") or [], "fixed": _fixed(state, name, there),
        "files": state.get("files") or {}, "pictures": state.get("pictures") or [], "change": row.get("change") or "", "looking": bool(row.get("looking")), "then": then, "earlier": row.get("earlier"),
        "known": (state.get("before") or {}).get("issues") or [], "seen": known.get("seen"), "without": known.get("without") or [], "words": known.get("words", True)}
    if layout:
        screen = next(screen for screen in layout["screens"] if screen["id"] == name)
        job.update(screen=screen, look=layout["look"]["idea"], languages=layout.get("languages") or [], parts=[part for part in layout.get("parts", []) if part["id"] in planning.parts_of(screen)],
                   others=[{key: one[key] for key in ("id", "name", "purpose")} for one in layout["screens"] if one is not screen], beside=_beside(state, name))
    return job


def _fixed(state: UiState, name: str, there: bool) -> dict[str, list[str]]:
    """The names a screen must not give another value: what a person's project shows elsewhere, what other screens of the run
    show, and for a new screen everything there is, because others are drawn with it at the same time."""
    if state.get("origin"):
        return state["fixed"]
    if not there:
        return scope.names(state["drawn"])
    project = scope.names(state["base"])
    return {table: sorted({*names, *project[table]}) for table, names in scope.elsewhere(state["drawn"], name).items()}


def _beside(state: UiState, name: str) -> list[dict[str, str]]:
    names = _names(state)
    done = [{"label": names[other], "path": row["seen"]["previewPath"]} for other, row in state["screens"].items() if other != name and "seen" in row]
    return (done or state.get("samples") or [])[:SAMPLES]


def _names(state: UiState) -> dict[str, str]:
    """Every screen of the run by id, in its order, with what a person calls it."""
    layout = state.get("layout")
    return {row["id"]: row["name"] or row["id"] for row in (layout["screens"] if layout else state["drawn"]["artboards"])}


def wait_screens(state: UiState) -> dict[str, Any]:
    """Has the screens drawn side by side. One that fails leaves the others alone and is named with its reason."""
    now, later = _wave(state)
    if not now:
        return {"goto": ""}
    names = _names(state)
    results = gates.wait_children([{"graph": "screen", "key": row["id"], "title": names[row["id"]], "input": _job(state, row)} for row in now])
    drawn, screens, notices = state["drawn"], dict(state["screens"]), []
    # Whoever stops one of them wants no more to be asked for: those that wait are not begun.
    stopped = {"error": tr("被停止了"), "stopped": True}
    if any(result["status"] == "cancelled" for result in results):
        screens |= {row["id"]: {**screens.get(row["id"], {}), **stopped, "failed": row} for row in later}
        later = []
    for row, result in zip(now, results):
        name, old, out = row["id"], screens.get(row["id"], {}), result["output"]
        if result["status"] != "completed":
            screens[name] = {**old, **(stopped if result["status"] == "cancelled" else {"error": result["error"], "stopped": False}), "failed": row}
            continue
        drawn = out["document"] if state.get("origin") else make.joined(drawn, out["document"], names, in_a_row=bool(state.get("layout")))
        previous = old.get("previousPath") if row.get("looking") else (old.get("seen") or {}).get("previewPath")
        screens[name] = {**{key: out[key] for key in ("seen", "without", "words", "plan")}, "operations": [*old.get("operations", []), *out["operations"]],
                         **({"previousPath": previous} if previous else {})}
        notices += [f"{names[name]}：{said}" for said in out["notices"]]
    if layout := state.get("layout"):
        drawn = _with(drawn, _tables(state, layout))
    return {"drawn": drawn, "screens": screens, "todo": later, "notices": notices, "goto": "wait_screens" if later else ""}


# --------------------------------------------------------------------------------------------------------- confirm
def confirm(state: UiState) -> dict[str, Any]:
    return {}


def _failed(state: UiState) -> list[str]:
    """Screens whose last request did not lead anywhere."""
    return [name for name in _names(state) if "error" in state["screens"][name]]


def _wrong(state: UiState) -> list[str]:
    """Screens on which something keeps a player from reading, reaching or seeing."""
    return [name for name in _names(state) if "seen" in state["screens"][name] and make.failing(state["screens"][name]["seen"])]


def _nothing(state: UiState) -> bool:
    """Whether there is nothing that could be delivered."""
    if state.get("origin"):
        return not any(row.get("operations") for row in state["screens"].values())
    return not state["drawn"]["artboards"]


def _relative(path: str) -> str:
    """Below the folder of the run tree, which the run's file route serves."""
    return Path(path).relative_to(Path(path).parents[3]).as_posix()


def _verdict(row: dict[str, Any]) -> tuple[str, str]:
    """What a person has to know of a screen first, and how it stands."""
    seen = row.get("seen")
    if "error" in row:
        return (tr("没有改成，还是之前的样子：{reason}", reason=row["error"]) if seen else tr("没有画出来：{reason}", reason=row["error"])), "error"
    if bad := make.failing(seen):
        return tr("{n} 处会影响使用：{first}", n=len(bad), first=bad[0]["what"]), "warning"
    rest = [issue for issue in seen["issues"] if not issue["known"]]
    return (tr("没有影响使用的问题，另有 {n} 条提醒", n=len(rest)) if rest else tr("检查通过")), "pending"


def _card(name: str, label: str, row: dict[str, Any]) -> dict[str, Any]:
    said, status = _verdict(row)
    card: dict[str, Any] = {"id": name, "label": label, "status": status, "meta": {"audit": said, "issues": [], "views": []}}
    if seen := row.get("seen"):
        card["imagePath"] = seen["previewPath"]
        card["meta"].update(size=seen["size"].replace("x", "×"), views=[{"label": view["name"], "path": _relative(view["path"])} for view in seen["views"]],
                            issues=[{"what": issue["what"], "level": issue["level"], "at": make.only_at(issue, seen)} for issue in seen["issues"] if not issue["known"]])
    return card


def review_confirm(state: UiState) -> InterruptRequest:
    names, screens, failed, wrong = _names(state), state["screens"], _failed(state), _wrong(state)
    items = [_card(name, label, screens[name]) for name, label in names.items()]
    give_up = {"action": "abort", "label": tr("放弃"), "style": "danger"}
    data = {"issues": [{**issue, "part": item["label"], "from": "check"} for item in items for issue in item["meta"]["issues"]], "notes": state.get("notices") or []}
    if _nothing(state):
        # What went wrong would go wrong again, so it is a person who has it tried once more.
        return {"kind": "gallery_review", "title": tr("这次没有结果"), "summary": items[0]["meta"]["audit"], "assetId": None, "items": items, "personOnly": True, "data": data,
                "options": [{"action": "review", "label": tr("再试一次"), "style": "primary"}, give_up]}
    before = screens[items[0]["id"]].get("previousPath") if len(items) == 1 else None
    again = tr("重画失败的，并让模型再改一轮") if failed and wrong else tr("重新绘制失败的画板") if failed else tr("让模型对照画面再改一轮")
    return {
        "kind": "gallery_review", "title": tr("界面确认"), "assetId": None, "items": items,
        "summary": " · ".join(filter(None, [tr("{n} 个画板", n=len(items)), tr("{n} 个没有完成", n=len(failed)) if failed else "",
                                            tr("{n} 个有影响使用的问题", n=len(wrong)) if wrong else ""])),
        "options": [
            {"action": "approve", "label": tr("放进工程"), "style": "primary"},
            {"action": "revise", "label": tr("按意见修改"), "style": "secondary", "requiresNote": True},
            *([{"action": "review", "label": again, "style": "secondary"}] if failed or wrong else []),
            *([{"action": "replan", "label": tr("改结构"), "style": "secondary", "requiresNote": True}] if state.get("layout") else []),
            give_up],
        "data": {**data, **({"referenceUrl": before, "referenceLabel": tr("修改前")} if before else {})},
    }


def _revised(decision: ResumeDecision, state: UiState) -> dict[str, str]:
    """What a person wants to have changed, by screen. A note without a verdict is about the screen when there is only one."""
    names, said = _names(state), decision.get("itemDecisions") or {}
    unknown = sorted(set(said) - set(names))
    if unknown:
        raise Problem(422, tr("没有画板 {id}", id=", ".join(unknown)), code="UI_ARTBOARD")
    refused = [name for name in names if name in said and said[name].get("accept") is False] or (list(names) if len(names) == 1 else [])
    return {name: (said.get(name, {}).get("note") or "").strip() or _note(decision) for name in refused}


def validate_confirm(decision: ResumeDecision, state: UiState) -> None:
    action = decision.get("action")
    if action not in ("revise", "review", "replan"):
        return
    if action == "revise":
        changes = _revised(decision, state)
        if not changes or not all(changes.values()):
            raise Problem(422, tr("请选出要改的画板，并写下每个要改什么"), code="WORKFLOW_NOTE_REQUIRED")
    if action == "replan" and not _note(decision):
        raise Problem(422, tr("请写下修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    designing.check_rounds(state.get("rounds", 0))


def judge_confirm(state: UiState) -> ResumeDecision:
    """Without a person there is one more round while a screen is not drawn or something on one fails, unless a person stopped
    the drawing. What is left then is kept for the person as doubts."""
    limit = min(ALONE, int(gates.context().policy()["maxRework"]))
    stopped = any(row.get("stopped") for row in state["screens"].values())
    if (_failed(state) or _wrong(state)) and not stopped and not state.get("document") and state.get("rounds", 0) < limit:
        return {"action": "review"}
    return {"action": "approve"}


def _again(state: UiState, decision: ResumeDecision) -> list[dict[str, Any]]:
    if decision["action"] == "revise":
        return [{"id": name, "change": note} for name, note in _revised(decision, state).items()]
    failed = _failed(state)
    return [*(state["screens"][name]["failed"] for name in failed), *({"id": name, "looking": True} for name in _wrong(state) if name not in failed)]


def apply_confirm(state: UiState, decision: ResumeDecision) -> dict[str, Any]:
    action, rounds = decision["action"], state.get("rounds", 0)
    history = [{"node": "confirm", "decision": action}]
    if action == "replan":
        return {"change": _note(decision), "goto": "layout", "rounds": rounds + 1, "history": history}
    if action in ("revise", "review"):
        return {"todo": _again(state, decision), "goto": "wait_screens", "rounds": rounds + 1, "history": history}
    for name, what in left(state):
        gates.context().doubt({"componentId": name, "what": what, "tried": rounds, "nodeId": "confirm"})
    return {"passed": True, "goto": "", "history": history}


def left(state: UiState) -> list[tuple[str, str]]:
    """(screen, what) of everything that is not as it should be."""
    out = []
    for name, label in _names(state).items():
        row = state["screens"].get(name) or {}
        out += [(label, _verdict(row)[0])] if "error" in row else [(label, issue["what"]) for issue in make.failing(row["seen"])] if "seen" in row else []
    return out


def open_pictures(state: UiState) -> list[tuple[str, str]]:
    """(screen, what) of every picture that nobody made yet."""
    return [(label, what) for name, label in _names(state).items() for what in (state["screens"].get(name, {}).get("seen") or {}).get("missing", [])]


# --------------------------------------------------------------------------------------------------------- deliver
def deliver(state: UiState) -> dict[str, Any]:
    """Into the project as it is now, which a person may have worked on meanwhile."""
    ctx: Any = gates.context()
    project, board, only = state.get("projectId"), state.get("artboardId"), state.get("only")

    def put() -> dict[str, Any]:
        open_work.put_document_back(ctx)
        if state.get("origin"):
            return make.change(ctx.store, project, board, state.get("nodes") or [], state["screens"][board]["operations"], state["drawn"], origin=state["origin"],
                               put=open_work.change_document)
        return make.add(ctx.store, {**state["drawn"], "name": state["title"]}, project_id=project, into=only["id"] if only else None, put=open_work.change_document)

    done = ctx.kept(f"deliver:{gates.task_id()}", put)
    for said in done["notices"]:
        ctx.log(said)
    return {"delivered": {"projectId": done["projectId"], "artboardIds": done["artboardIds"]}, "notices": done["notices"]}


def route(state: UiState) -> str | None:
    return state.get("goto") or None
