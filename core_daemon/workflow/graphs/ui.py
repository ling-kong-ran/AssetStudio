"""The interface workshop's input box: screens from words and pictures, or a change of the artboard that is selected.

The model lays the screens out and draws each of them in a run of its own; the program checks that nothing of the layout is
missing, draws and measures; the model looks at every new screen once; a person confirms them together."""

from __future__ import annotations

import functools
from typing import Any

from ... import planner, ui_vector
from ...i18n import tr
from ...store import Problem
from ...ui_design import make, schema
from ...ui_design.tree import walk
from .. import inputs, registry
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition
from ..ui_steps import screen, steps

STAGES = (StageSpec("layout", tr("结构")), StageSpec("draw", tr("绘制")), StageSpec("look", tr("预览与确认")), StageSpec("deliver", tr("入库")))
INPUT = frozenset({"prompt", "attachments", "context", "name", "document"})
WORKED_OUT = frozenset({"pictures", "referencesPath", "projectId", "artboardId", "nodes"})
CONTEXT = frozenset({"projectId"})
OF_THE_SELECTED_ONE = frozenset({"artboardId", "artboardName", "nodeIds"})

NODES = (
    NodeSpec(id="open", label=tr("读取界面稿"), stage="layout", fn=steps.read_project, next="layout", route=steps.route, routes=("wait_screens",),
             saves=tr("工程里已有的样式、组件和画面"), redo=tr("重新读取"), writes=("base", "files")),
    NodeSpec(id="layout", label=tr("规划界面结构"), stage="layout", by="ai", fn=steps.lay_out, next="wait_screens", review=steps.review_layout, judge=steps.judge_layout,
             apply=steps.apply_layout, route=steps.route, routes=("layout",), validate_decision=steps.validate_layout, saves=tr("画板、区域和元素，以及共用的样式"),
             redo=tr("重新规划"), guided=True, skills=(steps.planning.GUIDE,), reads=("base",), writes=("layout", "drawn", "screens", "todo")),
    NodeSpec(id="wait_screens", label=tr("等待画板完成"), stage="draw", hidden=True, fn=steps.wait_screens, next="confirm", route=steps.route, routes=("wait_screens",),
             reads=("drawn", "screens", "todo"), writes=("drawn", "screens")),
    NodeSpec(id="confirm", label=tr("界面确认"), stage="look", fn=steps.confirm, next="deliver", review=steps.review_confirm, judge=steps.judge_confirm, apply=steps.apply_confirm,
             route=steps.route, routes=("layout", "wait_screens"), validate_decision=steps.validate_confirm, saves=tr("确认的画板"), redo=tr("按意见修改画板"),
             reads=("drawn", "screens"), writes=("passed",)),
    NodeSpec(id="deliver", label=tr("放进工程"), stage="deliver", fn=steps.deliver, saves=tr("工程里可编辑的画板，可以一步撤销"), redo=tr("重新放入"),
             reads=("drawn", "screens"), writes=("delivered",)),
)
SCREEN = (
    NodeSpec(id="draw", label=tr("绘制画板"), stage="draw", by="ai", fn=screen.draw, next="check", route=screen.route, routes=("__end__",),
             saves=tr("可编辑的画板"), redo=tr("重新绘制"), guided=True, skills=(screen.planning.GUIDE,), writes=("document",)),
    NodeSpec(id="check", label=tr("截图与检查"), stage="draw", fn=screen.check, next="__end__", route=screen.route, routes=("draw", "__end__"),
             saves=tr("各个尺寸的画面和检查结果"), redo=tr("重新检查"), reads=("document",), writes=("seen",)),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _context(store, raw: Any, edit: bool) -> dict[str, Any]:
    allowed = CONTEXT | (OF_THE_SELECTED_ONE if edit else frozenset())
    if raw is not None and (not isinstance(raw, dict) or set(raw) - allowed):
        raise _fail(tr("输入框附带的信息无效，可以有：{names}", names=", ".join(sorted(allowed))))
    context = {key: value for key, value in (raw or {}).items() if value not in (None, "", [])}
    for key in ("projectId", "artboardId") if edit else ():
        if key not in context:
            raise _fail(tr("没有说明要修改哪一个：缺少 {key}", key=key))
    project, board_id, nodes = context.get("projectId"), context.get("artboardId"), context.get("nodeIds") or []
    if project is not None:
        document = ui_vector.load_document(store, str(project))
        if board_id is not None:
            board = next((board for board in document["artboards"] if board["id"] == board_id), None)
            if board is None:
                raise Problem(404, tr("没有画板 {id}", id=str(board_id)), code="UI_ARTBOARD")
            there = {node["id"] for node in walk(board["root"])} - {board["root"]["id"]}
            if not isinstance(nodes, list) or not all(isinstance(name, str) and name in there for name in nodes):
                raise _fail(tr("画板 {id} 里没有选中的图层：{nodes}", id=board["id"], nodes=", ".join(str(name) for name in nodes if name not in there) if isinstance(nodes, list) else str(nodes)))
    return {"context": context, "projectId": project, "artboardId": board_id, "nodes": nodes}


def prepare(edit: bool, store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    from ...references import workshop_pictures

    completed = inputs.is_completed(raw, INPUT, WORKED_OUT)
    pictures = inputs.kept_pictures(store, raw["pictures"]) if completed else workshop_pictures(store, raw.get("attachments"))
    document, name = raw.get("document"), raw.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise _fail(tr("{field} 必须是非空字符串。", field="name"))
    if document is not None:
        if edit:
            raise _fail(tr("自带界面文档时不能同时修改已有画板"))
        found = schema.problems(document)
        if found or not document["artboards"]:
            raise _fail(tr("界面文档不符合格式：{problem}", problem="；".join(map(str, found[:20])) or tr("至少需要一个画板")))
        document = {**make.empty(), **document}
    try:
        # A reference says what is wanted as well as words do, and a document is there already.
        optional = document is not None or bool(pictures) and not edit
        prompt = "" if optional and not str(raw.get("prompt") or "").strip() else planner.validate_prompt(raw.get("prompt"))
    except planner.PlannerValidationError as exc:
        raise _fail(exc.user_message) from exc
    return {"prompt": prompt, "name": name.strip()[:60] if name else None, "pictures": pictures, "referencesPath": inputs.overview(store, pictures),
            **({"document": document} if document is not None else {}), **_context(store, raw.get("context"), edit)}


def digest(state: State) -> dict[str, Any]:
    made, screens = state.get("delivered") or {}, state.get("screens") or {}
    boards, project = made.get("artboardIds") or [], made.get("projectId")
    failed = [f"{name}：{what}" for name, what in steps.left(state)] if screens else []
    said = [f"{name}：{issue}" for name, row in screens.items() for issue in (row.get("seen") or {}).get("missing", [])]
    summary = tr("{n} 个画板已放进工程", n=len(boards)) if boards else tr("没有画板放进工程")
    passed = bool(boards) and not failed
    return {"assetId": None, "resultId": f"{project}/{boards[0]}" if boards else None, "projectId": project, "artboardId": boards[0] if boards else None, "artboardIds": boards,
            "passed": passed, "summary": summary, "issues": [*failed, *(one for one in said if one not in failed)], "notices": state.get("notices") or [],
            **({} if passed else {"reasons": [*([] if boards else [summary]), *failed][:3]})}


def _define(ident: str, label: str, summary: str, *, edit: bool) -> WorkflowDefinition:
    return WorkflowDefinition(
        id=ident, domain="ui", starts="edit" if edit else "prompt", target="artboardId" if edit else None, default=True, label=label, summary=summary,
        version=2, input_since=2,  # an agent worked with the tools before, on another input
        options={} if edit else {"context": '{"projectId": id of the interface document the screens go into, the part of resultId before the slash}; without it they become a new document'},
        graphs={"main": GraphSpec(name="main", state=steps.UiState, entry="open", nodes=NODES),
                "screen": GraphSpec(name="screen", state=screen.ScreenState, entry="draw", nodes=SCREEN, enters=("check",), enter=screen.first, output=screen.handed,
                                    parent_node="wait_screens")},
        stages=STAGES, key_stops=frozenset({"confirm"}), every_stops=frozenset({"layout", "confirm"}), needs=(("agentCli", "dialogueModel"),),
        prepare=functools.partial(prepare, edit), digest=digest)


for _definition in (
    _define("ui.make", tr("设计界面"), tr("按文字或图片设计一个或几个画板，放进打开的界面稿，每个元素都能继续编辑"), edit=False),
    _define("ui.edit", tr("修改界面"), tr("在选中的画板或图层上修改，没提到的部分保持原样"), edit=True),
):
    registry.register(_definition)
