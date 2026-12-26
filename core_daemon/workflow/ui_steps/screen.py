"""One screen in a run of its own: draw it or carry out a change, look at it and measure it, and let the model look once.

A person never confirms here: that happens in the run the screen belongs to, for all screens together (steps.py)."""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from ... import designing
from ...i18n import tr
from ...input_checks import InputError
from ...store import Problem
from ...ui_design import design as planning, make
from ...ui_design.scope import Scope
from .. import gates
from ..types import said_once

# When the model looks at the screen once more after it was drawn or changed.
ALWAYS, WHEN_WRONG, NEVER = "always", "when_wrong", "never"


class ScreenState(TypedDict, total=False):
    # Input
    request: str
    screenId: str
    screen: dict[str, Any] | None    # its layout; None for an artboard that came from somewhere else
    look: str                        # the idea all screens follow
    parts: list[dict[str, Any]]
    others: list[dict[str, Any]]     # {"id", "name", "purpose"} of the other screens
    languages: list[str]
    document: dict[str, Any]         # what there is to draw with, and the artboard once it is drawn
    origin: dict[str, Any] | None    # the artboard of a person that is changed: what the limits are measured against
    nodes: list[str]                 # only these may change
    fixed: dict[str, list[str]]      # entries and components that show elsewhere too
    files: dict[str, dict[str, Any]]
    pictures: list[dict[str, Any]]   # references: {"path", "seconds"}
    beside: list[dict[str, str]]     # {"label", "path"}: finished screens this one stands beside
    change: str                      # what a person asked for
    earlier: str | None              # the picture of this screen before its layout changed
    known: list[dict[str, Any]]      # issues that were there before this work
    without: list[str]               # elements of the layout a person had taken away
    words: bool                      # the texts are still those of the layout
    looking: bool                    # the next request is a look at what is there
    then: str                        # ALWAYS, WHEN_WRONG or NEVER
    seen: dict[str, Any] | None      # pictures and measurements of the artboard
    # Progress
    operations: Annotated[list[dict[str, Any]], operator.add]
    plan: dict[str, Any]
    goto: str
    notices: Annotated[list[str], said_once]


def first(state: ScreenState) -> str | None:
    """Where a screen begins: one with nothing to do is only drawn as a picture and measured."""
    return "check" if state["document"]["artboards"] and not (state.get("change") or state.get("looking")) else None


def _beside(state: ScreenState) -> list[designing.Picture]:
    return [designing.Picture(f"SCREEN {row['label']}", Path(row["path"]).read_bytes()) for row in state.get("beside") or []]


def _earlier(state: ScreenState) -> designing.Picture | None:
    path = state.get("earlier")
    return designing.Picture("EARLIER DRAWING", Path(path).read_bytes()) if path else None


def draw(state: ScreenState) -> dict[str, Any]:
    ctx: Any = gates.context()
    document, looking = state["document"], bool(state.get("looking"))
    new = not document["artboards"]
    said = tr("正在绘制画板") if new else tr("模型正在对照画面检查这个画板") if looking else tr("正在按意见修改画板")

    def asked(attempt: int) -> None:
        ctx.check_cancelled()
        ctx.log(tr("方案有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt) if attempt else said)

    references = designing.references(state.get("pictures") or [])
    common: dict[str, Any] = {"others": state.get("others") or [], "files_": state.get("files"), "on_call": asked}
    if new:
        result = planning.draw(ctx.store, state["request"], state["screen"], state["look"], document=document, parts=state.get("parts") or [], languages=state.get("languages") or [],
                               change=state.get("change") or "", earlier=_earlier(state), pictures=[*references, *_beside(state)], **common)
        return {"document": result["document"], "change": "", "plan": _plan(result), "goto": "", "notices": result["notices"]}
    limits = Scope(tuple(state.get("nodes") or ()), state.get("fixed") or {}, frame=bool(state.get("screen")))
    try:
        result = planning.alter(
            ctx.store, state["request"], document, state.get("change") or "", looking=looking, limits=limits, origin=state.get("origin"), screen=state.get("screen"),
            look=state.get("look") or "", without=state.get("without") or [], words=state.get("words", True), found=make.measured(state["seen"]),
            pictures=[*make.pictures(state["seen"]), *references], **common)
    except (InputError, Problem) as exc:
        if not looking:
            raise
        # The screen is drawn and measured already. That the model could not look at it again is said, and does not cost it.
        notice = tr("模型没能对照画面再改一次，保留改之前的样子：{reason}", reason=exc.user_message if isinstance(exc, InputError) else str(exc))
        ctx.log(notice)
        return {"goto": "__end__", "notices": [notice]}
    told = {"plan": _plan(result), "notices": result["notices"]}
    if result["kept"]:
        ctx.log(tr("模型看过画面，没有需要改的"))
        return {**told, "goto": "__end__"}
    return {**told, "document": result["document"], "operations": result["operations"], "without": result["without"], "goto": "", **({} if looking else {"words": False})}


def _plan(result: dict[str, Any]) -> dict[str, Any]:
    return {key: result[key] for key in ("planner", "model", "skill", "calls")}


def check(state: ScreenState) -> dict[str, Any]:
    ctx: Any = gates.context()
    seen = make.shown(ctx.store, state["document"], state["screenId"], ctx.new_dir(), known=state.get("known") or [], check_cancelled=ctx.check_cancelled)
    for issue in seen["issues"]:
        ctx.log(issue["what"])
    if state["then"] == ALWAYS or state["then"] == WHEN_WRONG and make.failing(seen):
        return {"seen": seen, "looking": True, "then": NEVER, "goto": "draw"}
    return {"seen": seen, "goto": "__end__"}


def route(state: ScreenState) -> str | None:
    return state.get("goto") or None


def handed(state: ScreenState) -> dict[str, Any]:
    """What the run of all screens takes over."""
    return {"document": state["document"], "operations": state.get("operations") or [], "seen": state["seen"], "without": state.get("without") or [],
            "words": state.get("words", True), "plan": state.get("plan") or {}, "previewPath": state["seen"]["previewPath"], "notices": state.get("notices") or []}
