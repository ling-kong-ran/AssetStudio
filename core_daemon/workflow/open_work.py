"""What a step changed in the work the person has open, and how that is taken back before the step is done again.

The window of the app keeps every state its scene and its effects were in, and with each the command that led to it. So a run keeps no
copy: only which commands were its own and where the window stood before them. An interface document has no such history in the library:
the run keeps the document as it was and as the step left it. Both lie in the folder of the run. What the person has done since is
never taken back: then the step stops and says so.
"""

from __future__ import annotations

import itertools
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .. import turn_work, ui_vector
from ..i18n import tr
from ..shared_files import read_text, write_text
from ..store import Problem, Store
from . import gates

PLACES = ("scene", "vfx")  # the window has two pieces of work open, each with a history of its own
WINDOW_WAIT_S = 20.0


def _changed() -> Problem:
    return Problem(409, tr("上一次做这一步时改过打开的内容，之后你又改过它。重做要先退回上一次改动之前，这会丢掉你的改动，所以停在这里。"
                           "可以在窗口里撤销，直到你后来的改动都退回，再点继续；想保留现在的样子，就不要重做这一步，重新提一次要求。"),
                   code="WORKSPACE_CHANGED")


# ---------------------------------------------------------------- the window


def _ask(ctx: Any, command: dict[str, Any], ident: str = "", **paid: Any) -> dict[str, Any]:
    """The window's answer. Problem when no window is open. `ident`: the id the command gets; `paid`: see `Store.submit`."""
    ident = ident or uuid.uuid4().hex
    job = ctx.store.submit(ident, command, **paid)
    deadline = time.monotonic() + WINDOW_WAIT_S
    try:
        while job["status"] in ("queued", "dispatched") and time.monotonic() < deadline:
            ctx.check_cancelled()
            time.sleep(0.2)
            job = ctx.store.job(ident)
    finally:  # also after a stop: nobody reads the answer any more
        ctx.store.withdraw(ident, "no window took it")
    result = job.get("result") or {}
    if "revision" not in result and not result.get("ok"):
        raise Problem(409, result.get("error") or tr("读不到打开的工作区，请先打开 AssetStudio 窗口"), code="WORKSPACE_UNREAD")
    return result


def answer(ctx: Any, command: dict[str, Any], ident: str = "", **paid: Any) -> Any:
    """What the window gives for a command it could carry out. The rest as in `_ask`."""
    result = _ask(ctx, command, ident, **paid)
    if not result["ok"]:
        raise Problem(409, result["error"], code="WORKSPACE_UNREAD")
    return result.get("data")


def read(ctx: Any, place: str) -> dict[str, Any]:
    """What is open in the app window: only the window has it."""
    return answer(ctx, {"type": "workspace.read", "target": place})


def change(ctx: Any, command: dict[str, Any], **paid: Any) -> None:
    """The step itself changes something in the window, without a session. It has called `put_back` before."""
    ident = uuid.uuid4().hex
    begin(ctx, ident, command["target"], ident)  # before it is sent: the app can end while it is under way
    answer(ctx, command, ident, **paid)


def _file(ctx: Any) -> Path:
    return ctx.run_dir / "open_work.json"


def _tries(ctx: Any) -> list[dict[str, Any]]:
    """The turns that worked in the window, the oldest first: {turn, before: {place: revision}, commands: [id]}."""
    return json.loads(read_text(_file(ctx))) if _file(ctx).is_file() else []


def _save(ctx: Any, tries: list[dict[str, Any]]) -> None:
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    write_text(_file(ctx), json.dumps(tries))


def begin(ctx: Any, turn_id: str, place: str, *commands: str) -> None:
    """Before the first session of a turn that works in `place` most of all. One that goes on has begun already. `commands`: the ids
    of those it is known to send."""
    tries = _tries(ctx)
    if all(row["turn"] != turn_id for row in tries):
        places = sorted(PLACES, key=lambda name: name != place)
        _save(ctx, [*tries, {"turn": turn_id, "before": {name: read(ctx, name)["currentRevision"] for name in places}, "commands": list(commands)}])


def end(ctx: Any, turn_id: str) -> None:
    """After every session of the turn. The person can delete its record, and with it what it says about its commands."""
    tries = _tries(ctx)
    for row in tries:
        if row["turn"] == turn_id:
            row["commands"] = sorted(_commands(ctx, row))
    _save(ctx, tries)


def _commands(ctx: Any, row: dict[str, Any]) -> set[str]:
    return {*row["commands"], *turn_work.of(ctx.store, row["turn"], "command")}


def put_back(ctx: Any, stays: str | None, turn_id: str | None = None) -> None:
    """Take back what the turns after `stays` changed in the window, of all when it is None, but not of `turn_id`, which goes on.

    Called by every step that reads or changes the window. After the first way through there is nothing to do. Problem when the person
    has changed something on top of it."""
    tries = _tries(ctx)
    kept = [row["turn"] for row in tries].index(stays) + 1 if stays else 0
    gone = [row for row in tries[kept:] if row["turn"] != turn_id]
    if not gone:
        return
    if commands := set().union(*(_commands(ctx, row) for row in gone)):
        for place, before in gone[0]["before"].items():
            while not _took_back(ctx, place, before, commands):
                ctx.check_cancelled()
    _save(ctx, [row for row in tries if row not in gone])


def _took_back(ctx: Any, place: str, before: str, commands: set[str]) -> bool:
    """False when the window went on to something else in between."""
    seen = read(ctx, place)
    rows = {row["id"]: row for row in seen["revisions"]}

    def ours(ident: str) -> bool:
        row = rows[ident]
        while row.get("follows"):  # the window made it because of the one before it
            row = rows[row["parentId"]]
        return row.get("requestId") in commands

    head = seen["currentRevision"]
    way = [head]
    while parent := rows[way[-1]]["parentId"]:
        way.append(parent)
    way = list(itertools.dropwhile(ours, way))
    if any(map(ours, way)):
        raise _changed()
    target = way[0]
    if before in rows and before not in way and target in _left_at(ctx, commands):
        target = before  # the agent itself had gone back to a state from before its turn
    if target == head:
        return True
    result = _ask(ctx, {"type": "history.checkout", "target": place, "revisionId": target, "expectedRevision": head})
    if not result["ok"] and result["code"] != "CONFLICT":
        raise Problem(409, tr("没能把打开的内容退回上一次改动之前：{reason}", reason=result["error"]), code="WORKSPACE_CHANGED")
    if result["ok"]:
        ctx.log(tr("打开的内容已退回上一次做这一步之前的样子"))
    return result["ok"]


def _left_at(ctx: Any, commands: set[str]) -> set[str]:
    """Where the window stood after each of these commands. A state that none of them made is one they went back to."""
    found = set()
    for ident in commands:
        try:
            result = ctx.store.job(ident)["result"] or {}
        except Problem as exc:
            if exc.status != 404:  # the app ended before the command was sent
                raise
            continue
        if result.get("ok"):
            found.add(result["revision"])
    return found


# ---------------------------------------------------------------- an interface document


def _document(ctx: Any) -> Path:
    return ctx.run_dir / "open_document.json"


def change_document(store: Store, project_id: str, change: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    """`ui_vector.change_document` for the running step."""
    ctx: Any = gates.context()

    def kept(now: dict[str, Any]) -> dict[str, Any]:
        after = change(now)
        ctx.run_dir.mkdir(parents=True, exist_ok=True)
        write_text(_document(ctx), json.dumps({"before": now, "after": after}, ensure_ascii=False))
        return after

    return ui_vector.change_document(store, project_id, kept)


def put_document_back(ctx: Any) -> None:
    """Take back what this run changed in a document. For every step that reads or changes it. Problem when the person went on with it."""
    if not _document(ctx).is_file():
        return
    try:
        if not ui_vector.take_back(ctx.store, **json.loads(read_text(_document(ctx)))):
            raise _changed()
    except Problem as exc:
        if exc.status != 404:  # the document is gone, and what was done to it as well
            raise
    _document(ctx).unlink()
