"""Pictures that a workflow step has an image model make: who makes them, and what an earlier try of the step left behind.

Nothing takes the place of a picture that could not be made: the step stops, and running it again goes on from there.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

from .. import ai_keys, media
from ..i18n import tr
from ..store import Problem
from . import gates

NOBODY = "default"  # what `media.image_route` answers when nobody can draw
_CHANNEL = "media-channel"  # under which a run notes whom it asked last


def not_configured(text: str) -> Problem:
    """The stop for a picture nobody can draw."""
    return Problem(422, text, code="IMAGE_GEN_NOT_CONFIGURED")


def settled(ctx: Any, tasks: Sequence[str], nobody: Problem, cut_off: Callable[[int], str], cli: str | None = None) -> str:
    """Who draws `tasks`: the channel chosen now. Stops with `nobody` when there is none. A request that was cut off, or that
    the channel asked before still has, may have been billed, so the person is asked before those pictures are asked for once
    more. One question covers all of them; `cut_off` words it for their number. It comes again while another channel than the
    chosen one has the request and the person wants to go on with it."""
    tasks = [task for task in tasks if media.made(ctx, task) is None]
    for number in itertools.count():
        drawer = media.image_route(ctx.store, cli=cli)  # again after each answer: the person may have switched back
        if not tasks:
            return drawer
        if drawer == NOBODY:
            raise nobody
        before = (ctx.records.once_get(ctx.run_id, _CHANNEL) or {}).get("value") or drawer
        lost = [task for task in tasks if media.lost(ctx, before, task)]
        kept = [task for task in tasks if before != drawer and task not in lost and media.asked(ctx, before, task)]
        if not lost and not kept:
            break
        text = cut_off(len(lost) + len(kept))
        options = [{"action": "approve", "label": tr("重新画"), "style": "primary"},
                   {"action": "abort", "label": tr("停止"), "style": "danger"}]
        if kept:
            text += "\n" + tr("上次的请求还在 {before}，现在选的是 {now}。「重新画」改用 {now}；想接着取回原来的图，请在「AI 渠道」换回 {before}，再点「已换回，接着取」。",
                              before=_name(ctx, before), now=_name(ctx, drawer))
            options.insert(1, {"action": "retain", "label": tr("已换回，接着取"), "style": "secondary"})
        answer = gates.ask_person({
            "kind": "form_confirm", "title": tr("上次出图中断"), "personOnly": True, "items": [], "assetId": None,
            "summary": text, "options": options,
        })
        used = f"redraw:{gates.task_id()}:{number}"
        # LangGraph gives this step its earlier answers again, and one that was used was about another request.
        if answer["action"] == "retain" or ctx.marked(used):
            continue
        ctx.mark(used)
        for task in (*lost, *kept):
            media.forget(ctx, before, task)
        break
    ctx.records.once_done(ctx.run_id, _CHANNEL, drawer)
    return drawer


def _name(ctx: Any, drawer: str) -> str:
    """What the settings call it."""
    names = {"google_flow": "Google Flow", "codex_image": "Codex"}
    return names[drawer] if drawer in names else ai_keys.get_active_image_config(ctx.store)["name"]


def task_for(ctx: Any, name: str) -> str:
    """The key the picture `name` is asked for under: a new one after each picture that came back and could not be used."""
    number = 0
    while ctx.marked(f"refused:{name}:{number}"):
        number += 1
    return f"{name}:{number}"


def refuse(ctx: Any, task: str) -> None:
    """The picture cannot be used. Running the step again asks for a new one instead of opening it once more."""
    ctx.mark("refused:" + task)
