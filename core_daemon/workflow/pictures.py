"""Pictures that a workflow step has an image model make: who makes them, and what an earlier try of the step left behind.

Nothing takes the place of a picture that could not be made: the step stops, and running it again goes on from there.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

from .. import media
from ..i18n import tr
from ..store import Problem
from . import gates

NOBODY = "default"  # what `media.image_route` answers when nobody can draw
_CHANNEL = "media-channel"  # under which a run notes whom it asked last


def not_configured(text: str) -> Problem:
    """The stop for a picture nobody can draw."""
    return Problem(422, text, code="IMAGE_GEN_NOT_CONFIGURED")


def channel(ctx: Any, tasks: Sequence[str] = (), cli: str | None = None) -> str:
    """Who draws now. Whoever may already have made one of these pictures stays: another one would draw, and charge for, that
    picture again."""
    found = (ctx.records.once_get(ctx.run_id, _CHANNEL) or {}).get("value")
    if found and any(media.asked(ctx, found, task) for task in tasks):
        return found
    return media.image_route(ctx.store, cli=cli)


def settled(ctx: Any, tasks: Sequence[str], who: Callable[[], str], nobody: Callable[[], Problem], cut_off: Callable[[int], str]) -> str:
    """Who draws `tasks`, with nothing left open: stops when nobody can, and asks the person before a request that was cut off,
    and may have been billed, is sent once more. One question covers all of them. `cut_off` words it for their number."""
    drawer = who()
    if drawer == NOBODY:
        raise nobody()
    unsure = [task for task in tasks if media.lost(ctx, drawer, task)]
    for number in itertools.count() if unsure else ():
        gates.ask_person({
            "kind": "form_confirm", "title": tr("上次出图中断"), "personOnly": True, "items": [], "assetId": None,
            "summary": cut_off(len(unsure)),
            "options": [{"action": "approve", "label": tr("重新画"), "style": "primary"},
                        {"action": "abort", "label": tr("停止"), "style": "danger"}],
        })
        used = f"redraw:{gates.task_id()}:{number}"
        if ctx.marked(used):
            continue  # LangGraph gives this step its earlier answers again, and that one was about another request
        ctx.mark(used)
        for task in unsure:
            media.forget(ctx, drawer, task)
        drawer = who()  # those pictures tie the run to nobody any more
        if drawer == NOBODY:
            raise nobody()
        break
    ctx.records.once_done(ctx.run_id, _CHANNEL, drawer)
    return drawer


def task_for(ctx: Any, name: str) -> str:
    """The key the picture `name` is asked for under: a new one after each picture that came back and could not be used."""
    number = 0
    while ctx.marked(f"refused:{name}:{number}"):
        number += 1
    return f"{name}:{number}"


def refuse(ctx: Any, task: str) -> None:
    """The picture cannot be used. Running the step again asks for a new one instead of opening it once more."""
    ctx.mark("refused:" + task)
