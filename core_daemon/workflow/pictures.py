"""Pictures that a workflow step has an image model make, for the steps that do not call `ai/pictures.py` themselves yet.

Nothing takes the place of a picture that could not be made: the step stops, and running it again asks for the ones that
are missing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .. import media
from ..ai import pictures
from ..store import Problem

NOBODY = "default"  # what `media.image_route` answers when nobody can draw


def not_configured(text: str) -> Problem:
    """The stop for a picture nobody can draw."""
    return Problem(422, text, code="IMAGE_GEN_NOT_CONFIGURED")


def somebody_draws(ctx: Any) -> bool:
    """Whether there is an image channel or an agent program to ask for a picture. Whether the program can draw is known
    once it was asked."""
    return media.image_route(ctx.store, cli=ctx.program) != NOBODY


def need(ctx: Any, tasks: Sequence[str], nobody: Problem) -> None:
    """Stops with `nobody` when there is nobody to ask and one of the pictures `tasks` is still missing."""
    if any(media.made(ctx, pictures.task_for(ctx, task)) is None for task in tasks) and not somebody_draws(ctx):
        raise nobody


def draw(ctx: Any, prompt: str, refs: Sequence[Any], task: str, check: Callable[[Path], Any] = lambda path: None) -> dict[str, Any]:
    """`media.image` for a step: without an image channel, the agent program this run works with is asked. `checked` in the answer: what
    `check` made of the picture. One it refuses is drawn anew, as `ai.draw` says."""
    made, checked = pictures.usable(
        ctx, task, lambda name: media.image(ctx, prompt, refs, name), lambda made: check(Path(made["path"])))
    return {**made, "checked": checked}


def warn(ctx: Any, task: str, warning: str | None, **where: Any) -> None:
    """Has the page of a run mention that the picture `task` came out smaller than asked for. Whether it already does is read
    from the page itself: going back to a step takes its notes away, but the step uses the same picture again."""
    picture = {"picture": task}
    if warning and all(known.get("anchor") != picture for known in ctx.records.doubts(ctx.root_run_id)):
        ctx.doubt({"what": warning, "anchor": picture, **where})


task_for = pictures.task_for
refuse = pictures.refuse
