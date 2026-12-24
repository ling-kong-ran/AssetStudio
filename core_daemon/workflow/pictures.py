"""Pictures that a workflow step has an image model make: who makes them, and another one after one that cannot be used.

Nothing takes the place of a picture that could not be made: the step stops, and running it again asks for the ones that
are missing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .. import media
from ..store import Problem
from .model3d import agent_step

NOBODY = "default"  # what `media.image_route` answers when nobody can draw


def not_configured(text: str) -> Problem:
    """The stop for a picture nobody can draw."""
    return Problem(422, text, code="IMAGE_GEN_NOT_CONFIGURED")


def somebody_draws(ctx: Any) -> bool:
    """Whether there is an image channel or an agent program to ask for a picture. Whether the program can draw is known
    once it was asked."""
    return media.image_route(ctx.store, cli=agent_step.run_input(ctx).get("cli")) != NOBODY


def need(ctx: Any, tasks: Sequence[str], nobody: Problem) -> None:
    """Stops with `nobody` when there is nobody to ask and one of the pictures `tasks` is still missing."""
    if any(media.made(ctx, task) is None for task in tasks) and not somebody_draws(ctx):
        raise nobody


def draw(ctx: Any, prompt: str, refs: Sequence[Any], task: str) -> dict[str, Any]:
    """`media.image` for a step: without an image channel, the agent program this run works with is asked."""
    return media.image(ctx, prompt, refs, task, cli=agent_step.run_input(ctx).get("cli"))


def task_for(ctx: Any, name: str) -> str:
    """The key `name` is asked for under: a new one after each picture or answer that came back and could not be used."""
    number = 0
    while ctx.marked(f"refused:{name}:{number}"):
        number += 1
    return f"{name}:{number}"


def refuse(ctx: Any, task: str) -> None:
    """What came back cannot be used. Running the step again asks for a new one instead of taking it once more."""
    ctx.mark("refused:" + task)
