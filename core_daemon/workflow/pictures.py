"""Pictures that a workflow step has an image model make: who makes them, and another one after one that cannot be used.

Nothing takes the place of a picture that could not be made: the step stops, and running it again asks for the ones that
are missing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .. import media
from ..store import Problem

NOBODY = "default"  # what `media.image_route` answers when nobody can draw


def not_configured(text: str) -> Problem:
    """The stop for a picture nobody can draw."""
    return Problem(422, text, code="IMAGE_GEN_NOT_CONFIGURED")


def drawer(ctx: Any, tasks: Sequence[str], nobody: Problem, cli: str | None = None) -> str:
    """Who draws `tasks`: the channel chosen now. Stops with `nobody` when there is none and a picture is still missing."""
    found = media.image_route(ctx.store, cli=cli)
    if found == NOBODY and any(media.made(ctx, task) is None for task in tasks):
        raise nobody
    return found


def task_for(ctx: Any, name: str) -> str:
    """The key the picture `name` is asked for under: a new one after each picture that came back and could not be used."""
    number = 0
    while ctx.marked(f"refused:{name}:{number}"):
        number += 1
    return f"{name}:{number}"


def refuse(ctx: Any, task: str) -> None:
    """The picture cannot be used. Running the step again asks for a new one instead of opening it once more."""
    ctx.mark("refused:" + task)
