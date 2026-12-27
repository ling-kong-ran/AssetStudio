"""What an effect will look like, drawn before anything of it is designed: a model says which moments are drawn, an image model draws them,
and once the person has looked at them they are what the effect is built after.

Nothing here says what an effect should look like. Whoever writes and whoever paints hear what the pictures are for and how they are read.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .. import ai, designing
from ..formats import SpecError, check, number, rows, text, words

MOMENTS = rows(dict(seconds=number(0, math.inf, "the moment it shows, counted from the beginning of the effect", "s"),
                    prompt=text(None, "what the picture shows, for whoever draws it")), None, "one or more, in any order")


def moments(store: Any, request: str, *, category: str | None, color: str | None, on_call: Any = None) -> list[dict[str, Any]]:
    """Which moments of the effect are drawn, and what each picture shows."""
    asked = "\n".join([
        "A real-time game effect is going to be made after the request below. Before that it is drawn. Say which pictures are drawn. "
        "Answer with one JSON object and nothing else. Use no tools, files or commands.",
        '{"pictures": ' + words(MOMENTS, 1) + "}",
        "An image model draws each picture from its `prompt`, which is all it is told. It draws the first one of the list first and sees "
        "it while it draws the others, so that all of them show the same effect.",
        "A person looks at the pictures and says what has to change in them. Then the effect is designed after the pictures and the request: "
        "which parts it has, their outline, material, light and dark, colour, and how they come and go between the moments that were drawn. "
        "Its textures can be painted after places in the pictures. Whatever a picture shows that is not the effect is not built.",
        "A category or mainColour that is not null is fixed by the user.",
        *designing.task({"request": request, "category": category, "mainColour": color}),
    ])
    return designing.ask(store, asked, _checked, on_call=on_call)[0]


def _checked(raw: Any) -> tuple[list[dict[str, Any]] | None, list[SpecError]]:
    if not isinstance(raw, dict) or set(raw) != {"pictures"}:
        return None, [SpecError("answer", "需要且只能有 pictures")]
    try:
        check(raw["pictures"], MOMENTS, "pictures", dict(null=False))
    except SpecError as exc:
        return None, [exc]
    return raw["pictures"], []


def draw(ctx: Any, one: dict[str, Any], *, task: str, first: dict[str, Any] | None = None, so_far: str | None = None, change: str = "") -> ai.Picture:
    """The picture of one moment. `first`: the picture the others follow. `so_far`: how this one looked before the person asked for `change`."""
    said, shown = [one["prompt"], "The picture shows one moment of a game effect, which is then built after it in a game engine."], []
    if first is not None:
        shown.append(Path(first["path"]))
        said.append(f"Reference {len(shown)} is the same effect at {first['seconds']:g} s, this picture is the effect at {one['seconds']:g} s.")
    if so_far is not None:
        shown.append(Path(so_far))
        said.append(f"Reference {len(shown)} is this picture as it was drawn before.")
    if change:
        said.append(f"The person wants this changed: {change}")
    return ai.draw(ctx, " ".join(said), task=task, references=shown)
