"""Have an image model draw a turnaround sheet from one concept.

An agent with its own image tool draws the sheet itself and hands it over as sheet_path instead.
Nothing takes the place of the drawings: when nobody can draw them, the work stops here.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from . import ai
from .i18n import tr
from .store import Problem


def same_picture(a, b):
    with Image.open(a) as first, Image.open(b) as second:
        return first.size == second.size and first.convert("RGBA").tobytes() == second.convert("RGBA").tobytes()


def missing(store) -> str | None:
    """What a person reads while nobody can draw the views, in advance and in the panel of a job; None when there is somebody to ask."""
    why = ai.who(ai.here(store)).missing.get("draws")
    if why and why.code == "IMAGE_GEN_NOT_CONFIGURED":
        return tr("没有可用的生图渠道。如果 Agent 自己也不能画图，建模会停在画四视图这一步：请在「AI 渠道」配置生图渠道，或把画好的四视图交给 Agent，然后继续。")
    return why and str(why)


def _failed(reason) -> str:
    return tr("四视图没有画出来：{reason}", reason=reason)


def draw(store, concept, text, out, *, task, refused=()) -> Any:
    """Has the sheet drawn to `out`, for `task`, and returns what `ai.draw` does. `refused` are the drawings, a sheet or one for
    each view, that the notes in `text` are about. A picture that is too small to measure or one of the given ones handed back is an
    error too, but stays in `out`."""
    given = [Path(concept), *map(Path, refused)]
    if refused:
        text += (" The first attached image is the concept. What follows are the last drawings of its views, which the design notes are "
                 "about: correct what they name and keep the rest.")
    try:
        drawn = ai.draw(ai.here(store), text, task=task, references=given)
    except Problem as exc:
        if exc.code == "IMAGE_GEN_NOT_CONFIGURED":  # nobody was asked
            raise
        raise Problem(exc.status, _failed(str(exc)), code=exc.code, extra=exc.extra) from exc
    shutil.copyfile(drawn.path, out)
    with Image.open(out) as image:
        small = min(image.size) < 512
    if small or any(same_picture(out, picture) for picture in given):
        raise Problem(502, _failed(tr("图像模型返回的图片不能用")))
    return drawn
