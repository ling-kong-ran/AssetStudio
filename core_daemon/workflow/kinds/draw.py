"""One picture, or several from the same text, by whatever draws for this person.

Every picture is kept as soon as it is there: a run that was cut off asks only for those that are missing. When the step runs again, all are
drawn anew."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ... import ai
from ...i18n import tr
from .. import gates, procs
from ..package import types as t
from .base import Fixed, Needs, Setting, Step, StepKind, Worked, Written

LONGEST_PROMPT = 16_000
PICTURE = t.file("picture")
MOST = 8


def _result(written: Written) -> t.Type:
    count = written.plain("count")
    if count is None:
        return t.record(picture=PICTURE, warning=t.TEXT)
    return t.record(pictures=t.listing(t.record(id=t.TEXT, picture=PICTURE, warning=t.TEXT), least=count, most=count, unique="id"))


def _needs(written: Written) -> Needs:
    return (("imageChannel",), *((("imageChannelClear",),) if written.plain("clear") else ()),
            *((("imageChannelShape",),) if written.plain("shape") else ()))


def _run(step: Step) -> dict[str, Any]:
    settings = step.settings
    references = [step.file(one) for one in settings["references"]]
    look = ai.Look(settings["shape"], settings["clear"])

    def drawn(number: int) -> dict[str, Any]:
        made = ai.draw(step.ctx, settings["prompt"], task=f"{gates.task_id()}:{number}", references=references, look=look)
        return {"picture": {"type": "picture", "path": str(made.path)}, "warning": made.warning or ""}

    if settings["count"] is None:
        return drawn(1)
    numbers = range(1, settings["count"] + 1)
    with ThreadPoolExecutor(max_workers=settings["count"]) as pool:
        made = [pool.submit(procs.carried(drawn), number) for number in numbers]
    return {"pictures": [{"id": str(number), **one.result()} for number, one in zip(numbers, made)]}


DRAW = StepKind(
    name="draw", version=1, by="ai", label=lambda: tr("画图"), text=lambda: tr("按文字和参考图画图"),
    settings={
        "prompt": Setting(Worked(t.Type("string", least=1, most=LONGEST_PROMPT), text=True)),
        "references": Setting(Worked(t.listing(PICTURE, most=8)), default=()),
        # Several pictures with the ids 1 to n instead of one.
        "count": Setting(Fixed(t.Type("integer", least=2, most=MOST)), default=None),
        # Left out, the picture has the shape the channel gives.
        "shape": Setting(Fixed(t.choice("square", "wide", "tall")), default=None),
        # Without a ground: the picture is transparent around what it shows.
        "clear": Setting(Fixed(t.BOOLEAN), default=False),
    },
    result=_result, needs=_needs, run=_run,
)
