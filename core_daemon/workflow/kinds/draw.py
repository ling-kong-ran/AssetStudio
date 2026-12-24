"""One picture, or several from the same text, by whatever draws for this person."""

from ...i18n import tr
from ..package import types as t
from .base import Fixed, Needs, Setting, StepKind, Worked, Written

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
    result=_result, needs=_needs,
)
