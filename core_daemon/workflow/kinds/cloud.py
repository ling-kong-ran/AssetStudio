"""A calculation on our server. It never leaves it, and nothing can be delivered without its answer."""

from typing import Any

from ...i18n import tr
from ..package import types as t, values as v
from .base import Declares, Fixed, Said, Setting, Step, StepKind, Worked, Written

FEWEST_INPUTS = 10_000


def _rules(written: Written) -> None:
    """The answer is not signed, so it must not be able to steer anything that runs: numbers, colours and choices only. And it must
    not be possible to collect all answers in a few runs."""
    sent = [node.path for node in v.nodes(written.nodes["values"]) if isinstance(node, v.Reference)] if written.has("values") else []
    for one in written.type("result").inside():
        if one.choices:
            path = v.reference(one.choices)
            if not any(path[:len(known)] == known for known in sent):
                written.fault("result", f"the choices {one.choices!r} have to be among the values that are sent")
        elif one.kind == "string" and one.enum is None and one.format is None:
            written.fault("result", "an answer of our server holds numbers, colours and choices, no free text: give the text an enum")
    if written.has("values"):
        found = _different(written)
        if found < FEWEST_INPUTS:
            written.fault("values", f"only {found} different inputs are possible, counted from the types; it takes {FEWEST_INPUTS}, or a few "
                                    "runs would give away every answer")


def _different(written: Written) -> int:
    """How many inputs there can be. What is sent twice, or as a part of something else that is sent, counts once."""
    references = {node.path: node for node in v.nodes(written.nodes["values"]) if isinstance(node, v.Reference)}
    found = 1
    for path, node in references.items():
        if not any(path[:n] in references for n in range(1, len(path))):
            found = min(FEWEST_INPUTS, found * t.ways(node.type(written.known.wide()), FEWEST_INPUTS))
    return found


def _run(step: Step) -> Any:
    from ..package import paid

    return paid.calculate(step.ctx, step.id, step.settings["calculation"], step.settings["values"])


CLOUD = StepKind(
    name="cloud", version=1, by="program", on_server=True, label=lambda: tr("云端计算"),
    text=lambda: tr("在我们的服务器上计算，只发送这里列出的内容"),
    settings={
        # The file of the calculation beside the package, without its ending. A published one is never changed.
        "calculation": Setting(Fixed(t.Type("string", least=1, most=60))),
        "values": Setting(Worked(t.named(t.DATA.or_null()), named=True)),
        # What is sent, in words.
        "sends": Setting(Said(limit=400)),
        "result": Setting(Declares(files=False)),
        # How many different inputs one run may have: first tries, rework and going back together. This is what one payment is worth.
        "most": Setting(Fixed(t.Type("integer", least=1)), default=20),
    },
    result=lambda written: written.type("result"), rules=_rules, needs=lambda written: (("signedIn",),), run=_run,
)
