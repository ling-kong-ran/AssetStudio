"""Child runs side by side: a graph of the package or a built-in workflow; one, one for every entry of a list, or named parts.

An entry is made again only when it is named in `again` or when its input has changed, not counting `note` and `before`. A child run
is started with `{"input": {...}}` and hands on what its graph declares as `output`."""

from ...i18n import tr
from ..package import types as t, values as v
from .base import Fixed, Group, Needs, Refers, Said, Setting, StepKind, Worked, Written

TITLE = Said(limit=80, worked=Worked(t.TEXT, per_entry=True))
MADE_BY = ("graph", "workflow")
ONE = {
    "graph": Setting(Refers("graph"), default=None), "workflow": Setting(Refers("workflow"), default=None),
    "title": Setting(TITLE), "input": Setting(Worked(lambda written: _input(written), named=True, text=True, per_entry=True)),
}


def _input(written: Written) -> t.Type:
    if written.plain("graph"):
        return written.inputs(written.plain("graph"))
    part = written.product.parts.get(written.plain("workflow") or "")
    return part.input if part else t.ANY


def _output(written: Written) -> t.Type:
    if written.plain("graph"):
        return written.outputs(written.plain("graph"))
    part = written.product.parts.get(written.plain("workflow") or "")
    return part.result if part else t.ANY


def _made(written: Written, may_fail: bool) -> dict[str, t.Type]:
    output = _output(written)
    return {"output": output.or_null() if may_fail else output, "error": t.TEXT.or_null()}


def _result(written: Written) -> t.Type:
    may_fail = written.plain("failed") == "go on"
    if written.has("parts"):
        return t.record(**{name: t.record(**_made(part, may_fail)) for name, part in written.fields("parts").items()})
    if not written.has("each"):
        return t.record(**_made(written, may_fail))
    each = written.type("each")
    return t.record(
        items=t.listing(t.record(key=t.TEXT, **_made(written, may_fail)), least=each.least, most=each.most, unique="key"),
        failed=t.listing(t.record(key=t.TEXT, error=t.TEXT), most=each.most, unique="key"),
        # Entries that are not made yet, while `first` waits for its question.
        left=t.WHOLE)


def _words(written: Written) -> dict[str, t.Type]:
    if not written.has("each"):
        return {}
    each = written.type("each")
    return {"item": each.items if each.kind == "array" and each.items else t.ANY, "note": t.TEXT, "before": _output(written).or_null()}


def _one_rules(written: Written) -> None:
    if sum(written.has(name) for name in MADE_BY) != 1:
        written.fault("", f"names either {MADE_BY[0]} or {MADE_BY[1]}")
    if written.plain("graph") and written.has("input"):
        for name, node in getattr(written.nodes["input"].node, "fields", {"": None}).items():
            if not isinstance(node, v.Reference) and not (isinstance(node, v.Plain) and node.plain is None):
                written.fault(f"input.{name}".rstrip("."), "a graph of the package gets references and null only. Texts are filled in where they "
                                                           "are used, so that nothing of the package gets into the records of the run")


def _rules(written: Written) -> None:
    many = written.has("each")
    if written.has("parts"):
        if more := [name for name in (*ONE, "each", "key", "first") if written.has(name)]:
            written.fault("", f"parts name their own graph, title and input; {t.listed(more)} cannot stand beside them")
        return
    for name in ("title", "input"):
        if not written.has(name):
            written.fault(name, "is missing")
    _one_rules(written)
    if many != written.has("key"):
        written.fault("key", "belongs to \"each\": the field that names an entry")
    for name in ("again", "first"):
        if written.has(name) and not many:
            written.fault(name, "belongs to a list (\"each\")" + (" or to \"parts\"" if name == "again" else ""))
    if many:
        each = written.type("each")
        if each.kind == "array" and each.items is not None and (each.most is None or each.unique != written.plain("key")):
            written.fault("each", f"needs a list with maxItems and with unique: {written.plain('key')!r}, declared where it comes from")


def _made_by(written: Written) -> list[tuple[str | None, int]]:
    many = written.type("each").most if written.has("each") else 1
    return [(one.plain("graph"), int(many or 0)) for one in written.groups("parts") or (written,)]


def _errors(written: Written) -> list[tuple[str, ...]]:
    if written.plain("failed") != "go on":
        return []
    if written.has("parts"):
        return [(name, "error") for name in written.fields("parts")]
    return [("failed",), ("items", "*", "error")] if written.has("each") else [("error",)]


def _needs(written: Written) -> Needs:
    """Of the built-in workflows; those of a graph's steps the front adds."""
    named = [one.plain("workflow") for one in (written.groups("parts") if written.has("parts") else (written,)) if one.has("workflow")]
    return tuple(need for name in named if name in written.product.parts for need in written.product.parts[name].needs)


RUN = StepKind(
    name="run", version=1, by="program", label=lambda: tr("分别制作"), text=lambda: tr("把工作分成几个部分，能同时做的同时做"),
    settings={
        **ONE, "title": Setting(TITLE, default=None), "input": Setting(ONE["input"].takes, default=None),
        "parts": Setting(Group(ONE, many="names", rules=_one_rules, words=lambda written: {
            "note": t.TEXT, "before": _output(written).or_null()}), default=None),
        "each": Setting(Worked(t.listing(t.ANY)), default=None),
        "key": Setting(Fixed(t.TEXT), default=None),
        "again": Setting(Worked(t.NOTES), default=()),
        # Until this question is answered with `approve`, only the first open entry is made.
        "first": Setting(Refers("person"), default=None),
        # With "go on" a failed entry has `error` and no `output`, and something later has to look at it.
        "failed": Setting(Fixed(t.choice("stop", "go on"))),
        # Whether questions of the child runs reach the person as the run's own do, or are never asked.
        "asks": Setting(Fixed(t.choice("same", "never")), default="same"),
    },
    result=_result, words=_words, rules=_rules, needs=_needs, runs=_made_by, must_read=_errors,
    silent=lambda written: written.plain("asks") == "never",
)
