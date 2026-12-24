"""A question to a person: agree (`confirm`), pick one entry (`pick`), accept or send back single entries (`accept`). Each can have
fields to fill in."""

from ...i18n import tr
from ..package import types as t, values as v
from .base import Asks, Fixed, Group, Said, Setting, StepKind, Worked, Written

ACTIONS = t.choice("approve", "again")
ENTRIES = t.listing(t.ANY)


def _path(written: Written, name: str) -> t.Type | None:
    """The type of the field of an entry that `show.<name>` names, such as `shows` or `output.picture`."""
    items = written.type("items")
    if items.kind != "array" or items.items is None or not written.has(name):
        return None
    text = written.plain(name)
    if not v.REFERENCE.fullmatch("item." + text) or "*" in text:
        written.fault(name, "names a field of the entries, such as \"name\" or \"output.name\"")
        return None
    return written.known.with_heads({"item": lambda: items.items}).look(("item", *text.split(".")), f"{written.place}.{name}")


def _show_rules(written: Written) -> None:
    for name, want in (("key", t.TEXT), ("label", t.TEXT), ("picture", t.file("picture").or_null()), ("warning", t.TEXT.or_null())):
        kind = _path(written, name)
        if kind and (reason := t.misfit(kind, want)):
            written.fault(name, reason)


def _fields(written: Written) -> t.Type:
    return t.record(**{name: field.type for name, field in written.fields("fields").items()})


def _result(written: Written) -> t.Type:
    found = {"action": ACTIONS, "note": t.TEXT, "rejected": t.NOTES, "by": t.choice("person", "auto")}
    if written.plain("ask") == "pick" and written.has("show"):
        items = written.groups("show")[0].type("items")
        found["picked"] = (items.items if items.kind == "array" and items.items else t.ANY).or_null().but(given_with=("action", "approve"))
    if written.has("fields"):
        found["fields"] = _fields(written).but(null=True, given_with=("action", "approve"))
    return t.record(**found)


def _rules(written: Written) -> None:
    for node in written.values():
        if isinstance(node, v.File):
            written.known.fault(node.place, "a file of the package is not shown to a person: it would lie open in the folder of the run")
    ask = written.plain("ask")
    if ask != "confirm" and not written.has("show"):
        written.fault("show", f"a question that asks to {ask} shows the entries")
    always = written.plain("stop") == "always"
    if always == written.has("auto"):
        written.fault("auto", "there is no answer without a person when \"stop\" is \"always\"" if always else
                      "what is answered when nobody is asked; only with \"stop\": \"always\" there is none")
    for auto in written.groups("auto"):
        may = auto.type("action").enum or ()
        for name, needed, use in (("picked", ask == "pick" and "approve" in may, ask == "pick"),
                                  ("rejected", ask == "accept" and "again" in may, ask == "accept"),
                                  ("fields", written.has("fields") and "approve" in may, written.has("fields"))):
            if needed and not auto.has(name):
                auto.fault(name, "the answer needs it")
            elif auto.has(name) and not use:
                auto.fault(name, "nothing asks for it")


PERSON = StepKind(
    name="person", version=1, by="person", early=True, label=lambda: tr("确认"), text=lambda: tr("停下来等人回答"),
    settings={
        "ask": Setting(Fixed(t.choice("confirm", "pick", "accept"))),
        # `key` stops when the person wants to be asked at the key steps, `every` only when at every step, `always` in any case.
        "stop": Setting(Fixed(t.choice("key", "every", "always"))),
        "title": Setting(Said(limit=200)),
        "show": Setting(Group({
            "items": Setting(Worked(ENTRIES)),
            # Fields of the entries: what an answer names an entry by, what stands on its card.
            "key": Setting(Fixed(t.TEXT)), "label": Setting(Fixed(t.TEXT)),
            "picture": Setting(Fixed(t.TEXT), default=None), "warning": Setting(Fixed(t.TEXT), default=None),
            # Values shown beside the list: the finished whole, for instance.
            "whole": Setting(Worked(ENTRIES), default=()),
        }, rules=_show_rules), default=None),
        "fields": Setting(Asks(), default=None),
        "auto": Setting(Group({
            "action": Setting(Worked(ACTIONS)), "note": Setting(Worked(t.TEXT), default=""),
            "picked": Setting(Worked(t.TEXT), default=None),  # the key of an entry
            "rejected": Setting(Worked(t.NOTES), default=()),
            "fields": Setting(Worked(lambda written: _fields(written.outer), named=True), default=None),
        }), default=None),
    },
    # `picked` is the whole entry. It and `fields` are there only when the answer was `approve`.
    result=_result, rules=_rules, stop=lambda written: written.plain("stop"),
)
