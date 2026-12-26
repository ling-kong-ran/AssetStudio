"""A question to a person: agree (`confirm`), pick one entry (`pick`), accept or send back single entries (`accept`). Each can have
fields to fill in.

What the page gets is a question of the base (`types.InterruptRequest`): the entries as `items`, the fields as `data.fields`, and in `data.ask`
what is asked. It answers with `approve`, or with `revise` or `replan` to send it back; with the picked entry marked `pick` and a rejected one
`accept: false` with a `note` in `itemDecisions`, and with the fields in `formValues`."""

from typing import Any, Mapping

from ...i18n import current_locale, tr
from ...store import Problem
from .. import gates
from ..files import portable_ref
from ..package import forms, made, types as t, values as v
from ..types import InterruptRequest, ResumeDecision
from .base import Asks, Fixed, Group, Question, Said, Setting, Step, StepKind, Worked, Written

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


# ---------------------------------------------------------------- the question

SENT_BACK = ("revise", "replan")
# How the page draws a field that has one value and no choices; the other types keep their own name.
DRAWN = {"string": "text", "integer": "number", "number": "number", "boolean": "segment"}


def _at(entry: Any, path: str | None) -> Any:
    """The field of an entry that `show.<name>` names. What is null has null in every field."""
    for part in path.split(".") if path else ():
        entry = None if entry is None else entry[part]
    return entry if path else None


def _entries(step: Step) -> dict[str, Any]:
    """Key -> entry, in the order they are shown in."""
    show = step.settings["show"]
    if not show:
        return {}
    found = {_at(entry, show["key"]): entry for entry in show["items"]}
    if len(found) != len(show["items"]):
        raise Problem(422, tr("步骤 {step} 要问的内容里有重复的编号", step=step.id), code="WORKFLOW_RESULT")
    return found


def _request(step: Step) -> InterruptRequest:
    settings, show = step.settings, step.settings["show"] or {}
    ask, items = settings["ask"], []
    for key, entry in _entries(step).items():
        picture, warning = _at(entry, show["picture"]), _at(entry, show["warning"])
        items.append({"id": key, "label": _at(entry, show["label"]), "status": "warning" if warning else "pending",
                      **({"imagePath": picture["path"]} if picture else {}), "meta": {"audit": warning} if warning else {}})
    whole = [{**one, "path": portable_ref(one["path"], step.ctx.run_dir)} if made.is_file(one) else one for one in show.get("whole") or ()]
    seen = next((one["path"] for one in whole if made.is_file(one) and one["type"] == "picture"), None)
    good, again, sent = {
        "confirm": (tr("没问题，继续"), tr("按意见修改"), "replan"), "pick": (tr("用选中的"), tr("都不用，重新做"), "replan"),
        "accept": (tr("全部通过"), tr("重做打回的"), "revise")}[ask]
    return {
        "kind": "form_confirm" if ask == "confirm" else "gallery_review", "title": settings["title"], "summary": "", "assetId": None,
        "items": items, "expiresAt": None,  # type: ignore[typeddict-item]
        "options": [{"action": "approve", "label": good, "style": "primary"},
                    {"action": sent, "label": again, "style": "secondary", "requiresNote": ask == "confirm"},  # type: ignore[typeddict-item]
                    {"action": "abort", "label": tr("停止"), "style": "danger"}],
        "data": {"ask": ask, "whole": whole, "fields": [_field(name, one) for name, one in (settings["fields"] or {}).items()],
                 **({"referenceUrl": seen, "referenceLabel": tr("整体")} if seen else {})}}


def _field(name: str, field: forms.Field) -> dict[str, Any]:
    kind, locale = field.type, current_locale()
    out = {"id": name, "label": forms.said(field.label, locale), "type": kind.format or DRAWN.get(kind.kind, kind.kind),
           "value": None if field.default is forms.OPTIONAL else field.default, "optional": kind.null, "box": field.box}
    if kind.kind == "array" and kind.items:
        out["items"] = kind.items.format or DRAWN.get(kind.items.kind, kind.items.kind)
    entry = kind.items if kind.kind == "array" and kind.items else kind
    if entry.enum is not None:
        out["options"] = [{"id": one, "label": forms.said(field.names[str(one)], locale) if str(one) in field.names else str(one)} for one in entry.enum]
        out["type"] = "select" if kind.kind != "array" else "array"
    elif kind.kind == "boolean":
        out["options"] = [{"id": True, "label": tr("是")}, {"id": False, "label": tr("否")}]
    # Of a number, of the length of a text, of how many entries a list has.
    low, high = ("min", "max") if kind.kind in ("integer", "number") else ("least", "most")
    out.update({name: limit for name, limit in ((low, kind.least), (high, kind.most)) if limit is not None},
               **({"step": 1} if kind.kind == "integer" else {}))
    return out


# ---------------------------------------------------------------- the answer

def _wrong(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_DECISION")


def _answered(step: Step, decision: ResumeDecision) -> dict[str, Any]:
    """The answer as the result of the step, or a Problem that says why it cannot be one."""
    settings, action = step.settings, decision.get("action")
    if action not in ("approve", *SENT_BACK):
        raise _wrong(tr("这里只能回答 {actions}，收到的是 {action}", actions=", ".join(("approve", *SENT_BACK)), action=action))
    ask, approved, entries = settings["ask"], action == "approve", _entries(step)
    said: Mapping[str, Mapping[str, Any]] = decision.get("itemDecisions") or {}
    if unknown := set(said) - set(entries):
        raise _wrong(tr("没有这些内容：{names}", names=t.listed(unknown)))
    # In the order the entries are shown in, whatever order the answer has.
    back = gates.sent_back(decision)
    rejected = [{"key": key, "note": said[key].get("note") or ""} for key in entries if key in back]
    if approved and rejected and ask == "accept":
        raise _wrong(tr("有打回的内容，不能同时全部通过"))
    result: dict[str, Any] = {"action": "approve" if approved else "again", "note": decision.get("note") or "",
                              "rejected": [] if approved else rejected, "by": "auto" if decision.get("sourceChannel") == "autopilot" else "person"}
    if ask == "pick":
        picked = [key for key in entries if said.get(key, {}).get("pick")]
        if approved and len(picked) != 1:
            raise _wrong(tr("请从列出的结果里选一个"))
        result["picked"] = entries[picked[0]] if approved else None
    if settings["fields"]:
        result["fields"] = None
        if approved:
            result["fields"], wrong = forms.filled_in(settings["fields"], decision.get("formValues") or {})
            if wrong:
                raise _wrong(tr("表单没有填对：{fields}", fields="; ".join(f"{name}: {reason}" for name, reason in wrong)))
            result["fields"] = {name: made.taken_in(step.ctx.store, one, settings["fields"][name].type) for name, one in result["fields"].items()}
    return result


def _refuse(step: Step, decision: ResumeDecision) -> None:
    result = _answered(step, decision)
    if step.settings["ask"] == "accept" and result["action"] == "again" and not (result["rejected"] or result["note"]):
        raise _wrong(tr("请写下要改什么"))


def _auto(step: Step) -> ResumeDecision:
    auto = step.settings["auto"]
    said: dict[str, dict[str, Any]] = {one["key"]: {"accept": False, "note": one["note"]} for one in auto["rejected"]}
    if auto["action"] == "approve" and auto["picked"] is not None:
        said[auto["picked"]] = {"accept": True, "pick": True}
    return {"action": "approve" if auto["action"] == "approve" else "revise", "note": auto["note"], "itemDecisions": said,
            **({"formValues": auto["fields"]} if auto["fields"] is not None else {})}


PERSON = StepKind(
    name="person", version=1, by="person", early=True, label=lambda: tr("确认"), text=lambda: tr("停下来等人回答"),
    settings={
        "ask": Setting(Fixed(t.choice("confirm", "pick", "accept"))),
        # `key` stops when the person wants to be asked at the key steps, `every` only when at every step, `always` in any case.
        "stop": Setting(Fixed(t.choice("key", "every", "always"))),
        "title": Setting(Said()),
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
    question=Question(_request, _auto, _refuse, _answered),
)
