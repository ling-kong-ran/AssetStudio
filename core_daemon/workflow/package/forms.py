"""What a person reads and fills in: labels by language, the start form of a package, the `fields` of a `person` step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ...i18n import LOCALES
from . import types as t
from .types import Faults, Type, Types, listed
from .values import Declared, Known, Node, Now, settled

LANGUAGES = ("zh-CN", "en")  # what every text for a person needs
OPTIONAL: Any = type("Optional", (), {"__repr__": lambda self: "OPTIONAL"})()
# Where the page puts a field: the large text box, or the pictures beside it. The start form also has the mark (read.MARKED).
BOXES = {"text": t.TEXT, "pictures": t.handed("picture")}
KEYS = ("label", "default", "box", "names")


def labels(raw: Any, place: str, faults: Faults, longest: int | None = None) -> dict[str, str]:
    """A text for a person in several languages."""
    if not isinstance(raw, dict) or not {*LANGUAGES} <= set(raw):
        faults.add(place, f"a text for a person has at least {listed(LANGUAGES)}, such as {{\"zh-CN\": \"...\", \"en\": \"...\"}}")
        return dict.fromkeys(LANGUAGES, "")
    if more := set(raw) - set(LOCALES):
        faults.add(place, f"the app has no language {listed(more)}; it has {listed(LOCALES)}")
    for locale, text in raw.items():
        if not isinstance(text, str) or not text.strip() or longest and len(text) > longest:
            faults.add(f"{place}.{locale}", f"must be a text of 1 to {longest} characters" if longest else "must be a text")
    return {locale: text if isinstance(text, str) else "" for locale, text in raw.items()}


def said(texts: Mapping[str, str], locale: str) -> str:
    """The text in this language, else as every text of the app falls back: Chinese for Taiwan, English for the others."""
    return texts.get(locale) or texts["zh-CN" if locale == "zh-TW" else "en"]


@dataclass(frozen=True)
class Field:
    """One field a person fills in. `default`: what it has when it is left out; `OPTIONAL` is never one, it marks that there is none."""

    type: Type
    label: Mapping[str, str]
    names: Mapping[str, Mapping[str, str]]  # what the choices are called
    box: str | None
    default: Any = OPTIONAL

    def written(self) -> dict[str, Any]:
        """As a package writes it, with the named types put in their places."""
        out = {**t.written(self.type), "label": dict(self.label)}
        if self.names:
            out["names"] = {value: dict(texts) for value, texts in self.names.items()}
        if self.box:
            out["box"] = self.box
        if self.default is not OPTIONAL:
            out["default"] = self.default
        return out


def read(raw: Any, place: str, types: Types, boxes: Mapping[str, Type] = BOXES) -> dict[str, Field]:
    """`boxes`: name -> what a field in it has to be."""
    faults = types.faults
    if not isinstance(raw, dict) or not raw:
        faults.add(place, "must be an object: name of a field -> type with a label")
        return {}
    found = {}
    for name, one in raw.items():
        at = f"{place}.{name}"
        if not t.NAME.fullmatch(name):
            faults.add(at, f"a field is named with {t.NAMED}")
        if isinstance(one, dict):
            found[name] = _field(one, at, types, boxes)
        else:
            faults.add(at, f"must be a type with a label; it may also have {listed(KEYS[1:])}")
    return found


def _field(raw: dict[str, Any], place: str, types: Types, boxes: Mapping[str, Type]) -> Field:
    faults = types.faults
    kind = types.read({key: one for key, one in raw.items() if key not in KEYS}, place)
    entry = kind.items if kind.kind == "array" and kind.items else kind
    if entry.kind in ("object", "array"):
        faults.add(place, "a person fills in texts, numbers, true or false, colours, files, assets, and lists of these")
    label, default = labels(raw.get("label"), f"{place}.label", faults), raw.get("default", OPTIONAL)
    if default is not OPTIONAL:
        if reason := t.mismatch(default, kind):
            faults.add(f"{place}.default", reason)
        elif not t.empty(default) and entry.format in (*t.FILES, *t.ASSETS):
            faults.add(f"{place}.default", "a file or an asset of the person cannot be known beforehand; only null or [] can stand here")
    box = raw.get("box")
    if "box" in raw and (not isinstance(box, str) or box not in boxes or t.misfit(kind.but(null=False), boxes[box])):
        faults.add(f"{place}.box", "must be " + ", or ".join(f"\"{name}\" for {t.called(one)}" for name, one in boxes.items()))
        box = None
    return Field(kind, label, _names(raw, entry, place, faults), box, default)


def _names(raw: dict[str, Any], entry: Type, place: str, faults: Faults) -> dict[str, dict[str, str]]:
    """Words a person chooses from are texts for a person, too. Numbers speak for themselves."""
    values = {str(value) for value in entry.enum or ()}
    if "names" not in raw:
        if values and entry.kind == "string" and entry.format is None:
            faults.add(f"{place}.names", f"every choice needs a name in {listed(LANGUAGES)}: {listed(values)}")
        return {}
    if not isinstance(raw["names"], dict) or set(raw["names"]) != values:
        faults.add(f"{place}.names", f"must name exactly the choices of \"enum\": {listed(values)}")
        return {}
    return {value: labels(texts, f"{place}.names.{value}", faults) for value, texts in raw["names"].items()}


@dataclass(frozen=True, eq=False)
class Asked(Node):
    """The `fields` of a question. A step gets them with choices taken from a result put in."""

    fields: Mapping[str, Field]

    def value(self, now: Now) -> dict[str, Field]:
        return {name: Field(settled(one.type, now), one.label, one.names, one.box, one.default) for name, one in self.fields.items()}

    def type(self, known: Known) -> Type:
        return Declared(self.place, t.record(**{name: one.type for name, one in self.fields.items()})).type(known)


def filled_in(fields: Mapping[str, Field], given: Mapping[str, Any]) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """What was filled in, with the defaults of what was left out; and the fields that are wrong, with the reason."""
    values = {name: one.default for name, one in fields.items() if one.default is not OPTIONAL} | dict(given)
    return values, list(_wrong(fields, values))


def _wrong(fields: Mapping[str, Field], values: Mapping[str, Any]) -> Iterable[tuple[str, str]]:
    for name in values:
        if name not in fields:
            yield name, f"there is no such field; there are {listed(fields)}"
    for name, one in fields.items():
        if name not in values:
            yield name, "has to be filled in"
        elif reason := t.mismatch(values[name], one.type):
            yield name, reason
