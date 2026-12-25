"""The types of a workflow package: a small part of JSON Schema, plus `unique`, `format` and choices taken from a result.

A `Type` is read once (`Types.read`). `misfit` compares two of them, `mismatch` holds a real value against one, `ways` counts how
many values one has. A file is stored in a result as `{"type": "picture", "path": "..."}`, an asset of the library as its id.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

FILES = ("picture", "model", "sound", "video", "file")
ASSETS = ("model-asset", "motion", "effect", "scene")
FORMATS = (*FILES, "color", *ASSETS)
COLOUR = re.compile(r"#[0-9a-fA-F]{6}")
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")
NAMED = "a letter, then letters, digits and _, at most 40 characters"

MOST_PARTS = 300  # of one type with everything in it, so that no comparison takes long
MOST_LEVELS = 16
MOST_CHOICES = 200
MOST_FAULTS = 100

# How each kind of value names its limits.
_LIMITS = {"string": ("minLength", "maxLength"), "integer": ("minimum", "maximum"), "number": ("minimum", "maximum"),
           "array": ("minItems", "maxItems")}
_KEYS = {
    "string": ("enum", "format", "minLength", "maxLength"), "integer": ("enum", "minimum", "maximum"),
    "number": ("enum", "minimum", "maximum"), "boolean": (), "array": ("items", "minItems", "maxItems", "unique"),
    "object": ("properties",),
}


@dataclass(frozen=True)
class Fault:
    """A mistake in a package: where it is, what is wrong and what is allowed there."""

    place: str
    text: str

    def __str__(self) -> str:
        return f"{self.place}: {self.text}"


class Refused(ValueError):
    """The package cannot be used. `faults` names every mistake that was found."""

    def __init__(self, faults: Iterable[Fault]):
        self.faults = tuple(faults)
        super().__init__("\n".join(map(str, self.faults)))


class Faults:
    """The mistakes found so far. The reading ends at MOST_FAULTS: more of them help nobody, and a hostile package could
    hold a million."""

    def __init__(self) -> None:
        self.found: dict[Fault, None] = {}

    def add(self, place: str, text: str) -> None:
        self.found[Fault(place, text)] = None
        if len(self.found) >= MOST_FAULTS:
            self.stop()

    def stop(self) -> None:
        """Refuse the package if anything was found."""
        if self.found:
            raise Refused(self.found)


@dataclass(frozen=True, eq=False)
class Type:
    """`kind` is one of `string`, `integer`, `number`, `boolean`, `array`, `object`; or, only inside the reader, `null` for a plain
    null, `any` after a mistake, `data` for whatever holds no file, `handed` for files to hand to a model (`HANDED`).

    `least` and `most` limit a number, the length of a text or the length of a list. In an object `items` stands for fields with any
    names. `choices` is a reference: only the values found there are accepted. `given_with` (field, value): this field is only
    there when its neighbour has that value."""

    kind: str
    null: bool = False
    properties: Mapping[str, Type] = field(default_factory=dict)
    items: Type | None = None
    enum: tuple[Any, ...] | None = None
    choices: str | None = None
    format: str | None = None
    formats: tuple[str, ...] = ()  # of `handed`: the files that may be handed over
    entries: bool = False  # a list of objects that have an `id` and one file each, too
    least: float | None = None
    most: float | None = None
    unique: str | None = None
    given_with: tuple[str, Any] | None = None
    parts: int = field(init=False)
    levels: int = field(init=False)

    def __post_init__(self) -> None:
        inside = [*self.properties.values(), *([self.items] if self.items else [])]
        object.__setattr__(self, "parts", 1 + sum(t.parts for t in inside))
        object.__setattr__(self, "levels", 1 + max((t.levels for t in inside), default=0))

    def but(self, **changes: Any) -> Type:
        return dataclasses.replace(self, **changes)

    def or_null(self) -> Type:
        return self if self.null or self.kind == "any" else self.but(null=True)

    def given(self) -> Type:
        """The same after `given` was true: neither null nor an empty text or list."""
        if self.kind == "any" or not (self.null or can_be_empty(self)):
            return self
        enum = None if self.enum is None else tuple(v for v in self.enum if v != "")
        least = max(1, self.least or 0) if self.kind in ("string", "array") else self.least
        return self.but(null=False, enum=enum, least=least)

    def inside(self) -> Iterator[Type]:
        """This type and every type in it."""
        todo = [self]
        while todo:
            one = todo.pop()
            yield one
            todo += one.properties.values()
            if one.items:
                todo.append(one.items)


ANY, NULL, DATA = Type("any"), Type("null", null=True), Type("data")
TEXT, WHOLE, NUMBER, BOOLEAN = Type("string"), Type("integer"), Type("number"), Type("boolean")


def file(kind: str) -> Type:
    return Type("string", format=kind)


def choice(*values: Any) -> Type:
    return Type(of(values[0]).kind, enum=values)


def record(**properties: Type) -> Type:
    return Type("object", properties=properties)


def named(value: Type) -> Type:
    """An object whose fields have any names, all of the same type."""
    return Type("object", items=value)


def listing(items: Type, *, least: int | None = None, most: int | None = None, unique: str | None = None) -> Type:
    return Type("array", items=items, least=least, most=most, unique=unique)


def handed(*formats: str, entries: bool = False) -> Type:
    """A file or a list of files; with `entries` also a list of objects that have an `id` and one file each. With `or_null` a file
    may be missing, also in a list."""
    return Type("handed", formats=formats, entries=entries)


NOTES = listing(record(key=TEXT, note=TEXT))
# A file of the package. What it is follows from the step that names it, so it can stand wherever a file can. A folder stands only
# where the setting names it.
PACKAGED = ("packed", "folder")
PACKED, FOLDER = map(file, PACKAGED)


def of(value: Any) -> Type:
    """The type of a plain value of the package that holds no other value."""
    if value is None:
        return NULL
    kind = "boolean" if isinstance(value, bool) else "integer" if isinstance(value, int) else \
        "number" if isinstance(value, float) else "string"
    return Type(kind, enum=(value,))


def same(a: Any, b: Any) -> bool:
    """Equality as JSON has it: true is not 1, and 1 is 1.0."""
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def empty(value: Any) -> bool:
    return value is None or (isinstance(value, (str, list, dict)) and not value)


def can_be_empty(kind: Type) -> bool:
    if kind.kind == "string":
        return "" in kind.enum if kind.enum is not None else not kind.least and kind.format is None
    return kind.kind == "any" or kind.kind == "array" and not kind.least or kind.kind == "object" and not kind.properties


def always_empty(kind: Type) -> bool:
    return kind.kind == "null" or kind.kind == "string" and kind.enum is not None and not any(kind.enum) or \
        kind.kind == "array" and kind.most == 0


def missing(kind: Type) -> Type:
    """The same after `given` was false."""
    if not can_be_empty(kind):
        return NULL
    return kind.but(enum=("",), choices=None) if kind.kind == "string" else kind.but(least=None, most=0) if kind.kind == "array" else kind


def without_choices(kind: Type) -> Type:
    """The same for whoever reads it afterwards: what the choices were taken from may have changed by then."""
    if not any(one.choices for one in kind.inside()):
        return kind
    return kind.but(choices=None, items=without_choices(kind.items) if kind.items else None,
                    properties={name: without_choices(one) for name, one in kind.properties.items()})


# ---------------------------------------------------------------- what a type is called

_WORDS = {"string": "a text", "integer": "a whole number", "number": "a number", "boolean": "true or false", "array": "a list",
          "object": "an object", "null": "nothing", "any": "anything", "data": "data without files", "handed": "files"}
_FORMAT = {"file": "a file", "packed": "a file of the package", "folder": "a folder of the package", "color": "a colour",
           "model-asset": "a model of the library", "motion": "a motion of the library", "effect": "an effect of the library",
           "scene": "a scene of the library"}


def called(kind: Type) -> str:
    if kind.kind == "handed" and kind.most == 1:
        text = f"a file ({' or '.join(kind.formats)})"
    elif kind.kind == "handed":
        text = f"a file ({' or '.join(kind.formats)}) or a list of files{', or of entries with an id and one file each' if kind.entries else ''}"
    elif kind.format:
        text = _FORMAT.get(kind.format, f"a {kind.format}")
    elif kind.enum is not None and len(kind.enum) <= 12:
        text = "one of " + ", ".join(map(repr, kind.enum))
    elif kind.kind == "array" and kind.items:
        text = f"a list, each entry {called(kind.items)}" if kind.items.levels < 3 else "a list"
    elif kind.kind == "object" and kind.properties:
        text = f"an object with {listed(kind.properties)}"
    else:
        text = _WORDS[kind.kind]
    return text + (" or null" if kind.null and kind.kind != "null" else "")


def listed(names: Iterable[Any]) -> str:
    """Names for a message, a dozen of them at most."""
    names = sorted(map(str, names))
    return ", ".join(names[:12]) + (f" and {len(names) - 12} more" if len(names) > 12 else "") if names else "nothing"


# ---------------------------------------------------------------- reading

class Types:
    """Reads types. `named` are those the package gives a name under `types`."""

    def __init__(self, faults: Faults) -> None:
        self.faults = faults
        self._raw: dict[str, Any] = {}
        self._known: dict[str, Type] = {}
        self._open: list[str] = []  # being read, each inside the one before it

    def name(self, raw: Any, place: str) -> None:
        if not isinstance(raw, dict):
            self.faults.add(place, "must be an object: name of a type -> type")
            return
        for name, one in raw.items():
            if not NAME.fullmatch(name) or name in _KEYS or name == "null":
                self.faults.add(f"{place}.{name}", f"a type is named with {NAMED}, and not {listed([*_KEYS, 'null'])}")
            else:
                self._raw[name] = one
        for name in self._raw:
            self._named(name, f"{place}.{name}")

    def _named(self, name: str, place: str) -> Type:
        if name in self._known:
            return self._known[name]
        if name in self._open or len(self._open) >= MOST_LEVELS:
            self.faults.add(place, f"the type {name!r} contains itself" if name in self._open else
                            f"named types stand inside each other more than {MOST_LEVELS} levels deep")
            return ANY
        self._open.append(name)
        self._known[name] = self.read(self._raw[name], f"types.{name}")
        self._open.pop()
        return self._known[name]

    def read(self, raw: Any, place: str) -> Type:
        """The type `raw` declares. After a mistake it is `ANY`, which fits everywhere, so that one mistake is told once."""
        if not isinstance(raw, dict):
            self.faults.add(place, "must be a type: an object with the key 'type'")
            return ANY
        words = raw.get("type")
        words = words if isinstance(words, list) else [words]
        null, kinds = "null" in words, [w for w in words if w != "null"]
        if len(kinds) != 1 or len(words) != 1 + null or not isinstance(kinds[0], str) or kinds[0] not in {*_KEYS, *self._raw}:
            self.faults.add(f"{place}.type", f"must be one of {listed([*_KEYS, *self._raw])}, or a list of one of them and 'null'")
            return ANY
        kind = kinds[0]
        if kind not in _KEYS:
            if more := set(raw) - {"type"}:
                self.faults.add(place, f"the named type {kind!r} stands alone, without {listed(more)}")
            found = self._named(kind, place)
            return found.or_null() if null else found
        if more := set(raw) - {"type", *_KEYS[kind]}:
            self.faults.add(place, f"{kind} takes no {listed(more)}; it takes {listed(_KEYS[kind])}")
        before = len(self.faults.found)
        found = self._own(kind, null, raw, place)
        if found.parts > MOST_PARTS or found.levels > MOST_LEVELS:
            self.faults.add(place, f"the type is too large: at most {MOST_PARTS} parts and {MOST_LEVELS} levels, with the named types in it")
        return found if len(self.faults.found) == before else ANY

    def _own(self, kind: str, null: bool, raw: dict[str, Any], place: str) -> Type:
        given: dict[str, Any] = {}
        if kind in _LIMITS:
            least, most = (self._limit(kind, raw, key, place) for key in _LIMITS[kind])
            if least is not None and most is not None and least > most:
                self.faults.add(place, f"{_LIMITS[kind][0]} is above {_LIMITS[kind][1]}")
            given.update(least=least, most=most)
        if kind == "object":
            given["properties"] = self.properties(raw.get("properties"), f"{place}.properties")
        if kind == "array":
            given["items"] = items = self.read(raw.get("items"), f"{place}.items")
            if "unique" in raw:
                key = items.properties.get(raw["unique"]) if isinstance(raw["unique"], str) else None
                if items.kind != "any" and (key is None or key.kind not in ("string", "any") or key.null):
                    self.faults.add(f"{place}.unique", "names a field of the entries that is always a text; "
                                                       f"the entries have {listed(items.properties)}")
                given["unique"] = raw["unique"]
        if "format" in raw:
            given["format"] = raw["format"]
            if raw["format"] not in FORMATS:
                self.faults.add(f"{place}.format", f"must be one of {listed(FORMATS)}")
            elif raw["format"] != "color" and ({"enum", "minLength", "maxLength"} & set(raw)):
                self.faults.add(place, "a file or an asset has no enum and no length")
        if "enum" in raw:
            given.update(self._choices(kind, raw["enum"], f"{place}.enum"))
        return Type(kind, null, **given)

    def properties(self, raw: Any, place: str) -> dict[str, Type]:
        if not isinstance(raw, dict):
            self.faults.add(place, "must be an object: name of a field -> type")
            return {}
        for name in raw:
            if not NAME.fullmatch(name):
                self.faults.add(f"{place}.{name}", f"a field is named with {NAMED}")
        return {name: self.read(one, f"{place}.{name}") for name, one in raw.items()}

    def _limit(self, kind: str, raw: dict[str, Any], key: str, place: str) -> float | None:
        if key not in raw:
            return None
        value, whole = raw[key], kind != "number"
        if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or kind in ("string", "array") and value < 0:
            self.faults.add(f"{place}.{key}", "must be a whole number" + (" of 0 or more" if kind in ("string", "array") else "")
                            if whole else "must be a number")
            return None
        return value

    def _choices(self, kind: str, raw: Any, place: str) -> dict[str, Any]:
        if isinstance(raw, dict):
            if set(raw) == {"from"} and isinstance(raw["from"], str) and kind == "string":
                return {"choices": raw["from"]}
            self.faults.add(place, "must be a list of values, or for a text {\"from\": \"<reference>\"}")
            return {}
        good = isinstance(raw, list) and 0 < len(raw) <= MOST_CHOICES and all(
            not isinstance(v, (bool, list, dict)) and v is not None and misfit(of(v), Type(kind)) is None for v in raw)
        if not good or len({repr(v) for v in raw}) != len(raw):
            self.faults.add(place, f"must be a list of 1 to {MOST_CHOICES} different values of the type {kind}")
            return {}
        return {"enum": tuple(raw)}


# ---------------------------------------------------------------- comparing

def _bounds(kind: Type) -> tuple[float | None, float | None]:
    if kind.enum is not None and kind.enum and kind.kind in ("integer", "number"):
        return min(kind.enum), max(kind.enum)
    if kind.kind == "array" and kind.items is None:  # a list without entries
        return 0, 0
    return kind.least or (0 if kind.kind == "array" else kind.least), kind.most


def misfit(have: Type, want: Type) -> str | None:
    """Why a value of the type `have` cannot stand where `want` is taken, or None when it can.

    How long a text may be is not compared: a filled text has no length before it is filled. `mismatch` looks at it."""
    if have is want or "any" in (have.kind, want.kind):
        return None
    if have.kind == "null":
        return None if want.null else f"takes {called(want)}, this is null"
    if have.null and not want.null:
        return f"takes {called(want)}, this may be missing; ask with \"given\" first"
    if want.kind == "data":
        found = next((t.format for t in have.inside() if t.format in (*FILES, *PACKAGED)), None)
        return f"takes no files, there is {_FORMAT.get(found, 'a ' + found)} in this; hand it over with \"files\"" if found else None
    if want.kind == "handed":
        return _misfit_handed(have, want)
    if have.kind != want.kind and (have.kind, want.kind) != ("integer", "number"):
        return f"takes {called(want)}, this is {called(have)}"
    if want.kind == "string":
        return _misfit_text(have, want)
    if want.enum is not None and (have.enum is None or not set(have.enum) <= set(want.enum)):
        return f"takes {called(want)}, this is {called(have)}"
    if want.kind == "object":
        return _misfit_object(have, want)
    least, most = _bounds(have)
    if want.least is not None and (least is None or least < want.least):
        return f"takes {_word(want)} {want.least:g}, this can have less; declare {_LIMITS[want.kind][0]} where it comes from"
    if want.most is not None and (most is None or most > want.most):
        return f"takes {_word(want, 'at most')} {want.most:g}, this can have more; declare {_LIMITS[want.kind][1]} where it comes from"
    if want.kind == "array" and have.items is not None and want.items is not None:
        if want.unique and have.unique != want.unique:
            return f"takes a list in which every {want.unique!r} is there once; declare \"unique\": \"{want.unique}\" where it comes from"
        reason = misfit(have.items, want.items)
        return f"in every entry: {reason}" if reason else None
    return None


def _word(want: Type, limit: str = "at least") -> str:
    return f"{'a list with' if want.kind == 'array' else 'a number of'} {limit}"


def _misfit_text(have: Type, want: Type) -> str | None:
    if want.format is None:
        if have.format in (*FILES, *PACKAGED):
            return f"takes {called(want)}, this is {called(have)}"
    elif have.format != want.format and not (have.format == "packed" and want.format in FILES
                                             or want.format == "file" and have.format in FILES):
        return f"takes {called(want)}, this is {called(have)}"
    if want.enum is not None and (have.enum is None or not set(have.enum) <= set(want.enum)):
        return f"takes {called(want)}, this is {called(have)}"
    return None


def _misfit_handed(have: Type, want: Type) -> str | None:
    def one(kind: Type | None) -> bool:
        return kind is not None and kind.kind in ("string", "any") and kind.format in (*want.formats, "packed") and \
            (want.null or not kind.null)

    if one(have):
        return None
    if want.most == 1:
        return f"takes {called(want)}; this is {called(have)}"
    if have.kind == "array" and (have.items is None or one(have.items) or have.items.kind == "any"):
        return None
    if want.entries and have.kind == "array" and have.items and have.items.kind == "object" and not have.items.null:
        fields = have.items.properties
        if "id" in fields and misfit(fields["id"], TEXT) is None and \
                [one(t) for t in fields.values() if t.format in (*FILES, *PACKAGED)] == [True]:
            return None
    return f"takes {called(want)}; this is {called(have)}"


def _misfit_object(have: Type, want: Type) -> str | None:
    if want.items is not None:
        pairs = [(name, kind, want.items) for name, kind in have.properties.items()]
    elif set(have.properties) != set(want.properties):
        return f"takes an object with {listed(want.properties)}, this has {listed(have.properties)}"
    else:
        pairs = [(name, have.properties[name], kind) for name, kind in want.properties.items()]
    for name, one, other in pairs:
        if reason := misfit(one, other):
            return f"{name}: {reason}"
    return None


def merged(kinds: Sequence[Type]) -> Type | None:
    """One type for whatever may come, or None when the values have nothing in common."""
    found = kinds[0]
    for other in kinds[1:]:
        if found is other:
            continue
        if (both := _merged(found, other)) is None:
            return None
        found = both
    return found


def _merged(a: Type, b: Type) -> Type | None:
    if "any" in (a.kind, b.kind):
        return ANY
    if "null" in (a.kind, b.kind):
        return (b if a.kind == "null" else a).or_null()
    null, kinds = a.null or b.null, {a.kind, b.kind}
    if kinds != {a.kind} and kinds != {"integer", "number"}:
        return None
    if a.kind == "object":
        if set(a.properties) != set(b.properties) or a.items or b.items:
            return None
        fields = {name: _merged(kind, b.properties[name]) for name, kind in a.properties.items()}
        return None if None in fields.values() else Type("object", null, fields)
    if a.kind == "string" and a.format != b.format:
        formats = {a.format, b.format}
        if formats <= {*FILES, "packed"}:
            return Type("string", null, format="file")
        if formats & {*FILES, *PACKAGED}:
            return None
        return Type("string", null)
    (low, high), (low2, high2) = _bounds(a), _bounds(b)
    given: dict[str, Any] = {"least": None if None in (low, low2) else min(low, low2),
                             "most": None if None in (high, high2) else max(high, high2)}
    if a.kind == "array":
        given["items"] = _merged(a.items, b.items) if a.items and b.items else a.items or b.items
        if given["items"] is None and a.items:
            return None
        given["unique"] = a.unique if a.unique == b.unique or b.items is None else b.unique if a.items is None else None
    elif a.enum is not None and b.enum is not None:
        given["enum"] = tuple(dict.fromkeys((*a.enum, *b.enum)))
    return Type("number" if "number" in kinds else a.kind, null, format=a.format, **given)


def ways(kind: Type, enough: int) -> int:
    """How many different values there are, `enough` at most."""
    more = 1 if kind.null else 0
    if kind.kind == "null":
        return 1
    if kind.enum is not None:
        return min(enough, len(kind.enum) + more)
    if kind.kind == "boolean":
        return 2 + more
    if kind.kind == "integer" and None not in (kind.least, kind.most):
        return min(enough, int(kind.most - kind.least) + 1 + more)
    if kind.kind == "number" and kind.least is not None and kind.least == kind.most:
        return 1 + more
    if kind.kind == "object":
        found = 1
        for one in kind.properties.values():
            found = min(enough, found * ways(one, enough))
        return min(enough, found + more)
    if kind.kind == "array":
        one = ways(kind.items, enough) if kind.items else 0
        least, most = int(kind.least or 0), kind.most
        if one <= 1:
            return min(enough, (enough if most is None else int(most) - least + 1) + more) if one else 1 + more
        found, length = 0, least
        while found < enough and (most is None or length <= most):
            found += enough if length * math.log(one) > math.log(enough) else one**length
            length += 1
        return min(enough, found + more)
    return enough


# ---------------------------------------------------------------- real values

def mismatch(value: Any, kind: Type, *, quote: bool = True) -> str | None:
    """What is wrong with `value`, or None when it is of this type. Said to the program or the model that made it. Without `quote` no text
    of the value is repeated: for a reason that is kept in the records of a run."""
    todo: list[tuple[str, Any, Type]] = [("", value, kind)]
    while todo:
        at, one, want = todo.pop()
        if reason := _wrong(one, want, quote):
            return f"{at.lstrip('.')}: {reason}" if at else reason
        if one is None:
            continue
        if want.kind == "object":
            todo += [(f"{at}.{name}", inner, want.items or want.properties[name]) for name, inner in one.items()]
        elif want.kind == "array" and want.items:
            todo += [(f"{at}[{n}]", inner, want.items) for n, inner in enumerate(one)]
    return None


def _wrong(value: Any, want: Type, quote: bool) -> str | None:
    it_is = f", it is {value!r:.60}" if quote else ""
    if want.kind == "any" or value is None and want.null:
        return None
    if value is None:
        return f"must be {called(want)}, it is null"
    if want.kind == "string" and want.format in FILES:
        good = isinstance(value, dict) and set(value) == {"type", "path"} and isinstance(value["path"], str) \
            and (value["type"] == want.format or want.format == "file" and value["type"] in FILES)
        return None if good else f"must be {called(want)}: {{\"type\": \"{want.format}\", \"path\": \"...\"}}"
    python = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}[want.kind]
    if not isinstance(value, python) or isinstance(value, bool) != (want.kind == "boolean"):
        return f"must be {called(want.but(enum=None))}{it_is}"
    if isinstance(value, float) and not math.isfinite(value):
        return "must be a finite number"
    if want.format == "color" and not COLOUR.fullmatch(value):
        return f"must be a colour such as #1a2b3c{it_is}"
    if want.enum is not None and not any(same(value, one) for one in want.enum):
        return f"must be one of {listed(want.enum)}{it_is}"
    if want.kind == "object" and want.items is None and set(value) != set(want.properties):
        extra, lacking = set(value) - set(want.properties), set(want.properties) - set(value)
        return f"must have the fields {listed(want.properties)}" + (f", without {listed(extra) if quote else 'any other'}" if extra else "") \
            + (f"; it lacks {listed(lacking)}" if lacking else "")
    size = len(value) if want.kind in ("string", "array") else value
    if want.kind in _LIMITS:
        for limit, wrong, key in ((want.least, "below", 0), (want.most, "above", 1)):
            if limit is not None and (size < limit if key == 0 else size > limit):
                return f"{size} is {wrong} {_LIMITS[want.kind][key]} {limit:g}"
    if want.kind == "array" and want.unique:
        seen: set[str] = set()
        for key in (one.get(want.unique) for one in value if isinstance(one, dict)):
            if isinstance(key, str) and key in seen:
                return f"every {want.unique!r} may be there once" + (f"; {key!r} is there more often" if quote else "")
            seen.add(str(key))
    return None


# ---------------------------------------------------------------- writing

def written(kind: Type) -> dict[str, Any]:
    """The type as a package writes it, with the named types put in their places."""
    out: dict[str, Any] = {"type": [kind.kind, "null"] if kind.null else kind.kind}
    if kind.kind == "object":
        out["properties"] = {name: written(one) for name, one in kind.properties.items()}
    if kind.items and kind.kind == "array":
        out["items"] = written(kind.items)
    if kind.kind in _LIMITS:
        out.update({key: limit for key, limit in zip(_LIMITS[kind.kind], (kind.least, kind.most)) if limit is not None})
    if kind.enum is not None:
        out["enum"] = list(kind.enum)
    if kind.choices:
        out["enum"] = {"from": kind.choices}
    if kind.format:
        out["format"] = kind.format
    if kind.unique:
        out["unique"] = kind.unique
    return out


def schema(kind: Type) -> dict[str, Any]:
    """The type as real JSON Schema, for a model. `choices` have to be replaced by their values before (`values.settled`)."""
    out = written(kind)
    todo = [out]
    while todo:
        one = todo.pop()
        one.pop("unique", None)
        if one.pop("format", None) == "color":
            one["pattern"] = "^#[0-9a-fA-F]{6}$"
        if "properties" in one:
            one["required"], one["additionalProperties"] = list(one["properties"]), False
            todo += one["properties"].values()
        if "items" in one:
            todo.append(one["items"])
        if "enum" in one and isinstance(one["type"], list):
            one["enum"] = [*one["enum"], None]
    return out
