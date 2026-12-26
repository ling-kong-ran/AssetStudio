"""The values in the settings of a step: `from`, `file`, `fill`, `cases`, `join`, and plain ones; and the conditions.

Every form is one class with two methods side by side: `value` works it out while a run goes, `type` says beforehand what will come
out, for the reader. A path is followed by the same `_along` in both, and a condition is asked (`holds`) and foreseen (`decide`) by
the same comparison, so the reader cannot accept what a run does not find.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from . import types as t
from .types import ANY, TEXT, Faults, Type, listed, misfit

FORMS = {"from": {"from"}, "file": {"file"}, "fill": {"fill", "values"}, "cases": {"cases"}, "join": {"join", "by"}}
COMPARISONS = ("is", "in", "atLeast", "atMost", "given")
REFERENCE = re.compile(r"[a-z][a-z0-9_]*(\.(\*|[A-Za-z][A-Za-z0-9_]*))*")
PLACE = re.compile(r"\{\{(\w+)\}\}")


# ---------------------------------------------------------------- where values are worked out

class Known:
    """What is certain at one place of a graph, before any run: the types of what can be read there, and what has surely happened.

    `heads` gives the type behind a step id or a word such as `input`. A step counts as run when `sure` has its id; `sure` also has
    paths that are not null there. `narrowed` has closer types of single paths: a choice of the form that is being tried, or what a
    condition before this place has shown. `may` has the steps that can have run; None means that every one can. `loose`: a step
    that is read counts as run. `asked` collects, for every comparison that is checked, whether it could be true at any place."""

    def __init__(self, heads: Mapping[str, Callable[[], Type]], steps: frozenset[str], faults: Faults | None = None, *,
                 sure: frozenset[str] = frozenset(), may: frozenset[str] | None = None,
                 narrowed: Mapping[str, Type] | None = None, loose: bool = False, asked: dict[Test, bool] | None = None):
        self.heads, self.steps, self.faults, self.sure, self.may, self.loose = heads, steps, faults, sure, may, loose
        self.narrowed: Mapping[str, Type] = narrowed or {}
        self.given: frozenset[str] = frozenset()
        self.asked: dict[Test, bool] = {} if asked is None else asked

    def _with(self, **changes: Any) -> Known:
        other = object.__new__(Known)
        other.__dict__.update({**self.__dict__, **changes})
        return other

    def quiet(self) -> Known:
        return self._with(faults=None) if self.faults else self

    def wide(self) -> Known:
        """The same for every choice of the input, and whatever a condition has shown."""
        return self._with(faults=None, narrowed={}, loose=True)

    def with_heads(self, heads: Mapping[str, Callable[[], Type]]) -> Known:
        return self._with(heads={**self.heads, **heads})

    def fault(self, place: str, text: str) -> None:
        if self.faults:
            self.faults.add(place, text)

    def look(self, path: tuple[str, ...], place: str = "", asked: bool = False) -> Type:
        """The type at the end of `path`. `asked`: the question is whether there is anything, so the step need not have run."""
        head = path[0]
        if head not in self.heads:
            self.fault(place, f"{'.'.join(path)!r} begins with no step and no word that can be read here; there are {listed(self.heads)}")
            return ANY
        found = self.heads[head]()
        if head in self.steps and not (self.loose and not asked or head in self.sure or head in self.given):
            if not asked:
                self.fault(place, f"{head!r} has not run on every way that leads here; ask with \"given\" first")
                return ANY
            if self.may is not None and head not in self.may:
                return t.NULL
            found = found.or_null()
        world = _Types(self, place, ".".join(path))
        found = _along(found, path[1:], head, world)
        return world.seen(".".join(path), found) if "*" in path else found

    def assuming(self, condition: Condition, truth: bool) -> Known:
        """The same place after `condition` came out as `truth`."""
        return self.knowing(condition.learn(self.quiet(), truth))

    def knowing(self, learnt: Iterable[tuple[tuple[str, ...], Type]]) -> Known:
        """The same place with closer types of some paths."""
        narrowed, given = dict(self.narrowed), set(self.given)
        for path, kind in learnt:
            narrowed[".".join(path)] = kind
            if not kind.null:
                given.update(_before_list(path))
                given.update(self._there_too(path, kind))
        return self._with(narrowed=narrowed, given=frozenset(given))

    def _there_too(self, path: tuple[str, ...], kind: Type) -> Iterator[str]:
        """The neighbours that are there because this field has this one value."""
        if kind.enum is None or len(kind.enum) != 1 or len(path) < 2 or "*" in path:
            return
        for name, other in self.quiet().look(path[:-1], asked=True).properties.items():
            if other.given_with == (path[-1], kind.enum[0]):
                yield ".".join((*path[:-1], name))


def _before_list(path: tuple[str, ...]) -> Iterator[str]:
    """The path and all that lead to it, up to a list that is gone through."""
    for n, part in enumerate(path):
        if part == "*":
            return
        yield ".".join(path[:n + 1])


@dataclass(frozen=True)
class Now:
    """What values are worked out from while a run goes. `read`: a word or the id of a step that has run -> what it holds.
    `text` opens a text of the package. `locale`: the language labels are given in."""

    read: Mapping[str, Any]
    text: Callable[[str], str]
    said: Callable[[Mapping[str, str]], str]

    def look(self, path: tuple[str, ...], asked: bool = False) -> Any:
        if path[0] not in self.read:
            if asked:
                return None
            raise LookupError(f"{'.'.join(path)}: {path[0]!r} has not run")
        return _along(self.read[path[0]], path[1:], path[0], _Values)

    def also(self, **words: Any) -> Now:
        return Now({**self.read, **words}, self.text, self.said)


def _along(found: Any, path: Sequence[str], at: str, world: Any) -> Any:
    """Follows a path, field by field; `*` goes on with every entry of a list. `world` takes the steps, in values or in types. What
    is null has null in every field."""
    for n, part in enumerate(path):
        found = world.seen(at, found)
        if part == "*":
            return world.every(found, lambda one: _along(one, path[n + 1:], "", world))
        found = world.field(found, part, at)
        at = f"{at}.{part}" if at else ""
    return world.seen(at, found)


class _Values:
    @staticmethod
    def seen(at: str, found: Any) -> Any:
        return found

    @staticmethod
    def field(found: Any, name: str, at: str) -> Any:
        return None if found is None else found[name]

    @staticmethod
    def every(found: Any, go_on: Callable[[Any], Any]) -> Any:
        return None if found is None else [go_on(one) for one in found]


@dataclass(frozen=True)
class _Types:
    known: Known
    place: str
    path: str

    def seen(self, at: str, found: Type) -> Type:
        known = self.known
        if at in known.narrowed:
            return known.narrowed[at]
        return found.but(null=False) if at and found.null and found.kind != "null" and (at in known.sure or at in known.given) else found

    def field(self, found: Type, name: str, at: str) -> Type:
        if found.kind in ("any", "null"):
            return found
        if found.kind != "object" or name not in found.properties:
            there = f"there is {listed(found.properties)}" if found.kind == "object" else \
                "it is a list: * goes on with every entry" if found.kind == "array" else f"it is {t.called(found)} and has no fields"
            self.known.fault(self.place, f"{self.path!r}: no {name!r} there; {there}")
            return ANY
        inner = found.properties[name]
        return inner.or_null() if found.null else inner

    def every(self, found: Type, go_on: Callable[[Type], Type]) -> Type:
        if found.kind in ("any", "null"):
            return found
        if found.kind != "array":
            self.known.fault(self.place, f"{self.path!r}: * needs a list, this is {t.called(found)}")
            return ANY
        return Type("array", found.null, items=go_on(found.items) if found.items else None, least=found.least, most=found.most)


# ---------------------------------------------------------------- the forms

@dataclass(frozen=True, eq=False)
class Node:
    """One value of a setting. `place` is where it stands, for messages."""

    place: str

    def value(self, now: Now) -> Any:
        raise NotImplementedError

    def type(self, known: Known) -> Type:
        raise NotImplementedError

    def inner(self) -> Sequence[Node]:
        return ()

    def conditions(self) -> Sequence[Condition]:
        return ()


@dataclass(frozen=True, eq=False)
class Plain(Node):
    """Itself."""

    plain: Any

    def value(self, now: Now) -> Any:
        return self.plain

    def type(self, known: Known) -> Type:
        return t.of(self.plain)


@dataclass(frozen=True, eq=False)
class Reference(Node):
    path: tuple[str, ...]

    def value(self, now: Now) -> Any:
        return now.look(self.path)

    def type(self, known: Known) -> Type:
        return known.look(self.path, self.place)


@dataclass(frozen=True)
class Packed:
    """A file or a folder of the package, as a step gets it: `step.file(...)` lays it on the disk."""

    path: str


@dataclass(frozen=True, eq=False)
class File(Node):
    path: str
    folder: bool

    def value(self, now: Now) -> Any:
        return Packed(self.path)

    def type(self, known: Known) -> Type:
        return t.FOLDER if self.folder else t.PACKED


@dataclass(frozen=True, eq=False)
class Fill(Node):
    path: str
    values: Mapping[str, Node]

    def value(self, now: Now) -> str:
        return filled(now.text(self.path), {name: node.value(now) for name, node in self.values.items()})

    def type(self, known: Known) -> Type:
        for node in self.values.values():
            fit(node, t.DATA.or_null(), known)
        return TEXT

    def inner(self) -> Sequence[Node]:
        return tuple(self.values.values())


def filled(text: str, values: Mapping[str, Any]) -> str:
    """The text with its places filled: a text as it is, nothing for null, everything else as JSON. What is filled in is not looked
    through for places again."""
    def one(found: re.Match[str]) -> str:
        value = values[found[1]]
        return value if isinstance(value, str) else "" if value is None else json.dumps(value, ensure_ascii=False)

    return PLACE.sub(one, text)


@dataclass(frozen=True, eq=False)
class Several(Node):
    items: tuple[Node, ...]

    def value(self, now: Now) -> Any:
        return [node.value(now) for node in self.items]

    def type(self, known: Known) -> Type:
        found = t.merged([node.type(known) for node in self.items]) if self.items else None
        if self.items and found is None:
            known.fault(self.place, "the entries of a list have to be of one type")
            found = ANY
        return t.listing(found, least=len(self.items), most=len(self.items))

    def inner(self) -> Sequence[Node]:
        return self.items


@dataclass(frozen=True, eq=False)
class Fields(Node):
    fields: Mapping[str, Node]

    def value(self, now: Now) -> Any:
        return {name: node.value(now) for name, node in self.fields.items()}

    def type(self, known: Known) -> Type:
        return t.record(**{name: node.type(known) for name, node in self.fields.items()})

    def inner(self) -> Sequence[Node]:
        return tuple(self.fields.values())


@dataclass(frozen=True, eq=False)
class Case:
    when: Condition | None
    use: Node


def first(cases: Iterable[Any], now: Now) -> Any:
    """The first case that fits; also one of the ways that lead on from a step."""
    return next(case for case in cases if case.when is None or case.when.holds(now))


def possible(cases: Iterable[Any], known: Known) -> Iterator[tuple[Any, Known]]:
    """The cases that can fit here, each with what is known when it does."""
    for case in cases:
        if case.when is None:
            yield case, known
            return
        if known.faults:
            case.when.check(known)
        foreseen = case.when.decide(known)
        if foreseen is not False:
            yield case, known.assuming(case.when, True)
        if foreseen is True:
            return
        known = known.assuming(case.when, False)


@dataclass(frozen=True, eq=False)
class Cases(Node):
    cases: tuple[Case, ...]

    def value(self, now: Now) -> Any:
        return first(self.cases, now).use.value(now)

    def type(self, known: Known) -> Type:
        found = t.merged([case.use.type(inside) for case, inside in possible(self.cases, known)])
        if found is None:
            known.fault(self.place, "the cases give values of different types")
        return found or ANY

    def inner(self) -> Sequence[Node]:
        return tuple(case.use for case in self.cases)

    def conditions(self) -> Sequence[Condition]:
        return tuple(case.when for case in self.cases if case.when)


@dataclass(frozen=True, eq=False)
class Join(Node):
    """One list from several. Entries with the same key become one; texts that both have are put one below the other. Without a key the
    lists stand one after the other."""

    lists: tuple[Node, ...]
    by: str | None

    def value(self, now: Now) -> Any:
        if self.by is None:
            return [entry for node in self.lists for entry in node.value(now)]
        out: dict[str, dict[str, Any]] = {}
        for node in self.lists:
            for entry in node.value(now):
                known = out.setdefault(entry[self.by], dict(entry))
                if known != entry:
                    known.update({name: "\n".join(filter(None, (known[name], text))) for name, text in entry.items() if name != self.by})
        return list(out.values())

    def type(self, known: Known) -> Type:
        entry = None
        kinds = [node.type(known) for node in self.lists]
        if self.by is None:
            return self._one_after_another(kinds, known)
        for node, kind in zip(self.lists, kinds):
            if kind.kind == "any" or kind.kind == "array" and kind.items is None and not kind.null:
                continue
            fields = kind.items.properties if kind.kind == "array" and not kind.null and kind.items and not kind.items.null else {}
            if self.by not in fields or any(misfit(one, TEXT) for one in fields.values()):
                known.fault(node.place, f"must be a list of entries with the text {self.by!r} and only texts beside it, "
                                        "so that two entries "
                                        f"can become one; this is {t.called(kind)}")
                return ANY
            if entry is not None and set(entry) != set(fields):
                known.fault(node.place, f"the lists have to have the same fields; there are {listed(entry)} and {listed(fields)}")
                return ANY
            entry = fields
        most = [kind.most if kind.items else 0 for kind in kinds]
        return t.listing(t.record(**dict.fromkeys(entry or (), TEXT)) if entry else None, unique=self.by,
                         most=None if None in most else sum(most))

    def _one_after_another(self, kinds: list[Type], known: Known) -> Type:
        for node, kind in zip(self.lists, kinds):
            if kind.kind not in ("any", "array") or kind.null:
                known.fault(node.place, f"must be a list; this is {t.called(kind)}")
                return ANY
        items = [kind.items for kind in kinds if kind.kind == "array" and kind.items is not None]
        found = t.merged(items) if items else None
        if items and found is None:
            known.fault(self.place, "the entries of the lists have to be of one type")
            return ANY
        most = [None if kind.kind == "any" else kind.most if kind.items else 0 for kind in kinds]
        return t.listing(found, least=sum(kind.least or 0 for kind in kinds), most=None if None in most else sum(most))

    def inner(self) -> Sequence[Node]:
        return self.lists


@dataclass(frozen=True, eq=False)
class Label(Node):
    """A text for a person, by language."""

    texts: Mapping[str, str]

    def value(self, now: Now) -> str:
        return now.said(self.texts)

    def type(self, known: Known) -> Type:
        return TEXT


@dataclass(frozen=True, eq=False)
class Declared(Node):
    """A type that a setting declares. While a run goes, choices taken from a result are replaced by what was found there."""

    kind: Type

    def value(self, now: Now) -> Type:
        return settled(self.kind, now)

    def type(self, known: Known) -> Type:
        for one in self.kind.inside():
            if one.choices:
                found = known.look(reference(one.choices), self.place)
                if found.kind != "any" and misfit(found, t.listing(TEXT)):
                    known.fault(self.place, f"the choices {one.choices!r} must be a list of texts, this is {t.called(found)}")
        return self.kind


def settled(kind: Type, now: Now) -> Type:
    changes: dict[str, Any] = {}
    if kind.choices:
        changes.update(choices=None, enum=tuple(dict.fromkeys(now.look(reference(kind.choices)))))
    if kind.items:
        changes["items"] = settled(kind.items, now)
    if kind.properties:
        changes["properties"] = {name: settled(one, now) for name, one in kind.properties.items()}
    return kind.but(**changes) if changes else kind


@dataclass(frozen=True)
class Given:
    """What the step called `step` has given, None before it ran."""

    step: str
    result: Any


@dataclass(frozen=True, eq=False)
class Named(Plain):
    """Another step, by its id. Whoever names it gets a `Given`."""

    def value(self, now: Now) -> Given:
        return Given(self.plain, now.look((self.plain,), asked=True))


@dataclass(frozen=True, eq=False)
class Meant(Plain):
    """Something of the product, by its name. Whoever names it gets the thing itself."""

    means: Any

    def value(self, now: Now) -> Any:
        return self.means


@dataclass(frozen=True)
class Later:
    """A value that is different for every entry of a list: the step asks for it entry by entry."""

    node: Node
    now: Now

    def value(self, **words: Any) -> Any:
        """With what the words `item`, `note` and `before` stand for."""
        return self.node.value(self.now.also(**words))


@dataclass(frozen=True, eq=False)
class PerEntry(Node):
    node: Node

    def value(self, now: Now) -> Later:
        return Later(self.node, now)

    def type(self, known: Known) -> Type:
        return self.node.type(known)

    def inner(self) -> Sequence[Node]:
        return (self.node,)


def fit(node: Node, want: Type, known: Known) -> None:
    """Refuse `node` when it cannot stand where `want` is taken. Cases, lists and objects are gone through, so that the place named
    is the exact one and a case is judged by what is known when it applies."""
    if isinstance(node, PerEntry):
        return fit(node.node, want, known)
    if isinstance(node, Cases):
        for case, inside in possible(node.cases, known):
            fit(case.use, want, inside)
        return None
    if isinstance(node, Several) and want.kind == "handed" and want.most is None:
        for one in node.items:
            fit(one, want.but(most=1), known)
        return None
    if isinstance(node, Several) and want.kind in ("array", "data"):
        for one in node.items:
            fit(one, want.items or want, known)
        if want.unique:
            keys = [one.fields.get(want.unique) for one in node.items if isinstance(one, Fields)]
            plain = {key.plain for key in keys if isinstance(key, Plain) and isinstance(key.plain, str)}
            if len(plain) != len(node.items):
                known.fault(node.place, f"every entry needs a {want.unique!r} of its own, written here as a text")
        kind: Type = t.listing(None, least=len(node.items), most=len(node.items))
        want = want.but(items=None, unique=None)
    elif isinstance(node, Fields) and (
            want.kind == "data" or want.kind == "object" and (want.items or set(node.fields) == set(want.properties))):
        for name, one in node.fields.items():
            fit(one, want if want.kind == "data" else want.items or want.properties[name], known)
        return None
    else:
        kind = node.type(known)
    if reason := misfit(kind, want):
        known.fault(node.place, reason)


# ---------------------------------------------------------------- conditions

class Condition:
    def holds(self, now: Now) -> bool:
        raise NotImplementedError

    def decide(self, known: Known) -> bool | None:
        """How it comes out, or None when that depends on what happens."""
        raise NotImplementedError

    def learn(self, known: Known, truth: bool) -> Iterator[tuple[tuple[str, ...], Type]]:
        """What is certain when it came out as `truth`: closer types of single paths."""
        raise NotImplementedError

    def check(self, known: Known) -> None:
        """Whether it can be asked at this place."""
        raise NotImplementedError

    def tests(self) -> Iterator[Test]:
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class Test(Condition):
    of: Reference
    how: str
    than: Any

    def passes(self, value: Any) -> bool:
        return _passes(self.how, self.than, value)

    def holds(self, now: Now) -> bool:
        return self.passes(now.look(self.of.path, asked=self.how == "given"))

    def decide(self, known: Known) -> bool | None:
        return foreseen(self.how, self.than, known.quiet().look(self.of.path, asked=True))

    def learn(self, known: Known, truth: bool) -> Iterator[tuple[tuple[str, ...], Type]]:
        kind = known.look(self.of.path, asked=True)
        if kind.kind in ("any", "null"):
            return
        if self.how == "given":
            yield self.of.path, kind.given() if self.than == truth else t.missing(kind)
        elif self.how in ("is", "in"):
            values = (True, False) if kind.kind == "boolean" and kind.enum is None else kind.enum
            wanted = self.than if self.how == "in" else (self.than,)
            if truth and values is None:
                yield self.of.path, kind.but(null=False, enum=tuple(wanted), choices=None)
            elif values is not None:
                left = tuple(v for v in values if any(t.same(v, w) for w in wanted) == truth)
                if left:
                    yield self.of.path, kind.but(null=kind.null and not truth, enum=left)
        elif truth:
            yield self.of.path, kind.but(null=False)

    def check(self, known: Known) -> None:
        kind = known.look(self.of.path, self.of.place, asked=self.how == "given")
        known.asked[self] = known.asked.get(self, False) or self.decide(known) is not False
        if kind.kind == "any" or self.how == "given":
            return
        if self.how in ("atLeast", "atMost"):
            if reason := misfit(kind, t.NUMBER):
                known.fault(self.of.place, f"{self.how}: {reason}")
        elif kind.format in t.FILES or kind.kind in ("array", "object"):
            known.fault(self.of.place, f"{t.called(kind)} cannot be compared; only \"given\" can be asked")

    def never(self, known: Known) -> str | None:
        """Why this, or one of the values it is compared with, can never come, going by the declared type and by where it was asked."""
        name = ".".join(self.of.path)
        kind = known.wide().look(self.of.path, asked=self.how == "given") if self.of.path[0] in known.heads else ANY
        for one in self.than if self.how == "in" else (self.than,):
            if self.how != "given" and foreseen("is" if self.how == "in" else self.how, one, kind) is False:
                return f"{name!r} is never {one!r}; it is {t.called(kind)}" if self.how in ("is", "in") else \
                    f"{name!r} is never {self.how} {one!r}; it is between {kind.least} and {kind.most}"
        if self not in known.asked:
            return "is never asked: what stands before it always applies"
        if known.asked[self]:
            return None
        return f"{name!r} is {'always' if self.than is False else 'never'} there at this place" if self.how == "given" else \
            f"{name!r} is never {self.how} {self.than!r} at this place"

    def tests(self) -> Iterator[Test]:
        yield self


def _passes(how: str, than: Any, value: Any) -> bool:
    if how == "given":
        return (not t.empty(value)) == than
    if how in ("is", "in"):
        return any(t.same(value, one) for one in (than if how == "in" else (than,)))
    return value >= than if how == "atLeast" else value <= than


def foreseen(how: str, than: Any, kind: Type) -> bool | None:
    """What `_passes` says for every value of the type `kind`: True, False, or None when it depends on the value."""
    if kind.kind == "any":
        return None
    if how == "given":
        there = False if t.always_empty(kind) else None if kind.null or t.can_be_empty(kind) else True
        return None if there is None else there == than
    if kind.kind == "null":
        return False
    values = (True, False) if kind.kind == "boolean" and kind.enum is None else kind.enum
    if values is not None:
        found = {_passes(how, than, value) for value in values} | ({False} if kind.null else set())
        return found.pop() if len(found) == 1 else None
    if how in ("is", "in"):
        possible = kind.but(null=False, choices=None)
        return None if any(t.mismatch(one, possible) is None for one in (than if how == "in" else (than,))) else False
    near, far = (kind.least, kind.most) if how == "atLeast" else (kind.most, kind.least)
    if far is not None and not _passes(how, than, far):
        return False
    return True if near is not None and _passes(how, than, near) and not kind.null else None


@dataclass(frozen=True, eq=False)
class All(Condition):
    """Every part holds. A part may rely on those to its left."""

    parts: tuple[Condition, ...]

    def holds(self, now: Now) -> bool:
        return all(part.holds(now) for part in self.parts)

    def decide(self, known: Known) -> bool | None:
        found: bool | None = True
        for part in self.parts:
            one = part.decide(known)
            if one is False:
                return False
            found = found and one
            known = known.assuming(part, True)
        return found

    def learn(self, known: Known, truth: bool) -> Iterator[tuple[tuple[str, ...], Type]]:
        if truth or len(self.parts) == 1:
            for part in self.parts:
                learnt = list(part.learn(known, truth))  # once: a part that holds parts would double the work at every level
                yield from learnt
                known = known.knowing(learnt)

    def check(self, known: Known) -> None:
        for part in self.parts:
            part.check(known)
            if part.decide(known) is False:
                return
            known = known.assuming(part, True)

    def tests(self) -> Iterator[Test]:
        for part in self.parts:
            yield from part.tests()


@dataclass(frozen=True, eq=False)
class Not(Condition):
    part: Condition

    def holds(self, now: Now) -> bool:
        return not self.part.holds(now)

    def decide(self, known: Known) -> bool | None:
        found = self.part.decide(known)
        return None if found is None else not found

    def learn(self, known: Known, truth: bool) -> Iterator[tuple[tuple[str, ...], Type]]:
        return self.part.learn(known, not truth)

    def check(self, known: Known) -> None:
        self.part.check(known)

    def tests(self) -> Iterator[Test]:
        return self.part.tests()


def any_of(parts: Sequence[Condition]) -> Condition:
    """One part holds: not all of them fail. A part may rely on those to its left having failed."""
    return Not(All(tuple(Not(part) for part in parts)))


# ---------------------------------------------------------------- reading

def reference(text: str) -> tuple[str, ...]:
    return tuple(text.split("."))


@dataclass
class Forms:
    """Reads values and conditions. Of the types and the files they name nothing is known here: `read.py` looks at that."""

    faults: Faults
    files: Mapping[str, bytes] | None = None
    fills: list[Fill] = field(default_factory=list)
    named: list[File] = field(default_factory=list)
    asked: list[Test] = field(default_factory=list)

    def value(self, raw: Any, place: str, named: bool = False) -> Node:
        """`named`: an object here has fields that the author or a kind names, so that a word such as `file` may be one of them."""
        if isinstance(raw, list):
            return Several(place, tuple(self.value(one, f"{place}[{n}]", named) for n, one in enumerate(raw)))
        if not isinstance(raw, dict):
            return Plain(place, raw)
        form = next((name for name in FORMS if name in raw), None)
        if form is None or named and not (set(raw) == FORMS[form] and isinstance(raw[form], list if form in ("cases", "join") else str)):
            return self.fields(raw, place)
        if set(raw) != FORMS[form]:
            self.faults.add(place, f"{form!r} has a meaning of its own and stands with {listed(FORMS[form])} alone, not with "
                                   f"{listed(set(raw) - FORMS[form]) if set(raw) - FORMS[form] else 'less'}")
            return Plain(place, None)
        if form == "cases":
            return self._cases(raw["cases"], f"{place}.cases", named)
        return getattr(self, "_" + form)(raw, place)

    def fields(self, raw: dict[str, Any], place: str) -> Fields:
        for name in raw:
            if not t.NAME.fullmatch(name):
                self.faults.add(f"{place}.{name}", f"a field is named with {t.NAMED}")
        return Fields(place, {name: self.value(one, f"{place}.{name}") for name, one in raw.items()})

    def reference(self, raw: Any, place: str) -> Reference:
        if not isinstance(raw, dict) or set(raw) != {"from"} or not isinstance(raw["from"], str) or not REFERENCE.fullmatch(raw["from"]):
            self.faults.add(place, "must be a reference such as {\"from\": \"plan.answer.name\"}: a step or a word, then fields, * for "
                                   "every entry of a list")
            return Reference(place, ("?",))
        return Reference(place, reference(raw["from"]))

    _from = reference

    def _file(self, raw: dict[str, Any], place: str) -> Node:
        path = raw["file"]
        if not isinstance(path, str) or not path:
            self.faults.add(f"{place}.file", "must be the path of a file or a folder of the package")
            return Plain(place, None)
        self.named.append(File(place, path, self.files is not None and path not in self.files))
        return self.named[-1]

    def _fill(self, raw: dict[str, Any], place: str) -> Node:
        if not isinstance(raw["fill"], str) or not isinstance(raw["values"], dict):
            self.faults.add(place, "must be {\"fill\": \"prompts/<name>.md\", \"values\": {<place>: <value>}}")
            return Plain(place, None)
        self.fills.append(Fill(place, raw["fill"], self.fields(raw["values"], f"{place}.values").fields))
        return self.fills[-1]

    def _cases(self, raw: Any, place: str, named: bool) -> Node:
        if not isinstance(raw, list) or len(raw) < 2:
            self.faults.add(place, "must be a list of two cases or more")
            return Plain(place, None)
        found = []
        for n, one in enumerate(raw):
            at, last = f"{place}[{n}]", n == len(raw) - 1
            if not isinstance(one, dict) or set(one) != ({"use"} if last else {"when", "use"}):
                self.faults.add(at, "the last case has only \"use\", so that one always applies" if last else "a case has \"when\" and \"use\"")
                continue
            found.append(Case(None if last else self.condition(one["when"], f"{at}.when"), self.value(one["use"], f"{at}.use", named)))
        return Cases(place, tuple(found)) if len(found) == len(raw) else Plain(place, None)

    def _join(self, raw: dict[str, Any], place: str) -> Node:
        lists = raw["join"]
        if not isinstance(lists, list) or len(lists) < 2 or not isinstance(raw["by"], (str, type(None))):
            self.faults.add(place, "must be {\"join\": [two lists or more], \"by\": \"<field>\"}, or null instead of the field to put them one after the other")
            return Plain(place, None)
        return Join(place, tuple(self.value(one, f"{place}.join[{n}]") for n, one in enumerate(lists)), raw["by"])

    def condition(self, raw: Any, place: str) -> Condition:
        words = set(raw) if isinstance(raw, dict) else set()
        if len(words) == 1 and words <= {"all", "any"}:
            (word, parts), = raw.items()
            if isinstance(parts, list) and parts:
                found = tuple(self.condition(one, f"{place}.{word}[{n}]") for n, one in enumerate(parts))
                return All(found) if word == "all" else any_of(found)
        elif words == {"not"}:
            return Not(self.condition(raw["not"], f"{place}.not"))
        elif "value" in words and len(words) == 2 and words <= {"value", *COMPARISONS}:
            how = (words - {"value"}).pop()
            than, good = self._than(how, raw[how])
            if not good:
                self.faults.add(f"{place}.{how}", {
                    "given": "must be true or false", "in": "must be a list of texts, numbers, true or false",
                    "is": "must be a text, a number, true or false; for nothing ask \"given\""}.get(how, "must be a number"))
            self.asked.append(Test(self.reference(raw["value"], f"{place}.value"), how, than))
            return self.asked[-1]
        self.faults.add(place, f"a condition is {{\"value\": {{\"from\": ...}}}} with one of {listed(COMPARISONS)}; or all, any (lists of "
                               "conditions), not (a condition)")
        return All(())

    @staticmethod
    def _than(how: str, raw: Any) -> tuple[Any, bool]:
        plain = isinstance(raw, (str, int, float))
        if how == "given":
            return raw, isinstance(raw, bool)
        if how == "is":
            return raw, plain
        if how == "in":
            good = isinstance(raw, list) and bool(raw) and all(isinstance(one, (str, int, float)) for one in raw)
            return tuple(raw) if good else (), good
        return raw, plain and not isinstance(raw, (bool, str))


def nodes(*roots: Node) -> Iterator[Node]:
    """The nodes and every value in them, without what conditions ask."""
    todo = list(roots)
    while todo:
        one = todo.pop()
        yield one
        todo += one.inner()


def tests(found: Iterable[Node]) -> Iterator[Test]:
    """Every comparison in these nodes, not looking into what stands in them."""
    for node in found:
        for condition in node.conditions():
            yield from condition.tests()


def paths(found: Iterable[Node]) -> Iterator[tuple[str, ...]]:
    """Every path these nodes read themselves, as a value, in a condition or as choices of a declared type."""
    for node in found:
        if isinstance(node, Reference):
            yield node.path
        elif isinstance(node, Declared):
            yield from (reference(one.choices) for one in node.kind.inside() if one.choices)
        yield from (test.of.path for test in tests((node,)))
