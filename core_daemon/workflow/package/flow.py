"""The ways through a graph: where they lead, whether they end, and what has surely happened at every step.

A graph is walked once for every combination of the choices of its input that a condition asks about (a `World`), so that a step may
rely on what only runs with this choice."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from ..kinds.base import StepKind, Written
from . import types as t, values as v
from .types import Faults, Type

MOST_WORLDS = 64
BACK = t.record(note=t.TEXT, items=t.NOTES)
SAYS = BACK.properties
World = Mapping[str, Type]


@dataclass(frozen=True, eq=False)
class Way:
    """One case of `next`, or of the entry of a graph. With `times` it is taken so often, and then leads to `then`."""

    place: str
    when: v.Condition | None
    to: str | None
    times: int | None = None
    then: str | None = None
    why: Mapping[str, str] | None = None
    say: Mapping[str, v.Node] = field(default_factory=dict)

    def leads(self) -> tuple[str | None, ...]:
        return (self.to,) if self.times is None else (self.to, self.then)


@dataclass(frozen=True, eq=False)
class StepSpec:
    """One step of a graph, as the package writes it."""

    id: str
    kind: StepKind
    stage: str
    label: Mapping[str, str]
    written: Written
    ways: tuple[Way, ...]
    place: str

    def read(self) -> Iterator[tuple[str, ...]]:
        """Every path its settings and its ways read."""
        yield from v.paths(self.written.values())
        yield from _paths_of(self.ways)


@dataclass(frozen=True, eq=False)
class Graph:
    name: str
    place: str
    input: Type
    entry: tuple[Way, ...]
    steps: Mapping[str, StepSpec]
    output: v.Fields | None

    def read(self) -> Iterator[tuple[str, ...]]:
        yield from _paths_of(self.entry)
        for step in self.steps.values():
            yield from step.read()
        if self.output:
            yield from v.paths(v.nodes(self.output))

    def longest(self, order: Sequence[str]) -> int:
        """How many steps it takes at most. In `order` (`in_order`) every way leads on, only the counted ones can lead back, and what lies
        between where such a way starts and where it leads may then run once more."""
        at = {name: n for n, name in enumerate(order)}
        return len(at) + sum(way.times * max(0, at[name] - at[way.to] + 1)
                             for name, step in self.steps.items() for way in step.ways if way.times and way.to)


def _paths_of(ways: Iterable[Way]) -> Iterator[tuple[str, ...]]:
    for way in ways:
        yield from v.paths(v.nodes(*way.say.values()))
        if way.when:
            yield from (test.of.path for test in way.when.tests())


def in_order(graph: Graph, faults: Faults) -> list[str]:
    """The steps, each behind those that lead to it. A counted way is replaced by where it leads afterwards; what circle is left
    then has no end."""
    after = {name: [way.then if way.times else way.to for way in step.ways] for name, step in graph.steps.items()}
    done: dict[str, None] = {}
    for start in graph.steps:
        open_: list[tuple[str, Iterator[str | None]]] = [(start, iter(after[start]))] if start not in done else []
        while open_:
            here, rest = open_[-1]
            there = next((one for one in rest if one is not None and one not in done), None)
            if there is None:
                open_.pop()
                done[here] = None
            elif there in (names := [name for name, _ in open_]):
                circle = " > ".join([*names[names.index(there):], there])
                faults.add(graph.steps[here].place + ".next", f"this circle does not end: {circle}; one of its ways back needs \"times\", "
                                                              "with a \"then\" that leads out of it")
            else:
                open_.append((there, iter(after[there])))
    return list(done)[::-1]


def worlds(graph: Graph, faults: Faults) -> list[World]:
    """The choices of the input that lead to different ways, as closer types of its fields. What only a setting asks about is known
    inside its own case and changes no way."""
    ways = (*graph.entry, *(way for step in graph.steps.values() for way in step.ways))
    fields = dict.fromkeys(_field(test) for way in ways if way.when for test in way.when.tests())
    settings = [test for step in graph.steps.values() for test in v.tests(step.written.values())]
    asked = [*(test for way in ways if way.when for test in way.when.tests()), *settings]
    found: list[World] = [{}]
    for name in fields:
        if name not in graph.input.properties:
            continue
        cells = _cells(graph.input.properties[name], [test for test in asked if _field(test) == name])
        found = [{**world, f"input.{name}": cell} for world in found for cell in cells] if cells else found
        if len(found) > MOST_WORLDS:
            faults.add(graph.place, f"its ways depend on more than {MOST_WORLDS} combinations of choices of its input")
            return found[:MOST_WORLDS]
    return found


def _field(test: v.Test) -> str:
    """The field of the input that is asked about, "" for anything else."""
    return test.of.path[1] if len(test.of.path) == 2 and test.of.path[0] == "input" else ""


def _cells(kind: Type, tests: Sequence[v.Test]) -> list[Type]:
    """The values of a field, those together that make no difference."""
    values = (True, False) if kind.kind == "boolean" else kind.enum
    if values is None:
        if not any(test.how == "given" for test in tests) or not (kind.null or t.can_be_empty(kind)):
            return []
        return [kind.given(), t.missing(kind)]
    groups: dict[tuple[bool, ...], list[Any]] = {}
    for value in (*values, *([None] if kind.null else [])):
        groups.setdefault(tuple(test.passes(value) for test in tests), []).append(value)
    return [kind.but(null=None in group, enum=tuple(one for one in group if one is not None)) if group != [None] else t.NULL
            for group in groups.values()]


@dataclass(frozen=True)
class Place:
    """What is certain where a step starts: `sure` (`Known.sure`), and the steps that can have run."""

    sure: frozenset[str] = frozenset()
    may: frozenset[str] = frozenset()

    def and_(self, other: Place | None) -> Place:
        return self if other is None else Place(self.sure & other.sure, self.may | other.may)


NOWHERE = Place()  # where a graph begins


@dataclass(frozen=True)
class End:
    """A way that ends the graph."""

    way: Way
    place: Place


class Flow:
    """What a graph can do in every world."""

    def __init__(self, graph: Graph, heads: Mapping[str, Callable[[], Type]], order: Sequence[str], found: Sequence[World]):
        self.graph, self.heads, self.order, self.worlds = graph, heads, order, found
        self.asked: dict[v.Test, bool] = {}
        self.steps = frozenset(graph.steps)
        self._heads_read = {name: _heads(step.read()) for name, step in graph.steps.items()}
        self._ways: dict[Any, list[tuple[Way, frozenset[str]]]] = {}
        self.places: list[dict[str, Place]] = []
        self.ends: list[list[End]] = []
        for world in found:
            places, ends = self._walk(world)
            self.places.append(places)
            self.ends.append(ends)

    def known(self, place: Place, world: World, faults: Faults | None = None) -> v.Known:
        return v.Known(self.heads, self.steps, faults, sure=place.sure, may=place.may, narrowed=world, asked=self.asked)

    def each(self) -> Iterator[tuple[StepSpec, World, Place]]:
        """Every step at every place where something is different for what it reads."""
        seen = set()
        for world, places in zip(self.worlds, self.places):
            for name, place in places.items():
                if (key := self._key(name, place, world)) not in seen:
                    seen.add(key)
                    yield self.graph.steps[name], world, place

    def ways(self, name: str, place: Place, world: World) -> list[tuple[Way, frozenset[str]]]:
        """The ways that can be taken once the step has run, each with what is certain then."""
        key = self._key(name, place, world)
        if key not in self._ways:
            known = self.known(after(name, place), world)
            self._ways[key] = [(way, _lasting(inside.given)) for way, inside in v.possible(self.graph.steps[name].ways, known)]
        return self._ways[key]

    def _key(self, name: str, place: Place, world: World) -> Any:
        read = self._heads_read[name]
        return name, frozenset(one for one in place.sure if one.partition(".")[0] in read), place.may & read, tuple(
            id(kind) for path, kind in world.items() if path in read or "input" in read)

    def _walk(self, world: World) -> tuple[dict[str, Place], list[End]]:
        places: dict[str, Place] = {}
        ends: list[End] = []

        def on(way: Way, place: Place) -> bool:
            changed = False
            for there in way.leads():
                if there is None:
                    ends.append(End(way, place))
                elif (new := place.and_(places.get(there))) != places.get(there):
                    places[there], changed = new, True
            return changed

        entering = [(way, Place(_lasting(inside.given))) for way, inside in v.possible(self.graph.entry, self.known(NOWHERE, world))]
        again = True
        while again:
            again = False
            ends.clear()
            for way, place in entering:
                again |= on(way, place)
            for name in self.order:
                if name in places:
                    then = after(name, places[name])
                    for way, given in self.ways(name, places[name], world):
                        again |= on(way, Place(then.sure | given, then.may))
        return places, ends


def after(name: str, place: Place) -> Place:
    """Once the step has run: what was known of its last result does not count any more."""
    return Place(frozenset(one for one in place.sure if one.partition(".")[0] != name) | {name}, place.may | {name})


def _lasting(given: frozenset[str]) -> frozenset[str]:
    """What stays true on the way: what was said may be something else at the next step."""
    return frozenset(one for one in given if one.partition(".")[0] != "back")


def _heads(paths: Iterable[tuple[str, ...]]) -> frozenset[str]:
    """The steps that are read, and the fields of the input."""
    return frozenset(".".join(path[:2]) if path[0] == "input" else path[0] for path in paths)
