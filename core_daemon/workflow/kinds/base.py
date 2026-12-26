"""How a step kind and an operation of the product are declared.

The declaration is all the reader needs to check a package. Carrying a step out is `StepKind.run`, or `StepKind.question` for a kind
that asks a person. A kind that has neither yet is refused by `package.build.definition`, by name.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Protocol, Sequence, Union

from ..package import forms, values as v
from ..package.types import ANY, Type
from ..types import InterruptRequest, ResumeDecision

REQUIRED: Any = type("Required", (), {"__repr__": lambda self: "REQUIRED"})()
# What must be set up before a run can start: each entry a group of which any one will do, as in `WorkflowDefinition.needs`.
Needs = tuple[tuple[str, ...], ...]
Text = Callable[[], str]


# ---------------------------------------------------------------- what may stand in a setting

@dataclass(frozen=True)
class Fixed:
    """A plain value, written in the package. No reference and no other form."""

    type: Type


@dataclass(frozen=True)
class Worked:
    """A value of any form, worked out when the step runs. The step gets it finished.

    `named`: an object whose fields are called as the kind or the author says, also by a word like `file`.
    `text`: a text of the package may be filled in here. Elsewhere it would end up in the records of the run.
    `per_entry`: may read the words of `StepKind.words`; the step gets a `values.Later` and asks it for every entry."""

    type: Type | Callable[[Written], Type]
    named: bool = False
    text: bool = False
    per_entry: bool = False


@dataclass(frozen=True)
class Said:
    """A text for a person, in Chinese and English at least. With `worked` a value may stand there instead. `limit`: at most so many
    characters, where something outside of the package cannot take more."""

    limit: int | None = None
    worked: Worked | None = None


@dataclass(frozen=True)
class Declares:
    """A type the package declares, an object. `files`: it may hold files and assets."""

    files: bool


@dataclass(frozen=True)
class Asks:
    """Fields a person fills in, declared like those of the start form."""


@dataclass(frozen=True)
class Refers:
    """The name of something else: a graph of the package, a step of this graph that asks a person (the step gets a `values.Given`),
    a built-in workflow, an operation of the product (the step gets the `Operation`)."""

    to: Literal["graph", "person", "workflow", "operation"]


@dataclass(frozen=True)
class Packs:
    """`{"file": ...}`: one script, or a list of chapters of skills, or of whole skills. `runs_in`: the setting that says where the
    script runs; without one it is Python."""

    what: Literal["script", "chapters", "skills"]
    runs_in: str = ""


@dataclass(frozen=True)
class Group:
    """Settings of its own: one object, a list of them, or an object with names the author chooses."""

    settings: Mapping[str, Setting]
    many: Literal["", "list", "names"] = ""
    words: Callable[[Written], Mapping[str, Type]] = lambda written: {}
    rules: Callable[[Written], None] = lambda written: None


Takes = Union[Fixed, Worked, Said, Declares, Asks, Refers, Packs, Group]


@dataclass(frozen=True)
class Setting:
    """`default` is what the step gets when the setting is left out. There is one only where it changes nothing in the result."""

    takes: Takes
    default: Any = REQUIRED


@dataclass(frozen=True)
class Part:
    """What a built-in workflow says of itself so that a `run` step can use it: the fields it takes, what it hands on, what it
    needs."""

    version: int
    input: Type
    result: Type
    needs: Needs = ()


@dataclass(frozen=True)
class Written:
    """The settings of a step, or of a group in them, as they stand in the package, seen from one place of the graph.

    The reader makes it, and the declarations of the kinds ask it. While a run goes, `value` works it out."""

    settings: Mapping[str, Setting]
    # Only the settings that are written: a value node, or for a group one `Written`, a list or names of them.
    nodes: Mapping[str, Any]
    place: str
    words: Callable[[Written], Mapping[str, Type]]
    rules: Callable[[Written], None]
    product: Product
    inputs: Callable[[str], Type]  # what a graph of the package takes
    outputs: Callable[[str], Type]  # and what it hands on
    known: v.Known = field(repr=False)
    outer: Written | None = field(default=None, repr=False)

    def seen(self, known: v.Known, outer: Written | None = None) -> Written:
        """The same from another place."""
        nodes: dict[str, Any] = {}
        found = dataclasses.replace(self, known=known, outer=outer, nodes=nodes)
        nodes.update({name: _of_groups(node, lambda one: one.seen(known, found)) for name, node in self.nodes.items()})
        return found

    def has(self, name: str) -> bool:
        return name in self.nodes

    def plain(self, name: str) -> Any:
        """A value that is written as it is: of `Fixed` and `Refers`."""
        return self.nodes[name].plain if name in self.nodes else self._default(name)

    def type(self, name: str) -> Type:
        """What comes out of the setting, or the type it declares."""
        return self.nodes[name].type(self._known(self.nodes[name])) if name in self.nodes else ANY

    def fields(self, name: str) -> Mapping[str, Any]:
        """The fields of `Asks`, or the groups of a `Group` with names."""
        found = self.nodes.get(name, {})
        return found.fields if isinstance(found, forms.Asked) else found

    def groups(self, name: str) -> Sequence[Written]:
        """Every `Written` of a `Group`."""
        found = self.nodes.get(name, ())
        return (found,) if isinstance(found, Written) else tuple(found.values() if isinstance(found, dict) else found)

    def fault(self, name: str, text: str) -> None:
        self.known.fault(f"{self.place}.{name}" if name else self.place, text)

    def check(self) -> None:
        """Refuse what cannot stand at this place."""
        for name, node in self.nodes.items():
            takes = self.settings[name].takes
            if isinstance(takes, Group):
                for one in self.groups(name):
                    one.check()
            elif isinstance(takes, Said) and takes.worked:
                v.fit(node, takes.worked.type, self._known(node))
            elif isinstance(takes, Worked):
                v.fit(node, takes.type if isinstance(takes.type, Type) else takes.type(self), self._known(node))
            elif isinstance(takes, (Declares, Asks)):
                node.type(self.known)
        self.rules(self)

    def value(self, now: v.Now) -> dict[str, Any]:
        """What the step gets."""
        return {name: _value(self.nodes[name], now) if name in self.nodes else self._default(name) for name in self.settings}

    def values(self) -> Iterator[v.Node]:
        """Every value and declared type in the settings, also in the groups."""
        for name, node in self.nodes.items():
            if isinstance(self.settings[name].takes, Group):
                for one in self.groups(name):
                    yield from one.values()
            else:
                yield from v.nodes(node)

    def _known(self, node: v.Node) -> v.Known:
        if not isinstance(node, v.PerEntry):
            return self.known
        return self.known.with_heads({name: lambda kind=kind: kind for name, kind in self.words(self).items()})

    def _default(self, name: str) -> Any:
        found = self.settings[name].default
        return None if found is REQUIRED else found


def _of_groups(node: Any, change: Callable[[Written], Any]) -> Any:
    if isinstance(node, Written):
        return change(node)
    if isinstance(node, dict):
        return {name: change(one) for name, one in node.items()}
    return [change(one) for one in node] if isinstance(node, list) else node


def _value(node: Any, now: v.Now) -> Any:
    return node.value(now) if isinstance(node, v.Node) else _of_groups(node, lambda one: one.value(now))


# ---------------------------------------------------------------- carrying a step out

@dataclass(frozen=True)
class Step:
    """All that a step gets while it runs. It sees neither the state of the run nor other steps nor the package."""

    id: str
    settings: Mapping[str, Any]
    # The type its result has to be of, with choices taken from other results put in. The result is held against it afterwards.
    result: Type
    ctx: Any
    # What the step gave the last time, when it runs again; else None.
    last: Any
    # What the kind wants to know the next time, beside its result: plain JSON that it may change. The package cannot read it.
    memory: dict[str, Any]
    unpacked: Unpacked = field(repr=False)
    # The type of what stands in a setting: whether a text in it is an asset cannot be seen by the text.
    type: Callable[[str], Type] = field(repr=False)

    @property
    def folder(self) -> Path:
        """A folder that is gone when the step has ended, and where the files of the package lie that it opened. What the step makes
        goes to `ctx.new_dir()`."""
        return self.unpacked.folder()

    def file(self, named: v.Packed | Mapping[str, str]) -> Path:
        """Where a file lies: one that a step made, or one of the package. With a script come the files it imports, and of a program
        the part for this computer."""
        return self.unpacked.lay_out(named.path) if isinstance(named, v.Packed) else Path(named["path"])


class Unpacked(Protocol):
    """Lays files of the package on the disk for one step."""

    def folder(self) -> Path: ...
    def lay_out(self, path: str) -> Path: ...


@dataclass(frozen=True)
class Question:
    """How a kind that asks a person is carried out. The base stops the run between these calls, and may call each more than once."""

    request: Callable[[Step], InterruptRequest]
    # The answer when nobody is asked.
    auto: Callable[[Step], ResumeDecision]
    # Raises a Problem with the reason when the answer cannot be used; the question then stays open.
    refuse: Callable[[Step, ResumeDecision], None]
    result: Callable[[Step, ResumeDecision], Any]


@dataclass(frozen=True)
class StepKind:
    """What a kind of step does, what may stand in its settings and what comes out. It says what is done, never what for: a new kind
    has to serve at least two contents that have nothing to do with each other."""

    name: str
    version: int
    by: Literal["ai", "program", "person"]
    label: Text
    text: Text
    settings: Mapping[str, Setting]
    result: Callable[[Written], Type]
    needs: Callable[[Written], Needs] = lambda written: ()
    # The words `Worked(per_entry=True)` settings can read besides the results: name -> type.
    words: Callable[[Written], Mapping[str, Type]] = lambda written: {}
    # What the settings have to be together; `written.fault(...)` refuses.
    rules: Callable[[Written], None] = lambda written: None
    # When it stops for a person: at the "key" steps, only at "every" step, or "always".
    stop: Callable[[Written], str | None] = lambda written: None
    # What its child runs run: graphs of the package, and None for a workflow of the app.
    runs: Callable[[Written], Sequence[str | None]] = lambda written: ()
    # Fields of its result of which something later has to read at least one.
    must_read: Callable[[Written], Sequence[tuple[str, ...]]] = lambda written: ()
    # Of what the step with this id made: the entries that can be named to be made again, each with the key of its child run.
    entries: Callable[[str, Any], Mapping[str, str]] | None = None
    # Questions of its child runs never reach a person.
    silent: Callable[[Written], bool] = lambda written: False
    # Makes nothing worth keeping, so it may stand before the first cloud step.
    early: bool = False
    # Worked out on our server.
    on_server: bool = False
    # Hands the result over. Only in the graph `main`.
    delivers: bool = False
    # Lets something of the result out of the run. It calls `paid.export` first, and that ends the making: nothing is done again after it.
    exports: Callable[[Written], bool] = lambda written: False
    run: Callable[[Step], Any] | None = None
    question: Question | None = None

    @property
    def can_run(self) -> bool:
        return self.run is not None or self.question is not None


@dataclass(frozen=True)
class Operation:
    """One operation of the product for the kind `tool`, by name. `input` is an object; with `many` a list of them may be given, and
    the result has a list for every field. `run` gets the step with one `input` as its settings, and may be called for it again."""

    name: str
    version: int
    label: Text
    text: Text
    input: Type
    result: Type
    many: bool = False
    needs: Needs = ()
    exports: bool = False  # as `exports` of a kind
    run: Callable[[Step], Any] | None = None


@dataclass(frozen=True)
class Product:
    """What this version of the app has for a package to use."""

    kinds: Mapping[str, StepKind]
    operations: Mapping[str, Operation]
    parts: Mapping[str, Part]
