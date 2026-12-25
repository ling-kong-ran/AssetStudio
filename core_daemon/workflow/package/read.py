"""Reads a workflow package and refuses it with every mistake that was found, each with its place and with what is allowed there.

Nothing of the package is started. The reader runs where a package is written, where it is uploaded and before it is used, so it has
to end quickly for any input: the limits below are what keeps the work small."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence, get_args

from ...script_check import ALSO, FREE, GUARDED, Source, read_source
from ..kinds import KINDS
from ..kinds.base import (
    REQUIRED, Asks, Declares, Fixed, Group, Packs, Product, Refers, Said, Setting, Worked, Written,
)
from ..operations import OPERATIONS
from ..types import WorkflowDomain
from . import forms as f, types as t, values as v
from .flow import BACK, NOWHERE, SAYS, Flow, Graph, StepSpec, Way, after, in_order, worlds
from .types import ANY, Faults, Refused, Type, Types, listed

FORMAT = 3
# What this version of the app has. No built-in workflow says yet that it can be a part of another one.
APP = Product(KINDS, OPERATIONS, {})
PLATFORMS = ("windows-x64", "macos-arm64", "macos-x64", "linux-x64")

MOST_JSON = 256 * 1024
MOST_NESTED = 40
MOST_NUMBER = 10**15
MOST_FILES = 2_000
MOST_TEXT = 1024 * 1024  # of all prompts and scripts together
MOST_STEPS, MOST_RUNS = 5_000, 500  # of one run, in the worst case
MOST_WRITTEN = 200  # steps in the package
MOST_GRAPHS = 40
MOST_STAGES = 20
MOST_COMPARED = 2_000
MOST_ROUNDS = 5  # as `maxRework`

KEYS = {"format": True, "domain": True, "promptField": True, "kinds": True, "input": True, "stages": True, "graphs": True, "outcome": True,
        "operations": False, "workflows": False, "platforms": False, "modules": False, "types": False}
STEP_KEYS = ("id", "kind", "stage", "label", "settings", "next")
WAY_KEYS = ("when", "to", "times", "then", "why", "say")
WORDS = ("input", "back", "item", "note", "before")
OUTCOME = {"passed": True, "summary": True, "values": True, "asset": True, "reasons": False}
FOLDERS = ("prompts", "skills", "scripts", "files", "programs")
FILE_NAME = re.compile(r"[A-Za-z0-9_(][A-Za-z0-9 ._()+-]{0,79}(?<![ .])")
RESERVED = frozenset(("CON", "PRN", "AUX", "NUL", *(f"{port}{n}" for port in ("COM", "LPT") for n in range(1, 10))))  # by Windows
SCRIPT = re.compile(r"scripts/[A-Za-z_][A-Za-z0-9_]*\.py")
SIGNING = ("files.json", "signature.json")  # written when a package is signed; `read` does not look at them


@dataclass(frozen=True)
class Stage:
    id: str
    label: Mapping[str, str]


@dataclass(frozen=True, eq=False)
class Outcome:
    """What a run came to. It reads results and the input, and is public."""

    passed: v.Condition
    summary: Mapping[str, str]
    values: v.Fields
    asset: v.Node
    reasons: v.Node | None
    raw: Mapping[str, Any]

    def nodes(self) -> tuple[v.Node, ...]:
        return (self.values, self.asset, *([self.reasons] if self.reasons else []))

    def read(self) -> Iterator[tuple[str, ...]]:
        yield from (test.of.path for test in self.passed.tests())
        yield from v.paths(v.nodes(*self.nodes()))


def read_outcome(raw: Mapping[str, Any], forms: v.Forms) -> Outcome:
    values = forms.value(raw["values"], "outcome.values", named=True)
    if not isinstance(values, v.Fields):
        forms.faults.add("outcome.values", "must be an object: name -> value, for the places in \"summary\"")
        values = v.Fields("outcome.values", {})
    return Outcome(
        forms.condition(raw["passed"], "outcome.passed"), f.labels(raw["summary"], "outcome.summary", forms.faults, 200), values,
        forms.value(raw["asset"], "outcome.asset"), forms.value(raw["reasons"], "outcome.reasons") if "reasons" in raw else None, raw)


@dataclass(frozen=True, eq=False)
class Package:
    """A package that was read and has no mistake the reader knows."""

    files: Mapping[str, bytes] = field(repr=False)
    domain: str
    prompt_field: str
    versions: Mapping[str, Mapping[str, int]]  # "kinds", "operations", "workflows"
    platforms: tuple[str, ...]
    modules: tuple[str, ...]
    form: Mapping[str, f.Field]
    stages: tuple[Stage, ...]
    graphs: Mapping[str, Graph]
    outcome: Outcome
    flows: Mapping[str, Flow] = field(repr=False)
    results: Results = field(repr=False)
    size: tuple[int, int]  # steps and child runs of the longest run


def read(files: Mapping[str, bytes], *, product: Product = APP, front: Mapping[str, Any] | None = None) -> Package:
    """The package in these files (path -> content), or `Refused`. `front`: the signed one, which this one has to be equal to."""
    try:
        package = _Reader(files, product).package()
    except RecursionError:
        raise Refused([t.Fault("workflow.json", "is nested too deeply")]) from None
    if front is not None:
        from .front import front as front_of

        if json.loads(json.dumps(front_of(package))) != front:
            raise Refused([t.Fault("workflow.json", "is not the one its public part was made from")])
    return package


class Results:
    """The types of what steps and graphs hand on, worked out when they are asked for."""

    def __init__(self, graphs: Mapping[str, Graph], faults: Faults):
        self.graphs, self.faults = graphs, faults
        self._known: dict[tuple[str, str], Type] = {}
        self._open: list[tuple[str, str]] = []

    def step(self, graph: str, name: str) -> Type:
        step = self.graphs[graph].steps[name]
        return self._one((graph, name), step.place, lambda: t.without_choices(step.kind.result(self.written(graph, name))))

    def output(self, graph: str) -> Type:
        output = self.graphs[graph].output
        return self._one((graph, ""), f"graphs.{graph}", lambda: t.without_choices(output.type(self.anywhere(graph)))) if output else ANY

    def written(self, graph: str, name: str) -> Written:
        """The settings of a step, seen without a certain place: every step it reads counts as run."""
        return self.graphs[graph].steps[name].written.seen(self.anywhere(graph))

    def heads(self, graph: str) -> dict[str, Callable[[], Type]]:
        """What a reference in this graph can begin with."""
        found = self.graphs[graph]
        return {"input": lambda: found.input, "back": lambda: BACK,
                **{name: lambda name=name: self.step(graph, name) for name in found.steps}}

    def anywhere(self, graph: str) -> v.Known:
        return v.Known(self.heads(graph), frozenset(self.graphs[graph].steps), loose=True)

    def _one(self, key: tuple[str, str], place: str, work_out: Callable[[], Type]) -> Type:
        if key not in self._known:
            if key in self._open:
                self.faults.add(place, "what comes out of it depends on itself")
                return ANY
            self._open.append(key)
            self._known[key] = work_out()
            self._open.pop()
        return self._known[key]


def _document(content: bytes | None, faults: Faults) -> dict[str, Any]:
    """`workflow.json`: UTF-8, no key twice, no number that is none."""
    def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        for name, count in Counter(name for name, _ in pairs).items():
            if count > 1:
                raise ValueError(f"the key {name!r} stands twice in one object")
        return dict(pairs)

    def number(text: str) -> Any:
        found = float(text) if set(text) & set(".eE") else int(text) if len(text) < 20 else math.inf
        if not abs(found) <= MOST_NUMBER:
            raise ValueError(f"the number {text[:20]} is too large")
        return found

    def no_number(text: str) -> Any:
        raise ValueError(f"{text} is no number")

    try:
        if content is None:
            raise ValueError("is missing")
        if len(content) > MOST_JSON:
            raise ValueError(f"has {len(content)} bytes, at most {MOST_JSON} are allowed")
        found = json.loads(content.decode("utf-8"), object_pairs_hook=once, parse_int=number, parse_float=number, parse_constant=no_number)
        level, inside = 0, [found]
        while inside := [one for value in inside if isinstance(value, (dict, list))
                         for one in (value.values() if isinstance(value, dict) else value)]:
            level += 1
            if level > MOST_NESTED:
                raise ValueError(f"is nested more than {MOST_NESTED} levels deep")
        if not isinstance(found, dict):
            raise ValueError("must be an object")
        return found
    except ValueError as exc:  # also what is no JSON or no UTF-8
        faults.add("workflow.json", str(exc))
        raise Refused(faults.found) from None


def _named(steps: Iterable[Any]) -> list[dict[str, Any]]:
    return [step for step in steps if isinstance(step, dict) and isinstance(step.get("id"), str)]


class _Reader:
    def __init__(self, files: Mapping[str, bytes], product: Product):
        self.faults = Faults()
        # As it was given when nothing has to be left out: it can be one that reads a file only when it is asked for it.
        self.files, self.product = {path: files[path] for path in files if path not in SIGNING} if set(SIGNING) & set(files) else files, product
        self.raw = _document(files.get("workflow.json"), self.faults)
        self.types = Types(self.faults)
        self.forms = v.Forms(self.faults, self.files)
        self.versions: dict[str, set[str]] = {"kinds": set(), "operations": set(), "workflows": set()}
        self.named: set[str] = {"workflow.json"}  # files that something names
        self.scripts: list[tuple[str, str]] = []  # path, and where it runs
        self.people: dict[str, set[str]] = {}  # graph -> its steps that ask a person
        self.graphs: dict[str, Graph] = {}
        self.results = Results(self.graphs, self.faults)

    def fault(self, place: str, text: str) -> None:
        self.faults.add(place, text)

    # ------------------------------------------------------------ the whole

    def package(self) -> Package:
        raw = self.raw
        self._file_names()
        self._keys(raw, KEYS, "workflow.json")
        if type(raw.get("format")) is not int or raw["format"] != FORMAT:
            self.fault("format", f"this version of the app reads format {FORMAT}, not {raw.get('format')!r}")
            self.faults.stop()
        self.types.name(raw.get("types", {}), "types")
        form = f.read(raw.get("input"), "input", self.types)
        for name, one in form.items():
            self._no_choices(one.type, f"input.{name}")
        for name in {"expectedCredits", "input"} & set(form):
            self.fault(f"input.{name}", "this name is taken by the app")
        if raw.get("domain") not in get_args(WorkflowDomain):
            self.fault("domain", f"must be a workshop of the app: {listed(get_args(WorkflowDomain))}")
        prompt = raw.get("promptField")
        if not isinstance(prompt, str) or prompt not in form or t.misfit(form[prompt].type.but(null=False), t.TEXT):
            self.fault("promptField", f"must name a field of \"input\" that is a text: the one the text box of the workshop fills; "
                                      f"there are {listed(form)}")
        stages = self._stages(raw.get("stages"))
        self._graphs(raw.get("graphs"), form, {stage.id for stage in stages})
        outcome = self._outcome(raw.get("outcome"))
        for what in self.versions:
            self._versions(what, raw.get(what, {}))
        platforms, modules = self._names("platforms", PLATFORMS), self._names("modules", tuple(sorted(GUARDED)))
        self._named_files(platforms)
        self._skills()
        self._scripts(modules)
        for path in sorted(set(self.files) - self.named):
            self.fault(path, "no step names this file")
        if len(self.forms.asked) > MOST_COMPARED:
            self.fault("graphs", f"a package has at most {MOST_COMPARED} comparisons, this one has {len(self.forms.asked)}")
        self.faults.stop()  # what follows relies on a package that is written right

        self._itself()
        orders = {name: in_order(graph, self.faults) for name, graph in self.graphs.items()}
        for graph in self.graphs.values():
            if len(graph.steps) * graph.rounds() > MOST_STEPS:
                self.fault(graph.place, f"can run {len(graph.steps) * graph.rounds()} steps in the worst case, "
                                        f"at most {MOST_STEPS} are allowed")
        self.faults.stop()  # nor do the walks end without this

        flows = {name: self._flow(graph, orders[name]) for name, graph in self.graphs.items()}
        self._outcome_at_the_ends(outcome, flows["main"])
        size = self._size()
        self._cloud(flows["main"])
        self._after_an_export()
        self.faults.stop()
        return Package(
            files=self.files, domain=raw["domain"], prompt_field=prompt, versions={what: dict(raw.get(what, {})) for what in self.versions},
            platforms=platforms, modules=modules, form=form, stages=stages, graphs=self.graphs, outcome=outcome, flows=flows,
            results=self.results, size=size)

    def _keys(self, raw: Any, keys: Mapping[str, bool], place: str) -> bool:
        """`keys`: name -> whether it has to be there."""
        if not isinstance(raw, dict):
            self.fault(place, f"must be an object with {listed(keys)}")
            return False
        if more := set(raw) - set(keys):
            self.fault(place, f"there is no key {listed(more)} here; there are {listed(keys)}")
        lacking = [name for name, needed in keys.items() if needed and name not in raw]
        if lacking:
            self.fault(place, f"lacks {listed(lacking)}")
        return not lacking

    def _word(self, place: str, raw: Any) -> bool:
        good = isinstance(raw, str) and t.NAME.fullmatch(raw) is not None and raw == raw.lower()
        if not good:
            self.fault(place, f"must be a name in small letters: {t.NAMED}")
        return good

    def _names(self, key: str, allowed: Sequence[str]) -> tuple[str, ...]:
        """A list of different names out of `allowed`; none when the key is left out."""
        raw = self.raw.get(key, [])
        if not isinstance(raw, list) or not all(isinstance(one, str) and one in allowed for one in raw) or len(set(raw)) != len(raw) \
                or key in self.raw and not raw:
            self.fault(key, f"must be a list of one or more of {', '.join(allowed)}, or be left out")
            return ()
        return tuple(raw)

    def _versions(self, what: str, raw: Any) -> None:
        there = getattr(self.product, "parts" if what == "workflows" else what)
        used = {name: there[name].version for name in sorted(self.versions[what]) if name in there}
        if not isinstance(raw, dict):
            self.fault(what, "must be an object: name -> version")
            return
        for name in sorted({*raw, *used}):
            if name not in used:
                self.fault(f"{what}.{name}", f"no step uses it; used are {listed(used)}")
            elif type(raw.get(name)) is not int or raw[name] != used[name]:
                self.fault(f"{what}.{name}", f"this version of the app has version {used[name]}, the package names {raw.get(name)!r}")

    def _stages(self, raw: Any) -> tuple[Stage, ...]:
        if not isinstance(raw, list) or not 0 < len(raw) <= MOST_STAGES:
            self.fault("stages", f"must be a list of 1 to {MOST_STAGES} sections of the page")
            return ()
        found: dict[str, Stage] = {}
        for n, one in enumerate(raw):
            if self._keys(one, {"id": True, "label": True}, f"stages[{n}]") and self._word(f"stages[{n}].id", one["id"]):
                if one["id"] in found:
                    self.fault(f"stages[{n}].id", f"{one['id']!r} is there already")
                found[one["id"]] = Stage(one["id"], f.labels(one["label"], f"stages[{n}].label", self.faults))
        return tuple(found.values())

    def _no_choices(self, kind: Type, place: str) -> None:
        if any(one.choices for one in kind.inside()):
            self.fault(place, "there is no result yet that the choices of an input could come from; write them down")

    # ------------------------------------------------------------ graphs and steps

    def _graphs(self, raw: Any, form: Mapping[str, f.Field], stages: set[str]) -> None:
        if not isinstance(raw, dict) or "main" not in raw or len(raw) > MOST_GRAPHS:
            self.fault("graphs", f"must be an object with \"main\" and, for \"run\" steps, others; {MOST_GRAPHS} at most")
            return
        names: Counter[str] = Counter()
        for graph in raw.values():
            steps = graph.get("steps") if isinstance(graph, dict) else None
            names.update(step["id"] for step in _named(steps if isinstance(steps, list) else []))
        if sum(names.values()) > MOST_WRITTEN:
            self.fault("graphs", f"a package has at most {MOST_WRITTEN} steps, this one has {sum(names.values())}")
            self.faults.stop()
        self.graph_names = [name for name in raw if self._word(f"graphs.{name}", name)]
        seen: set[str] = set()
        for name in self.graph_names:
            self._graph(name, raw[name], form, stages, names, seen)
        for stage in sorted(stages - seen):
            self.fault("stages", f"no step stands in {stage!r}")

    def _graph(self, name: str, raw: Any, form: Mapping[str, f.Field], stages: set[str], names: Counter[str], seen: set[str]) -> None:
        place, child = f"graphs.{name}", name != "main"
        if not self._keys(raw, {"entry": True, "steps": True, **({"input": True, "output": True} if child else {})}, place):
            return
        if child:
            takes = t.record(**self.types.properties(raw["input"], f"{place}.input"))
            self._no_choices(takes, f"{place}.input")
        else:
            takes = t.record(**{field_: one.type for field_, one in form.items()})
        steps = raw["steps"]
        if not isinstance(steps, list) or not steps:
            self.fault(f"{place}.steps", "must be a list of steps")
            return
        there = [step["id"] for step in _named(steps)]
        self.people[name] = {step["id"] for step in _named(steps) if self._asks(step.get("kind"))}
        found: dict[str, StepSpec] = {}
        for n, step in enumerate(steps):
            if one := self._step(step, f"{place}.steps[{n}]", name, there, names, stages):
                found[one.id] = one
                seen.add(one.stage)
        output = None
        if child:
            output = self.forms.value(raw["output"], f"{place}.output", named=True)
            if not isinstance(output, v.Fields) or not output.fields:
                self.fault(f"{place}.output", "must be an object: name -> value, what this graph hands on")
                output = None
            else:
                self._no_texts(output)
        self.graphs[name] = Graph(name, place, takes, self._ways(raw["entry"], f"{place}.entry", there, name, entry=True), found, output)

    def _asks(self, kind: Any) -> bool:
        return isinstance(kind, str) and kind in self.product.kinds and self.product.kinds[kind].by == "person"

    def _step(self, raw: Any, place: str, graph: str, there: list[str], names: Counter[str], stages: set[str]) -> StepSpec | None:
        if not self._keys(raw, dict.fromkeys(STEP_KEYS, True), place) or not self._word(f"{place}.id", raw["id"]):
            return None
        name, place = raw["id"], f"graphs.{graph}.steps.{raw['id']}"
        if names[name] > 1:
            self.fault(place, "another step of the package has this id")
        if name in WORDS or name.startswith("gate_"):
            self.fault(place, f"a step cannot be called {listed(WORDS)}, nor begin with gate_")
        if not isinstance(raw["stage"], str) or raw["stage"] not in stages:
            self.fault(f"{place}.stage", f"must be one of {listed(stages)}")
        kind = self.product.kinds.get(raw["kind"]) if isinstance(raw["kind"], str) else None
        if kind is None:
            self.fault(f"{place}.kind", f"must be one of {listed(self.product.kinds)}")
            return None
        self.versions["kinds"].add(kind.name)
        if kind.delivers and graph != "main":
            self.fault(f"{place}.kind", f"{kind.name!r} stands only in \"main\"")
        written = self._settings(kind.settings, raw["settings"], f"{place}.settings", graph, kind.words, kind.rules)
        label = f.labels(raw["label"], f"{place}.label", self.faults)
        return StepSpec(name, kind, raw["stage"] if isinstance(raw["stage"], str) else "", label, written,
                        self._ways(raw["next"], f"{place}.next", there, graph), place)

    def _ways(self, raw: Any, place: str, there: list[str], graph: str, entry: bool = False) -> tuple[Way, ...]:
        if raw is None or isinstance(raw, str):
            return (Way(place, None, self._target(raw, place, there, entry)),)
        if not isinstance(raw, list) or not 0 < len(raw) <= v.MOST_CASES:
            self.fault(place, f"must be the id of a step{'' if entry else ', null for the end'}, or a list of 1 to {v.MOST_CASES} cases "
                              f"with {listed(WAY_KEYS)}")
            return (Way(place, None, None),)
        found = []
        for n, one in enumerate(raw):
            at, last = f"{place}[{n}]", n == len(raw) - 1
            if not self._keys(one, {key: key == "to" for key in WAY_KEYS if not (entry and key in ("times", "then"))}, at):
                continue
            if last == ("when" in one):
                self.fault(at, "the last case has no \"when\", so that there is always a way on" if last else
                           "only the last case has no \"when\"")
            if ("times" in one) != ("then" in one):
                self.fault(at, "\"times\" and \"then\" stand together: how often this way is taken, and where it leads afterwards")
            elif "times" in one and (type(one["times"]) is not int or not 1 <= one["times"] <= MOST_ROUNDS):
                self.fault(f"{at}.times", f"must be a whole number from 1 to {MOST_ROUNDS}")
                one = {**one, "times": 1}
            say = one.get("say", {})
            if not isinstance(say, dict) or "say" in one and not say or set(say) - set(SAYS):
                self.fault(f"{at}.say", "must be an object with \"note\" (a text), \"items\" (a list of {key, note}) or both")
                say = {}
            say = {name: self.forms.value(value, f"{at}.say.{name}") for name, value in say.items()}
            for node in say.values():
                self._no_texts(node)
            found.append(Way(
                at, self.forms.condition(one["when"], f"{at}.when") if "when" in one else None,
                self._target(one["to"], f"{at}.to", there, entry), one.get("times"),
                self._target(one["then"], f"{at}.then", there, entry) if "then" in one else None,
                f.labels(one["why"], f"{at}.why", self.faults, 400) if "why" in one else None, say))
        return tuple(found) or (Way(place, None, None),)

    def _target(self, raw: Any, place: str, there: list[str], entry: bool) -> str | None:
        if raw is None and not entry or isinstance(raw, str) and raw in there:
            return raw
        self.fault(place, f"must be a step of this graph{'' if entry else ', or null for the end'}; there are {listed(there)}")
        return None

    # ------------------------------------------------------------ settings

    def _settings(self, settings: Mapping[str, Setting], raw: Any, place: str, graph: str, words: Any, rules: Any) -> Written:
        nodes: dict[str, Any] = {}
        self._keys(raw, {name: setting.default is REQUIRED for name, setting in settings.items()}, place)
        for name, one in raw.items() if isinstance(raw, dict) else ():
            node = self._setting(settings[name].takes, one, f"{place}.{name}", graph) if name in settings else None
            if node is not None:
                nodes[name] = node
        for name, node in nodes.items():
            takes = settings[name].takes
            if isinstance(takes, Packs) and takes.what == "script":
                self.scripts.append((node.path, nodes[takes.runs_in].plain if takes.runs_in in nodes else "python"))
        return Written(settings, nodes, place, words, rules, self.product, lambda name: self.graphs[name].input, self.results.output,
                       v.Known({}, frozenset()))

    def _setting(self, takes: Any, raw: Any, place: str, graph: str) -> Any:
        if isinstance(takes, Fixed):
            if reason := t.mismatch(raw, takes.type):
                self.fault(place, reason)
                return None
            return self.forms.value(raw, place)
        if isinstance(takes, Worked):
            return self._worked(takes, raw, place)
        if isinstance(takes, Said):
            if takes.worked and isinstance(raw, dict) and set(raw) & set().union(*v.FORMS.values()):
                node = self._worked(takes.worked, raw, place)
                for one in v.nodes(node):
                    if isinstance(one, v.Plain):
                        self.fault(one.place, f"a text for a person that is written here needs {listed(f.LANGUAGES)}, "
                                              "and that only works for the whole setting")
                return node
            label = v.Label(place, f.labels(raw, place, self.faults, takes.limit))
            return v.PerEntry(place, label) if takes.worked and takes.worked.per_entry else label
        if isinstance(takes, Declares):
            kind = self.types.read(raw, place)
            if kind.kind not in ("object", "any") or kind.null:
                self.fault(place, "must be an object with \"properties\"")
            if not takes.files and any(one.format in (*t.FILES, *t.ASSETS) for one in kind.inside()):
                self.fault(place, "holds no files and no assets here, only texts, numbers, true or false, colours and choices")
            return v.Declared(place, kind)
        if isinstance(takes, Asks):
            return f.Asked(place, f.read(raw, place, self.types))
        if isinstance(takes, Refers):
            return self._refers(takes, raw, place, graph)
        if isinstance(takes, Packs):
            return self._packs(takes, raw, place)
        return self._group(takes, raw, place, graph)

    def _worked(self, takes: Worked, raw: Any, place: str) -> v.Node:
        node = self.forms.value(raw, place, takes.named)
        if not takes.text:
            self._no_texts(node)
        return v.PerEntry(place, node) if takes.per_entry else node

    def _no_texts(self, node: v.Node) -> None:
        for one in v.nodes(node):
            if isinstance(one, v.Fill):
                self.fault(one.place, "a text of the package cannot be filled in here: it would get into the records of the run. "
                                            "Hand on the values, and "
                                      "fill it in where a model gets it")

    def _refers(self, takes: Refers, raw: Any, place: str, graph: str) -> v.Plain | None:
        if takes.to in ("workflow", "operation"):
            allowed: Any = getattr(self.product, "parts" if takes.to == "workflow" else "operations")
            if isinstance(raw, str):
                self.versions[takes.to + "s"].add(raw)
        else:
            allowed = self.people[graph] if takes.to == "person" else [name for name in self.graph_names if name != "main"]
        if isinstance(raw, str) and raw in allowed:
            if takes.to == "operation":
                return v.Meant(place, raw, self.product.operations[raw])
            return v.Named(place, raw) if takes.to == "person" else v.Plain(place, raw)
        self.fault(place, {
            "graph": f"must be a graph of the package other than \"main\"; there are {listed(allowed)}",
            "person": f"must be a step of this graph that asks a person; there are {listed(allowed)}",
            "workflow": f"must be a workflow of the app that can be a part; there are {listed(allowed)}",
            "operation": f"must be an operation of the app; there are {listed(allowed)}"}[takes.to])
        return None

    def _group(self, takes: Group, raw: Any, place: str, graph: str) -> Any:
        def one(raw: Any, place: str) -> Written:
            return self._settings(takes.settings, raw, place, graph, takes.words, takes.rules)

        if not takes.many:
            return one(raw, place)
        if takes.many == "list":
            if isinstance(raw, list) and raw:
                return [one(entry, f"{place}[{n}]") for n, entry in enumerate(raw)]
            self.fault(place, f"must be a list of objects with {listed(takes.settings)}")
        elif isinstance(raw, dict) and raw:
            for name in raw:
                self._word(f"{place}.{name}", name)
            return {name: one(entry, f"{place}.{name}") for name, entry in raw.items()}
        else:
            self.fault(place, f"must be an object: name -> an object with {listed(takes.settings)}")
        return None

    # ------------------------------------------------------------ files

    def _file_names(self) -> None:
        if len(self.files) > MOST_FILES:
            self.fault("workflow.json", f"a package has at most {MOST_FILES} files, this one has {len(self.files)}")
            self.faults.stop()
        known: dict[str, str] = {}
        for path in sorted(self.files):
            parts = path.split("/")
            if path != "workflow.json" and (len(parts) < 2 or parts[0] not in FOLDERS):
                self.fault(path, f"lies in none of the folders {', '.join(FOLDERS)}")
            for part in parts:
                if not FILE_NAME.fullmatch(part) or part.split(".")[0].strip().upper() in RESERVED:
                    self.fault(path, "a file or a folder is named with letters, digits, spaces and . _ ( ) + -, "
                                     "and not as Windows reserves it")
                    break
            if known.setdefault(path.lower(), path) != path:
                self.fault(path, f"differs from {known[path.lower()]!r} only in capital letters")

    def _text(self, path: str) -> str | None:
        """A text file of the package. One that is none is told once."""
        try:
            return self.files[path].decode("utf-8")
        except UnicodeDecodeError:
            self.fault(path, "is not a text in UTF-8")
            return None

    def _below(self, folder: str) -> list[str]:
        return [path for path in self.files if path.startswith(folder + "/")]

    def _named_files(self, platforms: tuple[str, ...]) -> None:
        """What values name with `file` and `fill`, and the programs for every platform."""
        size = sum(len(self.files[path]) for path in self.files if path.startswith(("prompts/", "scripts/")))
        if size > MOST_TEXT:
            self.fault("prompts", f"prompts and scripts have {size} bytes together, at most {MOST_TEXT} are allowed")
            self.faults.stop()
        programs: set[str] = set()
        for node in self.forms.named:
            parts = node.path.split("/")
            if parts[0] == "programs":
                good = len(parts) == 2 and bool(self._below(node.path))
                programs.update([parts[1]] if good else [])
            else:
                good = parts[0] == "files" and (node.path in self.files or bool(self._below(node.path)))
            if good:
                self.named.update([node.path] if node.path in self.files else self._below(node.path))
            else:
                there = [*self._below("files"), *sorted({"/".join(path.split("/")[:2]) for path in self._below("programs")})]
                self.fault(node.place, f"there is no {node.path!r}; a value names a file or a folder below files/, or programs/<name>; "
                                       f"there are {listed(there)}")
        for name in sorted(programs):
            for platform in platforms:
                if not self._below(f"programs/{name}/{platform}"):
                    self.fault(f"programs/{name}", f"has nothing for {platform}, which \"platforms\" names")
        found = {path: path.split("/")[2] if path.count("/") > 2 else "" for path in self._below("programs")}
        for path, platform in found.items():
            if platform not in platforms:
                self.fault(path, "a program lies in programs/<name>/<platform>/, for one of the \"platforms\" the package names: "
                                 f"{listed(platforms)}")
        if platforms and not found:
            self.fault("platforms", "stands only in a package that has programs/")
        for fill in self.forms.fills:
            self._fill(fill)

    def _fill(self, fill: v.Fill) -> None:
        if fill.path not in self.files or not fill.path.startswith("prompts/"):
            self.fault(fill.place, f"there is no text {fill.path!r}; there are {listed(self._below('prompts'))}")
            return
        self.named.add(fill.path)
        text = self._text(fill.path)
        if text is not None:
            self._places(text, set(fill.values), fill.place, fill.path)

    def _places(self, text: str, values: set[str], place: str, where: str) -> None:
        places = set(v.PLACE.findall(text))
        if "{{" in v.PLACE.sub("", text):
            self.fault(where, "a place is written {{name}}, with letters, digits and _")
        if places - values:
            self.fault(place, f"{where} has places without a value: {listed(places - values)}")
        if values - places:
            self.fault(place, f"{where} has no place for {listed(values - places)}; it has {listed(places)}")

    def _packs(self, takes: Packs, raw: Any, place: str) -> v.Node | None:
        def path_of(raw: Any, place: str, good: Callable[[str], bool], what: str, there: list[str]) -> str | None:
            path = raw.get("file") if isinstance(raw, dict) and set(raw) == {"file"} else None
            if isinstance(path, str) and good(path):
                return path
            self.fault(place, f"must be {{\"file\": \"{what}\"}}; there are {listed(there)}")
            return None

        if takes.what == "script":
            path = path_of(raw, place, lambda path: path in self.files and SCRIPT.fullmatch(path) is not None, "scripts/<name>.py",
                           self._below("scripts"))
            return v.File(place, path, False) if path else None
        if not isinstance(raw, list) or not raw:
            self.fault(place, "must be a list, or be left out")
            return None
        found = []
        for n, one in enumerate(raw):
            chapters = takes.what == "chapters"
            skills = sorted({"/".join(path.split("/")[:2]) for path in self._below("skills") if path.count("/") > 1})
            texts = [path for path in self._below("skills") if path.endswith(".md")]
            path = path_of(one, f"{place}[{n}]", lambda path: path in (texts if chapters else skills),
                           "skills/<name>/<chapter>.md" if chapters else "skills/<name>", texts if chapters else skills)
            if path:
                found.append(v.File(f"{place}[{n}]", path, not chapters))
                self.named.update([path] if chapters else self._below(path))
                if chapters:
                    self._text(path)
        return v.Several(place, tuple(found))

    def _skills(self) -> None:
        for path in self._below("skills"):
            folder = "/".join(path.split("/")[:2])
            if path.count("/") < 2 or f"{folder}/SKILL.md" not in self.files:
                self.fault(folder, "a skill is a folder with a SKILL.md")

    def _scripts(self, modules: tuple[str, ...]) -> None:
        """Every script that is named, with those it imports: whether it can be used where it runs."""
        sources: dict[str, Source | None] = {}
        used: set[str] = set()
        told: set[tuple[str, str]] = set()
        todo = list(self.scripts)
        for path, _ in self.scripts:
            source = self._source(path, sources)
            if source and not source.runs:
                self.fault(path, "needs a function `def run(values, files, out)`")
        while todo:
            path, where = todo.pop()
            if (path, where) in told:
                continue
            told.add((path, where))
            self.named.add(path)
            source = self._source(path, sources)
            for line, module in source.imports if source else ():
                if f"scripts/{module}.py" in self.files:
                    todo.append((f"scripts/{module}.py", where))
                elif module in GUARDED:
                    used.add(module)
                    if module not in modules:
                        self.fault(path, f"line {line}: {module} can reach the network, start programs or load native code; "
                                         "name it in \"modules\", so that the "
                                         "person is told")
                elif module not in FREE | ALSO[where]:
                    self.fault(path, f"line {line}: {module} cannot be imported by a script that runs in {where}; "
                                     "allowed are the other files in scripts/, "
                                     f"{', '.join(sorted(ALSO[where]))}, and of Python itself what does no harm; "
                                     f"{listed(GUARDED)} have to be named in \"modules\"")
        for module in sorted(set(modules) - used):
            self.fault("modules", f"no script imports {module}")

    def _source(self, path: str, known: dict[str, Source | None]) -> Source | None:
        if path not in known:
            known[path] = None
            name = path.removeprefix("scripts/").removesuffix(".py")
            if name in FREE | GUARDED | ALSO["python"] | ALSO["blender"]:
                self.fault(path, "a module of this name exists already, and a script that imports it could get either")
            text = self._text(path)
            if text is not None:
                try:
                    known[path] = read_source(text)
                except ValueError as exc:
                    self.fault(path, str(exc))
            for line, word in known[path].evaluates if known[path] else ():
                self.fault(path, f"line {line}: {word} runs a text as a program, which nobody could check beforehand")
        return known[path]

    # ------------------------------------------------------------ what can happen

    def _itself(self) -> None:
        """No graph runs itself, and every graph is used."""
        runs = {name: {child for step in graph.steps.values() for child in _runs(step)} for name, graph in self.graphs.items()}
        done: set[str] = set()

        def down(name: str, above: tuple[str, ...]) -> None:
            if name in above:
                self.fault(f"graphs.{name}", f"runs itself: {' > '.join((*above[above.index(name):], name))}")
            elif name not in done:
                for child in sorted(runs[name]):
                    down(child, (*above, name))
                done.add(name)

        down("main", ())
        for name in sorted(set(self.graphs) - done):
            self.fault(f"graphs.{name}", "no step that can be reached runs this graph")
        self.faults.stop()

    def _flow(self, graph: Graph, order: list[str]) -> Flow:
        flow = Flow(graph, self.results.heads(graph.name), order, worlds(graph, self.faults))
        reached = set().union(*flow.places)
        for step in graph.steps.values():
            if step.id not in reached:
                self.fault(step.place, "no way leads to this step")
        for world in flow.worlds:
            self._leads(graph.entry, flow.known(NOWHERE, world, self.faults))
        for step, world, place in flow.each():
            step.written.seen(flow.known(place, world, self.faults)).check()
            self._leads(step.ways, flow.known(after(step.id, place), world, self.faults))
        if graph.output:
            for world, ends in zip(flow.worlds, flow.ends):
                for place in {end.place for end in ends}:
                    known = flow.known(place, world, self.faults)
                    for node in graph.output.fields.values():
                        v.fit(node, ANY, known)
                        self._nothing_packed(node)
        self._never([*(step.place for step in graph.steps.values() if step.id in reached), f"{graph.place}.entry", f"{graph.place}.output"],
                    flow.known(NOWHERE, {}))
        self._whys(graph, flow)
        for step in graph.steps.values():
            self._unread(graph, step)
        return flow

    def _never(self, places: Sequence[str], known: v.Known) -> None:
        """Comparisons that cannot come true: with a value that never comes, or at a place where the answer is certain."""
        for test in self.forms.asked:
            if any(test.of.place.startswith((f"{place}.", f"{place}[")) for place in places) and (reason := test.never(known)):
                self.fault(test.of.place, reason)

    def _leads(self, ways: Sequence[Way], known: v.Known) -> None:
        for way, inside in v.possible(ways, known):
            for name, node in way.say.items():
                v.fit(node, SAYS[name], inside)
                self._nothing_packed(node)

    def _nothing_packed(self, node: v.Node) -> None:
        for one in v.nodes(node):
            if isinstance(one, v.File):
                self.fault(one.place, "a file of the package is named where it is used, not handed on")

    def _whys(self, graph: Graph, flow: Flow) -> None:
        """`why` stands where a run ends without having delivered anything, and only there."""
        delivers = {step.id for step in graph.steps.values() if step.kind.delivers}
        ends = [end for some in flow.ends for end in some]
        empty = {id(end.way) for end in ends if graph.name == "main" and not delivers & end.place.sure}
        for way in (*graph.entry, *(way for step in graph.steps.values() for way in step.ways)):
            if id(way) in empty and way.why is None:
                self.fault(way.place, "ends the run without a delivery; \"why\" has to say to the person what the reason is")
            elif id(way) not in empty and way.why is not None:
                self.fault(way.place, "\"why\" stands only where a way ends \"main\" without a delivery")

    def _unread(self, graph: Graph, step: StepSpec) -> None:
        """What a step leaves to others: a failure somebody has to look at, a question that nobody would answer."""
        if wanted := step.kind.must_read(step.written):
            read = [path[1:] for path in (*graph.read(), *(self.outcome.read() if graph.name == "main" else ())) if path[0] == step.id]
            if not any(path[:len(one)] == one[:len(path)] for path in read for one in wanted):
                names = " or ".join(".".join((step.id, *one)) for one in wanted)
                self.fault(f"{step.place}.settings", f"something later has to read {names}, or nobody learns of a failure")
        if step.kind.silent(step.written):
            for asking in {one for child in _runs(step) for one in self._always_ask(child)}:
                self.fault(f"{step.place}.settings", f"{asking.id!r} below it waits for a person in any case, "
                                                     "so nobody can say that it never asks")

    def _always_ask(self, graph: str) -> Iterator[StepSpec]:
        for step in self.graphs[graph].steps.values():
            if step.kind.stop(step.written) == "always":
                yield step
            for child in _runs(step):
                yield from self._always_ask(child)

    def _size(self) -> tuple[int, int]:
        """Steps and child runs of the longest run. Every counted way is taken as often as it may be, and all is made again each time."""
        known: dict[str, tuple[int, int]] = {}

        def longest(name: str) -> tuple[int, int]:
            if name not in known:
                graph, rounds = self.graphs[name], self.graphs[name].rounds()
                steps, runs = rounds * len(graph.steps), 0
                for step in graph.steps.values():
                    for child, most in step.kind.runs(self.results.written(name, step.id)):
                        below = longest(child) if child else (0, 0)
                        steps, runs = steps + rounds * most * below[0], runs + rounds * most * (1 + below[1])
                known[name] = steps, runs
            return known[name]

        steps, runs = longest("main")
        if steps > MOST_STEPS or runs > MOST_RUNS:
            self.fault("graphs.main", f"the longest run has {steps} steps and {runs} child runs; allowed are {MOST_STEPS} and {MOST_RUNS}. "
                                      "Lists with a smaller maxItems or fewer \"times\" make it shorter")
        return steps, runs

    # ------------------------------------------------------------ our server

    def _cloud(self, flow: Flow) -> None:
        """What makes the calculation on our server worth something: nothing is made before it, nothing is delivered without it."""
        graph = flow.graph
        clouds = {step.id for step in graph.steps.values() if step.kind.on_server}
        if not clouds:
            self.fault(graph.place, "needs a step that is worked out on our server (\"cloud\")")
            return
        early = sorted(kind.name for kind in self.product.kinds.values() if kind.early)
        for world, places in zip(flow.worlds, flow.places):
            for name, place in places.items():
                step = graph.steps[name]
                # Steps that can run before any cloud step: some way here has passed none.
                if not step.kind.early and not step.kind.on_server and not clouds & place.sure:
                    self.fault(step.place, f"a cloud step has to come first on every way; before it only {', '.join(early)} may stand")
            free = self._without_cloud(flow, world, places, clouds)
            for step in free:
                if step.kind.delivers:
                    self.fault(step.place, "can be reached without a step that uses a field of a cloud answer")

    def _without_cloud(self, flow: Flow, world: Any, places: Mapping[str, Any], clouds: set[str]) -> list[StepSpec]:
        """The steps that can be reached past every step that surely uses what the server answered."""
        seen: dict[str, None] = {}
        todo = [there for way, _ in v.possible(flow.graph.entry, flow.known(NOWHERE, world)) for there in way.leads()]
        while todo:
            name = todo.pop()
            if name is None or name in seen:
                continue
            seen[name] = None
            step = flow.graph.steps[name]
            if step.kind.on_server or not _uses(step.written.seen(flow.known(places[name], world)), clouds):
                todo += [there for way, _ in flow.ways(name, places[name], world) for there in way.leads()]
        return [flow.graph.steps[name] for name in seen]

    def _after_an_export(self) -> None:
        """What lets something out of a run ends the making (`paid.export`): behind it no step is done a second time, and our server
        works nothing out. The runs a step starts go on beside each other, so when one of them exports, this holds for all of them.
        A way back is said once, where it begins, and not for every step that would run again because of it."""
        behind = {name: {step: _behind(graph, step) for step in graph.steps} for name, graph in self.graphs.items()}
        without = {name: {step: _reached(graph, graph.entry, step) for step in graph.steps} for name, graph in self.graphs.items()}
        letting_out: dict[str, bool] = {}
        found: dict[str, str] = {}
        whole: set[str] = set()

        def lets_out(name: str) -> bool:
            if name not in letting_out:
                letting_out[name] = any(step.kind.exports(step.written) or any(map(lets_out, _runs(step))) for step in self.graphs[name].steps.values())
            return letting_out[name]

        def hold(graph: Graph, names: Iterable[str], by: str) -> None:
            for step in (graph.steps[name] for name in names):
                if step.kind.on_server:
                    found.setdefault(step.place, f"nothing is worked out on our server any more once {by} has exported something")
                for way in step.ways:
                    if any(there == step.id or step.id in behind[graph.name][there] and there in without[graph.name][step.id] for there in way.leads() if there):
                        found.setdefault(way.place, f"leads back to a step that has run, but by then {by} has exported something, which ends "
                                                    "the making")
                for name in _runs(step):
                    if name not in whole:
                        whole.add(name)
                        hold(self.graphs[name], self.graphs[name].steps, by)

        for graph in self.graphs.values():
            for step in graph.steps.values():
                beside = any(map(lets_out, _runs(step)))
                if beside or step.kind.exports(step.written):
                    after, before = behind[graph.name], without[graph.name][step.id]
                    hold(graph, [*([step.id] if beside else []),
                                 *(name for name in after[step.id] if name == step.id or name not in before or step.id not in after[name])], step.id)
        for place, text in found.items():
            self.fault(place, text)

    # ------------------------------------------------------------ what a run came to

    def _outcome(self, raw: Any) -> Outcome:
        if not self._keys(raw, OUTCOME, "outcome"):
            self.faults.stop()
        self.outcome = read_outcome(raw, self.forms)
        for locale, text in self.outcome.summary.items():
            self._places(text, set(self.outcome.values.fields), "outcome.values", f"outcome.summary.{locale}")
        for node in self.outcome.nodes():
            self._no_texts(node)
            self._nothing_packed(node)
        return self.outcome

    def _outcome_at_the_ends(self, outcome: Outcome, flow: Flow) -> None:
        heads = {name: head for name, head in self.results.heads("main").items() if name != "back"}
        asked: dict[v.Test, bool] = {}
        for world, ends in zip(flow.worlds, flow.ends):
            for place in {end.place for end in ends}:
                known = v.Known(heads, flow.steps, self.faults, sure=place.sure, may=place.may, narrowed=world, asked=asked)
                outcome.passed.check(known)
        # What is shown of a run that ended early leaves out what is not there.
        anywhere = v.Known(heads, flow.steps, self.faults, loose=True)
        for node in outcome.values.fields.values():
            v.fit(node, t.DATA.or_null(), anywhere)
        if outcome.reasons:
            v.fit(outcome.reasons, t.listing(t.TEXT).or_null(), anywhere)
        kind = outcome.asset.type(anywhere)
        if kind.kind not in ("null", "any") and kind.format not in t.ASSETS:
            self.fault("outcome.asset", f"must be an asset of the library or null, this is {t.called(kind)}")
        self._never(["outcome.passed"], v.Known(heads, flow.steps, asked=asked))


def _runs(step: StepSpec) -> list[str]:
    """The graphs of the package this step runs."""
    return [name for name, _ in step.kind.runs(step.written) if name]


def _behind(graph: Graph, start: str) -> dict[str, None]:
    """The steps that can come after `start`, on any way. `start` is one of them when a way leads back to it."""
    return _reached(graph, graph.steps[start].ways)


def _reached(graph: Graph, ways: Iterable[Way], but: str | None = None) -> dict[str, None]:
    """The steps these ways lead to, at once or later, without going through `but`."""
    seen: dict[str, None] = {}
    todo = list(ways)
    while todo:
        for there in todo.pop().leads():
            if there not in (None, but) and there not in seen:
                seen[there] = None
                todo += graph.steps[there].ways
    return seen


def _uses(written: Written, clouds: set[str]) -> bool:
    """Whether these settings surely read a cloud answer, whatever case applies. What a condition asks does not count."""
    def surely(node: v.Node, known: v.Known) -> bool:
        if isinstance(node, v.Reference):
            return node.path[0] in clouds
        if isinstance(node, v.Cases):
            return all(surely(case.use, inside) for case, inside in v.possible(node.cases, known))
        return any(surely(one, known) for one in node.inner())

    groups = [one for name in written.nodes if isinstance(written.settings[name].takes, Group) for one in written.groups(name)]
    return any(_uses(one, clouds) for one in groups) or \
        any(surely(node, written.known) for node in written.nodes.values() if isinstance(node, v.Node))
