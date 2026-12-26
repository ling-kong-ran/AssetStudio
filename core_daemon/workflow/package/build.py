"""From the public part of a package to a workflow of the base.

The graph is drawn from the front alone, so a run can be listed and shown without the package. Every step opens the package when it
runs, reads its settings and hands them to its kind. What the base stores of a run are results, input, and where it goes on.

In front of the package's own steps every graph has a hidden one, `<graph>.begin`, that chooses where it begins. `Before` puts steps
of the loader ahead of it."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import os
import platform
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence, TypedDict

from langgraph.graph import END

from ... import agent_files
from ...i18n import current_locale, tr
from ...store import Problem
from .. import gates, procs, workshop_steps
from ..kinds.base import Product, Step
from ..types import GraphSpec, NodeSpec, ResumeDecision, StageSpec, State, WorkflowDefinition
from . import forms as f, made, types as t, values as v
from .flow import Way
from .front import always_needed, mark, needed_for_mark
from .read import APP, FORMAT, Outcome, Package, read_outcome
from .types import ANY, Faults, Types

SILENCE = {"note": "", "items": []}
TARGET = "assetId"  # what a package can change is an entry of the library


@dataclass(frozen=True)
class Before:
    """Steps the loader puts in front of the package's own, in this order. `state`: the keys of the state they use, name -> type; a
    name begins with "_". `take` removes from what was handed in at the start what is theirs, and returns values for these keys. Of a
    run that is started again that is also what `take` returned the first time."""

    steps: Sequence[NodeSpec]
    state: Mapping[str, type] = field(default_factory=dict)
    take: Callable[[Any, dict[str, Any]], dict[str, Any]] = lambda store, given: {}


def definition(
    front: Mapping[str, Any], *, id: str, label: str, version: int, opened: Callable[[], Package], summary: str = "",
    before: Before = Before(()), product: Product = APP, shown: bool = False,
) -> WorkflowDefinition:
    """The workflow of a package. `opened` is asked by every step for the package this run belongs to; it raises when the package may
    not be opened now, and the run then stands at this step. `shown`: for looking at a run that was made with it, also when this
    version of the app can no longer carry it out."""
    if not shown or front["format"] != FORMAT or set(front["kinds"]) - set(product.kinds):
        usable(front, product)
    return _Builder(front, opened, before, product).definition(id, label, version, summary)


def usable(front: Mapping[str, Any], product: Product = APP) -> None:
    """Refuse a package this version of the app cannot carry out, before anything of it runs."""
    there = {"kinds": product.kinds, "operations": product.operations, "workflows": product.parts}
    if front["format"] != FORMAT or any(front[what].get(name, 0) > (known[name].version if name in known else 0)
                                        for what, known in there.items() for name in front[what]):
        raise Problem(409, tr("这个工作流需要更新版本的应用，请先更新"), code="WORKFLOW_NEEDS_UPDATE")
    if any(front[what][name] != known[name].version for what, known in there.items() for name in front[what]):
        raise Problem(409, tr("这个工作流正在按新版应用更新，稍后再来"), code="WORKFLOW_BEING_UPDATED")
    lacking = [f"kind {name}" for name in front["kinds"] if not product.kinds[name].can_run]
    lacking += [f"operation {name}" for name in front["operations"] if product.operations[name].run is None]
    if lacking:
        raise Problem(409, tr("应用还执行不了这个工作流用到的步骤：{names}", names=", ".join(lacking)), code="WORKFLOW_KIND_WITHOUT_RUN",
                      extra={"lacking": lacking})


def need_platform(front: Mapping[str, Any]) -> None:
    """Refuse a package that has programs for other computers than this one only."""
    if front["platforms"] and machine() not in front["platforms"]:
        raise Problem(409, tr("这个工作流不支持这台电脑的系统：{platform}", platform=machine()), code="WORKFLOW_PLATFORM")


def machine() -> str:
    """The platform of this computer, as `programs/<name>/<platform>/` names it."""
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    return f"{system}-{'arm64' if platform.machine().lower() in ('arm64', 'aarch64') else 'x64'}"


def reopen(front: Mapping[str, Any], graph: str, step: str, before: State, latest: State, said: Mapping[str, Any]) -> dict[str, Any]:
    """What a person says to `step` when the run goes back to it: values for its state. `before` is the state in front of the step,
    `latest` the newest one. With entries named the step gets its own last result, and makes only those; without, a step that makes
    entries makes all of them again. What was said counts for this step alone."""
    reads = next(one["reads"] for one in front["graphs"][graph]["steps"] if one["id"] == step)
    back = {name: said.get(name) or SILENCE[name] for name in SILENCE}
    if more := [name for name in SILENCE if back[name] and name not in reads]:
        raise Problem(422, tr("这个步骤不读取返工说明，不能带说明回退"), code="WORKFLOW_SAID_UNREAD", extra={"unread": more})
    key = _key(step)
    keep = key in latest and (back["items"] if "items" in reads else back["note"])
    if not keep:
        # An earlier round of the same run may have left one, and the step would keep what has not changed since then.
        forgotten = {key: None, "_memory": {name: one for name, one in before.get("_memory", {}).items() if name != step}} if key in before else {}
        return {"back": {**back, "to": step}, **forgotten}
    return {"back": {**back, "to": step}, key: latest[key],
            "_memory": {**before.get("_memory", {}), step: latest.get("_memory", {}).get(step, {})}}


def _key(step: str) -> str:
    return f"of_{step}"


class _Builder:
    def __init__(self, front: Mapping[str, Any], opened: Callable[[], Package], before: Before, product: Product):
        self.front, self.opened, self.before, self.product = front, opened, before, product
        self.marked = mark(front["input"])
        self.form = f.read(front["input"], "input", Types(Faults()), {**f.BOXES, "mark": ANY})
        self.outcome: Outcome = read_outcome(front["outcome"], v.Forms(Faults()))

    def definition(self, id: str, label: str, version: int, summary: str) -> WorkflowDefinition:
        stops: dict[str, set[str]] = {"key": set(), "every": set(), "always": set()}
        for graph in self.front["graphs"].values():
            for step in graph["steps"]:
                if step["stop"]:
                    stops[step["stop"]].add(step["id"])
        return WorkflowDefinition(
            id=id, domain=self.front["domain"], label=label, summary=summary, version=version, target=TARGET if self.marked else None,
            graphs={name: self._graph(name, graph) for name, graph in self.front["graphs"].items()},
            stages=[StageSpec(stage["id"], self._said(stage["label"])) for stage in self.front["stages"]],
            key_stops=frozenset(stops["key"]), every_stops=frozenset(stops["key"] | stops["every"]),
            prepare=self._prepare, digest=self._digest, needs=always_needed(self.front), target_needs=needed_for_mark(self.front))

    @staticmethod
    def _said(texts: Mapping[str, str]) -> str:
        return f.said(texts, current_locale())

    # ------------------------------------------------------------ the graph

    def _graph(self, name: str, graph: Mapping[str, Any]) -> GraphSpec:
        begin = f"{name}.begin"
        first = list(self.before.steps) if name == "main" else []
        chain = [*(step.id for step in first), begin]
        own = {"input": dict, "context": dict, "back": dict, "_goto": str, "_rounds": dict, "_result": dict, "_why": dict, "_memory": dict,
               **{_key(step["id"]): Any for step in graph["steps"]}, **(self.before.state if name == "main" else {})}
        runs = [(where, step["id"]) for where, one in self.front["graphs"].items() for step in one["steps"] if name in step["runs"]]
        return GraphSpec(
            name=name, state=TypedDict(f"State_{name}", own, total=False), entry=chain[0],  # type: ignore[operator, misc]
            nodes=[*(dataclasses.replace(step, next=after) for step, after in zip(first, chain[1:])),
                   NodeSpec(begin, begin, graph["steps"][0]["stage"], fn=self._begin(name), route=_on, routes=tuple(graph["entry"]),
                             hidden=True),
                   *(self._node(name, step) for step in graph["steps"])],
            output=None if name == "main" else lambda state: state["_result"],
            parent_node=runs[0][1] if len(runs) == 1 and runs[0][0] == "main" else None,
            reopen=lambda before, latest, step, said: reopen(self.front, name, step, before, latest, said))

    def _node(self, graph: str, step: Mapping[str, Any]) -> NodeSpec:
        asks = step["stop"] is not None
        refuse = self._ask(graph, step["id"], lambda question, step, decision: question.refuse(step, decision))
        kind, key = self.product.kinds[step["kind"]], _key(step["id"])
        return NodeSpec(
            step["id"], self._said(step["label"]), step["stage"], by=kind.by, hears=tuple(step["reads"]), gives=key, delivers=kind.delivers,
            when=tuple(step["when"]) if self.marked else ("new",), exports=step["exports"],
            entries=(lambda state: kind.entries(step["id"], state.get(key))) if kind.entries and "items" in step["reads"] else None,
            fn=self._run(graph, step["id"]), apply=self._apply(graph, step["id"]),
            route=_on, routes=tuple(there or END for there in step["leads"]),
            review=self._review(graph, step) if asks else None,
            judge=self._ask(graph, step["id"], lambda question, step, _: question.auto(step)) if asks else None,
            validate_decision=(lambda decision, state: refuse(state, decision)) if asks else None)

    # ------------------------------------------------------------ what the nodes do

    def _begin(self, graph: str) -> Callable[[State], dict[str, Any]]:
        def begin(state: State) -> dict[str, Any]:
            package = self.opened()
            now = _now(package, graph, state)
            way = v.first(package.graphs[graph].entry, now)
            return {"_goto": way.to, "back": _back(way, now, state, "")}

        return begin

    def _run(self, graph: str, name: str) -> Callable[[State], dict[str, Any]]:
        def run(state: State) -> dict[str, Any]:
            package = self.opened()
            spec = package.graphs[graph].steps[name]
            # What this step said the last time has been answered when the run comes here again.
            fresh = {"back": SILENCE} if state.get("back", {}).get("by") == name else {}
            if spec.kind.question is not None:
                return fresh
            with _step(package, graph, name, {**state, **fresh}) as step:
                result = _held(spec.kind.run(step), step)  # type: ignore[misc]
                return {**fresh, _key(name): result, "_memory": {**state.get("_memory", {}), name: step.memory}}

        return run

    def _ask(self, graph: str, name: str, answer: Callable[[Any, Step, Any], Any]) -> Callable[..., Any]:
        def ask(state: State, decision: ResumeDecision | None = None) -> Any:
            package = self.opened()
            with _step(package, graph, name, state) as step:
                return answer(package.graphs[graph].steps[name].kind.question, step, decision)

        return ask

    def _review(self, graph: str, step: Mapping[str, Any]) -> Callable[[State], Any]:
        ask = self._ask(graph, step["id"], lambda question, step, _: question.request(step))
        return lambda state: {**ask(state), "personOnly": True} if step["stop"] == "always" else ask(state)

    def _apply(self, graph: str, name: str) -> Callable[[State, ResumeDecision], dict[str, Any]]:
        def apply(state: State, decision: ResumeDecision) -> dict[str, Any]:
            package = self.opened()
            spec = package.graphs[graph].steps[name]
            update: dict[str, Any] = {}
            if spec.kind.question is not None:
                with _step(package, graph, name, state) as step:
                    update[_key(name)] = _held(spec.kind.question.result(step, decision), step)
            now = _now(package, graph, {**state, **update})
            way = v.first(spec.ways, now)
            person = spec.kind.question is not None and decision.get("sourceChannel") != "autopilot"
            there, rounds = _where(way, f"{name}.{spec.ways.index(way)}", dict(state.get("_rounds", {})), person)
            said = way.say and there == way.to
            back = _back(way, now, state, name) if said else SILENCE if state.get("back", {}).get("to") == name else None
            update.update({"_goto": there or END, "_rounds": rounds}, **({"back": back} if back is not None else {}))
            if there is None:
                # Here and not in `GraphSpec.output`: when the package cannot be opened, the run has to stand at this step.
                output = package.graphs[graph].output
                update.update({"_result": output.value(now)} if output else {"_why": dict(way.why or {})})
            return update

        return apply

    # ------------------------------------------------------------ the start and the end

    def _prepare(self, store: Any, given: dict[str, Any]) -> dict[str, Any]:
        given = dict(given)
        own = self.before.take(store, given)
        # Of a run that is started again: what this returned for it. No field of a form has these two names. What was marked is in
        # the context, also of such a run.
        kept = given.pop("input") if isinstance(given.get("input"), dict) else {}
        kept = {name: value for name, value in kept.items() if name != self.marked}
        context = workshop_steps.context_of(given.pop("context", None), frozenset({TARGET})) if self.marked else {}
        anew = set(given)
        given = {**kept, **given, **({self.marked: context[TARGET]} if context else {})}
        need_platform(self.front)
        values, wrong = f.filled_in(self.form, given)
        if self.marked in anew:
            wrong.insert(0, (self.marked, f"is what is marked, and is given as context.{TARGET}"))
        if wrong:
            raise Problem(422, tr("表单没有填对：{fields}", fields="; ".join(f"{name}: {reason}" for name, reason in wrong)), code="WORKFLOW_FORM",
                          extra={"fields": dict(wrong)})
        return {"input": {name: made.taken_in(store, value, self.form[name].type, kept=name not in anew) for name, value in values.items()},
                **({"context": context} if context else {}), **own}

    def _digest(self, state: State) -> dict[str, Any]:
        now = _now(None, "main", state, list(state))
        why = state.get("_why") or {}

        def found(node: v.Node | None) -> Any:
            """None when the run ended before the step that is read."""
            try:
                return node.value(now) if node else None
            except LookupError:
                return None

        try:
            passed = self.outcome.passed.holds(now)
        except LookupError:
            passed = False
        values = found(self.outcome.values)
        return {"assetId": found(self.outcome.asset), "passed": passed and not why,
                "summary": "" if values is None else v.filled(self._said(self.outcome.summary), values),
                "reasons": [*([self._said(why)] if why else []), *(found(self.outcome.reasons) or [])]}


def _on(state: State) -> str:
    return state["_goto"]


def _where(way: Way, key: str, rounds: dict[str, int], person: bool) -> tuple[str | None, dict[str, int]]:
    """Where a way leads now. A round that a person asked for is not counted, and what is made for it may be corrected as often as at
    the start. How often the person wants work to be sent back limits the ways that say something; one without a word only goes on
    with what is not done yet."""
    if person:
        return way.to, {} if way.say else rounds
    if way.times is None:
        return way.to, rounds
    most = min(way.times, gates.context().policy()["maxRework"]) if way.say else way.times
    if rounds.get(key, 0) >= most:
        return way.then, rounds
    return way.to, {**rounds, key: rounds.get(key, 0) + 1}


def _back(way: Way, now: v.Now, state: State, name: str) -> dict[str, Any]:
    """What is said on this way, and by which step. Who only hands on what was said to it does not say it."""
    if not way.say:
        return state.get("back", SILENCE)
    handed_on = all(path[0] == "back" for path in v.paths(v.nodes(*way.say.values())))
    return {**SILENCE, **{word: node.value(now) for word, node in way.say.items()},
            "by": state.get("back", {}).get("by", name) if handed_on else name}


def _now(package: Package | None, graph: str, state: State, keys: Sequence[str] = ()) -> v.Now:
    steps = package.graphs[graph].steps if package else [key.removeprefix("of_") for key in keys if key.startswith("of_")]

    def text(path: str) -> str:
        return package.files[path].decode("utf-8")  # type: ignore[union-attr]

    results = {name: state[_key(name)] for name in steps if state.get(_key(name)) is not None}
    return v.Now({"input": state["input"], "back": state.get("back", SILENCE), **results}, text, lambda texts: f.said(texts, current_locale()))


# ---------------------------------------------------------------- one step

@contextlib.contextmanager
def _step(package: Package, graph: str, name: str, state: State) -> Iterator[Step]:
    ctx = gates.context()
    now = _now(package, graph, state)
    spec = package.graphs[graph].steps[name]
    written = package.results.written(graph, name)
    result = v.settled(spec.kind.result(written), now)
    unpacked = _Unpacked(Path(ctx.store.root), package, ctx.run_id, name)
    try:
        memory = copy.deepcopy(state.get("_memory", {}).get(name, {}))
        yield Step(name, spec.written.value(now), result, ctx, state.get(_key(name)), memory, unpacked, written.type)
    finally:
        unpacked.close()


def _held(result: Any, step: Step) -> Any:
    """What a step gave, when it is what the package declares."""
    if reason := t.mismatch(result, step.result, quote=False):
        raise made.unlike(step.id, reason)
    return result


class _Unpacked:
    """The files of the package a step uses, in a folder of the library that lives as long as the step:
    `<library>/workflow_open/<process>/<run>/<step>/`, and below it one for every time the step is asked. What a crash left behind goes
    when the next one is made. It is not the folder of the run, whose files the page can fetch."""

    def __init__(self, root: Path, package: Package, run: str, step: str):
        self.root, self.package = root.resolve() / agent_files.WORKFLOW_OPEN_DIR, package
        # The name of a child run holds those of all runs above it, and Windows allows 260 characters for a whole path.
        self.place = Path(run if re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", run) else hashlib.sha256(run.encode()).hexdigest()[:16], step)
        self._folder: Path | None = None

    def folder(self) -> Path:
        if self._folder is None:
            pid = os.getpid()
            own = self.root / f"{pid}-{procs.creation_time(pid)}"
            for other in self.root.glob("*-*"):
                number, _, started = other.name.partition("-")
                if other != own and not procs.same_process(int(number), float(started)):
                    shutil.rmtree(other, ignore_errors=True)
            own = own / self.place
            while self._folder is None:
                with contextlib.suppress(FileNotFoundError):  # `close` of another one has just taken the empty folder away
                    own.mkdir(parents=True, exist_ok=True)
                    self._folder = Path(tempfile.mkdtemp(dir=own))
        return self._folder

    def lay_out(self, path: str) -> Path:
        files, target = self.package.files, self.folder() / path
        if path.startswith("scripts/"):
            wanted = [one for one in files if one.startswith("scripts/")]
        elif path in files:
            wanted = [path]
        else:
            path = f"{path}/{machine()}" if path.startswith("programs/") else path
            target = self.folder() / path
            wanted = [one for one in files if one.startswith(path + "/")]
        for one in wanted:
            there = self.folder() / one
            if not there.exists():
                there.parent.mkdir(parents=True, exist_ok=True)
                there.write_bytes(files[one])
                if one.startswith("programs/"):
                    there.chmod(0o755)
        return target

    def close(self) -> None:
        if self._folder is not None:
            agent_files.remove_work_dir(self._folder)
            with contextlib.suppress(OSError):  # somebody else is at the same run or step
                self._folder.parent.rmdir()
                self._folder.parent.parent.rmdir()
