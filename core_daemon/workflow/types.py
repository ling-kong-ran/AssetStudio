"""Shared shapes of the workflow base. Nothing here knows about a particular workshop.

Keys of dicts that cross the HTTP API are camelCase, as in the rest of the daemon. Database columns and
Python attributes are snake_case.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, NotRequired, Protocol, Sequence, TypedDict

WorkflowDomain = Literal["model_3d", "vfx", "motion", "sfx", "ui", "scene"]
# What a run does, read from its input alone (`WorkflowDefinition.kind`): make something new, change what is marked, or check
# and hand over something that is there already.
RunKind = Literal["new", "change", "deliver"]
ALWAYS: tuple[RunKind, ...] = ("new", "change", "deliver")
END = "__end__"
RunStatus = Literal[
    "queued", "running", "waiting_human", "waiting_children", "interrupted", "completed", "failed", "cancelled"
]
# Statuses that a restart finds half way and turns into "interrupted".
LIVE_STATUSES: tuple[str, ...] = ("queued", "running")
TERMINAL_STATUSES: tuple[str, ...] = ("completed", "failed", "cancelled")

InterruptKind = Literal["form_confirm", "gallery_review", "viewport_review", "audio_review", "manual_action"]
PolicyMode = Literal["auto", "key", "every", "custom"]
DecisionAction = Literal["approve", "revise", "replan", "fallback", "review", "retain", "abort"]
SourceChannel = Literal["in_app", "desktop_os", "webhook", "autopilot"]
EventKind = Literal[
    "run_status", "node_start", "node_done", "node_error", "log", "tool", "interrupt", "interrupt_resolved",
    "child", "policy", "rollback", "doubt", "spend", "activity",
]


def said_once(before: list[str], more: list[str]) -> list[str]:
    """How `notices` grow in the state of a run: another round does not repeat what was said already."""
    return list(dict.fromkeys([*before, *more]))


class InterruptOption(TypedDict, total=False):
    action: DecisionAction
    label: str
    style: Literal["primary", "secondary", "danger"]
    requiresNote: bool
    # The step cannot follow words with this answer and refuses them (gates.refuse_unused), so the box must not offer it.
    refusesNote: bool


class InterruptItem(TypedDict, total=False):
    id: str
    label: str
    imageUrl: str
    imagePath: str
    referencePath: str  # the part of a reference that this item was made after: shown beside it
    status: Literal["pending", "warning", "error"]
    meta: dict[str, Any]
    editableFields: dict[str, Any]


class InterruptRequest(TypedDict, total=False):
    """What a person sees when a run stops. `interruptId`, `runId`, `domain`, `nodeId` and `createdAt` are
    filled in by the runtime; a node only describes the question."""

    interruptId: str
    runId: str
    domain: str
    nodeId: str
    kind: InterruptKind
    title: str
    summary: str
    # Filled in by the base when the question is still open after an answer: why that one could not be used.
    problem: str
    items: list[InterruptItem]
    assetId: str | None
    options: list[InterruptOption]
    createdAt: float
    expiresAt: float | None
    # True: unattended mode may not answer this one (spend cap reached, nothing else left to try).
    personOnly: bool
    # Free data for the workshop's own review panel.
    data: dict[str, Any]


class ResumeDecision(TypedDict, total=False):
    interruptId: str
    action: DecisionAction
    note: str
    itemDecisions: dict[str, dict[str, Any]]
    selectedParts: list[str]
    viewportSnips: list[str]
    formValues: dict[str, Any]
    sourceChannel: SourceChannel
    actor: str


class SpendCap(TypedDict, total=False):
    tokens: float


class WorkflowPolicy(TypedDict):
    mode: PolicyMode
    stops: dict[str, bool]
    # Absent on old runs. Only future image requests in this tree use the override.
    imageSource: NotRequired[Literal["global", "agent"]]
    # How often a run without a person goes back by itself; None: as the settings say (`WorkflowDefinition.rework`). What a person
    # asks for is always done.
    maxRework: int | None
    spendCap: SpendCap


class Doubt(TypedDict, total=False):
    """One thing the AI is not sure about, shown to the person when the run is done."""

    componentId: str
    anchor: dict[str, Any] | None
    what: str
    tried: int
    tool: str
    nodeId: str


class ChildSpec(TypedDict, total=False):
    """One child run asked for by `wait_children`."""

    graph: str
    key: str
    title: str
    input: dict[str, Any]
    required: bool
    workflow: str  # another workflow that `graph` belongs to; left out: the one of the run
    asks: Literal["same", "never"]  # "never": this run and all below it go on without a person, whatever is set for the whole run


class ChildResult(TypedDict, total=False):
    key: str
    runId: str
    status: RunStatus
    output: dict[str, Any]
    error: str | None


class Cancelled(BaseException):
    """The work this belongs to was stopped, by the person or because the app closes. In a step it ends the run as cancelled or
    interrupted.

    A `BaseException`, like Python's own `CancelledError`: a stop is no failure of what was under way, and no `except Exception` may
    turn it into a result. Clean-up around work that can be stopped stands in a `finally` or an `except BaseException`.
    A text says what the person should know about the stop: something that goes on without the run, for instance. It is kept as the
    `error` of the run."""


class RunContext(Protocol):
    """What a node gets besides the state. Obtain it with `gates.context()`."""

    store: Any
    run_id: str
    root_run_id: str
    workflow_id: str
    domain: str
    project_id: str | None
    component_id: str | None
    node_id: str
    run_dir: Path
    cancel: threading.Event
    records: Any  # `records.Records`: the runs of this library and what they keep
    program: str | None  # the agent program the run was started with, None for the one that is chosen now
    models: Mapping[str, str]  # program -> the model noted for it when the run was started

    def check_cancelled(self) -> None: ...
    def start_children(self, specs: list[dict[str, Any]]) -> None: ...
    def stop_started(self, graph: str, key: str) -> None: ...
    def peek_started(self, graph: str, key: str) -> dict[str, Any]: ...
    def awaited(self) -> bool: ...
    def log(self, text: str, **data: Any) -> None: ...
    def tool(self, name: str, text: str = "", ok: bool | None = None, *, seconds: float | None = None) -> None: ...
    def doubt(self, doubt: Doubt) -> None: ...
    def policy(self) -> WorkflowPolicy: ...
    def unattended(self) -> bool: ...
    def parallel_capacity(self) -> int: ...
    def spend(self, kind: str, amount: float) -> None: ...
    def spent(self) -> dict[str, float]: ...
    def new_dir(self) -> Path: ...
    def once(self, key: str, action: Callable[[], Any]) -> Any: ...
    def kept(self, key: str, action: Callable[[], Any]) -> Any: ...
    def mark(self, key: str) -> None: ...
    def marked(self, key: str) -> bool: ...
    def skills(self) -> tuple[tuple[str, ...], tuple[str, ...]]: ...
    def guidance(self) -> str: ...


State = dict[str, Any]
NodeFn = Callable[[State], Mapping[str, Any] | None]
# Reads the state after the node ran and describes what a person should confirm.
ReviewFn = Callable[[State], InterruptRequest]
# Decides for the person in unattended mode, from the state alone.
JudgeFn = Callable[[State], ResumeDecision]
# Applies a decision (a person's or the judge's) to the state.
ApplyFn = Callable[[State, ResumeDecision], Mapping[str, Any] | None]
# Picks the next node after the confirmation; returning None means the default next node.
RouteFn = Callable[[State], str | None]
# What a person says when the run goes back to a step: (the state in front of the step, the newest state, the step,
# {"note", "items": [{"key", "note"}]}) -> what is put into the state for it. Refuses with a 422 what the step cannot read.
ReopenFn = Callable[[State, State, str, Mapping[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True)
class NodeSpec:
    id: str
    label: str
    stage: str
    by: Literal["ai", "program", "paid", "person"] = "program"
    fn: NodeFn | None = None
    saves: str = ""
    redo: str = ""
    review: ReviewFn | None = None
    judge: JudgeFn | None = None
    apply: ApplyFn | None = None
    route: RouteFn | None = None
    # Every node id `route` may return (needed to draw and compile the graph); it may also return END.
    routes: tuple[str, ...] = ()
    next: str | None = None
    # The kinds of run this step is part of. Empty: a run of any kind may get here, and it is shown once one has.
    when: tuple[RunKind, ...] = ALWAYS
    # The state keys an earlier step must have written for this one to work, and the ones this step writes for later ones.
    # Keys of the run's input are not listed. Only the tests read these three; the steps of a package say it differently.
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    # What the step takes from a person who sends the run back to it: "note", "items" (`GraphSpec.reopen`).
    hears: tuple[str, ...] = ()
    # For a step that hears "items": the entries of its last result that can be named, each with the key of the part that made it.
    entries: Callable[[State], Mapping[str, str]] | None = None
    # The state key that holds what the step made. Without it the page shows everything the step has changed.
    gives: str | None = None
    # What it made is a `folder` and an `archive` that were handed over.
    delivers: bool = False
    # Lets something of the result out, itself or in a run it starts. For a paid run that ends the making (`WorkflowDefinition.closed`).
    exports: bool = False
    # The step asks a model with instructions of ours.
    guided: bool = False
    # The skills this step hands to its model (presets/bundled/skill): "skill" installs the whole skill for an agent session,
    # "skill/chapter" and "skill/chapter#section" put that text into the step's instructions.
    skills: tuple[str, ...] = ()
    # A helper node (waiting for children, submitting a paid task) is not listed in the flow picture and never stops.
    hidden: bool = False
    # Most of the step is waiting for the answer of a model or a service. It starts no Blender (pictures come from the one page that
    # all steps share, `headless`), so it takes none of the places that the memory of the computer limits (`runtime.workers_for`).
    waits: bool = False
    # Pure validation against the state, before a person's answer is taken: what it refuses is said in reply to the answer
    # itself. A person's answer that only `apply` refuses, with a 422, is asked for again.
    validate_decision: Callable[[ResumeDecision, State], None] | None = None
    # An evaluated node can expose its decision and evidence for each revision in the shared gallery.
    evaluation: Callable[[State], dict[str, Any] | None] | None = None
    # A public, original-rate film of a revision. Does not invoke the gate or expose the working design.
    screening: Callable[[State], dict[str, Any] | None] | None = None

    def leads(self) -> tuple[str, ...]:
        """Every step that can follow this one, END among them."""
        return tuple(dict.fromkeys((*(self.routes if self.route else ()), self.next or END)))


@dataclass(frozen=True)
class StageSpec:
    id: str
    label: str


@dataclass(frozen=True)
class GraphSpec:
    """One LangGraph graph. `state` is a TypedDict class with reducers where children or nodes append."""

    name: str
    state: type
    entry: str
    nodes: Sequence[NodeSpec]
    # Alternative entries: called with the input, returns the first node id. None means `entry`.
    enter: Callable[[State], str] | None = None
    # Every node id `enter` may return besides `entry`.
    enters: tuple[str, ...] = ()
    # What a child run hands to its parent when it completes.
    output: Callable[[State], dict[str, Any]] | None = None
    # The step of the graph above that waits for the runs of this one.
    parent_node: str | None = None
    # The step that starts it with `gates.start_children`, when that is not the wait itself.
    started_by: str | None = None
    # Takes what is said when the run goes back to one of the steps. Without it only the step can be named.
    reopen: ReopenFn | None = None
    # Multiple tasks in this graph may be successive reviews of the same explicit component.
    # Affects displayed progress only, never child scheduling or history.
    progress_by_component: bool = False

    def reached(self, first: Iterable[str]) -> set[str]:
        """The steps a run can still come to from `first`, those included; END too."""
        steps = {spec.id: spec for spec in self.nodes}
        found: set[str] = set()
        todo = list(first)
        while todo:
            key = todo.pop()
            if key in found:
                continue
            found.add(key)
            if key in steps:
                todo.extend(steps[key].leads())
        return found


@dataclass(frozen=True)
class WorkflowDefinition:
    """One workflow of a workshop: it makes something new, changes what is marked and delivers what is there. The app brings one
    for each workshop; more come only from packages."""

    # Stable name, such as "model_3d.standard": runs and saved settings refer to it.
    id: str
    # The workshop it belongs to.
    domain: str
    label: str
    graphs: Mapping[str, GraphSpec]
    stages: Sequence[StageSpec]
    # Nodes that stop in the "key" and "every" modes.
    key_stops: frozenset[str] = frozenset()
    every_stops: frozenset[str] = frozenset()
    # The step that hand touch-ups of the finished model are built in again from; a run that never reached it has none.
    touch_step: str | None = None
    # The steps whose doubts are listed before all others, the first one first.
    doubts_first: tuple[str, ...] = ()
    # Validates and completes the input of POST /workflow/runs; raises store.Problem for bad input. It takes its own
    # result too, the input of a run that is started again, and checks it like a new one: since then a file or the item
    # to change may be gone.
    prepare: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None
    # Put under the input of a new request before `prepare`. The stored input of a run has them already, so a run that is
    # started again does not get them a second time.
    defaults: Mapping[str, Any] = field(default_factory=dict)
    # Called for every run of a tree that is about to be deleted, before anything of it is gone. An error keeps all of
    # it, and the next try calls this again.
    on_delete: Callable[[Any, dict[str, Any]], None] | None = None
    # Whether the run with this number (the whole one, not a part) has been ended for good: nothing of it goes on any more.
    ended: Callable[[Any, str], bool] | None = None
    # Of a whole run: why none of its steps is done again any more, None while they can be. With the last argument True somebody wants
    # to do one again now, and it may ask outside the app; otherwise it is asked for every view of the run and only reads the records.
    closed: Callable[[Any, dict[str, Any], bool], Exception | None] | None = None
    # Short facts about a finished or stopped run for lists: {"assetId", "summary", "passed"}.
    digest: Callable[[State], dict[str, Any]] | None = None
    main: str = "main"
    extra: Mapping[str, Any] = field(default_factory=dict)
    # Unused child branches once the main run has selected a route. This
    # only affects progress, never scheduling or recorded child executions.
    inactive_graphs: Callable[[State], frozenset[str]] | None = None
    # A choice made in this branch may give a stage a more informative caption.
    stage_labels: Callable[[State], Mapping[str, str]] | None = None
    # The limit in const.json of how often a run without a person goes back to a step because a check did not pass.
    rework: str = "again.rework"
    # One line that says what it does.
    summary: str = ""
    # Raise it when saved runs or inputs made for the previous version no longer fit (steps renamed or removed, state or
    # input changed). An unfinished run of another version is then not continued.
    version: int = 1
    # The first version whose stored input `prepare` still takes: runs from before it cannot be started again.
    input_since: int = 1
    # Applied only to the saved input of a supported older version, before merging any fresh input. Never rewrites
    # checkpoints, new requests or the stored agent selection.
    migrate_input: Callable[[dict[str, Any], int], dict[str, Any]] | None = None
    # Only for earlier saved checkpoints whose state, edges and outstanding questions the current graph can read.
    accepts_checkpoint: Callable[[int, Mapping[str, Any]], bool] | None = None
    # The key of the input's `context` that names what is marked: with it a run changes that, without it the run makes
    # something new. None where the work is always done in what is open. `assetId` names an entry of the library; anything
    # else is only known from the `resultId` of an earlier run.
    target: str | None = None
    # Whether the input hands over something finished that is only to be checked and delivered.
    delivers: Callable[[Mapping[str, Any]], bool] | None = None
    # Further controls it takes from the input box, name -> what it accepts.
    options: Mapping[str, str] = field(default_factory=dict)
    # What must be set up before it can start, each entry a group of which any one will do; `target_needs` comes on top for a
    # change.
    needs: tuple[tuple[str, ...], ...] = ()
    target_needs: tuple[tuple[str, ...], ...] = ()
    # The package it was built from, when it does not come with the app: plain data that a run keeps, and that is all
    # `registry.of_run` needs to build this definition again (package/paid.py says what is in it).
    package: Mapping[str, Any] | None = None

    def kind(self, given: Mapping[str, Any]) -> RunKind:
        """What a run with this input does."""
        if self.delivers is not None and self.delivers(given):
            return "deliver"
        context = given.get("context")
        return "change" if self.target and isinstance(context, Mapping) and context.get(self.target) else "new"

    def takes_input_of(self, version: int) -> bool:
        """Whether a run made with that version can be started again from its input."""
        return self.input_since <= version <= self.version

    def node(self, node_id: str) -> NodeSpec | None:
        for graph in self.graphs.values():
            for spec in graph.nodes:
                if spec.id == node_id:
                    return spec
        return None


class ChannelMessage(TypedDict, total=False):
    """What a channel sends. `event` is "interrupt", "resolved", "done", "failed", "spend_cap" or "test"."""

    event: str
    runId: str
    interruptId: str | None
    domain: str
    nodeId: str | None
    title: str
    summary: str
    link: str
    actionToken: str | None
    createdAt: float
