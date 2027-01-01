"""Building LangGraph graphs from `GraphSpec`s: every node gets a confirmation gate behind it, and the helpers a node
uses to wait for children or for a person.

Rules the construction keeps (they come from how LangGraph re-runs a node after `interrupt()`):
- The code of a node before an `interrupt()` runs again on resume, so a gate does nothing with effects before it.
- The n-th `interrupt()` call of a node receives the n-th answer. A call that depends on the current policy would shift
  the numbering, so a node remembers (`mark`) that it asked and asks again, whatever the policy says now. A node that
  only asks when something is missing checks `answering()` first: what was missing may be there by now.
- A "stop" is used up by the stop (`_answer`). A run that is taken up again asks the question anew.
- An answer the step cannot use is used up too (`_wrap_gate`): the question is asked again and says why. That is remembered,
  so that the refused answer is not tried once more when the gate runs again with the next one.
- `interrupt()` stops a node by raising `GraphBubbleUp`. A `try` around it, or around a helper that asks, lets that pass.
- A step that fails for a reason that passes (`store.Passing`) is done again by LangGraph itself, which numbers the questions
  of the step anew; a loop here would hand the first answer to the wrong question. Only the pause is waited here, because a
  stop has to end it.
- LangGraph drops keys of an update that the state class does not declare, without a word. `checked` refuses them.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import sys
import time
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, get_type_hints

import numpy as np
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import get_runtime
from langgraph.types import RetryPolicy, interrupt

from ..const import const
from ..i18n import tr
from ..store import Passing, Problem
from . import dependencies, policy as policy_rules
from .types import (
    Cancelled, ChildResult, ChildSpec, GraphSpec, InterruptRequest, NodeSpec, ResumeDecision, RunContext, State,
    WorkflowDefinition,
)

PAUSES = (5.0, 20.0)  # before the second try of a step whose failure passes, and before every one after that

_context: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("workflow_run_context", default=None)
_in_step = contextvars.ContextVar("workflow_in_step", default=False)


class Aborted(Cancelled):
    """A decision said `abort`: the person stopped the run with their answer."""


class Unsure(Exception):
    """An action was started earlier and nobody knows whether it went through. The node looks up what became of it."""

    def __init__(self, key: str):
        super().__init__(key)
        self.key = key


def set_context(ctx: RunContext | None) -> contextvars.Token:
    return _context.set(ctx)


def reset_context(token: contextvars.Token) -> None:
    _context.reset(token)


@contextlib.contextmanager
def use_context(ctx: RunContext) -> Iterator[None]:
    token = set_context(ctx)
    try:
        yield
    finally:
        reset_context(token)


def current() -> RunContext | None:
    """The run whose step executes here, or None outside of one."""
    return _context.get()


def context() -> RunContext:
    ctx = _context.get()
    if ctx is None:
        raise RuntimeError("workflow context() is only available inside a running workflow node")
    return ctx


def task_id() -> str:
    """The current execution of a step: the same when it resumes or recovers, another one when it is run again."""
    return get_runtime().execution_info.task_id


def retry_key(task: str) -> str:
    return f"retry:{task}"


def retrying() -> bool:
    """A person explicitly retried this failed task. Neither a sibling, a later pass, nor a policy change counts."""
    return _in_step.get() and context().marked(retry_key(task_id()))


def retry_error() -> str:
    """The last visible failure of this exact task on explicit retry. Older retry markers carry no message."""
    if _in_step.get():
        ctx = context()
        found = ctx.records.once_get(ctx.run_id, retry_key(task_id()))
        if found and isinstance(found["value"], str):
            return found["value"]
    return ""


def _numbers(value: Any) -> Any:
    """The same data with the numbers of numpy as those of Python. What has been measured often holds some, and a checkpoint takes none."""
    if isinstance(value, np.generic):
        return value.item()
    if type(value) is dict:
        return {_numbers(key): _numbers(part) for key, part in value.items()}
    if type(value) in (list, tuple):
        return type(value)(map(_numbers, value))
    return value


def checked(update: Any, state: type, node: str) -> dict[str, Any]:
    unknown = sorted(set(update or {}) - set(get_type_hints(state)))
    if unknown:
        raise TypeError(f"step {node!r} returned {', '.join(unknown)}, which {state.__name__} does not declare")
    return _numbers(dict(update or {}))


def _asked(ctx: Any, kind: str) -> tuple[str, bool]:
    key = f"{kind}:{task_id()}"
    return key, ctx.marked(key)


def _stamp(ctx: Any, request: dict[str, Any], origin: str) -> InterruptRequest:
    request.setdefault("nodeId", ctx.node_id)
    request["runId"] = ctx.run_id
    request["domain"] = ctx.domain
    request["data"] = {**(request.get("data") or {}), "origin": origin}
    return _numbers(request)


def _answer(ctx: Any, request: InterruptRequest, asked: str | None = None) -> ResumeDecision:
    """What the person answered. "Stop" ends the run once: LangGraph hands it to the step again when the run is taken up
    again, and then the question is asked anew. `asked`: the mark that made the gate ask, which goes with the stop."""
    while True:
        decision = interrupt(request)
        if decision.get("action") != "abort":
            return decision
        stopped = f"stopped:{decision['interruptId']}"
        if not ctx.marked(stopped):
            ctx.mark(stopped)
            if asked:
                ctx.records.once_clear(ctx.run_id, asked)
            raise Aborted()


def ask_person(request: InterruptRequest) -> ResumeDecision:
    """Stop the run for a person from inside a node (e.g. a login is needed). Resumes with their decision."""
    ctx: Any = context()
    ctx.mark(f"inner:{task_id()}")
    return _answer(ctx, _stamp(ctx, dict(request), "node"))


def answering() -> bool:
    """True when this step already stopped for a person or for children and now runs again from its start. It then has
    to reach the same question without repeating what it did before: that would keep the person waiting, and a
    condition that has changed since would leave the answer unread."""
    return context().marked(f"inner:{task_id()}")


def other_workflow(ctx: RunContext, spec: ChildSpec, name: str, given: dict[str, Any]) -> ChildSpec:
    """Cross a workshop boundary through the destination's own input checks. Replays use the same archived inputs."""
    from . import registry

    workflow = registry.get(name)
    prepare = workflow.prepare
    ready = ctx.kept(f"{task_id()}:{spec['key']}", lambda: prepare(ctx.store, given)) if prepare else given
    return {**spec, "workflow": workflow.id, "graph": workflow.main, "input": ready}


def start_children(specs: list[ChildSpec]) -> None:
    """Put child runs to work and go on without waiting for them. The step that needs the results names the same graph and key in
    `wait_children` or `wait_plan` and gets the run that is under way or done. Its spec has to be complete: after going back behind
    this step, or in a run that never came by here, the wait starts the child itself. What no step has asked for when the run
    completes is stopped."""
    context().start_children([dict(spec) for spec in specs])


def stop_started(graph: str, key: str) -> None:
    """Stop a child of `start_children` that the run turns out not to need."""
    context().stop_started(graph, key)


def peek_started(graph: str, key: str) -> State:
    """What a child of `start_children` has saved so far, whether it is at work or done. Empty when no step started it, when it has
    saved nothing yet and once a wait has taken it up."""
    return context().peek_started(graph, key)


def awaited() -> bool:
    """In a child of `start_children`: whether the run above cannot go on without it, or is not at work itself. Until then more
    work on the result holds nobody up."""
    return context().awaited()


def until(ctx: Any, over: Callable[[], bool]) -> Any:
    """The `ctx` of a step for a piece of its work that is given up once `over()` is true. That raises `Cancelled` like a stop of the
    run, and `ctx.cancel` tells the two apart."""
    from ..ai import Stop

    asked = [0.0, False]  # when `over` was last asked, and its answer

    def stopped() -> bool:
        if not asked[1] and time.monotonic() >= asked[0]:
            asked[:] = time.monotonic() + 1, over()
        return ctx.cancel.is_set() or asked[1]

    limited = copy.copy(ctx)
    limited.cancel = Stop(stopped)
    return limited


def wait_children(specs: list[ChildSpec], *, progress: dict[str, Any] | None = None) -> list[ChildResult]:
    """Stop the run until the child runs are finished. Use as the only statement with effects in a hidden node."""
    context().mark(f"inner:{task_id()}")
    request = {"wait": "children", "children": [dict(spec) for spec in specs]}
    if progress is not None:
        request["progress"] = progress
    return interrupt(request)


def wait_plan(needs: dependencies.Needs, done: Mapping[str, Any],
              make: Callable[[str], ChildSpec | None], receive: Callable[[ChildResult], bool | Literal["reject", "repair"]], *,
              whole: bool = False, repairs: Mapping[str, str] | None = None,
              settled: dependencies.Needs | None = None, optional: frozenset[str] = frozenset()) -> None:
    """Start a dependent as soon as its own inputs arrive. Only a validated result updates the caller's done map.

    Unless whole is set, a plain wait remains a single checkpoint when nobody can start early. All interrupts of this step
    share one child identity. Replaying them reconstructs the same set of pending jobs and never restarts a sibling.
    Return "reject" for a finished check that failed: the caller keeps the evidence, never the result in done.
    Its dependants stay blocked, independent chains continue. False pauses the entire plan after active siblings
    finish, for example when a shared input needs replacement. A Problem also propagates to the caller.
    A "repair" result opens only the declared correction for that rejected check. Its ordinary
    consumers stay blocked. A later verified result is needed to resume them outside this plan.
    A settled task consumes the decisions of its listed checks, including rejections, never their
    unapproved products. A conditional step may itself have a conditional follow-up.
    When make returns None there is no result to inspect and that chain stays inactive.
    An explicitly optional proposal can fail without aborting its siblings. Its failure is
    delivered to receive and must be rejected. It can never release a consumer.
    """
    active: dict[str, ChildSpec] = {}
    rejected: set[str] = set()
    batch = {key: [k for k in sources if k not in done] for key, sources in needs.items() if key not in done}
    pending = dict(settled or {})
    if repairs or pending:
        # A rollback must invalidate a conditional job even when it did not exist at the initial wait.
        needs = dict(needs)
        for check, correction in (repairs or {}).items():
            if check not in batch or correction in batch or correction in done:
                raise ValueError("each repair requires a distinct child key and a scheduled check")
            batch[correction] = [check]
        for key, checks in pending.items():
            if key in batch or key in done or not checks or not set(checks) <= (needs.keys() | pending.keys()):
                raise ValueError("each conditional task needs a distinct key and existing checks")
            batch[key] = [check for check in checks if check not in done]
        dependencies.validate(batch)
    group, refused, problem = None, False, None
    while True:
        if not refused:
            for key, checks in list(pending.items()):
                if all(check in done or check in rejected for check in checks):
                    del pending[key]
                    spec = make(key)
                    if spec is not None:
                        if spec["key"] != key or not spec.get("required"):
                            raise ValueError("wait_plan requires a required child for an active conditional task")
                        needs[key] = []
                        active[key] = spec
            for key in dependencies.ready(needs, done):
                if key not in active and key not in rejected:
                    spec = make(key)
                    if spec is None or spec["key"] != key or (not spec.get("required") and key not in optional):
                        raise ValueError("wait_plan requires one required child per declared task")
                    active[key] = spec
        if not active:
            break
        unlock = [] if refused else dependencies.releases(needs, done, active)
        if not refused and pending:
            waiting = set(active)
            for checks in pending.values():
                outstanding = set(checks) - done.keys() - rejected
                if outstanding and outstanding < waiting and not any(set(keys) <= outstanding for keys in unlock):
                    unlock.append(sorted(outstanding))
        if (unlock or whole or repairs or settled) and group is None:
            group = task_id()
        # The execution batch may be a single link in a longer chain. Keep the full schedule for
        # progress reporting on its parent. Each child still gets only its own specification.
        progress = {"needs": {key: list(sources) for key, sources in needs.items()},
                    "accepted": list(done), "rejected": sorted(rejected)}
        if group is None:
            results = wait_children(list(active.values()), progress=progress)
        else:
            context().mark(f"inner:{group}")
            results = interrupt({"wait": "children", "group": group, "plan": batch, "unlock": unlock, "progress": progress,
                                 "children": list(active.values())})
        returned = {item["key"] for item in results}
        if (not returned or len(returned) != len(results) or not returned.issubset(active)
                or (returned != active.keys() and not any(returned.issuperset(keys) for keys in unlock))):
            raise Problem(422, tr("交回的结果与本轮分工不符，请核对任务编号和依赖"), code="WORKFLOW_DEPENDENCIES")
        for item in results:
            key = item["key"]
            del active[key]
            try:
                accepted = receive(item)
                if key in optional and item["status"] != "completed" and accepted != "reject":
                    raise ValueError(f"failed optional proposal cannot release consumers: {key}")
                if accepted in ("reject", "repair"):
                    if key in done:
                        raise ValueError(f"rejected result marked as accepted for {key}")
                    # ready() and releases() already require all prerequisites to have succeeded.
                    rejected.add(key)
                    if accepted == "repair":
                        if not repairs or key not in repairs:
                            raise ValueError("undeclared repair")
                        # This task consumes the rejection itself, not an approved output.
                        needs[repairs[key]] = []
                elif not accepted:
                    refused = True
                elif key not in done:
                    raise ValueError(f"missing accepted result for {key}")
            except Problem as exc:
                refused = True
                if problem is None:
                    problem = exc
        if group is None:
            break
    if problem is not None:
        raise problem


def refuse_unused(decision: ResumeDecision, *fields: str) -> None:
    """Refuses what a person said where the step cannot use it: nothing they say is dropped without a word."""
    names = {"note": tr("文字意见"), "selectedParts": tr("选中的零件"), "viewportSnips": tr("圈出的画面")}
    if unused := [names[field] for field in fields if decision.get(field)]:
        raise Problem(422, tr("这一步用不上{what}，请去掉再答复", what="、".join(unused)), code="WORKFLOW_BAD_DECISION")


def refuse_unknown(decision: ResumeDecision, request: Mapping[str, Any]) -> None:
    """Refuses words and verdicts about items that the question did not show."""
    if unknown := set(decision.get("itemDecisions") or {}) - {item["id"] for item in request.get("items") or []}:
        raise Problem(422, tr("没有这些内容：{names}", names=", ".join(sorted(unknown))), code="WORKFLOW_BAD_DECISION")


def sent_back(decision: ResumeDecision) -> list[str]:
    """The items a person sent back: those marked so, and those with words of their own."""
    return [item for item, row in (decision.get("itemDecisions") or {}).items() if row.get("accept") is False or (row.get("note") or "").strip()]


def wishes(decision: ResumeDecision, items: Iterable[str]) -> dict[str, str]:
    """What a person wants changed, by item. Words in the box are about the items that are sent back, and while none is, about all of them."""
    said, back = decision.get("itemDecisions") or {}, sent_back(decision)
    wanted = {item: "; ".join(dict.fromkeys(filter(None, ((one or "").strip() for one in ((said.get(item) or {}).get("note"), decision.get("note"))))))
              for item in items if item in back or not back}
    if not wanted or not all(wanted.values()):
        raise Problem(422, tr("请写下要改什么"), code="WORKFLOW_NOTE_REQUIRED")
    return wanted


def in_words(decision: ResumeDecision, labels: Mapping[str, str] | None = None) -> str:
    """The same as one text, for a step that makes all its items in one go. `labels`: what the maker knows them by.
    Empty when nothing was said, also where items are only marked: a step that measured what is wrong can go on with that."""
    back = sent_back(decision)
    if back and any((row.get("note") or "").strip() for row in (decision, *decision["itemDecisions"].values())):
        return "\n".join(f"- {(labels or {}).get(item, item)}: {words}" for item, words in wishes(decision, back).items())
    return (decision.get("note") or "").strip()


def kept_charge(ctx: Any, key: str, action: Callable[[], Any], *, position: int = 0) -> Any:
    """An individually billable call in a sequence, including one in an otherwise local node.

    Replay earlier cap questions in their original order even for calls since cached. Conversely a cached
    call that did not ask then must never start asking now and consume a later question's answer.
    """
    if ctx.policy().get("spendCap"):
        # Identical inputs in a batch share the answer, but only the first occurrence asked for budget.
        kind = f"charge:{position}:{key}"
        if _asked(ctx, kind)[1] or not ctx.records.once_get(ctx.run_id, key):
            _spend_gate(ctx, kind)
    return ctx.kept(key, action)


def _spend_gate(ctx: Any, kind: str = "cap") -> None:
    """Before a charge: when a cap is reached, only a person may let it go on."""
    key, asked = _asked(ctx, kind)
    kinds = ctx.over_cap()
    if not asked:
        # Do not insert a new outer gate ahead of a question already asked inside this node.
        nested = f"nested-charge:{task_id()}"
        if not kinds or ctx.marked(f"inner:{task_id()}") or (kind == "cap" and ctx.marked(nested)):
            return
        if kind != "cap":
            ctx.mark(nested)
        ctx.mark(key)
    request: dict[str, Any] = {
        "kind": "form_confirm",
        "title": tr("已达到花费上限"),
        "summary": tr("{kinds} 已达到上限，继续将产生更多花费。", kinds="、".join(kinds)),
        "items": [], "assetId": None, "expiresAt": None, "personOnly": True,
        "options": [
            {"action": "approve", "label": tr("提高上限并继续"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"reason": "spend_cap", "kinds": list(kinds), "spent": ctx.spent()},
    }
    decision = _answer(ctx, _stamp(ctx, request, "cap"), key)
    # Replaying an earlier approval against today's spend would silently increase the cap again.
    applied = f"raised:{key}"
    if not ctx.marked(applied):
        ctx.raise_cap(decision)
        ctx.mark(applied)


def _again(exc: Exception) -> bool:
    return isinstance(exc, Passing) and exc.again


def _wait(ctx: Any, seconds: float) -> None:
    ctx.cancel.wait(seconds)
    ctx.check_cancelled()


def _wrap_node(spec: NodeSpec, state_type: type) -> Callable[[State], Any]:
    def run(state: State) -> Any:
        ctx: Any = context()
        ctx.check_cancelled()
        started = time.time()
        token = _in_step.set(True)
        try:
            ctx.enter_node(spec.id)
            if spec.by in ("ai", "paid"):
                _spend_gate(ctx)
            ctx.room(not (spec.waits or spec.hidden))
            update = checked(spec.fn(state) if spec.fn else None, state_type, spec.id)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            tried, again = get_runtime().execution_info.node_attempt, const("again.step")
            if isinstance(exc, Passing):  # nobody waits a second time for what somebody has waited for already
                exc.again = not exc.waited and tried <= again
            if _again(exc):
                pause = PAUSES[min(tried, len(PAUSES)) - 1]
                ctx.log(tr("{reason}（{seconds} 秒后把这一步再做一次，第 {n} 次，共 {all} 次）", reason=str(exc),
                           seconds=round(pause), n=tried + 1, all=again + 1))
                _wait(ctx, pause)
            else:
                ctx.emit("node_error", {"message": str(exc), "type": type(exc).__name__}, spec.id)
            raise
        finally:
            _in_step.reset(token)
        ctx.emit("node_done", {"seconds": round(time.time() - started, 3)}, spec.id)
        return update

    run.__name__ = spec.id
    return run


def _wrap_gate(spec: NodeSpec, defn: WorkflowDefinition, state_type: type) -> Callable[[State], Any]:
    def gate(state: State) -> Any:
        ctx: Any = context()
        ctx.check_cancelled()
        ctx.node_id = spec.id
        token = _in_step.set(True)
        try:
            return decide(ctx, state)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            ctx.emit("node_error", {"message": str(exc), "type": type(exc).__name__, "gate": True}, spec.id)
            raise
        finally:
            _in_step.reset(token)

    def decide(ctx: Any, state: State) -> Any:
        key, asked = _asked(ctx, "gate")
        asking = spec.review(state) if spec.review else None
        request = dict(asking) if asking else None
        person_only = bool(request and request.get("personOnly"))
        stops = policy_rules.stops_at(ctx.policy(), defn, spec.id)
        if request is not None and (stops or person_only or asked):
            if not asked:
                ctx.mark(key)
            while True:
                decision = _answer(ctx, _stamp(ctx, request, "gate"), key)
                refused = f"answer-refused:{decision['interruptId']}"
                if (known := ctx.records.once_get(ctx.run_id, refused)) is None:
                    try:
                        return apply(state, decision)
                    except Problem as exc:
                        if exc.status != 422 or decision.get("sourceChannel") == "autopilot":
                            raise
                        known = {"value": str(exc)}
                        ctx.records.once_done(ctx.run_id, refused, known["value"])
                        ctx.log(known["value"], level="notice")
                request["problem"] = known["value"]
        decision = dict(spec.judge(state)) if spec.judge else {"action": "approve"}
        decision.setdefault("sourceChannel", "autopilot")
        if decision.get("action") == "abort":
            raise Aborted()
        return apply(state, decision)

    def apply(state: State, decision: ResumeDecision) -> Any:
        return checked(spec.apply(state, decision) if spec.apply else None, state_type, f"gate_{spec.id}")

    gate.__name__ = f"gate_{spec.id}"
    return gate


def build(graph: GraphSpec, defn: WorkflowDefinition) -> StateGraph:
    """The LangGraph graph of one `GraphSpec`: node `<id>`, and behind it (unless hidden) `gate_<id>`."""
    builder = StateGraph(graph.state)
    # `_wrap_node` decides how often: the graph is kept while the person changes `again.step`
    again = RetryPolicy(max_attempts=sys.maxsize, initial_interval=0, jitter=False, retry_on=_again)
    for spec in graph.nodes:
        builder.add_node(spec.id, _wrap_node(spec, graph.state), retry_policy=again)
        if not spec.hidden:
            builder.add_node(f"gate_{spec.id}", _wrap_gate(spec, defn, graph.state))
    if graph.enter is not None:
        enter = graph.enter
        builder.add_conditional_edges(START, lambda state: enter(state) or graph.entry,
                                      list(dict.fromkeys((graph.entry, *graph.enters))))
    else:
        builder.add_edge(START, graph.entry)
    for spec in graph.nodes:
        source = spec.id
        if not spec.hidden:
            builder.add_edge(spec.id, f"gate_{spec.id}")
            source = f"gate_{spec.id}"
        _add_exit(builder, spec, source)
    return builder


def _add_exit(builder: StateGraph, spec: NodeSpec, source: str) -> None:
    targets = {target for target in (*spec.routes, spec.next) if target}
    if not spec.route:
        builder.add_edge(source, spec.next or END)
        return

    def after(state: State) -> str:
        return spec.route(state) or spec.next or END

    builder.add_conditional_edges(source, after, [*sorted(targets), END])
