"""A step can put a part to work long before the step that needs it, and the run never does that part twice."""

from __future__ import annotations

import threading
from collections import Counter
from types import SimpleNamespace
from typing import TypedDict

import pytest

from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401
from core_daemon.workflow import gates, registry
from core_daemon.workflow.records import AHEAD
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import Cancelled, GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

ID = "ahead.standard"


class State(TypedDict, total=False):
    use: str
    made: int
    got: int


@pytest.fixture
def flow(rt):  # noqa: F811
    seen, hooks = Counter(), {}

    def step(name, act=lambda state: {}):
        def run(state):
            seen[name] += 1
            if name in hooks:
                hooks[name]()
            return act(state)
        return run

    spec = {"graph": "side", "key": "x", "title": "x", "required": True, "input": {}}

    def begin(state):
        gates.start_children([spec])
        gates.start_children([spec])
        return {}

    def join(state):
        if state["use"] == "stop":
            gates.stop_started("side", "x")
        if state["use"] == "plan":
            got = {}
            gates.wait_plan({"x": []}, got, lambda key: spec, lambda row: got.update({row["key"]: row["output"]}) or True)
            return {"got": got["x"]["made"]}
        if state["use"] != "wait":
            return {}
        row, = gates.wait_children([spec])
        return {"got": row["output"]["made"]}

    registry.register(WorkflowDefinition(
        id=ID, domain="test", label="Ahead", stages=[StageSpec("s", "S")],
        graphs={
            "main": GraphSpec("main", State, "first", [
                NodeSpec("first", "First", "s", fn=step("first"), next="begin"),
                NodeSpec("begin", "Begin", "s", fn=step("begin", begin), next="work"),
                NodeSpec("work", "Work", "s", fn=step("work"), next="join"),
                NodeSpec("join", "Join", "s", fn=join, hidden=True, next="last"),
                NodeSpec("last", "Last", "s", fn=step("last")),
            ]),
            "side": GraphSpec("side", State, "make", [
                NodeSpec("make", "Make", "s", fn=step("make", lambda state: {"made": seen["make"]}))],
                output=lambda state: {"made": state["made"]}, parent_node="join"),
        }, digest=lambda state: {"passed": True, "got": state.get("got")}))
    flow = SimpleNamespace(rt=rt, seen=seen, hooks=hooks, start=lambda use="wait": rt.start(ID, {"use": use})["run_id"],
                           side=lambda run_id: rt.records.children(run_id)[-1])
    try:
        yield flow
    finally:
        registry.unregister(ID)


def got(flow, run_id):
    finish(flow.rt, run_id)
    return flow.rt.detail(run_id)["digest"]["got"]


def boom():
    raise RuntimeError("not today")


@pytest.mark.parametrize("use", ["wait", "plan"])
def test_the_part_runs_beside_the_steps_and_the_wait_takes_it(flow, use):
    both = threading.Barrier(2, timeout=20)
    flow.hooks.update(make=both.wait, work=both.wait)  # either alone would never get past this
    run_id = flow.start(use)
    assert got(flow, run_id) == 1
    assert flow.seen["make"] == 1 and len(flow.rt.records.children(run_id)) == 1
    assert not flow.side(run_id)["parent_interrupt_id"].startswith(AHEAD)


def test_a_part_that_is_done_or_still_at_work_is_taken_as_it_is(flow):
    made, go = threading.Event(), threading.Event()
    flow.hooks["work"] = lambda: wait_for(lambda: flow.seen["make"] and not flow.rt.records.children(run_id)[-1]["status"] in
                                          ("queued", "running"))
    run_id = flow.start()
    finish(flow.rt, run_id)
    flow.hooks.clear()
    flow.hooks["make"] = lambda: (made.set(), go.wait(20))
    late = flow.start()
    wait_for(lambda: flow.rt.records.run(late)["status"] == "waiting_children")
    assert made.wait(20)
    go.set()
    finish(flow.rt, late)
    assert flow.seen["make"] == 2


@pytest.mark.parametrize("use", ["stop", "forget"])
def test_a_part_nobody_needs_is_stopped_and_does_not_hold_up_the_run(flow, use):
    begun, go = threading.Event(), threading.Event()
    flow.hooks.update(make=lambda: (begun.set(), go.wait(20)), work=lambda: begun.wait(20))
    run_id = flow.start(use)
    finish(flow.rt, run_id)
    go.set()
    wait_for(lambda: flow.side(run_id)["status"] == "cancelled")


def test_a_failed_part_stops_the_wait_and_is_done_again_alone(flow):
    flow.hooks["make"] = boom
    run_id = flow.start()
    finish(flow.rt, run_id, "failed")
    flow.hooks.clear()
    flow.rt.recover(run_id)
    finish(flow.rt, run_id)
    assert flow.seen["make"] == 2 and flow.seen["work"] == flow.seen["first"] == 1


@pytest.mark.parametrize(("target", "made"), [("work", 1), ("begin", 2), ("first", 2)])
def test_going_back_keeps_what_was_started_in_front_of_that_step(flow, target, made):
    """The run fails before any step has asked for the part, which is done by then."""
    flow.hooks["work"] = lambda: (wait_for(lambda: flow.side(run_id)["status"] == "completed"), boom())
    run_id = flow.start()
    finish(flow.rt, run_id, "failed")
    flow.hooks.clear()
    flow.rt.rollback(run_id, node_id=target)
    assert got(flow, run_id) == made == flow.seen["make"]


@pytest.mark.parametrize(("target", "made"), [("join", 1), ("work", 1), ("begin", 2), ("first", 2)])
@pytest.mark.parametrize("use", ["wait", "plan"])
def test_going_back_keeps_it_as_well_after_the_wait_has_taken_it(flow, use, target, made):
    flow.hooks["last"] = boom
    run_id = flow.start(use)
    finish(flow.rt, run_id, "failed")
    for again in range(2):  # the second return finds the part as the first one left it
        if again:
            flow.hooks["last"] = boom
            flow.rt.rollback(run_id, node_id="last")
            finish(flow.rt, run_id, "failed")
        flow.hooks.pop("last")
        flow.rt.rollback(run_id, node_id="work" if target == "join" else target)
        finish(flow.rt, run_id)
        assert flow.seen["make"] == (made if made == 1 else 2 + again)


def test_both_sides_know_how_far_the_other_is(flow):
    seen, held = {}, threading.Event()

    def make():
        seen["early"] = gates.awaited()
        flow_ctx = gates.until(gates.context(), gates.awaited)
        flow_ctx.check_cancelled()
        held.set()
        wait_for(gates.awaited)
        seen["late"] = gates.awaited()
        with pytest.raises(Cancelled):
            gates.until(gates.context(), gates.awaited).check_cancelled()
        gates.context().check_cancelled()  # the run itself was not stopped

    def work():
        assert held.wait(20)
        seen["at work"] = gates.peek_started("side", "x").get("made")
        seen["nobody"] = gates.peek_started("side", "y")
    flow.hooks.update(make=make, work=work)
    finish(flow.rt, flow.start())
    assert seen == {"early": False, "late": True, "at work": None, "nobody": {}}
    flow.hooks.clear()

    def done():
        wait_for(lambda: gates.peek_started("side", "x").get("made"))
        seen["done"] = gates.peek_started("side", "x")["made"]
    flow.hooks["work"] = done
    finish(flow.rt, flow.start())
    assert seen["done"] == 2


def test_stopping_and_restarting_keep_the_part(flow, monkeypatch):
    begun, go = threading.Event(), threading.Event()
    flow.hooks.update(work=lambda: (begun.set(), go.wait(20)))
    run_id = flow.start()
    assert begun.wait(20)
    wait_for(lambda: flow.side(run_id)["status"] == "completed")
    flow.rt.cancel(run_id)
    go.set()
    wait_for(lambda: not flow.rt._at_work(flow.rt.records.run(run_id)))
    flow.hooks.clear()
    flow.rt.recover(run_id)
    assert got(flow, run_id) == 1 and flow.seen["make"] == 1


def test_an_app_that_ended_goes_on_with_both(flow):
    held = threading.Event()
    flow.hooks.update(make=lambda: held.wait(3), work=lambda: held.wait(3))
    run_id = flow.start()
    wait_for(lambda: flow.seen["make"] and flow.seen["work"])
    store = flow.rt.store
    flow.rt.close()
    flow.hooks.clear()
    again = WorkflowRuntime(store)
    try:
        again.startup()
        finish(again, run_id)
        assert len(again.records.children(run_id)) == 1
    finally:
        again.close()
