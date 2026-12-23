"""A run may only be called finished when its last step ran, however it was interrupted before."""

import threading
from operator import add
from typing import Annotated, Any, TypedDict

import pytest

from core_daemon.store import Problem
from core_daemon.workflow import gates, registry
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition
from test_workflow_gates import request
from workflow_fixture import counter, rt, wait_for  # noqa: F401  (fixtures)


class State(TypedDict, total=False):
    log: Annotated[list[str], add]
    note: str


@pytest.fixture(autouse=True)
def _forget_mini():
    yield
    registry.unregister("mini.standard")


def define(nodes: list[NodeSpec], every: tuple[str, ...] = ()) -> None:
    registry.register(WorkflowDefinition(
        id="mini.standard", domain="mini", label="Mini", graphs={"main": GraphSpec("main", State, nodes[0].id, nodes)},
        stages=(StageSpec("s", "S"),), every_stops=frozenset(every), key_stops=frozenset(every),
    ))


def step(name: str, ran: list[str], **more: Any) -> NodeSpec:
    def work(state):
        ran.append(name)
        return {"log": [name]}

    return NodeSpec(name, name, "s", **{"fn": work, **more})


def settled(rt, run_id: str) -> str:
    def look():
        with rt._lock:
            busy = run_id in rt._active
        status = rt.records.run(run_id)["status"]
        return status if not busy and status not in ("queued", "running") else None

    return wait_for(look)


@pytest.mark.parametrize("stopped_at", ["one", "two"])
def test_a_run_stopped_while_a_step_finishes_goes_on_with_the_next_step(rt, stopped_at):
    ran: list[str] = []
    inside, go = threading.Event(), threading.Event()

    def slow(state):
        ran.append(stopped_at)
        inside.set()
        assert go.wait(10)
        return {"log": [stopped_at]}

    order = ["one", "two", "three"]
    define([step(n, ran, next=after, **({"fn": slow} if n == stopped_at else {})) for n, after in zip(order, ["two", "three", None])])
    run_id = rt.start("mini.standard", {})["run_id"]
    assert inside.wait(10)
    rt.cancel(run_id)
    go.set()
    assert settled(rt, run_id) == "cancelled"
    rt.recover(run_id)
    assert settled(rt, run_id) == "completed"
    assert ran == order


def test_a_failing_route_is_never_taken_for_the_end(rt):
    ran: list[str] = []
    broken = [True]

    def route(state):
        if broken[0]:
            raise OSError("unreadable")
        return "two"

    define([step("one", ran, apply=lambda s, d: {"note": "saved"}, route=route, routes=("two",)), step("two", ran)])
    run_id = rt.start("mini.standard", {})["run_id"]
    assert settled(rt, run_id) == "failed"
    broken[0] = False
    rt.recover(run_id)
    assert settled(rt, run_id) == "failed"
    assert "one" in rt.records.run(run_id)["error"] and ran == ["one"]
    rt.rollback(run_id, node_id="one")
    assert settled(rt, run_id) == "completed"
    assert ran == ["one", "one", "two"]


def test_a_run_waiting_at_a_step_that_no_longer_exists_says_so(rt):
    ran: list[str] = []
    define([step("one", ran, next="look"), step("look", ran, review=lambda s: request(), next="bake"), step("bake", ran)], ("look",))
    run_id = rt.start("mini.standard", {}, policy={"mode": "every"})["run_id"]
    assert settled(rt, run_id) == "waiting_human"
    question = rt.records.pending_interrupts(run_id)[0]["interrupt_id"]
    define([step("one", ran, next="scene"), step("scene", ran, next="bake"), step("bake", ran)])
    rt._graphs.clear()
    rt.resume(run_id, {"interruptId": question, "action": "approve"}, "in_app")
    assert settled(rt, run_id) == "failed"
    assert "look" in rt.records.run(run_id)["error"] and "bake" not in ran


def test_an_answer_is_not_given_twice_when_the_step_fails_after_it(rt):
    heard: list[str] = []
    broken = [True]

    def work(state):
        first = gates.ask_person(request("first", kind="manual_action"))
        if broken[0]:
            raise RuntimeError("provider down")
        second = gates.ask_person(request("second", kind="manual_action"))
        heard.extend([first["note"], second["note"]])
        return {"log": ["asked"]}

    define([NodeSpec("ask", "Ask", "s", fn=work)])
    run_id = rt.start("mini.standard", {})["run_id"]

    def answer(note):
        assert settled(rt, run_id) == "waiting_human"
        record = rt.records.pending_interrupts(run_id)[0]
        rt.resume(run_id, {"interruptId": record["interrupt_id"], "action": "approve", "note": note}, "in_app")
        return record["payload"]["title"]

    assert answer("yes to the first") == "first"
    assert settled(rt, run_id) == "failed"
    broken[0] = False
    rt.recover(run_id)
    assert answer("yes to the second") == "second"
    assert settled(rt, run_id) == "completed"
    assert heard == ["yes to the first", "yes to the second"]


def test_an_answer_the_state_does_not_allow_is_refused_and_the_question_stays_open(rt):
    def check(decision, state):
        if decision.get("note") not in state["log"]:
            raise Problem(422, "unknown item", code="BAD_ITEM")

    ran: list[str] = []
    define([step("one", ran, review=lambda s: request(), validate_decision=check, next="two"), step("two", ran)], ("one",))
    run_id = rt.start("mini.standard", {}, policy={"mode": "every"})["run_id"]
    assert settled(rt, run_id) == "waiting_human"
    question = rt.records.pending_interrupts(run_id)[0]["interrupt_id"]
    with pytest.raises(Problem):
        rt.resume(run_id, {"interruptId": question, "action": "approve", "note": "nine"}, "in_app")
    assert rt.records.pending_interrupts(run_id) and rt.records.run(run_id)["status"] == "waiting_human"
    rt.resume(run_id, {"interruptId": question, "action": "approve", "note": "one"}, "in_app")
    assert settled(rt, run_id) == "completed" and ran == ["one", "two"]
