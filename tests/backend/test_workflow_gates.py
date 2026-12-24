from __future__ import annotations

import threading
from typing import Any, Callable

import pytest

import workflow_fixture as fx
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from core_daemon.workflow import gates, registry
from core_daemon.workflow.runtime import RunCtx
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition
from typing import TypedDict


class MiniState(TypedDict, total=False):
    start: str
    got: str
    tries: int
    path: list[str]
    flag: bool


def request(title: str = "q", **extra: Any) -> dict:
    return {"kind": "form_confirm", "title": title, "summary": title, "items": [], "assetId": None,
            "options": [{"action": "approve", "label": "ok"}], **extra}


def define(rt, nodes: list[NodeSpec], *, entry: str, enter: Callable | None = None, enters: tuple[str, ...] = (),
           every: set[str] | None = None):
    defn = WorkflowDefinition(
        id="mini.standard", domain="mini", label="Mini", graphs={"main": GraphSpec("main", MiniState, entry, nodes, enter=enter, enters=enters)},
        stages=(StageSpec("s", "S"),), every_stops=frozenset(every or ()), key_stops=frozenset(every or ()),
    )
    registry.register(defn)
    return defn


@pytest.fixture(autouse=True)
def _forget_mini():
    yield
    registry.unregister("mini.standard")


def pending(rt, run_id):
    return rt.detail(run_id)["interrupts"]


def test_context_outside_a_run_is_an_error():
    with pytest.raises(RuntimeError):
        gates.context()


def test_inner_interrupt_keeps_its_answer_when_the_cap_is_passed_meanwhile(rt):
    def first(state):
        decision = gates.ask_person(request("login", kind="manual_action"))
        return {"got": decision.get("note", "")}

    nodes = [
        NodeSpec("first", "First", "s", by="ai", fn=first, next="second"),
        NodeSpec("second", "Second", "s", by="ai", fn=lambda s: {"path": ["second"]}),
    ]
    define(rt, nodes, entry="first")
    run_id = rt.start("mini.standard", {}, policy={"mode": "auto", "spendCap": {"tokens": 5}})["run_id"]
    wait_for(lambda: pending(rt, run_id))
    login = pending(rt, run_id)[0]
    assert login["kind"] == "manual_action"
    rt.records.add_spend(run_id, run_id, "first", "tokens", 50)
    rt.resume(run_id, {"action": "approve", "note": "logged in", "interruptId": login["interruptId"]}, "in_app")
    wait_for(lambda: [r for r in pending(rt, run_id) if r["nodeId"] == "second"])
    assert rt._graph({"workflow_id": "mini.standard", "graph": "main"}).get_state(rt._config(run_id)).values["got"] == "logged in"
    cap = pending(rt, run_id)[0]
    assert cap["data"]["reason"] == "spend_cap"
    rt.resume(run_id, {"action": "approve", "interruptId": cap["interruptId"]}, "in_app")
    finish(rt, run_id)


@pytest.mark.parametrize("where", ["inner", "gate", "cap"])
def test_a_question_answered_with_stop_is_asked_again_when_the_run_is_taken_up(rt, where):
    done = []

    def before(state):
        done.append("before")
        gates.context().spend("tokens", 50)
        return {}

    def work(state):
        done.append("work")
        if where == "inner":
            return {"got": gates.ask_person(request("second", personOnly=True)).get("note", "")}
        return {}

    nodes = [NodeSpec("before", "Before", "s", fn=before, next="work"),
             NodeSpec("work", "Work", "s", by="ai", fn=work, review=lambda s: request() if where == "gate" else None,
                      apply=lambda s, d: {"got": d.get("note", "")} if where == "gate" else {})]
    define(rt, nodes, entry="before", every={"work"})
    policy = {"mode": "every", "spendCap": {"tokens": 5}} if where == "cap" else {"mode": "every"}
    run_id = rt.start("mini.standard", {}, policy=policy)["run_id"]
    seen = []
    for action in ("abort", "abort", "approve"):
        wait_for(lambda: pending(rt, run_id))
        (question,) = pending(rt, run_id)
        seen.append(question["interruptId"])
        rt.resume(run_id, {"action": action, "note": "yes", "interruptId": question["interruptId"]}, "in_app")
        if action == "abort":
            finish(rt, run_id, "cancelled")
            assert not pending(rt, run_id)
            rt.recover(run_id)
    finish(rt, run_id)
    assert len(set(seen)) == 3 and done.count("before") == 1
    got = rt._graph({"workflow_id": "mini.standard", "graph": "main"}).get_state(rt._config(run_id)).values.get("got")
    assert got == (None if where == "cap" else "yes")


def test_raise_cap_is_idempotent_for_the_same_decision(rt):
    define(rt, [NodeSpec("only", "Only", "s")], entry="only")
    run = rt.start("mini.standard", {}, policy={"mode": "auto", "spendCap": {"tokens": 5}})
    finish(rt, run["run_id"])
    rt.records.add_spend(run["run_id"], run["run_id"], "only", "tokens", 5)
    ctx = RunCtx(rt, rt.records.run(run["run_id"]), threading.Event())
    ctx.raise_cap({"action": "approve"})
    first = ctx.policy()["spendCap"]["tokens"]
    ctx.raise_cap({"action": "approve"})
    assert ctx.policy()["spendCap"]["tokens"] == first > 5
    ctx.raise_cap({"action": "approve", "formValues": {"spendCap": {"tokens": 7}}})
    assert ctx.policy()["spendCap"]["tokens"] == first


@pytest.mark.parametrize("where", ["review", "judge", "apply"])
def test_gate_exception_is_a_node_error_of_the_gate_node(rt, where):
    def broken(*args):
        raise ValueError(f"{where} broke")

    kwargs = {"review": lambda s: request(), "judge": lambda s: {"action": "approve"}, "apply": None}
    kwargs[where] = broken
    define(rt, [NodeSpec("n", "Node", "s", fn=lambda s: {}, **kwargs)], entry="n")
    run_id = rt.start("mini.standard", {})["run_id"]
    run = finish(rt, run_id, "failed")
    assert f"{where} broke" in run["error"]
    errors = [e for e in rt.events(run_id, 0, 1000) if e["kind"] == "node_error"]
    assert [(e["nodeId"], e["payload"]["gate"]) for e in errors] == [("n", True)]


def test_route_enter_judge_apply_and_rework_loop(rt):
    runs: list[str] = []

    def work(state):
        runs.append("work")
        return {"tries": state.get("tries", 0) + 1}

    def judge(state):
        return {"action": "approve" if state.get("tries", 0) >= 3 else "revise"}

    def apply(state, decision):
        return {"flag": decision["action"] == "approve"}

    nodes = [
        NodeSpec("work", "Work", "s", fn=work, review=lambda s: request(), judge=judge, apply=apply,
                 route=lambda s: "done" if s.get("flag") else "work", routes=("work", "done")),
        NodeSpec("done", "Done", "s", fn=lambda s: {"path": ["done"]}),
        NodeSpec("alt", "Alt", "s", fn=lambda s: {"path": ["alt"]}),
    ]
    define(rt, nodes, entry="work", enter=lambda s: "alt" if s.get("start") == "alt" else "work", enters=("alt",))
    run_id = rt.start("mini.standard", {})["run_id"]
    finish(rt, run_id)
    assert runs == ["work"] * 3
    state = rt._graph({"workflow_id": "mini.standard", "graph": "main"}).get_state(rt._config(run_id)).values
    assert state["flag"] is True and state["path"] == ["done"]
    alt = rt.start("mini.standard", {"start": "alt"})["run_id"]
    finish(rt, alt)
    assert rt._graph({"workflow_id": "mini.standard", "graph": "main"}).get_state(rt._config(alt)).values["path"] == ["alt"]
    judged = [e for e in rt.events(run_id, 0, 1000) if e["kind"] == "node_done"]
    assert len(judged) == 4


def test_once_runs_the_action_once_and_flags_an_unfinished_one(rt):
    define(rt, [NodeSpec("only", "Only", "s")], entry="only")
    run = rt.start("mini.standard", {})
    finish(rt, run["run_id"])
    ctx = RunCtx(rt, rt.records.run(run["run_id"]), threading.Event())
    calls: list[int] = []
    assert ctx.once("k", lambda: calls.append(1) or "v") == "v"
    assert ctx.once("k", lambda: calls.append(2) or "w") == "v" and calls == [1]
    rt.records.once_begin(run["run_id"], "half")
    with pytest.raises(gates.Unsure):
        ctx.once("half", lambda: calls.append(3))
    assert calls == [1]


def test_new_dir_is_versioned_and_windows_safe(rt):
    define(rt, [NodeSpec("only", "Only", "s")], entry="only")
    run = rt.start("mini.standard", {})
    finish(rt, run["run_id"])
    ctx = RunCtx(rt, {**rt.records.run(run["run_id"]), "run_id": "a:b:c", "component_id": "x/y"}, threading.Event())
    ctx.node_id = "shape"
    first, second = ctx.new_dir(), ctx.new_dir()
    assert (first.name, second.name) == ("1", "2") and first.parent == second.parent
    assert ":" not in str(first.relative_to(rt.store.root)) and first.is_dir()
