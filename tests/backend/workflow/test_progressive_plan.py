"""The workflow scheduler can release a dependent without waiting for unrelated work, even across a restart."""

from __future__ import annotations

import threading
from collections import Counter
from typing import TypedDict

import pytest

from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401
from core_daemon.workflow import dependencies, gates, registry
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition


class State(TypedDict, total=False):
    key: str
    supplied: dict
    made: dict
    done: dict


@pytest.fixture
def plan(rt):  # noqa: F811
    workflow = "parallel.standard"
    needs = {"panel": [], "long": [], "paint": ["panel"], "seal": ["paint"], "print": ["panel", "long"]}
    seen, hooks = Counter(), {}

    def build(state):
        key = state["key"]
        seen[key] += 1
        assert set(state["supplied"]) == set(needs[key])
        if key in hooks:
            hooks[key]()
        return {"made": {"version": seen[key], "inputs": {k: row["version"] for k, row in state["supplied"].items()}}}

    def dispatch(state):
        done = {}

        def start(key):
            supplied = {k: done[k] for k in needs[key]}
            return {"graph": "part", "key": key, "required": True, "input": {"key": key, "supplied": supplied}}

        def take(row):
            if row["key"] in hooks.get("rejected", ()):
                return "reject"
            done[row["key"]] = row["output"]
            return True

        gates.wait_plan(needs, done, start, take, whole=True)
        assert done.keys() == needs.keys() - dependencies.affected(needs, hooks.get("rejected", set()))
        return {"done": done}

    registry.register(WorkflowDefinition(
        id=workflow, domain="test", label="Parallel", stages=[StageSpec("stage", "Plan")],
        graphs={
            "main": GraphSpec("main", State, "start", [
                NodeSpec("start", "Start", "stage", fn=lambda state: {}, next="parts"),
                NodeSpec("parts", "Parts", "stage", fn=dispatch, hidden=True, next="finish"),
                NodeSpec("finish", "Finish", "stage", fn=lambda state: {}),
            ]),
            "part": GraphSpec("part", State, "build", [NodeSpec("build", "Build", "stage", fn=build)],
                              output=lambda state: state["made"], parent_node="parts"),
        }, digest=lambda state: {"passed": True, "done": state["done"]}))
    try:
        yield lambda: rt.start(workflow, {})["run_id"], seen, hooks
    finally:
        registry.unregister(workflow)


def test_work_plan_shows_unstarted_dependants_without_leaking_inputs(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    hold, making = threading.Event(), threading.Event()
    hooks.update(long=lambda: hold.wait(30), paint=lambda: (making.set(), hold.wait(30)))
    root = start()
    try:
        assert making.wait(15), seen
        wait_for(lambda: rt.records.run(root)["status"] == "waiting_children")
        detail = rt.detail(root)
        work, = detail["workPlans"]
        assert work["parentId"] == root
        items = {row["key"]: row for row in work["items"]}
        assert set(items) == {"panel", "long", "paint", "seal", "print"}
        assert items["seal"] == {"key": "seal", "after": ["paint"], "state": "waiting", "runId": None}
        assert items["panel"]["state"] == "accepted"
        assert items["print"]["after"] == ["panel", "long"] and not items["print"]["runId"]
        assert items["paint"]["state"] == items["long"]["state"] == "dispatched"
        assert {row["runId"] for row in work["items"] if row["runId"]} == {c["id"] for c in detail["children"]}
        rt._flows.clear()
        assert rt.detail(root)["workPlans"] == [work]
    finally:
        hold.set()
    assert finish(rt, root)["status"] == "completed"
    assert rt.detail(root)["workPlans"] == []


def test_release_requires_a_full_set_and_does_not_repeat_supersets():
    needs = {"root": [], "slow": [], "a": ["root"], "b": [], "c": ["a", "b"], "d": ["a", "b", "slow"]}
    assert dependencies.releases(needs, {"root"}, ["a", "b", "slow"]) == [["a", "b"]]
    assert dependencies.releases(needs, {"root", "a"}, ["b", "slow"]) == [["b"]]
    assert dependencies.releases(needs, {"root", "a", "b"}, ["slow", "c"]) == [["slow"]]
    assert dependencies.releases(needs, {"root", "a", "b", "c"}, ["slow"]) == []


def test_returned_but_rejected_check_blocks_only_its_own_chain(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    hooks["rejected"] = {"long"}
    # This branch must deliver first, to exercise the subsequent release of paint and seal.
    got = threading.Event()
    hooks["long"] = got.set
    hooks["panel"] = lambda: got.wait(5)
    result = finish(rt, start())
    assert result["status"] == "completed", result.get("error")
    assert seen == {"panel": 1, "long": 1, "paint": 1, "seal": 1}
    assert set(result["output"]["digest"]["done"]) == {"panel", "paint", "seal"}


def test_rejection_prevents_indirect_dependants_and_does_not_loop(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    hooks["rejected"] = {"panel"}
    result = finish(rt, start())
    assert result["status"] == "completed", result.get("error")
    assert seen == {"panel": 1, "long": 1}
    assert list(result["output"]["digest"]["done"]) == ["long"]


def test_two_descendants_run_before_unrelated_work_finishes_and_rollback_is_selective(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    open_long, reached = threading.Event(), threading.Event()
    hooks["long"] = lambda: open_long.wait(20)
    hooks["seal"] = reached.set
    root = start()
    try:
        assert reached.wait(15), (seen, rt.records.run(root)["error"])
        assert seen["long"] == 1 and seen["print"] == 0
    finally:
        open_long.set()
    done = finish(rt, root)["output"]["digest"]["done"]
    assert done["print"]["inputs"] == {"panel": 1, "long": 1}
    assert all(seen[k] == 1 for k in done)
    wait_for(lambda: not rt._active)
    rt.rollback(root + ":part:paint", node_id="build")
    again = finish(rt, root)["output"]["digest"]["done"]
    assert seen == {"panel": 1, "long": 1, "paint": 2, "seal": 2, "print": 1}
    assert again["seal"]["inputs"] == {"paint": 2}
    wait_for(lambda: not rt._active)
    rt.rollback(root + ":part:panel", node_id="build")
    again = finish(rt, root)["output"]["digest"]["done"]
    assert seen == {"panel": 2, "long": 1, "paint": 3, "seal": 3, "print": 2}
    assert again["print"]["inputs"] == {"panel": 2, "long": 1}


def test_failed_sibling_does_not_stop_other_branches_or_relaunch_them_on_recovery(plan, rt):  # noqa: F811
    start, seen, hooks = plan

    def refuse():
        raise ValueError("worker failed")

    hooks["long"] = refuse
    root = start()
    fail = finish(rt, root, "failed")
    assert "long" in fail["error"] and seen["seal"] == 1 and seen["print"] == 0
    hooks.clear()
    wait_for(lambda: not rt._active)
    rt.recover(root)
    done = finish(rt, root)["output"]["digest"]["done"]
    assert done["print"]["inputs"] == {"panel": 1, "long": 2}
    assert seen == {"panel": 1, "long": 2, "paint": 1, "seal": 1, "print": 1}


def test_redo_of_a_joined_part_does_not_strand_a_sibling_stopped_with_the_parent(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    reached = threading.Event()

    def pause():
        while not reached.wait(.01):
            gates.context().check_cancelled()

    hooks["paint"] = pause
    root = start()
    try:
        wait_for(lambda: seen["paint"] and seen["print"])
        finish(rt, root + ":part:print")
        wait_for(lambda: rt.records.run(root)["status"] == "waiting_children")
        rt.cancel(root)
        wait_for(lambda: not rt._active)
    finally:
        reached.set()
    # The result of long already released print. Going back has to reopen the shared wait
    # without resuming the stopped paint job or silently treating it as an independent failure.
    rt.rollback(root + ":part:long", node_id="build")
    finish(rt, root + ":part:long")
    wait_for(lambda: not rt._active)
    assert rt.records.run(root)["status"] == "cancelled"
    assert seen == {"panel": 1, "long": 2, "print": 1, "paint": 1}
    assert rt.records.run(root + ":part:paint")["status"] == "cancelled"
    rt.close()
    fresh = WorkflowRuntime(rt.store)
    try:
        fresh.recover(root)
        done = finish(fresh, root)["output"]["digest"]["done"]
        assert done["print"]["inputs"] == {"panel": 1, "long": 2}
        assert done["seal"]["inputs"] == {"paint": 2}
        assert seen == {"panel": 1, "long": 2, "paint": 2, "seal": 1, "print": 2}
    finally:
        fresh.close()


def test_recover_an_interrupted_branch_from_disk_after_the_other_branch_was_joined(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    reached = threading.Event()

    def pause():
        while not reached.wait(.01):
            gates.context().check_cancelled()

    hooks["long"] = pause
    root = start()
    try:
        wait_for(lambda: seen["seal"])
        finish(rt, root + ":part:seal")
        wait_for(lambda: rt.records.run(root)["status"] == "waiting_children")
        rt.close()
    finally:
        reached.set()
    fresh = WorkflowRuntime(rt.store)
    try:
        fresh.recover(root)
        done = finish(fresh, root)["output"]["digest"]["done"]
        assert done["print"]["inputs"] == {"panel": 1, "long": 2}
        assert seen == {"panel": 1, "long": 2, "paint": 1, "seal": 1, "print": 1}
    finally:
        fresh.close()
