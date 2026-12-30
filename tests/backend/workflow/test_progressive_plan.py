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
        expected = {"fix": ["panel"], "inspect": ["fix"]}.get(key, needs.get(key))
        assert set(state["supplied"]) == set(expected)
        if key in hooks:
            hooks[key]()
        return {"made": {"version": seen[key], "inputs": {k: row["version"] for k, row in state["supplied"].items()}}}

    def dispatch(state):
        done = {}
        declined = {}

        def start(key):
            if key == "unused":
                return None
            if key == "inspect":
                supplied = {"fix": done["fix"]}
            else:
                supplied = {"panel": declined["panel"]} if key == "fix" else {k: done[k] for k in needs[key]}
            return {"graph": "part", "key": key, "required": key not in hooks.get("optional", ()),
                    "input": {"key": key, "supplied": supplied}}

        def take(row):
            if row["key"] == "panel" and hooks.get("requestFix"):
                declined["panel"] = row["output"]
                return "reject" if hooks.get("settle") else "repair"
            if row["key"] in hooks.get("rejected", ()):
                return "reject"
            done[row["key"]] = row["output"]
            return True

        conditions = {"fix": ["panel"], "unused": ["panel"]} if hooks.get("settle") else {}
        if hooks.get("followUp"):
            conditions = {"inspect": ["fix"], "cannotStart": ["unused"], **conditions}
        gates.wait_plan(needs, done, start, take, whole=True,
                        optional=frozenset(hooks.get("optional", ())),
                        repairs={"panel": "fix"} if hooks.get("canFix") else None,
                        settled=conditions)
        if declined:
            assert set(done) == ({"long", "fix", "inspect"} if hooks.get("followUp") else {"long", "fix"})
            return {"done": done}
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


@pytest.mark.parametrize("failed", ["long", "paint"])
def test_optional_failure_blocks_only_the_consumers_of_that_result(plan, rt, failed):  # noqa: F811
    start, seen, hooks = plan

    def refuse():
        raise ValueError("proposal failed")

    hooks.update(optional={"long", "panel", "paint"}, rejected={failed})
    hooks[failed] = refuse
    root = start()
    done = finish(rt, root)["output"]["digest"]["done"]
    expected = {"panel", "paint", "seal"} if failed == "long" else {"panel", "long", "print"}
    assert set(done) == expected
    assert seen == Counter(expected | {failed})
    assert rt.records.run(root + ":part:" + failed)["status"] == "failed"


def test_conditional_repair_does_not_release_dependants_or_wait_for_unrelated_workers(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    hold, repairing = threading.Event(), threading.Event()
    hooks.update(long=lambda: hold.wait(30), fix=repairing.set, requestFix=True, settle=True)
    root = start()
    try:
        assert repairing.wait(15), seen
        assert not seen["unused"] and not seen["paint"]
    finally:
        hold.set()
    wait_for(lambda: rt.records.run(root)["status"] == "completed")
    assert seen == {"panel": 1, "fix": 1, "long": 1}


def test_conditional_followup_consumes_only_an_actual_result_without_waiting_for_the_wave(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    hold, inspecting = threading.Event(), threading.Event()
    hooks.update(long=lambda: hold.wait(30), inspect=inspecting.set, requestFix=True, settle=True, followUp=True)
    root = start()
    try:
        assert inspecting.wait(15), seen
        assert not seen["paint"] and not seen["cannotStart"]
    finally:
        hold.set()
    wait_for(lambda: rt.records.run(root)["status"] == "completed")
    assert seen == {"panel": 1, "fix": 1, "inspect": 1, "long": 1}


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


def test_early_repair_uses_the_rejected_input_and_never_releases_consumers(plan, rt):  # noqa: F811
    start, seen, hooks = plan
    repaired, release = threading.Event(), threading.Event()
    hooks.update(canFix=True, requestFix=True, fix=repaired.set, long=lambda: release.wait(30))
    run_id = start()
    try:
        assert repaired.wait(15)
        assert not release.is_set()
    finally:
        release.set()
    result = finish(rt, run_id)
    assert result["status"] == "completed", result.get("error")
    assert result["output"]["digest"]["done"]["fix"]["inputs"] == {"panel": 1}
    assert seen == {"panel": 1, "long": 1, "fix": 1}
    panel, = (row for row in rt.records.children(run_id) if row["child_key"] == "panel")
    hooks["requestFix"] = False
    rt.rollback(panel["run_id"], node_id="build")
    result = finish(rt, run_id)
    assert result["status"] == "completed", result.get("error")
    assert seen == {"panel": 2, "long": 1, "fix": 1, "paint": 1, "seal": 1, "print": 1}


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
