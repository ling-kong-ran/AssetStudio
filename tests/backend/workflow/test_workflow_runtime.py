from __future__ import annotations

import errno
import json
import os
import sqlite3
import threading
import time
import zlib

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

import workflow_fixture as fx
from limits_fixture import changed
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from core_daemon.store import Problem, Store
from core_daemon.workflow import checkpointer, registry
from core_daemon.workflow.checkpointer import WorkflowSerializer
from core_daemon.workflow.runtime import WorkflowRuntime, total_memory_gb, workers_for

NORMAL = {"plan": 1, "spawn": 1, "assemble": 1, "submit": 1, "collect": 1, "grind": 1, "deliver": 1,
          "draw": 2, "check": 2, "fin": 2}


def test_progress_picks_current_component_review_without_mutating_the_child_tree():
    def child(run, parent, part, created, branch="live"):
        return {"run_id": run, "parent_run_id": parent, "component_id": part, "created_at": created,
                "parent_interrupt_id": branch}

    members = [child("later", "a", "one", 2), child("early", "a", "one", 1),
               child("other-parent", "b", "one", 3), child("other-part", "a", "two", 3),
               child("abandoned", "a", "one", 4, None), child("unbound", "a", None, 5),
               child("unbound2", "a", None, 6)]
    current = WorkflowRuntime._progress_members(members)
    assert {m["run_id"] for m in current} == {"later", "other-parent", "other-part", "unbound", "unbound2"}
    assert len(members) == 7 and members[0]["run_id"] == "later"


def pending(rt, run_id):
    return rt.detail(run_id)["interrupts"]


def test_run_completes_once_per_node_and_reports(rt, counter):
    run = rt.start("demo.standard", {"login": False})
    run_id = run["run_id"]
    finish(rt, run_id)
    assert fx.node_counts(counter) == NORMAL
    detail = rt.detail(run_id)
    assert detail["status"] == "completed" and detail["passed"] is True
    assert [n["id"] for n in detail["nodes"]] == [
        "plan", "assemble", "collect", "grind", "deliver", "draw", "check", "fin"]
    assert all(n["status"] == "done" for n in detail["nodes"])
    assert detail["nodes"][-1]["progress"] == {"done": 2, "total": 2}
    assert len(detail["children"]) == 2 and detail["spent"] == {"tokens": 10.0}
    assert [h["nodeId"] for h in detail["history"]][:3] == ["plan", "assemble", "collect"]
    kinds = [e["kind"] for e in rt.events(run_id, 0, 1000)]
    assert kinds.count("node_done") == sum(NORMAL.values())
    assert rt.bus.calls[-1] == ("finished", (run_id, "done"))
    assert detail["lastSeq"] == rt.events(run_id, 0, 1000)[-1]["seq"]


def test_node_exception_fails_with_readable_message_and_recovers(rt, counter):
    def boom(run_id):
        raise RuntimeError("provider exploded")

    fx.hooks["collect"] = boom
    run_id = rt.start("demo.standard", {})["run_id"]
    run = finish(rt, run_id, "failed")
    assert "provider exploded" in run["error"] and "Collect" in run["error"] and "Traceback" not in run["error"]
    errors = [e for e in rt.events(run_id, 0, 1000) if e["kind"] == "node_error"]
    assert errors and errors[0]["nodeId"] == "collect"
    # The terminal status is committed before the worker sends the notification.
    wait_for(lambda: bool(rt.bus.calls))
    assert rt.bus.calls[-1] == ("finished", (run_id, "failed"))
    fx.hooks.clear()
    recovering = rt.recover(run_id)
    assert recovering["status"] in ("queued", "running", "completed")
    assert not recovering.get("error")
    if recovering["status"] != "completed":
        assert not recovering.get("finished_at")
    assert not finish(rt, run_id).get("error")
    assert any(e["kind"] == "node_error" for e in rt.events(run_id, 0, 1000))
    assert fx.node_counts(counter)["deliver"] == 1


@pytest.mark.parametrize("reason, said", [
    (MemoryError(), "内存不够"),
    (OSError(errno.ENOSPC, "No space left on device"), "磁盘写满了"),
    (OSError(errno.EACCES, "Permission denied"), "the program stopped"),
])
def test_a_step_that_ran_out_of_room_says_so_and_can_be_retried(rt, reason, said):
    def boom(run_id):
        raise RuntimeError("the program stopped") from reason

    fx.hooks["collect"] = boom
    run_id = rt.start("demo.standard", {})["run_id"]
    assert said in finish(rt, run_id, "failed")["error"]
    fx.hooks.clear()
    rt.recover(run_id)
    finish(rt, run_id)


@pytest.mark.parametrize("before, now, after", [
    ({"cli": "antigravity", "cliModel": "old"}, "claude", {"cli": "claude"}),
    ({"cli": "antigravity"}, "codex", {"cli": "codex", "cliModel": "gpt-6.3-astra"}),
    ({"cli": "codex", "cliModel": "kept"}, "codex", {"cli": "codex", "cliModel": "kept"}),
    ({"cli": "claude"}, None, {"cli": "claude"}),
    ({}, "claude", {}),  # a run that uses no agent does not get one
])
def test_a_run_that_stopped_goes_on_with_the_agent_selected_now(rt, monkeypatch, tmp_path, before, now, after):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text('model = "gpt-6.3-astra"', encoding="utf-8")
    given = {"other": 1, **before}

    def boom(run_id):
        raise RuntimeError("this agent cannot do it")

    fx.hooks["collect"] = boom
    run_id = rt.start("demo.standard", given)["run_id"]
    finish(rt, run_id, "failed")
    fx.hooks.clear()
    again = rt.start_again(run_id, now)["run_id"]
    finish(rt, again)
    rt.recover(run_id, now)
    finish(rt, run_id)
    for each in (run_id, again):
        assert rt.records.run(each)["input"] == {"other": 1, **after}
    said = [e["payload"]["text"] for e in rt.events(run_id, 0, 1000) if e["kind"] == "log" and "接下来由" in e["payload"].get("text", "")]
    assert len(said) == (after != before)


def test_stage_timing_counts_old_revisions_and_unions_parallel_steps(rt, monkeypatch):
    root = rt.start("demo.standard", {"login": False})["run_id"]
    finish(rt, root)
    detail = rt.detail(root)
    node = next(n for n in detail["nodes"] if n["id"] == "draw")
    child, sibling = [row["id"] for row in detail["children"]]
    other = next(n["id"] for n in detail["nodes"] if n["stage"] == node["stage"] and n["id"] != "draw")

    def done(run, name, start, end):
        return {"run_id": run, "node_id": name, "kind": "node_done", "ts": end, "workflow_id": None, "graph": None,
                "payload": {"seconds": end - start}}

    events = [done("previous", "draw", 1, 7), done(child, "draw", 13, 17),
              done(sibling, "draw", 12, 15), done(sibling, other, 14, 19)]
    monkeypatch.setattr(rt.records, "timing_events", lambda _: (4, events))
    root_info = rt.detail(root)
    assert root_info["workerCapacity"] == rt.workers() > 0
    assert next(s for s in root_info["stages"] if s["id"] == node["stage"])["seconds"] == 13
    assert next(n for n in root_info["nodes"] if n["id"] == "draw")["seconds"] == 11
    assert next(n for n in rt.detail(child)["nodes"] if n["id"] == "draw")["seconds"] == 4
    assert len(root_info["children"]) == 2
    assert {c["id"]: c["stepSeconds"] for c in root_info["children"]} == {child: 4, sibling: 7}
    assert all(c["activeStepAt"] is None for c in root_info["children"])
    events.insert(1, {"run_id": root, "kind": "rollback", "node_id": None, "workflow_id": None, "ts": 9})
    for seq, row in enumerate(events):
        row["seq"] = seq
    stage = next(s for s in rt.detail(root)["stages"] if s["id"] == node["stage"])
    assert stage["previousSeconds"] == 6 and stage["seconds"] == 7 and stage["reused"] is False
    assert next(n for n in rt.detail(root)["nodes"] if n["id"] == "draw")["seconds"] == 5
    events.append({"run_id": root, "kind": "rollback", "node_id": None, "seq": 5, "ts": 21, "workflow_id": None})
    stage = next(s for s in rt.detail(root)["stages"] if s["id"] == node["stage"])
    assert stage["previousSeconds"] == 13 and stage["seconds"] == 0 and stage["reused"] is True
    assert all(c["stepSeconds"] is None for c in rt.detail(root)["children"])
    assert next(n for n in rt.detail(child)["nodes"] if n["id"] == "draw")["seconds"] == 4


def test_required_child_recovery_rejoins_only_after_its_checkpoint_finishes(rt, counter, monkeypatch):
    from core_daemon.workflow import gates
    wait = gates.wait_children
    monkeypatch.setattr(gates, "wait_children", lambda jobs: wait([{**j, "required":True} for j in jobs]))

    def fail_b(run_id):
        if run_id.endswith(":b"):
            raise RuntimeError("child b broke")

    fx.hooks["fin"] = fail_b
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id, "failed")
    before = fx.node_counts(counter)
    assert not before.get("assemble") and before["draw"] == 2
    fx.hooks.clear()
    rt.recover(run_id)
    finish(rt, run_id)
    children = rt.records.children(run_id)
    assert len(children) == 2 and all(c["status"]=="completed" for c in children)
    after = fx.node_counts(counter)
    assert after["assemble"] == 1 and after["draw"] == 2


def test_only_the_parts_that_made_the_run_fail_are_named(rt, monkeypatch):
    from core_daemon.workflow import gates
    from core_daemon.workflow.channels.base import failed_parts

    def breaks(text, only=""):
        def hook(run_id):
            if run_id.endswith(only):
                raise RuntimeError(text)
        return hook

    fx.hooks.update(fin=breaks("a rework gave nothing", ":b"), assemble=breaks("the disk is full"))
    optional = rt.start("demo.standard", {})["run_id"]
    assert "the disk is full" in finish(rt, optional, "failed")["error"]
    assert failed_parts(rt.records, optional) == [], "the run went on without that part"

    wait = gates.wait_children
    monkeypatch.setattr(gates, "wait_children", lambda jobs: wait([{**job, "required": True} for job in jobs]))
    needed = rt.start("demo.standard", {})["run_id"]
    finish(rt, needed, "failed")
    ((part,), title) = failed_parts(rt.records, needed), rt.records.run(f"{needed}:part:b")["title"]
    assert part["title"] == title and "a rework gave nothing" in part["error"]
    fx.hooks.pop("fin")
    rt.recover(needed)
    wait_for(lambda: "the disk is full" in (rt.records.run(needed)["error"] or ""))
    assert failed_parts(rt.records, needed) == []


def test_login_child_waits_while_sibling_finishes_then_continues_at_once(rt):
    run_id = rt.start("demo.standard", {"login": True})["run_id"]
    wait_for(lambda: pending(rt, run_id) and {c["status"] for c in rt.detail(run_id)["children"]} ==
             {"completed", "waiting_human"})
    detail = rt.detail(run_id)
    children = {c["componentId"]: c for c in detail["children"]}
    assert children["a"]["status"] == "completed" and children["b"]["status"] == "waiting_human"
    assert detail["status"] == "waiting_children"
    request = detail["interrupts"][0]
    assert request["kind"] == "manual_action" and request["runId"] == children["b"]["id"]
    # The question can be answered from the moment it is recorded, a little before it is announced.
    wait_for(lambda: rt.bus.calls)
    assert rt.bus.calls[0][0] == "opened"
    rt.resume(children["b"]["id"], {"action": "approve", "interruptId": request["interruptId"]}, "in_app")
    finish(rt, run_id)
    assert rt.records.run(children["b"]["id"])["status"] == "completed"


def test_policy_auto_while_stopped_lets_judge_answer(rt):
    run_id = rt.start("demo.standard", {}, policy={"mode": "every"})["run_id"]
    wait_for(lambda: pending(rt, run_id))
    plan = pending(rt, run_id)[0]
    assert plan["nodeId"] == "plan"
    rt.set_policy(run_id, {"mode": "auto"})
    finish(rt, run_id)
    record = rt.records.interrupt(plan["interruptId"])
    assert record["status"] == "resolved" and record["resolved_channel"] == "autopilot"
    assert record["decision"]["sourceChannel"] == "autopilot"
    assert record["decision"]["note"] == "judged auto"  # it can ask for the run, as it can when it judges inside the step
    assert rt.detail(run_id)["policy"]["mode"] == "auto" and not rt.records.doubts(run_id)


def test_an_answer_between_the_record_and_the_waiting_status_still_wakes_the_run(rt, monkeypatch):
    """A poller sees the interrupt record before the run is marked waiting_human and answers at once."""
    register = rt._register

    def answer_at_once(run, item):
        record, request = register(run, item)
        if request is not None:
            rt.resume(run["run_id"], {"action": "approve", "interruptId": record["interrupt_id"]}, "in_app")
        return record, request

    monkeypatch.setattr(rt, "_register", answer_at_once)
    run_id = rt.start("demo.standard", {}, policy={"mode": "every"})["run_id"]
    finish(rt, run_id)
    assert rt.records.pending_interrupts(run_id) == []


def test_spend_cap_stops_before_an_ai_step_until_a_person_raises_it_and_not_in_auto(rt, counter):
    cap = {"mode": "auto", "spendCap": {"tokens": 10}}
    run_id = rt.start("demo.standard", {}, policy=cap)["run_id"]
    wait_for(lambda: pending(rt, run_id))
    request = pending(rt, run_id)[0]
    assert request["personOnly"] and request["data"]["reason"] == "spend_cap" and request["nodeId"] == "submit"
    assert request["data"]["kinds"] == ["tokens"] and fx.node_counts(counter).get("submit", 0) == 0 and fx.provider_tasks() == []
    rt.set_policy(run_id, cap)
    rt.set_policy(run_id, {"mode": "auto", "spendCap": {"tokens": 10}, "stops": {}})
    wait_for(lambda: rt._queue.empty(), 5)
    assert [r["interruptId"] for r in pending(rt, run_id)] == [request["interruptId"]]
    assert rt.records.run(run_id)["status"] == "waiting_human"
    rt.resume(run_id, {"action": "approve", "interruptId": request["interruptId"],
                       "formValues": {"spendCap": {"tokens": 100}}}, "in_app")
    finish(rt, run_id)
    assert len(fx.provider_tasks()) == 1 and rt.detail(run_id)["policy"]["spendCap"] == {"tokens": 100.0}


def test_stop_set_while_running_applies_at_next_gate(rt):
    entered, release = threading.Event(), threading.Event()
    fx.hooks["plan"] = lambda run_id: (entered.set(), release.wait(20))
    run_id = rt.start("demo.standard", {})["run_id"]
    assert entered.wait(20)
    rt.set_policy(run_id, {"mode": "custom", "stops": {"deliver": True}})
    release.set()
    wait_for(lambda: rt.records.run(run_id)["status"] == "waiting_human")
    request = pending(rt, run_id)[0]
    assert request["nodeId"] == "deliver"
    detail = rt.detail(run_id)
    assert detail["mode"] == "custom" and [n["id"] for n in detail["nodes"] if n["stops"]] == ["deliver"]
    assert [n["status"] for n in detail["nodes"] if n["id"] == "deliver"] == ["waiting"]
    rt.resume(run_id, {"action": "approve", "interruptId": request["interruptId"]}, "in_app")
    finish(rt, run_id)


def test_sixteen_threads_resume_once(rt, counter):
    run_id = rt.start("demo.standard", {}, policy={"mode": "every"})["run_id"]
    wait_for(lambda: pending(rt, run_id))
    interrupt_id = pending(rt, run_id)[0]["interruptId"]
    for run, interrupt, status in (("nope", interrupt_id, 404), (run_id, "not-mine", 409)):
        with pytest.raises(Problem) as refused:
            rt.resume(run, {"action": "approve", "interruptId": interrupt}, "in_app")
        assert refused.value.status == status, run
    barrier = threading.Barrier(16)
    outcomes: list[object] = []

    def attempt() -> None:
        barrier.wait()
        try:
            rt.resume(run_id, {"action": "approve", "interruptId": interrupt_id}, "in_app")
            outcomes.append("ok")
        except Problem as exc:
            outcomes.append((exc.status, exc.code))

    threads = [threading.Thread(target=attempt) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 1
    assert outcomes.count((409, "WORKFLOW_INTERRUPT_RESOLVED")) == 15
    wait_for(lambda: [r for r in pending(rt, run_id) if r["nodeId"] == "assemble"])
    counts = fx.node_counts(counter)
    assert counts["plan"] == 1 and counts["spawn"] == 1


def test_a_run_that_starts_while_it_is_being_stopped_is_stopped_too(rt, monkeypatch):
    """Stopping one part frees a worker, so the next queued part can start in the middle of the stop."""
    jobs, seen, real = [], [], rt._set
    monkeypatch.setattr(rt, "_submit", lambda job, key: jobs.append(job))
    run_id = rt.start("demo.standard", {}, policy={"mode": "auto"})["run_id"]

    def settle(*args):  # the run has just started when the stop reaches its status
        seen.append(rt._cancel[run_id].is_set())

    def set_status(item, status, **cols):
        if status == "cancelled" and jobs:
            job = jobs.pop()
            monkeypatch.setattr(rt, "_graph", lambda *a: (_ for _ in ()).throw(Started()))
            with pytest.raises(Started):
                rt._run_job(item, rt._pending[item].pop(0))
            settle()
            assert callable(job)
        return real(item, status, **cols)

    monkeypatch.setattr(rt, "_set", set_status)
    rt.cancel(run_id)
    assert seen == [False] and rt._cancel[run_id].is_set()
    assert rt.records.run(run_id)["status"] == "cancelled"


class Started(Exception):
    """The run got past its status change."""


@pytest.mark.parametrize("policy, action, status", [
    pytest.param({"mode": "auto", "spendCap": {"tokens": 10}}, "approve", "completed", id="cap-approved-without-a-number"),
    pytest.param({"mode": "auto", "spendCap": {"tokens": 10}}, "abort", "cancelled", id="cap-aborted"),
    pytest.param({"mode": "every"}, "abort", "cancelled", id="review-aborted"),
])
def test_a_short_answer_continues_or_ends_the_run(rt, policy, action, status):
    run_id = rt.start("demo.standard", {}, policy=policy)["run_id"]
    wait_for(lambda: pending(rt, run_id))
    rt.resume(run_id, {"action": action}, "in_app")
    finish(rt, run_id, status)
    if action == "approve":
        assert rt.detail(run_id)["policy"]["spendCap"]["tokens"] > 10


@pytest.mark.parametrize("node", ["plan", "submit", "deliver"])
def test_rollback_reruns_from_node_on(rt, counter, node):
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    before = fx.node_counts(counter)
    old_children = {c["run_id"] for c in rt.records.children(run_id)}
    rt.rollback(run_id, node_id=node)
    wait_for(lambda: rt.records.run(run_id)["status"] == "completed" and fx.node_counts(counter) != before)
    wait_for(lambda: rt.records.run(run_id)["status"] == "completed")
    after = fx.node_counts(counter)
    index = fx.MAIN_NODES.index(node)
    for name in fx.MAIN_NODES:
        expected = before[name] + (1 if fx.MAIN_NODES.index(name) >= index else 0)
        assert after[name] == expected, name
    children_again = index <= fx.MAIN_NODES.index("spawn")
    for name in fx.CHILD_NODES:
        assert after[name] == before[name] * (2 if children_again else 1), name
    now = {c["run_id"] for c in rt.records.children(run_id)}
    assert (len(now - old_children) == 2) == children_again
    assert all(c.endswith(".2") for c in now - old_children)
    # A step that is done again asks again; what an earlier step got stays.
    assert len(fx.provider_tasks()) == (2 if index <= fx.MAIN_NODES.index("submit") else 1)
    assert rt.detail(run_id)["digest"] is not None
    assert [n["status"] for n in rt.detail(run_id)["nodes"] if n["id"] in fx.MAIN_NODES and not n["id"] in
            ("spawn", "submit")] == ["done"] * 5
    assert len(rt.detail(run_id)["children"]) == 2


def test_a_run_that_is_at_work_does_not_go_back(rt):
    entered, release = threading.Event(), threading.Event()
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    fx.hooks["collect"] = lambda r: (entered.set(), release.wait(20))
    rt.rollback(run_id, node_id="collect")
    assert entered.wait(20)
    with pytest.raises(Problem) as busy:
        rt.rollback(run_id, node_id="plan")
    assert busy.value.status == 409
    release.set()
    finish(rt, run_id)


def test_rollback_claims_parent_before_cancelling_last_child(rt, counter):
    run_id = rt.start("demo.standard", {"login": True}, policy={"mode": "key"})["run_id"]
    wait_for(lambda: {c["status"] for c in rt.records.children(run_id)} == {"completed", "waiting_human"})
    first = pending(rt, run_id)[0]
    rt.rollback(run_id, node_id="plan")
    wait_for(lambda: len(rt.records.children(run_id)) == 4 and pending(rt, run_id))
    second, = pending(rt, run_id)
    assert first["runId"] != second["runId"]
    assert fx.node_counts(counter)["plan"] == 2 and "assemble" not in fx.node_counts(counter)
    rt.resume(second["runId"], {"action": "approve", "interruptId": second["interruptId"]}, "in_app")
    wait_for(lambda: any(i["nodeId"] == "deliver" for i in pending(rt, run_id)))
    assert fx.node_counts(counter)["assemble"] == 1


def test_manual_restart_reports_interrupted_child_and_only_recovers_that_child(rt):
    started = threading.Event()

    def hold_b(run_id):
        if run_id.endswith(":b"):
            from core_daemon.workflow import gates
            started.set()
            gates.context().cancel.wait(15)
            gates.context().check_cancelled()

    fx.hooks["draw"] = hold_b
    run_id = rt.start("demo.standard", {}, policy={"mode": "key"})["run_id"]
    assert started.wait(10)
    wait_for(lambda: any(c["status"] == "completed" for c in rt.records.children(run_id)))
    rt.close()
    fx.hooks.clear()
    other = WorkflowRuntime(rt.store)
    try:
        other.startup()
        detail = other.detail(run_id)
        assert detail["status"] == "interrupted" and detail["recoverable"]
        assert {c["status"] for c in detail["children"]} == {"interrupted", "completed"}
        other.recover(run_id)
        wait_for(lambda: any(i["nodeId"] == "deliver" for i in pending(other, run_id)))
        assert all(c["status"] == "completed" for c in other.records.children(run_id))
    finally:
        other.close()


def test_one_worker_finishes_a_run_with_children_and_close_ends_every_thread(tmp_path, monkeypatch, counter):
    monkeypatch.setenv("WF_COUNTER", str(counter))
    monkeypatch.setenv("WF_PROVIDER", str(tmp_path / "p.log"))
    fx.register_demo()
    before = set(threading.enumerate())
    runtime = WorkflowRuntime(Store(tmp_path / "store"), workers=1)
    try:
        finish(runtime, runtime.start("demo.standard", {})["run_id"], timeout=60)
    finally:
        runtime.close()
        registry.unregister("demo.standard")
    leftovers = [t for t in threading.enumerate() if t not in before and t.is_alive()]
    assert not [t for t in leftovers if not t.daemon or t.name.startswith("workflow-")]


def test_closing_waits_for_a_run_that_is_saving(tmp_path):
    """A step can outlast `close`. A connection that is closed under a running statement takes the whole process with it."""
    store = Store(tmp_path / "store")
    saver = checkpointer.open_saver(store)
    closing = threading.Thread(target=checkpointer.close_saver, args=(store,))
    with saver.cursor() as saving:
        closing.start()
        closing.join(0.3)
        assert closing.is_alive()
        saving.execute("INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel) VALUES ('run', 'c', 't', 0, 'x')")
    closing.join(10)
    assert not closing.is_alive()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        saver.delete_thread("run")
    with checkpointer.open_saver(store).cursor() as reading:
        assert reading.execute("SELECT thread_id FROM writes").fetchall() == [("run",)]
    checkpointer.close_saver(store)


def test_a_run_taken_up_while_the_app_closes_goes_on_at_the_next_start(rt, counter, monkeypatch):
    """`close` tells the runs it finds to stop. One that it missed went on until its database was closed, and had failed then."""
    read, taken, told = rt.records.run, threading.Event(), threading.Event()

    def slowly(run_id):
        run = read(run_id)
        if threading.current_thread().name.startswith("workflow-"):
            taken.set()
            assert told.wait(10)
        return run

    monkeypatch.setattr(rt.records, "run", slowly)
    run_id = rt.start("demo.standard", {}, policy={"mode": "auto"})["run_id"]
    assert taken.wait(10)
    closing = threading.Thread(target=rt.close)
    closing.start()
    wait_for(lambda: rt._queue._closed)  # by now it has told every run to stop
    told.set()
    closing.join(20)
    assert not closing.is_alive() and read(run_id)["status"] == "queued" and fx.node_counts(counter) == {}
    other = WorkflowRuntime(rt.store)
    try:
        other.startup()
        finish(other, run_id)
        assert fx.node_counts(counter) == NORMAL
    finally:
        other.close()


def test_events_are_stored_before_published_and_replayable(rt):
    import asyncio

    async def scenario():
        run = rt.start("demo.standard", {}, policy={"mode": "every"})
        with rt.subscribe(run["run_id"]) as queue:
            seen = []
            while True:
                event = await asyncio.wait_for(queue.get(), 20)
                seen.append(event)
                if event["kind"] == "interrupt":
                    break
        stored = {e["seq"] for e in rt.events(run["run_id"], 0, 1000)}
        assert all(e["seq"] in stored for e in seen)
        assert set(seen[0]) == {"seq", "runId", "rootRunId", "nodeId", "kind", "payload", "ts"}

    asyncio.run(scenario())


def test_work_of_several_trees_takes_turns_on_the_workers(tmp_path):
    """A model split into many parts must not keep a second model waiting until all its parts are done."""
    runtime = WorkflowRuntime(Store(tmp_path / "store"), workers=1)
    try:
        held, order = threading.Event(), []
        runtime._submit(held.wait, "big")
        wait_for(runtime._queue.empty, 5)
        for name in ("big-1", "big-2", "big-3"):
            runtime._submit(lambda n=name: order.append(n), "big")
        runtime._submit(lambda: order.append("small-1"), "small")
        held.set()
        wait_for(lambda: len(order) == 4, 5)
        assert order == ["big-1", "small-1", "big-2", "big-3"]
    finally:
        runtime.close()


def test_reading_a_run_again_does_not_reread_unchanged_histories(rt, monkeypatch):
    """The run page asks for the detail every few seconds: a part whose history did not move is not read again."""
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    # The status row is written before the final event. Compare snapshots at the same cursor.
    wait_for(lambda: ("finished", (run_id, "done")) in rt.bus.calls)
    first = rt.detail(run_id)
    reads = []
    lineage = rt._lineage
    monkeypatch.setattr(rt, "_lineage", lambda graph, cfg: reads.append(cfg) or lineage(graph, cfg))
    assert rt.detail(run_id) == first
    assert reads == []


def test_a_step_shows_what_it_produced_for_the_run_and_every_part(rt):
    run_id = rt.start("demo.standard", {}, policy={"mode": "auto"})["run_id"]
    finish(rt, run_id)
    out = rt.node_outputs(run_id, ["collect", "draw", "nothing"])
    collect = out["collect"]
    assert collect["label"] == "Collect" and len(collect["items"]) == 1
    assert collect["items"][0]["runId"] == run_id and collect["items"][0]["values"]["result"] == "done"
    draws = out["draw"]["items"]
    assert sorted(i["title"] for i in draws) == ["part a", "part b"]
    assert all(i["values"]["trail"] == ["draw"] for i in draws)
    assert out["nothing"]["items"] == []


def test_a_failed_optional_child_does_not_fail_the_parent_and_is_not_repeated_by_a_retry(rt, counter):
    def fail_b(run_id):
        if run_id.endswith(":b"):
            raise RuntimeError("optional revision broke")

    def fail_parent(run_id):
        raise RuntimeError("later stage broke")

    fx.hooks["fin"] = fail_b
    fx.hooks["assemble"] = fail_parent
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id, "failed")
    before = fx.node_counts(counter)
    assert before["draw"] == 2
    fx.hooks.clear()
    rt.recover(run_id)
    finish(rt, run_id)
    assert fx.node_counts(counter)["fin"] == before["fin"]
    detail = rt.detail(run_id)
    parts = {key: status for key, status, _ in json.loads(detail["digest"]["summary"])["parts"]}
    assert parts == {"a": "completed", "b": "failed"}
    assert [("optional revision broke" in (c["error"] or "")) for c in detail["children"] if c["status"] == "failed"] == [True]


def test_large_repeated_evidence_round_trips_and_legacy_values_still_load():
    serde = WorkflowSerializer()
    payload = {"channel_values": {"parts": [{"finish": "磨砂的锻造铜", "score": 7.8}] * 6000}}
    legacy = JsonPlusSerializer().dumps_typed(payload)
    packed = serde.dumps_typed(payload)
    assert len(packed[1]) < len(legacy[1]) // 10
    assert serde.loads_typed(legacy) == serde.loads_typed(packed) == payload
    for value in (b"x" * 80000, {"score": 2}, None, {"image": os.urandom(90000)}):
        assert serde.dumps_typed(value) == JsonPlusSerializer().dumps_typed(value)
    for broken in (packed[1][:-1], packed[1] + b"unexpected"):
        with pytest.raises(Problem, match="读不出来"):
            serde.loads_typed((packed[0], broken))
    serde._limit = 120
    with pytest.raises(Problem, match="读不出来"):
        serde.loads_typed((packed[0], zlib.compress(b"z" * 121)))


def test_a_small_machine_runs_fewer_steps_at_once():
    assert [workers_for(gb) for gb in (4, 8, 16, 64, None)] == [2, 3, 6, 6, 4]
    assert (total_memory_gb() or 1) > 0.5


def test_how_many_steps_work_at_once_follows_the_settings_from_the_next_step_on(tmp_path, monkeypatch):
    monkeypatch.setattr("core_daemon.workflow.runtime.total_memory_gb", lambda: 64.0)
    runtime, held = WorkflowRuntime(Store(tmp_path / "store")), threading.Event()
    lock, at_work, most = threading.Lock(), 0, 0

    def step():
        nonlocal at_work, most
        with lock:
            at_work, most = at_work + 1, max(most, at_work + 1)
        held.wait(20)
        with lock:
            at_work -= 1

    def round_of(count):
        nonlocal most
        held.clear()
        most = 0
        for number in range(count):
            runtime._submit(step, f"run {number}")
        wait_for(lambda: at_work == runtime.workers())
        time.sleep(0.3)  # one too many would have started by now
        held.set()
        wait_for(lambda: at_work == 0 and runtime._queue.empty())
        return most

    try:
        with changed(tmp_path, together__agents=2):
            assert round_of(5) == 2
        with changed(tmp_path, together__agents=4):
            assert round_of(7) == 4
        with changed(tmp_path, together__agents=1):
            assert round_of(3) == 1
    finally:
        held.set()
        runtime.close()
