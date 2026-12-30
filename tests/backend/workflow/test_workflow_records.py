from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest

from core_daemon.workflow.records import Records


@pytest.fixture
def rec(tmp_path) -> Records:
    return Records(SimpleNamespace(root=tmp_path))


def add_run(rec: Records, run_id: str, workflow: str = "model_3d.standard", **cols) -> dict:
    return rec.create_run(run_id=run_id, workflow_id=workflow, workflow_version=1, domain=workflow.split(".")[0], **cols)


def ids(rows: list[dict]) -> list[str]:
    return [row["run_id"] for row in rows]


@pytest.mark.parametrize("act", [
    pytest.param(lambda rec, n: rec.set_status("r1", "running", expect=("queued",), current_node=f"worker {n}"), id="set_status"),
    pytest.param(lambda rec, n: rec.resolve_interrupt("q", {"action": "approve", "actor": n}, f"channel {n}"), id="resolve_interrupt"),
    pytest.param(lambda rec, n: rec.add_dispatch("q", "webhook", "interrupt") is not None, id="add_dispatch"),
    pytest.param(lambda rec, n: rec.once_begin("r1", "paid call") == "new", id="once_begin"),
])
def test_of_16_threads_doing_the_same_exactly_one_succeeds(rec, act):
    add_run(rec, "r1", status="queued")
    rec.add_interrupt({"interruptId": "q", "runId": "r1", "nodeId": "highpoly", "kind": "viewport_review"}, "hash")
    together = threading.Barrier(16)

    def attempt(n: int) -> bool:
        together.wait()
        return act(rec, n)

    with ThreadPoolExecutor(16) as pool:
        won = list(pool.map(attempt, range(16)))
    assert won.count(True) == 1 and won.count(False) == 15
    # What is stored comes from the one that succeeded.
    winner, run, question = won.index(True), rec.run("r1"), rec.interrupt("q")
    assert run["current_node"] in (None, "", f"worker {winner}")
    if question["status"] == "resolved":
        assert question["decision"]["actor"] == winner and question["resolved_channel"] == f"channel {winner}"


def test_a_new_file_is_set_up_by_one_at_a_time(tmp_path, monkeypatch):
    """SQLite refuses one of two that switch it to WAL at once ("database is locked"), however long it is ready to wait."""
    at_once, connect = threading.Barrier(2, timeout=1), Records.connect
    met = []

    class Seen:
        def __init__(self, db):
            self.db = db

        def execute(self, text, *more):
            if text == "PRAGMA journal_mode=WAL":
                try:
                    met.append(at_once.wait())
                except threading.BrokenBarrierError:
                    pass
            return self.db.execute(text, *more)

        def __getattr__(self, name):
            return getattr(self.db, name)

    monkeypatch.setattr(Records, "connect", lambda self: Seen(connect(self)))
    with ThreadPoolExecutor(2) as pool:
        opened = [pool.submit(Records, SimpleNamespace(root=tmp_path)) for _ in range(2)]
        assert all(one.result() for one in opened) and met == []


def test_runs_crud_json_decoding_filters_and_hierarchy(rec):
    given = {"policy": {"mode": "key", "stops": {}, "maxRework": 2, "spendCap": {"tokens": 50.0}},
             "input": {"prompt": "ice fortress", "views": [1, 2]}}
    made = add_run(rec, "r1", project_id="prj_a", title="Fortress", **given, created_at=1000.0, updated_at=1000.0)
    assert made["root_run_id"] == "r1" and made["output"] is None
    assert {k: made[k] for k in given} == given and not {"policy_json", "input_json", "output_json"} & made.keys()
    add_run(rec, "r2", "vfx.standard", project_id="prj_b", created_at=1010.0, updated_at=1010.0)
    for n, key in enumerate(("citadel", "wall")):
        child = add_run(rec, f"r1:build:{key}", project_id="prj_a", graph="build", parent_run_id="r1", parent_interrupt_id="wait",
                        child_key=key, created_at=1020.0 + n, updated_at=1020.0 + n)
        assert child["root_run_id"] == "r1"

    # Runs are listed newest first, without the children.
    assert ids(rec.runs()) == ["r2", "r1"] and len(rec.runs(parents_only=False)) == 4
    assert ids(rec.runs(project="prj_a")) == ["r1"]
    assert ids(rec.runs(domain="vfx")) == ids(rec.runs(limit=1)) == ["r2"]
    assert ids(rec.children("r1")) == ["r1:build:citadel", "r1:build:wall"] and rec.children("r2") == []

    # One child for each question of the parent and key.
    assert rec.child("wait", "citadel")["run_id"] == "r1:build:citadel" and rec.child("wait", "missing") is None
    with pytest.raises(sqlite3.IntegrityError):
        add_run(rec, "r1:build:wall.2", parent_run_id="r1", parent_interrupt_id="wait", child_key="wall")
    add_run(rec, "r1:build:wall.2", parent_run_id="r1", parent_interrupt_id="wait 2", child_key="wall")
    assert rec.child("wait 2", "wall")["run_id"] == "r1:build:wall.2"

    changes = {"current_node": "blueprint", "output": {"assetId": "glb-123"}, "final_asset_id": "glb-123"}
    updated = rec.update_run("r1", **changes)
    assert {k: updated[k] for k in changes} == changes and updated["updated_at"] > 1000.0
    assert rec.run("missing") is None and rec.update_run("missing", title="Nope") is None


@pytest.mark.parametrize("bad", [{"nonexistent": 1}, {"policy_json": "{}"}, {"status='hacked' WHERE 1=1 --": "boom"}],
                         ids=["unknown", "stored-name", "injected-sql"])
def test_unknown_columns_raise_value_error(rec, bad):
    add_run(rec, "r1", status="queued")
    for write in (lambda: add_run(rec, "r_bad", **bad), lambda: rec.update_run("r1", **bad),
                  lambda: rec.set_status("r1", "running", expect=("queued",), **bad)):
        with pytest.raises(ValueError):
            write()
    assert rec.run("r1")["status"] == "queued" and rec.run("r_bad") is None


def test_set_status_changes_only_an_expected_status_and_keeps_the_finish_time_of_a_final_one(rec):
    add_run(rec, "r1", status="queued")
    for expect in (("waiting_human",), ()):
        assert rec.set_status("r1", "running", expect=expect) is False and rec.run("r1")["status"] == "queued"
    assert rec.set_status("missing", "running") is False
    assert rec.set_status("r1", "running", expect=("queued", "interrupted"), current_node="intake") is True
    row = rec.run("r1")
    assert (row["status"], row["current_node"], row["finished_at"]) == ("running", "intake", None)
    assert rec.set_status("r1", "failed", expect=("running",), output={"ok": False}) is True
    assert rec.run("r1")["output"] == {"ok": False} and rec.run("r1")["finished_at"] is not None
    rec.set_status("r1", "running")
    assert rec.run("r1")["finished_at"] is None


def test_interrupts_idempotency_no_reopen_cancel_seen_and_tree_scope(rec):
    add_run(rec, "root1")
    add_run(rec, "root1:build:a", parent_run_id="root1")
    add_run(rec, "root2")
    asked = {"interruptId": "one", "runId": "root1", "nodeId": "blueprint", "kind": "gallery_review", "title": "Review sheets",
             "createdAt": 2000.0}
    others = [{**asked, "interruptId": "child", "runId": "root1:build:a", "createdAt": 2005.0},
              {**asked, "interruptId": "other", "runId": "root2", "createdAt": 2010.0}]

    def pending(*root):
        return [row["interrupt_id"] for row in rec.pending_interrupts(*root)]

    assert rec.add_interrupt(asked, "hash 1") is True
    assert rec.add_interrupt({**asked, "title": "Tampered"}, "hash 2") is False
    row = rec.interrupt("one")
    assert row["payload"]["title"] == "Review sheets" and row["action_token_hash"] == "hash 1"
    assert (row["status"], row["decision"], row["seen_at"]) == ("pending", None, None)
    assert not {"payload_json", "decision_json"} & row.keys()

    assert rec.mark_seen("one") is True and rec.mark_seen("missing") is False
    seen = rec.interrupt("one")["seen_at"]
    time.sleep(0.01)
    assert rec.mark_seen("one") is True and rec.interrupt("one")["seen_at"] == seen is not None

    assert all(rec.add_interrupt(other, "hash") for other in others)
    assert (pending(), pending("root1"), pending("root2")) == (["one", "child", "other"], ["one", "child"], ["other"])

    # An answered question takes no second answer, and asking it again does not reopen it.
    assert rec.resolve_interrupt("one", {"action": "approve", "note": "good"}, "in_app") is True
    assert rec.decisions_for("root1", "blueprint") == [{"action": "approve", "note": "good"}]
    assert rec.decisions_for("root1:build:a", "blueprint") == []
    assert rec.decisions_for("root1", "build") == []
    assert rec.resolve_interrupt("one", {"action": "abort"}, "webhook") is False
    assert rec.add_interrupt(asked, "hash 3") is False
    row = rec.interrupt("one")
    assert (row["status"], row["decision"]) == ("resolved", {"action": "approve", "note": "good"})
    assert row["resolved_channel"] == "in_app" and row["resolved_at"] is not None and row["action_token_hash"] == "hash 1"

    assert rec.cancel_interrupts("root1:build:a") == 1
    assert [rec.interrupt(i)["status"] for i in ("one", "child", "other")] == ["resolved", "cancelled", "pending"]
    assert pending("root1") == []


def test_events_ordered_by_seq_with_after_and_limit(rec):
    e1 = rec.add_event("r1", "r1", "intake", "node_start", {"attempt": 1})
    e2 = rec.add_event("r1:build:a", "r1", "shape", "log", {"text": "building"})
    rec.add_event("r2", "r2", "intake", "node_start", {"other": True})
    e3 = rec.add_event("r1", "r1", None, "run_status", {"status": "completed"})
    assert e1["seq"] < e2["seq"] < e3["seq"] and e1["payload"] == {"attempt": 1} and "payload_json" not in e1
    assert rec.events("r1") == [e1, e2, e3]
    assert rec.events("r1", after=e1["seq"]) == [e2, e3]
    assert rec.events("r1", after=0, limit=2) == [e1, e2]
    # Unlinked event history still contributes time, with no assumed graph.
    assert rec.timing_events("r1") == (e3["seq"], [{**e1, "workflow_id": None, "graph": None}])
    assert rec.timing_events("absent") == (0, [])


def test_a_channel_is_told_of_an_event_once_and_the_outcome_is_kept(rec):
    first = rec.add_dispatch("q", "webhook", "interrupt")
    assert first and rec.add_dispatch("q", "webhook", "interrupt") is None
    desktop, resolved = rec.add_dispatch("q", "desktop_os", "interrupt"), rec.add_dispatch("q", "webhook", "resolved")
    assert desktop and resolved and len({first, desktop, resolved}) == 3
    assert rec.finish_dispatch(first, "sent", external_id="ext_99", error=None) is True
    assert rec.finish_dispatch(desktop, "failed", error="timeout") is True
    assert rec.finish_dispatch("missing", "sent") is False
    with closing(rec.connect()) as db:
        stored = {row["dispatch_id"]: (row["status"], row["external_msg_id"], row["error"])
                  for row in db.execute("SELECT * FROM channel_dispatches")}
    assert stored[first] == ("sent", "ext_99", None)
    assert stored[desktop][0] == "failed" and stored[desktop][2] == "timeout"


def test_once_keeps_its_value_and_starts_over_only_when_cleared_before_it_was_done(rec):
    assert rec.once_get("r1", "submit") is None and rec.once_begin("r1", "submit") == "new"
    assert rec.once_get("r1", "submit") == {"state": "started", "value": None} and rec.once_begin("r1", "submit") == "started"
    rec.once_clear("r1", "submit")
    assert rec.once_begin("r1", "submit") == "new"
    rec.once_done("r1", "submit", {"taskId": "tripo_42"})
    rec.once_clear("r1", "submit")
    assert rec.once_begin("r1", "submit") == "done"
    assert rec.once_get("r1", "submit") == {"state": "done", "value": {"taskId": "tripo_42"}}
    # Each run has its own keys, and an empty value is a value.
    for key, value in (("submit", 0), ("flag", False)):
        assert rec.once_begin("r2", key) == "new"
        rec.once_done("r2", key, value)
        assert rec.once_get("r2", key) == {"state": "done", "value": value}


def test_spend_sums_whole_tree_by_root_run_id(rec):
    assert rec.spent("r1") == {}

    rec.add_spend("r1", "r1", "budget", "tokens", 1200)
    rec.add_spend("r1", "r1:build:a", "shape", "tripoCredits", 25.5)
    rec.add_spend("r1", "r1:build:b", "shape", "tripoCredits", 14.5)
    rec.add_spend("r1", "r1:build:b", "mat", "tokens", 800)
    rec.add_spend("r2", "r2", "budget", "tokens", 9999)

    assert rec.spent("r1") == {"tokens": 2000.0, "tripoCredits": 40.0}
    assert rec.spent("r2") == {"tokens": 9999.0}


def test_a_run_forgets_what_it_noted_and_kept_since_a_moment_and_no_other_run_does(rec, monkeypatch):
    clock = iter(range(1, 100))
    monkeypatch.setattr("core_daemon.workflow.records.time.time", lambda: float(next(clock)))
    for root, run, name in (("r1", "r1", "early"), ("r1", "r1", "late"), ("r1", "r1:build:a", "part"), ("r2", "r2", "other")):
        rec.add_doubt(root, run, {"componentId": name, "nodeId": "iface", "what": "gap", "tried": 1})
        rec.once_done(run, name, name)
        if name == "early":
            since = float(next(clock))
    rec.once_begin("r1", "for good", lasting=True)
    rec.forget("r1", since)
    assert [d["componentId"] for d in rec.doubts("r1")] == ["early", "part"] and len(rec.doubts("r2")) == 1
    assert [bool(rec.once_get(run, name)) for run, name in (
        ("r1", "early"), ("r1", "late"), ("r1:build:a", "part"), ("r2", "other"), ("r1", "for good"))] == [True, False, True, True, True]


def test_procs_settings_and_edits_are_read_back_by_another_instance(rec, tmp_path):
    add_run(rec, "r1", title="Mech")
    rec.add_proc(12345, 987654.25, "r1", "shape", "blender")
    rec.put_setting("policy_defaults", {"mode": "key"})
    rec.put_setting("explicit_none", None)
    rec.put_edits("r1", [{"id": "e1", "tool": "part", "enabled": True}])

    again = Records(SimpleNamespace(root=tmp_path))
    assert again.run("r1")["title"] == "Mech"
    assert again.procs() == [{"pid": 12345, "started": 987654.25, "run_id": "r1", "node_id": "shape", "name": "blender"}]
    assert again.remove_proc(12345, 987654.25) is True and again.procs() == []
    assert again.get_setting("policy_defaults") == {"mode": "key"}
    assert again.get_setting("explicit_none", "fallback") is None and again.get_setting("missing", "fallback") == "fallback"
    assert again.edits("r1") == [{"id": "e1", "tool": "part", "enabled": True}] and again.edits("missing") == []


def test_delete_tree_leaves_other_runs_alone(rec):
    for root in ("a", "b"):
        add_run(rec, root)
        add_run(rec, root + ":c", parent_run_id=root, parent_interrupt_id="i" + root, child_key="c")
        rec.add_interrupt({"interruptId": "q" + root, "runId": root + ":c", "nodeId": "n", "kind": "form_confirm"}, None)
        rec.add_dispatch("q" + root, "webhook", "interrupt")
        rec.add_dispatch(root, "webhook", "done")
        rec.add_event(root, root, None, "log", {})
        rec.add_spend(root, root, None, "tokens", 5)
    assert sorted(rec.delete_tree("a")) == ["a", "a:c"]
    assert rec.run("a") is None and rec.children("a") == [] and rec.events("a") == []
    assert rec.interrupt("qa") is None and rec.spent("a") == {}
    assert rec.add_dispatch("a", "webhook", "done")
    assert rec.run("b:c") and rec.interrupt("qb") and rec.spent("b") == {"tokens": 5.0}
    assert rec.add_dispatch("b", "webhook", "done") is None


def test_failed_event_insert_does_not_expose_terminal_state(rec, monkeypatch):
    add_run(rec, "r", status="running")

    def fail(*_):
        assert rec.run("r")["status"] == "running"
        raise RuntimeError("no stream")

    with monkeypatch.context() as patch:
        patch.setattr(rec, "_insert_event", fail)
        with pytest.raises(RuntimeError, match="no stream"):
            rec.transition_event("r", "completed", expect=("running",))
    assert rec.run("r")["status"] == "running"
    assert not rec.events("r")
    assert not rec.transition_event("r", "completed", expect=("cancelled",))
    event = rec.transition_event("r", "failed", expect=("running",), error="message")
    assert event["payload"] == {"status": "failed", "error": "message"}
    assert rec.events("r")[-1]["seq"] == event["seq"]
