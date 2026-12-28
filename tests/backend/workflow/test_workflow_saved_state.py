"""What a run saves is plain data, so that every version of the app reads it the same, and progress that cannot be read is said to be that."""
from __future__ import annotations

import dataclasses
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command, Interrupt, Send

import workflow_fixture as fx
from test_workflow_gates import mini  # noqa: F401  (fixture)
from workflow_fixture import counter, finish, rt  # noqa: F401  (fixtures)
from core_daemon.store import Problem, Store
from core_daemon.workflow.checkpointer import WorkflowSerializer
from core_daemon.workflow.runtime import WorkflowRuntime


@dataclasses.dataclass
class Plan:
    name: str


NAME = f"{Plan.__module__}.Plan"


@pytest.mark.parametrize("value", [
    {"text": "铜", "n": [1, 2.5, None, True], "deep": {"rows": [{"id": "a"}]}, "raw": b"x"},
    [Interrupt(value={"title": "q"}, id="i")], Send("step", {"n": 1}), Command(resume={"i": {"action": "approve"}}, goto=[]),
])
def test_plain_data_and_what_langgraph_adds_comes_back_as_it_was(value):
    serde = WorkflowSerializer()
    assert serde.loads_typed(serde.dumps_typed(value)) == value


def test_an_object_is_neither_saved_nor_read_as_something_else(subtests):
    for value, name in [
        (Plan("x"), NAME), ({"rows": [{"deep": Plan("x")}]}, NAME), ([Interrupt(value=Plan("x"), id="i")], NAME),
        ({"file": Path("a")}, "Path"), ({"picture": np.zeros(3)}, "numpy.ndarray"), ({"names": {"a"}}, "builtins.set"),
    ]:
        with subtests.test(value=value):
            serde = WorkflowSerializer()
            with pytest.raises(TypeError, match=name):
                serde.dumps_typed(value)
            with pytest.raises(Problem, match=name) as unread:  # saved before that was refused
                serde.loads_typed(JsonPlusSerializer().dumps_typed(value))
            assert unread.value.code == "WORKFLOW_STATE_UNREADABLE"


def test_measured_numbers_are_saved_as_the_plain_numbers_they_are(rt, mini):  # noqa: F811
    measured = {"passed": np.bool_(True), "views": {"front": np.float64(98.25)}, "counts": [np.int64(3), (np.float32(0.5), "x")]}
    mini.define(mini.step("first", fn=lambda state: {"note": measured}, next="second"), mini.step("second"))
    run_id = mini.start()
    assert mini.settled(run_id) == "completed"
    saved = rt._graph(rt.records.run(run_id)).get_state(rt._config(run_id)).values["note"]
    assert repr(saved) == "{'passed': True, 'views': {'front': 98.25}, 'counts': [3, [0.5, 'x']]}"


def test_a_step_that_returns_an_object_fails_there_and_goes_on_once_it_returns_data(rt, mini):  # noqa: F811
    made = [Plan("x"), "x"]
    mini.define(mini.step("first", next="second"), mini.step("second", fn=lambda state: {"note": made.pop(0)}, next="third"), mini.step("third"))
    run_id = mini.start()
    assert mini.settled(run_id) == "failed"
    run = rt.records.run(run_id)
    assert NAME in run["error"] and run["current_node"] == "second" and mini.ran == ["first"]
    rt.recover(run_id)
    assert mini.settled(run_id) == "completed" and mini.ran == ["first", "third"]


def test_progress_that_cannot_be_read_stops_only_its_own_run_which_can_start_again(tmp_path, rt, subtests):
    damages = ("checkpoint = substr(checkpoint, 1, length(checkpoint) / 2)", "type = 'of-a-later-version'", "type = 'assetstudio-msgpack-z1'")
    *broken, other = (rt.start(fx.WORKFLOW, {}, policy={"mode": "key"})["run_id"] for _ in range(4))
    for run_id in (*broken, other):
        finish(rt, run_id, "waiting_human")
    rt.close()
    with closing(sqlite3.connect(rt.records.path)) as db, db:
        for lost, damage in zip(broken, damages, strict=True):
            done = db.execute(f"UPDATE checkpoints SET {damage} WHERE thread_id = ? AND checkpoint_id = "
                              "(SELECT max(checkpoint_id) FROM checkpoints WHERE thread_id = ?)", (lost, lost))
            assert done.rowcount == 1
    again = WorkflowRuntime(Store(tmp_path / "store"), bus=fx.RecordingBus())
    try:
        again.startup()
        for lost, damage in zip(broken, damages, strict=True):
            with subtests.test(damage=damage):
                assert "从头重建" in finish(again, lost, "failed")["error"]
                shown = again.detail(lost)  # where a person starts it again
                assert (shown["status"], shown["history"], shown["doubts"]) == ("failed", [], [])
                for on in (lambda: again.recover(lost), lambda: again.rollback(lost, node_id="plan")):
                    with pytest.raises(Problem) as refused:
                        on()
                    assert (refused.value.status, refused.value.code) == (409, "WORKFLOW_STATE_UNREADABLE")
        asked = again.records.pending_interrupts(other)[0]["interrupt_id"]
        again.resume(other, {"action": "approve", "interruptId": asked}, "app")
        finish(again, other)
        new = again.start_again(lost)["run_id"]
        finish(again, new, "waiting_human")
        again.delete(lost)
        assert again.records.run(lost) is None
    finally:
        again.close()


def test_a_run_with_an_old_step_that_cannot_be_read_shows_the_later_ones_and_says_so(rt):
    run_id = rt.start(fx.WORKFLOW, {}, policy={"mode": "auto"})["run_id"]
    finish(rt, run_id)
    whole = rt.detail(run_id)
    cut = whole["history"][2]["checkpointId"]
    with rt.saver.cursor() as db:
        db.execute("UPDATE checkpoints SET type = 'of-a-later-version' WHERE thread_id = ? AND checkpoint_id = ?", (run_id, cut))
    # An in-place rewrite has the same checkpoint id and length of history. The warm cache must notice it.
    shown = rt.detail(run_id)
    assert shown["status"] == "completed" and shown["digest"] == whole["digest"]
    assert shown["history"] == whole["history"][3:]
    assert not whole["doubts"] and ["读不出来" in doubt["what"] for doubt in shown["doubts"]] == [True]
    with pytest.raises(Problem) as refused:
        rt.rollback(run_id, node_id="plan")
    assert refused.value.code == "WORKFLOW_STATE_UNREADABLE" and rt.records.run(run_id)["status"] == "completed"


def test_progress_reuses_only_position_data_and_reloads_the_selected_outputs(rt, monkeypatch):
    from core_daemon.workflow import positions

    run_id = rt.start(fx.WORKFLOW, {}, policy={"mode": "auto"})["run_id"]
    finish(rt, run_id)
    original = rt.detail(run_id)
    assert original["history"] and original["children"]
    old_id = original["history"][-1]["checkpointId"]
    rt._flows.clear()
    observed = []
    read = positions.snapshot

    def reopening(graph, cfg, ident):
        observed.append(ident)
        return read(graph, cfg, ident)

    monkeypatch.setattr(positions, "snapshot", reopening)
    resumed = rt.detail(run_id)
    assert resumed["history"] == original["history"] and not observed
    assert all(not hasattr(point, "values") for _, flow in rt._flows.values() for point in flow[0])
    outputs = rt.node_outputs(run_id, ["assemble"])
    assert outputs["assemble"]["items"] and observed
    with rt.saver.cursor() as db:
        db.execute("UPDATE checkpoints SET checkpoint=checkpoint WHERE thread_id=? AND checkpoint_id=?", (run_id, old_id))
    observed.clear()
    assert rt.detail(run_id)["history"] == original["history"]
    assert observed == [old_id]

    rt.rollback(run_id, node_id="assemble")
    finish(rt, run_id)
    latest = rt.detail(run_id)
    assert latest["history"][-1]["checkpointId"] != old_id
    assert [n["nodeId"] for n in latest["history"]] == [n["nodeId"] for n in original["history"]]
    rt.delete(run_id)
    with rt.saver.cursor() as db:
        for table in ("workflow_positions", "workflow_position_versions"):
            assert not db.execute(f"SELECT * FROM {table} WHERE thread_id=?", (run_id,)).fetchall()


def test_bad_navigation_data_is_rebuilt_from_the_saved_step(rt):
    run_id = rt.start(fx.WORKFLOW, {}, policy={"mode": "auto"})["run_id"]
    finish(rt, run_id)
    whole = rt.detail(run_id)
    cut = whole["history"][2]["checkpointId"]
    with rt.saver.cursor() as db:
        db.execute("UPDATE workflow_positions SET waits='{}',following='[' WHERE thread_id=? AND checkpoint_id=?", (run_id, cut))
    rt._flows.clear()
    shown = rt.detail(run_id)
    assert whole["history"] == shown["history"] and not shown["doubts"]
    with rt.saver.cursor() as db:
        following = db.execute("SELECT following FROM workflow_positions WHERE thread_id=? AND checkpoint_id=?",
                               (run_id, cut)).fetchone()[0]
    assert json.loads(following) == [whole["history"][2]["nodeId"]]


def test_missing_ancestor_keeps_readable_steps_but_refuses_rollback(rt):
    run_id = rt.start(fx.WORKFLOW, {}, policy={"mode": "auto"})["run_id"]
    finish(rt, run_id)
    whole = rt.detail(run_id)
    lost = whole["history"][1]["checkpointId"]
    with rt.saver.cursor() as db:
        db.execute("DELETE FROM checkpoints WHERE thread_id=? AND checkpoint_id=?", (run_id, lost))
    shown = rt.detail(run_id)
    assert shown["history"] == whole["history"][2:]
    assert [lost in row["what"] for row in shown["doubts"]] == [True]
    with pytest.raises(Problem) as refused:
        rt.rollback(run_id, node_id="assemble")
    assert refused.value.code == "WORKFLOW_STATE_UNREADABLE"


def test_navigation_invalidated_during_read_cannot_be_saved_for_the_new_revision(rt, monkeypatch):
    from core_daemon.workflow import positions

    run_id = rt.start(fx.WORKFLOW, {}, policy={"mode": "auto"})["run_id"]
    finish(rt, run_id)
    whole = rt.detail(run_id)
    cut = whole["history"][1]["checkpointId"]
    with rt.saver.cursor() as db:
        db.execute("UPDATE checkpoints SET type=type WHERE thread_id=? AND checkpoint_id=?", (run_id, cut))
    real = positions.snapshot

    def overwrite(graph, cfg, ident):
        point = real(graph, cfg, ident)
        if ident == cut:
            with rt.saver.cursor() as db:
                db.execute("UPDATE checkpoints SET type='bad-version' WHERE thread_id=? AND checkpoint_id=?", (run_id, cut))
        return point

    monkeypatch.setattr(positions, "snapshot", overwrite)
    rt.detail(run_id)
    shown = rt.detail(run_id)
    assert shown["history"] == whole["history"][2:] and shown["doubts"]
    with rt.saver.cursor() as db:
        assert not db.execute("SELECT * FROM workflow_positions WHERE thread_id=? AND checkpoint_id=?", (run_id, cut)).fetchall()


def test_latest_children_selects_live_branches_before_loading_their_outputs(rt):
    run_id = rt.start(fx.WORKFLOW, {}, policy={"mode": "auto"})["run_id"]
    finish(rt, run_id)
    first = rt.records.latest_children(run_id)
    assert len(first) == 2
    rt.rollback(run_id, node_id="plan")
    finish(rt, run_id)
    rows = rt.records.children(run_id)
    assert len(rows) == 4
    current = rt.records.latest_children(run_id)
    assert [row["child_key"] for row in current] == [row["child_key"] for row in first]
    assert all(row["parent_interrupt_id"] for row in current)
    assert {row["run_id"] for row in current}.isdisjoint({row["run_id"] for row in first})
    with closing(rt.records.connect()) as db, db:
        db.execute("UPDATE workflow_runs SET parent_interrupt_id=NULL WHERE run_id=?", (current[0]["run_id"],))
        db.execute("UPDATE workflow_runs SET parent_interrupt_id='restored' WHERE run_id=?", (first[0]["run_id"],))
    assert [row["run_id"] for row in rt.records.latest_children(run_id)] == [first[0]["run_id"], current[1]["run_id"]]
