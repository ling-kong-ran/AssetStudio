"""What a run saves is plain data, so that every version of the app reads it the same, and progress that cannot be read is said to be that."""
from __future__ import annotations

import dataclasses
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
    rt._flows.clear()  # as after a start of the app
    shown = rt.detail(run_id)
    assert shown["status"] == "completed" and shown["digest"] == whole["digest"]
    assert shown["history"] == whole["history"][3:]
    assert not whole["doubts"] and ["读不出来" in doubt["what"] for doubt in shown["doubts"]] == [True]
    with pytest.raises(Problem) as refused:
        rt.rollback(run_id, node_id="plan")
    assert refused.value.code == "WORKFLOW_STATE_UNREADABLE" and rt.records.run(run_id)["status"] == "completed"
