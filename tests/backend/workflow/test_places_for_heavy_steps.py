"""Steps that only wait for an answer do not hold up, or get held up by, the ones that need the memory of the computer."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import TypedDict

import pytest

from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401
from core_daemon.store import Store
from core_daemon.workflow import registry
from core_daemon.workflow import runtime as module
from core_daemon.workflow.types import Cancelled, GraphSpec, NodeSpec, StageSpec, WorkflowDefinition


class State(TypedDict, total=False):
    use: str


@pytest.fixture
def small(tmp_path, monkeypatch):
    """A computer whose memory is enough for two heavy steps, and for six steps in all."""
    monkeypatch.setattr(module, "total_memory_gb", lambda: 6.0)
    runtime = module.WorkflowRuntime(Store(tmp_path / "store"))
    monkeypatch.setattr(runtime, "_root", lambda run_id: run_id.split("/")[0])
    yield runtime
    runtime.close()


def _ctx(runtime, run_id, check=lambda: None):
    ctx = SimpleNamespace(runtime=runtime, run_id=run_id, log=lambda text: None, check_cancelled=check, has_room=False)
    ctx.room = lambda needed: module.RunCtx.room(ctx, needed)
    return ctx


def _start(runtime, run_id, waits, began, held, ended=None):
    stop = threading.Event()

    def check():
        if stop.is_set():
            raise Cancelled()

    ctx = _ctx(runtime, run_id, check)

    def task():
        try:
            ctx.room(not waits)
            began.append(run_id)
            held.wait(20)
        finally:
            ctx.room(False)
            if ended is not None:
                ended.append(run_id)

    runtime._submit(task, runtime._root(run_id))
    return stop


def test_the_memory_decides_how_many_steps_are_heavy_and_how_many_there_are_in_all():
    assert [module.workers_for(gb) for gb in (4, 6, 16, None)] == [2, 2, 6, 4]
    assert [module.seats_for(gb) for gb in (4, 6, 16, None)] == [4, 6, 6, 4]


def test_heavy_steps_in_line_leave_their_workers_to_the_steps_that_only_wait(small):
    began, heavy, light = [], threading.Event(), threading.Event()
    for n in range(5):
        _start(small, f"heavy/{n}", False, began, heavy)
    wait_for(lambda: len(began) == 2 and small._resting == 3)
    for n in range(4):
        _start(small, f"light/{n}", True, began, light)
    wait_for(lambda: len(began) == 6)
    assert sum(name.startswith("heavy") for name in began) == 2
    assert small._queue.snapshot()["active"] == 6
    heavy.set()
    wait_for(lambda: len(began) == 9)
    light.set()
    wait_for(lambda: small._queue.snapshot()["active"] == small._rooms.snapshot()["active"] == small._resting == 0)


def test_runs_take_turns_and_a_stopped_one_leaves_the_line(small):
    began, ended, holds = [], [], {}

    def start(name):
        holds[name] = threading.Event()
        return _start(small, name, False, began, holds[name], ended)

    for name in ("one/1", "one/2"):
        start(name)
    wait_for(lambda: len(began) == 2)
    stops = {}
    for count, name in enumerate(("one/3", "one/4", "two/1"), 1):
        stops[name] = start(name)
        wait_for(lambda: small._rooms.snapshot()["pending"] == count)
    stops["one/3"].set()
    wait_for(lambda: ended == ["one/3"])
    holds["one/1"].set()
    wait_for(lambda: len(began) == 3)
    holds["one/2"].set()
    wait_for(lambda: len(began) == 4)
    assert set(began[2:]) == {"one/4", "two/1"} and "one/3" not in began
    for event in holds.values():
        event.set()
    wait_for(lambda: small._rooms.snapshot()["active"] == small._queue.snapshot()["active"] == 0)


def test_steps_in_a_row_keep_their_place_until_one_only_waits(small):
    ctx = _ctx(small, "a")
    for needed, active in ((True, 1), (True, 1), (False, 0), (False, 0), (True, 1), (False, 0)):
        ctx.room(needed)
        assert small._rooms.snapshot()["active"] == active


@pytest.mark.parametrize("fails", [False, True])
def test_a_run_gives_its_place_back_at_its_end(rt, fails):  # noqa: F811
    seen = []

    def work(state):
        seen.append(rt._rooms.snapshot()["active"])
        if fails:
            raise ValueError("no")
        return {}

    registry.register(WorkflowDefinition(
        id="places.standard", domain="test", label="Places", stages=[StageSpec("s", "S")],
        graphs={"main": GraphSpec("main", State, "first", nodes=(
            NodeSpec("first", "First", "s", fn=work, next="second"),
            NodeSpec("second", "Second", "s", fn=work, waits=True)))}))
    try:
        run = rt.start("places.standard", {})
        finish(rt, run["run_id"], "failed" if fails else "completed")
        wait_for(lambda: rt._rooms.snapshot()["active"] == 0)
        assert seen == ([1] if fails else [1, 0])
    finally:
        registry.unregister("places.standard")
