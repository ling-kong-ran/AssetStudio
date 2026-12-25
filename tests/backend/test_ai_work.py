"""For whom the package works: a step of a run, or something that belongs to no run."""
import threading
import time
from pathlib import Path

import pytest
from ai_engines import in_a_step, runs, store  # noqa: F401

from core_daemon import projects
from core_daemon.ai.work import Outside, here
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates

# What the package uses of a `ctx`.
USED = ("store", "run_id", "root_run_id", "node_id", "project_id", "program", "records", "cancel", "check_cancelled", "log", "tool", "new_dir",
        "kept", "mark", "marked", "spend", "spent")


def test_a_step_and_work_outside_a_run_have_what_the_package_uses(store, runs):  # noqa: F811
    in_a_step(runs, lambda: [getattr(gates.context(), name) for name in USED])
    outside = Outside(store)
    assert all(hasattr(outside, name) for name in USED)
    assert outside.run_id is outside.root_run_id is outside.node_id is None


@pytest.mark.parametrize("named, program", [({}, None), ({"cli": None}, None), ({"cli": "auto"}, None), ({"cli": "codex"}, "codex")])
def test_the_program_of_a_run_is_the_one_it_was_started_with(store, runs, named, program):  # noqa: F811
    assert in_a_step(runs, lambda: gates.context().program, **named) == program
    assert Outside(store, program=named.get("cli")).program == program


def test_a_child_run_keeps_the_program_of_the_run_that_started_it(runs):  # noqa: F811
    found = []
    run = runs.start(lambda part: found.append(gates.context().program), parts=2, cli="codex")
    until = time.monotonic() + 30
    while runs.status(run) not in ("completed", "failed") and time.monotonic() < until:
        time.sleep(0.05)
    assert runs.status(run) == "completed" and found == ["codex", "codex"]


def test_work_outside_a_run_is_given_up_when_nobody_wants_it_any_more(store):  # noqa: F811
    gone = threading.Event()
    ctx = Outside(store, stopped=gone.is_set)
    ctx.check_cancelled()
    began = time.monotonic()
    assert not ctx.cancel.wait(0.2) and time.monotonic() - began >= 0.2
    threading.Timer(0.2, gone.set).start()
    assert ctx.cancel.wait(30) and time.monotonic() - began < 10
    with pytest.raises(Problem) as stopped:
        ctx.check_cancelled()
    assert (stopped.value.status, stopped.value.code) == (409, "TURN_CANCELLED")


def test_what_happens_outside_a_run_is_told_to_whoever_wants_to_know(store):  # noqa: F811
    told = []
    ctx = Outside(store, say=told.append)
    ctx.log("half done", part="lid")
    ctx.tool("assets", "assets (list)", True)
    assert told == [{"kind": "log", "text": "half done", "part": "lid"}, {"kind": "tool", "tool": "assets", "text": "assets (list)", "ok": True}]
    Outside(store).log("nobody listens")


def test_outside_a_run_nothing_is_kept_or_counted(store):  # noqa: F811
    ctx, made = Outside(store), []
    for _ in range(2):
        assert ctx.kept("picture", lambda: made.append(1) or len(made)) == len(made)
    ctx.mark("asked")
    ctx.spend("tokens", 5)
    assert len(made) == 2 and not ctx.marked("asked") and ctx.spent() == {}


def test_an_old_name_works_for_the_step_that_calls_it(store, runs, tmp_path):  # noqa: F811
    assert in_a_step(runs, lambda: here(store) is gates.context() and here(None) is gates.context())
    assert in_a_step(runs, lambda: here(Store(tmp_path / "elsewhere")).run_id) is None, "the run belongs to another library"
    assert here(store).run_id is None and here(store).store is store


def test_a_folder_outside_a_run_is_one_that_is_cleared_away(store):  # noqa: F811
    first, second = Outside(store).new_dir(), Outside(store).new_dir()
    assert first != second and first.is_dir() and first.parent == Path(store.root) / "agent_scratch"


def test_the_project_is_the_one_of_the_request(store):  # noqa: F811
    other = projects.create_project(store, name="Other")["id"]
    with projects.use_project(other):
        assert Outside(store).project_id == other
