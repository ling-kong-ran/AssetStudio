"""Doing a step again that changed what the person has open: its first try is taken back, and never what the person did."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core_daemon import mcp_compact, ui_vector
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, open_work

from app_window import Window
from scene_fixtures import effect, scene
from test_workflow_workshops import agent, no_design_work  # noqa: F401  (fixtures)
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)


@pytest.fixture
def window(rt, monkeypatch):  # noqa: F811
    shown, submit = Window(scene(items=[effect("a")])), rt.store.submit

    def answered(ident, command):
        submit(ident, command)
        job = rt.store.claim("window")
        rt.store.ack(ident, "window", job["lease"], shown(command, ident))
        return rt.store.job(ident)

    monkeypatch.setattr(rt.store, "submit", answered)
    return shown


def _moves(place: str, x: int, *, undo: int = 0):
    """A session whose tools go back `undo` changes and put the effect at `x`."""
    def session(store, _kw):
        for _ in range(undo):
            asyncio.run(mcp_compact.run_command(store, {"type": "history.undo", "target": place}))
        asyncio.run(mcp_compact.run_command(store, {"type": "item.update", "id": "a", "patch": {"x": x}, "target": place}))
        return "好了"

    return session


def _x(window, place: str) -> int:
    return window.shown(place)["items"][0]["x"]


WHERE = pytest.mark.parametrize("workflow, place, data", [
    ("scene.standard", "scene", {"prompt": "x"}), ("vfx.standard", "vfx", {"prompt": "x", "context": {"itemId": "a"}}),
    ("scene.standard", "vfx", {"prompt": "x"})])  # the agent of a scene has the tools of the effects too


@WHERE
def test_a_step_done_again_begins_with_what_was_open_before_it(rt, agent, window, workflow, place, data) -> None:  # noqa: F811
    window.change(place, {"y": 5})
    before = window.shown(place)
    found = []
    agent.sessions = [_moves(place, 1), lambda store, kw: found.append(window.shown(place)) or _moves(place, 2)(store, kw)]
    run_id = rt.start(workflow, data)["run_id"]
    finish(rt, run_id)
    assert _x(window, place) == 1
    rt.rollback(run_id, node_id="make")
    finish(rt, run_id)
    assert found == [before] and _x(window, place) == 2 and len(window.made_outside()) == 1


@WHERE
def test_what_the_person_did_since_is_not_taken_back(rt, agent, window, workflow, place, data) -> None:  # noqa: F811
    agent.sessions = [_moves(place, 1), _moves(place, 2)]
    run_id = rt.start(workflow, data)["run_id"]
    finish(rt, run_id)
    window.change(place, {"y": 7})
    mine = window.shown(place)
    rt.rollback(run_id, node_id="make")
    assert "你又改过" in finish(rt, run_id, "failed")["error"]
    assert window.shown(place) == mine and len(agent.calls) == 1
    window.undo(place)
    rt.recover(run_id)
    finish(rt, run_id)
    assert _x(window, place) == 2 and window.shown(place)["items"][0]["y"] == 0 and len(window.made_outside()) == 1


def test_an_agent_that_took_back_something_older_does_not_leave_it_taken_back(rt, agent, window) -> None:  # noqa: F811
    window.change("vfx", {"y": 5})
    agent.sessions = [_moves("vfx", 1, undo=1), _moves("vfx", 2)]
    run_id = rt.start("vfx.standard", {"prompt": "x", "context": {"itemId": "a"}})["run_id"]
    finish(rt, run_id)
    assert window.shown("vfx")["items"][0]["y"] == 0
    rt.rollback(run_id, node_id="make")
    finish(rt, run_id)
    assert (window.shown("vfx")["items"][0]["y"], _x(window, "vfx")) == (5, 2)


def test_a_person_who_took_everything_back_already_is_not_disturbed(rt, agent, window) -> None:  # noqa: F811
    window.change("vfx", {"y": 5})
    agent.sessions = [_moves("vfx", 1), _moves("vfx", 2)]
    run_id = rt.start("vfx.standard", {"prompt": "x", "context": {"itemId": "a"}})["run_id"]
    finish(rt, run_id)
    window.undo("vfx")
    window.undo("vfx")
    rt.rollback(run_id, node_id="make")
    finish(rt, run_id)
    assert (window.shown("vfx")["items"][0]["y"], _x(window, "vfx")) == (0, 2)


def test_only_the_rounds_that_are_done_again_are_taken_back(rt, agent, window) -> None:  # noqa: F811
    """What the window made because of a change belongs to it, and what a person did between two rounds stays."""
    agent.sessions = [_moves("scene", 1), _moves("scene", 2), _moves("scene", 3)]
    run_id = rt.start("scene.standard", {"prompt": "x"}, policy={"mode": "every"})["run_id"]
    finish(rt, run_id, "waiting_human")
    window.change("scene", {"y": 7})
    rt.resume(run_id, {"action": "revise", "note": "再远一点"}, "app")
    wait_for(lambda: len(agent.calls) == 2)
    finish(rt, run_id, "waiting_human")
    window.change("scene", {"z": 9}, follows=True)
    rt.rollback(run_id, node_id="make")  # the last time it was done
    wait_for(lambda: len(agent.calls) == 3)
    finish(rt, run_id, "waiting_human")
    item = window.shown("scene")["items"][0]
    assert (item["x"], item["y"], item["z"]) == (3, 7, 0) and len(window.made_outside()) == 2


def test_a_session_that_goes_on_keeps_what_it_did(rt, agent, window) -> None:  # noqa: F811
    def breaks(store, kw):
        _moves("vfx", 1)(store, kw)
        raise Problem(502, "断线了")

    found = []
    agent.sessions = [breaks, lambda _store, _kw: found.append(_x(window, "vfx")) or "好了"]
    run_id = rt.start("vfx.standard", {"prompt": "x", "context": {"itemId": "a"}})["run_id"]
    finish(rt, run_id, "failed")
    rt.recover(run_id)
    finish(rt, run_id)
    assert found == [1]


def test_what_a_step_itself_changed_in_the_window_is_taken_back_too(rt, window, tmp_path) -> None:  # noqa: F811
    ctx = SimpleNamespace(store=rt.store, run_dir=tmp_path / "run", check_cancelled=lambda: None, log=lambda *_: None)
    window.change("vfx", {"y": 5})
    before = window.shown("vfx")
    for x in (1, 2):
        open_work.put_back(ctx, None)
        assert window.shown("vfx") == before
        open_work.change(ctx, {"type": "item.update", "target": "vfx", "id": "a", "patch": {"x": x}})
        assert _x(window, "vfx") == x
    window.change("vfx", {"y": 7})
    with pytest.raises(Problem) as refused:
        open_work.put_back(ctx, None)
    assert refused.value.code == "WORKSPACE_CHANGED" and window.shown("vfx")["items"][0]["y"] == 7
    # The app ended after it had noted what it is about to send, and before it sent it.
    open_work.begin(ctx, "never", "vfx", "never")
    window.undo("vfx")
    open_work.put_back(ctx, None)
    assert window.shown("vfx") == before


# ---------------------------------------------------------------- interface documents


@pytest.fixture
def step(tmp_path, monkeypatch):
    class Ctx:
        store, run_dir = Store(tmp_path / "library"), tmp_path / "run"

    monkeypatch.setattr(gates, "context", lambda: Ctx)
    return Ctx


def _named(name: str):
    return lambda now: {**now, "name": name}


def test_a_document_is_put_back_once_and_only_as_the_step_left_it(step) -> None:
    ident = ui_vector.create_project(step.store, name="A", width=320, height=200)["document"]["projectId"]

    def name() -> str:
        return ui_vector.load_document(step.store, ident)["name"]

    open_work.put_document_back(step)  # nothing was done yet
    open_work.change_document(step.store, ident, _named("B"))
    open_work.put_document_back(step)
    assert name() == "A"
    ui_vector.change_document(step.store, ident, _named("B"))  # by the person, who came to the same
    open_work.put_document_back(step)
    assert name() == "B"

    open_work.change_document(step.store, ident, _named("C"))
    ui_vector.change_document(step.store, ident, _named("mine"))
    with pytest.raises(Problem) as refused:
        open_work.put_document_back(step)
    assert refused.value.status == 409 and name() == "mine"
    ui_vector.undo_project(step.store, ident)
    open_work.put_document_back(step)
    assert name() == "B"

    open_work.change_document(step.store, ident, _named("D"))
    ui_vector.create_project(step.store, name="other", width=320, height=200)
    ui_vector.delete_project(step.store, ident)
    open_work.put_document_back(step)
    assert not list(step.run_dir.iterdir())


def test_a_change_that_was_never_stored_leaves_nothing_to_put_back(step, monkeypatch) -> None:
    ident = ui_vector.create_project(step.store, name="A", width=320, height=200)["document"]["projectId"]
    with monkeypatch.context() as patch:
        patch.setattr(ui_vector, "_write_json_atomic", lambda *_: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(OSError):
            open_work.change_document(step.store, ident, _named("B"))
    open_work.put_document_back(step)
    assert ui_vector.load_document(step.store, ident)["name"] == "A"
