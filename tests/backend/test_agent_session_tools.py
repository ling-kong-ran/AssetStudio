"""What a tool does for an agent session belongs to the run of that session: it ends when the run is stopped."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import threading

import pytest

from core_daemon import live_turns, run_program
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Store
from core_daemon.workflow import procs
from core_daemon.workflow.records import Records

from workflow_fixture import wait_for

SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]
READS = {"action": "workspace_command", "command": {"type": "item.update", "id": "a", "patch": {}}}


class Session:
    """An agent session of a run, and the calls it makes at our server."""

    def __init__(self, store: Store, folder):
        folder.mkdir()
        self.store, self.folder, self.stop = store, folder, threading.Event()
        self.server, self.records = create_compact_mcp(store), Records(store)
        self.turn = live_turns.create("x", store=store, scope="vfx", cli="claude", label="Agent")[0]["id"]

    @contextlib.contextmanager
    def going_on(self):
        with procs.bind(self.records, "a run", lambda: "make", stop=self.stop), procs.session(self.folder, self.stop):
            yield

    def call(self, tool: str, **args):
        token = MCP_CLIENT_INFO.set({"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "all", "appRun": True,
                                     "workDir": str(self.folder.resolve()), "turnId": self.turn})
        try:
            said = asyncio.run(self.server.call_tool(tool, args))
        finally:
            MCP_CLIENT_INFO.reset(token)
        return json.loads((said[0] if isinstance(said, tuple) else said)[0].text)

    def calling(self, *given, **args) -> tuple[threading.Thread, list]:
        answers: list = []
        thread = threading.Thread(target=lambda: answers.append(self.call(*given, **args)))
        thread.start()
        return thread, answers


@pytest.fixture
def session(tmp_path) -> Session:
    return Session(Store(tmp_path / "library"), tmp_path / "work")


def test_a_stop_ends_the_program_of_a_tool_and_what_comes_after_it(session, monkeypatch) -> None:
    went_on = []

    def measures(*_given, **_how):
        run_program.run(SLEEPER, cwd=session.folder, timeout=100)
        went_on.append(True)

    monkeypatch.setattr("core_daemon.mcp_compact.scenes.list_scenes", measures)
    with session.going_on():
        thread, answers = session.calling("scene", action="list_saved")
        program = wait_for(lambda: session.records.procs())[0]
        assert (program["run_id"], program["node_id"]) == ("a run", "make")
        session.stop.set()
        thread.join(2)
        assert not thread.is_alive() and not procs.same_process(program["pid"], program["started"])
        assert answers[0]["error"]["details"]["code"] == "TURN_CANCELLED" and not went_on
        assert not session.call("studio_info", action="status")["ok"], "a call that comes after the stop"


def test_a_session_that_is_over_gets_nothing_done_any_more(session) -> None:
    with session.going_on():
        assert session.call("studio_info", action="overview")["ok"]
    assert session.call("studio_info", action="overview")["error"]["details"]["code"] == "TURN_CANCELLED"
    with session.going_on():  # it goes on in the same folder
        assert session.call("studio_info", action="overview")["ok"]


def test_a_command_nobody_took_is_taken_back(session) -> None:
    with session.going_on():
        thread, answers = session.calling("studio_info", **READS, wait_seconds=30)
        wait_for(lambda: live_turns.turn_work.of(session.store, session.turn, "command"))
        session.stop.set()
        thread.join(2)
    assert answers and not answers[0]["ok"] and session.store.claim("window") is None


@pytest.mark.parametrize("status, left", [("failed", 0), ("cancelled", 0), ("completed", 1)])
def test_what_a_session_that_broke_off_left_for_the_window_is_taken_back(session, status, left) -> None:
    with session.going_on():
        assert session.call("studio_info", **READS, wait_seconds=0)["data"]["job"]["status"] == "queued"
    live_turns.finish(session.turn, status=status)
    assert (session.store.claim("window") is not None) == bool(left)


def test_an_agent_that_works_for_no_run_is_stopped_by_nobody(session, tmp_path, monkeypatch) -> None:
    stops = []
    monkeypatch.setattr("core_daemon.mcp_compact.scenes.list_scenes", lambda *_given, **_how: stops.append(procs.stop_event()) or [])
    session.stop.set()
    with session.going_on():
        session.folder = tmp_path / "a conversation of the person"
        thread, answers = session.calling("scene", action="list_saved")
        thread.join(20)
        assert answers[0]["ok"] and stops == [None]
