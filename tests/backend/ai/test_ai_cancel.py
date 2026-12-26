"""Stopping one thing ends the programs and requests that belong to it, at once and with all they have started, and nothing else.
And whoever does not answer holds up nobody but the one who asked.

A program of the stand-ins stays until it is told to go on or is ended from outside; that it has ended is seen from its connection,
not from a clock.
"""
from __future__ import annotations

import http.client
import json
import socket
import threading

import pytest
import uvicorn
from fastapi.testclient import TestClient

import ai_engines as engines
from ai_engines import runs, store  # noqa: F401
from ai_stand_ins import BRIEF_S, PROGRAMS, WAIT_S, Work, draws, good, needs_programs, only_this_computer, place, png, programs  # noqa: F401
from core_daemon import live_turns, turn_work
from core_daemon.ai.programs import resolve_mcp_connection
from core_daemon.api import create_app
from core_daemon.store import read_token
from core_daemon.workflow import procs, registry
from core_daemon.workflow.records import Records
from scene_fixtures import shown
from workflow_fixture import wait_for

pytestmark = needs_programs
GOES_ON_S = 5.0  # what is not ended by then goes on: every wait of the app looks at least once a second


def ended(calls):
    """The program itself first, then what it has started."""
    assert calls
    for call in sorted(calls, key=lambda call: call.kind != "stay"):
        assert call.gone.wait(WAIT_S if call.kind == "stay" else GOES_ON_S), f"goes on although nobody wants it any more: {call!r}"


def untouched(calls):
    assert calls and not any(call.gone.wait(BRIEF_S / len(calls)) for call in calls)


@pytest.fixture
def ready(store, place, programs):
    """Every program starts one of its own, stays, and gives a usable result once it may go on. The channels answer at once."""
    found = programs(*PROGRAMS)
    engines.programs_allowed(store, "claude", custom=found["custom"])
    engines.channel(store, "own", place.at("own"), protocol="anthropic")
    engines.channel(store, "painter", place.at("painter", "/v1"), protocol="openai_image", capability="image")

    def answer(call):
        if call.kind != "program":
            return None
        rest = draws(call) or [
            ["leave", ["output.glb", ""]], ["leave", ["build.py", ""]], ["say", '{"parts": []}']]
        return [["child", 0], ["stay", 0], *rest]

    place.answer = answer
    return found


def at_work(place, count):
    """The programs that stay, and those they have started, as {words of the task: calls}."""
    wait_for(lambda: len(place.of("child")) == len(place.of("stay")) == count, WAIT_S)
    found = {}
    for call in place.of("program"):
        words = next(words for words in ("the first", "the second") if words in call)
        same = [other for other in place.of("child", "stay") if other.cwd == call.cwd]
        found.setdefault(words, []).extend(same)
    return found


OF_A_RUN = {
    "a session that builds a model": lambda text: engines.model_session(text, cli="claude"),
    "a 3D question": lambda text: engines.model_question(text, cli="codex"),
    "a picture of a program": lambda text: engines.picture_of_a_program(text, cli="codex"),
}
CHILD = "only the program itself is ended, and what it has started goes on"


@pytest.mark.parametrize("what", OF_A_RUN)
def test_cancelling_a_run_ends_what_works_for_it(runs, ready, place, what):
    first, second = (runs.start(lambda _part, text=text: OF_A_RUN[what](text)) for text in ("the first", "the second"))
    calls = at_work(place, 2)
    runs.runtime.cancel(first)
    assert next(call for call in calls["the first"] if call.kind == "stay").gone.wait(WAIT_S)
    untouched(calls["the second"])
    place.go_on.set()
    wait_for(lambda: runs.status(second) in ("completed", "failed"), WAIT_S)
    assert runs.status(second) == "completed", runs.error(second)
    assert runs.status(first) == "cancelled" and runs.results[first] == [] and len(place.of("program")) == 2
    ended(calls["the first"])


def test_cancelling_a_run_ends_the_program_that_draws_for_it(runs, store, ready, place):
    """Without an image channel that is the program the run was started with, whichever the person has chosen since."""
    engines.no_channel(store, "painter")
    first, second = (runs.start(lambda _part, text=text: engines.picture_of_a_run(text, "picture"), cli=cli)
                     for text, cli in (("the first", "gemini"), ("the second", "codex")))
    calls = at_work(place, 2)
    assert {call.name for call in place.of("program")} == {"gemini", "codex"}
    runs.runtime.cancel(first)
    ended(calls["the first"])
    untouched(calls["the second"])
    place.go_on.set()
    wait_for(lambda: runs.status(second) == "completed", WAIT_S)
    assert runs.status(first) == "cancelled" and runs.results[first] == [] and len(place.of("program")) == 2


def test_cancelling_a_run_ends_all_its_parts(runs, ready, place):
    first = runs.start(lambda _part: OF_A_RUN["a 3D question"]("the first"), parts=3)
    second = runs.start(lambda _part: OF_A_RUN["a session that builds a model"]("the second"))
    calls = at_work(place, 4)
    runs.runtime.cancel(first)
    ended(calls["the first"])
    assert len(calls["the first"]) == 6
    untouched(calls["the second"])
    place.go_on.set()
    wait_for(lambda: runs.status(second) == "completed", WAIT_S)


def test_cancelling_the_run_of_a_workshop(runs, ready, place):
    registry.load_builtin()
    first, second = (runs.runtime.start("motion.tools", {"prompt": text, "cli": "claude"})["run_id"] for text in ("the first", "the second"))
    calls = at_work(place, 2)
    runs.runtime.cancel(first)
    ended(calls["the first"])
    untouched(calls["the second"])
    assert runs.status(first) == "cancelled" and runs.status(second) == "running"
    place.go_on.set()
    wait_for(lambda: runs.status(second) != "running", WAIT_S)
    assert len(place.of("program")) == 2 and runs.status(first) == "cancelled"


@pytest.mark.parametrize("pause", ["while it works", "before it is tried again"])
def test_a_cancelled_session_is_not_started_again(runs, ready, place, pause):
    """A program whose service has hiccuped is started again after a while (test_ai_failures.py); not once its run is cancelled."""
    if pause == "before it is tried again":
        place.answer = lambda _: [["complain", "503 Service Unavailable"], ["exit", 1]]
    over = threading.Event()

    def work(_part):
        try:
            OF_A_RUN["a 3D question"]("the first")
        finally:
            over.set()

    run = runs.start(work)
    wait_for(lambda: place.of("stay") if pause == "while it works" else place.of("program") and place.of("program")[0].answered, WAIT_S)
    assert not over.wait(BRIEF_S)
    runs.runtime.cancel(run)
    assert over.wait(WAIT_S)
    assert runs.status(run) == "cancelled" and len(place.of("program")) == 1


OF_A_CONVERSATION = {
    "a session in a workshop": lambda store, text, stop, tmp_path: engines.workshop_session(store, text, cli="claude", cancel=stop),
    "the assistant with a program": lambda store, text, stop, tmp_path: engines.assistant_session(store, text, cli="codex", talk=text, cancel=stop),
}


@pytest.mark.parametrize("what", OF_A_CONVERSATION)
def test_stopping_a_turn(store, ready, place, tmp_path, what):
    stops = engines.stop_event(), engines.stop_event()
    turns = Work(*(lambda text=text, stop=stop: OF_A_CONVERSATION[what](store, text, stop, tmp_path)
                   for text, stop in zip(("the first", "the second"), stops)))
    calls = at_work(place, 2)
    stops[0].set()
    ended(calls["the first"])
    assert getattr(turns.result(0), "code", None) == "TURN_CANCELLED"
    untouched(calls["the second"])
    place.go_on.set()
    assert "parts" in good([turns.result(1)])[0]


def test_stopping_a_part_of_an_older_3d_task(store, ready, place, tmp_path):
    stops = engines.stop_event(), engines.stop_event()

    def part(text, stop):
        folder = tmp_path / text
        folder.mkdir()
        return engines.part_of_old_job(store, text, folder, ready["claude"], cli="claude", cancel=stop)

    parts = Work(*(lambda text=text, stop=stop: part(text, stop) for text, stop in zip(("the first", "the second"), stops)))
    calls = at_work(place, 2)
    stops[0].set()
    assert good([parts.result(0)])
    untouched(calls["the second"])
    place.go_on.set()
    assert good([parts.result(1)])[0][0] is None
    ended(calls["the first"])


def test_stopping_an_older_3d_task(store, ready, place, tmp_path):
    (tmp_path / "given.png").write_bytes(png())
    task = Work(lambda: engines.old_job(store, "a crate", tmp_path / "given.png", cli="claude"))
    wait_for(lambda: len(place.of("child", "stay")) == 2, WAIT_S)
    engines.stop_old_jobs(store)
    assert good(task.results())[0]["stage"] == "cancelled"
    ended(place.of("child", "stay"))


# ------------------------------------------------------------------------------------------------ requests to a provider


def test_cancelling_a_run_that_waits_for_a_picture(runs, ready, place):
    held = place.hold()
    first, second = (runs.start(lambda _part, text=text: engines.picture_of_a_run(text, "picture"))
                     for text in ("the first", "the second"))
    held.wait(2)
    runs.runtime.cancel(first)
    untouched([call for call in held.calls if "the second" in call])
    try:
        ended([call for call in held.calls if "the first" in call])
    finally:
        held.release()
        wait_for(lambda: runs.status(second) == "completed", WAIT_S)
        assert runs.status(first) == "cancelled"


def test_cancelling_the_design_of_an_effect(runs, ready, place):
    registry.load_builtin()
    held = place.hold()
    first, second = (runs.runtime.start("vfx.standard", {"prompt": text})["run_id"] for text in ("effect number one", "effect number two"))
    held.wait(2)  # the words of a run: the guidance in every call speaks of a first and a second, too
    runs.runtime.cancel(first)
    untouched([call for call in held.calls if "effect number two" in call])
    assert runs.status(first) == "cancelled" and runs.status(second) == "running"
    try:
        ended([call for call in held.calls if "effect number one" in call])
    finally:
        runs.runtime.cancel(second)
        held.release()


def test_stopping_the_assistant_with_a_channel(store, ready, place):
    held, stop = place.hold(), engines.stop_event()
    talk = Work(lambda: engines.conversation(store, "the first", cancel=stop))
    held.wait(1)
    stop.set()
    try:
        ended(held.calls)
    finally:
        held.release()
        assert getattr(talk.result(), "code", None) == "TURN_CANCELLED"


@pytest.mark.parametrize("painter", ["the channel", "a program"])
def test_a_picture_ends_with_the_session_that_ordered_it(store, ready, place, painter):
    if painter == "a program":
        engines.no_channel(store, "painter")
    held = place.hold()
    turn = live_turns.create("a turn", store=store, scope="vfx", cli="codex")[0]["id"]
    order = Work(lambda: engines.ordered_picture(store, turn, "the first"))
    (asked,) = held.wait(1)
    assert asked.name == ("painter" if painter == "the channel" else "codex"), "the program of the turn, not the chosen one"
    live_turns.cancel(turn)
    try:
        ended(held.calls)
    finally:
        held.release()
        assert getattr(order.result(), "code", None) == "TURN_CANCELLED"


@pytest.mark.parametrize("who", ["the channel", "Claude"])
def test_what_a_tool_asks_ends_with_the_session_that_called_it(store, ready, place, who):
    """A job that a session has started goes on once the session itself is done, but not when the person stopped it."""
    if who == "Claude":
        engines.no_channel(store, "own")
    place.text, held = '{"parts": []}', place.hold()
    turns = {text: live_turns.create(text, store=store, scope="vfx", cli="codex")[0]["id"] for text in ("the first", "the second")}

    def asked(text):
        with turn_work.use(turns[text]):
            return engines.question(store, text)

    asking = Work(*(lambda text=text: asked(text) for text in turns))
    held.wait(2)
    live_turns.finish(turns["the second"], status="completed")
    live_turns.cancel(turns["the first"])
    try:
        ended([call for call in held.calls if "the first" in call])
        untouched([call for call in held.calls if "the second" in call])
    finally:
        held.release()
        place.go_on.set()
    assert getattr(asking.result(0), "code", None) == "TURN_CANCELLED" and good([asking.result(1)]) == [{"parts": []}]


# ------------------------------------------------------------------------------------------------ the app closes


OUTSIDE_OF_RUNS = {
    "a session in a workshop": lambda store, tmp_path: engines.workshop_session(store, "the first", cli="claude"),
    "a question to a program": lambda store, tmp_path: engines.program_question(store, "the first", cli="codex"),
    "a picture of a program": lambda store, tmp_path: engines.ordered_picture(
        store, live_turns.create("a turn", store=store, scope="vfx", cli="codex")[0]["id"], "the first"),
}


@pytest.fixture
def busy(store, ready, place, tmp_path):
    """Starts work outside of runs, whose program then stays."""
    engines.no_channel(store, "painter")
    engines.programs_allowed(store, "codex")

    def start(what):
        work = Work(lambda: OUTSIDE_OF_RUNS[what](store, tmp_path))
        wait_for(lambda: len(place.of("child", "stay")) == 2, WAIT_S)
        return work

    return start


@pytest.mark.parametrize("what", OUTSIDE_OF_RUNS)
def test_closing_the_app_ends_what_belongs_to_no_run(store, busy, place, what):
    with TestClient(create_app(store, read_token(store.root)), base_url="http://127.0.0.1:4178"):
        work = busy(what)
        untouched(place.of("child", "stay"))
    ended(place.of("child", "stay"))
    assert getattr(work.result(), "code", None) == "APP_CLOSED" and "服务重启" in str(work.result())
    assert len(place.of("program")) == 1 and Records(store).procs() == []


@pytest.mark.parametrize("what", OUTSIDE_OF_RUNS)
def test_a_program_that_outlived_the_app_is_ended_at_the_next_start(store, busy, place, what, monkeypatch):
    """When the app was ended from outside."""
    work = busy(what)
    monkeypatch.setattr(procs, "_live", {})  # the app that starts next knows of none
    procs.kill_leftovers(Records(store))
    ended(place.of("child", "stay"))
    assert isinstance(work.result(), engines.Problem)


# ------------------------------------------------------------------------------------------------ nobody waits any more


@pytest.fixture
def listening(store, ready):
    """The daemon behind real connections: `post(path, body)` sends a request and gives its connection, which can be hung up."""
    server = uvicorn.Server(uvicorn.Config(create_app(store, read_token(store.root)), log_level="warning"))
    open_ones = []
    with socket.socket() as heard:
        heard.bind(("127.0.0.1", 0))
        served = threading.Thread(target=server.run, kwargs={"sockets": [heard]}, daemon=True)
        served.start()
        wait_for(lambda: server.started, WAIT_S)

        def post(path, body):
            open_ones.append(http.client.HTTPConnection("127.0.0.1", heard.getsockname()[1], timeout=WAIT_S))
            open_ones[-1].request("POST", path, json.dumps(body), {
                "Content-Type": "application/json", "Authorization": f"Bearer {read_token(store.root)}"})
            return open_ones[-1]

        yield post
        for connection in open_ones:
            connection.close()
        server.should_exit = True
        served.join(WAIT_S)
        assert not served.is_alive()


WAITED_FOR = {
    "how many faces a model needs": ("/production/agent-model/estimate-budget", lambda text: {"prompt": text}),
    "an edit of a frame": ("/production/scene/ai-frame-edit", lambda text: {
        "frames": 30, "fps": 30, "at": 0, "instruction": text, "actors": [], "items": [], "audioClips": [], "pictures": shown(0)}),
}


@pytest.mark.parametrize("who", ["the channel", "a program"])
@pytest.mark.parametrize("what", WAITED_FOR)
def test_a_closed_connection_ends_what_it_waited_for(store, listening, place, what, who):
    if who == "a program":
        engines.no_channel(store, "own")
    path, body = WAITED_FOR[what]
    held = place.hold()
    leaves, stays = (listening(path, body(text)) for text in ("the first", "the second"))
    held.wait(2)
    leaves.close()
    try:
        ended([call for call in held.calls if "the first" in call])
        untouched([call for call in held.calls if "the second" in call])
    finally:
        held.release()
        place.go_on.set()
    assert b"TURN_CANCELLED" not in stays.getresponse().read(), "whether the answer could be used or not"


# ------------------------------------------------------------------------------------------------ whoever does not answer


@pytest.fixture
def daemon(store, place, programs):
    """The daemon with two of everything that can be asked: one `slow`, which does not answer while it is held, and one `quick`."""
    programs("claude", "codex")
    engines.programs_allowed(store, "codex")
    for name in ("slow", "quick"):
        engines.channel(store, name, place.at(name), protocol="anthropic")
        engines.channel(store, f"{name}-pictures", place.at(f"{name}-pictures", "/v1"), protocol="openai_image", capability="image")
    place.answer = lambda call: '{"triangles": 9000}' if call.kind == "program" else None
    with TestClient(create_app(store, read_token(store.root)), base_url="http://127.0.0.1:4178",
                    headers={"Authorization": f"Bearer {read_token(store.root)}"}) as client:
        yield client


def ordered_over_mcp(store, client, text):
    """The tool with which an agent of a workshop has a picture made."""
    turn = live_turns.create("a turn", store=store, scope="vfx", cli="claude")[0]["id"]
    url, token = resolve_mcp_connection(store, scope="vfx", turn_id=turn)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json, text/event-stream"}

    def say(method, ident, **params):
        return client.post(url, headers=headers, json={"jsonrpc": "2.0", "method": method, "params": params, **({"id": ident} if ident else {})})

    opened = say("initialize", 1, protocolVersion="2025-03-26", capabilities={}, clientInfo={"name": "a stand-in", "version": "1"})
    headers["Mcp-Session-Id"] = opened.headers["mcp-session-id"]
    say("notifications/initialized", None)
    said = say("tools/call", 2, name="studio_media", arguments={"kind": "image", "prompt": text}).text
    return json.loads(next((line[6:] for line in said.splitlines() if line.startswith("data: ")), said))["result"]["content"][0]["text"]


def talked(store, client, who, i):
    """A message to the assistant, whose answer comes in its turn."""
    turn = client.post("/production/ai/agent/turn", json={"message": f"{who} {i}"}).json()["turn"]["id"]
    wait_for(lambda: live_turns.get(turn, store=store)["status"] != "running", WAIT_S)
    return live_turns.get(turn, store=store)["reply"]


ASKED = {
    "a dialogue channel": (8, talked),
    "the models of a provider": (8, lambda store, client, who, i: client.post(
        "/production/ai/keys/models", json={"providerId": who, "baseUrl": None}).json()["models"]),
    "a program": (4, lambda store, client, who, i: engines.program_question(store, f"{who} {i}", cli="claude" if who == "slow" else "codex")),
    # Two orders may have to wait for each other today (test_ai_side_by_side.py), so only one is sure to arrive.
    "a picture an agent orders": (1, lambda store, client, who, i: ordered_over_mcp(store, client, f"{who} {i}")),
}


@pytest.mark.parametrize("what", ASKED)
def test_whoever_does_not_answer_holds_up_neither_the_others_nor_the_daemon(store, daemon, place, what):
    count, ask = ASKED[what]
    if what == "a picture an agent orders":
        engines.no_channel(store, "quick-pictures")
    held = place.hold(lambda call: "slow" in call or "slow" in call.name)
    waiting = Work(*(lambda i=i: ask(store, daemon, "slow", i) for i in range(count)))
    try:
        held.wait(count)
        good(Work(*(lambda path=path: daemon.get(path).raise_for_status()
                    for path in ("/health", "/production/ai/keys", "/workflow/runs", "/production/agent-cli/turns"))).results())
        others = [other for name, (_, other) in ASKED.items() if name != "a picture an agent orders"]
        assert all(good(Work(*(lambda other=other: other(store, daemon, "quick", 0) for other in others)).results()))
        assert len(held.open) == count and not any(waiting.over(i) for i in range(count))
    finally:
        held.release()
    assert all(good(waiting.results()))
