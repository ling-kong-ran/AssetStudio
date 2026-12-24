"""Stopping one thing ends the programs and requests that belong to it, at once and with all they have started, and nothing else.
And whoever does not answer holds up nobody but the one who asked.

A program of the stand-ins stays until it is told to go on or is ended from outside; that it has ended is seen from its connection,
not from a clock. A test marked xfail describes what is wanted where something goes on today.
"""
from __future__ import annotations

import json
import threading

import pytest
from fastapi.testclient import TestClient

import ai_engines as engines
from ai_engines import runs, store  # noqa: F401
from ai_stand_ins import BRIEF_S, PROGRAMS, WAIT_S, Work, codex_draws, good, needs_programs, only_this_computer, place, png, programs  # noqa: F401
from core_daemon import agent_cli, live_turns
from core_daemon.api import create_app
from core_daemon.store import read_token
from core_daemon.workflow import registry
from workflow_fixture import wait_for

pytestmark = needs_programs
GOES_ON_S = 5.0  # what is not ended by then goes on: every wait of the app looks at least once a second


class GoesOn(Exception):
    """Something is still at work although nobody wants it any more."""


def goes_on_today(why):
    return pytest.mark.xfail(strict=True, raises=GoesOn, reason=why)


def ended(calls):
    """The program itself first, then what it has started."""
    assert calls
    for call in sorted(calls, key=lambda call: call.kind != "stay"):
        if not call.gone.wait(WAIT_S if call.kind == "stay" else GOES_ON_S):
            raise GoesOn(repr(call))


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
        rest = codex_draws(call) if "image_generation" in call.argv else [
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
    "a picture of Codex": lambda text: engines.picture_of_a_run(text, "picture", channel="codex_image"),
}
CHILD = "only the program itself is ended, and what it has started goes on"


@pytest.mark.parametrize("what", [
    "a session that builds a model", "a 3D question",
    pytest.param("a picture of Codex", marks=goes_on_today(f"flow_media.codex.picture: {CHILD}"))])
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
    first, second = (runs.runtime.start(shop, {"prompt": text, "cli": "claude"})["run_id"]
                     for shop, text in (("sfx.make", "the first"), ("ui.make", "the second")))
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


@goes_on_today(f"component_parallel._terminate_proc: {CHILD}")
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


@goes_on_today(f"agent_model_jobs._terminate_proc: {CHILD}")
def test_stopping_an_older_3d_task(store, ready, place, tmp_path):
    (tmp_path / "given.png").write_bytes(png())
    task = Work(lambda: engines.old_job(store, "a crate", tmp_path / "given.png", cli="claude"))
    wait_for(lambda: len(place.of("child", "stay")) == 2, WAIT_S)
    engines.stop_old_jobs(store)
    assert good(task.results())[0]["stage"] == "cancelled"
    ended(place.of("child", "stay"))


# ------------------------------------------------------------------------------------------------ requests to a provider


ANSWERS_FIRST = "a request to a provider is not given up: the thread that waits for it goes on until there is an answer"


@goes_on_today(f"media.image, with a channel: {ANSWERS_FIRST}")
def test_cancelling_a_run_that_waits_for_a_picture(runs, ready, place):
    held = place.hold()
    first, second = (runs.start(lambda _part, text=text: engines.picture_of_a_run(text, "picture", channel="image_channel"))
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


@goes_on_today(f"vfx_model.request, with a channel: {ANSWERS_FIRST}")
def test_cancelling_the_design_of_an_effect(runs, ready, place):
    registry.load_builtin()
    held = place.hold()
    first, second = (runs.runtime.start("vfx.standard", {"prompt": text})["run_id"] for text in ("the first", "the second"))
    held.wait(2)
    runs.runtime.cancel(first)
    untouched([call for call in held.calls if "the second" in call])
    assert runs.status(first) == "cancelled" and runs.status(second) == "running"
    try:
        ended([call for call in held.calls if "the first" in call])
    finally:
        runs.runtime.cancel(second)
        held.release()


@goes_on_today(f"studio_agent.run_studio_agent, with a channel: {ANSWERS_FIRST}")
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


@pytest.mark.parametrize("painter", [
    pytest.param("the channel", marks=goes_on_today(f"media.workshop, with a channel: {ANSWERS_FIRST}")), "Codex"])
def test_a_picture_ends_with_the_session_that_ordered_it(store, ready, place, painter):
    if painter == "Codex":
        engines.no_channel(store, "painter")
        engines.programs_allowed(store, "codex")
    held = place.hold()
    turn = live_turns.create("a turn", store=store, scope="vfx", cli="codex")[0]["id"]
    order = Work(lambda: engines.ordered_picture(store, turn, "the first"))
    held.wait(1)
    live_turns.cancel(turn)
    try:
        ended(held.calls)
    finally:
        held.release()
        assert isinstance(order.result(), engines.Problem) or painter == "the channel"


# ------------------------------------------------------------------------------------------------ whoever does not answer


@pytest.fixture
def daemon(store, place, programs):
    """The daemon with two of everything that can be asked: one `slow`, which does not answer while it is held, and one `quick`."""
    programs("claude", "codex")
    engines.programs_allowed(store, "codex")
    for name in ("slow", "quick"):
        engines.channel(store, name, place.at(name), protocol="anthropic")
        engines.channel(store, f"{name}-pictures", place.at(f"{name}-pictures", "/v1"), protocol="openai_image", capability="image")
    place.answer = lambda call: '{"maxTriangles": 9000, "category": "small_prop", "lodLevels": [0.5]}' if call.kind == "program" else None
    with TestClient(create_app(store, read_token(store.root)), base_url="http://127.0.0.1:4178",
                    headers={"Authorization": f"Bearer {read_token(store.root)}"}) as client:
        yield client


def ordered_over_mcp(store, client, text):
    """The tool with which an agent of a workshop has a picture made."""
    turn = live_turns.create("a turn", store=store, scope="vfx", cli="claude")[0]["id"]
    url, token = agent_cli.resolve_mcp_connection(store, 4178, scope="vfx", turn_id=turn)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json, text/event-stream"}

    def say(method, ident, **params):
        return client.post(url, headers=headers, json={"jsonrpc": "2.0", "method": method, "params": params, **({"id": ident} if ident else {})})

    opened = say("initialize", 1, protocolVersion="2025-03-26", capabilities={}, clientInfo={"name": "a stand-in", "version": "1"})
    headers["Mcp-Session-Id"] = opened.headers["mcp-session-id"]
    say("notifications/initialized", None)
    said = say("tools/call", 2, name="studio_media", arguments={"kind": "image", "prompt": text}).text
    return json.loads(next((line[6:] for line in said.splitlines() if line.startswith("data: ")), said))["result"]["content"][0]["text"]


ASKED = {
    "a dialogue channel": (8, lambda store, client, who, i: client.post(
        "/production/ai/agent/chat", json={"message": f"{who} {i}", "providerId": who}).json()["reply"]),
    "the models of a provider": (8, lambda store, client, who, i: client.post(
        "/production/ai/keys/models", json={"providerId": who, "baseUrl": None}).json()["models"]),
    "a program": (4, lambda store, client, who, i: client.post(
        "/production/agent-model/estimate-budget", json={"prompt": f"{who} {i}", "cli": "claude" if who == "slow" else "codex"}).json()["maxTriangles"]),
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
