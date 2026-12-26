"""One request to a provider (ai/net.py): it ends with the work it is for, no text shows the key, and a failure that passes is waited for."""
from __future__ import annotations

import asyncio
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest

from ai_stand_ins import WAIT_S, Cut, Work, good, only_this_computer, place, png  # noqa: F401
from core_daemon.ai import channels, chat, net
from core_daemon.store import Passing, Problem
from workflow_fixture import wait_for

KEY = "sk-secret-0123456789"


class Wanted(SimpleNamespace):
    """The work a request is for, with the members of a run that the requests use."""

    def __init__(self, run_id=None):
        super().__init__(run_id=run_id, store=None, stop=threading.Event(), lines=[])

    def check_cancelled(self):
        if self.stop.is_set():
            raise Problem(409, "stopped", code="TURN_CANCELLED")

    def log(self, text, **_):
        self.lines.append(text)


@pytest.fixture
def ctx():
    return Wanted()


def ask(ctx, place, name="own", timeout=30.0, **more):
    return net.send(ctx, "POST", place.at(name, "/v1/chat/completions"), key=KEY, headers={"Authorization": f"Bearer {KEY}"},
                    body={"say": "hello"}, timeout=timeout, **more)


# ------------------------------------------------------------------------------------------------ what is sent and what comes back


def test_a_json_request_and_its_answer(ctx, place, only_this_computer):
    reply = ask(ctx, place, timeout=40, connect=7)
    (call,) = place.of("chat")
    headers = {name.lower(): value for name, value in call.headers.items()}
    assert call.body == {"say": "hello"} and headers["authorization"] == f"Bearer {KEY}" and headers["content-type"] == "application/json"
    assert reply.ok and reply.status == 200 and reply.body["choices"][0]["message"]["content"] == "Done."
    assert only_this_computer == [{"connect": 7, "read": 40}]


def test_files_go_as_a_form_and_a_large_answer_arrives_whole(ctx, place):
    place.answer = lambda call: {"data": "x" * 9_000_000}
    reply = net.send(ctx, "POST", place.at("own", "/v1/images/edits"), form={"model": "painter", "n": "1"}, timeout=30,
                     files=[("image[]", ("one.png", png(8), "image/png")), ("image[]", ("two.png", png(9), "image/png"))])
    (call,) = place.of("picture")
    assert {name.lower(): value for name, value in call.headers.items()}["content-type"].startswith("multipart/form-data")
    assert call.raw.count('name="image[]"') == 2 and 'filename="two.png"' in call.raw and 'name="model"' in call.raw
    assert len(reply.body["data"]) == 9_000_000


def test_an_answer_that_is_no_json_has_no_body(ctx, place):
    place.answer = lambda call: (200, b"<html>busy</html>")
    reply = ask(ctx, place)
    assert reply.body is None and reply.said == "<html>busy</html>"


@pytest.mark.parametrize("words, shown", [("the picture was refused because " + "of its size, " * 60, None), ("<p>busy</p>" * 90_000, 2001)])
def test_a_person_reads_the_whole_reason_of_a_refusal_but_not_a_whole_web_page(ctx, place, monkeypatch, words, shown):
    place.answer = lambda call: (400, words.encode())
    channel = {"id": "own", "name": "Own", "baseUrl": place.at("own", "/v1"), "apiKey": KEY, "model": "talker", "protocol": "openai"}
    monkeypatch.setattr(channels, "get_active_llm_config", lambda _store: channel)
    with pytest.raises(Problem) as refused:
        chat.converse(ctx, "You help.", [chat.Message("user", "draw")], [])
    assert (words if shown is None else words[:shown - 1] + "…") in str(refused.value)


# ------------------------------------------------------------------------------------------------ the key


def test_the_words_of_a_provider_come_without_the_key(ctx, place):
    place.answer = lambda call: (401, {"error": {"message": f"Incorrect API key provided: {KEY}"}})
    reply = ask(ctx, place)
    assert not reply.ok and "Incorrect API key provided: ***" in reply.said
    assert KEY not in repr(reply) and KEY not in str(reply.problem(401, reply.said))


def test_shortened_words_do_not_keep_half_of_the_key(ctx, place):
    place.answer = lambda call: (401, f"{KEY} is refused".encode())
    assert ask(ctx, place).said[:12] == "*** is refus"


def test_a_key_that_an_error_quotes_with_its_line_break_is_not_shown_either(ctx, place):
    with pytest.raises(Problem) as failed:
        net.send(ctx, "GET", place.at("own"), key="sk-secret\nabcdef", headers={"Authorization": "Bearer sk-secret\nabcdef"}, timeout=5)
    assert "***" in str(failed.value) and "secret" not in str(failed.value) and "abcdef" not in str(failed.value)


def test_an_error_of_the_connection_does_not_quote_the_header(ctx, place):
    """A key that was pasted with a line break cannot be sent, and the reason names the whole header."""
    with pytest.raises(Problem) as refused:
        net.send(ctx, "GET", place.at("own"), key=f"{KEY}\n", headers={"x-api-key": f"{KEY}\n"}, timeout=5)
    assert refused.value.code == "CHANNEL_UNUSABLE" and refused.value.__suppress_context__
    with pytest.raises(Problem) as refused:
        net.send(ctx, "GET", place.at("own"), key="钥匙", headers={"x-api-key": "钥匙"}, timeout=5)
    assert refused.value.code == "CHANNEL_UNUSABLE" and "钥匙" not in str(refused.value)
    assert not place.calls


def test_an_answer_is_left_as_it_is(ctx, place):
    """Programs on this computer are given a word as the key, and the same word may stand in what a model writes."""
    place.answer = lambda call: (200, {"text": "none of them"})
    reply = net.send(ctx, "POST", place.at("own", "/v1/chat/completions"), key="none", body={}, timeout=5)
    assert reply.body == {"text": "none of them"}


# ------------------------------------------------------------------------------------------------ stopping


def test_a_stopped_request_is_given_up_and_the_others_go_on(place):
    first, second, held = Wanted(), Wanted(), place.hold()
    waiting = Work(lambda: ask(first, place, "first"), lambda: ask(second, place, "second"))
    calls = {call.name: call for call in held.wait(2)}
    first.stop.set()
    assert waiting.result(0).code == "TURN_CANCELLED"
    assert calls["first"].gone.wait(5) and not calls["second"].gone.is_set()
    held.release()
    assert good([waiting.result(1)])[0].ok


def test_a_stopped_download_is_given_up(place):
    ctx, held = Wanted(), place.hold()
    waiting = Work(lambda: net.fetch_picture(ctx, place.at("own", "/one.png")))
    (call,) = held.wait(1)
    ctx.stop.set()
    assert waiting.result().code == "TURN_CANCELLED" and call.gone.wait(5)


@pytest.fixture
def client_trust(monkeypatch):
    """Load the normal trust store before timing the loopback traffic. On Windows loading the
    CA bundle alone can take longer than the deadline, before the server sees any request."""
    context = httpx.create_ssl_context()
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, verify=context))


def test_nobody_waits_for_the_requests_of_others(place, client_trust):
    """More than any pool of threads has."""
    held = place.hold("slow")
    slow = Work(*(lambda i=i: ask(Wanted(), place, f"slow-{i}") for i in range(60)))
    held.wait(60)
    assert ask(Wanted(), place, "quick").ok
    held.release()
    assert all(reply.ok for reply in good(slow.results()))


def test_a_tool_that_runs_on_a_loop_can_ask_too(ctx, place):
    """The tools of the MCP server are plain functions that the server calls on its own loop."""
    async def tool():
        return ask(ctx, place)

    assert asyncio.run(tool()).ok


# ------------------------------------------------------------------------------------------------ failures


SAYS = {**{str(status): (status, {"error": {"message": "words"}}) for status in (400, 401, 402, 403, 404, 422, 429, 500, 502, 503, 504, 529)},
        "breaks off": Cut(), "breaks off in the middle": Cut(200), "no JSON": (503, "<html>busy</html>"), "a list": (429, [{"error": {"message": "words"}}]),
        "no credit": (429, {"error": {"code": "insufficient_quota", "message": "You exceeded your current quota"}})}
PASSES = {"429", "502", "503", "504", "529", "breaks off", "breaks off in the middle", "no JSON", "a list"}


@pytest.mark.parametrize("what", SAYS)
def test_what_goes_away_by_itself(ctx, place, what):
    place.answer = lambda call: SAYS[what]
    try:
        reply = ask(ctx, place)
        found = reply.problem(502, reply.said)
    except Problem as exc:
        found = exc
        assert exc.status == 503 and exc.code == "CHANNEL_UNUSABLE"
    assert isinstance(found, Passing) == (what in PASSES) and len(place.calls) == 1


def test_a_provider_that_is_not_there_is_told_at_once(ctx, place):
    """A wrong address or a program that is not running does not come back by itself."""
    place.close()
    with pytest.raises(Problem) as told:
        ask(ctx, place)
    assert told.value.code == "CHANNEL_UNUSABLE" and not isinstance(told.value, Passing)


def test_a_provider_that_takes_too_long(ctx, place):
    held = place.hold()
    with pytest.raises(Problem, match="1 秒") as told:
        ask(ctx, place, timeout=1)
    held.release()
    assert told.value.code == "CHANNEL_UNUSABLE" and not isinstance(told.value, Passing)


def test_a_provider_that_keeps_the_line_busy_takes_too_long_as_well(ctx, place, client_trust):
    """Some gateways send a blank line now and then, until the model has thought."""
    started, over = threading.Event(), threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            started.set()
            self.send_response(200)
            self.end_headers()
            while not over.wait(0.1):
                try:
                    self.wfile.write(b"\n")
                except OSError:
                    over.set()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        waiting = Work(lambda: net.send(ctx, "POST", f"http://127.0.0.1:{server.server_port}/", body={}, timeout=1))
        late = waiting.result(seconds=10)
        assert started.is_set(), "the server saw the request before the deadline"
        assert isinstance(late, net.TimeUp) and "1 秒" in str(late) and over.wait(WAIT_S), "and the connection is closed"
    finally:
        over.set()
        server.shutdown()
        server.server_close()


@pytest.fixture
def slept(monkeypatch):
    """Pauses take no time, and the clock goes on by their length."""
    pauses, now = [], [1000.0]
    monkeypatch.setattr(net.time, "monotonic", lambda: now[0])

    def pause(ctx, seconds):
        ctx.check_cancelled()
        pauses.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(net, "wait", pause)
    return SimpleNamespace(pauses=pauses, forward=lambda seconds: now.__setitem__(0, now[0] + seconds))


def fails(times, tries):
    def attempt(seconds):
        tries.append(seconds)
        if len(tries) <= times:
            raise Passing(503, "Overloaded")
        return "done"

    return attempt


def test_a_run_is_patient(slept):
    ctx, tries = Wanted("run-1"), []
    assert net.patiently(ctx, "Own", 420, fails(6, tries)) == "done"
    assert slept.pauses == [5, 15, 40, 120, 300, 600] and tries == [420] * 7
    assert len(ctx.lines) == 6 and "Own" in ctx.lines[0] and "Overloaded" in ctx.lines[0]
    with pytest.raises(Passing):
        net.patiently(ctx, "Own", 420, fails(7, []))


def test_outside_of_a_run_the_time_covers_everything(slept, ctx):
    tries = []
    assert net.patiently(ctx, "Own", 60, fails(2, tries)) == "done"
    assert slept.pauses == [5, 15] and tries == [60, 55, 40]
    with pytest.raises(Passing):  # no time is left for the second pause
        net.patiently(ctx, "Own", 20, fails(2, []))
    assert slept.pauses == [5, 15, 5]


def test_a_try_without_enough_time_ends_with_the_failure_before_it(slept, ctx):
    """That the service was overloaded, not that it did not answer within the last seconds."""
    def overloaded_then_slow(seconds):
        tries.append(seconds)
        if len(tries) == 1:
            slept.forward(10)
            raise Passing(503, "Overloaded")
        raise net.TimeUp(503, "too slow")

    tries = []
    with pytest.raises(Passing, match="Overloaded"):
        net.patiently(ctx, "Own", 20, overloaded_then_slow)
    assert tries == [20, 5]
    tries = []
    with pytest.raises(net.TimeUp):  # there it had all of its time again
        net.patiently(Wanted("run-1"), "Own", 20, overloaded_then_slow)
    assert tries == [20, 20]


def test_another_failure_is_told_at_once(slept, ctx):
    def refused(seconds):
        raise Problem(401, "no")

    with pytest.raises(Problem, match="no"):
        net.patiently(ctx, "Own", 60, refused)
    assert slept.pauses == []


def test_a_pause_ends_with_the_work(ctx):
    pause = Work(lambda: net.patiently(ctx, "Own", 600, fails(9, [])))
    wait_for(lambda: ctx.lines, WAIT_S)
    ctx.stop.set()
    assert pause.result(seconds=3).code == "TURN_CANCELLED"
