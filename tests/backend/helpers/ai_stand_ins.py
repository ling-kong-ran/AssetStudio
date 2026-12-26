"""Stand-ins for everything the app asks an AI with: the agent programs, and providers of chat and of pictures.

Both end at the same `Place` in the test process. A stand-in program is a small script that lies on PATH under the name of the
real one; it tells the place what it was started with and does what the answer says. A provider is an address on this
computer, `place.at("own")`. So a test can hold a call as long as it wants, see how many are open at once, and see that
a caller has gone, without looking at a clock.

Nothing here knows a function of the app: what the tests call by name is in `ai_engines.py`.
"""
from __future__ import annotations

import base64
import contextlib
import functools
import http.client
import io
import json
import os
import select
import socket
import stat
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
from PIL import Image

_now = time.monotonic  # `Clock` moves the clock of the app, never this one
WAIT_S = 30.0  # only reached when a test fails
BRIEF_S = 0.4  # how long something is watched that must not happen: too short can hide a failure, never make one

# The programs by the name each is started with. `custom` is the command the person enters.
PROGRAMS = {"antigravity": "agy", "claude": "claude", "codex": "codex", "gemini": "gemini", "cursor": "cursor-agent",
            "opencode": "opencode", "qwen": "qwen", "copilot": "copilot", "custom": "my-agent"}

needs_programs = pytest.mark.skipif(os.name == "nt", reason="the stand-in programs are scripts with a #! line")


def png(side: int = 64, shade: int = 120) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (side, side), (shade, 90, 60)).save(out, "PNG")
    return out.getvalue()


PICTURE = png()

SCRIPT = '''#!%(python)s -ISu
import base64, json, os, socket, subprocess, sys


def ask(what, **about):
    data = json.dumps({"what": what, "name": %(name)r, "pid": os.getpid(), "cwd": os.getcwd(), **about}).encode()
    with socket.create_connection(("127.0.0.1", %(port)d)) as link:
        link.sendall(b"POST /program HTTP/1.1\\r\\nHost: here\\r\\nContent-Length: %%d\\r\\n\\r\\n" %% len(data) + data)
        got = b"".join(iter(lambda: link.recv(65536), b""))
    return json.loads(got.partition(b"\\r\\n\\r\\n")[2] or b"[]")


def files(folder):
    paths = []
    for at, _, names in os.walk(folder):
        paths += [os.path.join(at, name) for name in names]
        if len(paths) > 400:  # not a folder made for this session
            return {"(many files)": ""}
    found = {}
    for path in paths:
        with open(path, "rb") as data:
            found[os.path.relpath(path, folder)] = base64.b64encode(data.read()).decode()
    return found


if sys.argv[1:] == ["--help"]:
    print("--sandbox  run without access to the rest of the computer")
    sys.exit()
if sys.argv[1:] == ["the child of a program"]:
    ask("child")
    sys.exit()
given = sys.stdin.buffer.read().decode()
plugins = [files(sys.argv[i + 1]) for i, word in enumerate(sys.argv) if word == "--plugin-dir"]
for step, value in ask("start", argv=sys.argv[1:], env=dict(os.environ), stdin=given, files=files("."), plugins=plugins):
    if step == "say":
        print(value, flush=True)
    elif step == "complain":
        print(value, file=sys.stderr, flush=True)
    elif step == "leave":
        os.makedirs(os.path.dirname(os.path.abspath(value[0])), exist_ok=True)
        with open(value[0], "wb") as target:
            target.write(base64.b64decode(value[1]))
    elif step == "child":
        subprocess.Popen([sys.executable, "-ISu", sys.argv[0], "the child of a program"], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif step == "stay":
        ask("stay")
    elif step == "exit":
        sys.exit(value)
'''


class Call:
    """One start of a program, or one request to a provider."""

    def __init__(self, name: str, about: dict[str, Any], kind: str):
        self.name = name  # of the program, or of the provider
        self.kind = kind  # "program", "child", "stay", "chat" or "picture"
        self.about = about
        self.gone = threading.Event()  # the program has ended, or the caller has closed the connection
        self.answered = False
        self.said = json.dumps(about, ensure_ascii=False)

    def __contains__(self, words: str) -> bool:
        return words in self.said

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["about"][name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __repr__(self) -> str:
        return f"<{self.kind} {self.name}>"


class Held:
    """Calls that wait: for `count` of them to be there, or for `release`."""

    def __init__(self, which: Callable[[Call], bool], count: int | None, seconds: float):
        self.which, self.count, self.seconds = which, count, seconds
        self.calls: list[Call] = []
        self.missed = False  # the others did not come in time
        self.together = 0  # the most that were open at once
        self._over = threading.Event()
        self._changed = threading.Condition()

    @property
    def met(self) -> bool:
        return not self.missed and len(self.calls) >= (self.count or 0)

    @property
    def open(self) -> list[Call]:
        return [call for call in self.calls if not call.gone.is_set() and not call.answered]

    def release(self) -> None:
        self._over.set()

    def wait(self, count: int = 1, seconds: float = WAIT_S) -> list[Call]:
        """Until so many have come."""
        with self._changed:
            assert self._changed.wait_for(lambda: len(self.calls) >= count, seconds), f"{len(self.calls)} of {count} came"
            return list(self.calls)

    def no_more_than(self, count: int) -> None:
        with self._changed:
            assert not self._changed.wait_for(lambda: len(self.calls) > count, BRIEF_S), f"more than {count} came"

    def _hold(self, call: Call, left: Callable[[], bool]) -> None:
        with self._changed:
            self.calls.append(call)
            self.together = max(self.together, len(self.open))
            if self.count and len(self.calls) >= self.count:
                self._over.set()
            self._changed.notify_all()
        end = _now() + self.seconds
        while not self._over.wait(0.02):
            if left():
                call.gone.set()
                return
            if _now() > end:
                self.missed = True
                self._over.set()


def _program_says(call: Call, text: str) -> list[list[Any]]:
    """What this program prints when its session ends with `text`."""
    if call.name == "antigravity":
        lines: list[Any] = [{"event": "init", "conversation_id": "talk-1"}, {"event": "result", "result": {"status": "SUCCESS", "response": text}}]
    elif call.name == "claude":
        lines = [{"type": "system", "subtype": "init", "session_id": "talk-1"},
                 {"type": "result", "subtype": "success", "is_error": False, "result": text}]
    elif call.name == "codex":
        lines = [{"type": "thread.started", "thread_id": "00000000-0000-4000-8000-000000000001"},
                 {"type": "item.completed", "item": {"type": "agent_message", "text": text}}, {"type": "turn.completed"}]
    else:
        return [["say", text]]
    return [["say", json.dumps(line)] for line in lines]


def _provider_says(call: Call, text: str) -> dict[str, Any]:
    path = call.path
    if path.endswith("/chat/completions"):
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}
    if path.endswith("/v1/messages"):
        return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}
    if path.endswith("/responses"):
        return {"id": "resp-1", "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}
    if path.endswith(":generateContent"):
        return {"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{"text": text}]}}]}
    if path.endswith("/api/chat"):
        return {"message": {"role": "assistant", "content": text}}
    if path.endswith("/api/show"):
        return {"capabilities": ["completion", "vision"]}
    raise AssertionError(f"the stand-in provider does not know {path}")


def _drawn(call: Call, picture: bytes) -> dict[str, Any]:
    data = base64.b64encode(picture).decode()
    if call.path.endswith(":generateContent"):
        return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": data}}]}}]}
    if call.path.endswith("/mcp"):
        return {"content": [{"type": "image", "data": data, "mimeType": "image/png"}]}
    return {"data": [{"b64_json": data}]}


def draws(call: Call) -> list[list[Any]] | None:
    """The session in which a program has made the picture it was asked for, or None: it was asked for something else."""
    if "picture generation tool" not in call:
        return None
    if call.name == "codex":
        return codex_draws(call)
    return [["leave", ["picture.png", base64.b64encode(PICTURE).decode()]], ["say", '{"picture": "picture.png"}']]


def codex_draws(call: Call, picture: bytes = PICTURE) -> list[list[Any]]:
    """The session in which Codex has made one picture with its own tool."""
    thread = f"00000000-0000-4000-8000-{call.pid:012x}"
    home = call.env["CODEX_HOME"]
    return [["leave", [f"{home}/generated_images/{thread}/one.png", base64.b64encode(picture).decode()]],
            *(["say", json.dumps(line)] for line in (
                {"type": "thread.started", "thread_id": thread},
                {"type": "item.completed", "item": {"type": "image_generation", "id": "made-1"}}, {"type": "turn.completed"}))]


def in_turn(*replies: Any) -> Callable[[Call], Any]:
    """An `answer` that gives these one after another, and the last one from then on. A function among them is asked with the call."""
    left = list(replies)

    def answer(call: Call) -> Any:
        reply = left.pop(0) if len(left) > 1 else left[0]
        return reply(call) if callable(reply) else reply

    return answer


class Cut:
    """The provider closes the connection instead of answering, after `status` and half of the body when there is a `status`."""

    def __init__(self, status: int | None = None):
        self.status = status


class Place:
    """Where every call of a test arrives. `answer(call)` decides what comes back:

    for a program a list of steps (["say", text], ["complain", text], ["leave", [path, base64]], ["child", 0] for a program that it
    starts, ["stay", 0] until `go_on` is set, ["exit", code]), for a provider a body, (status, body) or a `Cut`; for either a text, which is said the way this program or
    this protocol says it. None is the usual answer: `text`, or a picture."""

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.text = "Done."
        self.answer: Callable[[Call], Any] = lambda call: None
        self.tools: list[dict[str, Any]] = [TOOL]  # of the MCP servers here
        self.go_on = threading.Event()
        self._held: list[Held] = []
        self._lock = threading.Lock()
        place = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: Any) -> None:
                pass

            def do_GET(self) -> None:
                place._get(self)

            def do_POST(self) -> None:
                place._post(self)

            def do_DELETE(self) -> None:
                place._send(self, 200, {})

        class Server(ThreadingHTTPServer):
            request_queue_size = 256
            daemon_threads = True

            def handle_error(self, *_: Any) -> None:
                pass  # a caller that has gone

        self._server = Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    def at(self, provider: str, rest: str = "") -> str:
        """The address of a provider of this name."""
        return f"http://127.0.0.1:{self.port}/{provider}{rest}"

    def hold(self, which: Callable[[Call], bool] | str = lambda call: True, *, seconds: float = WAIT_S) -> Held:
        """Calls that come from now on and are meant wait until `release`. A text means calls in which it occurs."""
        return self._add(which, None, seconds)

    def together(self, count: int, which: Callable[[Call], bool] | str = lambda call: True, *, seconds: float = WAIT_S) -> Held:
        """None of the calls that are meant is answered before `count` of them are here. `met` says whether they were."""
        return self._add(which, count, seconds)

    def _add(self, which: Callable[[Call], bool] | str, count: int | None, seconds: float) -> Held:
        meant = (lambda call: which in call) if isinstance(which, str) else which
        held = Held(lambda call: call.kind not in ("child", "stay") and meant(call), count, seconds)
        with self._lock:
            self._held.insert(0, held)
        return held

    def of(self, *kinds: str) -> list[Call]:
        with self._lock:
            return [call for call in self.calls if call.kind in kinds]

    def close(self) -> None:
        for held in self._held:
            held.release()
        self._closing = True
        self._server.shutdown()
        self._server.server_close()

    # ------------------------------------------------------------------------------------------------ one request
    _closing = False

    def _send(self, handler: BaseHTTPRequestHandler, status: int, body: Any, headers: dict[str, str] = {}) -> None:
        data = body if isinstance(body, bytes) else body.encode() if isinstance(body, str) else json.dumps(body).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "image/png" if isinstance(body, bytes) else "application/json")
        handler.send_header("Content-Length", str(len(data)))
        for name, value in headers.items():
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(data)

    def _get(self, handler: BaseHTTPRequestHandler) -> None:
        if handler.path.endswith("/mcp"):
            return self._send(handler, 405, {})
        name = handler.path.strip("/").partition("/")[0]
        kind = "list" if "/models" in handler.path or handler.path.endswith("/tags") else "fetch"
        self._serve(handler, Call(name, {"method": "GET", "path": handler.path, "headers": dict(handler.headers), "body": ""}, kind))

    def _post(self, handler: BaseHTTPRequestHandler) -> None:
        body = handler.rfile.read(int(handler.headers.get("Content-Length") or 0))
        if handler.path == "/program":
            handler.close_connection = True
            about = json.loads(body)
            name, what = about.pop("name"), about.pop("what")
            return self._serve(handler, Call(name, about, "program" if what == "start" else what))
        name = handler.path.strip("/").partition("/")[0]
        about = {"method": "POST", "path": handler.path, "headers": dict(handler.headers), "raw": body.decode("latin-1")}
        with contextlib.suppress(ValueError):
            about["body"] = json.loads(body)
        if handler.path.endswith("/mcp"):
            return self._mcp(handler, name, about)
        drawing = "/images/" in handler.path or "IMAGE" in str((about.get("body") or {}).get("generationConfig"))
        self._serve(handler, Call(name, about, "picture" if drawing else "chat"))

    def _mcp(self, handler: BaseHTTPRequestHandler, name: str, about: dict[str, Any]) -> None:
        message = about["body"]
        method, ident = message["method"], message.get("id")
        if ident is None:
            return self._send(handler, 202, "")
        if method == "tools/call":
            return self._serve(handler, Call(name, about, "picture"), ident)
        result = {"tools": self.tools} if method == "tools/list" else {
            "protocolVersion": message["params"]["protocolVersion"], "capabilities": {"tools": {}},
            "serverInfo": {"name": "pictures", "version": "1"}}
        self._send(handler, 200, {"jsonrpc": "2.0", "id": ident, "result": result})

    def _serve(self, handler: BaseHTTPRequestHandler, call: Call, ident: Any = None) -> None:
        def left() -> bool:
            if self._closing:
                return True
            try:
                return bool(select.select([handler.connection], [], [], 0)[0]) and not handler.connection.recv(1, socket.MSG_PEEK)
            except OSError:
                return True

        with self._lock:
            self.calls.append(call)
            held = next((h for h in self._held if h.which(call)), None)
        if call.kind in ("child", "stay"):  # until it is ended from outside
            while not left():
                if call.kind == "stay" and self.go_on.is_set():
                    return self._send(handler, 200, [])
                time.sleep(0.02)
            call.gone.set()
            return
        if held:
            held._hold(call, left)
        if call.gone.is_set():
            return
        reply = self.answer(call)
        call.answered = True
        if call.kind == "program":
            steps = _program_says(call, self.text if reply is None else reply) if reply is None or isinstance(reply, str) else reply
            return self._send(handler, 200, steps)
        if isinstance(reply, Cut):
            handler.close_connection = True
            if reply.status:
                handler.wfile.write(b"HTTP/1.1 %d OK\r\nContent-Type: application/json\r\nContent-Length: 9999\r\n\r\n{\"half\": " % reply.status)
            return
        status, body = reply if isinstance(reply, tuple) else (200, reply)
        if body is None:
            body = PICTURE if call.kind == "fetch" else LISTED if call.kind == "list" else (
                _drawn(call, PICTURE) if call.kind == "picture" else _provider_says(call, self.text))
        elif isinstance(body, str) and status == 200:
            body = _provider_says(call, body)
        elif isinstance(body, bytes) and call.kind == "picture":
            body = _drawn(call, body)
        if ident is not None and status == 200:
            body = {"jsonrpc": "2.0", "id": ident, "result": body}
        self._send(handler, status, body)


LISTED = {"data": [{"id": "model-a"}], "models": [{"name": "models/model-a", "supportedGenerationMethods": ["generateContent"]}]}
TOOL = {"name": "draw", "description": "Draws a picture.", "inputSchema": {"type": "object", "properties": {
    "prompt": {"type": "string"}, "size": {"type": "string"}, "reference_images": {"type": "array", "items": {"type": "string"}}}}}
TOOL_INPUTS = {"description": "prompt", "size": ["size"], "references": "reference_images", "form": "path"}  # as the person sets them


def _local_only(monkeypatch):
    # An empty environment can still pick up a Windows system proxy. Requests for
    # stand-ins must reach the local transport even when the two fixtures nest.
    for name in [key for key in os.environ if key.lower().endswith("_proxy")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("NO_PROXY", "*")


@pytest.fixture
def place(monkeypatch):
    _local_only(monkeypatch)
    here = Place()
    yield here
    here.close()


def in_place_of_the_network(monkeypatch: pytest.MonkeyPatch, answer: Callable[[httpx.Request], httpx.Response]) -> None:
    """Every request made with httpx is answered here and never sent, for a test about the content of a request to a real address."""
    for name in ("Client", "AsyncClient"):
        real = getattr(httpx, name)
        monkeypatch.setattr(httpx, name, lambda real=real, **options: real(**{**options, "transport": httpx.MockTransport(answer)}))


class OutsideWorld(AssertionError):
    pass


class Limits(list):
    shorten: float | None = None


OLLAMA = 11434  # one question of the app goes to this fixed port of this computer


@pytest.fixture(autouse=True)
def only_this_computer(monkeypatch, place):
    """A request that would leave this computer is an error. Two fixed addresses are led to the place: `api.openai.com`, with which
    the app speaks another protocol, and the port of Ollama. Gives how long each request may take, in their order; with `shorten`
    a request really gets only that many seconds. A proxy of this computer would carry a request past all this."""
    limits = Limits()

    def here(request: httpx.Request) -> None:
        if request.url.host == "api.openai.com":
            request.url = httpx.URL(place.at("openai.com", request.url.raw_path.decode()))
        if request.url.port == OLLAMA:
            request.url = request.url.copy_with(port=place.port)
        if request.url.host not in ("127.0.0.1", "localhost"):
            raise OutsideWorld(str(request.url))
        limits.append({name: request.extensions["timeout"][name] for name in ("connect", "read")})
        if limits.shorten:
            request.extensions["timeout"]["read"] = limits.shorten

    one, more = httpx.HTTPTransport.handle_request, httpx.AsyncHTTPTransport.handle_async_request
    connect = http.client.HTTPConnection.connect

    def handle(self, request):
        here(request)
        return one(self, request)

    async def handle_async(self, request):
        here(request)
        return await more(self, request)

    def connected(self):
        if self.host not in ("127.0.0.1", "localhost"):
            raise OutsideWorld(self.host)
        if self.port == OLLAMA:
            self.port = place.port
        limits.append({"connect": self.timeout, "read": self.timeout})
        self.timeout = limits.shorten or self.timeout
        connect(self)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)
    monkeypatch.setattr(http.client.HTTPConnection, "connect", connected)
    return limits


@pytest.fixture
def programs(tmp_path, monkeypatch, place, agent_draws):
    """Puts stand-in programs, and no others, where the app looks for them: `programs("claude", "codex")`."""
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", str(folder))
    for name, value in {"HOME": tmp_path / "home", "CODEX_HOME": tmp_path / "home/.codex", "CLAUDE_CONFIG_DIR": tmp_path / "home/.claude"}.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(name, str(value))
    for name in ("ASSET_STUDIO_PLANNER_MODE", "ASSET_STUDIO_AGY_MODEL", "ASSET_STUDIO_CORE_PORT",
                 "PYTHONUNBUFFERED"):
        monkeypatch.delenv(name, raising=False)

    def install(*names: str) -> dict[str, str]:
        found = {}
        for name in names:
            path = folder / PROGRAMS[name]
            path.write_text(SCRIPT % {"python": sys.executable, "name": name, "port": place.port}, encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            found[name] = str(path)
        return found

    return install


class Clock:
    """The clock the app reads, which a test can put forward."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.ahead = 0.0
        self._looks: Counter[int | None] = Counter()
        for name in ("time", "monotonic"):
            monkeypatch.setattr(time, name, functools.partial(self._read, getattr(time, name)))

    def _read(self, real: Callable[[], float]) -> float:
        self._looks[threading.get_ident()] += 1
        return real() + self.ahead

    def forward(self, seconds: float) -> None:
        self.ahead += seconds

    def watched(self, work: Work) -> None:
        """Until the (one) job of `work` does nothing but look at the clock: it has noted when it began, and waits."""
        thread = work._threads[0].ident
        seen, end = self._looks[thread], _now() + WAIT_S
        while self._looks[thread] < seen + 4:
            assert _now() < end, "it does not look at the clock"
            time.sleep(0.02)


@pytest.fixture
def clock(monkeypatch):
    return Clock(monkeypatch)


class Work:
    """Functions that run side by side, each on a thread of its own. `results()` gives what each returned or raised."""

    def __init__(self, *jobs: Callable[[], Any]):
        self._done: list[Any] = [None] * len(jobs)
        self._threads = [threading.Thread(target=self._run, args=(i, job), daemon=True) for i, job in enumerate(jobs)]
        for thread in self._threads:
            thread.start()

    def _run(self, index: int, job: Callable[[], Any]) -> None:
        try:
            self._done[index] = job()
        except BaseException as exc:
            self._done[index] = exc

    def over(self, index: int = 0) -> bool:
        return not self._threads[index].is_alive()

    def result(self, index: int = 0, seconds: float = WAIT_S) -> Any:
        self._threads[index].join(seconds)
        assert self.over(index), "still at work"
        return self._done[index]

    def results(self, seconds: float = WAIT_S) -> list[Any]:
        return [self.result(i, seconds) for i in range(len(self._threads))]


def good(results: list[Any]) -> list[Any]:
    """The same results, once none of them is an error."""
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results
