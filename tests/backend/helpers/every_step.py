"""The workflows with nothing real outside of them, and what test_workflow_every_step.py does to each of their steps.

`World` takes the place of the programs, the network, the browser, the app window and the desktop app at the lowest place where the
code asks for them. Everything above is the code of the app: how it waits, what it does with a failure, and what it keeps. Blender is
started once for every different piece of work, and what it left is handed out again afterwards.

`Trap` holds a step where it asks the outside for something, until the test has said what becomes of it. `Reference` is a run nobody
disturbs, `Walk` leads one past all of these places and disturbs it at each, and `killed_everywhere` kills the app at each.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import hashlib
import importlib
import io
import itertools
import json
import multiprocessing
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import pytest
from no_authorities import trust_nobody
from PIL import Image
from places import FOLDERS, ROOT

from core_daemon import editors, headless, run_program, turn_work
from core_daemon.ai import channels, net, programs
from core_daemon.motion_design import look as motion_look
from core_daemon.sound_design import library as sounds
from core_daemon.store import Passing, Problem, Store, file_digest
from core_daemon.vfx import gas, stage
from core_daemon.workflow import gates, open_work, procs, registry, workshop_steps
from core_daemon.workflow.runtime import RunCtx, WorkflowRuntime
from core_daemon.workflow.types import Cancelled, RunKind

BEGIN = "begin"  # the place of a step that asks nobody outside
BROKE = "the line broke in the middle of it"  # what a failure says that has nothing to do with the work
REFUSED = "this account may not do that"
ENDED = ("completed", "failed", "cancelled")


def until(condition: Callable[[], Any], seconds: float = 60.0, what: str = "") -> Any:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if found := condition():
            return found
        time.sleep(0.03)
    raise AssertionError(f"not in {seconds:g} s: {what or condition}")


# ------------------------------------------------------------------ where a step can be held

RESTORING: contextvars.ContextVar[str | None] = contextvars.ContextVar("restoring", default=None)
PIECE: contextvars.ContextVar[object] = contextvars.ContextVar("piece", default=None)  # of a step that works on several things at once


def _pieces(carried: Callable[..., Any]) -> Callable[..., Any]:
    """`procs.carried`, which hands every one of them to a pool."""
    def marked(work: Callable[..., Any]) -> Callable[..., Any]:
        def piece(*args: Any, **options: Any) -> Any:
            PIECE.set(object())
            return work(*args, **options)

        return carried(piece)

    return marked


@dataclass(frozen=True, order=True)
class Place:
    graph: str
    node: str
    what: str


@dataclass(frozen=True)
class Asked:
    """What a step asked at a place, and how the work the person has open was then."""

    run_id: str
    place: Place
    question: str
    open: tuple[str, ...]
    piece: object = field(default_factory=lambda: PIECE.get(), compare=False)
    retry: bool = False
    restore: str | None = field(default_factory=RESTORING.get)


@dataclass
class Visit:
    """A step that has come to a place and waits to hear what becomes of it."""

    place: Place
    run_id: str
    verdict: str | None = None
    thread: int = field(default_factory=threading.get_ident)
    piece: object = field(default_factory=lambda: PIECE.get())


class Trap:
    def __init__(self) -> None:
        self.changed = threading.Condition()
        self.waiting: list[Visit] = []
        self.known: list[Asked] = []  # everything so far
        self.lost: list[str] = []  # asked for on a thread that does not know its run: no stop ends that
        self.holds: Callable[[Place], bool] = lambda place: False  # where a step waits for a verdict
        self.verdicts: dict[tuple[str, Place], str] = {}  # what a run hears there every time, for as long as it stands here
        self.graphs: dict[str, str] = {}
        self.at_work: Callable[[], int] | None = None  # how many runs are; set, the first parts of a graph wait for each other
        self.gathered: dict[str, set[str]] = {}
        self.met: set[str] = set()  # the graphs of which two parts were at work at the same time

    def __call__(self, what: str, question: str = "", opened: tuple[str, ...] = ()) -> str:
        """Called where the outside is asked for `what`. What becomes of it: "pass", "hold", "fail", "refuse" or "passes",
        a failure that goes away by itself."""
        ctx: Any = gates.current()
        if ctx is None:
            if threading.current_thread() is not threading.main_thread():  # the test prepares its input there
                self.lost.append(what)
            return "pass"
        if ctx.run_id not in self.graphs:
            self.graphs[ctx.run_id] = ctx.records.run(ctx.run_id)["graph"]
        place = Place(self.graphs[ctx.run_id], ctx.node_id, what)
        with self.changed:
            self.known.append(Asked(ctx.run_id, place, question, opened, retry=what != BEGIN and gates.retrying()))
            if (ctx.run_id, place) in self.verdicts:
                return self.verdicts[ctx.run_id, place]
            if self.at_work and place.graph != "main":
                self._meet(ctx.run_id, place.graph)
            if not self.holds(place):
                return "pass"
            visit = Visit(place, ctx.run_id)
            self.waiting.append(visit)
            self.changed.notify_all()
            try:
                while visit.verdict is None:
                    if ctx.cancel.is_set():
                        raise Cancelled()
                    if not self.holds(place):
                        return "pass"
                    self.changed.wait(0.05)
            finally:
                self.waiting.remove(visit)
            return visit.verdict

    def _meet(self, run_id: str, graph: str) -> None:
        """Wait until another part of this kind is at work as well, or every run that is at work waits here."""
        here = self.gathered.setdefault(graph, set())
        here.add(run_id)
        if len(here) > 1:
            self.met.add(graph)
            self.changed.notify_all()
        quiet = 0
        while graph not in self.met and quiet < 20:
            quiet = quiet + 1 if self.at_work() <= sum(map(len, self.gathered.values())) else 0
            self.changed.wait(0.05)
        here.discard(run_id)

    def times(self, visit: Visit) -> int:
        """How often this was asked for by now. What another piece of the step asks for side by side with it is something else."""
        return sum((asked.run_id, asked.place) == (visit.run_id, visit.place) and asked.piece is visit.piece for asked in self.known)

    def answer(self, visit: Visit, verdict: str) -> None:
        with self.changed:
            visit.verdict = verdict
            self.changed.notify_all()


# ------------------------------------------------------------------ the outside


class FakePage:
    """A page of the app in a browser that is only a sleeping process: ending that ends the page, as with the real one."""

    def __init__(self, world: World, script: Path, process: subprocess.Popen):
        self.world, self.name, self.process, self.context = world, script.parent.name, process, self
        self.size = {"width": 64, "height": 64}
        self.asked, self.shown = False, None

    def once(self, event: str, call: Any) -> None:
        """Nobody waits for the page to close here: `close` ends the process."""

    def _ask(self) -> None:
        if self.asked:
            return
        self.asked = True
        verdict = self.world._ask(f"page:{self.name}")
        if verdict == "hold":
            self.process.wait()
        if verdict == "passes":
            raise headless.Crashed(BROKE)
        if verdict != "pass":
            from playwright.sync_api import Error

            raise Error("Target page, context or browser has been closed" if verdict == "hold" else BROKE)

    def evaluate(self, code: str, argument: Any = None) -> Any:
        self._ask()
        return self.world.page(self, code, argument)

    def screenshot(self, **options: Any) -> bytes:
        self._ask()
        size = (int(options["clip"]["width"]), int(options["clip"]["height"])) if "clip" in options else (self.size["width"], self.size["height"])
        return picture(self.shown, size)

    def set_viewport_size(self, size: dict[str, int]) -> None:
        self.size = size

    def route(self, *_: Any) -> None:
        pass

    def close(self) -> None:
        pass


class FakeBrowser:
    def __init__(self, process: subprocess.Popen):
        self.process = process

    def close(self) -> None:
        self.process.kill()
        self.process.communicate()

    def is_connected(self) -> bool:
        return self.process.poll() is None


def picture(seed: Any, size: tuple[int, int] = (64, 64), fill: tuple[int, int, int] | None = None) -> bytes:
    """A PNG that is another one for another seed."""
    shade = hashlib.sha256(repr(seed).encode()).digest()
    im = Image.new("RGB", size, fill or tuple(shade[:3]))
    im.paste(tuple(shade[3:6]), (size[0] // 4, size[1] // 4, 3 * size[0] // 4, 3 * size[1] // 4))
    data = io.BytesIO()
    im.save(data, "PNG")
    return data.getvalue()


SLEEPS = [sys.executable, "-S", "-c", "import time; time.sleep(3000)"]
LISTENS = [sys.executable, "-S", "-c", "import sys; sys.stdin.read()"]  # ends with the app, as the browser does
BREAKS = [sys.executable, "-S", "-c", f"import os, sys; sys.stderr.write({BROKE!r}); sys.stderr.flush(); os.kill(os.getpid(), 9)"
          if os.name != "nt" else f"import os, sys; sys.stderr.write({BROKE!r}); sys.stderr.flush(); os._exit(0xC0000005 - 2**32)"]  # a C int
REFUSES = [sys.executable, "-S", "-c", f"import sys; sys.exit({REFUSED!r})"]


COARSE = {"res": 160, "samples": 1, "texMax": 256, "atlasSize": 256, "texelDensity": 256}  # what Blender is asked to draw at most


def coarse(options: dict[str, Any]) -> dict[str, Any]:
    return {key: coarse(value) if key == "budget" and value else min(value, COARSE[key]) if key in COARSE and value else value
            for key, value in options.items()}


class World:
    """Everything a workflow asks for outside of the app. `agent`, `model`, `draw`, `page`, `window` and `blender` are the answers; they
    depend on the question alone, so that they are the same in every process."""

    website_model: Callable[[bytes], bytes] | None = None

    def __init__(self, folder: Path, patch: pytest.MonkeyPatch, replays: Path):
        from core_daemon.ai.flow import browser

        # Spawned kill/restart workers do not inherit pytest's account-isolation fixtures.
        patch.setattr(browser, "profile_root", lambda: folder / "private-flow")
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.replays, self.trap = folder, replays, Trap()
        self.store = Store(folder / "library")
        self.agent: Callable[[Session], str | None] = self._nobody("an agent session")
        self.model: Callable[[str], Any] = self._nobody("a question to the model")
        self.draw: Callable[[str], bytes] = picture
        self.page: Callable[[FakePage, str, Any], Any] = self._nobody("a page")
        self.blender: Callable[[str, list[str]], str | None] = lambda script, argv: None  # None: the real one does it, once
        self.window: Callable[[dict[str, Any], str], dict[str, Any]] = self._nobody("the app window")  # its whole answer
        self.open: Callable[[], tuple[str, ...]] = tuple  # what of the agents stands in the work the person has open there
        self.browsers: list[FakeBrowser] = []
        self.tools_run = False  # whether a tool of an agent is at work when its session is held
        self.tools: list[tuple[int, float]] = []  # the programs of these tools
        self.around: list[Any] = []  # what runs beside the app, as context managers
        self._silent = socket.create_server(("127.0.0.1", 0), backlog=64)
        self._program, self._transport, self._submit = run_program.run, httpx.AsyncHTTPTransport.handle_async_request, Store.submit
        tools = folder / "programs"
        tools.mkdir(exist_ok=True)
        claude = tools / ("claude.exe" if os.name == "nt" else "claude")
        claude.touch(mode=0o755)
        found = editors.discover_editor
        enter = RunCtx.enter_node

        def entered(ctx: RunCtx, node_id: str) -> None:
            enter(ctx, node_id)
            verdict = self._ask(BEGIN)
            if verdict == "hold":
                ctx.cancel.wait()
                ctx.check_cancelled()
            if verdict != "pass":
                raise Passing(503, BROKE) if verdict == "passes" else RuntimeError(BROKE)

        # Returning to the previous open revision needs a read, and a checkout if the
        # work changed. Keep those real requests separate from redoing the work.
        restore = open_work._took_back

        def took_back(ctx, place, before, commands):
            token = RESTORING.set(place)
            try:
                return restore(ctx, place, before, commands)
            finally:
                RESTORING.reset(token)

        patch.setattr(open_work, "_took_back", took_back)
        patch.setattr(RunCtx, "enter_node", entered)
        patch.setattr(run_program, "run", self._run)
        patch.setattr(procs, "carried", _pieces(procs.carried))
        trust_nobody(patch)  # the lives that are killed have no conftest.py
        patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda _transport, request: self._web(_transport, request))
        patch.setattr(httpx.HTTPTransport, "handle_request", lambda _transport, request: self._nobody("the address")(request.url))
        patch.setattr(Store, "submit", lambda store, ident, command, **k: self._command(store, ident, command, **k))
        patch.setattr(headless._Worker, "open", lambda worker, _answer, script: self._opened(worker, script))
        patch.setattr(headless, "script", lambda page: folder / page / "page.js")
        for pauses in ("PAUSES", "SHORT_PAUSES"):  # a service that is down stays down until the person goes on
            patch.setattr(net, pauses, ())
        patch.setattr(gates, "PAUSES", (0.0, 0.0))
        patch.setattr(gas, "_card", [""])
        patch.setattr(stage, "around", getattr(stage.around, "real", stage.around))  # conftest.py stands in for it; here `page` does
        # The app draws a motion by itself, which takes seconds and asks nobody.
        patch.setattr(motion_look, "picture", lambda motion, frame, view, *, size=(340, 340), **_: Image.open(io.BytesIO(picture([frame, view], size))))
        patch.setattr(programs, "_which_cli", lambda name: str(claude) if name == "claude" else None)
        patch.setattr(editors, "discover_editor", lambda kind, **k: found(kind, **k) if kind == "blender" else {
            **found(kind, **k), "path": None, "version": None})
        programs.save_cli_settings(self.store, preferred_cli="claude")

    def _ask(self, what: str, question: Any = "") -> str:
        return self.trap(what, json.dumps(plain(question, self), sort_keys=True), self.open())

    @staticmethod
    def _nobody(what: str) -> Callable[..., Any]:
        def asked(*given: Any) -> Any:
            raise AssertionError(f"no stand-in for {what}: {str(given)[:300]}")

        return asked

    def channels(self, *, chat: bool = True, pictures: bool = True) -> None:
        """Settings of a person who has a model and an image channel of their own."""
        for wanted, ident, capability, protocol in ((chat, "words", "dialogue", "openai"), (pictures, "pictures", "image", "openai_image")):
            if wanted:
                channels.configure_ai_provider(self.store, ident, api_key="test-key", base_url=f"https://{ident}.invalid/v1", model="m",
                                               name=ident, capability=capability, protocol=protocol, enabled=True, set_active=True)

    def let_go(self) -> None:
        """Hang up on everybody who waits for an answer that never comes."""
        self._silent.setblocking(False)
        with contextlib.suppress(BlockingIOError):
            while True:
                self._silent.accept()[0].close()

    def close(self) -> None:
        self.let_go()
        self._silent.close()
        for browser in self.browsers:
            browser.close()
        self.end_tools()
        for one in self.around:
            one.__exit__(None, None, None)

    def end_tools(self) -> bool:
        """End what the tools of agents have started. Whether something was still running, a moment after its session was stopped."""
        with contextlib.suppress(AssertionError):
            until(lambda: not any(procs.same_process(*program) for program in self.tools), 2)
        running = [program for program in self.tools if procs.same_process(*program)]
        for program in running:
            procs.kill_tree(*program)
        self.tools.clear()
        return bool(running)

    # ---------------------------------------------------------------- programs

    def _run(self, cmd: Any, **how: Any) -> tuple[int, bytes, bytes, bool]:
        cmd = [str(part) for part in cmd]
        name = Path(cmd[0]).stem.lower()
        if name == "claude":
            session = Session(self, cmd, how)
            what, work, question = f"agent:{session.kind}", session.run, session.told
        elif Path(cmd[0]) == Path(editors.discover_editor("blender")["path"] or ""):
            script = Path(cmd[cmd.index("--python") + 1])
            label = script.stem if not script.parent.name.startswith("as-s-") else hashlib.sha256(script.read_bytes()).hexdigest()[:8]

            if cmd[-1].startswith("{"):  # small and coarse is enough
                cmd[-1] = json.dumps(coarse(json.loads(cmd[-1])))

            def work() -> tuple[int, bytes, bytes, bool]:
                said = self.blender(script.read_text(encoding="utf-8"), cmd[cmd.index("--") + 1:])
                return self._replayed(cmd, how) if said is None else (0, said.encode(), b"", False)

            what, question = f"blender:{label}", ""
        elif cmd[1:4] == ["-m", "core_daemon", "script"]:  # a script of a workflow package, which asks nobody and takes a moment
            job = json.loads(Path(cmd[cmd.index("--job") + 1]).read_text(encoding="utf-8"))
            what, question = f"script:{Path(job['script']).stem}", job["values"]

            def work() -> tuple[int, bytes, bytes, bool]:
                return self._program(cmd, **how)
        else:
            raise AssertionError(f"no stand-in for the program {cmd[0]}: {cmd[1:6]}")
        verdict = self._ask(what, question)
        if verdict == "pass":
            return work()
        if verdict == "hold" and self.tools_run and name == "claude" and session.scope:
            self.tools.append(session.start_a_tool())
        return self._program({"hold": SLEEPS, "fail": BREAKS, "refuse": REFUSES}[verdict], **{**how, "stdin_bytes": None})

    def _replayed(self, cmd: list[str], how: dict[str, Any]) -> tuple[int, bytes, bytes, bool]:
        """What Blender did the first time it was given this: the same script, options and files."""
        cwd = Path(how["cwd"]).resolve()
        given = [cmd[cmd.index("--python") + 1], *cmd[cmd.index("--") + 1:]]
        places = [cwd]  # the folders its files lie in, in the order in which they are named
        meant = [self._meant(text, places) for text in given]
        key = hashlib.sha256(json.dumps(meant, sort_keys=True).encode()).hexdigest()[:32]
        kept = self.replays / key
        if not (kept / "said.json").is_file():
            before = {path: path.stat().st_mtime_ns for place in places for path in _files(place)}
            code, out, err, late = self._program(cmd, **how)
            if code or late:
                return code, out, err, late
            made = []
            for number, place in enumerate(places):
                for path in _files(place):
                    if path.stat().st_mtime_ns != before.get(path) and all(path != done for done, *_ in made):
                        made.append((path, number, path.relative_to(place).as_posix()))
            half = self.replays / uuid.uuid4().hex  # another process may be at the same
            half.mkdir(parents=True)
            for at, (path, *_) in enumerate(made):
                shutil.copyfile(path, half / str(at))
            (half / "said.json").write_text(json.dumps({
                "places": [str(place) for place in places], "files": [row[1:] for row in made], "out": out.decode("utf-8", "replace"),
            }), encoding="utf-8")
            with contextlib.suppress(OSError):  # the other one was first
                half.rename(kept)
            return code, out, err, late
        said = json.loads((kept / "said.json").read_text(encoding="utf-8"))

        def here(text: str) -> str:
            for old, new in sorted(zip(said["places"], places), key=lambda pair: -len(pair[0])):
                for spelt in (lambda place: json.dumps(str(place))[1:-1], str, Path.as_posix):  # Windows has three
                    text = text.replace(spelt(Path(old)), spelt(new))
            return text

        for at, (number, name) in enumerate(said["files"]):
            target = places[number] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            data = (kept / str(at)).read_bytes()
            target.write_bytes(here(data.decode("utf-8")).encode() if target.suffix == ".json" else data)
        out = here(said["out"]).encode()
        for line in out.decode().splitlines(keepends=True) if how.get("on_stdout_line") else ():
            how["on_stdout_line"](line)
        return 0, out, b"", False

    def _meant(self, text: str, places: list[Path]) -> Any:
        """An argument without where things lie: a file by its content, a folder by its number, and the same inside of JSON."""
        def inside(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: inside(part) for key, part in value.items()}
            if isinstance(value, list):
                return [inside(part) for part in value]
            return one(value) if isinstance(value, str) else value

        def one(value: str) -> Any:
            if value[:1] in "{[":
                with contextlib.suppress(ValueError):
                    return inside(json.loads(value))
            path = Path(value)
            if len(value) > 2000 or not path.is_absolute():
                return value
            place = path if path.is_dir() else path.parent
            if place.is_dir() and place not in places:
                places.append(place)
            number = places.index(place) if place in places else None
            if not path.is_file():
                return [number, "" if path.is_dir() else path.name]
            if path.suffix == ".json":
                return [number, inside(json.loads(path.read_text(encoding="utf-8-sig")))]
            return [number, hashlib.sha256(path.read_bytes()).hexdigest()]

        return one(text)

    # ---------------------------------------------------------------- the network

    async def _web(self, transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        host = request.url.host.partition(".")[0]
        if host not in ("words", "pictures"):
            raise AssertionError(f"no stand-in for the address {request.url}")
        body = await request.aread()
        verdict = self._ask("model", json.loads(body)) if host == "words" else self._ask("picture")
        if verdict == "hold":
            address = httpx.URL(f"http://127.0.0.1:{self._silent.getsockname()[1]}/")
            return await self._transport(transport, httpx.Request("GET", address, extensions=request.extensions))
        if verdict != "pass":
            status, said = (503, BROKE) if verdict == "fail" else (401, REFUSED)
            return httpx.Response(status, json={"error": {"message": said}}, request=request)
        if host == "pictures":
            # What parts the pictures from the words in a request is another random word each time.
            parting = request.headers.get("content-type", "").rpartition("boundary=")[2].encode()
            data = [{"b64_json": base64.b64encode(self.draw(body.replace(parting, b"").decode("utf-8", "replace"))).decode()}]
            return httpx.Response(200, json={"data": data}, request=request)
        asked, = [m["content"] for m in json.loads(body)["messages"] if m["role"] == "user"]
        text = asked if isinstance(asked, str) else asked[0]["text"]  # then come its pictures, each with its name
        answer = self.model(text)
        answer = answer if isinstance(answer, str) else json.dumps(answer)
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}, request=request)

    # ---------------------------------------------------------------- the app window and the browser

    def _command(self, store: Store, ident: str, command: dict[str, Any], **how: Any) -> Any:
        if how.get("provider"):
            return self._submit(store, ident, command, **how)
        verdict = "pass" if turn_work.CURRENT.get() else self._ask("window", command)  # a tool of an agent is not what the step asks
        job = self._submit(store, ident, command, **how)
        if verdict != "hold":
            while (taken := store.claim("window"))["id"] != ident:  # from before the app was killed
                store.ack(taken["id"], "window", taken["lease"], self.window(taken["command"], taken["id"]))
            answer = self.window(command, ident) if verdict == "pass" else {"ok": False, "error": BROKE if verdict == "fail" else REFUSED}
            store.ack(ident, "window", taken["lease"], answer)
            job = store.job(ident)
        return job

    def _opened(self, worker: headless._Worker, script: Path) -> FakePage:
        if not isinstance(worker.browser, FakeBrowser) or not worker.browser.is_connected():
            worker.close()  # an earlier test has left a real one, which stays open for a while
            worker.browser = FakeBrowser(subprocess.Popen(LISTENS, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            self.browsers.append(worker.browser)
        process = worker.browser.process
        worker.process = (process.pid, procs.creation_time(process.pid))
        return FakePage(self, script, process)


def _files(folder: Path) -> Iterator[Path]:
    for path in folder.rglob("*"):
        if path.is_file() and not any(part.startswith(("as-b-", "as-c-", "as-s-")) for part in path.relative_to(folder).parts):
            yield path


class Session:
    """One start of the agent program: what it was told, where it works, and the turn its tools belong to."""

    def __init__(self, world: World, cmd: list[str], how: dict[str, Any]):
        self.world, self.store, self.how = world, world.store, how
        self.dir = Path(how["cwd"])
        self.told = (how.get("stdin_bytes") or b"").decode("utf-8") or max(cmd, key=len)
        env = how.get("env") or {}
        self.scope = env.get("ASSETSTUDIO_MCP_SCOPE", "")
        settings = [text for part in cmd if (path := Path(part)).suffix == ".json" and path.is_file() for text in [path.read_text(encoding="utf-8")]]
        turn = re.search(r"[?&]turn=(\w+)", "\n".join([env.get("ASSETSTUDIO_MCP_URL", ""), *settings]))
        self.turn = turn[1] if turn else ""
        self.kind = self.scope or "question"

    def run(self) -> tuple[int, bytes, bytes, bool]:
        with turn_work.use(self.turn):  # as mcp_compact does around every tool call of the turn
            said = self.world.agent(self)
        out = json.dumps({"type": "result", "result": said if isinstance(said, str) else json.dumps(said)}) + "\n"
        if self.how.get("on_stdout_line"):
            self.how["on_stdout_line"](out)
        return 0, out.encode(), b"", False


    def start_a_tool(self) -> tuple[int, float]:
        """A tool of this session runs a program, in the app and beside the session, as the MCP server does it."""
        told = self.dir / f"tool-{uuid.uuid4().hex}"
        code = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(3000)"

        def tool() -> None:
            with contextlib.suppress(Cancelled), turn_work.use(self.turn), procs.tool(str(self.dir)):
                self.world._program([sys.executable, "-S", "-c", code, str(told)], cwd=self.dir, timeout=3000)

        threading.Thread(target=tool, daemon=True).start()
        pid = int(until(lambda: told.is_file() and told.read_text(), 20, "the tool does not start"))
        return pid, procs.creation_time(pid)


# ------------------------------------------------------------------ a run and what came of it


@dataclass(frozen=True)
class Flow:
    """One way through a workflow. `answers` sets up the outside, `begin` fills the library and gives the input."""

    name: str
    workflow: str
    kind: RunKind  # what its input asks for: something new, a change of what is marked, or handing over what is there
    begin: Callable[[World], dict[str, Any]]
    answers: Callable[[World], None]
    stops: dict[str, bool] = field(default_factory=dict)  # steps that ask the person
    decide: Callable[[dict[str, Any]], dict[str, Any]] = lambda request: {"action": "approve"}  # what the person answers
    needs_blender: bool = False


_NOISE = (
    (re.compile(r"\b[a-z0-9_]+-\d{10}-[0-9a-f]{20}\b"), "<run>"),
    (re.compile(r"\b(turn|task|model|vfx|scene|ui)_[0-9a-f]{8,}(_\d+)?\b"), r"<\1>"),
    (re.compile(r"\b(?:[0-9a-f]{32}|[0-9a-f]{24}|[0-9a-f]{16})\b"), "<id>"),
    (re.compile(r"\bglb-[0-9a-f]{64}\b"), "<asset>"),  # the name of a file is its content, where the library lies among it
    (re.compile(r"_\d{8}_\d{6}_[0-9a-f]{6}\b"), "_<time>"),
    (re.compile(r"(?<=-)[0-9a-f]{6}(?=[/\\])"), "<id>"),
    (re.compile(r"(?<=[/\\]workflow_open[/\\])\d+-[\d.]+"), "<process>"),
    (re.compile(r"(?<=[/\\])tmp\w{8}(?=[/\\])"), "<folder>"),  # as Python names one
    (re.compile(r"(?<=[/\\]question_)\w{8}\b"), "<folder>"),  # where the files of a question lie (core_daemon/ai/answer.py)
    (re.compile(r"(?<=_)[0-9a-f]{8}(?=[/\\])"), "<id>"),  # the folder of a scene in a project, by the id of the scene
    (re.compile(r"(?<=[/\\])\d+\b"), "#"),
)
_TIMES = {"at", "seconds", "createdAt", "updatedAt", "created_at", "updated_at", "elapsed", "durationMs", "timeMet", "met", "group", "folder", "cached"}


def _screen_content(value: dict[str, Any]) -> dict[str, Any]:
    """Compare the exact picture and presentation time of every frame. WebM allocates random track IDs."""
    import cv2

    clip = value["clip"]
    src = Path(clip["src"])
    assert not src.is_absolute() and ".." not in src.parts
    if "files" in value:
        files = value["files"]
        name, = [name for name in files if Path(name).parts[-len(src.parts):] == src.parts]
        path = Path(name)
        assert files[name] == value["screenSha256"]
    else:
        # The model review holds an absolute MP4 path and the screening WebM's run-relative path.
        folder = Path(value["videoPath"]).parent
        assert src.parent.parts and folder.parts[-len(src.parent.parts):] == src.parent.parts
        path = folder / src.name
    assert value["screenSha256"] == file_digest(path)
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened() and capture.get(cv2.CAP_PROP_FPS) == clip["fps"]
        codec = capture.get(cv2.CAP_PROP_FOURCC)
        frames = []
        while True:
            ok, pixels = capture.read()
            if not ok:
                break
            frames.append((capture.get(cv2.CAP_PROP_POS_MSEC), pixels.shape, str(pixels.dtype),
                           hashlib.sha256(pixels.tobytes()).hexdigest()))
        assert len(frames) == clip["count"] > 0
    finally:
        capture.release()
    digest = hashlib.sha256(json.dumps([codec, clip["fps"], frames]).encode()).hexdigest()
    return {**value, **({"files": {**files, name: digest}} if "files" in value else {}), "screenSha256": digest}


def _model_receipt(row, node, state, world):
    """Prove the original session, drawing and files, then compare content across independent run folders."""
    from types import SimpleNamespace

    from core_daemon.workflow.model3d import build_choices, part_views

    if node in ("sample_materials", "study_samples"):
        from core_daemon import material_center, material_nodes, material_tiles
        from core_daemon.workflow.model3d import material_line

        material_line.checked(world.store, state["sources"], state["palette"], state["versions"])
        # Separate runs have independent creation times and packed .blend snapshots. Prove every
        # file above, then compare the recipe, editable graph, swatch and actual compiler pixels.
        proofs = {}
        for binding in state["versions"].values():
            key = binding["version"]
            source = material_center.version(world.store, key)
            contents = {k: source[k] for k in ("name", "tile", "side", "swatch", "graph", "images", "keys")}
            contents["maps"] = {slot: source["files"][slot] for slot in material_tiles.CHANNELS}
            proofs[key] = material_nodes.digest(contents)
        return proofs
    if node == "shape" and (shape := state.get("shape")) and shape.get("selectedBuild"):
        folder = Path(shape["scriptPath"]).parent
        context = SimpleNamespace(run_id=row["run_id"], run_dir=world.store.root / "workflow_runs" / row["root_run_id"])
        owner = SimpleNamespace(component_id=state["component"]["id"], sheet=state["sheet"],
                                ctx=context, check_cancelled=lambda: None)
        receipt = build_choices._read(folder)
        assert receipt["binding"] == build_choices._context(owner, folder)
        key = shape["selectedBuild"]
        assert build_choices.selected_source(folder, key, owner.component_id) == shape["scriptSha256"]
        entry = receipt["trials"][key]
        build_choices._verify(world.store, owner, folder, entry)

        def content(data):
            # The uniquely named source, comparison and contour files were verified by their hashes above.
            return {k: content(v) for k, v in data.items() if k != "file"} if isinstance(data, dict) else data

        binding = {k: v for k, v in receipt["binding"].items() if k not in {"runId", "folder"}}
        # Keep the checked evidence visible in a replay diff. A restarted session may
        # have additional unselected trials before the very same chosen source.
        chosen = content(entry)
        version = chosen["geometryComparison"].pop("version")
        assert version == list(receipt["trials"]).index(key) + 1
        return {key: {"binding": binding, "chosen": chosen}}
    if node == "compare_views" and state.get("pairedReview"):
        report = part_views.verified_pair(state)
        assert state["report"] == report
        source = state["pairedReview"]
        part = {**state["part"], **{k: source[k] for k in ("review", "checks", "renders")}}
        evidence = part_views.observation_evidence(state, part, report)
        return {report["featureSha256"]: hashlib.sha256(json.dumps(plain(evidence, world), sort_keys=True).encode()).hexdigest()}
    return {}


def plain(value: Any, world: World, model_proofs=None) -> Any:
    """A result without what is another one in every run: where it lies, when it was made and what the run is called."""
    if isinstance(value, dict):
        if {"clip", "screenSha256"} <= value.keys() and ("files" in value or "videoPath" in value):
            value = _screen_content(value)
        if model_proofs is not None and world.website_model and (source := value.get("finishInput")):
            data = Path(source["glbPath"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == source["sha256"]
            digest = hashlib.sha256(world.website_model(data)).hexdigest()
            value = {**value, "finishInput": {**source, "sha256": digest}}
        return {plain(str(key), world): (model_proofs[part] if model_proofs and key in {"selectedBuild", "featureSha256"}
                                         and part in model_proofs else plain(part, world, model_proofs)) for key, part in value.items()
                if key not in _TIMES and not str(key).endswith("Seconds")}
    if isinstance(value, (list, tuple)):
        return [plain(part, world, model_proofs) for part in value]
    if isinstance(value, float):
        return round(value, 4)
    if not isinstance(value, str):
        return value
    if model_proofs and value in model_proofs and isinstance(model_proofs[value], str):
        return model_proofs[value]
    text = value.replace(str(world.folder), "<world>").replace(world.folder.as_posix(), "<world>")
    for pattern, name in _NOISE:
        text = pattern.sub(name, text)
    return text


class Run:
    """A run of a flow in a world, from the outside."""

    def __init__(self, world: World, flow: Flow, runtime: WorkflowRuntime, run_id: str):
        self.world, self.flow, self.runtime, self.id = world, flow, runtime, run_id
        self.trap = world.trap

    @classmethod
    def start(cls, world: World, flow: Flow, holds: Callable[[Place], bool] = lambda place: False, *, taken_up: str | None = None,
              meet: bool = False) -> Run:
        """A new run, or the run `taken_up` after the app was killed. `meet`: the first parts of a graph wait for each other."""
        given = {} if taken_up else flow.begin(world)
        assert taken_up or registry.get(flow.workflow).kind(given) == flow.kind, flow.name
        for one in world.around:
            one.__enter__()
        runtime = WorkflowRuntime(world.store, workers=8)
        world.trap.holds = holds
        world.trap.at_work = (lambda: len(runtime._active)) if meet else None
        if taken_up is None:
            policy = {"mode": "custom" if flow.stops else "auto", "stops": flow.stops}
            return cls(world, flow, runtime, runtime.start(flow.workflow, given, policy=policy)["run_id"])
        run = cls(world, flow, runtime, taken_up)
        runtime.startup()
        if not runtime._active and run.row()["status"] not in ("completed", "waiting_human"):
            runtime.recover(run.id)  # by hand, where it does not go on by itself
        return run

    def row(self, run_id: str | None = None) -> dict[str, Any]:
        return self.runtime.records.run(run_id or self.id)

    def tree(self) -> list[dict[str, Any]]:
        return self.runtime._latest_tree(self.row())

    def ahead(self, run_id: str) -> str | None:
        """The step a run stands before, as its checkpoints have it."""
        snap = self.runtime._graph(self.row(run_id)).get_state(self.runtime._config(run_id))
        return self.step_of(snap) if snap.next else None

    @staticmethod
    def step_of(snap: Any) -> str:
        return snap.next[0].removeprefix("gate_")

    def idle(self) -> bool:
        return not self.runtime._active

    def over(self) -> bool:
        """Whether the run has ended. The person answers what it asks meanwhile."""
        if self.row()["status"] in ENDED:
            return self.idle()
        for asked in self.runtime.records.pending_interrupts(self.id):
            response = self.flow.decide(asked["payload"])
            choices = asked["payload"].get("options")
            if choices:
                assert response["action"] in {c["action"] for c in choices}, (self.flow.name, asked["payload"]["title"], response)
            with contextlib.suppress(Problem):  # just stopped or answered
                self.runtime.resume(asked["run_id"], {"interruptId": asked["interrupt_id"], **response}, "app")
        return False

    def unused(self, row: dict[str, Any]) -> bool:
        """Whether it was started ahead and no step has taken it up, be it still linked to its start or let go."""
        return bool(registry.get(row["workflow_id"]).graphs[row["graph"]].started_by) and (
            row["parent_interrupt_id"] is None or self.runtime._ahead(row))

    def steps(self) -> dict[tuple[str, str, str], Any]:
        """What every step wrote the last time it ran, by graph, part and step. A part that was started ahead and that no step has
        asked for is left out, here and in `done`: it is stopped wherever it is when the run finds that it does without it."""
        found, proofs = {}, {}
        for row in self.tree():
            if self.unused(row):
                continue
            lineage = self.runtime._lineage(row)
            for before, after in zip(lineage, lineage[1:]):
                if before.next and before.next[0] != "__start__" and self.runtime._stepped(before, after):
                    old = self.runtime._values(row, before)
                    state = self.runtime._values(row, after)
                    node = before.next[0]
                    if row["workflow_id"] == "model_3d.standard" and node in {"shape", "compare_views", "sample_materials", "study_samples"}:
                        proofs.update(_model_receipt(row, node, state, self.world))
                    found[(row["graph"], row["child_key"] or "", node)] = {
                        key: value for key, value in state.items() if old.get(key) != value
                    }
        return {step: plain(changed, self.world, proofs) for step, changed in found.items()}

    def finished(self) -> list[tuple[str, str]]:
        """(run, step) of everything that is done or waits for its parts, the first one first."""
        found = []
        for row in self.tree():
            lineage = self.runtime._lineage(row)
            for before, after in zip(lineage, lineage[1:]):
                if before.next and before.next[0] != "__start__" and self.runtime._stepped(before, after):
                    found.append((after.created_at, row["run_id"], before.next[0]))
            if lineage and lineage[-1].tasks:
                found.append((lineage[-1].created_at, row["run_id"], lineage[-1].next[0]))
        return [(run_id, node) for _, run_id, node in sorted(found) if not node.startswith("gate_")]

    def done(self) -> Counter[tuple[str, str, str]]:
        """How often each step has been saved, by graph, part and step."""
        parts = {row["run_id"]: (row["graph"], row["child_key"] or "") for row in self.runtime.records.runs(limit=10_000, parents_only=False)
                 if not self.unused(row)}
        return Counter((*parts[event["run_id"]], event["node_id"]) for event in self.runtime.records.events(self.id, 0, 1_000_000)
                       if event["kind"] == "node_done" and event["run_id"] in parts)

    def unsaved(self) -> Counter[tuple[str, str, str]]:
        """Steps that said they are done, and whose result is not in the saved state yet."""
        saved = Counter((row["graph"], row["child_key"] or "", before.next[0]) for row in self.tree() for lineage in [self.runtime._lineage(row)]
                        for before, after in zip(lineage, lineage[1:]) if before.next and self.runtime._stepped(before, after))
        return self.done() - saved

    def library(self) -> dict[str, int]:
        """How much the person has now."""
        return {"assets": len(self.world.store.list_assets()), "sounds": sounds.count(self.world.store)}

    def ended_well(self) -> None:
        row = self.row()
        assert row["status"] == "completed", f"{self.flow.name}: {row['status']} at {row['current_node']}: {row['error']}"
        assert not self.trap.lost, f"asked for on a thread that does not know its run: {set(self.trap.lost)}"

    def close(self) -> None:
        self.world.let_go()
        self.runtime.close()
        self.world.close()


# ------------------------------------------------------------------ a run nobody disturbs


@dataclass
class Reference:
    """What a flow comes to when nothing happens to it."""

    places: list[Place]  # where its steps ask the outside, or begin when they ask nobody
    results: dict[tuple[str, str, str], Any]
    done: Counter[tuple[str, str, str]]
    library: dict[str, int]
    met: set[str]  # the graphs whose parts were at work side by side
    named: dict[str, Any] | None  # what a request for a change of the result is prepared to, for a workflow with a target
    calls: dict[tuple[str, str, str], list[Counter[str]]]  # each visit to the same step of the same child

    @property
    def steps(self) -> set[tuple[str, str]]:
        return {(place.graph, place.node) for place in self.places}

    @classmethod
    def of(cls, flow: Flow, folder: Path, replays: Path) -> Reference:
        with pytest.MonkeyPatch.context() as patch:
            world = World(folder, patch, replays)
            flow.answers(world)
            run = Run.start(world, flow, meet=True)
            try:
                until(run.over, 600, flow.name)
                run.ended_well()
                places = list(dict.fromkeys(asked.place for asked in world.trap.known))
                asks = {(place.graph, place.node) for place in places if place.what != BEGIN}
                target, result = registry.get(flow.workflow).target, run.row()["output"]["digest"].get("resultId")
                named = {"prompt": "another colour", "context": workshop_steps.edit_context(target, result)} if target and result else None
                calls = {}
                for row in run.tree():
                    own = (a for a in world.trap.known if a.run_id == row["run_id"])
                    for node, turn in itertools.groupby(own, lambda a: a.place.node):
                        key = (row["graph"], row["child_key"] or "", node)
                        calls.setdefault(key, []).append(_requests(turn))
                return cls([place for place in places if place.what != BEGIN or (place.graph, place.node) not in asks],
                           run.steps(), run.done(), run.library(), world.trap.met,
                           named and registry.get(flow.workflow).prepare(world.store, named), calls)
            finally:
                run.close()


def _requests(turn) -> Counter[str]:
    ordinary: Counter[str] = Counter()
    seen: set[str] = set()
    for asked in turn:
        if asked.restore is not None:
            assert asked.place.what == "window"
            command = json.loads(asked.question)
            assert command["target"] == asked.restore
            if command["type"] == "workspace.read":
                seen.add(asked.restore)
            else:
                assert command["type"] == "history.checkout" and asked.restore in seen
                assert command["revisionId"] != command["expectedRevision"]
                seen.remove(asked.restore)
        elif asked.place.what != BEGIN:
            ordinary[asked.place.what] += 1
    return ordinary


def differences(want: dict[Any, Any], have: dict[Any, Any]) -> str:
    """The first steps that came to something else."""
    found = []
    for step in sorted(want.keys() | have.keys()):
        if want.get(step) != have.get(step):
            one, two = (json.dumps(side.get(step), sort_keys=True, ensure_ascii=False) for side in (want, have))
            at = max(0, next((i for i, (a, b) in enumerate(zip(one, two)) if a != b), min(len(one), len(two))) - 60)
            found.append(f"{step}: {one[at:at + 200]}\n    instead: {two[at:at + 200]}")
    return "\n".join(found[:5])


# ------------------------------------------------------------------ the checks


Broken = dict[tuple[str, str, str, str], str]  # (graph, step, what it asked for, check) -> what went wrong
HANGS_UP = 20.0  # seconds in which a stopped step has to end. What stands in for the outside never ends by itself


class Walk:
    """Leads a run from place to place. At each it is stopped, breaks down and is refused, and goes on every time; every step
    is done a second time as soon as it is done."""

    def __init__(self, run: Run, places: list[Place], hopeless: Callable[[Place], bool] = lambda place: False):
        self.run, self.trap, self.places, self.hopeless = run, run.trap, places, hopeless
        self.steps = {(place.graph, place.node) for place in places}
        self.passed: set[Place] = set()
        self.redone: set[tuple[str, str]] = set()
        self.broken: Broken = {}
        self.replayed: list[tuple[tuple[str, str, str], int, Counter[str]]] = []
        self.results: dict[tuple[str, str, str], Any] = {}  # what the steps came to after all of it

    def note(self, place: Place, check: str, wrong: str) -> None:
        self.broken.setdefault((place.graph, place.node, place.what, check), wrong)

    # ---------------------------------------------------------------- moving

    def next(self, here: Callable[[Visit], bool] = lambda visit: True) -> Visit | None:
        """The step that waits for a verdict. None when the run has ended."""
        def look() -> Any:
            with self.trap.changed:
                visit = next((visit for visit in self.trap.waiting
                              if visit.verdict is None and self.trap.holds(visit.place) and here(visit)), None)
            return visit or ("ended" if self.run.over() else None)

        try:
            found = until(look, 120)
        except AssertionError:
            rows = [(row["run_id"], row["status"], row["current_node"], row["error"]) for row in self.run.tree()]
            raise AssertionError(f"{self.run.flow.name}: nobody comes. Waiting: {self.trap.waiting}. Runs: {rows}") from None
        return None if found == "ended" else found

    def back(self, visit: Visit) -> Visit:
        """The same step, there again. A part that was made anew has another name."""
        def here(other: Visit) -> bool:
            if other.place != visit.place:
                return False
            if other.run_id == visit.run_id:
                return True
            previous = next((row for row in self.run.tree() if row["run_id"] == visit.run_id), None)
            # latest_children still displays a cancelled part dropped by rollback.
            # A missing wait link, not cancellation itself, means it cannot come back.
            if previous is None or (previous["parent_run_id"] and previous["parent_interrupt_id"] is None):
                return True
            if visit.place.what.startswith("page"):  # there is one browser, and the step waits until the part beside it is done with it
                self.trap.answer(other, "pass")
            return False

        again = self.next(here)
        assert again is not None, f"{visit.place}: the run ended as {self.run.row()['status']} without coming by again: {self.run.row()['error']}"
        return again

    def go(self) -> None:
        self.trap.holds = lambda place: place in self.places and place not in self.passed
        self.run.world.tools_run = True
        while visit := self.next():
            visit = self.redo(visit)
            visit = self.stop(visit)
            visit = self.fail(visit, "fail", BROKE)
            if visit.place.what.startswith(("model", "picture", "agent")):
                visit = self.fail(visit, "refuse", REFUSED)
            elif visit.place.what.startswith((BEGIN, "page")):
                visit = self.passes(visit)
            self.passed.add(visit.place)
            self.trap.answer(visit, "pass")
        self.redo(None)
        self.run.ended_well()
        self.results = self.run.steps()
        if not self.run.flow.needs_blender:
            self.all_again()

    # ---------------------------------------------------------------- doing a step again

    def redo(self, visit: Visit | None) -> Visit | None:
        """Every step that is done by now is done again, once each, and the run comes back to where it was."""
        graphs = {row["run_id"]: row["graph"] for row in self.run.tree()}
        # Rollback by node takes its latest occurrence in the current checkpoint lineage.
        # The undisturbed run can have more rounds ahead of the one being replayed.
        for (run_id, node), occurrences in Counter(reversed(self.run.finished())).items():
            if (graphs[run_id], node) in self.redone or (graphs[run_id], node) not in self.steps:
                continue
            if visit and (run_id, node) == (visit.run_id, visit.place.node):
                continue  # sent back to it by a later step, it is at work again: its turn comes when it is done
            if self.run.row(run_id)["graph"] != "main" and run_id not in {row["run_id"] for row in self.run.tree()}:
                continue  # replaced by the step above, done again just now
            self.redone.add((graphs[run_id], node))
            if visit:
                self.halt(visit.place)
            started = self.again(run_id, node)
            if visit:
                visit = self.back(visit)
            else:
                late = self.next()
                assert late is None, f"{node} of {run_id} done again: {late} was never met before the run had ended"
            until(lambda: self.run.row(run_id)["status"] not in ("queued", "running") or any(
                asked.run_id == run_id and asked.place.node != node for asked in self.trap.known[started:]), 120, f"{node} of {run_id} does not end")
            self.asked_again(run_id, node, started, visit_index=occurrences - 1)
        return visit

    def again(self, run_id: str, node: str, **where: str) -> int:
        """Go back to the step, or to `checkpoint_id`, and wait until it is at work. Returns how much had been asked before."""
        run = self.run
        above = run.row(run_id)["parent_run_id"]
        others = {row["run_id"]: row["output"] for row in run.tree()
                  if above and row["parent_run_id"] == above and row["run_id"] != run_id and row["status"] == "completed"}
        started = len(self.trap.known)
        run.runtime.rollback(run_id, **(where or {"node_id": node}))
        if run.row()["status"] == "cancelled":  # the part went on alone
            run.runtime.recover(run.id)
        until(lambda: any((asked.run_id, asked.place.node) == (run_id, node) for asked in self.trap.known[started:]), 60,
              f"{node} of {run_id} is not done again")
        for other, output in others.items():
            if (row := run.row(other))["status"] != "completed" or row["output"] != output:
                self.note(self._place(run_id, node), "redo", f"{other} beside it is not as it was")
        return started

    def _place(self, run_id: str, node: str) -> Place:
        return next(asked.place for asked in self.trap.known if (asked.run_id, asked.place.node) == (run_id, node))

    def asked_again(self, run_id: str, node: str, started: int, *, visit_index: int, prior: int = -1, begins: bool = True) -> None:
        """Compare questions with the actual attempt being replayed. Count calls against the corresponding
        visit in the clean run, which has neither our rollbacks nor any of their discarded history."""
        turns = self.turns(self.trap.known[:started], run_id, node)[prior], self.turns(self.trap.known[started:], run_id, node)[0]
        row = self.run.row(run_id)
        if not self.run.unused(row):  # the undisturbed run stopped that one somewhere else
            self.replayed.append(((row["graph"], row["child_key"] or "", node), visit_index, _requests(turns[1])))
        first, second = ({asked.place.what: asked for asked in reversed(turn)} for turn in turns)
        for what, asked in first.items():
            if what not in second:
                # An explicit retry can consult the agent about the failure. The ordinary
                # redo must still match the undisturbed run, checked in compare().
                if any(a.place.what == what and not a.retry for a in turns[0]):
                    self.note(asked.place, "redo", "not asked for again")
            elif second[what].question != asked.question:
                self.note(asked.place, "redo", f"asks for something else: {differences({0: asked.question}, {0: second[what].question})}")
        # What it asks for last is its work: before that it puts back what it found.
        if begins and turns[0][-1].open != turns[1][-1].open:
            self.note(second[BEGIN].place, "redo", "works on what the first try left in the work that is open")

    @staticmethod
    def turns(known: list[Asked], run_id: str, node: str) -> list[list[Asked]]:
        """What the step asked each time the run was at it, all tries together."""
        own = itertools.groupby((asked for asked in known if asked.run_id == run_id), lambda asked: asked.place.node)
        return [turn for at, turn in ((at, list(turn)) for at, turn in own) if at == node]

    def all_again(self) -> None:
        """The whole run once more, from its first step."""
        steps = [step for step in dict.fromkeys(self.run.finished()) if step[0] == self.run.id]
        begin = next(snap for snap in self.run.runtime._lineage(self.run.row()) if snap.next and self.run.step_of(snap) == steps[0][1])
        started = self.again(*steps[0], checkpoint_id=begin.checkpoint_id)
        assert self.next() is None
        self.run.ended_well()
        for step in steps:
            self.asked_again(*step, started, visit_index=0, prior=0, begins=step == steps[0])

    def compare(self, reference: Reference) -> None:
        """After all of it, every step has come to the same as in a run nobody disturbed."""
        for key, time, calls in self.replayed:
            graph, _, node = key
            expected = reference.calls[key][time]
            for what in calls.keys() | expected.keys():
                if calls[what] != expected[what]:
                    self.note(Place(graph, node, what), "redo",
                              f"asked {calls[what]} times, the undisturbed step asked {expected[what]} times")
        for step in reference.results.keys() | self.results.keys():
            if wrong := differences({step: reference.results.get(step)}, {step: self.results.get(step)}):
                graph, _, node = step
                self.note(next(place for place in reference.places if (place.graph, place.node) == (graph, node.removeprefix("gate_"))), "result", wrong)

    # ---------------------------------------------------------------- stopping it

    def wait_idle(self, seconds: float) -> bool:
        with contextlib.suppress(AssertionError):
            return until(self.run.idle, seconds)
        return False

    def halt(self, place: Place) -> None:
        self.run.runtime.cancel(self.run.id)
        assert self.wait_idle(60), f"{place} never ends"

    def stop(self, visit: Visit) -> Visit:
        run, place = self.run, visit.place
        self.trap.answer(visit, "hold")
        wait_for_program(run, place)
        started = run.runtime.records.procs()
        run.runtime.cancel(run.id)
        allowed = 3 if self.hopeless(place) else HANGS_UP
        if not self.wait_idle(allowed):
            self.note(place, "stop", f"still at work {allowed:g} s after the stop")
            self.run.world.let_go()
            assert self.wait_idle(60), f"{place} never ends"
        if left := [row["name"] for row in started if procs.same_process(row["pid"], row["started"])]:
            self.note(place, "stop", f"still running: {left}")
        if (status := run.row(visit.run_id)["status"]) != "cancelled":
            self.note(place, "stop", f"the run is {status}")
        if run.world.end_tools():
            self.note(place, "tools", "the program of a tool is still running after the stop")
        self.at_step(visit, "stop")
        run.runtime.recover(run.id)
        return self.back(visit)

    def at_step(self, visit: Visit, check: str) -> None:
        if (ahead := self.run.ahead(visit.run_id)) != visit.place.node:
            self.note(visit.place, check, f"the run stands before {ahead}")

    # ---------------------------------------------------------------- failing

    def fail(self, visit: Visit, verdict: str, words: str) -> Visit:
        """Every try ends like this, until the run has given up."""
        run, place = self.run, visit.place
        before = self.trap.times(visit)
        self.trap.verdicts[visit.run_id, place] = verdict
        self.trap.answer(visit, verdict)

        def settled() -> str | None:
            status = run.row(visit.run_id)["status"]
            if status in ENDED and visit.run_id not in run.runtime._active:
                return status
            if status == "waiting_human" and self.asked(visit.run_id):
                return "asked"
            with self.trap.changed:
                others = [other for other in self.trap.waiting if other.run_id == visit.run_id and other.verdict is None and self.trap.holds(other.place)]
            for other in others:
                if other.place.node != place.node or other.thread == visit.thread:
                    return "went on"
                self.trap.answer(other, "pass")  # what the step asks for beside this
            return None

        became = until(settled, 90, f"{place}: nothing comes of it")
        tries = self.trap.times(visit) - before + 1
        del self.trap.verdicts[visit.run_id, place]
        error = run.row(visit.run_id)["error"] or ""
        if became == "asked":
            error = json.dumps([asked["payload"] for asked in self.asked(visit.run_id)], ensure_ascii=False)
        elif became != "failed":
            self.note(place, verdict, f"the run {became}" + ("" if self.told(words) else ", and nobody is told"))
            self.halt(place)
            run.runtime.rollback(visit.run_id, node_id=place.node)
            if visit.run_id != run.id:
                run.runtime.recover(run.id)
            return self.back(visit)
        if words not in error:
            self.note(place, verdict, f"the reason is not shown: {error[:200]}")
        if tries != (expected := {"refuse": 1, "passes": 2}.get(verdict, tries)):  # `passes` comes here with the second of three
            self.note(place, verdict, f"asked {tries} times and not {expected}")
        if became == "asked":  # the person has it done again
            return self.back(visit)
        self.at_step(visit, verdict)
        if visit.run_id != run.id and run.row()["status"] != "waiting_children":
            self.halt(place)  # the whole run went on without this part
        try:
            run.runtime.recover(visit.run_id)
        except Problem as exc:
            if exc.code != "WORKFLOW_RUN_BUSY":
                raise
            self.halt(place)  # it was still waiting just now
            run.runtime.recover(visit.run_id)
        if run.row()["status"] == "cancelled":  # the part was started ahead of its wait, and the steps beside it were halted above
            run.runtime.recover(run.id)
        return self.back(visit)

    def passes(self, visit: Visit) -> Visit:
        """A failure that goes away by itself is no failure of the run: the step is done again, and only the third time is the last."""
        run_id, place = visit.run_id, visit.place
        self.trap.answer(visit, "passes")
        visit = self.back(visit)
        if self.run.row(run_id)["status"] != "running" or not self.told(BROKE):
            self.note(place, "passes", "nobody is told why it takes longer")
        return self.fail(visit, "passes", BROKE)

    def asked(self, run_id: str) -> list[dict[str, Any]]:
        return [asked for asked in self.run.runtime.records.pending_interrupts(self.run.id) if asked["run_id"] == run_id]

    def told(self, words: str) -> bool:
        """Whether a person can read it somewhere: in the log, in a doubt or in the result."""
        return any(words in json.dumps(event["payload"], ensure_ascii=False) for event in self.run.runtime.records.events(self.run.id, 0, 100_000))


def wait_for_program(run: Run, place: Place) -> None:
    """Until the step really waits for the outside."""
    if place.what.startswith(("agent", "blender", "script")):
        until(run.runtime.records.procs, 20, f"{place}: no program was started")
    time.sleep(0.1)


# ------------------------------------------------------------------ the app is killed


PROCESSES = multiprocessing.get_context("spawn" if os.name == "nt" else "forkserver")


class _Ending:
    """Whether the app is about to be killed. A step beside the place says that it is done a moment before it is saved. Killed in between, it
    is rightly done again, which would look like a step that forgot what it did: from now on none gets as far as saying it."""

    def __init__(self) -> None:
        self.lock, self.over = threading.Lock(), False


def _no_step_ends_after() -> _Ending:
    ending, emit = _Ending(), RunCtx.emit

    def told(ctx: RunCtx, kind: str, *rest: Any, **more: Any) -> Any:
        if kind != "node_done":
            return emit(ctx, kind, *rest, **more)
        with ending.lock:
            if not ending.over:
                return emit(ctx, kind, *rest, **more)
        threading.Event().wait()

    RunCtx.emit = told  # type: ignore[method-assign]
    return ending


def _life(flows: str, flow_name: str, folder: Path, replays: Path, places: list[Place], passed: list[Place], run_id: str | None, link: Any) -> None:
    """One life of the app. It goes on with the run until that comes to a place where the app has not been killed yet."""
    flow = importlib.import_module(flows).FLOWS[flow_name]
    try:
        world = World(folder, pytest.MonkeyPatch(), replays)
        flow.answers(world)
        ending = _no_step_ends_after()
        run = Run.start(world, flow, lambda place: place in places and place not in passed, taken_up=run_id)
        link.send(("run", run.id, []))
        while not run.over():
            with world.trap.changed:
                visit = next(iter(world.trap.waiting), None)
            if visit:
                world.trap.answer(visit, "hold")
                wait_for_program(run, visit.place)
                with ending.lock:
                    ending.over = True
                until(lambda: not run.unsaved(), 20, f"{visit.place}: a step beside it is not saved")
                link.send(("at", visit.place, [(row["pid"], row["started"]) for row in run.runtime.records.procs()]))
                threading.Event().wait()
            time.sleep(0.03)
        run.ended_well()
        result = run.steps(), run.done(), run.library()
        run.close()
        link.send(("ended", result, []))
    except BaseException:
        link.send(("broke", traceback.format_exc(), []))


def killed_everywhere(flow: Flow, places: list[Place], folder: Path, replays: Path, flows: str = "every_step_flows") -> tuple[Any, Counter, dict[str, int], Broken]:
    """The app is killed at each of the places and started again. What the run came to, how often each step was saved, how much
    is in the library, and what was wrong. `flows`: the module that has the flow in its `FLOWS`."""
    passed: list[Place] = []
    broken: Broken = {}
    run_id, left = None, []
    os.environ["PYTHONPATH"], before = os.pathsep.join(map(str, (*FOLDERS, ROOT))), os.environ.get("PYTHONPATH")
    PROCESSES.set_forkserver_preload([flows]) if os.name != "nt" else None
    try:
        while True:
            link, other = PROCESSES.Pipe()
            life = PROCESSES.Process(target=_life, args=(flows, flow.name, folder, replays, places, passed, run_id, other), daemon=True)
            life.start()
            other.close()
            try:
                kind, said, programs = "run", None, []
                while kind == "run":
                    assert link.poll(180), f"{flow.name}: nothing happens after it was killed at {passed[-1:]}"
                    kind, said, programs = link.recv()
                    run_id = said if kind == "run" else run_id
            finally:
                life.kill()
                life.join()
                link.close()
                running = [program for program in left if procs.same_process(*program)]
                for pid, _ in running:
                    os.kill(pid, signal.SIGTERM)
                left = programs
            assert kind != "broke", f"{flow.name}, killed at {passed[-1:]}: {said}"
            if running:
                broken.setdefault((passed[-1].graph, passed[-1].node, passed[-1].what, "kill"), "its program is still running after the restart")
            if kind == "ended":
                return *said, broken
            passed.append(said)
    finally:
        for program in left:
            if procs.same_process(*program):
                os.kill(program[0], signal.SIGTERM)
        os.environ.pop("PYTHONPATH") if before is None else os.environ.update(PYTHONPATH=before)
