"""A small demo workflow for the runtime tests, and the driver that runs it in a separate process (so that a test can
kill that process for real).

Every node appends a line to the counter file (`WF_COUNTER`), so a test can count real executions. Control through
environment variables, all optional:
  WF_HOLD        node name: the first execution of that node (per process) stops there until it is killed
  WF_HOLD_DIR    where the `<name>.held` marker is written when a hold starts
  WF_PROVIDER    file standing for the paid provider: one line per accepted task
  WF_SLOW_PROC   seconds the `grind` node's child process runs (default: ends at once)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from operator import add
from pathlib import Path
from typing import Annotated, Any, Callable, Iterator, TypedDict

import pytest
from places import ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core_daemon import run_program  # noqa: E402
from core_daemon.workflow import gates, registry  # noqa: E402
from core_daemon.workflow.types import (  # noqa: E402
    ChildSpec, GraphSpec, NodeSpec, StageSpec, WorkflowDefinition,
)

DOMAIN = "demo"
WORKFLOW = "demo.standard"
MAIN_NODES = ("plan", "spawn", "assemble", "submit", "collect", "grind", "deliver")
CHILD_NODES = ("draw", "check", "fin")
HOLD_POINTS = (*MAIN_NODES, "submit_accept", *CHILD_NODES)
# In-process tests put callables here to pause or observe a node: hooks[node](run_id).
hooks: dict[str, Callable[[str], None]] = {}
_appending = threading.Lock()  # Windows appends in two steps: parts that write at the same moment would overwrite each other's line


class MainState(TypedDict, total=False):
    login: bool
    trail: Annotated[list[str], add]
    parts: list[dict[str, Any]]
    job: str
    result: str


class PartState(TypedDict, total=False):
    name: str
    login: bool
    trail: Annotated[list[str], add]


def _append(path: str, line: str) -> None:
    with _appending:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        try:
            os.write(fd, (line + "\n").encode())
        finally:
            os.close(fd)


def bump(node: str, event: str = "run") -> None:
    path = os.environ.get("WF_COUNTER")
    if path:
        _append(path, f"{gates.context().run_id}|{node}|{event}")


def counts(path: Path, event: str = "run") -> dict[tuple[str, str], int]:
    found: dict[tuple[str, str], int] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            run_id, node, kind = line.split("|")
            if kind == event:
                found[(run_id, node)] = found.get((run_id, node), 0) + 1
    return found


def node_counts(path: Path, event: str = "run") -> dict[str, int]:
    """Executions per node name over all runs."""
    total: dict[str, int] = {}
    for (_, node), count in counts(path, event).items():
        total[node] = total.get(node, 0) + count
    return total


def hold(name: str) -> None:
    hook = hooks.get(name)
    if hook is not None:
        hook(gates.context().run_id)
    if os.environ.get("WF_HOLD") != name:
        return
    try:  # two parts may come here at the same moment: one is held, the other goes on
        (Path(os.environ["WF_HOLD_DIR"]) / f"{name}.held").open("x").close()
    except FileExistsError:
        return
    time.sleep(120)


def _node(name: str, extra: Callable[[dict], dict] | None = None) -> Callable[[dict], dict]:
    def run(state: dict) -> dict:
        bump(name)
        hold(name)
        update = extra(state) if extra else {}
        return {"trail": [name], **update}

    return run


def _review(kind: str, title: str) -> Callable[[dict], dict]:
    def review(state: dict) -> dict:
        return {
            "kind": kind, "title": title, "summary": title, "items": [], "assetId": None,
            "options": [{"action": "approve", "label": "ok", "style": "primary"}],
        }

    return review


def _spawn(state: dict) -> dict:
    hold("spawn")
    results = gates.wait_children([
        ChildSpec(graph="part", key="a", title="part a", input={"name": "a", "login": False}),
        ChildSpec(graph="part", key="b", title="part b", input={"name": "b", "login": bool(state.get("login"))}),
    ])
    bump("spawn")
    return {"trail": ["spawn"], "parts": results}


def _assemble(state: dict) -> dict:
    ctx = gates.context()
    bump("assemble")
    hold("assemble")
    ctx.spend("tokens", 10)
    return {"trail": ["assemble"]}


def provider_tasks() -> list[str]:
    path = os.environ.get("WF_PROVIDER")
    return Path(path).read_text().splitlines() if path and Path(path).is_file() else []


def _provider_submit(run_id: str) -> str:
    path = os.environ["WF_PROVIDER"]
    job = f"job-{len(provider_tasks()) + 1}"
    _append(path, f"{run_id}|{job}")
    hold("submit_accept")
    return job


def _lookup_task(run_id: str) -> str | None:
    for line in provider_tasks():
        owner, job = line.split("|")
        if owner == run_id:
            return job
    return None


def _submit(state: dict) -> dict:
    ctx = gates.context()
    bump("submit")
    hold("submit")
    try:
        job = ctx.once("submit", lambda: _provider_submit(ctx.run_id))
    except gates.Unsure:
        bump("submit", "unsure")
        job = _lookup_task(ctx.run_id)
        if job is None:
            job = _provider_submit(ctx.run_id)
        ctx.records.once_done(ctx.run_id, "submit", job)
    return {"trail": ["submit"], "job": job}


def _collect(state: dict) -> dict:
    bump("collect")
    hold("collect")
    return {"trail": ["collect"], "result": "done" if state.get("job") else "missing"}


def _grind(state: dict) -> dict:
    ctx = gates.context()
    bump("grind")
    hold("grind")
    seconds = float(os.environ.get("WF_SLOW_PROC", "0"))
    code, _, _, _ = run_program.run(
        [sys.executable, "-c", f"import time; time.sleep({seconds})"], cwd=ctx.new_dir(), timeout=seconds + 60,
    )
    if code != 0:
        raise RuntimeError(f"grind process ended with {code}")
    return {"trail": ["grind"]}


def _draw(state: dict) -> dict:
    hold("draw")
    if state.get("login"):
        gates.ask_person({
            "kind": "manual_action", "title": "login", "summary": "log in to the provider", "items": [],
            "assetId": None, "options": [{"action": "approve", "label": "done"}],
        })
    bump("draw")
    return {"trail": ["draw"]}


def _part_output(state: dict) -> dict:
    return {"name": state.get("name"), "trail": state.get("trail")}


def _main_graph() -> GraphSpec:
    nodes = (
        NodeSpec("plan", "Plan", "plan", fn=_node("plan"), review=_review("form_confirm", "plan"), next="spawn",
                 judge=lambda _state: {"action": "approve", "note": f"judged {gates.context().policy()['mode']}"}),
        NodeSpec("spawn", "Parts", "plan", fn=_spawn, next="assemble", hidden=True),
        NodeSpec("assemble", "Assemble", "build", by="ai", fn=_assemble, review=_review("gallery_review", "assemble"),
                 next="submit"),
        NodeSpec("submit", "Submit", "build", by="paid", fn=_submit, next="collect", hidden=True),
        NodeSpec("collect", "Collect", "build", fn=_collect, next="grind"),
        NodeSpec("grind", "Grind", "build", fn=_grind, next="deliver"),
        NodeSpec("deliver", "Deliver", "ship", fn=_node("deliver"), review=_review("viewport_review", "deliver")),
    )
    return GraphSpec(name="main", state=MainState, entry="plan", nodes=nodes)


def _part_graph() -> GraphSpec:
    nodes = (
        NodeSpec("draw", "Draw", "parts", by="ai", fn=_draw, next="check"),
        NodeSpec("check", "Check", "parts", fn=_node("check"), review=_review("gallery_review", "check"), next="fin"),
        NodeSpec("fin", "Finish", "parts", fn=_node("fin")),
    )
    return GraphSpec(name="part", state=PartState, entry="draw", nodes=nodes, output=_part_output)


def _digest(state: dict) -> dict:
    parts = sorted((p["key"], p["status"], p["output"].get("trail")) for p in state.get("parts", []))
    summary = json.dumps({"trail": state.get("trail"), "parts": parts, "result": state.get("result")})
    return {"assetId": None, "summary": summary, "passed": True}


def definition() -> WorkflowDefinition:
    return WorkflowDefinition(
        id=WORKFLOW, domain=DOMAIN, label="Demo",
        graphs={"main": _main_graph(), "part": _part_graph()},
        stages=(StageSpec("plan", "Plan"), StageSpec("build", "Build"), StageSpec("parts", "Parts"),
                StageSpec("ship", "Ship")),
        key_stops=frozenset({"deliver"}), every_stops=frozenset({"plan", "assemble", "deliver"}), digest=_digest,
    )


def register_demo() -> WorkflowDefinition:
    defn = definition()
    registry.register(defn)
    return defn


def wait_for(condition: Callable[[], Any], timeout: float = 30.0, step: float = 0.05) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(step)
    raise AssertionError("condition not reached in time")


class RecordingBus:
    """Stands in for the notification bus: remembers what the runtime handed to it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def opened(self, run, request) -> None:
        self.calls.append(("opened", (run["run_id"], request["interruptId"])))

    def resolved(self, run, interrupt_id, channel) -> None:
        self.calls.append(("resolved", (run["run_id"], interrupt_id, channel)))

    def finished(self, run, event) -> None:
        self.calls.append(("finished", (run["run_id"], event)))


class WebhookReceiver:
    """A local HTTP server standing in for the user's webhook. It gives `answers` in turn, then `default`."""

    def __init__(self, default: tuple[int, dict[str, str]] = (200, {"X-Request-Id": "srv_ok"})) -> None:
        self.received: list[dict[str, Any]] = []
        self.answers: list[tuple[int, dict[str, str]]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                # HTTP header names are case-insensitive, including over a local proxy.
                headers = {name.lower(): value for name, value in self.headers.items()}
                outer.received.append({"path": self.path, "headers": headers, "body": body})
                status, extra = outer.answers.pop(0) if outer.answers else default
                self.send_response(status)
                for name, value in {**extra, "Content-Length": "0"}.items():
                    self.send_header(name, value)
                self.end_headers()

            do_GET = do_POST

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def counter(tmp_path: Path) -> Path:
    return tmp_path / "counter.log"


@pytest.fixture
def rt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, counter: Path) -> Iterator[Any]:
    from core_daemon.store import Store
    from core_daemon.workflow.runtime import WorkflowRuntime

    monkeypatch.setenv("WF_COUNTER", str(counter))
    monkeypatch.setenv("WF_PROVIDER", str(tmp_path / "provider.log"))
    monkeypatch.setenv("WF_HOLD_DIR", str(tmp_path))
    monkeypatch.delenv("WF_HOLD", raising=False)
    monkeypatch.delenv("WF_SLOW_PROC", raising=False)
    hooks.clear()
    register_demo()
    runtime = WorkflowRuntime(Store(tmp_path / "store"), bus=RecordingBus())
    yield runtime
    runtime.close()
    registry.unregister(WORKFLOW)
    hooks.clear()


def finish(runtime: Any, run_id: str, status: str = "completed", timeout: float = 30.0) -> dict:
    try:
        wait_for(lambda: runtime.records.run(run_id)["status"] == status, timeout)
    except AssertionError:
        run = runtime.records.run(run_id)
        raise AssertionError(f"not {status} after {timeout:g} s: {run['status']} at {run['current_node']}, {run['error']}") from None
    return runtime.records.run(run_id)


# ---------------------------------------------------------------- driver


def _patch_wake_hold() -> None:
    """Hold the parent just before it is woken, when every child has ended (kill window for the tests)."""
    from core_daemon.workflow.runtime import WorkflowRuntime

    original = WorkflowRuntime._set

    def held(self, run_id, status, *, expect, **cols):
        if status == "queued" and list(expect or []) == ["waiting_children"]:
            hold("wake")
        return original(self, run_id, status, expect=expect, **cols)

    WorkflowRuntime._set = held


def _patch_return_holds() -> None:
    """Hold between the writes of sending one part back: "claimed" (the records know it), "forked_1" (the part has gone back),
    "forked_2" (so has the run above), "taken" (that run has taken over the first of its parts)."""
    from core_daemon.workflow.records import Records
    from core_daemon.workflow.runtime import WorkflowRuntime

    def after(owner, name, point):
        original, calls = getattr(owner, name), []

        def held(self, *args, **kwargs):
            out = original(self, *args, **kwargs)
            calls.append(1)
            hold(point.format(len(calls)))
            return out

        setattr(owner, name, held)

    after(Records, "go_back", "claimed")
    after(WorkflowRuntime, "_fork", "forked_{}")
    after(Records, "take_over", "taken")


def spawn_driver(mode: str, root: Path, env: dict[str, str], *extra: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, __file__, mode, str(root), *extra], env={**os.environ, **env})


def hard_kill(root: Path, proc: subprocess.Popen) -> None:
    """Kill the driver without any cleanup (TerminateProcess / SIGKILL), but not its children. A venv's python.exe
    may be a launcher that starts the real interpreter, so the driver reports its own pid."""
    pid = int(wait_for(lambda: (root / "driver.pid").exists() and (root / "driver.pid").read_text() or None))
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)
    else:
        os.kill(pid, 9)
    proc.wait(30)


def _drive(mode: str, root: Path, extra: list[str]) -> None:
    (root / "driver.pid").write_text(str(os.getpid()))
    from core_daemon.store import Store
    from core_daemon.workflow.runtime import WorkflowRuntime

    register_demo()
    if os.environ.get("WF_HOLD") == "wake":
        _patch_wake_hold()
    runtime = WorkflowRuntime(Store(root))
    ids = root / "run_id.txt"
    if mode in ("start", "rollback", "part"):
        run = runtime.start(WORKFLOW, {"login": False})
        ids.write_text(run["run_id"])
    else:
        runtime.startup()
    run_id = ids.read_text()
    if mode == "rollback":
        wait_for(lambda: runtime.records.run(run_id)["status"] == "completed")
        os.environ["WF_HOLD"] = extra[0]
        runtime.rollback(run_id, node_id=extra[0])
        time.sleep(120)
    if mode == "part":
        wait_for(lambda: runtime.records.run(run_id)["status"] == "completed" and not runtime._active)
        _patch_return_holds()
        os.environ["WF_HOLD"] = extra[0]
        runtime.rollback(f"{run_id}:part:a", node_id="check")
        time.sleep(120)
    wait_for(lambda: runtime.records.run(run_id)["status"] in ("completed", "failed", "cancelled"), timeout=60)
    (root / "result.json").write_text(json.dumps(runtime.detail(run_id)["digest"]))
    runtime.close()


if __name__ == "__main__":
    _drive(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
