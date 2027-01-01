"""Runs LangGraph workflows: one run per thread, a worker pool, approvals, child runs, recovery and rollback.

Invariants the code keeps:
- At most one executor per run (`_active`); a job that arrives while one runs is queued behind it (`_pending`).
- A run waiting for a person or for children holds no worker thread.
- Run trees take turns on the workers (`_TakeTurns`), so a model split into many parts cannot starve another one.
- Every status change is a compare-and-set in the database, so concurrent callers (resume, recover, cancel, wake)
  cannot both win.
- Events are stored before they are published.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import re
import shutil
import threading
import time
import traceback
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Iterator

from langgraph.types import Command

from .. import agent_skills, ai, projects
from ..const import const
from ..i18n import current_locale, tr, use_locale
from ..store import Problem
from . import dependencies, files, gates, positions, procs, registry
from . import policy as policy_rules
from .checkpointer import close_saver, delete_thread, drop_checkpoint, open_saver
from .records import AHEAD, RETURNING
from .types import (
    LIVE_STATUSES, TERMINAL_STATUSES, Cancelled, Doubt, GraphSpec, RunKind, WorkflowDefinition, WorkflowPolicy,
)

logger = logging.getLogger(__name__)

RECURSION_LIMIT = 2000  # steps of one run; it ends a graph that goes round for ever
# So often an unattended run is taken up by itself at a start of the app, without a step having been finished in between.
STARTS_IN_VAIN = 2
RECOVERABLE = ("interrupted", "failed", "cancelled")
NON_TERMINAL = ("queued", "running", "waiting_human", "waiting_children", "interrupted")
_RECOVER = object()
_RECOVER_SETTLE = object()
_instances: dict[Path, WorkflowRuntime] = {}
_instances_lock = threading.Lock()


@dataclass
class _Job:
    payload: Any


@dataclass
class _Move:
    """What one run does when it goes back, or a part below it does."""

    run: dict[str, Any]
    status: str = "queued"
    # The checkpoints of its timeline and which of them it goes back to. None: it stays where it is.
    lineage: list[positions.Position] = field(default_factory=list)
    index: int | None = None
    # The wait there whose parts it keeps. None: it opens them anew.
    wait: str | None = None
    # Keys that depend on the part being redone in the same progressive wait.
    replaced: set[str] = field(default_factory=set)
    said: dict[str, Any] | None = None
    values: dict[str, Any] | None = None

    def for_records(self) -> tuple[dict[str, Any], str, float | None, str | None]:
        since = None if self.index is None else _iso_to_epoch(self.lineage[self.index].created_at)
        return self.run, self.status, since, self.wait


def _memory_gb(*,available:bool) -> float | None:
    """Use physical headroom for transient buffers, total RAM for long-lived worker limits."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong)
                    for name in ("total", "avail", "page", "page_avail", "virtual", "virtual_avail", "extended")
                ]

            status = Status(length=ctypes.sizeof(Status))
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return (status.avail if available else status.total) / 1024**3
        key="SC_AVPHYS_PAGES" if available else "SC_PHYS_PAGES"
        return os.sysconf(key) * os.sysconf("SC_PAGE_SIZE") / 1024**3
    except (AttributeError, OSError, ValueError):
        return None


def total_memory_gb() -> float | None:
    return _memory_gb(available=False)


def available_memory_gb() -> float | None:
    return _memory_gb(available=True)


def _shortage(exc: BaseException | None, folder: Path) -> str | None:
    """What this computer did not have enough of when a step failed, or None when that was not the reason."""
    while exc is not None:
        if isinstance(exc, MemoryError):
            free = available_memory_gb()
            return tr("内存不够，现在空闲 {free} GB。请关闭其他占用内存的程序，再点重试", free="?" if free is None else f"{free:.1f}")
        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            free = shutil.disk_usage(folder).free / 1024**3
            return tr("磁盘写满了，现在剩余 {free} GB。请清理出空间，再点重试", free=f"{free:.1f}")
        exc = exc.__cause__
    return None


def _elapsed(intervals: list[tuple[float, float]]) -> float:
    """Active wall time, counting concurrent steps once and retaining earlier retries."""
    end, total = float("-inf"), 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(end, start))
        end = max(end, stop)
    return round(total, 3)


# Approximate working set of one agent with a Blender instance, in GiB.
WORKER_GIB = 2.5
# What a step in progress takes on average when some of them only wait for a model: an agent program alone is about 0.3.
SEAT_GIB = 1.0


def workers_for(memory_gb: float | None) -> int:
    """How many steps run at once: as many as the settings allow, fewer where the memory is small. Each may be an agent CLI with a
    Blender of its own: about 2.5 GB together."""
    return min(const("together.agents"), 4 if memory_gb is None else max(2, int(memory_gb / WORKER_GIB)))


def seats_for(memory_gb: float | None) -> int:
    """How many steps run at once, those that only wait for an answer (`NodeSpec.waits`) among them. `workers_for` says how many of
    them may be of the other sort."""
    return min(const("together.agents"), 4 if memory_gb is None else max(workers_for(memory_gb), int(memory_gb / SEAT_GIB)))


class _TakeTurns:
    """Work queue that hands out one task per run tree in turn instead of first come, first served, and never more than `most()` at
    a time: that number may change while the work goes on."""

    def __init__(self, most: Callable[[], int]) -> None:
        self._most, self._at_work, self._returning = most, 0, 0
        self._ready: OrderedDict[str, deque[Any]] = OrderedDict()
        self._cond = threading.Condition()
        self._closed = False

    def put(self, tree: str, task: Callable[[], None]) -> None:
        with self._cond:
            self._ready.setdefault(tree, deque()).append(task)
            self._cond.notify_all()

    def get(self) -> Callable[[], None] | None:
        """The next task, or None once the queue is closed. Whoever took one says `done()` afterwards."""
        with self._cond:
            while not self._closed and (not self._ready or self._returning or self._at_work >= self._most()):
                self._cond.wait()
            if self._closed:
                return None
            return self._pop()

    def _pop(self) -> Any:
        self._at_work += 1
        tree, tasks = next(iter(self._ready.items()))
        task = tasks.popleft()
        if tasks:
            self._ready.move_to_end(tree)
        else:
            del self._ready[tree]
        self._cond.notify_all()
        return task

    def at_once(self) -> bool:
        """Take a place if one is free and nobody waits for it."""
        with self._cond:
            if self._ready or self._at_work >= self._most():
                return False
            self._at_work += 1
            return True

    def wait(self, tree: str, check: Callable[[], None]) -> None:
        """Take a place when it is this caller's turn. `check` raises once the caller is not to go on."""
        ticket = object()
        with self._cond:
            self._ready.setdefault(tree, deque()).append(ticket)
            try:
                while self._at_work >= self._most() or next(iter(self._ready.values()))[0] is not ticket:
                    self._cond.wait(0.5)
                    check()
            except BaseException:
                self._ready[tree].remove(ticket)
                if not self._ready[tree]:
                    del self._ready[tree]
                self._cond.notify_all()
                raise
            self._pop()

    def back(self) -> None:
        """Take the place again that `done` gave up, before any task that has not begun."""
        with self._cond:
            self._returning += 1
            while not self._closed and self._at_work >= self._most():
                self._cond.wait(0.5)
            self._returning -= 1
            self._at_work += 1
            self._cond.notify_all()

    def done(self) -> None:
        with self._cond:
            self._at_work -= 1
            self._cond.notify_all()

    def snapshot(self) -> dict[str, Any]:
        """A task waiting on children or a decision has already released its worker."""
        with self._cond:
            active, limit = self._at_work, self._most()
            pending = sum(len(tasks) for tasks in self._ready.values())
        free = available_memory_gb()
        return {"active": active, "limit": limit, "pending": pending,
                "availableGiB": None if free is None else round(free, 2),
                "lowMemory": None if free is None else free < WORKER_GIB}

    def empty(self) -> bool:
        with self._cond:
            return not self._ready

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


def _json_field(run: dict[str, Any], name: str, default: Any) -> Any:
    value = run.get(name)
    return default if value is None else value


def _safe_name(text: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text) or "_"


def _iso_to_epoch(text: str | None) -> float:
    if not text:
        return 0.0
    return datetime.fromisoformat(text).timestamp()


def _handed_over(given: dict[str, Any], cli: str | None) -> dict[str, Any]:
    """The input of a run with the agent program `cli` in the place of the one it names."""
    if not cli or given.get("cli") in (None, cli):
        return given
    return {**{key: value for key, value in given.items() if key not in ("cli", "cliModel")}, **ai.named_in_run(cli)}


class RunCtx:
    """The `RunContext` a node sees, plus what the gates need."""

    def __init__(self, runtime: WorkflowRuntime, run: dict[str, Any], cancel: threading.Event):
        self.runtime = runtime
        self.store = runtime.store
        self.run_id: str = run["run_id"]
        self.root_run_id: str = run["root_run_id"] or run["run_id"]
        self.workflow_id: str = run["workflow_id"]
        self.domain: str = run["domain"]
        self.project_id: str | None = run.get("project_id")
        self.never_asks: bool = (_json_field(run, "policy", None) or {}).get("asks") == "never"  # `ChildSpec.asks`
        self.component_id: str | None = run.get("component_id")
        self.node_id: str = run.get("current_node") or ""
        self.cancel = cancel
        self.has_room = False

    @property
    def records(self):
        return self.runtime.records

    @property
    def run_dir(self) -> Path:
        """The folder of the whole run, shared by its steps and components."""
        return Path(self.store.root) / "workflow_runs" / _safe_name(self.root_run_id)

    @property
    def selection(self) -> dict[str, Any]:
        return (self.records.run(self.root_run_id).get("input") or {}).get("_selection", {})

    @property
    def program(self) -> str | None:
        """Every child, continuation and review keeps to the program the run was started with."""
        named = self.selection.get("cli") or (self.records.run(self.root_run_id).get("input") or {}).get("cli")
        return None if named == "auto" else named or None

    @property
    def node_agent(self) -> dict[str, str]:
        """A child's node uses its root's snapshot only in the same workflow."""
        root = self.records.run(self.root_run_id)
        if root["workflow_id"] != self.workflow_id:
            return {}
        selection = (root.get("input") or {}).get("_selection", {})
        options = selection.get("nodeAgents", {}).get(self.node_id)
        return {"cli": selection["cli"], **options} if options else {}

    @property
    def models(self) -> dict[str, str]:
        """The model a run was started with, keyed by the explicitly selected program."""
        data = self.records.run(self.root_run_id).get("input") or {}
        saved = data.get("_selection", {})
        model, cli = saved.get("model") or data.get("cliModel"), saved.get("cli") or data.get("cli")
        if saved.get("nodeAgents"):
            model = self.node_agent.get("model", model)
        return {cli: model} if cli and model else {}

    def check_cancelled(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    def room(self, needed: bool) -> None:
        """Steps in a row that need memory keep their place; a step that waits for an answer, or the end of the work, gives it back."""
        if needed and not self.has_room:
            self.runtime.take_room(self)
        elif self.has_room and not needed:
            self.runtime.leave_room()
        self.has_room = needed

    def start_children(self, specs: list[dict[str, Any]]) -> None:
        self.runtime._start_ahead(self.run_id, AHEAD + gates.task_id(), specs)

    def stop_started(self, graph: str, key: str) -> None:
        self.runtime._stop_ahead(self.run_id, graph, key)

    def peek_started(self, graph: str, key: str) -> dict[str, Any]:
        return self.runtime._peek_ahead(self.run_id, graph, key)

    def awaited(self) -> bool:
        part = self.records.run(self.run_id)
        return not (self.runtime._ahead(part) and self.records.run(part["parent_run_id"])["status"] in ("queued", "running"))

    def emit(self, kind: str, payload: dict[str, Any], node_id: str | None = None) -> None:
        self.runtime._emit(self.run_id, kind, payload, node_id or self.node_id or None)

    def enter_node(self, node_id: str) -> None:
        self.node_id = node_id
        self.records.update_run(self.run_id, current_node=node_id)
        self.emit("node_start", {}, node_id)

    def log(self, text: str, *, picture: Path | None = None, **data: Any) -> None:
        if picture is not None:
            # Same storage and access boundary as the review screen. No absolute
            # paths or image payloads in the event stream, including child runs.
            if not picture.is_file():
                raise FileNotFoundError(picture)
            data["picture"] = files.portable_ref(str(picture.resolve()), self.run_dir)
        self.emit("log", {"text": text, **data})

    def tool(self, name: str, text: str = "", ok: bool | None = None, *, seconds: float | None = None) -> None:
        duration = {"seconds": seconds} if seconds is not None else {}
        self.emit("tool", {"name": name, "text": text, "ok": ok, **duration})

    def doubt(self, doubt: Doubt) -> None:
        body = {**doubt, "nodeId": doubt.get("nodeId") or self.node_id}
        self.records.add_doubt(self.root_run_id, self.run_id, body)
        self.emit("doubt", body)

    def policy(self) -> WorkflowPolicy:
        policy = self.runtime._policy_of(self.root_run_id)
        if policy["maxRework"] is None:
            # The user may set a budget for the entire tree. Without that override the default belongs
            # to the workflow doing this step, including a different workshop running as a child.
            policy["maxRework"] = int(const(registry.of_run(self.runtime._need(self.run_id)).rework))
        return {**policy, "mode": "auto", "stops": {}} if self.never_asks else policy

    def unattended(self) -> bool:
        return self.policy()["mode"] == "auto"

    def parallel_capacity(self) -> int:
        """How many steps may run at once, independent of momentary queue occupancy."""
        return self.runtime.workers()

    def spend(self, kind: str, amount: float) -> None:
        self.records.add_spend(self.root_run_id, self.run_id, self.node_id, kind, float(amount))
        self.emit("spend", {"kind": kind, "amount": float(amount)})

    def spent(self) -> dict[str, float]:
        return self.records.spent(self.root_run_id)

    def over_cap(self) -> list[str]:
        return policy_rules.over_cap(self.policy(), self.spent())

    def raise_cap(self, decision: dict[str, Any]) -> None:
        """Apply an approved spend-cap question: the numbers the person typed, else twice what is spent."""
        policy = self.policy()
        asked = (decision.get("formValues") or {}).get("spendCap") or {}
        spent = self.spent()
        for kind in self.over_cap():
            current = float(policy["spendCap"].get(kind, 0))
            policy["spendCap"][kind] = float(asked[kind]) if kind in asked else max(spent.get(kind, 0) * 2, current + 1)
        self.runtime._save_policy(self.root_run_id, policy)

    def skills(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The skills declared by the current step, and by every step of the workflow."""
        defn = registry.of_run(self.records.run(self.run_id))
        spec = defn.node(self.node_id)
        every = dict.fromkeys(ref for graph in defn.graphs.values() for node in graph.nodes for ref in node.skills)
        return spec.skills if spec else (), tuple(every)

    def guidance(self) -> str:
        """What the skills of the current step say, for whoever works on it."""
        return agent_skills.workflow_guidance(self.store, *self.skills(), self.run_dir, project_id=self.project_id)

    def new_dir(self) -> Path:
        base = self.run_dir / _safe_name(self.node_id or "_") / _safe_name(self.component_id or "_")
        base.mkdir(parents=True, exist_ok=True)
        number = 1 + max((int(p.name) for p in base.iterdir() if p.name.isdigit()), default=0)
        while True:
            target = base / str(number)
            try:
                target.mkdir()
                return target
            except FileExistsError:
                number += 1

    def mark(self, key: str, *, lasting: bool = False) -> None:
        """Remember that something happened in this run. `lasting`: also when the run goes back to a step before it, for
        something outside the run that going back does not undo."""
        self.records.once_begin(self.run_id, key, lasting=lasting)

    def marked(self, key: str) -> bool:
        return self.records.once_get(self.run_id, key) is not None

    def once(self, key: str, action: Callable[[], Any]) -> Any:
        """Run `action` at most once for this run. A crash between its start and its result raises `Unsure`, for a caller
        that can look up what became of it. Everything else uses `kept`."""
        state = self.records.once_begin(self.run_id, key)
        if state == "done":
            return self.records.once_get(self.run_id, key)["value"]
        if state == "started":
            raise gates.Unsure(key)
        value = action()
        self.records.once_done(self.run_id, key, value)
        return value

    def kept(self, key: str, action: Callable[[], Any]) -> Any:
        """The result of `action`, kept until the run goes back to this step or an earlier one. A try that failed or was cut
        off left none, so it runs again."""
        found = self.records.once_get(self.run_id, key)
        if found and found["state"] == "done":
            return found["value"]
        value = action()
        self.records.once_done(self.run_id, key, value)
        return value


def _tree_control(method):
    """Serialize what changes the state of a run tree, without holding the worker/scheduler lock. No step runs under it."""
    @wraps(method)
    def controlled(self, run_id, *args, **kwargs):
        root = self._root(run_id)
        with self._lock:
            control = self._controls.setdefault(root, threading.RLock())
        with control:
            return method(self, run_id, *args, **kwargs)
    return controlled


class WorkflowRuntime:
    def __init__(self, store, records=None, bus=None, workers: int | None = None):
        from .records import Records

        for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
            os.environ[name] = "false"
        self.store = store
        self.records = records if records is not None else Records(store)
        self.bus = bus
        self._another_backend_alive()
        self._lock = threading.RLock()
        self._controls: dict[str, threading.RLock] = {}
        self._active: set[str] = set()
        self._pending: dict[str, list[_Job]] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._steps: dict[str, set[threading.Event]] = {}
        self._roots: dict[str, str] = {}
        self._flows: dict[str, tuple[tuple[Any, ...], tuple[list[positions.Position], dict[str, int], set[str], list[Problem]]]] = {}
        self._graphs: dict[tuple[str, str | None, str], tuple[WorkflowDefinition, Any]] = {}
        self._listeners: set[tuple[str, asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self._given = workers
        self._queue = _TakeTurns(self.workers)
        self._rooms = _TakeTurns(lambda: self._given or workers_for(total_memory_gb()))
        self._resting = 0
        self._closing = False
        # Started with the tasks: an app that is built but never runs a workflow holds no threads.
        self._threads: list[threading.Thread] = []

    @classmethod
    def for_store(cls, store, **kwargs) -> WorkflowRuntime:
        key = Path(store.root).resolve()
        with _instances_lock:
            runtime = _instances.get(key)
            if runtime is None:
                runtime = _instances[key] = cls(store, **kwargs)
            return runtime

    @property
    def saver(self):
        """Opened on first use: an app that is built but never started must not hold the database file open."""
        return open_saver(self.store)

    def close(self) -> None:
        with _instances_lock:
            for key, runtime in list(_instances.items()):
                if runtime is self:
                    del _instances[key]
        self._closing = True
        with self._lock:
            for event in (*self._cancel.values(), *(step for steps in self._steps.values() for step in steps)):
                event.set()
        procs.kill_run(set(self._roots) | set(self._roots.values()))
        with self._lock:
            threads = list(self._threads)
        self._queue.close()
        for thread in threads:
            thread.join(timeout=15)
        close_saver(self.store)

    # ---------------------------------------------------------------- events

    def _root(self, run_id: str) -> str:
        root = self._roots.get(run_id)
        if root is None:
            run = self.records.run(run_id)
            root = self._roots[run_id] = (run["root_run_id"] or run_id) if run else run_id
        return root

    def _emit(self, run_id: str, kind: str, payload: dict[str, Any], node_id: str | None = None) -> dict[str, Any]:
        stored = self.records.add_event(run_id, self._root(run_id), node_id, kind, payload)
        return self._broadcast(stored)

    def _broadcast(self, stored: dict[str, Any]) -> dict[str, Any]:
        event = self._event_shape(stored)
        with self._lock:
            listeners = [item for item in self._listeners if item[0] == event["rootRunId"]]
        for item in listeners:
            try:
                item[1].call_soon_threadsafe(item[2].put_nowait, event)
            except RuntimeError:
                with self._lock:
                    self._listeners.discard(item)
        return event

    @staticmethod
    def _event_shape(event: dict[str, Any]) -> dict[str, Any]:
        return {
            "seq": event["seq"], "runId": event["run_id"], "rootRunId": event["root_run_id"],
            "nodeId": event.get("node_id"), "kind": event["kind"], "payload": event.get("payload") or {},
            "ts": event["ts"],
        }

    def timing(self, run_id: str) -> dict[str, Any]:
        from .timing import branch, report

        root = self._need(run_id)["root_run_id"]
        runs, events = self.records.activity_events(root)
        return report(run_id, branch(runs, run_id) if root != run_id else runs, events, time.time())

    def events(self, root_run_id: str, after: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        return [self._event_shape(e) for e in self.records.events(root_run_id, after, limit)]

    @contextlib.contextmanager
    def subscribe(self, root_run_id: str) -> Iterator[asyncio.Queue]:
        events: asyncio.Queue = asyncio.Queue()
        item = (root_run_id, asyncio.get_running_loop(), events)
        with self._lock:
            self._listeners.add(item)
        try:
            yield events
        finally:
            with self._lock:
                self._listeners.discard(item)

    def _bus(self, method: str, *args: Any) -> None:
        if self.bus is None:
            return
        try:
            getattr(self.bus, method)(*args)
        except Exception as exc:
            logger.exception("notification bus %s failed", method)
            run = args[0] if args and isinstance(args[0], dict) else None
            if run and run.get("run_id"):
                self._emit(str(run["run_id"]), "log", {"text": f"notification bus {method} failed: {str(exc)}"})

    # ------------------------------------------------------------ run state

    def _need(self, run_id: str) -> dict[str, Any]:
        run = self.records.run(run_id)
        if run is None:
            raise Problem(404, tr("找不到这个工作流运行"), code="WORKFLOW_RUN_NOT_FOUND")
        return run

    def _set(self, run_id: str, status: str, *, expect: tuple[str, ...] | list[str] | None, **cols: Any) -> bool:
        if status in TERMINAL_STATUSES:
            cols.setdefault("finished_at", time.time())
        stored = self.records.transition_event(run_id, status, expect=expect, **cols)
        if stored is None:
            return False
        self._broadcast(stored)
        return True

    def _policy_of(self, root_run_id: str) -> WorkflowPolicy:
        run = self.records.run(root_run_id)
        raw = (run or {}).get("policy")
        return policy_rules.clean_policy(raw if raw is not None else policy_rules.DEFAULT_POLICY, None)

    def _save_policy(self, root_run_id: str, policy: WorkflowPolicy) -> None:
        self.records.update_run(root_run_id, policy=policy)
        self._emit(root_run_id, "policy", {"policy": policy})

    def _graph(self, run: dict[str, Any]):
        defn = registry.of_run(run)
        name = run["graph"]
        # Runs of several versions of one package can be at work beside each other.
        key = (run["workflow_id"], run["package"] and run["package"]["versionId"], name)
        cached = self._graphs.get(key)
        if cached is None or cached[0] is not defn:
            spec = defn.graphs[name]
            cached = (defn, gates.build(spec, defn).compile(checkpointer=self.saver))
            self._graphs[key] = cached
        return cached[1]

    @staticmethod
    def _fits(run: dict[str, Any]) -> bool:
        """Whether this app still has the workflow, at the version the run was made with."""
        return WorkflowRuntime._unfit(run) is None

    @staticmethod
    def _to_show(run: dict[str, Any]) -> WorkflowDefinition | None:
        """For looking at a run: its workflow, or None when this app does not have it, or not the graph of this run. What the
        run made stays readable."""
        defn = registry.known(run)
        return defn if defn and run["graph"] in defn.graphs else None

    @staticmethod
    def _unfit(run: dict[str, Any]) -> str | None:
        """Why the run cannot go on here."""
        try:
            registry.need_fit(run)
        except Problem as exc:
            return str(exc)
        return None

    def _ended(self, run: dict[str, Any]) -> bool:
        """It was ended for good, which is more than stopped: no step of it goes on or is done again."""
        defn = registry.known(run)
        return bool(defn and defn.ended and defn.ended(self.store, run["root_run_id"] or run["run_id"]))

    def _config(self, run_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}

    def _graph_spec(self, run: dict[str, Any]) -> GraphSpec:
        return registry.of_run(run).graphs[run["graph"]]

    def _tree(self, run_id: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        todo = [self._need(run_id)]
        while todo:
            run = todo.pop(0)
            found.append(run)
            todo.extend(self.records.children(run["run_id"]))
        return found

    def _latest_children(self, run_id: str) -> list[dict[str, Any]]:
        """One child for every key: the newest on the timeline. One that going back has dropped shows until another is made."""
        return self.records.latest_children(run_id)

    # ------------------------------------------------------------- executor

    def workers(self) -> int:
        """How many steps may run at once. Asked for every task, so what a person changes in the settings counts from the next one on."""
        return self._given or seats_for(total_memory_gb())

    def _enough_threads(self) -> None:
        with self._lock:
            while len(self._threads) < self.workers() + self._resting and not self._closing:
                self._threads.append(threading.Thread(target=self._worker, name=f"workflow-{len(self._threads)}", daemon=True))
                self._threads[-1].start()

    def _submit(self, task: Callable[[], None], tree: str) -> None:
        self._enough_threads()
        self._queue.put(tree, task)

    def take_room(self, ctx: RunCtx) -> None:
        """A place for steps that may start Blender or hold a large model. While the run waits for one, its worker serves another."""
        if self._rooms.at_once():
            return
        began, told = time.monotonic(), False

        def check() -> None:
            nonlocal told
            ctx.check_cancelled()
            if not told and time.monotonic() - began > 10:
                told = True
                ctx.log(tr("等其他占内存的步骤做完再开始"))

        with self._lock:
            self._resting += 1
        self._enough_threads()
        self._queue.done()
        try:
            self._rooms.wait(self._root(ctx.run_id), check)
        finally:
            self._queue.back()
            with self._lock:
                self._resting -= 1

    def leave_room(self) -> None:
        self._rooms.done()

    def _worker(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                return
            try:
                task()
            except BaseException:  # the worker goes on with the next task whatever this one raised
                logger.exception("workflow worker task failed")
            finally:
                self._queue.done()

    def _dispatch(self, run_id: str, payload: Any) -> None:
        with self._lock:
            self._pending.setdefault(run_id, []).append(_Job(payload))
            if run_id in self._active:
                return
            self._active.add(run_id)
        self._submit(lambda: self._drain(run_id), self._root(run_id))

    def _drain(self, run_id: str) -> None:
        while True:
            with self._lock:
                jobs = self._pending.get(run_id)
                if not jobs or self._closing:
                    self._pending.pop(run_id, None)
                    self._active.discard(run_id)
                    break
                job = jobs.pop(0)
            try:
                self._run_job(run_id, job)
            except BaseException as exc:  # else the run would count as being worked on for ever
                logger.exception("workflow run %s crashed outside its node", run_id)
                err_text = str(exc).strip() or type(exc).__name__
                if self._set(run_id, "failed", expect=["running", "queued"], error=err_text):
                    failed_run = self.records.run(run_id)
                    if failed_run is not None:
                        if failed_run.get("parent_run_id"):
                            self._child_finished(failed_run)
                        else:
                            self._bus("finished", failed_run, "failed")
        if not self._closing and (run := self.records.run(run_id)) and run["status"] == "cancelled":
            self._emit(run_id, "run_status", {"status": "cancelled"})  # its last step has ended: it is not stopping any more

    def _run_job(self, run_id: str, job: _Job) -> None:
        run = self.records.run(run_id)
        with self._lock:
            if self._closing:  # `close` has told the runs to stop and does not see this one: it goes on at the next start
                return
            # Before the status: whoever sees this run as running can also stop it.
            cancel = self._cancel[run_id] = threading.Event()
        if run is None or not self._set(run_id, "running", expect=["queued"]):
            return
        ctx = RunCtx(self, run, cancel)
        graph = self._graph(run)
        cfg = self._config(run_id)
        token = gates.set_context(ctx)
        try:
            with use_locale(run.get("locale")), projects.use_project(run.get("project_id")), procs.bind(
                self.records, run_id, lambda: ctx.node_id, stop=cancel, log=ctx.log, emit=ctx.emit
            ):
                payload = self._recovery_payload(graph, cfg, run) if job.payload is _RECOVER else job.payload
                if payload is not _RECOVER_SETTLE:
                    for _ in graph.stream(
                        payload, cfg, stream_mode=["updates", "custom"], durability="sync"
                    ):
                        ctx.check_cancelled()
                self._settle(run_id, graph, cfg)
        except Cancelled as stop:
            self._after_stop(run_id, closing=self._closing, note=str(stop))
        except Exception as exc:
            if cancel.is_set():
                self._after_stop(run_id, closing=self._closing)
            else:
                logger.error("workflow run %s failed in node %s\n%s", run_id, ctx.node_id, traceback.format_exc())
                with use_locale(run.get("locale")):
                    self._fail(run_id, exc, ctx.node_id)
        finally:
            ctx.room(False)
            gates.reset_context(token)

    def _recovery_payload(self, graph, cfg: dict[str, Any], run: dict[str, Any]) -> Any:
        self._arrive(run["run_id"])
        snap = graph.get_state(cfg)
        if snap.created_at is None:
            return {k: v for k, v in _json_field(run, "input", {}).items() if k != "_selection"}
        failed = next((task for task in snap.tasks if task.error is not None), None)
        if failed and not snap.next:
            # The step has its result, but choosing the next one failed. The choice is made again with the result it saved.
            saved = graph.checkpointer.get_tuple(cfg).pending_writes or []
            result = {channel: value for owner, channel, value in saved
                      if owner == failed.id and not channel.startswith(("__", "branch:"))}
            graph.update_state(snap.config, result, as_node=failed.name)
            snap = graph.get_state(cfg)
        asked = {item.id for item in snap.interrupts}
        self.records.cancel_interrupts(run["run_id"], keep=[
            record["interrupt_id"] for record in self.records.pending_interrupts(self._root(run["run_id"]))
            if record["run_id"] == run["run_id"] and record["interrupt_id"].split("~")[0] in asked])
        if snap.interrupts or not (snap.next or self._unfinished(graph, cfg, snap)):
            return _RECOVER_SETTLE
        return None

    @staticmethod
    def _unfinished(graph, cfg: dict[str, Any], snap: Any) -> bool:
        """Whether a graph with nothing next still has steps to run.

        An empty `next` alone does not mean the end. A step whose result was saved, but not yet the checkpoint after it
        (the run was stopped or the process died in between), leaves it empty too, and so does a graph that no longer
        has the step the run stands on.
        """
        if snap.tasks:
            return True
        saved = graph.checkpointer.get_tuple(cfg)
        waiting = [key.removeprefix("branch:to:") for key in (saved.checkpoint["channel_values"] if saved else {})
                   if key.startswith("branch:to:")]
        gone = sorted({name.removeprefix("gate_") for name in waiting if name not in graph.nodes})
        if gone:
            raise Problem(
                409, tr("工作流已经更新，不再有步骤“{node}”，请回退到更早的步骤", node="、".join(gone)),
                code="WORKFLOW_STEP_GONE",
            )
        return False

    @staticmethod
    def _delivered(graph, cfg: dict[str, Any], interrupt_id: str) -> bool:
        """Whether the step already received this answer and then failed. Sending it again would answer its next
        question with it."""
        saved = graph.checkpointer.get_tuple(cfg)
        return any(
            isinstance(answer, dict) and answer.get("interruptId") == interrupt_id
            for _, channel, value in (saved.pending_writes or [] if saved else [])
            if channel == "__resume__"
            for answer in (value if isinstance(value, list) else [value])
        )

    @_tree_control
    def _after_stop(self, run_id: str, *, closing: bool, note: str = "") -> None:
        if closing:
            return
        self.records.cancel_interrupts(run_id)
        self._set(run_id, "cancelled", expect=["running"])
        if note:  # `cancel` has set the status before the step noticed
            self._set(run_id, "cancelled", expect=["cancelled"], error=note)
        run = self.records.run(run_id)
        if run and run["parent_run_id"]:
            self._child_finished(run)

    @_tree_control
    def _fail(self, run_id: str, exc: Exception, node_id: str) -> None:
        run = self._need(run_id)
        defn = registry.known(run)
        node = defn.node(node_id) if defn else None
        # Errors of the production code carry what a person should read apart from the technical detail, which is in the log.
        text = _shortage(exc, self.store.root) or (getattr(exc, "user_message", "") or str(exc)).strip() or type(exc).__name__
        if not isinstance(exc, Problem):  # a Problem says what to do and is shown whole, any other text can be a log
            text = tr("步骤“{node}”出错：{error}", node=node.label if node else node_id or "-", error=text.splitlines()[0])
        if not self._set(run_id, "failed", expect=["running"], error=text):
            return
        run = self._need(run_id)
        if run["parent_run_id"]:
            self._child_finished(run)
        else:
            self._bus("finished", run, "failed")

    # --------------------------------------------------------------- settle

    @staticmethod
    def _is_wait(item: Any) -> bool:
        return isinstance(item.value, dict) and item.value.get("wait") == "children"

    @staticmethod
    def _link(item: Any) -> str:
        """A progressive wait has several LangGraph interrupts, but only one identity for its child runs."""
        return item.value.get("group", item.id) if WorkflowRuntime._is_wait(item) else item.id

    @_tree_control
    def _settle(self, run_id: str, graph, cfg: dict[str, Any]) -> None:
        """Look at where the graph stopped and bring the records in line with it. Safe to repeat."""
        run = self._need(run_id)
        if run["status"] != "running":
            return  # stopped meanwhile
        snap = graph.get_state(cfg)
        if not snap.next and not snap.interrupts and not self._unfinished(graph, cfg, snap):
            self._complete(run, snap)
            return
        if not snap.interrupts:
            self._set(run_id, "interrupted", expect=["running"])
            return
        waits = [item for item in snap.interrupts if self._is_wait(item)]
        humans = [item for item in snap.interrupts if not self._is_wait(item)]
        opened: list[dict[str, Any]] = []
        registered: list[tuple[Any, str]] = []
        for item in humans:
            record, request = self._register(run, item)
            registered.append((item, record["interrupt_id"]))
            if record["status"] == "resolved":
                delivered = self._delivered(graph, cfg, record["interrupt_id"])
                command = None if delivered else Command(resume={item.id: record["decision"]})
                if self._set(run_id, "queued", expect=["running"]):
                    self._dispatch(run_id, command)
                return
            if request is not None:
                opened.append(request)
        children = [self._open_children(run, item) for item in waits]
        if not self._set(run_id, "waiting_children" if waits else "waiting_human", expect=["running"]):
            self.records.cancel_interrupts(run_id)
            return
        # An answer that came in after the record was visible but before the status said waiting_human found no run
        # to wake (resume only wakes a waiting run). Both sides swap the status, so exactly one of them dispatches.
        for item, record_id in registered:
            fresh = self.records.interrupt(record_id)
            if fresh and fresh["status"] == "resolved":
                if self._set(run_id, "queued", expect=["waiting_human"]):
                    self._dispatch(run_id, Command(resume={item.id: fresh["decision"]}))
                return
        for request in opened:
            self._emit(run_id, "interrupt", request, request["nodeId"])
            self._bus("opened", self._need(run_id), request)
        for group in children:
            for child in group:
                if child["status"] == "queued" and self._stale(child):  # one that was taken over can be at work already
                    self._dispatch(child["run_id"], _RECOVER)
        if waits:
            self._maybe_wake(run_id)

    def _register(self, run: dict[str, Any], item: Any) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Record a human interrupt. Returns its record and, when it is new, the request to announce."""
        number, record_id = 1, item.id
        while True:
            record = self.records.interrupt(record_id)
            if record is None:
                break
            if record["status"] in ("pending", "resolved"):
                return record, None
            number += 1
            record_id = f"{item.id}~{number}"
        request = dict(item.value)
        request.update(interruptId=record_id, runId=run["run_id"], domain=run["domain"])
        request.setdefault("nodeId", run.get("current_node") or "")
        request.setdefault("kind", "form_confirm")
        request.setdefault("title", "")
        request.setdefault("summary", "")
        request.setdefault("items", [])
        request.setdefault("assetId", None)
        request.setdefault("options", [])
        request.setdefault("expiresAt", None)
        request["createdAt"] = time.time()
        request = files.portable_request(request, self.tree_dir(run["run_id"]))
        self.records.add_interrupt(request, None)
        return self.records.interrupt(record_id), request

    def _complete(self, run: dict[str, Any], snap: Any) -> None:
        defn = registry.of_run(run)
        spec = defn.graphs[run["graph"]]
        values = snap.values
        output = spec.output(values) if spec.output else {}
        digest = defn.digest(values) if defn.digest and run["graph"] == defn.main else None
        if digest and digest.get("qualityTarget"):
            target = digest["qualityTarget"]
            elapsed = max(0.0, time.time() - run["created_at"])
            target.update(wallSeconds=round(elapsed, 3), timeMet=elapsed < target["timeLimitSeconds"])
            target["met"] = target["qualityMet"] and target["timeMet"]
        cols: dict[str, Any] = {"output": {"output": output, "digest": digest}, "current_node": None}
        if digest and digest.get("assetId"):
            cols["final_asset_id"] = digest["assetId"]
        if not self._set(run["run_id"], "completed", expect=["running"], error=None, **cols):
            return
        self._drop_parts([part for part in self.records.children(run["run_id"]) if self._ahead(part)])  # nobody will ask for them
        run = self._need(run["run_id"])
        if run["parent_run_id"]:
            self._child_finished(run)
        else:
            self._bus("finished", run, "done")

    # ------------------------------------------------------------- children

    def _open_children(self, run: dict[str, Any], item: Any) -> list[dict[str, Any]]:
        """The parts this wait asks for: the ones it has, the ones the run brought along when it went back to it, new ones."""
        run_id = run["run_id"]
        link = self._link(item)
        if plan := item.value.get("plan"):
            # A returning sibling may be waiting for an input and appear in a later interrupt of this step.
            for part in self.records.children(run_id):
                if (self._returning(part) or self._ahead(part)) and part["child_key"] in plan:
                    self.records.take_over(run_id, part["graph"], part["child_key"], link)
        opened = [self.records.child(link, spec["key"])
                  or self.records.take_over(run_id, spec["graph"], spec["key"], link)
                  or self._create_child(run, link, spec) for spec in item.value["children"]]
        self._drop_parts([part for part in self.records.children(run_id) if self._returning(part)])
        return opened

    @staticmethod
    def _returning(part: dict[str, Any]) -> bool:
        """Whether the run above this part is on its way back to the wait it belongs to."""
        return (part["parent_interrupt_id"] or "").startswith(RETURNING)

    @staticmethod
    def _ahead(part: dict[str, Any]) -> bool:
        """Whether the part was started before any wait has asked for it."""
        return (part["parent_interrupt_id"] or "").startswith(AHEAD)

    @_tree_control
    def _start_ahead(self, run_id: str, link: str, specs: list[dict[str, Any]]) -> None:
        """Put parts to work while the step that starts them goes on. Repeating the step finds the same parts."""
        run = self._need(run_id)
        if run["status"] != "running":
            raise Cancelled()
        for spec in specs:
            child = self.records.child(link, spec["key"])
            if child is None:
                child = self._create_child(run, link, spec)
            if self.records.once_get(run_id, self._began(child)) is None:
                self.records.once_done(run_id, self._began(child), link)
            if child["status"] == "queued" and self._stale(child):
                self._dispatch(child["run_id"], _RECOVER)

    @staticmethod
    def _began(part: dict[str, Any]) -> str:
        """Where the run notes which step started the part. Going back to that step or an earlier one forgets it, like all notes."""
        return "started-ahead:" + part["run_id"]

    def _peek_ahead(self, run_id: str, graph: str, key: str) -> dict[str, Any]:
        part = next((part for part in self.records.children(run_id)
                     if self._ahead(part) and part["graph"] == graph and part["child_key"] == key), None)
        return self._graph(part).get_state(self._config(part["run_id"])).values if part else {}

    @_tree_control
    def _stop_ahead(self, run_id: str, graph: str, key: str) -> None:
        self._drop_parts([part for part in self.records.children(run_id)
                          if self._ahead(part) and part["graph"] == graph and part["child_key"] == key])

    def _drop_parts(self, parts: list[dict[str, Any]]) -> None:
        """Stop parts whose wait is no longer on the timeline of their run, and take back what they noted."""
        for part in parts:
            if part["status"] in NON_TERMINAL:
                self.cancel(part["run_id"])
            for member in self._tree(part["run_id"]):
                self.records.forget(member["run_id"])
            self.records.update_run(part["run_id"], parent_interrupt_id=None)

    def _create_child(self, parent: dict[str, Any], interrupt_id: str, spec: dict[str, Any]) -> dict[str, Any]:
        base = f"{parent['run_id']}:{spec['graph']}:{spec['key']}"
        run_id, number = base, 1
        while self.records.run(run_id) is not None:
            number += 1
            run_id = f"{base}.{number}"
        root = parent["root_run_id"] or parent["run_id"]
        other = registry.get(spec["workflow"]) if spec.get("workflow") else None
        policy = _json_field(parent, "policy", None)
        self.records.create_run(
            run_id=run_id, project_id=parent.get("project_id"), workflow_id=other.id if other else parent["workflow_id"],
            workflow_version=other.version if other else parent["workflow_version"], domain=other.domain if other else parent["domain"],
            graph=spec["graph"],
            title=spec.get("title") or spec["key"], status="queued", parent_run_id=parent["run_id"], root_run_id=root,
            parent_interrupt_id=interrupt_id, child_key=spec["key"],
            component_id=(spec.get("input") or {}).get("componentId") or spec["key"],
            policy={**(policy or {}), "asks": "never"} if spec.get("asks") == "never" else policy,
            # A run of another workflow has nothing of the package that started it.
            input=spec.get("input") or {}, package=None if other else parent["package"], locale=parent.get("locale"),
            created_at=time.time(), updated_at=time.time(),
        )
        self._roots[run_id] = root
        child = self.records.run(run_id)
        self._emit(parent["run_id"], "child", {"runId": run_id, "key": spec["key"], "graph": spec["graph"]})
        return child

    def _child_finished(self, child: dict[str, Any]) -> None:
        self._maybe_wake(child["parent_run_id"])

    @_tree_control
    def _maybe_wake(self, run_id: str) -> None:
        """Resume a parent when all children end or a whole set of prerequisites is available. Under the control of the tree: a part that is sent back
        while its results are read here must not be handed on with the old one."""
        parent = self.records.run(run_id)
        if parent is None or parent["status"] != "waiting_children":
            return
        graph = self._graph(parent)
        snap = graph.get_state(self._config(parent["run_id"]))
        waits = [item for item in snap.interrupts if self._is_wait(item)]
        if not waits:
            return
        item = waits[0]
        results = []
        failed = []
        unfinished = False
        for spec in item.value["children"]:
            child = self.records.child(self._link(item), spec["key"])
            if child is None:
                return
            if child["status"] not in TERMINAL_STATUSES:
                unfinished = True
                continue
            if spec.get("required") and child["status"] != "completed":
                failed.append(child)
                continue
            output = _json_field(child, "output", {}) or {}
            results.append({
                "key": spec["key"], "runId": child["run_id"], "status": child["status"],
                "output": output.get("output", {}), "error": child.get("error"),
            })
        complete = {row["key"] for row in results if row["status"] == "completed"}
        if (unfinished or failed) and any(complete.issuperset(keys) for keys in item.value.get("unlock", ())):
            # A failed sibling stays attached. Its own failure is surfaced after all possible work finishes.
            if self._set(parent["run_id"], "queued", expect=["waiting_children"]):
                self._dispatch(parent["run_id"], Command(resume={item.id: results}))
            return
        if unfinished:
            return
        if failed:
            # Leave the interrupt pending so recovery can consume the actual
            # results of the failed dependencies once, with no partial join.
            names = "、".join(str(c["title"] or c["child_key"]) for c in failed)
            error = tr("必要的任务没有完成（{names}），重试时保留已完成的部分", names=names)
            if self._set(parent["run_id"], "failed", expect=["waiting_children"], error=error,
                         output={"failedParts": [c["run_id"] for c in failed]}):  # for channels.base.failed_parts
                fresh = self._need(parent["run_id"])
                if fresh["parent_run_id"]:
                    self._child_finished(fresh)
                else:
                    self._bus("finished", fresh, "failed")
            return
        if self._set(parent["run_id"], "queued", expect=["waiting_children"]):
            self._dispatch(parent["run_id"], Command(resume={item.id: results}))

    # ------------------------------------------------------------ public API

    def start(
        self, workflow: str, input: dict[str, Any], *, project: str | None = None, title: str | None = None,
        policy: dict[str, Any] | None = None, locale: str | None = None,
    ) -> dict[str, Any]:
        defn = registry.get(workflow)
        if "_selection" in input:
            raise Problem(422, tr("任务参数无效"))
        given = {**defn.defaults, **input}
        prepared = defn.prepare(self.store, given) if defn.prepare else given
        chosen = policy_rules.clean_policy(
            policy if policy is not None else policy_rules.default_policy(self.records, workflow), defn
        )
        agents = policy_rules.load_defaults(self.records).get("nodeAgents", {}).get(workflow)
        if not defn.package and (defn.domain in {"vfx", "model_3d", "motion", "sfx"} or agents):
            selected = ai.selection_for_run(self.store, prepared)
            if agents and not selected.get("cli"):
                chosen_cli = ai.list_programs(self.store).get("activeCli")
                if chosen_cli and any(chosen_cli in row for row in agents.values()):
                    selected = ai.selection_for_run(self.store, {**prepared, "cli": chosen_cli})
            selected = policy_rules.pin_agents(self.records, defn, selected)
            prepared = {**prepared, "_selection": selected}
        return self._begin(defn, prepared, chosen, title or defn.label, projects.resolve_write_project(self.store, project), locale or current_locale())

    @_tree_control
    def start_again(self, run_id: str, cli: str | None = None, input: dict[str, Any] | None = None) -> dict[str, Any]:
        """A new run of what this one was started with. The input is checked again as a new one is: files, the item to
        change and the project may be gone by now. `cli`: see `recover`. `input`: what is handed in anew, over what the run was
        started with."""
        run = self._need(run_id)
        if run["parent_run_id"]:
            raise Problem(409, tr("只能重新开始整个运行"), code="WORKFLOW_RUN_BUSY")
        defn, given = registry.get(run["workflow_id"]), _json_field(run, "input", {})
        if not defn.takes_input_of(run["workflow_version"]):
            raise Problem(409, tr("这个运行是用另一个版本的工作流做的，它的输入在这个版本里用不上。请在输入框里重新开始一次"),
                          code="WORKFLOW_VERSION_CHANGED")
        saved = given.get("_selection")
        if "_selection" in (input or {}):
            raise Problem(422, tr("任务参数无效"))
        if defn.migrate_input is not None and run["workflow_version"] != defn.version:
            given = defn.migrate_input(dict(given), run["workflow_version"])
        given = {**_handed_over(given, cli), **(input or {})}
        given.pop("_selection", None)
        prepared = defn.prepare(self.store, given) if defn.prepare else given
        if saved:
            selected = policy_rules.pin_agents(self.records, defn, ai.confirmed(self.store, saved, cli))
            prepared = {**prepared, "_selection": selected}
        return self._begin(defn, prepared, policy_rules.clean_policy(_json_field(run, "policy", {}), defn),
                           run["title"], projects.resolve_write_project(self.store, run["project_id"]), run.get("locale"))

    def _begin(self, defn: Any, prepared: dict[str, Any], chosen: dict[str, Any], title: str, project_id: str | None, locale: str | None) -> dict[str, Any]:
        # No other run may ever get this number, on no other computer either: a run is paid for by it.
        run_id = f"{defn.domain}-{int(time.time())}-{os.urandom(10).hex()}"
        now = time.time()
        self.records.create_run(
            run_id=run_id, project_id=project_id, workflow_id=defn.id,
            workflow_version=defn.version, domain=defn.domain, graph=defn.main,
            title=title, status="queued", root_run_id=run_id, policy=chosen, input=prepared, package=defn.package,
            locale=locale, created_at=now, updated_at=now,
        )
        self._roots[run_id] = run_id
        self._emit(run_id, "run_status", {"status": "queued"})
        self._dispatch(run_id, {k: v for k, v in prepared.items() if k != "_selection"})
        return self._need(run_id)

    @_tree_control
    def resume(self, run_id: str, decision: dict[str, Any], channel: str) -> dict[str, Any]:
        run = self._need(run_id)
        registry.need_fit(run)
        interrupt_id = decision.get("interruptId")
        if not interrupt_id:
            pending = [r for r in self.records.pending_interrupts(self._root(run_id)) if r["run_id"] == run_id]
            interrupt_id = pending[0]["interrupt_id"] if len(pending) == 1 else None
        record = self.records.interrupt(interrupt_id) if interrupt_id else None
        if record is None or record["run_id"] != run_id or record["status"] != "pending":
            raise Problem(409, tr("这个确认已经处理过了"), code="WORKFLOW_INTERRUPT_RESOLVED")
        answer = {**decision, "interruptId": interrupt_id, "sourceChannel": channel}
        data = (record.get("payload") or {}).get("data") or {}
        if data.get("reason") == "spend_cap" and answer.get("action") not in ("approve", "abort"):
            raise Problem(422, tr("花费上限设置无效"), code="INVALID_POLICY")
        gates.refuse_unknown(answer, record.get("payload") or {})
        # The judge of a step is not asked again: as in a run that starts on its own, the step after it says what is wrong.
        if data.get("origin") == "gate" and answer.get("action") != "abort" and channel != "autopilot":
            spec = registry.of_run(run).node(record["node_id"])
            if spec and spec.validate_decision:
                graph = self._graph(run)
                state = graph.get_state(self._config(run_id)).values
                # In the run's context, so that a refusal can depend on its policy.
                with gates.use_context(RunCtx(self, run, threading.Event())):
                    spec.validate_decision(answer, state)
        if not self.records.resolve_interrupt(interrupt_id, answer, channel):
            raise Problem(409, tr("这个确认已经处理过了"), code="WORKFLOW_INTERRUPT_RESOLVED")
        self._emit(
            run_id, "interrupt_resolved",
            {"interruptId": interrupt_id, "action": answer.get("action"), "channel": channel}, record.get("node_id"),
        )
        self._bus("resolved", run, interrupt_id, channel)
        if self._set(run_id, "queued", expect=["waiting_human"]):
            self._dispatch(run_id, Command(resume={interrupt_id.split("~")[0]: answer}))
        return self._need(run_id)

    def set_policy(self, run_id: str, policy: dict[str, Any]) -> dict[str, Any]:
        run = self._need(run_id)
        registry.need_fit(run)
        root_id = run["root_run_id"] or run_id
        defn = registry.of_run(run)
        cleaned = policy_rules.clean_policy(policy, defn)
        previous = self._policy_of(root_id)
        self._save_policy(root_id, cleaned)
        if (cleaned.get("imageSource") != previous.get("imageSource")
                and cleaned["mode"] == previous["mode"] and cleaned["stops"] == previous["stops"]):
            # Selecting a different image provider does not answer pending reviews,
            # even when an earlier automatic decision failed and needs a person.
            return self._need(run_id)
        for record in self.records.pending_interrupts(root_id):
            request = record.get("payload") or {}
            asking = registry.of_run(self._need(record["run_id"]))  # a part may be a run of another workflow
            node = asking.node(record.get("node_id") or request.get("nodeId") or "")
            if (request.get("data") or {}).get("origin") != "gate" or request.get("personOnly") or node is None:
                continue
            if not policy_rules.stops_at(cleaned, asking, node.id):
                self._submit(lambda r=record: self._autopilot(r), root_id)
        return self._need(run_id)

    def _autopilot(self, record: dict[str, Any]) -> None:
        run = self._need(record["run_id"])
        defn = registry.of_run(run)
        node = defn.node(record.get("node_id") or "")
        graph = self._graph(run)
        ctx = RunCtx(self, run, threading.Event())
        ctx.node_id = record["node_id"]
        try:
            with use_locale(run.get("locale")), projects.use_project(run.get("project_id")), gates.use_context(ctx):
                state = graph.get_state(self._config(run["run_id"])).values
                decision = dict(node.judge(state)) if node and node.judge else {"action": "approve"}
            decision["interruptId"] = record["interrupt_id"]
            try:
                self.resume(run["run_id"], decision, "autopilot")
            except Problem as exc:
                if exc.status != 409:  # answered or stopped by a person meanwhile
                    raise
        except Exception as exc:
            # The question stays open for the person, who has to learn why.
            logger.exception("autopilot judge for %s failed", record["interrupt_id"])
            with use_locale(run.get("locale")):
                what = tr("“{step}”没能自动决定，留给你确认：{reason}", step=node.label if node else record["node_id"],
                          reason=str(exc) or type(exc).__name__)
            self.records.note_problem(record["interrupt_id"], what)
            ctx.doubt({"what": what})  # its event makes the page read the question again

    def _signal_stop(self, ids: set[str]) -> None:
        with self._lock:
            for item in ids:
                event = self._cancel.get(item)
                if event is not None:
                    event.set()
                for step in self._steps.get(item, ()):
                    step.set()

    @_tree_control
    def cancel(self, run_id: str) -> dict[str, Any]:
        tree = self._tree(run_id)
        ids = {run["run_id"] for run in tree}
        self._signal_stop(ids)
        for run in tree:
            self.records.cancel_interrupts(run["run_id"])
            self._set(run["run_id"], "cancelled", expect=NON_TERMINAL)
        # Stopping one part frees a worker, and the next queued part may have started in between.
        self._signal_stop(ids)
        procs.kill_run(ids)
        target = self._need(run_id)
        if target["parent_run_id"]:
            self._child_finished(target)
        return target

    def _taken_over(self, now: dict[str, Any], before: dict[str, Any]) -> str:
        """Who works on a run that goes on in the place of whom it named before: its program and the models of its channels."""
        pinned, last = now.get("_selection") or {}, before.get("_selection") or {}
        names = [row["model"] for role in ("answers", "reviews") if (row := pinned.get(role)) and row != last[role]]
        lost = any(last.get(role) and not pinned[role] for role in ("answers", "reviews"))  # the program answers in its place
        if (cli := now.get("cli") or pinned.get("cli")) and (lost or cli != (before.get("cli") or last.get("cli"))):
            names.insert(0, ai.list_programs(self.store)["clis"][cli]["label"])
        return ", ".join(dict.fromkeys(names))

    @_tree_control
    def recover(self, run_id: str, cli: str | None = None) -> dict[str, Any]:
        """Goes on with a run that stopped. `cli` is the agent program selected now: a run that was started with another one
        goes on with this one, so that a person can change it when the first could not do the work."""
        run = self._need(run_id)
        registry.need_fit(run)
        root = self._need(self._root(run_id))
        moves = self._parents_wait_again(run) if run["status"] in RECOVERABLE or self._stale(run) else []
        if any(move.index is not None for move in moves):  # the runs above are past this part and would go back
            self._need_open(run)
        given = _json_field(root, "input", {})
        if run["status"] in RECOVERABLE:
            changed, saved = _handed_over(given, cli), given.get("_selection")
            if saved:
                changed = {**changed, "_selection": ai.confirmed(self.store, saved, cli)}
            if changed != given:
                self.records.update_run(root["run_id"], input=changed)
                if label := self._taken_over(changed, given):
                    self._emit(run_id, "log", {"text": tr("接下来由 {label} 来做", label=label)})
        if moves:
            self._go_back(moves)
        # A parent waiting on interrupted parts must not resurrect a failed or cancelled sibling.
        self._recover_tree(run, ("interrupted",) if run["status"] == "waiting_children" else RECOVERABLE)
        if root["status"] == "waiting_children" and root["error"]:  # why it had not been taken up at the start
            self.records.update_run(root["run_id"], error=None)
        return self._need(run_id)

    def _recover_tree(self, run: dict[str, Any], statuses: tuple[str, ...] = RECOVERABLE) -> None:
        # A later failure (e.g. UV) may have a completed fan-in behind it.
        # Its optional failed workers are historical evidence, not pending
        # dependencies. Retrying those children would spend new requests
        # whose output cannot reach the resumed checkpoint.
        pending = {}
        children = self.records.children(run["run_id"])
        explicit = run["status"] == "failed" and "failed" in statuses
        if children or explicit:
            graph = self._graph(run)
            snapshot = graph.get_state(self._config(run["run_id"]))
        if children:
            waited = [(self.records.child(self._link(item), spec["key"]), spec.get("required"))
                      for item in snapshot.interrupts if self._is_wait(item) for spec in item.value["children"]]
            for child, required in [*waited, *((child, False) for child in children if self._returning(child)),
                                    *((child, True) for child in children if self._ahead(child))]:
                if child and (required or child["status"] not in ("failed", "cancelled") or self._stopped_with(run, child)):
                    pending[child["run_id"]] = child
        claimed = (run["status"] in statuses or self._stale(run)) and self._set(
            run["run_id"], "queued", expect=[run["status"]], error=None, finished_at=None)
        if claimed and explicit:
            failed = [task for task in snapshot.tasks if task.error is not None]
            # The run-level message belongs to an individual task only for an unambiguous failure.
            # Persist the display message, never the exception object or its traceback.
            for task in failed:
                reason = run["error"] if len(failed) == 1 and task.name == run["current_node"] else None
                self.records.once_done(run["run_id"], gates.retry_key(task.id), reason)
        for child in pending.values():
            self._recover_tree(child, statuses)
        # Requeue dependencies before settling a checkpoint that may still
        # carry their terminal error. Keep the parent's queue claim throughout.
        if claimed:
            self.records.clear_outcome_dispatches(run["run_id"])
            self._dispatch(run["run_id"], _RECOVER)
        self._maybe_wake(run["run_id"])

    @staticmethod
    def _stopped_with(run: dict[str, Any], part: dict[str, Any]) -> bool:
        """Whether the part was stopped because the whole run was, and not before, on its own."""
        return run["status"] == part["status"] == "cancelled" and part["finished_at"] >= run["finished_at"]

    def _stale(self, run: dict[str, Any]) -> bool:
        with self._lock:
            return run["status"] in LIVE_STATUSES and run["run_id"] not in self._active

    @_tree_control
    def rollback(
        self, run_id: str, *, node_id: str | None = None, checkpoint_id: str | None = None,
        said: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Go back to a step and go on from there. `said`: see `ReopenFn`. Of a part, the runs above wait for its new result; the
        other parts keep theirs."""
        run = self._need(run_id)
        registry.need_fit(run)
        self._need_open(run)
        if self._at_work(run):
            raise Problem(409, tr("这个运行正在执行，请先停止再回退"), code="WORKFLOW_RUN_BUSY")
        lineage = self._lineage(run)
        index = self._rollback_target(lineage, self._own_step(run, node_id) if checkpoint_id is None else None, checkpoint_id)
        values = self._reopened(run, lineage, index, said) if said is not None else None
        self._go_back([_Move(run, lineage=lineage, index=index, said=said, values=values), *self._parents_wait_again(run)])
        return self._need(run_id)

    def _closed(self, run: dict[str, Any], sure: bool = False) -> Exception | None:
        """Why no step of the whole run is done again any more (`closed` of its workflow)."""
        root = self._need(self._root(run["run_id"]))
        defn = registry.known(root)
        return defn.closed(self.store, root, sure) if defn and defn.closed else None

    def _need_open(self, run: dict[str, Any]) -> None:
        """Every request that would do a step again asks here first. Going on with what has not been done is none."""
        if why := self._closed(run, sure=True):
            raise why

    def _at_work(self, run: dict[str, Any]) -> bool:
        """Whether a step of the run can still write. An executor that has set a settled status only has bookkeeping left."""
        return run["status"] in LIVE_STATUSES or self._stopping(run)

    def _stopping(self, run: dict[str, Any]) -> bool:
        """Whether the run was stopped and its step has not ended yet."""
        return run["status"] == "cancelled" and run["run_id"] in self._active

    def _can_wait_again(self, part: dict[str, Any]) -> bool:
        """Whether the runs above a part can take a new result of it now; `_parents_wait_again` says what they have to do."""
        closed = self._closed(part) is not None
        while part["parent_run_id"]:
            if self._ahead(part):  # the run above takes the result up when it gets to its wait
                return not closed
            run = self._need(part["parent_run_id"])
            if part["parent_interrupt_id"] is None or (self._at_work(run) and not self._returning(part)):
                return False
            if closed and not self._still_waits(run, part, self._flow(run)[0]):
                return False
            part = run
        return True

    @staticmethod
    def _own_step(run: dict[str, Any], node_id: str | None) -> str | None:
        """The step of this run that `node_id` belongs to: itself, or the one that waits for the parts with that step."""
        graphs, above = registry.of_run(run).graphs, node_id
        while above and all(node.id != above for node in graphs[run["graph"]].nodes):
            above = next((graph.parent_node for graph in graphs.values()
                          if graph.parent_node and any(node.id == above for node in graph.nodes)), None)
        return above or node_id

    def _parents_wait_again(self, part: dict[str, Any]) -> list[_Move]:
        """What the runs above a part have to do to get its new result. One that still stands at its wait goes on waiting; one
        that is past it goes back there and keeps the other parts."""
        moves: list[_Move] = []
        while part["parent_run_id"] and not self._ahead(part):
            run, link = self._need(part["parent_run_id"]), part["parent_interrupt_id"] or ""
            wait, returning = link.removeprefix(RETURNING), self._returning(part)
            if not (returning and run["status"] in LIVE_STATUSES):  # else it is on its way there
                if self._at_work(run):
                    raise Problem(409, tr("整个运行正在做后面的步骤，先停止它才能重做这个部分"), code="WORKFLOW_RUN_BUSY")
                lineage = self._lineage(run)
                index = self._where_waited(lineage, wait)
                if index is None and not returning:
                    raise Problem(409, tr("这个部分已经被后来的结果取代，不能再单独重做"), code="WORKFLOW_PART_REPLACED")
                if returning or self._still_waits(run, part, lineage):
                    others = [c for c in self.records.children(run["run_id"])
                              if c["parent_interrupt_id"] == link and c["run_id"] != part["run_id"]]
                    if any(self._stopped_with(run, other) for other in others):
                        break  # the person stopped all of it; this part goes on alone and is there when the rest does
                    if run["status"] in ("failed", "cancelled") and not returning:
                        moves.append(_Move(run, status="waiting_children"))
                    elif run["status"] != "waiting_children":
                        moves.append(_Move(run))  # interrupted before it had opened all its parts
                else:
                    snap = self._snapshot(run, lineage[index])
                    item = next(item for item in snap.interrupts if self._link(item) == wait)
                    plan = item.value.get("plan")
                    key = part["child_key"]
                    replaced = dependencies.affected(plan, [key]) - {key} if plan else set()
                    # A progressive wait may have already consumed this part when a different branch
                    # was stopped with the parent. Rewind its inputs, but keep the parent stopped.
                    # Explicit recovery can then restart that branch from its own checkpoint.
                    paused = run["status"] == "cancelled" and any(
                        other["parent_interrupt_id"] == link and other["run_id"] != part["run_id"]
                        and other["child_key"] not in replaced and self._stopped_with(run, other)
                        for other in self.records.children(run["run_id"]))
                    moves.append(_Move(run, status="cancelled" if paused else "queued",
                                       lineage=lineage, index=index, wait=wait, replaced=replaced))
                    if paused:
                        break
            part = run
        return moves

    def _still_waits(self, run: dict[str, Any], part: dict[str, Any], lineage: list[Any]) -> bool:
        """Whether the run stands at the step that waits for this part, so that nothing has to go back for its result."""
        index = self._where_waited(lineage, (part["parent_interrupt_id"] or "").removeprefix(RETURNING))
        return index is not None and index == len(lineage) - 1 and not self._joined(run, part)

    def _joined(self, run: dict[str, Any], part: dict[str, Any]) -> bool:
        """Whether the step that waited has taken over the result of this part, but was stopped before its own was saved. It
        keeps what it was given, so only going back makes it wait for another one."""
        saved = self._graph(run).checkpointer.get_tuple(self._config(run["run_id"]))
        return any(isinstance(result, dict) and result.get("runId") == part["run_id"]
                   for _, channel, given in (saved.pending_writes or [] if saved else []) if channel == "__resume__"
                   for results in given if isinstance(results, list) for result in results)

    @staticmethod
    def _where_waited(lineage: list[positions.Position], wait: str) -> int | None:
        return next((index for index, point in enumerate(lineage) if wait in point.waits), None)

    def _go_back(self, moves: list[_Move]) -> None:
        """Carry out everything one request means, or nothing of it."""
        replaced = {move.wait: move.replaced for move in moves if move.wait and move.replaced}
        if not self.records.go_back((move.for_records() for move in moves), replaced=replaced):
            raise Problem(409, tr("这个运行正在执行，请先停止再回退"), code="WORKFLOW_RUN_BUSY")
        forks: dict[str, dict[str, Any]] = {}
        try:
            for move in moves:
                if move.index is not None:
                    forks[move.run["run_id"]] = self._fork(move.run, move.lineage, move.index, move.values)
        except BaseException:
            for run_id, fork in forks.items():
                drop_checkpoint(self.store, run_id, fork["configurable"]["checkpoint_id"])
            self.records.stay(move.for_records() for move in moves)
            raise
        for move in moves:
            run_id = move.run["run_id"]
            if move.index is not None:
                self._went_back(move, forks[run_id])
            self._emit(run_id, "run_status", {"status": move.status})
            if move.status == "queued":
                self._dispatch(run_id, _RECOVER)

    def _went_back(self, move: _Move, fork: dict[str, Any]) -> None:
        """Close what the old way left open: questions, and the parts of the waits it no longer passes."""
        run_id, target = move.run["run_id"], move.lineage[move.index]
        passed = {link for point in move.lineage[:move.index] for link in point.waits}
        dropped = []
        for part in self.records.children(run_id):
            if part["parent_interrupt_id"] in (None, *passed, RETURNING + (move.wait or "")):
                continue
            # Started by a step in front of the one the run goes back to: the wait takes it again, also when it had done so already.
            began = self.records.once_get(run_id, self._began(part))
            if began is None or not self._ahead(part) and part["status"] in ("failed", "cancelled"):
                dropped.append(part)
            elif not self._ahead(part):
                self.records.update_run(part["run_id"], parent_interrupt_id=began["value"])
        self._drop_parts(dropped)
        self.records.cancel_interrupts(run_id)
        self._emit(run_id, "rollback", {
            "nodeId": target.next[0].removeprefix("gate_") if target.next else None,
            "checkpointId": target.checkpoint_id,
            "forkId": fork["configurable"]["checkpoint_id"],
            "redo": sorted({name.removeprefix("gate_") for snap in move.lineage[move.index:] for name in snap.next}),
            **({"said": move.said} if move.said else {}),
        })

    @_tree_control
    def _arrive(self, run_id: str) -> None:
        """Go the rest of the way back to a wait when the app died on it."""
        run = self._need(run_id)
        wait = next((part["parent_interrupt_id"].removeprefix(RETURNING) for part in self.records.children(run_id)
                     if self._returning(part)), None)
        if wait is None:
            return
        lineage = self._lineage(run)
        index = self._where_waited(lineage, wait)
        if index is not None:
            self._went_back(_Move(run, lineage=lineage, index=index, wait=wait), self._fork(run, lineage, index, None))

    def _reopened(self, run: dict[str, Any], lineage: list[Any], index: int, said: dict[str, Any]) -> dict[str, Any]:
        """What was said, as values for the state of the step. The graph names the ones it reads."""
        spec, target = self._graph_spec(run), lineage[index]
        if spec.reopen is None or not target.next:
            raise Problem(422, tr("这个工作流的步骤不读取返工说明，只能原样重做"), code="WORKFLOW_SAID_UNREAD")
        step = target.next[0].removeprefix("gate_")
        before = self._values(run, target)
        latest = before if target is lineage[-1] else self._values(run, lineage[-1])
        return gates.checked(spec.reopen(before, latest, step, said), spec.state, step)

    def _fork(self, run, lineage: list[positions.Position], index: int, values: dict[str, Any] | None) -> dict[str, Any]:
        """A new end of the timeline in front of the same step as `lineage[index]`, with `values` put into the state."""
        graph, target = self._graph(run), lineage[index]
        config = self._snapshot(run, target).config
        if values is None:
            return graph.update_state(config, None, as_node="__copy__")
        # Values are put in as a result of the step before, in front of which earlier returns with values can stand.
        while index and not self._stepped(lineage[index - 1], lineage[index]):
            index -= 1
        fork = graph.update_state(config, values, as_node=lineage[index - 1].next[0] if index else "__start__")
        if (ahead := graph.get_state(fork).next) != target.next:  # that step chose anew what comes next
            drop_checkpoint(self.store, fork["configurable"]["thread_id"], fork["configurable"]["checkpoint_id"])
            raise RuntimeError(f"with these values the run goes on at {ahead}, not at {target.next}")
        return fork

    @staticmethod
    def _rollback_target(lineage: list[Any], node_id: str | None, checkpoint_id: str | None) -> int:
        for index in range(len(lineage) - 1, -1, -1):
            snap = lineage[index]
            if checkpoint_id is not None and snap.checkpoint_id == checkpoint_id:
                return index
            if checkpoint_id is None and node_id in snap.next:
                return index
        raise Problem(404, tr("找不到可以回退到的位置"), code="WORKFLOW_CHECKPOINT_NOT_FOUND")

    def _lineage(self, run) -> list[positions.Position]:
        """Rollback requires an intact ancestry. The run page can show a readable suffix with a warning."""
        points, _, _, unread = self._flow(run)
        if unread:
            problem = unread[0]
            raise Problem(problem.status, str(problem), code=problem.code, extra=problem.extra)
        return points

    @_tree_control
    def delete(self, run_id: str) -> None:
        """Forget a finished run tree: records and checkpoints."""
        tree = self._tree(run_id)
        if tree[0]["parent_run_id"]:
            raise Problem(409, tr("只能删除整个运行"), code="WORKFLOW_RUN_BUSY")
        for run in reversed(tree):
            # A stopped run keeps its executor until the step returns; that step still writes checkpoints and files.
            if run["status"] not in TERMINAL_STATUSES or (
                run["status"] == "cancelled" and run["run_id"] in self._active
            ):
                raise Problem(409, tr("运行结束后才能删除"), code="WORKFLOW_RUN_BUSY")
        for run in tree:
            # A workflow this app no longer has cannot be told, and its runs can still be deleted.
            if (defn := registry.known(run)) and defn.on_delete:
                defn.on_delete(self.store, run)
        for run in tree:
            delete_thread(self.store, run["run_id"])
            with self._lock:
                self._flows.pop(run["run_id"], None)
        self.records.delete_tree(run_id)
        # Sheets, renders and part models of the tree; nothing else points at them once the records are gone.
        shutil.rmtree(self.tree_dir(run_id), ignore_errors=True)

    def _another_backend_alive(self) -> bool:
        """Whether a different backend process owns this data folder. Otherwise this one becomes the owner."""
        owner = self.records.get_setting("backend_owner")
        if owner and owner["pid"] != os.getpid() and procs.same_process(int(owner["pid"]), float(owner["started"])):
            return True
        self.records.put_setting(
            "backend_owner", {"pid": os.getpid(), "started": procs.creation_time(os.getpid())}
        )
        return False

    def startup(self) -> None:
        if self._another_backend_alive():
            logger.warning("another backend owns %s; startup recovery skipped", self.store.root)
            return
        procs.kill_leftovers(self.records)
        runs = self.records.runs(limit=1_000_000, parents_only=False)
        for run in runs:
            if run["status"] in LIVE_STATUSES:
                self._set(run["run_id"], "interrupted", expect=list(LIVE_STATUSES))
        for run in runs:
            if run["parent_run_id"]:
                continue
            fresh = self.records.run(run["run_id"])
            if not self._fits(fresh):
                # Its steps are gone or changed. It stays in the list, where a person sees it cannot be continued.
                continue
            self._continue_tree(fresh)

    def _continue_tree(self, run: dict[str, Any]) -> None:
        """Take up a run after a restart."""
        if run["status"] == "waiting_human":
            self._recheck_waiting(run)
        if self._policy_of(run["run_id"])["mode"] != "auto":
            self._wake_tree(run)
        elif any(member["status"] == "interrupted" for member in self._latest_tree(run)) and (
                times := self.records.starts_in_vain(run["run_id"])) > STARTS_IN_VAIN:
            # It may be what ends the app. The person decides whether it is tried again.
            with use_locale(run.get("locale")):
                self.records.update_run(run["run_id"], error=tr(
                    "应用已经连续 {count} 次在它做完一步之前退出，所以这次没有自动继续。可以手动接着做", count=times))
        else:
            # Only what the shutdown cut off; a run the person stopped or one that failed waits for 「恢复」.
            self._recover_tree(run, ("interrupted",))

    def _recheck_waiting(self, run: dict[str, Any]) -> None:
        """A crash between the checkpoint and the interrupt record leaves a run waiting for nothing."""
        if self._set(run["run_id"], "queued", expect=["waiting_human"]):
            self._dispatch(run["run_id"], _RECOVER)

    def _wake_tree(self, run: dict[str, Any]) -> None:
        for child in self._latest_children(run["run_id"]):
            self._wake_tree(child)
        self._maybe_wake(run["run_id"])

    def tree_dir(self, run_id: str) -> Path:
        """Folder of everything the run tree wrote (what `RunCtx.new_dir` hands out below)."""
        return Path(self.store.root) / "workflow_runs" / _safe_name(self._root(run_id))

    def run_step(self, run_id: str, node_id: str, action: Callable[[], Any]) -> Any:
        """Run one piece of node-style work (an AI call) for a run, outside its graph: `gates.context()` works inside,
        files go below the run tree's folder, spend is recorded on the tree, cancelling the run stops it: a `Problem` for
        the caller, who is no step."""
        run = self._need(run_id)
        cancel = threading.Event()
        with self._lock:
            self._steps.setdefault(run_id, set()).add(cancel)
        ctx = RunCtx(self, run, cancel)
        ctx.node_id = node_id
        token = gates.set_context(ctx)
        try:
            with use_locale(run.get("locale")), projects.use_project(run.get("project_id")), procs.bind(
                self.records, run_id, lambda: ctx.node_id, stop=cancel, log=ctx.log, emit=ctx.emit
            ):
                return action()
        except Cancelled as stop:
            raise Problem(409, str(stop) or tr("任务已取消"), code="TURN_CANCELLED") from stop
        finally:
            gates.reset_context(token)
            with self._lock:
                self._steps[run_id].discard(cancel)

    # ----------------------------------------------------------- read models

    def summary(self, run: dict[str, Any], *, tree: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        defn = registry.known(run)
        fits = self._fits(run)
        root = run["root_run_id"] or run["run_id"]
        node = defn.node(run.get("current_node") or "") if defn else None
        status, ended = run["status"], self._ended(run)
        if status == "waiting_children" and any(c["status"] == "interrupted" for c in tree or self._latest_tree(run)):
            status = "interrupted"
        digest = (run.get("output") or {}).get("digest") if run["status"] == "completed" else None
        master = (digest or {}).get("masterReview") if run["domain"] == "model_3d" else None
        approved = master.get("userApproval") if isinstance(master, dict) else None
        confirmed = (isinstance(approved, dict) and isinstance(sha := approved.get("modelSha256"), str)
                     and sha == master.get("modelSha256") and run.get("final_asset_id") == "glb-" + sha)
        if digest and run["domain"] == "model_3d" and digest.get("libraryApproval"):
            release, source = digest["libraryApproval"], digest.get("master") or {}
            confirmed = (isinstance(release, dict) and bool(release.get("interruptId"))
                         and release.get("channel") in ("in_app", "desktop_os")
                         and bool(source.get("sha256")) and release.get("modelSha256") == source["sha256"]
                         and bool(run.get("final_asset_id"))
                         and run["final_asset_id"] == digest.get("assetId") == release.get("assetId"))
        return {
            "id": run["run_id"], "workflow": run["workflow_id"], "workflowVersion": run["workflow_version"],
            "workflowLabel": defn.label if defn else None, "fits": fits,
            "domain": run["domain"], "title": run["title"], "status": status,
            "currentNode": run.get("current_node"), "currentLabel": node.label if node else None,
            "assetId": run.get("final_asset_id"), "error": run.get("error"), "createdAt": run["created_at"],
            "updatedAt": run["updated_at"], "mode": self._policy_of(root)["mode"],
            "paid": run["package"] is not None,
            "selection": (run.get("input") or {}).get("_selection"),
            "recoverable": fits and status in RECOVERABLE and not ended, "ended": ended,
            "restartable": defn is not None and defn.takes_input_of(run["workflow_version"]),
            "pending": len(self.records.pending_interrupts(root)),
            **({"workers": self._queue.snapshot()} if status in ("queued", "running", "waiting_children", "waiting_human") else {}),
            "passed": digest.get("passed") if digest else None,
            **({"userApproved": True} if confirmed else {}),
        }

    def screenings(self, run_id: str) -> dict[str, Any]:
        """Original-rate evidence of all revisions on the active branch. Read only when the viewer opens."""
        root = self._need(run_id)
        folder = self.tree_dir(root["root_run_id"] or run_id)
        groups, warnings = [], []
        for member in self._latest_tree(root):
            definition = self._to_show(member)
            if not definition:
                continue
            for spec in definition.graphs[member["graph"]].nodes:
                if not spec.screening:
                    continue
                lineage, _, _, unread = self._flow(member)
                warnings.extend(map(str, unread))
                films = {}
                for before, after in zip(lineage, lineage[1:]):
                    if spec.id not in before.next or not self._stepped(before, after):
                        continue
                    film = spec.screening(self._values(member, after))
                    if not film:
                        continue
                    entry = files.portable_request(film, folder)
                    for item in entry["items"]:
                        item.pop("imagePath", None)
                        item.pop("referencePath", None)
                    films[entry["data"]["clip"]["version"]] = entry
                if films:
                    # A person can return to an earlier film. The most recent render need not be the chosen one.
                    current = spec.screening(self._values(member, lineage[-1]))
                    groups.append({"id": member["run_id"], "node": spec.id, "component": member.get("component_id"),
                                   "title": member["title"], "versions": list(films.values()),
                                   "canTrial": member.get("status") in ("cancelled", "waiting_human")
                                   and member.get("current_node") == "component_confirm" and root.get("current_node") == "wait_components",
                                   "current": current["data"]["clip"]["version"] if current else None})
        return {"groups": groups, "warnings": list(dict.fromkeys(warnings))}

    def node_outputs(self, run_id: str, node_ids: list[str]) -> dict[str, dict[str, Any]]:
        """What each step wrote the last time it finished, for the run and for every part that runs the step: the
        result it declares, or without one the state keys it changed (cut down for reading), and the files those point at."""
        run = self._need(run_id)
        root_id = run["root_run_id"] or run_id
        defn = registry.of_run(run)
        folder = self.tree_dir(root_id)
        # A part can be a run of another workflow, whose steps may have the same ids.
        tree = [item for item in self._latest_tree(self._need(root_id)) if item["workflow_id"] == run["workflow_id"]]
        out: dict[str, dict[str, Any]] = {}
        for node_id in node_ids:
            spec = defn.node(node_id)
            items: list[dict[str, Any]] = []
            for member in tree if spec else []:
                if node_id not in {n.id for n in defn.graphs[member["graph"]].nodes}:
                    continue
                lineage = self._flow(member)[0]
                done = [(before, after) for before, after in zip(lineage, lineage[1:])
                        if node_id in before.next and self._stepped(before, after)]
                if not done:
                    continue
                for before, after in (reversed(done) if spec.evaluation else done[-1:]):
                    values = self._values(member, after)
                    evaluated = spec.evaluation(values) if spec.evaluation else None
                    if spec.gives:
                        changed = values.get(spec.gives) or {}
                    else:
                        previous = self._values(member, before)
                        changed = {key: value for key, value in values.items() if previous.get(key) != value}
                    evidence = dict(evaluated or {})
                    pictures = evidence.pop("pictures", {}) if evaluated else changed
                    items.append({
                        "runId": member["run_id"], "title": member["title"], "status": member["status"],
                        "componentId": member.get("component_id"), "at": _iso_to_epoch(after.created_at),
                        "times": 1 if evaluated else len(done), "files": files.found_files(pictures, folder),
                        "values": {} if evaluated else changed if spec.gives else files.brief(changed),
                        **({"evaluation": evidence} if evaluated else {}),
                    })
            out[node_id] = {"nodeId": node_id, "label": spec.label if spec else node_id, "items": items}
        return out

    def _snapshot(self, run, point):
        return positions.snapshot(self._graph(run), self._config(run["run_id"]), point.checkpoint_id)

    def _values(self, run, point):
        return self._snapshot(run, point).values

    def _flow(self, run: dict[str, Any]) -> tuple[list[positions.Position], dict[str, int], set[str], list[Problem]]:
        """Navigation data for this branch. Full states are read only when an operation needs them."""
        edition = registry.of_run(run).version
        mark = (run["graph"], edition, *positions.mark(self.saver, run["run_id"]))
        with self._lock:
            cached = self._flows.get(run["run_id"])
        if cached is not None and cached[0] == mark:
            return cached[1]
        flow = self._read_flow(run, edition)
        if mark[2:] == positions.mark(self.saver, run["run_id"]):
            with self._lock:
                self._flows[run["run_id"]] = (mark, flow)
        return flow

    @staticmethod
    def _stepped(before: Any, after: Any) -> bool:
        """Whether `after` holds the result of the step that was next in `before`. Otherwise the run went back to that step
        with values, which leaves it next."""
        return after.source == "loop" or after.next != before.next

    def _read_flow(self, run, edition):
        unread: list[Problem] = []
        lineage = positions.read(self._graph(run), self._config(run["run_id"]), edition, self._link, unread)
        ran: dict[str, int] = {}
        for before, after in zip(lineage, lineage[1:]):
            if self._stepped(before, after):
                for name in before.next:
                    if not name.startswith("gate_"):
                        ran[name] = ran.get(name, 0) + 1
        ahead = {name.removeprefix("gate_") for name in lineage[-1].next if name != "__start__"} if lineage else set()
        return lineage, ran, ahead, unread

    @staticmethod
    def _node_state(run: dict[str, Any], node_id: str, ran: dict[str, int], ahead: set[str], to_come: set[str] | None) -> str:
        """`to_come`: what the run can still get to from where it stands, None while that is not known."""
        if run["status"] == "failed" and not ahead and node_id == run["current_node"]:
            return "failed"  # after its work: the choice of the next step, or what the run hands on
        if node_id in ahead:
            if run["status"] in ("queued", "running"):
                return "running"
            if run["status"] in ("waiting_human", "waiting_children"):
                return "waiting"
            return "failed" if run["status"] == "failed" else "pending"
        if ran.get(node_id):
            return "done"
        return "skipped" if run["status"] == "completed" or (to_come is not None and node_id not in to_come) else "pending"

    def _kind(self, run: dict[str, Any], defn: WorkflowDefinition) -> RunKind:
        """What is done where this run belongs to, as the input its workflow began with says; a part does the same."""
        while run["parent_run_id"] and (above := self._need(run["parent_run_id"]))["workflow_id"] == run["workflow_id"]:
            run = above
        return defn.kind(run.get("input") or {})

    def _latest_tree(self, run: dict[str, Any]) -> list[dict[str, Any]]:
        found = [run]
        for child in self._latest_children(run["run_id"]):
            found.extend(self._latest_tree(child))
        return found

    @staticmethod
    def _progress_members(members: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """One current review per parent and component, regardless of its dispatch step."""
        selected = {}
        # Mirror records.latest_children: prefer the current branch, then the newest run.
        for item in sorted(members, key=lambda row: (bool(row["parent_interrupt_id"]), row["created_at"], row["run_id"])):
            cid = item.get("component_id")
            key = (item["parent_run_id"], cid, None if cid else item["run_id"])
            selected[key] = item
        return list(selected.values())

    def detail(self, run_id: str) -> dict[str, Any]:
        from .timing import loops

        # A concurrent change after this cursor must still be replayed by the UI.
        cursor, events = self.records.timing_events(self._root(run_id))
        run = self._need(run_id)
        root_id = run["root_run_id"] or run_id
        policy = self._policy_of(root_id)
        tree = self._latest_tree(run)
        defns = {item["run_id"]: self._to_show(item) for item in tree}  # a part can be a run of another workflow
        defn = defns[run_id]
        flows = {item["run_id"]: self._flow(item) if defns[item["run_id"]] else ([], {}, set(), []) for item in tree}
        to_come = {item["run_id"]: defns[item["run_id"]].graphs[item["graph"]].reached(flows[item["run_id"]][2])
                   if flows[item["run_id"]][2] else None for item in tree}
        started: dict[tuple[str, str], float] = {}
        active_steps: dict[str, tuple[str, float]] = {}
        intervals: dict[tuple[str, str], list[tuple[float, float]]] = {}
        boundary = next((e["seq"] for e in reversed(events) if e["kind"] == "rollback" and e["run_id"] == run_id), None)
        historical: dict[str, list[tuple[float, float]]] = {}
        previous_stages: dict[str, list[tuple[float, float]]] = {}
        for event in events:
            key = (event["run_id"], event.get("node_id") or "")
            if boundary is not None and event["seq"] <= boundary:
                if event["kind"] == "node_done" and (run_id == root_id or key[0] in flows):
                    end = event["ts"]
                    historical.setdefault(key[1], []).append((end - float(event["payload"].get("seconds", 0)), end))
                continue
            if event["kind"] == "node_start":
                started[key] = event["ts"]
                active_steps[key[0]] = (key[1], event["ts"])
            elif event["kind"] == "node_done":
                active_steps.pop(key[0], None)
                duration = float(event["payload"].get("seconds", 0))
                intervals.setdefault(key, []).append((event["ts"] - duration, event["ts"]))
            elif event["kind"] == "rollback":
                active_steps.pop(key[0], None)
        nodes: list[dict[str, Any]] = []
        listed: set[str] = set()
        # Progress is for the latest generation, but earlier builds still
        # consumed time. Count overlapping nodes only once per stage.
        node_spans: dict[str, list[tuple[float, float]]] = {}
        child_spans: dict[str, list[tuple[float, float]]] = {}
        stage_spans: dict[str, list[tuple[float, float]]] = {}
        for (owner, node), spans in intervals.items():
            if run_id == root_id or owner in flows:
                node_spans.setdefault(node, []).extend(spans)
            if owner in flows and owner != run_id:
                child_spans.setdefault(owner, []).extend(spans)
        lineage = flows[run["run_id"]][0]
        latest = None

        def current_values():
            nonlocal latest
            if latest is None:
                latest = self._values(run, lineage[-1])
            return latest

        inactive = frozenset()
        if defn and defn.inactive_graphs and lineage and run["graph"] == defn.main:
            inactive = defn.inactive_graphs(current_values())
        labels = (defn.stage_labels(current_values())
                  if defn and defn.stage_labels and lineage and run["graph"] == defn.main else {})
        kinds = {item["run_id"]: self._kind(item, there) for item in tree if (there := defns[item["run_id"]])}
        for graph_name, graph in sorted(defn.graphs.items(), key=lambda kv: kv[0] != defn.main) if defn else ():
            members = [item for item in tree if item["graph"] == graph_name and item["workflow_id"] == run["workflow_id"]]
            component = graph_name != defn.main
            per_part = component and graph.progress_by_component and bool(members) and all(
                m.get("component_id") for m in members)
            if per_part:
                members = self._progress_members(members)
            been = {name for m in members for name in (*flows[m["run_id"]][1], *flows[m["run_id"]][2])}
            for spec in graph.nodes:
                if spec.hidden or spec.id in listed or (kinds[run_id] not in spec.when and spec.id not in been):
                    continue
                listed.add(spec.id)
                spans = node_spans.get(spec.id, [])
                stage_spans.setdefault(spec.stage, []).extend(spans)
                previous_stages.setdefault(spec.stage, []).extend(historical.get(spec.id, ()))
                states = [self._node_state(m, spec.id, flows[m["run_id"]][1], flows[m["run_id"]][2], to_come[m["run_id"]])
                          for m in members]
                if not members and (run["status"] == "completed" or graph_name in inactive):
                    states = ["skipped"]
                nodes.append({
                    "id": spec.id, "label": spec.label, "stage": spec.stage, "by": spec.by, "when": list(spec.when),
                    "saves": spec.saves, "redo": spec.redo, "hears": list(spec.hears), "exports": spec.exports,
                    "canReview": spec.review is not None,
                    "stops": spec.review is not None and policy_rules.stops_at(policy, defn, spec.id),
                    "status": self._aggregate(states),
                    "startedAt": min((started[(m["run_id"], spec.id)] for m in members
                                      if (m["run_id"], spec.id) in started), default=None),
                    "seconds": _elapsed(spans) or None,
                    "times": len(spans) if per_part else sum(flows[m["run_id"]][1].get(spec.id, 0) for m in members),
                    "progress": {"done": states.count("done"), "total": len(states) - states.count("skipped"),
                                 **({"unit": "component"} if per_part else {})} if component else None,
                })
        hidden = {spec.id for graph in defn.graphs.values() for spec in graph.nodes if spec.hidden} if defn else set()
        again = {item["run_id"]: self._steps_to_do_again(item, flows[item["run_id"]][0]) for item in tree}
        titles = {child["child_key"]: child["title"] for child in tree[1:] if child["parent_run_id"] == run["run_id"]}
        for node in nodes:
            node["canRedo"] = node["id"] in again[run["run_id"]]
            named = defn.node(node["id"]).entries
            node["entries"] = [{"key": key, "title": titles.get(child, key)} for key, child in named(current_values()).items()] if named and lineage else []
        reached, closed = {key for snap in lineage for key in snap.next}, self._closed(run) is not None
        stage_targets: dict[str, str] = {}
        for spec in defn.graphs[run["graph"]].nodes if defn else ():
            if spec.id in reached and not closed:
                stage_targets.setdefault(spec.stage, spec.id)
        history = [
            {"checkpointId": snap.checkpoint_id, "nodeId": snap.next[0],
             "at": _iso_to_epoch(snap.created_at)}
            for snap in lineage
            if snap.next and not snap.next[0].startswith("gate_") and snap.next[0] not in hidden | {"__start__"}
        ]
        folder = self.tree_dir(root_id)
        # A key may be repeated by another parent, step or retry. Bind only this exact wait.
        bound = {(child["parent_run_id"], child["parent_interrupt_id"], child["child_key"]): child["run_id"]
                 for child in tree[1:] if child["parent_interrupt_id"]}
        plans = []
        for owner in tree:
            parent = owner["run_id"]
            line = flows[parent][0]
            if not line or owner["status"] != "waiting_children":
                continue
            groups: dict[str, list[dict[str, Any]]] = {}
            for task in line[-1].tasks:
                ident = bound.get((parent, task.link, task.key))
                groups.setdefault(task.link, []).append({
                    "key": task.key, "after": list(task.after), "state": task.state, "runId": ident,
                })
            plans.extend({"parentId": parent, "items": items} for items in groups.values())
        children = []
        for child in tree[1:]:
            there = defns[child["run_id"]]
            node = there.node(child.get("current_node") or "") if there else None
            _, ran, ahead, _ = flows[child["run_id"]]
            active = active_steps.get(child["run_id"])
            spans = child_spans.get(child["run_id"])
            children.append({
                "id": child["run_id"], "graph": child["graph"], "componentId": child.get("component_id"),
                "title": child["title"], "status": child["status"], "currentNode": child.get("current_node"),
                "currentLabel": node.label if node else None, "error": child.get("error"),
                "updatedAt": child["updated_at"],
                # Only completed node intervals on this branch. Never charge a worker for its
                # siblings, the parent's dependency wait, or the time a person spent deciding.
                "stepSeconds": _elapsed(spans) if spans else None,
                "activeStepAt": active[1] if active and child["status"] == "running"
                                and active[0] == child.get("current_node") else None,
                "stopping": self._stopping(child),
                "recoverable": self._fits(child) and child["status"] in RECOVERABLE and self._can_wait_again(child) and not self._ended(child),
                "steps": [{"id": spec.id, "label": spec.label, "canRedo": spec.id in again[child["run_id"]],
                           "status": self._node_state(child, spec.id, ran, ahead, to_come[child["run_id"]])}
                          for spec in (there.graphs[child["graph"]].nodes if there else ())
                          if not spec.hidden and (kinds[child["run_id"]] in spec.when or spec.id in ran or spec.id in ahead)],
                **files.part_pictures(child.get("input"), child.get("output"), folder),
            })
        # A run that failed over it says so itself.
        unread = [{"what": str(exc)} for item in tree if item["status"] != "failed" for exc in flows[item["run_id"]][3]]
        first = {step: n for n, step in enumerate(defn.doubts_first if defn else ())}
        return {
            **self.summary(run, tree=tree), "unfit": self._unfit(run),
            "progressPictures": self.records.progress_pictures(root_id, cursor) if root_id == run_id else [],
            # It has a model that hand touch-ups can be built into.
            "touchUp": defn is not None and defn.touch_step is not None and any(step["nodeId"] == defn.touch_step for step in history),
            # What it has handed over as files.
            "deliveries": [files.delivery(made["folder"], made["archive"]["path"], folder) for spec in (defn.graphs[run["graph"]].nodes if defn else ())
                           if spec.delivers and lineage and (made := current_values().get(spec.gives))],
            "stopping": any(self._stopping(item) for item in tree),
            # The making is over: what was done is not done again, what is left is still carried out.
            "closed": closed,
            # Of a paid run: ended before one of these steps starts, its credits come back.
            "refundUntil": run["package"]["front"]["cloud"]["first"] if run["package"] else [],
            # What it was started with, as it can be handed in again. `selection` of the summary names who works on it.
            "input": {key: value for key, value in (run.get("input") or {}).items() if key != "_selection"},
            "inputPicture": files.input_picture(run.get("input"), folder),
            "stages": [{"id": stage.id, "label": labels.get(stage.id, stage.label), "rerunNodeId": stage_targets.get(stage.id),
                        "seconds": _elapsed(stage_spans.get(stage.id, [])),
                        **({"previousSeconds": _elapsed(previous_stages[stage.id]),
                            "reused": not stage_spans.get(stage.id)} if previous_stages.get(stage.id) else {})}
                       for stage in (defn.stages if defn else ()) if any(node["stage"] == stage.id for node in nodes)],
            "nodes": nodes, "children": children, "workPlans": plans,
            "loops": loops(defn.graphs, (ev for ev in events if ev["workflow_id"] == run["workflow_id"]
                                         and (run_id == root_id or ev["run_id"] in flows))) if defn else [],
            "hasScreenings": any(spec.screening and spec.id in flows[item["run_id"]][1] for item in tree
                                 if (definition := defns[item["run_id"]]) for spec in definition.graphs[item["graph"]].nodes),
            "workerCapacity": self.workers(),
            # Again on reading: a request recorded before its pictures were made portable still shows them.
            "interrupts": [files.portable_request(record["payload"], folder)
                           for record in self.records.pending_interrupts(root_id)],
            "history": history,
            "doubts": sorted([*self.records.doubts(root_id), *unread], key=lambda doubt: first.get(doubt.get("nodeId"), len(first))),
            "spent": self.records.spent(root_id), "policy": policy, "digest": (run.get("output") or {}).get("digest"), "lastSeq": cursor,
        }

    def _steps_to_do_again(self, run: dict[str, Any], lineage: list[Any]) -> set[str]:
        """The steps `rollback` would go back to now, in this run itself."""
        if not self._fits(run) or self._at_work(run) or not self._can_wait_again(run) or self._ended(run) or self._closed(run):
            return set()
        return {name for snap in lineage for name in snap.next}

    @staticmethod
    def _aggregate(states: list[str]) -> str:
        if not states:
            return "pending"
        if all(state == "skipped" for state in states):
            return "skipped"
        if all(state in ("done", "skipped") for state in states):
            return "done"
        for wanted in ("running", "waiting", "failed"):
            if wanted in states:
                return wanted
        return "running" if "done" in states else "pending"
