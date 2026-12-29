"""What the code below a workflow node needs to know of its run without being handed it: whether the run was stopped, its log, and
where to record the child processes it starts, so that a cancel or a restart can end them.

A process is identified by its pid AND its OS creation time, because pids are reused.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from .types import Cancelled

logger = logging.getLogger(__name__)

_CREATION_TOLERANCE_S = 0.5
_binding: contextvars.ContextVar[Binding | None] = contextvars.ContextVar("workflow_proc_binding", default=None)
_live_lock = threading.Lock()
_live: dict[tuple[int, float], str] = {}


@dataclass(frozen=True)
class Binding:
    records: Any  # None: nobody has said where to record its programs
    run_id: str
    node_id: Callable[[], str]
    stop: threading.Event | None = None
    log: Callable[..., None] | None = None
    emit: Callable[[str, dict[str, Any]], None] | None = None


@contextlib.contextmanager
def span(activity: str, *, succeeded: Callable[[], bool] | None = None,
         program: str | None = None, model: str | None = None) -> Iterator[None]:
    """One measured operation. A result can also signal failure without raising inside this scope."""
    owner = _binding.get()
    if not owner or not owner.emit:
        yield
        return
    started, clock = time.time(), time.monotonic()
    finished = False
    try:
        yield
        finished = succeeded is None or succeeded()
    finally:
        info = {"activity": activity, "start": started, "seconds": time.monotonic() - clock, "ok": finished}
        if program and model:
            info.update(program=program, model=model)
        owner.emit("activity", info)


@contextlib.contextmanager
def bind(records: Any, run_id: str, node_id: Callable[[], str], *, stop: threading.Event | None = None,
         log: Callable[..., None] | None = None, emit: Callable[[str, dict[str, Any]], None] | None = None) -> Iterator[None]:
    """Everything called in here belongs to the run `run_id`. A new thread does not, unless it is started with `copy_context()`."""
    token = _binding.set(Binding(records, run_id, node_id, stop, log, emit))
    try:
        yield
    finally:
        _binding.reset(token)


@contextlib.contextmanager
def recorded(records: Any) -> Iterator[None]:
    """Programs started in here are recorded in `records`, unless a run records them already."""
    binding = _binding.get() or Binding(None, "", lambda: "")
    if binding.records is not None:
        yield
        return
    with bind(records, binding.run_id, binding.node_id, stop=binding.stop, log=binding.log, emit=binding.emit):
        yield


# The folder of every agent session of this process -> whom its tools work for; None once it is over.
_sessions: dict[str, Binding | None] = {}


@contextlib.contextmanager
def session(folder: Path, stop: threading.Event) -> Iterator[None]:
    """An agent program works in `folder` in here. Its tools run in our service and not in the program, so ending that does not end
    them: what they start belongs to the run this is called for, and `stop` ends it."""
    key, owner = str(Path(folder).resolve()), _binding.get() or Binding(None, "", lambda: "")
    _sessions[key] = Binding(owner.records, owner.run_id, owner.node_id, stop, owner.log, owner.emit)
    try:
        yield
    finally:
        _sessions[key] = None


@contextlib.contextmanager
def tool(folder: str | None) -> Iterator[None]:
    """One tool of the agent session in `folder` is at work in here. `Cancelled` when that was stopped or is over: nobody waits for what
    a call does that comes late. Nothing for a caller that works in no folder of ours."""
    key = str(Path(folder).resolve()) if folder else None
    if key not in _sessions:
        yield
        return
    token = _binding.set(_sessions[key])
    try:
        if _binding.get() is None:
            raise Cancelled()
        check_stop()
        yield
    finally:
        _binding.reset(token)


def stop_event() -> threading.Event | None:
    """Set once the run this is called for was stopped. None outside of a run."""
    binding = _binding.get()
    return binding.stop if binding else None


def stopped() -> bool:
    stop = stop_event()
    return stop is not None and stop.is_set()


def check_stop() -> None:
    """Raises `Cancelled` once the run this is called for was stopped, for long work below a step. Nothing outside of a run."""
    if stopped():
        raise Cancelled()


def carried(work: Callable[..., Any]) -> Callable[..., Any]:
    """`work` for the threads of a pool: every piece belongs to the run that hands it over, and none begins once that was stopped."""
    context = contextvars.copy_context()

    def piece(*args: Any, **options: Any) -> Any:
        check_stop()
        return work(*args, **options)

    return lambda *args, **options: context.copy().run(piece, *args, **options)


@contextlib.contextmanager
def turn(lock: Any) -> Iterator[None]:
    """Holds a lock that somebody else may hold for minutes. A stop ends the waiting."""
    while not lock.acquire(timeout=0.5):
        check_stop()
    try:
        yield
    finally:
        lock.release()


def log(text: str, *, picture: Path | None = None) -> None:
    """A line and optionally a finished picture from a tool of this run. Nothing outside of a run."""
    binding = _binding.get()
    if binding and binding.log:
        if picture is not None:
            binding.log(text, picture=picture)
        else:
            binding.log(text)


def creation_time(pid: int) -> float | None:
    """Creation time of a live process in seconds, or None when there is no such process."""
    if os.name == "nt":
        return _creation_time_windows(pid)
    return _creation_time_posix(pid)


def _creation_time_windows(pid: int) -> float | None:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.OpenProcess(0x1000 | 0x100000, False, pid)  # QUERY_LIMITED_INFORMATION | SYNCHRONIZE
    if not handle:
        return None
    try:
        if kernel32.WaitForSingleObject(handle, 0) != 0x102:  # WAIT_TIMEOUT: still running
            return None
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel32.GetProcessTimes(handle, *(ctypes.byref(item) for item in (created, exited, kernel, user))):
            return None
        ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
        return ticks / 1e7 - 11644473600.0
    finally:
        kernel32.CloseHandle(handle)


def _creation_time_posix(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            raw = handle.read().decode("utf-8", errors="replace")
        fields = raw[raw.rindex(")") + 2:].split()
        if fields[0] == "Z":
            return None
        # starttime counts clock ticks since boot; add the boot time so every platform returns epoch seconds.
        with open("/proc/stat", "rb") as handle:
            boot = next(int(line.split()[1]) for line in handle if line.startswith(b"btime "))
        return boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        pass
    try:
        out = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=5.0, check=False
        ).stdout.strip()
        return time.mktime(time.strptime(out)) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def same_process(pid: int, started: float) -> bool:
    now = creation_time(pid)
    return now is not None and abs(now - started) <= _CREATION_TOLERANCE_S


def end_tree(pid: int) -> None:
    """Tell the process and its children to end now. Whoever calls knows that `pid` is still the process they mean."""
    if os.name == "nt":
        root = os.environ.get("SystemRoot", r"C:\Windows")
        subprocess.run(
            [os.path.join(root, "System32", "taskkill.exe"), "/F", "/T", "/PID", str(pid)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=10.0, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    else:
        import signal

        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except OSError:
            logger.warning("could not signal process %s", pid, exc_info=True)


def kill_tree(pid: int, started: float) -> bool:
    """End the process and its children, but only when it is still the process that was recorded."""
    if not same_process(pid, started):
        return False
    end_tree(pid)
    deadline = time.monotonic() + 3.0
    while same_process(pid, started) and time.monotonic() < deadline:
        time.sleep(0.02)
    return not same_process(pid, started)


def started(pid: int, name: str) -> None:
    """Record a child process of the node that is running in this context. No-op outside a workflow."""
    binding = _binding.get()
    created = creation_time(pid)
    if binding is None or binding.records is None or created is None:
        return
    with _live_lock:
        _live[(pid, created)] = binding.run_id
    binding.records.add_proc(pid, created, binding.run_id, binding.node_id(), name)


def ended(pid: int) -> None:
    binding = _binding.get()
    if binding is None or binding.records is None:
        return
    with _live_lock:
        keys = [key for key in _live if key[0] == pid]
        for key in keys:
            del _live[key]
    for key in keys:
        binding.records.remove_proc(key[0], key[1])


@contextlib.contextmanager
def track(proc: subprocess.Popen, name: str) -> Iterator[subprocess.Popen]:
    started(proc.pid, name)
    try:
        yield proc
    finally:
        ended(proc.pid)


def kill_run(run_ids: set[str]) -> int:
    """End the tracked processes of these runs (cancel). The owning node notices through the exit code."""
    with _live_lock:
        targets = [key for key, run_id in _live.items() if run_id in run_ids]
    return sum(1 for pid, created in targets if kill_tree(pid, created))


def kill_leftovers(records: Any) -> int:
    """At startup: end processes recorded by a backend that is gone, then forget them. What this one has started already goes on."""
    killed = 0
    with _live_lock:
        own = set(_live)
    for row in records.procs():
        if (int(row["pid"]), float(row["started"])) in own:
            continue
        if kill_tree(int(row["pid"]), float(row["started"])):
            killed += 1
            logger.info("ended leftover workflow process %s (%s)", row["pid"], row.get("name"))
        records.remove_proc(row["pid"], row["started"])
    return killed
