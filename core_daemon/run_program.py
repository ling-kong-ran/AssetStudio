"""Runs a program with a limit on its time and its memory, and ends everything it started.

Callers import the module and call `run_program.run(...)`, so a test replaces one function.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shlex
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .workflow import procs
from .workflow.types import Cancelled

MAX_OUTPUT_BYTES = 4 * 1024 * 1024  # the end of what a program prints is kept, its results are files


def kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        procs.end_tree(proc.pid)
    except Exception:
        pass
    # Wait before killing it by its handle: on Windows a second kill of a program that is still ending makes Python take it for ended.
    try:
        proc.wait(timeout=3.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


class _End:
    """The end of a stream. A run says last how it ended and what it used up, and one that prints in a loop must not
    fill the memory."""

    def __init__(self, limit: int):
        self.limit, self.size = limit, 0
        self.pieces: deque[bytes] = deque()

    def add(self, piece: bytes) -> None:
        self.pieces.append(piece)
        self.size += len(piece)
        while self.pieces and self.size - len(self.pieces[0]) >= self.limit:
            self.size -= len(self.pieces.popleft())

    def kept(self) -> bytes:
        return b"".join(self.pieces)[-self.limit:] if self.limit else b""


def crashed(code: int, *, windows: bool = os.name == "nt") -> bool:
    """Whether a program ended in a way it did not choose. Any other number is its own answer, and may say something about its input.

    On Linux and macOS a signal ended it: a negative number here, and 128 and the number of the signal (up to 31) when a shell script
    had started it. On Windows it is a status of the kind error (0xC0000005: access violation). The largest numbers there are negative
    ones that a program gave: ffmpeg ends with -22, 4294967274, when a video has no sound."""
    return 0xC0000000 <= code < 0xD0000000 if windows else code < 0 or 128 < code < 160


def text(output: bytes, *, console: str | None = "oem" if os.name == "nt" else None) -> str:
    """What a program printed. Programs of today write UTF-8. Windows itself and the older ones write in the encoding of the console,
    which a Chinese Windows has as GBK. One output can hold lines of both kinds."""
    def line(raw: bytes) -> str:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode(console or "utf-8", errors="replace")

    return "\n".join(map(line, output.split(b"\n")))


def words(line: str, *, windows: bool = os.name == "nt") -> list[str]:
    """The words of a command line that a person has typed; quotes hold several together. An open quote raises ValueError.

    On Windows a backslash stands in paths and means something only in front of a double quote."""
    if not windows:
        return shlex.split(line)
    lexer = shlex.shlex(re.sub(r'\\+(?![\\"])', lambda run: 2 * run[0], line), posix=True)
    lexer.whitespace_split, lexer.commenters, lexer.escapedquotes = True, "", "\"'"
    return list(lexer)


# So long a program may still say a last word after `done_event`. What it used up is reported after that word.
DONE_GRACE_S = 15.0


def run(
    cmd: Sequence[str],
    *,
    cwd: Path,
    stdin_bytes: bytes | None = None,
    exchange: Callable[[str], bytes | None] | None = None,
    timeout: float = 120.0,
    env: Mapping[str, str] | None = None,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
    stop_on_result_event: bool = False,
    done_event: threading.Event | None = None,
    on_stdout_line: Callable[[str], None] | None = None,
    on_stderr_line: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    output_to_file: bool = False,
) -> tuple[int, bytes, bytes, bool]:
    """Run a program: its exit code, the last `max_output_bytes` of each stream, and whether it ran out of time.

    Once its work is done it gets a moment to exit by itself and is ended then, which is no failure (exit code 0). That it is done
    says its output (`stop_on_result_event`), or `done_event`, which is set from outside while the program still has to round off.

    In a run the program ends when the run is stopped: `Cancelled`, whatever it had done by then. A caller that has something to do
    first gives a `cancel_event` of its own instead: the program ends when that is set, and the caller gets what it said so far.

    `output_to_file` is for a program that leaves others behind, such as a game editor its crash reporter: they would go on holding a
    pipe. It writes both streams into one file instead; the end of that is the first stream, the second is empty. Nobody reads along."""
    # A line protocol starts with stdin_bytes. Its replies go through the writer thread so a large
    # request cannot block reading or cancellation. None closes stdin, b"" waits for the next line.
    if exchange and (stdin_bytes is None or output_to_file):
        raise ValueError("exchange requires an opening request and piped output")
    pending: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
    if output_to_file and (stop_on_result_event or on_stdout_line or on_stderr_line):
        raise ValueError("output that goes to a file is not read before the end")
    run_stop = procs.stop_event() if cancel_event is None else None
    if run_stop is not None and run_stop.is_set():
        raise Cancelled()
    stop = cancel_event or run_stop
    log = tempfile.TemporaryFile() if output_to_file else None
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "stdin": subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE if log is None else log,
        "stderr": subprocess.PIPE if log is None else subprocess.STDOUT,
        "shell": False,
        "env": dict(env) if env is not None else None,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(list(cmd), **popen_kwargs)
    except BaseException:
        if log is not None:
            log.close()
        raise
    procs.started(proc.pid, str(cmd[0]))
    out, err = _End(max_output_bytes), _End(max_output_bytes)
    reader_errors: list[BaseException] = []
    reader_errors_lock = threading.Lock()
    result_seen = threading.Event()

    def _record_reader_error(exc: BaseException) -> None:
        with reader_errors_lock:
            reader_errors.append(exc)

    def _read_stdout() -> None:
        assert proc.stdout is not None
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                out.add(line)
                decoded: str | None = None
                if on_stdout_line is not None or exchange is not None:
                    decoded = text(line)
                    try:
                        if on_stdout_line is not None:
                            on_stdout_line(decoded)
                        if exchange is not None:
                            reply = exchange(decoded)
                            if reply != b"":
                                pending.put(reply)
                    except BaseException as exc:  # it is raised where the program is waited for
                        _record_reader_error(exc)
                        break
                if stop_on_result_event and b"result" in line:
                    try:
                        obj = json.loads(decoded if decoded is not None else line.decode("utf-8", errors="replace"))
                        if isinstance(obj, dict) and obj.get("event") == "result":
                            result_seen.set()
                    except ValueError:
                        pass
        except (OSError, ValueError):
            pass
        except Exception as exc:
            _record_reader_error(exc)
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def _read_stderr() -> None:
        assert proc.stderr is not None
        try:
            while True:
                # `read1` hands over what is there. `read` would wait for more from a program that outlives this one.
                chunk = proc.stderr.readline() if on_stderr_line is not None else proc.stderr.read1(8192)
                if not chunk:
                    break
                err.add(chunk)
                if on_stderr_line is not None:
                    try:
                        on_stderr_line(text(chunk))
                    except BaseException as exc:
                        _record_reader_error(exc)
                        break
        except (OSError, ValueError):
            pass
        except Exception as exc:
            _record_reader_error(exc)
        finally:
            try:
                proc.stderr.close()
            except Exception:
                pass

    readers = [threading.Thread(target=read, daemon=True) for read in (_read_stdout, _read_stderr)] if log is None else []
    for reader in readers:
        reader.start()

    def _write_stdin() -> None:
        if proc.stdin is None:
            return
        try:
            if stdin_bytes:
                proc.stdin.write(stdin_bytes)
                proc.stdin.flush()
            if exchange is not None:
                while (reply := pending.get()) is not None:
                    proc.stdin.write(reply)
                    proc.stdin.flush()
        except Exception as exc:
            if exchange is not None:
                _record_reader_error(exc)
            elif not isinstance(exc, (BrokenPipeError, OSError)):
                _record_reader_error(exc)
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    t_in: threading.Thread | None = None
    if stdin_bytes is not None:
        t_in = threading.Thread(target=_write_stdin, daemon=True)
        t_in.start()

    deadline = time.monotonic() + max(1.0, float(timeout))
    timed_out = finished = False
    ends_at: float | None = None
    try:
        while proc.poll() is None:
            if (stop is not None and stop.is_set()) or (exchange is not None and reader_errors):
                kill_process_tree(proc)
                break
            now = time.monotonic()
            if ends_at is None:
                if result_seen.is_set():
                    ends_at = min(deadline, now + 2.0)
                elif done_event is not None and done_event.is_set():
                    ends_at = min(deadline, now + DONE_GRACE_S)
            if ends_at is not None and now >= ends_at:
                finished = True
                kill_process_tree(proc)
                break
            if now >= deadline:
                timed_out = True
                kill_process_tree(proc)
                break
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            kill_process_tree(proc)
        procs.ended(proc.pid)
        if exchange is not None:
            pending.put(None)
        if t_in is not None:
            t_in.join(timeout=1.0)
        for reader in readers:
            reader.join(timeout=2.0)
        if log is not None:
            with log:
                log.seek(max(0, log.seek(0, os.SEEK_END) - max_output_bytes))
                out.add(log.read(max_output_bytes))

    # It may also have ended by the hand of `procs.kill_run`. One that ended by itself in this moment has a result.
    if run_stop is not None and run_stop.is_set() and proc.returncode != 0 and not finished:
        raise Cancelled()
    if reader_errors:
        raise reader_errors[0]

    exit_code = 0 if finished else proc.returncode if proc.returncode is not None else -1
    return (exit_code, out.kept(), err.kept(), timed_out)
