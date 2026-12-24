"""For whom the package works, and who does it: what stands in for a run where there is none, and the helper that answered."""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Literal

from .. import agent_files, projects
from ..i18n import tr
from ..store import Problem


@dataclass(frozen=True)
class Helper:
    """An agent program of this computer, or a channel to a provider. `model`: "" when the program takes its own."""

    kind: Literal["channel", "program"]
    id: str
    label: str
    model: str = ""
    hears: bool = False


def never() -> bool:
    return False


class _Stop:
    """`stopped` where a `threading.Event` is expected that somebody else sets."""

    def __init__(self, stopped: Callable[[], bool]):
        self.is_set = stopped

    def wait(self, seconds: float) -> bool:
        until = time.monotonic() + seconds
        while not self.is_set():
            left = until - time.monotonic()
            if left <= 0:
                return False
            time.sleep(min(left, 0.1))
        return True


class Outside:
    """The `ctx` of work that belongs to no run: a request, a tool call, a script. It has what the package uses of a `RunContext`.

    `stopped` says whether nobody wants the result any more. `say` gets what a run would write down of the work, as
    `{"kind", "text"}`, and `{"tool", "ok"}` with it for a tool. `program`: the agent program to use, None for the chosen one.
    """

    run_id = root_run_id = node_id = None

    def __init__(self, store: Any, *, stopped: Callable[[], bool] = never,
                 say: Callable[[dict[str, Any]], None] | None = None, program: str | None = None):
        self.store = store
        self.program = None if program == "auto" else program or None
        self.cancel = _Stop(stopped)
        self.project_id = projects.current_project()
        self._say = say

    @cached_property
    def records(self) -> Any:
        from ..workflow.records import Records

        return Records(self.store)

    def check_cancelled(self) -> None:
        if self.cancel.is_set():
            raise Problem(409, tr("任务已取消"), code="TURN_CANCELLED")

    def log(self, text: str, **data: Any) -> None:
        if self._say is not None:
            self._say({"kind": "log", "text": text, **data})

    def tool(self, name: str, text: str = "", ok: bool | None = None) -> None:
        if self._say is not None:
            self._say({"kind": "tool", "tool": name, "text": text, "ok": ok})

    def new_dir(self) -> Path:
        """A folder nobody keeps: whoever asked for it copies what it needs. What is left is cleared away with the other scratch folders."""
        return agent_files.make_scratch_dir(self.store, "outside_")

    # There is no run to keep something for, or to count what was used.

    def kept(self, key: str, action: Callable[[], Any]) -> Any:
        return action()

    def mark(self, key: str) -> None:
        pass

    def marked(self, key: str) -> bool:
        return False

    def spend(self, kind: str, amount: float) -> None:
        pass

    def spent(self) -> dict[str, float]:
        return {}
