"""For whom the package works, and who does it: what stands in for a run where there is none, and the helper that answered."""
from __future__ import annotations

import contextlib
import os
import threading
import time
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping

from .. import agent_files, mcp_scopes, projects, turn_work
from ..i18n import tr
from ..store import Problem


@dataclass(frozen=True)
class Helper:
    """An agent program of this computer, or a channel to a provider. `model`: "" when the program takes its own."""

    kind: Literal["channel", "program"]
    id: str
    label: str
    model: str = ""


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


_open: dict[str, threading.Event] = {}  # per library: set when the app closes, for the work that is under way then


def _owner(store: Any) -> str:
    """Under what the programs of no run are kept in the table of `workflow.procs`, in the place of a run."""
    return f"outside of runs: {store.root}"


def resume(store: Any) -> None:
    """The app has started: a sign-in to Google Flow that was under way when it closed goes on."""
    from .flow import config as flow

    flow.resume_login(store)


def close(store: Any) -> None:
    """The app closes. The work outside of runs is given up, and its programs end now; a run does that for its own."""
    from ..workflow import procs
    from .flow import config as flow

    flow.close(store)
    if closed := _open.pop(str(store.root), None):
        closed.set()
    procs.kill_run({_owner(store)})


@contextlib.contextmanager
def ends_with_the_app(ctx: Any) -> Iterator[None]:
    """A program that is started in here is ended by `close`, or at the next start when the app ended without a word."""
    from ..workflow import procs

    if ctx.run_id or ctx.store is None:  # a step has said whose it is, and without a library there is no app
        yield
        return
    with procs.bind(ctx.records, _owner(ctx.store), lambda: ""):
        yield


class Outside:
    """The `ctx` of work that belongs to no run: a request, a tool call, a script. It has what the package uses of a `RunContext`.

    `stopped` says whether nobody wants the result any more. `say` gets what a run would write down of the work, as
    `{"kind", "text"}`, and `{"tool", "ok"}` with it for a tool. `program`: the agent program to use, None for the chosen one.
    """

    run_id = root_run_id = node_id = None
    models: Mapping[str, str] = {}

    def __init__(self, store: Any, *, stopped: Callable[[], bool] = never,
                 say: Callable[[dict[str, Any]], None] | None = None, program: str | None = None):
        self.store = store
        self.program = None if program == "auto" else program or None
        self._closed = _open.setdefault(str(store.root), threading.Event()) if store is not None else threading.Event()
        self.cancel = _Stop(lambda: self._closed.is_set() or stopped())
        self.project_id = projects.current_project()
        self._say = say

    @cached_property
    def records(self) -> Any:
        from ..workflow.records import Records

        return Records(self.store)

    def check_cancelled(self) -> None:
        if self._closed.is_set():
            raise Problem(503, tr("服务重启导致本次执行中断，已保留上下文，可点击重试继续"), code="APP_CLOSED")
        if self.cancel.is_set():
            raise Problem(409, tr("任务已取消"), code="TURN_CANCELLED")

    def log(self, text: str, **data: Any) -> None:
        if self._say is not None:
            self._say({"kind": "log", "text": text, **data})

    def tool(self, name: str, text: str = "", ok: bool | None = None, *, seconds: float | None = None) -> None:
        if self._say is not None:
            self._say({"kind": "tool", "tool": name, "text": text, "ok": ok})

    def new_dir(self) -> Path:
        """A folder nobody keeps: whoever asked for it copies what it needs. What is left is cleared away with the other scratch folders."""
        return agent_files.make_scratch_dir(self.store, "outside_")

    def guidance(self) -> str:
        return ""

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


def here(store: Any) -> Any:
    """The step of a run that is at work on `store`, or work outside of any run: the `ctx` for a function that steps, requests and
    tools call alike and that is given only the library.
    What a tool of a session does is given up when the person stops the session. A job it started goes on when the session has ended."""
    from .. import live_turns
    from ..workflow import gates, procs

    try:
        ctx = gates.context()
        if store is None or ctx.store.root == store.root:
            return ctx
    except RuntimeError:
        pass
    if stop := procs.stop_event():
        return Outside(store, stopped=stop.is_set)
    turn = turn_work.CURRENT.get()
    return Outside(store, stopped=lambda: (live_turns.get(turn) or {}).get("status") == "cancelled") if turn else Outside(store)


# ------------------------------------------------------------------------------------------------ who does it


@dataclass(frozen=True)
class Who:
    """Who works with tools, answers a question, judges pictures, draws, and makes videos. None where nobody can: `missing` has the
    reason under the name of the field."""

    agent: Helper | None
    answers: Helper | None
    reviews: Helper | None
    draws: Helper | None
    films: Helper | None
    missing: Mapping[str, Problem]

    def need(self, name: str) -> Helper:
        """The one for `name`, or the error that says why there is none."""
        found = getattr(self, name)
        if found is None:
            raise self.missing[name]
        return found


def require_models() -> None:
    """The switch that keeps the app from asking any model (ASSET_STUDIO_PLANNER_MODE=offline) is an error that says so."""
    mode = os.environ.get("ASSET_STUDIO_PLANNER_MODE", "").strip() or "auto"
    if mode not in ("auto", "offline"):
        raise Problem(503, f"ASSET_STUDIO_PLANNER_MODE={mode}: auto | offline", code="AI_OFFLINE")
    if mode == "offline":
        raise Problem(503, tr("文字设计需要已连接的模型，请检查 Agent 设置"), code="AI_OFFLINE")


def who(ctx: Any, *, scope: str = "all") -> Who:
    """Who would do it now, without starting or asking anybody. `scope`: the tools the work of `agent` needs; not every program can
    work on a website.

    What the person chose does it or nobody does: an unusable channel or a missing program is the error that says so. Only where
    nothing was chosen, the first one that is ready does it, and for a review in a run another program than the builder.
    """
    from . import channels, programs

    if scope not in mcp_scopes.SCOPES:
        raise ValueError(f"no such scope: {scope} (there are {', '.join(mcp_scopes.SCOPES)})")
    store, missing = ctx.store, {}

    def program(name: str | None = None, choose: Callable[..., tuple[str, str]] = programs.resolve_cli) -> Helper:
        found = choose(store, name or ctx.program)[0]
        return Helper("program", found, programs.active_cli_label(store, found))

    def dialogue(chosen: Callable[[Any], dict[str, Any] | None], instead: Callable[[], Helper]) -> Helper:
        require_models()
        if found := chosen(store):
            return by_channel(found)
        asked = instead()
        return replace(asked, model=(getattr(ctx, "models", None) or {}).get(asked.id) or programs.default_model(asked.id) or "")

    def reviewer() -> Helper:
        return program(reviewing_program(ctx))

    def drawer() -> Helper:
        # Read the current root policy even in an already scheduled child.
        # A person explicitly asking for the run's program must see its own
        # error if it is unavailable, even when the global channel works.
        if ctx.run_id and hasattr(ctx, "policy") and ctx.policy().get("imageSource") == "agent":
            return drawing_program(ctx)
        if found := channels.get_active_image_config(store):
            return by_channel(found)
        try:
            return drawing_program(ctx)
        except Problem as exc:
            if exc.code not in ("NO_AGENT_CLI", "AGENT_CLI_UNRESTRICTED"):
                raise
            raise Problem(422, tr("未配置生图渠道。请在「AI 渠道」→「图像与四视图生成」填写 API Key 或配置生图 MCP 扩展。"),
                          code="IMAGE_GEN_NOT_CONFIGURED") from exc

    def films() -> Helper:
        from .flow.config import preferences

        flow = preferences(store)
        if not flow.videos:
            raise Problem(422, tr("未启用 Google Flow 视频"), code="FLOW_DISABLED")
        return Helper("channel", "google_flow", "Google Flow", flow.videoModel)

    def found(name: str, look: Callable[[], Helper]) -> Helper | None:
        try:
            return look()
        except Problem as exc:
            missing[name] = exc
            return None

    at_work = programs.website_cli if scope == "website" else programs.resolve_cli
    return Who(found("agent", lambda: program(choose=at_work)), found("answers", lambda: dialogue(channels.get_active_llm_config, program)),
               found("reviews", lambda: dialogue(channels.get_reviewer_config, reviewer)), found("draws", drawer), found("films", films), missing)


def node_options(ctx: Any, cli: str) -> dict[str, str]:
    pinned = getattr(ctx, "node_agent", {})
    return pinned if pinned.get("cli") == cli else {}


def reviewing_program(ctx: Any) -> str | None:
    """The agent program that judges when no channel does: in a run another one than builds, unless the person named one for all of it.
    None for the chosen one."""
    from . import programs

    return programs.another(ctx.store) if ctx.run_id and not ctx.program else ctx.program


def drawing_program(ctx: Any) -> Helper:
    """The agent program that is asked for a picture when no image channel is set up: the one of the work, else the chosen one, whichever
    it is. Whether it can draw is known once it was asked."""
    from . import programs

    found = programs.resolve_cli(ctx.store, ctx.program)[0]
    return Helper("program", found, programs.active_cli_label(ctx.store, found), (getattr(ctx, "models", None) or {}).get(found, ""))


def by_channel(config: Mapping[str, Any]) -> Helper:
    """The channel of a configuration of `channels`."""
    return Helper("channel", config["id"], config["name"], config["model"])
