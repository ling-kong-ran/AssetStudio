"""The model websites, for tests of the workflows that use them: the sessions, the sign-in check and the library are the real ones.

Stood in for are the desktop app (website_desktop.py), whose page only says who is signed in, and the process of the agent program,
which is a function of the test here. test_website_run.mjs runs the real ones on websites of its own."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from core_daemon import ai, provider_login, run_program, store as store_module, turn_work, website_task
from core_daemon.ai import agent
from core_daemon.ai.commands import UNTRUSTED_CONTENT_NOTICE
from core_daemon.ai.work import Helper
from core_daemon.store import Store
from core_daemon.website_task import Outcome, Session
from core_daemon.workflow import gates

from other_programs import installed
from website_desktop import Desktop, Page

Step = Callable[["Visit"], Any]


class Visit:
    """What the scripted agent has while it works: its session, the tool `provider_browser`, and what it was told."""

    def __init__(self, store: Store, work_dir: Path, instruction: str):
        self.store, self.work_dir, self.instruction = store, work_dir, instruction
        self.says = "The page is open."  # besides what the step returns, its last word
        self.session: Session = website_task._opened[work_dir.resolve()].session
        self.task = self.session.task

    def act(self, action: str, **fields: Any) -> dict[str, Any]:
        return asyncio.run(website_task.act(self.store, self.work_dir, action, **fields))[0]

    def download(self, glb: Path) -> str:
        return download(self.store, self.task, glb)

    def finish(self, outcome: Outcome) -> None:
        said = {"outcome": outcome.kind, "asset_id": outcome.asset_id, "what": outcome.what, "reason": outcome.reason}
        self.act("finish", **{name: value for name, value in said.items() if value is not None})

    def make(self, glb: Path, reason: str = "low-poly model without texture, 20 credits") -> None:
        self.finish(Outcome("model", asset_id=self.download(glb), reason=reason))


def download(store: Store, task: website_task.Task, glb: Path) -> str:
    """A GLB arrives while this task has the page. `POST /assets` files it like this."""
    with turn_work.use(task.id):
        return store.import_path(glb, source=task.site)["id"]


def fetch(store: Store, site: str, glb: Path) -> str:
    """The person downloads a GLB while no task has the page. `POST /assets` files it like this."""
    with turn_work.use(website_task.by_hand(site)):
        return store.import_path(glb, source=site)["id"]


class Websites:
    """`script` holds what the agent does in each of its sessions, in order: a function of the `Visit`."""

    def __init__(self, monkeypatch) -> None:
        self.script: list[Step] = []
        self.visits: list[Visit] = []
        self.told: list[dict[str, Any]] = []        # what every start of the agent program was given
        self.ended: list[tuple[str, Outcome]] = []  # (task id, outcome) of every session, those without a program too
        self.signed: dict[str, bool | None] = {site: True for site in provider_login.SITES}  # what the pages show
        self.checked: list[str] = []                # the sites whose page was asked who is signed in
        self.others: Callable[..., agent.Said] = _unexpected  # `ai.agent.run_session` in any other scope
        self._session, self._start = agent.run_session, run_program.run
        self._desktop: Desktop | None = None
        close = website_task.close

        def closes(session: Session, last: str = "") -> Outcome:
            outcome = close(session, last)
            self.ended.append((session.task.id, outcome))
            return outcome

        monkeypatch.setattr(website_task, "close", closes)
        monkeypatch.setattr(website_task, "POLL_S", 0.01)
        installed(monkeypatch, "claude")
        for module in (agent, ai):
            monkeypatch.setattr(module, "run_session", self._run_session)
        monkeypatch.setattr(run_program, "run", self._run)

    def online(self, store: Store) -> None:
        """The desktop app runs, until `offline`."""
        assert self._desktop is None
        self._desktop = Desktop(store, self._page()).__enter__()

    def offline(self) -> None:
        desktop, self._desktop = self._desktop, None
        if desktop is not None:
            desktop.__exit__()
            store_module._PROVIDER_SEEN[str(desktop.store.root)] = 1.0  # it was there, a long time ago

    def _page(self) -> Page:
        def session(command: dict[str, Any]) -> dict[str, Any]:
            self.checked.append(command["provider"])
            return {"ok": True, "hasCookies": self.signed[command["provider"]] is not False}

        return Page(session=session)

    def _judge(self, question: str) -> agent.Said:
        """The short question of the sign-in check, about the page it was shown."""
        (site,) = (site for site, row in provider_login.SITES.items() if row["domain"] in question)
        return agent.Said(json.dumps({"signedIn": self.signed[site]}), Helper("program", "claude", "Claude Code"))

    def _run_session(self, ctx, instruction, work_dir, *, scope, **options) -> agent.Said:
        if options.get("schema") is provider_login._ANSWER:
            return self._judge(instruction)
        return (self._session if scope == "website" else self.others)(ctx, instruction, work_dir, scope=scope, **options)

    def _run(self, argv, *, cwd=None, stdin_bytes=None, timeout=None, done_event=None, on_stdout_line=None, **options):
        """In place of the process of Claude Code on a website. Any other program is started."""
        if argv[0] != "/programs/claude":
            return self._start(argv, cwd=cwd, stdin_bytes=stdin_bytes, timeout=timeout, done_event=done_event, on_stdout_line=on_stdout_line, **options)
        instruction = stdin_bytes.decode().removeprefix(UNTRUSTED_CONTENT_NOTICE + "\n\n")
        self.told.append({"instruction": instruction, "timeout": timeout})
        visit = Visit(gates.context().store, Path(cwd), instruction)
        self.visits.append(visit)
        lines = []

        def say(**event: Any) -> None:
            lines.append(json.dumps(event) + "\n")
            on_stdout_line(lines[-1])

        say(type="assistant", message={"content": [{"type": "tool_use", "name": "provider_browser", "input": {"action": "click"}}]})
        said = self.script.pop(0)(visit)
        if visit.says:
            say(type="assistant", message={"content": [{"type": "text", "text": visit.says}]})
        assert done_event is visit.session.finished, "the program is ended when its work is accepted"
        say(type="result", subtype="success", is_error=False, result=said if isinstance(said, str) else "")
        return 0, "".join(lines).encode(), b"", False


def _unexpected(_ctx, instruction, *_args, **_options) -> agent.Said:
    raise AssertionError(f"no agent is expected here: {instruction[:120]}")


@pytest.fixture
def websites(monkeypatch) -> Iterator[Websites]:
    """Every website is signed in, and every agent program can work on one, unless a test says otherwise."""
    found = Websites(monkeypatch)
    yield found
    found.offline()
