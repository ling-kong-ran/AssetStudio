"""The model websites, for tests of the workflows that use them: the sessions, the sign-in check and the library are the real ones.

Stood in for are the desktop app (website_desktop.py), whose page only says who is signed in, and the agent program, which is a function
of the test here. test_website_run.mjs runs the real ones on websites of its own."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from core_daemon import agent_cli, provider_login, store as store_module, turn_work, website_task
from core_daemon.store import Store
from core_daemon.website_task import Outcome, Session
from core_daemon.workflow.model3d import agent_step

from website_desktop import Desktop, Page

Step = Callable[["Visit"], Any]


class Visit:
    """What the scripted agent has while it works: its session, the tool `provider_browser`, and what it was told."""

    def __init__(self, store: Store, work_dir: Path, instruction: str):
        self.store, self.work_dir, self.instruction = store, work_dir, instruction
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
        self.others: Callable[..., str] = _unexpected  # the agent program in any other scope
        self._desktop: Desktop | None = None
        close = website_task.close

        def closes(session: Session, last: str = "") -> Outcome:
            outcome = close(session, last)
            self.ended.append((session.task.id, outcome))
            return outcome

        monkeypatch.setattr(website_task, "close", closes)
        monkeypatch.setattr(website_task, "POLL_S", 0.01)
        monkeypatch.setattr(agent_cli, "website_cli", lambda store, cli=None: ("claude", "mock"))
        monkeypatch.setattr(agent_cli, "invoke_json", self._judge)
        monkeypatch.setattr(agent_step, "run_cli", self._run_cli)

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

    def _judge(self, prompt: str, **_options: Any) -> dict[str, Any]:
        """The short question of the sign-in check, about the page it was shown."""
        (site,) = (site for site, row in provider_login.SITES.items() if row["domain"] in prompt)
        return {"signedIn": self.signed[site]}

    def _run_cli(self, instruction, work_dir, *, cli, scope, timeout, cancel, on_event, done=None) -> str:
        if scope != "website":
            return self.others(instruction, work_dir, cli=cli, scope=scope, timeout=timeout, cancel=cancel, on_event=on_event)
        self.told.append({"instruction": instruction, "timeout": timeout, "cli": cli})
        visit = Visit(agent_step.gates.context().store, Path(work_dir), instruction)
        self.visits.append(visit)
        on_event({"kind": "tool", "tool": "provider_browser", "text": "click"})
        on_event({"kind": "message", "text": "The page is open."})
        said = self.script.pop(0)(visit)
        assert done is visit.session.finished, "the program is ended when its work is accepted"
        return said if isinstance(said, str) else ""


def _unexpected(instruction, *_args, **_options) -> str:
    raise AssertionError(f"no agent is expected here: {instruction[:120]}")


@pytest.fixture
def websites(monkeypatch) -> Iterator[Websites]:
    """Every website is signed in, and every agent program can work on one, unless a test says otherwise."""
    found = Websites(monkeypatch)
    yield found
    found.offline()
