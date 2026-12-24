"""Stands in for the model websites: `website_task` with the signatures of its contract, kept in memory like a library would
keep it on disk, and a scripted agent in place of the agent program. No page, no desktop app and no real site is involved."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

from core_daemon import agent_cli, provider_login, website_task
from core_daemon.store import Problem, Store
from core_daemon.website_task import Outcome, Session, Task, Wall
from core_daemon.workflow.model3d import agent_step

Step = Callable[["Visit"], Any]


class Visit:
    """What the scripted agent has while it works: its session, and what it was told."""

    def __init__(self, websites: "Websites", store: Store, session: Session, instruction: str):
        self.websites, self.store, self.session, self.instruction = websites, store, session, instruction
        self.task = session.task

    def download(self, glb: Path) -> str:
        return self.websites.download(self.store, self.task, glb)

    def finish(self, outcome: Outcome) -> None:
        self.session.outcome = outcome
        if outcome.kind == "model":
            website_task.deliver(self.store, self.task, outcome.asset_id, outcome.reason)

    def make(self, glb: Path, reason: str = "low-poly model without texture, 20 credits") -> None:
        self.finish(Outcome("model", asset_id=self.download(glb), reason=reason))


class Websites:
    """`script` holds what the agent does in each of its sessions, in order: a function of the `Visit`."""

    def __init__(self, monkeypatch) -> None:
        self.script: list[Step] = []
        self.visits: list[Visit] = []
        self.told: list[dict[str, Any]] = []        # what every start of the agent program was given
        self.ended: list[tuple[str, Outcome]] = []  # (task id, outcome) of every session, those without a program too
        self.files: list[tuple[str, str, float]] = []
        self.results: dict[str, Outcome] = {}
        self.walls: dict[str, Wall] = {}
        self.signed: dict[str, bool | None] = {site: True for site in provider_login.SITES}
        self.looks: list[tuple[str, bool]] = []     # the sign-in checks: (site, fresh)
        self.resting: set[str] = set()
        self.pages = {site: threading.Lock() for site in provider_login.SITES}
        self.open: dict[Path, tuple[Store, Session]] = {}
        self.others: Callable[..., str] = _unexpected  # the agent program in any other scope
        for name in ("begin", "close", "filed", "deliver", "delivered", "wall", "clear_wall"):
            monkeypatch.setattr(website_task, name, getattr(self, name))
        monkeypatch.setattr(provider_login, "known", lambda store, site: (self.signed[site], time.time()))
        monkeypatch.setattr(provider_login, "check", self.check)
        monkeypatch.setattr(provider_login, "resting", lambda store, site: site in self.resting)
        monkeypatch.setattr(agent_cli, "website_cli", lambda store, cli: ("claude", "mock"))
        monkeypatch.setattr(agent_step, "run_cli", self.run_cli)

    # -- website_task

    def begin(self, store, task: Task, work_dir: Path, cancel, log) -> Session | None:
        while not self.pages[task.site].acquire(timeout=0.02):
            if cancel.is_set():
                return None
        session = Session(task, work_dir, cancel, log)
        self.open[work_dir] = (store, session)
        return session

    def close(self, session: Session) -> Outcome:
        self.open.pop(session.work_dir)
        outcome = session.outcome or Outcome("broke_off")
        self.ended.append((session.task.id, outcome))
        if outcome.kind == "needs_person":
            self.walls[session.task.site] = Wall(outcome.what, outcome.reason, time.time())
        self.pages[session.task.site].release()
        return outcome

    def filed(self, store, task: Task, since: float = 0.0) -> list[str]:
        return [asset for owner, asset, at in reversed(self.files) if owner == task.id and at >= since]

    def deliver(self, store, task: Task, asset_id: str, reason: str = "") -> None:
        if asset_id not in self.filed(store, task) or any(
                r.asset_id == asset_id for owner, r in self.results.items() if owner != task.id):
            raise Problem(409, "not a model of this task", code="MODEL_NOT_FILED")
        self.results[task.id] = Outcome("model", asset_id=asset_id, reason=reason)

    def delivered(self, store, task: Task) -> Outcome | None:
        return self.results.get(task.id)

    def wall(self, store, site: str) -> Wall | None:
        return self.walls.get(site)

    def clear_wall(self, store, site: str) -> None:
        self.walls.pop(site, None)

    # -- around it

    def check(self, store, site: str, fresh: bool = False, cancel=None) -> bool | None:
        self.looks.append((site, fresh))
        return self.signed[site]

    def download(self, store: Store, task: Task, glb: Path) -> str:
        """A GLB arrives while this task was the last to have the page, whoever pressed the button."""
        asset = store.import_path(glb, source=task.site)["id"]
        self.files.append((task.id, asset, time.time()))
        return asset

    def run_cli(self, instruction, work_dir, *, cli, scope, timeout, cancel, on_event) -> str:
        if scope != "website":
            return self.others(instruction, work_dir, cli=cli, scope=scope, timeout=timeout, cancel=cancel, on_event=on_event)
        self.told.append({"instruction": instruction, "timeout": timeout, "cli": cli})
        store, session = self.open[Path(work_dir)]
        visit = Visit(self, store, session, instruction)
        self.visits.append(visit)
        on_event({"kind": "tool", "tool": "provider_browser", "text": "click"})
        on_event({"kind": "message", "text": "The page is open."})
        self.script.pop(0)(visit)
        return "done"


def _unexpected(instruction, *_args, **_options) -> str:
    raise AssertionError(f"no agent is expected here: {instruction[:120]}")


def connect(store: Store) -> None:
    """What the desktop app's poll does: it counts as connected."""
    store.claim("desktop", consumer="provider")
