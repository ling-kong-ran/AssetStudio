"""A stand-in for the part of the desktop app that carries out commands on a model website (desktop/providerCommands.cjs).

It takes one command at a time from the real queue, like the app. The pages it shows are invented here.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import threading
import time
from typing import Any, Callable

from PIL import Image

from core_daemon import website_task
from core_daemon.store import Store

from glb_fixture import _split_glb, sample_glb

NAMES = ("Picture", "What to make", "Make it")
ROLES = ("file", "textbox", "button")


def _jpeg() -> str:
    out = io.BytesIO()
    Image.new("RGB", (64, 40), "white").save(out, "JPEG")
    return base64.b64encode(out.getvalue()).decode()


JPEG = _jpeg()


def model(number: int = 0) -> bytes:
    """A small GLB; another number gives another file."""
    doc, rest = _split_glb(sample_glb())
    doc["asset"]["generator"] = f"stand-in {number}"
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<III4s", 2, 20 + len(text) + len(rest), len(text), b"JSON").join((b"glTF", text)) + rest


def until(condition: Callable[[], Any], seconds: float = 10.0) -> Any:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if found := condition():
            return found
        time.sleep(0.005)
    raise AssertionError("it did not happen in time")


def commands(store: Store) -> list[tuple[str, str]]:
    """(id, status) of every website command that still has a row."""
    with store.write() as db:
        rows = db.execute("SELECT id, status FROM jobs WHERE json_extract(body,'$.type')='provider.browser' ORDER BY created")
        return [(row["id"], row["status"]) for row in rows.fetchall()]


class Page:
    """What the stand-in shows. Called with a command, it answers like the contract says; a test overrides what it needs.
    Like the app it keeps the page of a site for one task until it hears `release`."""

    def __init__(self, names: tuple[str, ...] = NAMES, url: str = "https://example.test/work", **answers: Any):
        self.names, self.url, self.answers = names, url, answers
        self.count = 0
        self.filed: list[dict[str, Any]] = []
        self.holder: dict[str, str] = {}
        self.has_cookies = True

    def view(self, **changes: Any) -> dict[str, Any]:
        self.count += 1
        elements = [{"n": n, "role": role, "name": name, "state": [], "value": None}
                    for n, (role, name) in enumerate(zip(ROLES, self.names), 1)]
        return {"view": f"v{self.count}", **self.page(), "text": " ".join(self.names), "elements": elements,
                "cut": [], "screenshot": {"width": 64, "height": 40, "jpeg": JPEG}, **changes}

    def page(self) -> dict[str, Any]:
        return {"url": self.url, "title": "Work", "unanswered": 0, "downloading": 0, "filed": list(self.filed), "refused": []}

    def refusal(self, command: dict[str, Any], code: str, **changes: Any) -> dict[str, Any]:
        sent = {"sent": False} if command["action"] in website_task.SENDS else {}
        shown = {} if code in website_task.WITHOUT_VIEW else self.view()
        return {"ok": False, "code": code, "error": "words of the app", **sent, **shown, **changes}

    def __call__(self, command: dict[str, Any]) -> dict[str, Any] | None:
        action, site, task = command["action"], command["provider"], command.get("task")
        if action == "release":
            if self.holder.get(site) == task:
                del self.holder[site]
        elif action != "session":
            if self.holder.get(site, task) != task:
                return self.refusal(command, "BUSY")
            if task is not None:
                self.holder[site] = task
        if action in self.answers:
            answer = self.answers[action]
            return answer(command) if callable(answer) else answer
        if action == "session":
            return {"ok": True, "hasCookies": self.has_cookies}
        if action == "release":
            return {"ok": True}
        if action == "state":
            return {"ok": True, "changed": False, **self.page()}
        return {"ok": True, **({"sent": True} if action in website_task.SENDS else {}), **self.view()}


class Desktop:
    """`with Desktop(store, page):` is the app while it runs. A page that answers None took the command and never says how it went."""

    def __init__(self, store: Store, page: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None):
        self.store, self.page = store, page or Page()
        self.commands: list[dict[str, Any]] = []
        self.failure: BaseException | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def actions(self, task: str | None = None) -> list[str]:
        return [c["action"] for c in self.commands if task is None or c.get("task") == task]

    def _run(self) -> None:
        try:
            while not self._stop.wait(0.003):
                job = self.store.claim("desktop", consumer="provider")
                if job is None:
                    continue
                self.commands.append(job["command"])
                reply = self.page(job["command"])
                if reply is not None:
                    self.store.ack(job["id"], "desktop", job["lease"], reply)
        except BaseException as exc:
            self.failure = exc

    def __enter__(self) -> "Desktop":
        self._thread.start()
        until(lambda: self.store.provider_worker()["online"])
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thread.join(10)
        if self.failure is not None:
            raise self.failure
