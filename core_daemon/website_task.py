"""An agent works on a model website until it has one model, or says why not.

`workflow/website_steps.py` opens a session, starts the agent program and closes the session. The tool `provider_browser` hands
what the agent does to `act`. The desktop app (desktop/providerBrowserUse.cjs) carries out one command at a time on the page of the
site and knows nothing about tasks except their id.

What the daemon and the desktop app send each other, and what the agent is told about its task, is declared here.
tests/backend/fixtures/website_contract.json holds one example of every command and every refusal; the tests of both sides read it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict

# ---------------------------------------------------------------- commands to the desktop app
#
# {"type": "provider.browser", "provider": <site>, "task": <Task.id>, "action": ..., ...}
# `task` may be missing only with `session` and `look`: that is the sign-in check, which never takes the page.

# action -> (the fields each command has, the fields it may have). The place of a click or hover is either `element`, or `x` and `y`.
COMMANDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "look": ((), ()),
    "click": (("view",), ("element", "x", "y")),
    "hover": (("view",), ("element", "x", "y")),
    "press": (("view", "key"), ()),
    "type": (("view", "element", "text"), ()),        # replaces what the field holds
    "upload": (("view", "element", "file"), ()),      # `file` is a full path, filled in by the daemon alone
    "scroll": (("direction",), ("view", "element")),  # over the element, which then needs `view`; else over the middle of the page
    "go": (("url",), ()),
    "state": (("view", "seconds"), ("element",)),     # answers when something differs from that view, or after `seconds`
    "session": ((), ()),
    "release": ((), ()),
}
KEYS = ("Enter", "Escape")
DIRECTIONS = ("up", "down")
# Their replies always say with `sent` whether the page received anything.
SENDS = ("click", "hover", "press", "type", "upload")

STATE_S = 5.0       # the most a `state` command holds the desktop app, which serves both sites one command at a time
ANSWER_S = 20.0     # every other command is answered within this time, with the page as it is by then
WAIT_S = 100.0      # the most one `wait` of the agent takes, its last view included; the tool call may take 120 s
SESSION_S = 1800.0  # the most one session of the agent program takes


# ---------------------------------------------------------------- replies of the desktop app
#
# {"ok": true, ...} or {"ok": false, "code": <one of ERRORS>, "error": <why, in English, for the agent>, ...}
#   look, scroll, go: the fields of View
#   SENDS: `sent` and the fields of View
#   state: `changed` and the fields of Page; session: `hasCookies`; release: nothing more
# A refusal has the fields of View too, except those in WITHOUT_VIEW.


class Element(TypedDict):
    n: int                                      # its number in this view, from 1
    role: str                                   # its ARIA role, given or that of its tag; "file" for a field that takes a file
    name: str                                   # its text or label, at most 120 characters
    state: list[Literal["disabled", "selected"]]
    value: str | None                           # what a field holds, at most 100 characters; None without one and for protected fields


class Filed(TypedDict):
    """A download that is in the library now."""

    assetId: str
    name: str
    at: float  # seconds since 1970, like every time here


class Refused(TypedDict):
    """A download that was not kept."""

    name: str
    reason: str
    at: float


class Page(TypedDict):
    url: str
    title: str
    downloading: int        # downloads that still run
    filed: list[Filed]      # since the task took the page, oldest first
    refused: list[Refused]


class Picture(TypedDict):
    """What is visible. `x` and `y` of a click are pixels of this picture, from its upper left corner."""

    width: int   # at most 1280
    height: int
    jpeg: str    # base64


class View(Page):
    view: str                   # the name of this view; only the latest one of a page can be acted on
    text: str                   # the first 1,800 characters of the visible text
    elements: list[Element]     # at most 140
    screenshot: Picture | None  # None when the page gave no picture; then only elements can be clicked


# Why the desktop app refused. All of them mean that the page received nothing, unless the reply says `sent: true`.
ERRORS: dict[str, str] = {
    "STALE_VIEW": "`view` is not the latest view of this page.",
    "PAGE_CHANGED": "The page is no longer what that view showed: another address, scrolled, resized, or the element is gone or different.",
    "NOT_IN_VIEW": "That view has no element with this number, or the point lies outside its picture.",
    "COVERED": "Something else lies over the element, or there is a frame: at that point, or holding the focus.",
    "WRONG_ELEMENT": "The element takes no text, or no file.",
    "PROTECTED_FIELD": "A password, a one-time code or card data. Only the person types these.",
    "OFF_SITE": "The address does not belong to the site.",
    "BUSY": "Another task has the page.",
    "NO_PAGE": "The page did not load, crashed, or its window was closed.",
    "BAD_COMMAND": "An unknown site or action, or a field that is missing, unknown or of the wrong kind.",
}
WITHOUT_VIEW = ("BUSY", "NO_PAGE", "BAD_COMMAND")
# Any other code is a fault of the desktop app. Then, and when no reply comes, only `sent: false` proves that nothing was sent.


# ---------------------------------------------------------------- tasks and sessions

What = Literal["sign_in", "human_check", "payment", "other"]
Kind = Literal["model", "needs_person", "failed", "broke_off"]


@dataclass(frozen=True)
class Task:
    """One wanted model on one site."""

    id: str               # made from run, part, attempt and try: the same after a restart, at most 120 characters
    site: str             # a key of provider_login.SITES
    picture: Path | None  # the only file the agent can upload
    description: str      # what the person typed, or what the part is; "" only with a picture
    good: str             # what a good result is, in the words of whoever wants the model; "" when they said nothing
    label: str            # what the person calls it, for log lines


@dataclass
class Outcome:
    kind: Kind
    asset_id: str | None = None  # with "model"
    what: What | None = None     # with "needs_person"
    reason: str = ""             # the agent's own words; with "model" what it chose on the page and the price it saw


@dataclass(frozen=True)
class Wall:
    """What only the person can do on this site before anything goes on there."""

    what: What
    reason: str
    at: float


@dataclass
class Session:
    """One start of the agent program for a task. It has the page of the site until `close`."""

    task: Task
    work_dir: Path
    cancel: threading.Event
    log: Callable[[str], None]
    outcome: Outcome | None = None  # what the agent said with an accepted `finish`


class Earlier(TypedDict):
    """A session of the same task that is over."""

    began: float
    ended: float | None  # None when the daemon stopped in the middle of it
    kind: Kind           # then "broke_off"
    what: What | None    # with "needs_person"
    reason: str          # as in Outcome


class Brief(TypedDict):
    """What the action `task` answers. The picture of the task goes with it as a JPEG."""

    address: str            # where the site starts
    file: str | None        # what the picture is called on the site once it is uploaded; None without a picture
    description: str        # as in Task
    good: str               # as in Task
    now: float              # the agent has no clock of its own, and sites write "5 minutes ago"
    began: float            # when the first session of the task began
    earlier: list[Earlier]  # the sessions before this one, oldest first
    models: list[Filed]     # downloaded for the task so far, by earlier sessions and by the person too


def begin(
    store: Any, task: Task, work_dir: Path, cancel: threading.Event, log: Callable[[str], None],
) -> Session | None:
    """Wait for the page of the site, first come first served, and open a session for the agent that works in `work_dir`.

    None when `cancel` was set first. Look at `wall` afterwards: the session before may have run into one. The session is written
    down at once, so that a later one finds it in `Brief.earlier` even when the daemon stops before `close`.
    """
    raise NotImplementedError


def close(session: Session) -> Outcome:
    """End the session and free the page; to be called in `finally`. "broke_off" when the agent never finished.

    Commands nobody has taken yet are withdrawn, and nothing the agent still asks for reaches the page.
    """
    raise NotImplementedError


async def act(store: Any, work_dir: Path, action: str, **fields: Any) -> tuple[dict[str, Any], bytes | None]:
    """Carry out one action of the agent that works in `work_dir`: the answer, and a JPEG to go with it.

    `task` answers with a Brief. An action on the page answers with the reply of the desktop app, `ok: false` included; instead of `screenshot` the answer
    has `picture`, the width and height of the JPEG, or None. Problem `NO_WEBSITE_TASK` when no session is open for the folder.
    """
    raise NotImplementedError


def filed(store: Any, task: Task, since: float = 0.0) -> list[str]:
    """The models that were downloaded for the task after `since`, latest first, also those the person downloaded by hand."""
    raise NotImplementedError


def deliver(store: Any, task: Task, asset_id: str, reason: str = "") -> None:
    """This model is the task's result. An accepted `finish` does it too.

    Problem `MODEL_NOT_FILED` when the model was not downloaded for this task or is already the result of another one.
    """
    raise NotImplementedError


def delivered(store: Any, task: Task) -> Outcome | None:
    """The result, also after a restart. None without one, and when the model is no longer in the library."""
    raise NotImplementedError


def wall(store: Any, site: str) -> Wall | None:
    """What the last session on the site ran into, until the person has dealt with it."""
    raise NotImplementedError


def clear_wall(store: Any, site: str) -> None:
    """The person says it is dealt with."""
    raise NotImplementedError


def withdraw_leftovers(store: Any) -> int:
    """At the start of the daemon: remove the commands of sessions that ended with it, before anyone can claim them.

    The number of those that were still waiting."""
    raise NotImplementedError
