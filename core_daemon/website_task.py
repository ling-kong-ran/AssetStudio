"""An agent works on a model website until it has one model, or says why not.

`workflow/website_steps.py` opens a session, starts the agent program and closes the session. The tool `provider_browser` hands
what the agent does to `act`. The desktop app (desktop/providerBrowserUse.cjs) carries out one command at a time on the page of the
site and knows nothing about tasks except their id.

What the daemon and the desktop app send each other, and what the agent is told about its task, is declared here.
tests/backend/fixtures/website_contract.json holds one example of every command and every refusal; the tests of both sides read it.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import shutil
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict, get_args

from PIL import Image

from . import provider_login, turn_work
from .i18n import current_locale, tr, use_locale
from .store import PROVIDER_SEEN_WINDOW_S, Problem
from .workflow.records import Records

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- commands to the desktop app
#
# {"type": "provider.browser", "provider": <site>, "task": <Task.id>, "action": ..., ...}
# `task` may be missing only with `session` and `look`: that is the sign-in check, which never takes the page.

# Where in a view: either `element`, or `x` and `y`, a point of its picture.
PLACE = ("element", "x", "y")
# action -> (the fields each command has, the fields it may have). What may have a place has one, only `scroll` can do without.
COMMANDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "look": ((), ()),
    "click": (("view",), PLACE),
    "hover": (("view",), PLACE),
    "press": (("view", "key"), ()),
    "type": (("view", "text"), PLACE),              # replaces what the field there holds
    "upload": (("view", "file"), PLACE),            # `file` is a full path, filled in by the daemon alone
    "scroll": (("direction",), ("view", *PLACE)),   # over the place, which then needs `view`; else over the middle of the page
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
WAIT_S = 100.0      # the most one `wait` of the agent takes, its last view included
TOOL_S = 120        # the most one tool call of the agent may take; its program is told so (ai/commands.py)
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
    unanswered: int         # what the page asked the site for because of the last action and has no answer to yet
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
    text: str                   # at most 1,800 characters of the visible text, those on top of everything first
    elements: list[Element]     # at most 140
    cut: list[Literal["text", "elements"]]  # what of these is not complete
    screenshot: Picture | None  # None when the page gave no picture; then only elements can be clicked


# Why the desktop app refused. All of them mean that the page received nothing, unless the reply says `sent: true`.
ERRORS: dict[str, str] = {
    "STALE_VIEW": "`view` is not the latest view of this page.",
    "PAGE_CHANGED": "The page is no longer what that view showed: another address, scrolled, resized, or the element is gone or different.",
    "NOT_IN_VIEW": "That view has no element with this number, or the point lies outside its picture.",
    "COVERED": "Something else lies over the element, or there is a frame: at that point, or holding the focus.",
    "WRONG_ELEMENT": "What is there takes no text, or no file, or is a list of the system: its entries are clicked, not the list.",
    "PROTECTED_FIELD": "A password, a one-time code or card data. Only the person types these.",
    "OFF_SITE": "The address does not belong to the site.",
    "BUSY": "Another task has the page.",
    "NO_PAGE": "The page did not load, crashed or closed itself, or its window was closed.",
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
    began: bool = False  # the agent has used its tool: the program works, whatever becomes of the session
    finished: threading.Event = field(default_factory=threading.Event)  # set with it: the program has nothing more to do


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
    models: list[Filed]     # downloaded for the task so far


# How long a command is waited for: one for the other site may be running, or the page may be busy with one that got no answer.
REPLY_S = 60.0
GONE_S = PROVIDER_SEEN_WINDOW_S  # the desktop app counts as gone when it has not shown itself for so long
POLL_S = 0.1
PICTURE_SIDE = 1280  # the picture of the task is shown to the agent no larger than the pictures of the page
WAIT_MAX_S = int(WAIT_S - ANSWER_S)  # the most the agent can ask `wait` for


# ---------------------------------------------------------------- what the agent can ask for

# Like COMMANDS. The other commands, and the field `file`, are the daemon's own.
ACTIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "task": ((), ()),
    **{action: COMMANDS[action] for action in ("look", "click", "hover", "press", "type", "scroll", "go")},
    "upload": (("view",), PLACE),
    "wait": (("seconds",), ("element",)),
    "finish": (("outcome", "reason"), ("asset_id", "what")),
}
OUTCOMES: dict[str, tuple[str, ...]] = {"model": ("asset_id",), "needs_person": ("what",), "failed": ()}  # and the field each needs


def _bad(why: str) -> Problem:
    return Problem(422, why, code="BAD_COMMAND")


def _check(action: str, fields: dict[str, Any]) -> None:
    if action not in ACTIONS:
        raise _bad(f"Unknown action {action}. Use one of: {', '.join(ACTIONS)}.")
    must, may = ACTIONS[action]
    if missing := [name for name in must if fields.get(name) is None]:
        raise _bad(f"{action} needs {', '.join(missing)}.")
    if unknown := [name for name in fields if name not in must + may]:
        raise _bad(f"{action} takes no {', '.join(unknown)}.")
    if "x" in may:
        place = set(fields) & set(PLACE)
        if place not in ({"element"}, {"x", "y"}) and (place or action != "scroll"):
            raise _bad(f"{action} needs either element, or x and y.")
        if place and "view" not in fields:
            raise _bad("element, x and y need the view they are from.")
    for name, allowed in (("key", KEYS), ("direction", DIRECTIONS), ("outcome", tuple(OUTCOMES)), ("what", get_args(What))):
        if name in fields and fields[name] not in allowed:
            raise _bad(f"{name} must be one of: {', '.join(allowed)}.")
    if action == "wait" and not 1 <= fields["seconds"] <= WAIT_MAX_S:
        raise _bad(f"seconds must be between 1 and {WAIT_MAX_S}.")
    if action == "finish":
        if {"asset_id", "what"} & set(fields) != set(OUTCOMES[fields["outcome"]]):
            raise _bad("outcome model needs asset_id, needs_person needs what, failed needs neither.")
        if not fields["reason"].strip():
            raise _bad("finish needs a reason in your own words.")


# ---------------------------------------------------------------- the page of a site, first come first served

_turn = threading.Condition()
_queues: dict[tuple[str, str], deque[Any]] = {}  # (library, site) -> who wants the page; the first one has it


def _take_page(key: tuple[str, str], who: Any, cancel: threading.Event, waits: Callable[[], None]) -> bool:
    """False when `cancel` was set first."""
    with _turn:
        queue = _queues.setdefault(key, deque())
        queue.append(who)
        first = queue[0] is who
    if not first:
        waits()
    with _turn:
        while queue[0] is not who and not cancel.is_set():
            _turn.wait(0.2)
        if not cancel.is_set():
            return True
        queue.remove(who)
        _turn.notify_all()
        return False


def _free_page(key: tuple[str, str], who: Any) -> None:
    with _turn:
        _queues[key].remove(who)
        _turn.notify_all()


# ---------------------------------------------------------------- open sessions

@dataclass(eq=False)
class _Open:
    """What this module keeps about a session while it is open."""

    store: Any
    page: tuple[str, str]
    locale: str  # the person's; the calls of the agent carry none
    session: Session | None = None
    upload: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)  # around the next three
    waiting: set[str] = field(default_factory=set)                # commands without an answer yet
    closed: bool = False
    view: dict[str, Any] | None = None                            # the latest one the agent was shown


_opened: dict[Path, _Open] = {}  # the folder of the agent -> its session


def _over(found: _Open) -> bool:
    return found.closed or found.session.cancel.is_set() or found.session.outcome is not None


# ---------------------------------------------------------------- commands

_SILENT = {"ok": False, "code": "NO_ANSWER", "error": "The desktop app did not answer. What you sent may have arrived: look before you do it again."}
_NOT_SENT = {"ok": False, "code": "NO_ANSWER", "error": "The desktop app did not take the command, so nothing was sent.", "sent": False}


def _send(store: Any, command: dict[str, Any], stop: Callable[[], bool], within: float | None = None,
          session: _Open | None = None) -> dict[str, Any]:
    """Every command for the desktop app goes through here: its reply, or `NO_ANSWER` when it gave none.

    `NO_ANSWER` has `sent: false` when the command was still in the queue and could be taken back. Otherwise the app
    has it, and may carry it out. `stop` ends the waiting. Problem `SESSION_OVER` for a session that sends nothing more."""
    ident = f"web_{uuid.uuid4().hex}"
    body = {"type": "provider.browser", **command}
    if session is None:
        store.submit(ident, body, provider=True)
        return _reply(store, ident, stop, within)
    with session.lock:  # `close` takes back what is waiting, and nothing is added after that
        if _over(session):
            raise Problem(409, "This session is over. Stop here.", code="SESSION_OVER")
        store.submit(ident, body, provider=True)
        session.waiting.add(ident)
    try:
        return _reply(store, ident, stop, within)
    finally:
        with session.lock:
            session.waiting.discard(ident)


def _reply(store: Any, ident: str, stop: Callable[[], bool], within: float | None) -> dict[str, Any]:
    started = time.monotonic()
    while True:
        job = store.job(ident)
        if job["status"] in ("succeeded", "failed"):
            store.drop_finished(ident)
            return dict(_NOT_SENT) if job["result"].get("code") == "WITHDRAWN" else job["result"]
        waited = time.monotonic() - started
        gone = job["status"] == "queued" and waited > GONE_S and not store.provider_worker()["online"]
        if stop() or gone or waited > (REPLY_S if within is None else within) or job["status"] == "outcome_unknown":
            if store.withdraw(ident, "nobody waits for this any more"):
                continue  # it is finished now, as withdrawn
            if store.job(ident)["status"] in ("dispatched", "outcome_unknown"):
                return dict(_SILENT)  # the row stays: the app still completes it
            continue
        time.sleep(POLL_S)


def ask(store: Any, site: str, action: Literal["session", "look"], cancel: threading.Event | None = None) -> dict[str, Any]:
    """For the sign-in check: a command that belongs to no task. It never takes the page from one."""
    return _send(store, {"provider": site, "action": action}, (cancel or threading.Event()).is_set)


# ---------------------------------------------------------------- records, kept with the settings of the workflows

def _task_key(task: Task) -> str:
    return f"website_task:{task.id}"


def _read(store: Any, task: Task) -> dict[str, Any]:
    return Records(store).get_setting(_task_key(task)) or {"sessions": [], "result": None}


def _write(store: Any, task: Task, record: dict[str, Any]) -> None:
    Records(store).put_setting(_task_key(task), record)


def by_hand(site: str) -> str:
    """Whose the models are that the person downloads from a site while no agent has its page, in `turn_work`."""
    return f"website:{site}"


def _models(store: Any, whose: str) -> list[Filed]:
    """Downloaded for a task or `by_hand` and still in the library, latest first."""
    found = []
    for ident, at in turn_work.times(store, whose, "asset"):
        try:
            found.append(Filed(assetId=ident, name=store.asset(ident)["name"], at=at))
        except Problem as gone:
            if gone.status != 404:
                raise
    return found


# ---------------------------------------------------------------- the session

def begin(
    store: Any, task: Task, work_dir: Path, cancel: threading.Event, log: Callable[[str], None],
) -> Session | None:
    """Wait for the page of the site, first come first served, and open a session for the agent that works in `work_dir`.

    None when `cancel` was set first. Look at `wall` afterwards: the session before may have run into one. The session is written
    down at once, so that a later one finds it in `Brief.earlier` even when the daemon stops before `close`.
    """
    if task.site not in provider_login.SITES or not 0 < len(task.id) <= 120 or Path(task.id).name != task.id:
        raise ValueError(f"not a task for a website: {task.site} {task.id}")
    page = (str(Path(store.root).resolve()), task.site)
    found = _Open(store, page, current_locale())
    label = provider_login.SITES[task.site]["label"]
    if not _take_page(page, found, cancel, lambda: log(tr("{site} 的网页正被另一个任务使用，排队等待", site=label))):
        return None
    try:
        folder = Path(work_dir).resolve()
        if folder in _opened:
            raise ValueError(f"another session is open in {folder}")
        folder.mkdir(parents=True, exist_ok=True)
        _free_from_the_last(found, task, cancel)
        if task.picture is not None:
            # The site shows the name of the file, so the agent recognises its own work in a list there.
            found.upload = folder / f"{task.id}{Path(task.picture).suffix.lower()}"
            shutil.copyfile(task.picture, found.upload)
        record = _read(store, task)
        # What a session is that nobody closes.
        record["sessions"].append(Earlier(began=time.time(), ended=None, kind="broke_off", what=None, reason=""))
        _write(store, task, record)
        found.session = Session(task, Path(work_dir), cancel, log)
        _opened[folder] = found
        return found.session
    except BaseException:
        _free_page(page, found)
        raise


def _holder_key(site: str) -> str:
    return f"website_page:{site}"


def _free_from_the_last(found: _Open, task: Task, cancel: threading.Event) -> None:
    """The desktop app keeps the page for a task until it hears `release`. A daemon that stopped, or an app that was not there
    when a session ended, leaves it with one that is over, and every other task would be told that it is `BUSY`."""
    records, key = Records(found.store), _holder_key(task.site)
    last = records.get_setting(key)
    if last and last != task.id and found.store.provider_worker()["online"]:
        reply = _send(found.store, {"provider": task.site, "task": last, "action": "release"}, cancel.is_set)
        if not reply["ok"]:
            logger.warning("the page of %s was not released by the session before: %s", task.site, reply.get("code"))
    records.put_setting(key, task.id)


def close(session: Session, last: str = "") -> Outcome:
    """End the session and free the page; to be called in `finally`. "broke_off" when the agent never finished, with `last` as its
    reason: what the agent said last, or what stopped it. The next session is told, and so is the person when they are asked.

    Commands nobody has taken yet are withdrawn, and nothing the agent still asks for reaches the page.
    """
    folder = Path(session.work_dir).resolve()
    found = _opened.get(folder)
    outcome = session.outcome or Outcome("broke_off", reason=last)
    if found is None or found.session is not session:
        return outcome  # closed before
    store, task = found.store, session.task
    try:
        with found.lock:
            found.closed = True
            waiting = list(found.waiting)
        outcome = session.outcome or outcome
        for ident in waiting:
            store.withdraw(ident, "the session is over")
        record = _read(store, task)
        record["sessions"][-1].update(ended=time.time(), kind=outcome.kind, what=outcome.what, reason=outcome.reason)
        _write(store, task, record)
        provider_login.session_ended(store, task.site, outcome.kind, outcome.what, outcome.reason)
        if store.provider_worker()["online"]:
            # Answered after whatever the app still does for this session, so the next one finds the page at rest.
            reply = _send(store, {"provider": task.site, "task": task.id, "action": "release"}, lambda: False)
            if reply["ok"]:
                Records(store).put_setting(_holder_key(task.site), None)
            else:
                logger.warning("the page of %s was not released: %s", task.site, reply.get("code"))
        return outcome
    finally:
        del _opened[folder]
        _free_page(found.page, found)


async def act(store: Any, work_dir: Path | None, action: str, **fields: Any) -> tuple[dict[str, Any], bytes | None]:
    """Carry out one action of the agent that works in `work_dir`: the answer, and a JPEG to go with it.

    `task` answers with a Brief. An action on the page answers with the reply of the desktop app, `ok: false` included; instead of `screenshot` the answer
    has `picture`, the width and height of the JPEG, or None. When the app gave no reply, the code is `NO_ANSWER`.
    What never gets that far is a Problem: `NO_WEBSITE_TASK` when no session is open for the folder, `SESSION_OVER`,
    `BAD_COMMAND`, `MODEL_NOT_FILED`.
    """
    found = _opened.get(Path(work_dir).resolve()) if work_dir is not None else None
    if found is None:
        raise Problem(409, "No task on a website is open for you.", code="NO_WEBSITE_TASK")
    return await asyncio.to_thread(_act, found, action, fields)


def _act(found: _Open, action: str, fields: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
    found.session.began = True
    _check(action, fields)
    task = found.session.task
    if action == "task":
        return _brief(found), _shown_to_the_agent(found.upload)
    if action == "finish":
        return _finish(found, **fields), None
    if action == "upload" and found.upload is None:
        raise _bad("This task has no picture to upload.")
    if action == "wait" and found.view is None:
        raise _bad("Look at the page before you wait for it to change.")
    what = _in_words(found, action, fields)
    if action == "wait":
        found.session.log(what)
        return _answer(found, _wait(found, **fields))
    command = {"provider": task.site, "task": task.id, "action": action, **fields}
    if action == "upload":
        command["file"] = str(found.upload)
    reply = _send(found.store, command, found.session.cancel.is_set, session=found)
    with use_locale(found.locale):
        found.session.log(what if reply["ok"] else tr("{what}：没有成功，{why}", what=what, why=_why(reply)))
    return _answer(found, reply)


def _wait(found: _Open, seconds: float, element: int | None = None) -> dict[str, Any]:
    """Until something differs from the latest view or the time is over, then one view, all of it within WAIT_S."""
    task, stop, started = found.session.task, found.session.cancel.is_set, time.monotonic()
    page = {"provider": task.site, "task": task.id}
    state = {**page, "action": "state", "view": found.view["view"], **({"element": element} if element is not None else {})}
    while (left := started + seconds - time.monotonic()) > 0:
        pause = min(STATE_S, left)
        reply = _send(found.store, {**state, "seconds": pause}, stop, started + WAIT_S - time.monotonic(), found)
        if not reply["ok"] or reply["changed"]:
            break  # also when the page is not what that view showed any more: the view that follows tells
        time.sleep(POLL_S)
    return _send(found.store, {**page, "action": "look"}, stop, max(0.0, started + WAIT_S - time.monotonic()), found)


def _answer(found: _Open, reply: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
    answer, jpeg = dict(reply), None
    if "screenshot" in answer:
        found.view = reply
        shot = answer.pop("screenshot")
        answer["picture"] = {"width": shot["width"], "height": shot["height"]} if shot else None
        jpeg = base64.b64decode(shot["jpeg"]) if shot else None
    return answer, jpeg


def _brief(found: _Open) -> Brief:
    task = found.session.task
    sessions = _read(found.store, task)["sessions"]
    return Brief(
        address=provider_login.SITES[task.site]["url"], file=found.upload.name if found.upload else None,
        description=task.description, good=task.good, now=time.time(), began=sessions[0]["began"], earlier=sessions[:-1],
        models=_models(found.store, task.id)[::-1],
    )


def _shown_to_the_agent(picture: Path | None) -> bytes | None:
    if picture is None:
        return None
    with Image.open(picture) as opened:
        drawn = opened.convert("RGBA")
    drawn.thumbnail((PICTURE_SIDE, PICTURE_SIDE))
    out = io.BytesIO()
    Image.alpha_composite(Image.new("RGBA", drawn.size, "white"), drawn).convert("RGB").save(out, "JPEG", quality=88)
    return out.getvalue()


def _finish(found: _Open, outcome: Any, reason: str, asset_id: str | None = None, what: Any = None) -> dict[str, Any]:
    with found.lock:
        if _over(found):
            raise Problem(409, "This session is over. Stop here.", code="SESSION_OVER")
        if outcome == "model":
            deliver(found.store, found.session.task, asset_id, reason.strip())
        found.session.outcome = Outcome(outcome, asset_id, what, reason.strip())
    found.session.finished.set()
    return {"ok": True}


# ---------------------------------------------------------------- the lines the person reads

def _in_words(found: _Open, action: str, fields: dict[str, Any]) -> str:
    """What the agent does, from the action and its own fields, in the person's language."""
    with use_locale(found.locale):
        listed = {row["n"]: row["name"] for row in (found.view or {}).get("elements", ())}
        name = listed.get(fields.get("element"))  # an icon often has none
        if action == "click":
            return tr("点击“{name}”", name=name) if name else tr("点击画面上的一处")
        if action == "hover":
            return tr("把鼠标移到“{name}”上", name=name) if name else tr("把鼠标移到画面上的一处")
        if action == "press":
            return tr("按下 {key} 键", key=fields["key"])
        if action == "type":
            return tr("填写“{name}”", name=name) if name else tr("填写一个输入框")
        if action == "scroll":
            return tr("向下滚动") if fields["direction"] == "down" else tr("向上滚动")
        if action == "go":
            return tr("打开 {url}", url=fields["url"])
        if action == "upload":
            return tr("上传参考图")
        if action == "wait":
            return tr("等待网页变化")
        return tr("查看网页")


def _why(reply: dict[str, Any]) -> str:
    code = reply.get("code")
    if code in ("STALE_VIEW", "PAGE_CHANGED", "NOT_IN_VIEW"):
        return tr("网页已经变了")
    if code == "COVERED":
        return tr("那里被别的内容挡住了")
    if code == "WRONG_ELEMENT":
        return tr("那里不能这样操作")
    if code == "PROTECTED_FIELD":
        return tr("密码、验证码和银行卡只能由你自己填写")
    if code == "OFF_SITE":
        return tr("这个地址不属于该网站")
    if code == "BUSY":
        return tr("网页正被另一个任务使用")
    if code == "NO_PAGE":
        return tr("网页没有打开，或窗口被关闭了")
    if code == "NO_ANSWER":
        return tr("桌面版没有回应")
    return tr("桌面版报告了错误 {code}", code=code)


# ---------------------------------------------------------------- the result

def _is_filed(store: Any, task: Task, asset_id: str) -> bool:
    return any(model["assetId"] == asset_id for model in _models(store, task.id))


def deliver(store: Any, task: Task, asset_id: str, reason: str = "") -> None:
    """An agent says that this model is the task's result.

    Problem `MODEL_NOT_FILED` when the model was not downloaded for this task or is already the result of another one.
    """
    if not _is_filed(store, task, asset_id):
        raise Problem(409, "This model was not downloaded for your task. `filed` and `models` list those that were.", code="MODEL_NOT_FILED")
    records, owner = Records(store), f"website_model:{asset_id}"
    records.default_setting(owner, task.id)
    if records.get_setting(owner) != task.id:
        raise Problem(409, "This model is already the result of another task.", code="MODEL_NOT_FILED")
    _accept(store, task, asset_id, reason)


def _accept(store: Any, task: Task, asset_id: str, reason: str) -> None:
    _write(store, task, {**_read(store, task), "result": {"assetId": asset_id, "reason": reason}})
    provider_login.session_ended(store, task.site, "model")


def fetched(store: Any, site: str, since: float) -> list[Filed]:
    """What the person downloaded from the site after `since` and has not chosen for a task yet, latest first."""
    return [model for model in _models(store, by_hand(site)) if model["at"] > since]


def choose(store: Any, task: Task, asset_id: str, reason: str) -> None:
    """The person says that this model of `fetched` is the task's result. It may be that of another task as well: they decide."""
    turn_work.hand_over(store, by_hand(task.site), task.id, "asset", asset_id)
    Records(store).default_setting(f"website_model:{asset_id}", task.id)
    _accept(store, task, asset_id, reason)


def delivered(store: Any, task: Task) -> Outcome | None:
    """The result, also after a restart. None without one, and when the model is no longer in the library."""
    result = _read(store, task)["result"]
    if result is None or not _is_filed(store, task, result["assetId"]):
        return None
    return Outcome("model", result["assetId"], None, result["reason"])


def wall(store: Any, site: str) -> Wall | None:
    """What the last session on the site ran into, until the person has dealt with it."""
    found = provider_login.wall(store, site)
    return Wall(**found) if found else None


def clear_wall(store: Any, site: str) -> None:
    """The person says it is dealt with."""
    provider_login.clear_wall(store, site)


def withdraw_leftovers(store: Any) -> int:
    """At the start of the daemon: remove the commands of sessions that ended with it, before anyone can claim them.

    The number of those that were still waiting."""
    return store.drop_provider_commands()
