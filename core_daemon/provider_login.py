"""Which model websites can this user use right now?

Nobody configures this. What the last session of an agent on a site found counts first (`session_ended`). When nothing is known,
`check` asks the desktop app whether the site has cookies at all, and then lets the agent program judge what the page shows.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from .i18n import tr
from .store import Problem
from .workflow.records import Records

logger = logging.getLogger(__name__)

# id -> {label, url, domain}. The only list of the websites: the desktop app and the interface read the same file.
SITES: dict[str, dict[str, str]] = json.loads(
    (Path(__file__).resolve().parent / "data" / "websites.json").read_text(encoding="utf-8"))
SOURCES = ("local", "mcp", *SITES)  # what a model that is brought into the library may name as its source
# "Signed in" counts until a session finds otherwise. Anything else is asked again after this time: the user may have signed in.
ASK_AGAIN_S = 600.0
# Signed in but nothing comes out: rest the site after this many failures in a row.
FAILURES_TO_REST = 2
REST_S = 6 * 3600.0  # after this time a failure, or something in the way of a session, says nothing about today
_NOTHING_KNOWN: dict[str, Any] = {"signedIn": None, "at": 0.0, "wall": None, "failures": 0, "failedAt": 0.0}
_ANSWER = {
    "type": "object", "properties": {"signedIn": {"type": ["boolean", "null"]}}, "required": ["signedIn"], "additionalProperties": False,
}

_locks: dict[tuple[str, str], threading.Lock] = {}
_locks_guard = threading.Lock()
_changing = threading.Lock()


def _state(store: Any, site: str) -> dict[str, Any]:
    return Records(store).get_setting(f"website_site:{site}") or dict(_NOTHING_KNOWN)


def _change(store: Any, site: str, **changes: Any) -> None:
    with _changing:
        Records(store).put_setting(f"website_site:{site}", {**_state(store, site), **changes})


def check_source(source: str) -> None:
    """Problem for a source of an incoming model that is none of `SOURCES`."""
    if source not in SOURCES:
        raise Problem(422, tr("没有这个来源：{source}，可以是：{names}", source=source, names=", ".join(SOURCES)))


def known(store: Any, site: str) -> tuple[bool | None, float]:
    """(signed in, when that was learned) without asking anyone; (None, 0) when nothing tells."""
    state = _state(store, site)
    return state["signedIn"], state["at"]


def resting(store: Any, site: str) -> bool:
    """The last sessions there all failed for a reason other than the sign-in."""
    state = _state(store, site)
    return state["failures"] >= FAILURES_TO_REST and time.time() - state["failedAt"] < REST_S


def wall(store: Any, site: str) -> dict[str, Any] | None:
    """{what, reason, at}: what only the person can do there before anything goes on."""
    found = _state(store, site)["wall"]
    return found if found and time.time() - found["at"] < REST_S else None


def clear_wall(store: Any, site: str) -> None:
    found = _state(store, site)["wall"]
    asked_to_sign_in = bool(found) and found["what"] == "sign_in"
    _change(store, site, wall=None, failures=0, **({"signedIn": None, "at": 0.0} if asked_to_sign_in else {}))


def session_ended(store: Any, site: str, kind: str, what: str | None = None, reason: str = "") -> None:
    """What a session of an agent tells about the site (`website_task.Outcome`)."""
    now = time.time()
    if kind == "model":
        _change(store, site, signedIn=True, at=now, wall=None, failures=0)
        return
    changes: dict[str, Any] = {}
    if kind == "needs_person" and what != "other":
        changes["wall"] = {"what": what, "reason": reason, "at": now}
        if what == "sign_in":
            changes.update(signedIn=False, at=now)
    if kind == "failed" or what == "payment":
        state = _state(store, site)
        before = state["failures"] if now - state["failedAt"] < REST_S else 0
        changes.update(failures=before + 1, failedAt=now)
    if changes:
        _change(store, site, **changes)


def check(
    store: Any, site: str, *, fresh: bool = False, cancel: threading.Event | None = None,
) -> bool | None:
    """Is the user signed in? Asks unless a recent answer is known; None when nobody can tell.

    `fresh` asks again even so (the person just said they signed in). Steps that ask at the same time share one answer.
    """
    asked = time.time()
    with _locks_guard:
        lock = _locks.setdefault((str(store.root), site), threading.Lock())
    with lock:
        answer, at = known(store, site)
        if at >= asked or not fresh and (answer is True or time.time() - at < ASK_AGAIN_S):
            return answer
        try:
            answer = _ask(store, site, cancel or threading.Event())
        except _NoAnswer as why:
            logger.info("could not find out whether %s is signed in: %s", site, why)
            return answer
        _change(store, site, signedIn=answer, at=time.time())
        found = _state(store, site)["wall"]
        if answer and found and found["what"] == "sign_in":
            _change(store, site, wall=None)
        return answer


class _NoAnswer(Exception):
    """The question was not answered, which says nothing about the sign-in."""


def _ask(store: Any, site: str, cancel: threading.Event) -> bool | None:
    from . import ai, website_task

    def page(action: Any) -> dict[str, Any]:
        reply = website_task.ask(store, site, action, cancel)
        if not reply["ok"]:
            raise _NoAnswer(reply["code"])  # the page is in use by a task, for example
        return reply

    if not store.provider_worker()["online"]:
        raise _NoAnswer("the desktop app is not running")
    if not page("session")["hasCookies"]:
        return False
    view = page("look")
    if cancel.is_set():
        raise _NoAnswer("cancelled")
    shown = {"url": view["url"], "title": view["title"], "text": view["text"],
             "elements": [{"role": e["role"], "name": e["name"]} for e in view["elements"]]}
    question = (
        f"A browser shows this page of the website {SITES[site]['domain']}. Is the visitor signed in to an "
        'account there? Reply with JSON only: {"signedIn": true}, {"signedIn": false}, or {"signedIn": null} when the page does '
        f"not tell.\n\n{json.dumps(shown, ensure_ascii=False)}"
    )
    try:
        return ai.ask(ai.here(store), question, _signed_in, schema=_ANSWER).value
    except Problem as exc:
        raise _NoAnswer(str(exc)) from exc


def _signed_in(answer: dict[str, Any]) -> bool | None:
    said = answer.get("signedIn")
    if set(answer) != {"signedIn"} or not (said is None or isinstance(said, bool)):
        raise ValueError('answer with {"signedIn": true}, {"signedIn": false} or {"signedIn": null} and nothing else')
    return said


def overview(store: Any) -> list[dict[str, Any]]:
    """The websites and what is known about each, for the interface and for agents; nothing is asked."""
    online = bool(store.provider_worker()["online"])
    return [
        {"id": p, **site, "desktopOnline": online, "loggedIn": known(store, p)[0], "resting": resting(store, p)}
        for p, site in SITES.items()
    ]
