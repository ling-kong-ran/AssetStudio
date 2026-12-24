"""Which model websites (Tripo, Meshy) can this user use right now?

Nobody configures this: a user who signed in to Tripo gets Tripo, one who signed in to Meshy gets Meshy. The desktop
app looks at the provider's page (`provider.login`, free and read-only), and every finished generation tells as well.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from .i18n import tr

# id -> {label, url, domain}. The only list of the websites: the desktop app and the interface read the same file.
SITES: dict[str, dict[str, str]] = json.loads(
    (Path(__file__).resolve().parent / "data" / "websites.json").read_text(encoding="utf-8"))
# How long an answer counts. "Not signed in" is asked again soon: the user may be signing in at this moment.
FRESH_S = {True: 900.0, False: 60.0}
CLAIM_WAIT_S = 10.0
ANSWER_WAIT_S = 60.0
POLL_S = 0.2
# Signed in but nothing comes out (no subscription, a changed page): rest the provider after this many in a row.
FAILURES_TO_REST = 2
REST_S = 6 * 3600.0
_NOT_ITS_FAULT = frozenset({"WITHDRAWN", "CANCELED", "LOGIN_REQUIRED", "VIEW_CLOSED", "BUSY"})

_locks: dict[tuple[str, str], threading.Lock] = {}
_locks_guard = threading.Lock()


def _finished(store: Any, provider: str) -> list[tuple[str, str, dict[str, Any], float]]:
    """(type, status, result, created) of the provider's finished commands, newest first."""
    with closing(store.connect()) as db:
        rows = db.execute(
            "SELECT json_extract(body,'$.type') AS type, status, result, created FROM jobs "
            "WHERE json_extract(body,'$.type') IN ('provider.automate','provider.login') "
            "AND json_extract(body,'$.provider')=? AND status IN ('succeeded','failed') "
            "ORDER BY created DESC, id DESC LIMIT 30",
            (provider,),
        ).fetchall()
    return [(r["type"], r["status"], json.loads(r["result"] or "{}"), float(r["created"])) for r in rows]


def known(store: Any, provider: str) -> tuple[bool | None, float]:
    """(signed in, when that was learned) without asking the desktop; (None, 0) when nothing tells."""
    for kind, status, result, created in _finished(store, provider):
        if kind == "provider.login":
            if isinstance(result.get("loggedIn"), bool):
                return result["loggedIn"], created
        elif status == "succeeded" or result.get("submitted") is True:
            return True, created
        elif result.get("code") == "LOGIN_REQUIRED":
            return False, created
    return None, 0.0


def resting(store: Any, provider: str) -> bool:
    """The last generations all failed for a reason other than the sign-in."""
    runs = [
        status == "succeeded" for kind, status, result, created in _finished(store, provider)
        if kind == "provider.automate" and result.get("code") not in _NOT_ITS_FAULT and time.time() - created < REST_S
    ]
    return len(runs) >= FAILURES_TO_REST and not any(runs[:FAILURES_TO_REST])


def check(
    store: Any, provider: str, *, fresh: bool = False, cancel: threading.Event | None = None,
) -> bool | None:
    """Is the user signed in? Asks the desktop unless a recent answer is known; None when it cannot tell.

    `fresh` asks again even so (the person just said they signed in). Steps that ask at the same time share one look.
    """
    asked = time.time()
    with _locks_guard:
        lock = _locks.setdefault((str(store.root), provider), threading.Lock())
    with lock:
        answer, at = known(store, provider)
        if answer is not None and (at >= asked if fresh else time.time() - at < FRESH_S[answer]):
            return answer
        worker = store.provider_worker()
        if not worker["online"] or worker["busy"]:
            return answer  # nobody to ask, or the page is in use by a generation
        return _ask(store, provider, cancel)


def _ask(store: Any, provider: str, cancel: threading.Event | None) -> bool | None:
    ident = f"login_{provider}_{uuid.uuid4().hex}"
    store.submit(ident, {"type": "provider.login", "provider": provider})
    start, wait = time.monotonic(), cancel or threading.Event()
    while True:
        job = store.job(ident)
        if job["status"] in ("succeeded", "failed"):
            answer = (job["result"] or {}).get("loggedIn")
            return answer if isinstance(answer, bool) else None
        waited = time.monotonic() - start
        stopped = wait.is_set() or waited > ANSWER_WAIT_S
        if (stopped or waited > CLAIM_WAIT_S) and job["status"] == "queued":
            store.withdraw(ident, tr("桌面版一直没有接这个任务"))
            return None
        if stopped:
            return None
        wait.wait(POLL_S)


def overview(store: Any) -> list[dict[str, Any]]:
    """The websites and what is known about each, for the interface and for agents; nothing is asked."""
    online = bool(store.provider_worker()["online"])
    return [
        {"id": p, **site, "desktopOnline": online, "loggedIn": known(store, p)[0], "resting": resting(store, p)}
        for p, site in SITES.items()
    ]
