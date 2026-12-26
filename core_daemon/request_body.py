"""What every HTTP request shares: the base class of the bodies the daemon accepts, and work that ends when nobody waits for its answer."""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Callable, TypeVar

from fastapi import Request
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool

T = TypeVar("T")
# Requests that their sender may stop, by the id it gave them. Who stops one before it has arrived is there first.
_calls: dict[str, threading.Event] = {}


class RequestBody(BaseModel):
    """A field the contract does not name is refused with 422, never dropped: a caller that sends a renamed or
    retired field learns it at once instead of having its value silently ignored."""

    model_config = ConfigDict(extra="forbid")


def stop(call: str) -> None:
    """Ends the work for a request that was sent with `?call=<id>` to a route of `while_connected`. The request still answers, with
    TURN_CANCELLED: only then is what it had done undone."""
    _calls.setdefault(call, threading.Event()).set()


async def while_connected(request: Request, call: Callable[..., T], *args: Any, **options: Any) -> T:
    """`call` in a thread, for as long as somebody waits for the answer: when the window that asked was closed, has given the request
    up or has called `stop`, the models and programs `call` waits for are stopped, as with the stop of a run (`ai.here`, `run_program.run`)."""
    from .i18n import tr
    from .store import Problem
    from .workflow import procs
    from .workflow.types import Cancelled

    named = request.query_params.get("call")
    gone = _calls.setdefault(named, threading.Event()) if named else threading.Event()

    async def look() -> None:  # the body has been read: what comes now is that the other side has hung up
        while (await request.receive())["type"] != "http.disconnect":
            pass
        gone.set()

    def work() -> T:
        with procs.bind(None, "", lambda: "", stop=gone):
            return call(*args, **options)

    looking = asyncio.create_task(look())
    try:
        return await run_in_threadpool(work)
    except Cancelled:
        raise Problem(409, tr("任务已取消"), code="TURN_CANCELLED") from None
    finally:
        looking.cancel()
        _calls.pop(named, None)
