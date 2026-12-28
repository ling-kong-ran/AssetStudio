"""A request to a provider of models or pictures.

`send` ends it when the work it is for is stopped, `patiently` asks again after a failure that passes, and `without_key` keeps the
key out of every text a person, a model or a log gets to see.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence, TypeVar

import httpx

from .. import const
from ..i18n import tr
from ..store import PASSING_ANSWERS, Passing, Problem
from ..workflow import procs

T = TypeVar("T")
LOOKS_S = 0.2  # how often a wait looks whether the work is still wanted
# A service that is overloaded or has broken off is asked again after these pauses (seconds), and so is an agent program whose service
# hiccuped before it changed anything. A run is patient on purpose, about 18 minutes: giving up costs a part of a model one of its few
# attempts although nothing was tried. Elsewhere somebody is waiting for the answer.
PAUSES = (5.0, 15.0, 40.0, 120.0, 300.0, 600.0)
SHORT_PAUSES = (5.0, 15.0)


class TimeUp(Problem):
    """It took longer than it may."""


@contextmanager
def limited(limit: str, instead: float | None = None) -> Iterator[float]:
    """The seconds that the entry `limit` of the limits (`const.py`) allows; when they are over in here, the error says where a person
    can change them. `instead`: a time that is not one of the app, such as that of a step of a workflow package. Then it says nothing."""
    try:
        yield const.const(limit) if instead is None else instead
    except TimeUp as exc:
        if instead is not None:
            raise
        raise TimeUp(exc.status, tr("{reason}。可以在「设置 → 运行限制」里把「{limit}」改长", reason=str(exc), limit=const.shown(limit)),
                     code=exc.code) from exc


def without_key(text: str, key: str | None) -> str:
    """The words of a provider or of an error, as they may be shown: some providers repeat the key they refuse, and an error of the
    connection can quote the header it stands in. Shorten a text afterwards, or half of the key stays."""
    for one in {key, repr(key)[1:-1]} if key else ():  # a line break in a key is spelled out where an error quotes it
        text = text.replace(one, "***")
    return text


@dataclass(frozen=True)
class Reply:
    """What came back, whatever its status is."""
    status: int
    data: bytes = field(repr=False)
    key: str = field(default="", repr=False)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def body(self) -> Any:
        """The JSON, or None when it is none."""
        try:
            return json.loads(self.data)
        except ValueError:
            return None

    @property
    def said(self) -> str:
        """The text, for an error. It does not contain the key. A web page that came instead of an answer is not shown whole."""
        text = without_key(self.data.decode("utf-8", errors="replace"), self.key)
        return text if len(text) <= 2000 else text[:2000] + "…"

    @property
    def passes(self) -> bool:
        """Whether this refusal goes away by itself. OpenAI also answers 429 when the account has no credit left."""
        if self.status not in PASSING_ANSWERS:
            return False
        body = self.body
        error = body.get("error") if isinstance(body, dict) else None
        return not (isinstance(error, dict) and error.get("code") == "insufficient_quota")

    def problem(self, status: int, text: str, code: str | None = None) -> Problem:
        """The error for this answer, one that `patiently` waits for when it passes."""
        return (Passing if self.passes else Problem)(status, text, code=code)


@procs.span("channel")
def send(
    ctx: Any,
    method: str,
    address: str,
    *,
    key: str = "",
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    form: Mapping[str, str] | None = None,
    files: Sequence[tuple[str, tuple[str, bytes, str]]] | None = None,
    timeout: float,
    connect: float | None = None,
) -> Reply:
    """One request, and its answer whatever the status is.

    While it waits it calls `ctx.check_cancelled()`; what that raises ends the connection and goes on to the caller.
    `key` stands in one of the `headers`, whichever the provider wants, and is told so that no text shows it.
    `body` is sent as JSON, `form` and `files` (field, (name, data, media type)) as a multipart form.
    `timeout`: seconds until the whole answer is here, also from a provider that keeps the line busy; `connect`: until it is reached,
    when that is less.
    No answer at all is a `Problem` with the code CHANNEL_UNUSABLE, a `Passing` one when the provider was there and broke off.
    """
    content = {name: value for name, value in (("json", body), ("data", form), ("files", files)) if value is not None}
    try:
        status, data = _exchange(ctx, method, address, httpx.Timeout(timeout, connect=connect or timeout), within=timeout,
                                 headers=dict(headers or {}), **content)
    except (httpx.HTTPError, httpx.InvalidURL, UnicodeError, TimeoutError) as exc:
        raise no_answer(exc, key, timeout) from None  # not `from exc`: a log would show the original text with the key
    return Reply(status, data, key)


def no_answer(exc: Exception, key: str, seconds: float) -> Problem:
    """The error for a request that nothing came back for: `TimeUp`, or `Passing` when the provider was there and broke off."""
    if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout, TimeoutError)):
        return TimeUp(503, tr("{seconds} 秒内没有收到接口的答复", seconds=round(seconds)), code="CHANNEL_UNUSABLE")
    broke_off = isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError)) and not isinstance(exc, httpx.ConnectError)
    return (Passing if broke_off else Problem)(
        503, tr("无法连接接口：{exc}", exc=without_key(str(exc), key) or type(exc).__name__), code="CHANNEL_UNUSABLE")


def patiently(ctx: Any, name: str, seconds: float, ask: Callable[[float], T]) -> T:
    """`ask(seconds)`, and again after a pause as long as it raises `Passing`, unless the work had `begun`.

    In a run every try has `seconds`. Elsewhere they cover everything, and `ask` is told how many are left; a try for which they are
    too few ends with the failure before it. `name`: who is asked, for the line that says why it takes longer."""
    ends, left = None if ctx.run_id else time.monotonic() + seconds, seconds
    failed: Passing | None = None
    for pause in (*(SHORT_PAUSES if ends else PAUSES), None):
        try:
            with procs.span("retry") if failed else nullcontext():
                return ask(left)
        except TimeUp:
            if ends and failed:
                failed.waited = True
                raise failed from None
            raise
        except Passing as exc:
            if exc.begun:
                raise
            failed = exc
            if pause is None or ends and time.monotonic() + pause >= ends:
                exc.waited = True
                raise
            ctx.log(tr("{cli} 的服务暂时不可用（{detail}），{seconds} 秒后重试", cli=name, detail=exc.reason, seconds=int(pause)))
            with procs.span("backoff"):
                wait(ctx, pause)
        if ends and (left := ends - time.monotonic()) <= 0:
            failed.waited = True
            raise failed
    raise AssertionError


def wait(ctx: Any, seconds: float) -> None:
    """A pause that ends when the work is stopped."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        ctx.check_cancelled()
        time.sleep(min(left, LOOKS_S))


def _exchange(ctx: Any, method: str, address: str, timeout: httpx.Timeout | float, *, within: float | None = None,
              **content: Any) -> tuple[int, bytes]:
    """On a thread of its own, so that the caller can stop waiting and nobody waits for the request of somebody else. `timeout` only
    limits how long the other side may be silent, `within` all of it: TimeoutError."""
    over, unwanted = threading.Event(), threading.Event()
    result: list[Any] = []

    async def exchange() -> tuple[int, bytes]:
        async with asyncio.timeout(within), httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            asked = asyncio.ensure_future(client.request(method, address, **content))
            while not (await asyncio.wait({asked}, timeout=LOOKS_S))[0]:
                if unwanted.is_set():
                    asked.cancel()  # closes the connection
            answer = asked.result()
            return answer.status_code, answer.content

    def run() -> None:
        try:
            result.append(asyncio.run(exchange()))
        except BaseException as exc:  # it is raised where the answer is waited for
            result.append(exc)
        over.set()

    threading.Thread(target=copy_context().run, args=(run,), daemon=True, name="ai-request").start()  # it knows whose request it is
    try:
        while not over.wait(LOOKS_S):
            if ctx is not None:
                ctx.check_cancelled()
    finally:
        unwanted.set()
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


# ------------------------------------------------------------------------------------------------ a picture that lies at an address

FETCH_PAUSES = (2.0, 6.0)  # before the second and the third try


def fetch_picture(ctx: Any, address: str) -> bytes:
    """The picture a provider made and answered with an address. An address that is refused for good is not tried again."""
    if not re.match(r"^https?://", address, re.I):
        raise _not_fetched(address[:80])
    for pause in (*FETCH_PAUSES, None):
        try:
            status, data = _exchange(ctx, "GET", address, 60.0)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            reason = str(exc) or type(exc).__name__
        else:
            if 200 <= status < 300:
                return data
            reason = f"HTTP {status}"
            if status in (403, 404, 410):
                break
        if pause is not None:
            wait(ctx, pause)
    raise _not_fetched(reason)


def _not_fetched(reason: str) -> Problem:
    return Problem(502, tr("图像模型画好的图片没有下载下来（{reason}）。重试会重新画一张。", reason=reason))
