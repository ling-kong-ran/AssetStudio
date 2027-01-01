"""Pages of this app in a browser without a window: the scripts they run, and a browser that stays warm between calls.

No service listens on a port, and a page has no network: every file it asks for is served by the daemon.
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import sys
import threading
import time
from concurrent.futures import Future, wait
from contextlib import contextmanager, suppress
from contextvars import copy_context
from pathlib import Path
from typing import Any, Callable

from . import installed_browser, run_program
from .const import const, took_too_long
from .i18n import tr
from .store import Passing, Problem
from .workflow import procs

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://stage.assetstudio.invalid"
SOFTWARE = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
BUILDER = ROOT / "scripts/build-pages.mjs"
OPENS = 60  # seconds a browser may take to start and to open a page; it has 40 of them to start (`launch`)
HEARD = 10  # seconds a page gets beyond the time it allows itself for an answer, so that its own words are heard
NOTICES = 1.5  # seconds Playwright may take to notice that the browser is gone
CLOSES = 10  # seconds a browser may take to end by itself
# Script of each page and the sources it is made of. scripts/build-pages.mjs has the same names.
PAGES = {
    "vfx": ("review.js", ("src/coreApi.ts", "src/gltfNames.ts", "src/scene/lens.ts", "src/scene/picture/*.*", "src/vfx/*.ts", "src/vfxSim/**/*.*")),
    "scene": ("scene.js", ("src/coreApi.ts", "src/gltfNames.ts", "src/scene/lens.ts", "src/scene/picture/*.*", "src/uivector/*.ts", "src/uivector/*.tsx", "src/vfx/*.ts")),
    "ui": ("page.js", ("src/uivector/*.ts", "src/uivector/*.tsx")),
    "model": ("inspect.js", ("src/model/inspectPage.ts", "src/model/lighting.ts", "src/stageTokens.ts", "src/i18n.ts")),
}


def script(page: str) -> Path:
    """The script of a page: shipped with the app, or built here when its sources are newer."""
    name, sources = PAGES[page]
    if getattr(sys, "frozen", False):
        path = ROOT / "public" / page / name
        if not path.is_file():
            raise Problem(500, tr("缺少画面渲染组件"), code="RENDER_MISSING")
        return path
    target = ROOT / f".cache/{page}-render" / name
    newest = max(place.stat().st_mtime_ns for place in [BUILDER, ROOT / "src/headlessBytes.ts", *(place for pattern in sources for place in ROOT.glob(pattern))])
    if not target.is_file() or newest > target.stat().st_mtime_ns:
        node = shutil.which("node")
        if not node:
            raise Problem(500, tr("缺少画面渲染组件"), code="RENDER_MISSING")
        seconds = const("wait.page")
        code, _, err, late = run_program.run([node, str(BUILDER), page], cwd=ROOT, timeout=seconds)
        if code or late:
            said = run_program.text(err).strip()[-400:]
            raise Problem(500, tr("画面渲染组件没有构建成功：{reason}", reason=f"{seconds:g} s" if late else said or f"exit {code}"), code="RENDER_MISSING")
    return target


def which(driver=None) -> dict[str, Any]:
    """Always pin the executable. No default channel or system browser fallback."""
    return {"executable_path": str(installed_browser.chromium(driver))}


def serve_bytes(route, source: Path | bytes, content_type: str):
    """Only serve a source already chosen by the caller. A range, not the whole GLB, crosses each Playwright pipe."""
    requested = route.request.headers.get("range")
    try:
        if not requested:
            if isinstance(source, Path):
                return route.fulfill(path=source, content_type=content_type)
            return route.fulfill(body=source, content_type=content_type)
        size = source.stat().st_size if isinstance(source, Path) else len(source)
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", requested, re.ASCII)
        if not match:
            return route.fulfill(status=416, headers={"Content-Range": f"bytes */{size}"}, body="")
        start, end = (int(n) for n in match.groups())
        if not size and not start:
            return route.fulfill(body=b"", content_type=content_type)
        stop = min(end + 1, size)
        if start >= stop:
            return route.fulfill(status=416, headers={"Content-Range": f"bytes */{size}"}, body="")
        if isinstance(source, Path):
            with source.open("rb") as stream:
                stream.seek(start)
                body = stream.read(stop - start)
        else:
            body = source[start:stop]
        if len(body) != stop - start:
            return route.fulfill(status=409, body="The source changed while being read")
    except OSError as exc:
        return route.fulfill(status=500, body=exc.strerror or type(exc).__name__)
    return route.fulfill(status=206, headers={"Content-Range": f"bytes {start}-{stop - 1}/{size}"},
                         content_type=content_type, body=body)


def ask(page, code: str, argument):
    """Calls a function of the page and waits for it, but not for ever."""
    said = page.evaluate(
        f"input=>Promise.race([({code})(input),new Promise((_,n)=>setTimeout(()=>n(new Error('No answer in time')),{const('wait.page') * 1000}))])", argument)
    _here().next_answer()
    return said


def picture(page, **how) -> bytes:
    """A PNG of the page as it is."""
    png = page.screenshot(type="png", **how)
    _here().next_answer()
    return png


class _Worker(threading.Thread):
    """A thread with the Playwright and the browser it has started. They are its own: when it was given up it can only close these, and
    whoever draws next has another one."""

    def __init__(self, owner: Browser):
        super().__init__(daemon=True, name=owner.name)
        self.owner, self.jobs = owner, queue.SimpleQueue()
        self.driver = self.browser = None
        self.process: tuple[int, float] | None = None  # of the browser: its pid and when it was started
        self.node: tuple[int, float] | None = None  # of the driver, the program between Playwright and the browser
        self.page: Any = None  # the one it opened last: a piece of work has one at a time
        self.given_up = False
        self.died = False  # the browser, or the process of its page, crashed under the last piece of work
        self.ends: tuple[float, float, str] | None = None  # when the whole piece of work has to be done, as `limit`
        self.limit: tuple[float, float, str | None] = (0.0, 0.0, None)  # when what it waits for is overdue, how many seconds it had, and which of the limits says so

    def run(self):
        while True:
            try:
                future, scope, operation = self.jobs.get(timeout=const("wait.rendererIdle") if self.owner.rest is None else self.owner.rest)
            except queue.Empty:
                if not self.owner.turn.acquire(blocking=False):
                    continue
                try:
                    if not self.jobs.empty():
                        continue
                    if self.owner.worker is self:
                        self.owner.worker = None
                        self.owner.software = self.owner.software and not self.owner.graphics
                finally:
                    self.owner.turn.release()
                return self.close()
            try:
                result = scope.run(operation)
            except BaseException as error:
                self.close()
                if self.owner.worker is self:
                    self.owner.worker = None
                return future.set_exception(error)
            if self.given_up:
                return self.close()
            future.set_result(result)
            del future, scope, operation, result

    def next_answer(self):
        """Something came from the page: the time for what is asked next begins."""
        allowed = const("wait.page") + HEARD
        self.limit = self.ends or (time.monotonic() + allowed, allowed, "wait.page")

    def open(self, answer: Callable[[Any], None], script: Path):
        opens = time.monotonic() + OPENS
        if self.ends is None or opens < self.ends[0]:
            self.limit = opens, OPENS, None
        # `is_connected` is what Playwright knew when it was last asked for something.
        if self.browser is None or not self.browser.is_connected() or not procs.same_process(*self.process):
            self.close()
        self.died = False
        if self.browser is None:
            self._launch()
        context = self.browser.new_context(service_workers="block", accept_downloads=False)
        context.set_default_timeout(const("wait.page") * 1000)  # also for a screenshot, which waits until everything asked for before is drawn
        context.route("**/*", answer)
        page = context.new_page()
        page.on("crash", self._page_crashed)
        page.goto(ORIGIN + "/")
        page.add_script_tag(path=str(script))
        return page

    def _launch(self):
        from playwright.sync_api import sync_playwright

        manager = sync_playwright()
        self.driver = manager.start()
        self.node = _started(manager._client._transport._proc.pid)  # Playwright has no public name for it
        self._go_on()
        # Drawing in software needs no display, and one that is named but gone (a closed X session) breaks it.
        calm = dict(args=SOFTWARE, env={k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")})
        self.browser = self.driver.chromium.launch(**which(self.driver), timeout=40000, **self.owner.launching, **(calm if self.owner.software else {}))
        self.process = _started(_pid(self.browser))
        self._go_on()

    def _go_on(self):
        if self.given_up:  # before this program was known
            self.end()
            raise Crashed(tr("浏览器意外退出"))

    def close(self):
        """Ends the browser and the driver: by asking them, and when they do not listen, by force."""
        # Playwright knows that the browser is gone a moment before its process has ended.
        self.died = self.died or self.crashed() or self.browser is not None and not self.browser.is_connected()
        browser, driver, force = self.browser, self.driver, threading.Timer(CLOSES, self.end, (self.process, self.node))
        self.browser = self.driver = self.process = self.node = self.page = None  # first: it does not crash, it is closed
        force.daemon = True
        force.start()
        try:
            for end in (browser and browser.close, driver and driver.stop):
                with suppress(Exception):
                    if end:
                        end()
        finally:
            force.cancel()

    def release_page(self, closed):
        if self.page is closed:
            self.page = None

    def _page_crashed(self, _page):
        self.died = True

    def crashed(self) -> bool:
        process = self.process
        return process is not None and not procs.same_process(*process) and self.process is process

    def end(self, *processes: tuple[int, float] | None):
        """Ends programs of this worker from another thread, all of them when none is named. Without its driver Playwright waits for
        nothing any more, so that the thread comes to its end too."""
        for process in processes or (self.process, self.node):
            if process is not None:
                procs.kill_tree(*process)


class Crashed(ConnectionError):
    """The browser ended by itself."""


def problem(exc: Exception, status: int, text: str, code: str) -> Problem:
    """The error for a page that did not do its work: one that passes when the browser had crashed, because the next page has
    another one. A browser that is missing, a time limit and what the page itself says come again."""
    return (Passing if isinstance(exc, Crashed) else Problem)(status, text, code=code)


def _here() -> _Worker:
    worker = threading.current_thread()
    if not isinstance(worker, _Worker):
        raise RuntimeError("pages are only used inside of Browser.call")
    return worker


class Browser:
    """Keeps a browser warm between the pictures of one piece of work, and for `rest` seconds after it.

    `turn` is held from the first call of a piece of work to the last. No Playwright object leaves the thread of its `_Worker`."""

    def __init__(self, name: str, *, launching: dict[str, Any] | None = None, rest: float | None = None):
        self.name, self.launching, self.rest = name, launching or {"headless": True}, rest
        self.turn = threading.BoundedSemaphore(1)
        self.worker: _Worker | None = None
        self.software = False  # a computer without a usable graphics card draws the same picture, only slower
        self.graphics = False  # whether the graphics card has drawn since the app started: then it is tried again after a rest

    def page(self, answer: Callable[[Any], None], script: Path):
        """A new page that runs `script`; `answer(route)` answers everything it asks for. Closing its context ends it. Only inside of
        `call`."""
        worker = _here()
        worker.page = worker.open(answer, script)
        # A closed page can still retain its routes and the source buffers they serve.
        worker.page.once("close", lambda closed: worker.release_page(closed))
        worker.next_answer()
        return worker.page

    def close(self):
        """Ends the browser. Only inside of `call`; the next page has another one."""
        _here().close()

    def call(self, operation: Callable[[], Any], limit: str | None = None, *, page: Any = None):
        """What `operation` returns. Only with `turn` held. `page`: the one it uses, when an earlier call has opened it.

        It has the time of `limit` for everything, or else OPENS for each page it opens and `wait.page` for each answer of one (`ask`,
        `picture`): there is always a limit, because `turn` is held meanwhile. Nothing interrupts a page at work, and a time limit of Playwright does not
        hold for `evaluate`. So a stop of the run this is called for, and the end of the time, end the process of the browser:
        `Cancelled`, or TimeoutError. Playwright does not always notice that, nor that a browser crashed: when it opens a page it waits
        for ever. Then its driver is ended as well, and its thread closes what is left."""
        if page is None:
            installed_browser.prepare_renderer()
        worker = self.worker
        if page is not None and (worker is None or worker.page is not page):
            raise Crashed(tr("浏览器意外退出"))
        if worker is None or not worker.is_alive():
            worker = self.worker = _Worker(self)
        began, future = time.monotonic(), Future()
        worker.ends = (began + const(limit), const(limit), limit) if limit else None
        worker.next_answer()
        worker.jobs.put((future, copy_context(), operation))
        if worker.ident is None:
            worker.start()
        late = ending = None
        looked = began
        while not wait([future], timeout=0.2).done:
            now, (until, allowed, entry) = time.monotonic(), worker.limit
            if late is None and now >= until:
                late = allowed, entry
            if ending is None and late is None and not procs.stopped():
                if now - looked < 1:
                    continue
                looked = now
                if not worker.crashed():
                    continue
            ending = ending or now
            if process := worker.process:
                worker.end(process)
            if now >= ending + NOTICES:
                self.worker, worker.given_up = None, True
                worker.end()
                break
        if future.done() and future.exception() is None:
            return future.result()
        failed = future.exception() if future.done() else None
        procs.check_stop()
        if late is not None:
            seconds, entry = late
            raise TimeoutError(took_too_long(entry, seconds) if entry else tr("超过 {seconds} 秒没有完成", seconds=f"{seconds:g}")) from failed
        if ending is not None or worker.died:
            raise Crashed(tr("浏览器意外退出")) from failed
        raise failed


@contextmanager
def viewport(browser: Browser, page_name: str, answer, start: str, opening, check_cancelled, *, code: str, missing: str):
    """Hold one turn across all shots. The page and its resources stay on their owning browser thread."""
    try:
        from playwright.sync_api import Error as BrowserError
    except ImportError as exc:
        raise Problem(503, missing, code=code + "_MISSING") from exc

    acquired = False
    try:
        with procs.span("renderQueue"):
            while not acquired:
                check_cancelled()
                acquired = browser.turn.acquire(timeout=0.5)
        check_cancelled()
        built = script(page_name)

        def connect():
            page = browser.page(answer, built)
            try:
                ask(page, f"async i=>{{window.view=await {start}(i)}}", opening)
            except BrowserError as exc:
                if "WebGL" not in str(exc) or browser.software:
                    raise
                browser.software = True
                browser.close()
                return connect()
            return page

        def close():
            with suppress(Exception):
                page.evaluate("()=>window.view.dispose()")
            page.context.close()

        with procs.span("render"):
            page = browser.call(connect)

            def run(operation):
                check_cancelled()
                return browser.call(lambda: operation(page), page=page)

            try:
                yield run
                browser.graphics = browser.graphics or not browser.software  # some cards open a page and give up at the first picture
            finally:
                with suppress(Exception):
                    browser.call(close, page=page)
    except (BrowserError, installed_browser.BrowserMissing, OSError) as exc:
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        # As when a page is opened: the graphics card gave up in the middle of the pictures, and the next browser does without it.
        # A context that was lost is gone with its browser.
        if acquired and "WebGL" in reason and (not browser.software or "WebGL context lost" in reason):
            browser.software = True
            with suppress(Exception):
                browser.call(browser.close)
            raise Passing(503, tr("画面没有渲染出来：{reason}", reason=reason), code=code) from exc
        raise problem(exc, 503, tr("画面没有渲染出来：{reason}", reason=reason), code) from exc
    finally:
        if acquired:
            browser.turn.release()


def _started(pid: int) -> tuple[int, float]:
    started = procs.creation_time(pid)
    if started is None:
        raise Crashed(tr("浏览器意外退出"))
    return pid, started


def _pid(browser) -> int:
    session = browser.new_browser_cdp_session()
    try:
        about = session.send("SystemInfo.getProcessInfo")["processInfo"]
    finally:
        session.detach()
    return next(row["id"] for row in about if row["type"] == "browser")
