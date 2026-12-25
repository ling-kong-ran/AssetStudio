"""Pages of this app in a browser without a window: the scripts they run, and a browser that stays warm between calls.

No service listens on a port, and a page has no network: every file it asks for is answered from memory.
"""

from __future__ import annotations

import os
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import Future, wait
from contextlib import suppress
from contextvars import copy_context
from pathlib import Path
from typing import Any, Callable

from . import installed_browser, run_program
from .i18n import tr
from .store import Problem
from .workflow import procs

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://stage.assetstudio.invalid"
WAIT = 90_000  # milliseconds for one answer of a page, enough for a computer without a graphics card
SOFTWARE = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
BUILDER = ROOT / "scripts/build-pages.mjs"
BUILD_SECONDS = 60
STARTS = 45  # seconds a browser may take to start
NOTICES = 3  # seconds Playwright may take to notice that the browser was ended
# Script of each page and the sources it is made of. scripts/build-pages.mjs has the same names.
PAGES = {
    "vfx": ("review.js", ("src/coreApi.ts", "src/gltfNames.ts", "src/scene/lens.ts", "src/scene/picture/*.*", "src/vfx/*.ts", "src/vfxSim/**/*.*")),
    "scene": ("scene.js", ("src/coreApi.ts", "src/gltfNames.ts", "src/scene/lens.ts", "src/scene/picture/*.*", "src/uivector/*.ts", "src/uivector/*.tsx", "src/vfx/*.ts")),
    "ui": ("page.js", ("src/uivector/*.ts", "src/uivector/*.tsx")),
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
    newest = max(place.stat().st_mtime_ns for place in [BUILDER, *(place for pattern in sources for place in ROOT.glob(pattern))])
    if not target.is_file() or newest > target.stat().st_mtime_ns:
        node = shutil.which("node")
        if not node:
            raise Problem(500, tr("缺少画面渲染组件"), code="RENDER_MISSING")
        code, _, err, late = run_program.run([node, str(BUILDER), page], cwd=ROOT, timeout=BUILD_SECONDS)
        if code or late:
            said = err.decode("utf-8", errors="replace").strip()[-400:]
            raise Problem(500, tr("画面渲染组件没有构建成功：{reason}", reason=f"{BUILD_SECONDS} s" if late else said or f"exit {code}"), code="RENDER_MISSING")
    return target


def which() -> dict[str, Any]:
    """A browser named by the user, else the Edge or Chrome of this computer."""
    own = os.environ.get("ASSET_STUDIO_BROWSER")
    return {"executable_path": own} if own else {"channel": installed_browser.find()[0]}


def ask(page, code: str, argument):
    """Calls a function of the page and waits for it, but not for ever."""
    return page.evaluate(
        f"input=>Promise.race([({code})(input),new Promise((_,n)=>setTimeout(()=>n(new Error('No answer in time')),{WAIT}))])", argument)


class Browser:
    """Keeps Playwright on one thread and the browser warm between the pictures of one piece of work, and for `rest` seconds after it.

    `turn` is held from the first call of a piece of work to the last. No Playwright object leaves the thread."""

    def __init__(self, name: str, *, launching: dict[str, Any] | None = None, rest: float = 160):
        self.name, self.launching, self.rest = name, launching or {"headless": True}, rest
        self.turn = threading.BoundedSemaphore(1)
        self.jobs: queue.Queue = queue.Queue()
        self.worker = self.driver = self.browser = None
        self.process: tuple[int, float] | None = None  # of the browser: its pid and when it was started
        self.software = False  # a computer without a usable graphics card draws the same picture, only slower

    def _run(self, jobs: queue.Queue):
        while jobs is self.jobs:  # else `call` has given this thread up
            try:
                future, scope, operation = jobs.get(timeout=self.rest)
            except queue.Empty:
                if not self.turn.acquire(blocking=False):
                    continue
                try:
                    if not jobs.empty() or jobs is not self.jobs:
                        continue
                    self.close()
                    self.worker = None
                    return
                finally:
                    self.turn.release()
            try:
                future.set_result(scope.run(operation))
            except BaseException as error:
                if jobs is self.jobs:
                    self.close()
                future.set_exception(error)
            finally:
                del future, scope, operation

    def close(self):
        with suppress(Exception):
            if self.browser is not None:
                self.browser.close()
        with suppress(Exception):
            if self.driver is not None:
                self.driver.stop()
        self.browser = self.driver = self.process = None

    def page(self, answer: Callable[[Any], None], script: Path):
        """A new page that runs `script`; `answer(route)` answers everything it asks for. Closing its context ends it."""
        from playwright.sync_api import sync_playwright

        # Hidden from `call` until the page is open: when the browser goes before that, Playwright waits for ever.
        process, self.process = self.process, None
        if self.browser is None or not self.browser.is_connected():
            self.close()
            self.driver = sync_playwright().start()
            # Drawing in software needs no display, and one that is named but gone (a closed X session) breaks it.
            calm = dict(args=SOFTWARE, env={k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")})
            self.browser = self.driver.chromium.launch(**which(), timeout=40000, **self.launching, **(calm if self.software else {}))
            process = _process(self.browser)
        context = self.browser.new_context(service_workers="block", accept_downloads=False)
        context.set_default_timeout(WAIT)  # also for a screenshot, which waits until everything asked for before is drawn
        context.route("**/*", answer)
        page = context.new_page()
        self.process = process
        page.goto(ORIGIN + "/")
        page.add_script_tag(path=str(script))
        return page

    def call(self, operation: Callable[[], Any], seconds: float | None = None):
        """What `operation` returns. Only with `turn` held.

        Nothing interrupts a page at work, and a time limit of Playwright does not hold for `evaluate`. So a stop of the run this is
        called for, and the end of `seconds`, end the process of the browser: `Cancelled`, or TimeoutError. Should Playwright not
        notice, its thread is left behind until the app ends and the next call has a new one."""
        future: Future = Future()
        self.jobs.put((future, copy_context(), operation))
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._run, args=(self.jobs,), daemon=True, name=self.name)
            self.worker.start()
        until, late = None if seconds is None else time.monotonic() + seconds, False
        process = given_up = None
        while not wait([future], timeout=0.2).done:
            late = late or until is not None and time.monotonic() >= until
            if not late and not procs.stopped():
                continue
            if process is None and (process := self.process):
                procs.kill_tree(*process)
                given_up = time.monotonic() + NOTICES
            elif given_up is None:  # it is still starting or opens a page
                given_up = time.monotonic() + STARTS
            elif time.monotonic() >= given_up:
                self.jobs, self.worker = queue.Queue(), None
                self.browser = self.driver = self.process = None
                break
        failed = future.exception() if future.done() else TimeoutError("Playwright did not notice that its browser was ended")
        if failed is not None:
            procs.check_stop()
            if late:
                raise TimeoutError(tr("超过 {seconds} 秒没有完成", seconds=f"{seconds:g}")) from failed
            raise failed
        return future.result()


def _process(browser) -> tuple[int, float] | None:
    session = browser.new_browser_cdp_session()
    try:
        about = session.send("SystemInfo.getProcessInfo")["processInfo"]
    finally:
        session.detach()
    pid = next(row["id"] for row in about if row["type"] == "browser")
    started = procs.creation_time(pid)
    return None if started is None else (pid, started)
