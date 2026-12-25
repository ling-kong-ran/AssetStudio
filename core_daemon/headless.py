"""Pages of this app in a browser without a window: the scripts they run, and a browser that stays warm between calls.

No service listens on a port, and a page has no network: every file it asks for is answered from memory.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
from concurrent.futures import Future
from contextlib import suppress
from contextvars import copy_context
from pathlib import Path
from typing import Any, Callable

from . import installed_browser
from .i18n import tr
from .store import Problem

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://stage.assetstudio.invalid"
WAIT = 90_000  # milliseconds for one answer of a page, enough for a computer without a graphics card
SOFTWARE = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
BUILDER = ROOT / "scripts/build-pages.mjs"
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
        subprocess.run([node, str(BUILDER), page], cwd=ROOT, timeout=60, check=True, capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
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
    """Keeps Playwright on one thread and the browser warm between the pictures of one piece of work.

    `turn` is held from the first call of a piece of work to the last. No Playwright object leaves the thread."""

    def __init__(self, name: str):
        self.name = name
        self.turn = threading.BoundedSemaphore(1)
        self.jobs: queue.Queue = queue.Queue()
        self.worker = self.driver = self.browser = None
        self.software = False  # a computer without a usable graphics card draws the same picture, only slower

    def _run(self):
        while True:
            try:
                future, scope, operation = self.jobs.get(timeout=160)
            except queue.Empty:
                if not self.turn.acquire(blocking=False):
                    continue
                try:
                    if not self.jobs.empty():
                        continue
                    self.close()
                    self.worker = None
                    return
                finally:
                    self.turn.release()
            try:
                future.set_result(scope.run(operation))
            except BaseException as error:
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
        self.browser = self.driver = None

    def context(self):
        from playwright.sync_api import sync_playwright

        if self.browser is None or not self.browser.is_connected():
            self.close()
            self.driver = sync_playwright().start()
            # Drawing in software needs no display, and one that is named but gone (a closed X session) breaks it.
            calm = dict(args=SOFTWARE, env={k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")})
            self.browser = self.driver.chromium.launch(**which(), headless=True, timeout=40000, **(calm if self.software else {}))
        context = self.browser.new_context(service_workers="block", accept_downloads=False)
        context.set_default_timeout(WAIT)  # also for a screenshot, which waits until everything asked for before is drawn
        return context

    def call(self, operation: Callable[[], Any]):
        """Only with `turn` held."""
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._run, daemon=True, name=self.name)
            self.worker.start()
        future: Future = Future()
        self.jobs.put((future, copy_context(), operation))
        return future.result()
