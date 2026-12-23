"""Pictures of effects and scenes: the workshop's own player in a browser without a window.

No service listens on a port. The page has no network; every file it asks for is answered from memory here.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .. import vfx_volume
from ..i18n import tr
from ..store import Problem
from . import gas
from .compile import packed_header

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = "https://stage.assetstudio.invalid"
WAIT = 90_000  # milliseconds for one answer of the page, enough for a computer without a graphics card
SOFTWARE = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
# Chromium offers WebGPU on Linux only when it is asked to.
COMPUTE = dict(headless=True, args=[
    "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", *(["--enable-features=Vulkan"] if sys.platform.startswith("linux") else [])])
_gpu = threading.BoundedSemaphore(1)


@dataclass
class Effect:
    data: bytes  # packed tables of compile_design
    position: tuple[float, float, float] = (0, 0, 0)
    rotation: float = 0
    scale: float = 1
    startFrame: int = 0
    intensity: float = 1
    hold: dict | None = None  # {actor, bone, releaseFrame}: stays at a bone of an actor until then
    points: list | tuple = ()  # {point, actor, bone, offset}: outside points that an actor moves


@dataclass
class Actor:
    data: bytes  # GLB
    position: tuple[float, float, float] = (0, 0, 0)
    rotation: float = 0
    scale: float = 1
    startFrame: int = 0
    clip: int = 0
    speed: float = 1
    loop: bool = True
    visible: bool = True


def script() -> Path:
    if getattr(sys, "frozen", False):
        path = ROOT / "public" / "vfx" / "review.js"
        if not path.is_file():
            raise Problem(500, tr("缺少特效预览组件"), code="VFX_RENDER_MISSING")
        return path
    target, builder = ROOT / ".cache/vfx-render/review.js", ROOT / "scripts/build-vfx-review.mjs"
    sources = [builder, ROOT / "src/coreApi.ts", *ROOT.joinpath("src/vfx").glob("*.ts"), *ROOT.joinpath("src/vfxSim").rglob("*.*")]
    if not target.is_file() or any(p.stat().st_mtime_ns > target.stat().st_mtime_ns for p in sources):
        node = shutil.which("node")
        if not node:
            raise Problem(500, tr("缺少特效预览组件"), code="VFX_RENDER_MISSING")
        subprocess.run([node, str(builder)], cwd=ROOT, timeout=60, check=True, capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    return target


def _answer(files):
    def route(route):
        request = route.request
        path = urlsplit(request.url).path
        if request.method != "GET" or not request.url.startswith(ORIGIN + "/"):
            return route.abort()
        if path == "/":
            return route.fulfill(content_type="text/html", body="<!doctype html><meta charset=utf-8><body></body>")
        if path in files:
            return route.fulfill(content_type="application/octet-stream", body=files[path])
        wanted = re.fullmatch(r"/gas/([a-z0-9_]+)\.(json|png)", path)
        entry = vfx_volume.find(wanted[1]) if wanted else None
        if entry is None:
            return route.fulfill(status=404, body="")
        if wanted[2] == "json":
            return route.fulfill(content_type="application/json", body=json.dumps({k: entry[k] for k in ("file", "size", "frames")}))
        try:
            return route.fulfill(content_type="image/png", body=vfx_volume.gas_png(wanted[1]))
        except Problem as exc:
            return route.fulfill(status=exc.status, body="")

    return route


def _which() -> dict:
    """A browser named by the user, else the Edge or Chrome of this computer."""
    from ..flow_media.browser import _installed_channel

    own = os.environ.get("ASSET_STUDIO_BROWSER")
    return {"executable_path": own} if own else {"channel": _installed_channel()}


@contextmanager
def computing(patience: int):
    """The page in a browser of its own that may compute on the graphics card, for one piece of work of the calling
    thread. The memory of the card is free again afterwards. `patience` is in milliseconds."""
    from playwright.sync_api import sync_playwright

    built = script()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(**_which(), timeout=40000, **COMPUTE)
        try:
            page = browser.new_context(service_workers="block", accept_downloads=False).new_page()
            page.set_default_timeout(patience)
            page.route("**/*", _answer({}))
            page.goto(ORIGIN + "/")
            page.add_script_tag(path=str(built))
            yield page
        finally:
            browser.close()


class _Viewport:
    """Keeps Playwright on one thread and the browser warm between the pictures of one piece of work."""

    def __init__(self):
        self.jobs = queue.Queue()
        self.worker = self.driver = self.browser = None
        self.software = False  # a computer without a usable graphics card draws the same picture, only slower

    def _run(self):
        while True:
            try:
                future, scope, operation = self.jobs.get(timeout=160)
            except queue.Empty:
                # `stage` holds this lock from the first call to the last.
                if not _gpu.acquire(blocking=False):
                    continue
                try:
                    if not self.jobs.empty():
                        continue
                    self._close()
                    self.worker = None
                    return
                finally:
                    _gpu.release()
            try:
                future.set_result(scope.run(operation))
            except BaseException as error:
                self._close()
                future.set_exception(error)
            finally:
                del future, scope, operation

    def _close(self):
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
            self._close()
            self.driver = sync_playwright().start()
            # Drawing in software needs no display, and one that is named but gone (a closed X session) breaks it.
            calm = dict(args=SOFTWARE, env={k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")})
            self.browser = self.driver.chromium.launch(**_which(), headless=True, timeout=40000, **(calm if self.software else {}))
        return self.browser.new_context(service_workers="block", accept_downloads=False)

    def call(self, operation):
        # Only with `_gpu` held. No Playwright object leaves the thread.
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._run, daemon=True, name="vfx-stage")
            self.worker.start()
        future = Future()
        self.jobs.put((future, copy_context(), operation))
        return future.result()


_viewport = _Viewport()


FOV = 40  # degrees from bottom to top


def framing(extent) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Eye and target from the height a player usually looks from, so that most of an effect fits a 16:9 picture."""
    wide, high = max(extent[0], 1.2), max(extent[1], 1.9)
    away = max(high * 0.62, wide * 0.62) / 0.36 + wide * 0.35  # 0.36: half of the 40 degree view
    return (0.0, high * 0.42 + away * 0.3, away * 0.95), (0.0, high * 0.42, 0.0)


@contextmanager
def stage(*, effects=(), actors=(), eye, target, fov=FOV, figures=(), daylight=0.0, check_cancelled=lambda: None):
    """Yields `capture(frame, width, height, ...)`, which returns a PNG. Eye, target, places of
    the figures and light of the stage hold for every shot that does not name its own; `only` shows a single layer, `without` leaves one out, `counting` shows what the
    picture costs instead of what it is (READS in src/vfx/shaders.ts)."""
    try:
        from playwright.sync_api import Error as BrowserError
    except ImportError as exc:
        raise Problem(503, tr("缺少特效预览组件"), code="VFX_RENDER_MISSING") from exc
    from ..flow_media.browser import FlowError

    files, rows = {}, {"effects": [], "actors": []}
    for kind, things in (("effects", effects), ("actors", actors)):
        for i, thing in enumerate(things):
            path = f"/{kind}/{i}"
            files[path] = thing.data
            rows[kind].append({"file": path, **{k: v for k, v in vars(thing).items() if k != "data"}})
    # Gas that was never simulated on this computer is now, before the page waits for it.
    for effect in effects:
        for name in gas.missing(packed_header(effect.data)["gases"]):
            check_cancelled()
            gas.png(name)
    opening = {"stage": dict(figures=list(figures), eye=eye, target=target, fov=fov, daylight=daylight), **rows}
    while not _gpu.acquire(timeout=0.5):
        check_cancelled()
    try:
        check_cancelled()
        built = script()

        def ask(page, code, argument):
            return page.evaluate(
                f"input=>Promise.race([({code})(input),new Promise((_,n)=>setTimeout(()=>n(new Error('No answer in time')),{WAIT}))])", argument)

        def connect():
            context = _viewport.context()
            context.route("**/*", _answer(files))
            page = context.new_page()
            page.goto(ORIGIN + "/")
            page.add_script_tag(path=str(built))
            try:
                ask(page, "async i=>{window.view=await StudioReview.open(i)}", opening)
            except BrowserError as exc:
                if "WebGL" not in str(exc) or _viewport.software:
                    raise
                _viewport.software = True
                _viewport._close()
                return connect()
            return context, page

        def close():
            with suppress(Exception):
                page.evaluate("()=>window.view.dispose()")
            context.close()

        context, page = _viewport.call(connect)

        def capture(frame, width, height, *, eye=eye, target=target, figures=figures, daylight=daylight, only=None, without=None, counting=False) -> bytes:
            check_cancelled()
            shot = dict(frame=frame, width=width, height=height, eye=eye, target=target, figures=list(figures), daylight=daylight, only=only,
                        without=without, counting=counting)
            return base64.b64decode(_viewport.call(lambda: ask(page, "i=>window.view.capture(i)", shot)), validate=True)

        try:
            yield capture
        finally:
            with suppress(Exception):
                _viewport.call(close)
    except (BrowserError, FlowError, subprocess.SubprocessError, OSError) as exc:
        reason = str(exc).splitlines()[0][:180]
        raise Problem(503, tr("画面没有渲染出来：{reason}", reason=reason), code="VFX_RENDER") from exc
    finally:
        _gpu.release()
