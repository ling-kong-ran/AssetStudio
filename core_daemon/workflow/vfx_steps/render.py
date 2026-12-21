"""Offline WebGL stage for the existing workflow preview node.

There is no service listening on a port. The page can only read the bundled
renderer, textures and the same authorized volume data as the workshop.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import queue
from concurrent.futures import Future
from contextlib import suppress
from contextvars import copy_context
import re
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from ... import vfx_volume
from ...flow_media.browser import _installed_channel
from ...i18n import tr
from ...store import Problem

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT / "public" / "vfx"
ORIGIN = "https://review.assetstudio.invalid"
# Serialize viewport captures and mesh exports on the same GPU.
_gpu = threading.BoundedSemaphore(1)
_static = re.compile(r"^/vfx/(?:art|flow|volume)/[A-Za-z0-9_-]+\.(?:png|json)$")
_volume = re.compile(r"^/(?:__studio/api/)?production/vfx/volumes/([a-zA-Z0-9_-]+)/png$")


def signature() -> str:
    """Tie the evidence to the viewport code that will also produce the exported mesh."""
    if getattr(sys, "frozen", False):
        sources = [PUBLIC / "review.js"]
    else:
        sources = [
            ROOT / "scripts/build-vfx-review.mjs",
            ROOT / "bridges/vfx/Surface.glsl",
            ROOT / "src/postProcess.ts",
            *sorted((ROOT / "src").glob("vfx*.ts")),
            *sorted((ROOT / "core_daemon/data").glob("vfx*.json")),
        ]
    checksum = hashlib.sha256()
    for source in sources:
        checksum.update(source.name.encode())
        checksum.update(b"\0")
        checksum.update(source.read_bytes().replace(b"\r\n", b"\n"))
    return checksum.hexdigest()


def bundle() -> Path:
    if getattr(sys, "frozen", False):
        path = PUBLIC / "review.js"
        if not path.is_file():
            raise Problem(500, tr("缺少特效预览组件"), code="VFX_RENDER_MISSING")
        return path
    target = ROOT / ".cache/vfx-render/review.js"
    builder = ROOT / "scripts/build-vfx-review.mjs"
    deps = [builder, ROOT / "bridges/vfx/Surface.glsl", *ROOT.joinpath("src").glob("*.ts"), *ROOT.joinpath("core_daemon/data").glob("vfx*.json")]
    if not target.is_file() or any(p.stat().st_mtime_ns > target.stat().st_mtime_ns for p in deps):
        node = shutil.which("node")
        if not node:
            raise Problem(500, tr("缺少特效预览组件"), code="VFX_RENDER_MISSING")
        subprocess.run(
            [node, str(builder)],
            cwd=ROOT,
            timeout=60,
            check=True,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    return target


def _assets(route):
    req = route.request
    path = urlsplit(req.url).path
    if req.method != "GET" or not req.url.startswith(ORIGIN + "/"):
        return route.abort()
    if path == "/":
        return route.fulfill(
            status=200,
            content_type="text/html",
            body="<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'></head><body></body></html>",
        )
    if _static.fullmatch(path):
        path_on_disk = PUBLIC / path.removeprefix("/vfx/")
        if path_on_disk.is_file() and path_on_disk.resolve().is_relative_to(PUBLIC.resolve()):
            return route.fulfill(path=str(path_on_disk))
    if path in {"/__studio/api/production/vfx/volumes", "/production/vfx/volumes"}:
        return route.fulfill(
            content_type="application/json", body=json.dumps({"volumes": vfx_volume.library()})
        )
    match = _volume.fullmatch(path)
    if match and match[1] in vfx_volume.manifest():
        from ...production import vfx_volume_png

        try:
            data = vfx_volume_png(match[1], preview=True)
        except Problem as exc:
            return route.fulfill(status=exc.status, body="Unavailable")
        return route.fulfill(content_type="image/png", body=data.body)
    return route.fulfill(status=404, body="Missing resource")


class _Viewport:
    """Confine Playwright to one thread. Share only the offline browser engine.

    Each stage takes the GPU semaphore and gets its own blank context. Once
    there's no more work the thread relinquishes the browser and exits.
    The interactive media profile is never opened by the review worker.
    """

    def __init__(self):
        self.jobs = queue.Queue()
        self.worker = self.driver = self.browser = None
        self.software = False

    def _run(self):
        while True:
            try:
                # Consecutive batch stages can be separated by a critique,
                # a new design and a texture request. Keep only the offline
                # engine warm across that gap. Contexts still close per item.
                future, scope, operation = self.jobs.get(timeout=160)
            except queue.Empty:
                # stage holds this lock from the first call through teardown.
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
        if self.browser is not None:
            with suppress(Exception):
                self.browser.close()
            self.browser = None
        if self.driver is not None:
            with suppress(Exception):
                self.driver.stop()
            self.driver = None

    def open_context(self, software):
        from playwright.sync_api import sync_playwright

        if self.browser is None or not self.browser.is_connected() or self.software != software:
            self._close()
            self.driver = sync_playwright().start()
            args = ["--use-angle=swiftshader"] if software else []
            self.browser = self.driver.chromium.launch(
                channel=_installed_channel(), headless=True, timeout=40000, args=args
            )
            self.software = software
        return self.browser.new_context(service_workers="block", accept_downloads=False, locale="zh-CN")

    def call(self, operation):
        # Only called with _gpu held. No sync Playwright object crosses
        # the thread boundary except inside an opaque deferred closure.
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._run, daemon=True, name="vfx-viewport")
            self.worker.start()
        future = Future()
        self.jobs.put((future, copy_context(), operation))
        return future.result()


_viewport = _Viewport()


@contextmanager
def stage(graph, color, ctx, *, software=False):
    try:
        from playwright.sync_api import Error as BrowserError
    except ImportError as exc:
        raise Problem(503, tr("缺少特效预览组件"), code="VFX_RENDER_MISSING") from exc
    from ...flow_media.browser import FlowError

    while not _gpu.acquire(timeout=0.5):
        ctx.check_cancelled()
    try:
        ctx.check_cancelled()
        script = bundle()
        def connect():
            context = _viewport.open_context(software)
            context.route("**/*", _assets)
            page = context.new_page()
            page.goto(ORIGIN + "/")
            page.add_script_tag(path=str(script))
            page.evaluate("(input)=>{window.view=StudioReview.open(input)}", {"graph": graph, "color": color})

            def snapshot(frame, view, size):
                return page.evaluate(
                    """sample=>Promise.race([
                        window.view.capture(sample),
                        new Promise((_,reject)=>setTimeout(()=>reject(new Error('RENDER_TIMEOUT')),24000))
                    ])""",
                    {"frame": frame, "view": view, "size": size},
                )

            def mesh(frame, previous):
                return page.evaluate("([f,counts])=>window.view.geometry(f,counts)", [frame, previous])

            def cleanup():
                try:
                    if not page.is_closed():
                        page.evaluate("()=>window.view.dispose()")
                finally:
                    context.close()

            return snapshot, mesh, cleanup

        snapshot, mesh, cleanup = _viewport.call(connect)

        def capture(frame, view="play", size=300):
            ctx.check_cancelled()
            sample = _viewport.call(lambda: snapshot(frame, view, size))
            png = base64.b64decode(sample.pop("png"), validate=True)
            with Image.open(io.BytesIO(png), formats=["PNG"]) as im:
                if im.size != (size, size):
                    raise ValueError("invalid dimensions")
                return im.convert("RGB"), sample

        def geometry(frame, previous):
            ctx.check_cancelled()
            return _viewport.call(lambda: mesh(frame, previous))

        capture.geometry = geometry
        try:
            yield capture
        except BaseException:
            # If the renderer crashed, preserve the original error for
            # automatic context recovery instead of masking it with teardown.
            with suppress(Exception):
                _viewport.call(cleanup)
            raise
        else:
            _viewport.call(cleanup)
    except (BrowserError, FlowError, subprocess.SubprocessError, OSError) as exc:
        reason = str(exc).splitlines()[0][:180]
        raise Problem(
            503, tr("特效视口未能渲染，已停止评审：{reason}", reason=reason), code="VFX_RENDER"
        ) from exc
    finally:
        _gpu.release()
