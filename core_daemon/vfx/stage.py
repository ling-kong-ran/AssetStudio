"""Pictures of effects and scenes: the workshop's own player in a browser without a window.

No service listens on a port. The page has no network; every file it asks for is answered from memory here.
"""

from __future__ import annotations

import base64
import json
import re
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import numpy as np

from .. import headless, installed_browser
from ..headless import ORIGIN, ask, picture
from ..i18n import tr
from ..store import Problem
from . import gas, geometry
from .compile import packed_header

# Chromium offers WebGPU on Linux only when it is asked to.
COMPUTE = dict(headless=True, args=[
    "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", *(["--enable-features=Vulkan"] if sys.platform.startswith("linux") else [])])
_viewport = headless.Browser("vfx-stage")


STANDING = dict(x=0, y=0, z=0, rotation=0, scale=1, startFrame=0, visible=True)


@dataclass
class Effect:
    data: bytes  # packed tables of compile_design
    row: dict[str, Any] = field(default_factory=dict)  # as in the items of a scene (scene_design/schema.py); left out, as in STANDING at full brightness

    def told(self, i: int) -> dict[str, Any]:
        return {"id": f"effect-{i}", **STANDING, "intensity": 1, **self.row}


@dataclass
class Actor:
    data: bytes  # GLB
    row: dict[str, Any] = field(default_factory=dict)  # as in the actors of a scene; left out, as in STANDING with its first motion going round

    def told(self, i: int) -> dict[str, Any]:
        return {"id": f"actor-{i}", **STANDING, "pivot": [0, 0, 0], "clipIndex": 0, "speed": 1, "loop": True, **self.row}


def script() -> Path:
    return headless.script("vfx")


def _answer(files: dict[str, tuple[bytes, str]]):
    """`files`: content and media type of everything the page may ask for beside gas, by its path."""
    def route(route):
        request = route.request
        path = urlsplit(request.url).path
        if request.method != "GET" or not request.url.startswith(ORIGIN + "/"):
            return route.abort()
        if path == "/":
            return route.fulfill(content_type="text/html", body="<!doctype html><meta charset=utf-8><body></body>")
        if path in files:
            return route.fulfill(body=files[path][0], content_type=files[path][1])
        wanted = re.fullmatch(r"/gas/([a-z0-9_]+)\.(json|png)", path)
        entry = gas.known(wanted[1]) if wanted else None
        if entry is None:
            return route.fulfill(status=404, body="")
        if wanted[2] == "json":
            return route.fulfill(content_type="application/json", body=json.dumps({k: entry[k] for k in ("file", "size", "frames")}))
        try:
            return route.fulfill(content_type="image/png", body=gas.png(wanted[1]))
        except Problem as exc:
            return route.fulfill(status=exc.status, body="")

    return route


def computing(work: Callable[[Any], Any], limit: str):
    """What `work(page)` returns, with the page in a browser of its own that may compute on the graphics card. The memory of the
    card is free again afterwards, also when the time of `limit` is over (TimeoutError) or the run was stopped."""
    built, browser = script(), headless.Browser("vfx-gas", launching=COMPUTE, rest=0)

    def run():
        try:
            return work(browser.page(_answer({}), built))
        finally:
            browser.close()

    return browser.call(run, limit)


PAGES = {"vfx": "StudioReview", "scene": "ScenePage"}  # what the scripts of headless.py call themselves
FOV = 40  # degrees from bottom to top


def framing(extent) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Eye and target from the height a player usually looks from, so that most of an effect fits a 16:9 picture."""
    wide, high = max(extent[0], 1.2), max(extent[1], 1.9)
    away = max(high * 0.62, wide * 0.62) / 0.36 + wide * 0.35  # 0.36: half of the 40 degree view
    return (0.0, high * 0.42 + away * 0.3, away * 0.95), (0.0, high * 0.42, 0.0)


def figure() -> bytes:
    """A person of 1.75 m for the page (shapeOf in src/vfx/review.ts): how many corners, their places, their normals, the triangles."""
    places, normals, _, triangles = geometry.build(dict(type="figure", height=1.75), 0)
    return np.uint32(len(places)).tobytes() + b"".join(part.astype(kind).tobytes() for part, kind in ((places, "<f4"), (normals, "<f4"), (triangles, "<u4")))


def _simulated(effect: bytes, check_cancelled) -> None:
    """Gas that was never simulated on this computer is now, before a page waits for it."""
    for name in gas.missing(packed_header(effect)["gases"]):
        check_cancelled()
        gas.png(name)


@contextmanager
def _opened(page_name: str, opening: dict[str, Any], effects, actors, files: dict[str, tuple[bytes, str]], check_cancelled, start="open"):
    """Yields `run(operation)`, which calls `operation(page)` on the thread of a page that has these things on its stage as `view`:
    what its function `start` made of `opening`."""
    try:
        from playwright.sync_api import Error as BrowserError
    except ImportError as exc:
        raise Problem(503, tr("缺少特效预览组件"), code="VFX_RENDER_MISSING") from exc

    files, opening = dict(files), dict(opening, effects=[], actors=[])
    for kind, things in (("effects", effects), ("actors", actors)):
        for i, thing in enumerate(things):
            path = f"/{kind}/{i}"
            files[path] = thing.data, "application/octet-stream"
            opening[kind].append({"file": path, **thing.told(i)})
    for effect in effects:
        _simulated(effect.data, check_cancelled)
    while not _viewport.turn.acquire(timeout=0.5):
        check_cancelled()
    try:
        check_cancelled()
        built = headless.script(page_name)

        def connect():
            page = _viewport.page(_answer(files), built)
            try:
                ask(page, f"async i=>{{window.view=await {PAGES[page_name]}.{start}(i)}}", opening)
            except BrowserError as exc:
                if "WebGL" not in str(exc) or _viewport.software:
                    raise
                _viewport.software = True
                _viewport.close()
                return connect()
            return page

        def close():
            with suppress(Exception):
                page.evaluate("()=>window.view.dispose()")
            page.context.close()

        page = _viewport.call(connect)

        def run(operation):
            check_cancelled()
            return _viewport.call(lambda: operation(page), page=page)

        run.files = files
        try:
            yield run
        finally:
            with suppress(Exception):
                _viewport.call(close, page=page)
    except (BrowserError, installed_browser.BrowserMissing, OSError) as exc:
        reason = str(exc).splitlines()[0]
        raise headless.problem(exc, 503, tr("画面没有渲染出来：{reason}", reason=reason), "VFX_RENDER") from exc
    finally:
        _viewport.turn.release()


@contextmanager
def stage(*, effects=(), actors=(), eye=(0.0, 1.6, 6.0), target=(0.0, 1.0, 0.0), fov=FOV, figures=(), daylight=0.0, reach=9.0, fps=30, check_cancelled=lambda: None):
    """A neutral place to look at effects. Yields `capture(frame, width, height, ...)`, which returns a PNG. Eye, target, places of
    the figures and light of the stage hold for every shot that does not name its own; `reach` is how many metres around the
    middle belong to it, `fps` the rate of its frames; `only` shows a single layer, `without` leaves one out, `counting` shows
    what the picture costs instead of what it is (READS in src/vfx/shaders.ts). `capture.change(effect, i)` puts another design in the
    place of the effect number `i`, which takes much less time than another stage."""
    opening = {"stage": dict(figures=list(figures), eye=eye, target=target, fov=fov, daylight=daylight, reach=reach, fps=fps)}
    files = {"/figure": (figure(), "application/octet-stream")} if len(figures) else {}
    with _opened("vfx", opening, effects, actors, files, check_cancelled) as run:

        def capture(frame, width, height, *, eye=eye, target=target, figures=figures, daylight=daylight, only=None, without=None, counting=False) -> bytes:
            shot = dict(frame=frame, width=width, height=height, eye=eye, target=target, figures=list(figures), daylight=daylight, only=only, without=without,
                        counting=counting)
            return base64.b64decode(run(lambda page: ask(page, "i=>window.view.capture(i)", shot)), validate=True)

        def change(effect: Effect, i: int = 0) -> None:
            _simulated(effect.data, check_cancelled)
            file = f"/effects/{i}"
            run.files[file] = effect.data, "application/octet-stream"
            run(lambda page: ask(page, "([id,file])=>window.view.change(id,file)", [effect.told(i)["id"], file]))

        def profile(frames, size):
            return run(lambda page: ask(page, "i=>window.view.profile(i)", dict(frames=frames, size=size)))

        capture.profile = profile
        capture.change = change
        yield capture


def _photograph(page, shot: dict[str, Any]) -> bytes:
    page.set_viewport_size({"width": shot["width"], "height": shot["height"]})
    ask(page, "i=>window.view.show(i)", shot)
    return picture(page)


def _named(files) -> dict[str, tuple[bytes, str]]:
    return {f"/files/{name}": file for name, file in files.items()}


@contextmanager
def scene(built, *, effects=(), actors=(), over=None, files=None, fps=30, check_cancelled=lambda: None):
    """A scene in its set, drawn as the view of the director draws it (src/scene/picture). `built`: from scene_design/sets.py.
    `over`: what its interfaces are drawn from (Over in src/scene/picture/page.tsx), with their `files`, {id: (content, media type)}.
    Yields `capture(frame, width, height, camera)`, which returns a PNG; `camera`: a ShotCamera of src/scene/picture/shots.ts."""
    answers = {f"/set/{name}": (built.file(name).read_bytes(), "application/octet-stream") for name in ("set.glb", "sky.hdr")}
    answers |= _named(files or {})
    opening = {"set": {"about": built.about, "glb": "/set/set.glb", "sky": "/set/sky.hdr"}, "fps": fps, "over": over}
    with _opened("scene", opening, effects, actors, answers, check_cancelled) as run:

        def capture(frame, width, height, camera, **more) -> bytes:
            return run(lambda page: _photograph(page, dict(frame=frame, width=width, height=height, camera=camera, **more)))

        capture.cost = lambda: run(lambda page: page.evaluate("window.view.cost()"))
        capture.around = lambda height: run(lambda page: ask(page, "i=>window.view.around(i)", height))
        yield capture


def around(built, height: int) -> np.ndarray:
    """The light that arrives in the middle of a set from all around, as `scene` lights it: [height, 2 * height, 3], laid out like sky.hdr."""
    with scene(built) as capture:
        numbers = np.frombuffer(base64.b64decode(capture.around(height)), "<f4")
    return numbers.reshape(height, 2 * height, 4)[::-1, :, :3]


def covered(picture: bytes, frame: int, width: int, height: int, *, over, files) -> bytes:
    """A PNG of a scene that was taken elsewhere, with the interfaces of a frame over it as `scene` lays them. `over`, `files`: as there."""
    with _opened("scene", {"picture": "/picture", "over": over}, (), (), {"/picture": (picture, "image/png"), **_named(files)}, lambda: None, start="openPicture") as run:
        return run(lambda page: _photograph(page, dict(frame=frame, width=width, height=height)))
