"""Pictures and measurements of interfaces: the workshop's own renderer in a browser without a window.

    draw(store, document, artboard_id, size=, locale=, states=)       PNG, transparent where there is no backdrop
    measure(...)                                                      rectangles of all nodes, lines of all texts
    paint(store, document, artboard_id, node_ids, ...)                the paint of single nodes without their children
    svg(...)                                                          the artboard with real shapes and texts

`view` keeps the page open for several of them. `states` maps ids of controls to the states they are shown in. Nodes
inside of components are named as in tree.expand: instance/node, repeat/0/node.
"""

from __future__ import annotations

import base64
import subprocess
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlsplit
from xml.sax.saxutils import escape

from .. import headless, installed_browser
from ..i18n import tr
from ..store import Problem, Store
from . import files
from .schema import STATES, icons, problems
from .tree import expand, walk

_browser = headless.Browser("interface-pages")
DEFAULT_FAMILY, DEFAULT_NAME = "Studio Interface", "IBM Plex Sans"  # in the page (src/uivector/fonts.ts), and what it is
MIMES = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp", ".ttf": "font/ttf", ".otf": "font/otf"}


@dataclass(frozen=True)
class Paint:
    """`rect`: the node in the artboard; `around`: what the picture covers, with shadow and overhanging parts. [x, y, width, height]"""
    png: bytes
    rect: tuple[float, float, float, float]
    around: tuple[float, float, float, float]


def faces() -> dict[str, str]:
    """File ids of the default font, by weight."""
    ids = {place: name for name, place in files.shipped().items()}
    return {str(weight): ids[place] for weight, place in files.DEFAULT_FACES.items()}


def _own(file_id: str) -> str:
    """Family of a font of the document in the page."""
    return f"ui-{file_id.replace('.', '-')}"


def named_files(document: dict[str, Any]) -> set[str]:
    """Ids of all pictures and fonts a document names, wherever they stand."""
    found = {font["file"] for font in document["fonts"].values()}

    def look(value):
        if isinstance(value, dict):
            if isinstance(value.get("asset"), str):
                found.add(value["asset"])
            for inner in value.values():
                look(inner)
        elif isinstance(value, list):
            for inner in value:
                look(inner)

    look([document["components"], document["artboards"]])
    return found


class View:
    """An open page. Every call names what it wants to see."""

    def __init__(self, store: Store, document: dict[str, Any], page, check_cancelled: Callable[[], None]):
        self.store, self.document, self.page, self.check_cancelled = store, document, page, check_cancelled
        self.there = {name for name in named_files(document) if files.find(store, name)}

    def _shown(self, artboard_id, size, locale, states, flat=False) -> tuple[int, int]:
        board = next((board for board in self.document["artboards"] if board["id"] == artboard_id), None)
        if board is None:
            raise Problem(404, tr("没有画板 {id}", id=artboard_id), code="UI_ARTBOARD")
        if locale is not None and locale not in self.document["texts"]:
            raise Problem(422, tr("没有语言 {locale}；已有 {known}", locale=locale, known=", ".join(self.document["texts"]) or "-"), code="UI_LOCALE")
        if states:
            _states(self.document, board, states)
        width, height = (round(side) for side in (size or (board["width"], board["height"])))
        self.check_cancelled()
        self.page.set_viewport_size({"width": width, "height": height})
        headless.ask(self.page, "i=>InterfacePage.show(i)", {
            "document": self.document, "artboard": artboard_id, "width": width, "height": height, "locale": locale, "states": states or {}, "flat": flat,
            "icons": icons(), "files": sorted(self.there), "faces": faces()})
        return width, height

    def _picture(self, **k) -> bytes:
        return self.page.screenshot(type="png", omit_background=True, **k)

    def draw(self, artboard_id, *, size=None, locale=None, states=None, letters=True) -> bytes:
        def run():
            self._shown(artboard_id, size, locale, states)
            if not letters:
                self.page.evaluate("InterfacePage.letters(false)")
            return self._picture()
        return _do(run)

    def measure(self, artboard_id, *, size=None, locale=None, states=None, flat=True) -> dict[str, Any]:
        """Rectangles as the layout has them, or, not `flat`, around what the picture shows: turned, scaled and moved."""
        def run():
            self._shown(artboard_id, size, locale, states, flat=flat)
            return headless.ask(self.page, "()=>InterfacePage.measure()", None)
        return _do(run)

    def svg(self, artboard_id, *, size=None, locale=None, states=None) -> tuple[str, list[str]]:
        def run():
            self._shown(artboard_id, size, locale, states, flat=True)
            return headless.ask(self.page, "()=>InterfacePage.svg()", None)
        out = _do(run)
        said = {"blur": tr("SVG 没有背景模糊，这一项没有带出")}
        text, notes = self._with_fonts(out["svg"], out["faces"])
        return text, [*(said[note] for note in out["notes"]), *notes]

    def _with_fonts(self, text: str, used: list[list[str]]) -> tuple[str, list[str]]:
        """The real names of the fonts, and their files inside, as far as their makers allow it."""
        weights = {int(weight) for family, weight in used if family == DEFAULT_FAMILY}
        faces_ = {files.DEFAULT_FACES[min(files.DEFAULT_FACES, key=lambda known: abs(known - weight))]: DEFAULT_FAMILY for weight in weights}
        faces_ |= {files.find(self.store, name): own for name, own in ((font["file"], _own(font["file"])) for font in self.document["fonts"].values())
                   if name in self.there and any(family == own for family, _ in used)}
        rules, notes = [], []
        for place, own in faces_.items():
            data = place.read_bytes()
            about = files.font(data)
            family = DEFAULT_NAME if own == DEFAULT_FAMILY else about["family"]
            text = text.replace(f"&quot;{own}&quot;", f"&quot;{escape(family)}&quot;")
            if about["embeddable"]:
                rules.append(f'@font-face{{font-family:"{family}";font-weight:{about["weight"]};src:url(data:{MIMES[place.suffix]};base64,{base64.b64encode(data).decode("ascii")})}}')
            else:
                notes.append(tr("字体 {font} 的授权不允许嵌入，打开 SVG 的电脑要装有它", font=family))
        return text.replace("<defs>", f"<defs><style>{escape(''.join(rules))}</style>", 1), notes

    def paint(self, artboard_id, node_ids: Sequence[str], *, size=None, locale=None, states=None) -> dict[str, Paint]:
        def run():
            width, height = self._shown(artboard_id, size, locale, states, flat=True)
            out = {}
            for node_id in node_ids:
                self.check_cancelled()
                place = self.page.evaluate("i=>InterfacePage.alone(i)", node_id)
                if place is None:
                    raise Problem(404, tr("画板里没有可见的节点 {id}", id=node_id), code="UI_NODE")
                x, y, w, h = place["around"]
                # What reaches past the edge of the screen is part of the paint as well.
                left, top = max(0, -x), max(0, -y)
                self.page.set_viewport_size({"width": max(width, x + w) + left, "height": max(height, y + h) + top})
                self.page.evaluate("([x,y])=>{const s=document.getElementById('stage').style;s.left=x+'px';s.top=y+'px';s.overflow='visible'}", [left, top])
                png = self._picture(clip={"x": x + left, "y": y + top, "width": max(1, w), "height": max(1, h)})
                self.page.evaluate("()=>{const s=document.getElementById('stage').style;s.left=s.top='0';s.overflow=''}")
                self.page.set_viewport_size({"width": width, "height": height})
                out[node_id] = Paint(png, tuple(place["rect"]), (x, y, w, h))
            return out
        return _do(run)


def _states(document, board, states):
    controls = {node["id"]: node["role"] for node in walk(expand(document, board["root"])) if node["type"] == "control"}
    for name, wanted in states.items():
        if name not in controls:
            raise Problem(422, tr("没有控件 {id}", id=name), code="UI_STATE")
        unknown = [state for state in wanted if state not in STATES[controls[name]]]
        if unknown:
            raise Problem(422, tr("控件 {id} 没有状态 {state}；可用 {known}", id=name, state=", ".join(unknown), known=", ".join(STATES[controls[name]]) or "-"), code="UI_STATE")


def _do(operation):
    from playwright.sync_api import Error as BrowserError

    try:
        return _browser.call(operation)
    except (BrowserError, installed_browser.BrowserMissing, subprocess.SubprocessError, OSError) as exc:
        raise Problem(503, tr("界面没有渲染出来：{reason}", reason=str(exc).splitlines()[0][:180]), code="UI_RENDER") from exc


@contextmanager
def view(store: Store, document: dict[str, Any], *, check_cancelled: Callable[[], None] = lambda: None) -> Iterator[View]:
    wrong = problems(document)
    if wrong:
        raise Problem(422, tr("界面文档不符合格式：{problem}", problem=str(wrong[0])), code="UI_FORMAT")
    known = named_files(document) | set(faces().values())

    def answer(route):
        request = route.request
        path = urlsplit(request.url).path
        if request.method != "GET" or not request.url.startswith(headless.ORIGIN + "/"):
            return route.abort()
        if path == "/":
            return route.fulfill(content_type="text/html", body="<!doctype html><meta charset=utf-8><body></body>")
        name = path.removeprefix("/files/")
        place = files.find(store, name) if name in known else None
        if place is None:
            return route.fulfill(status=404, body="")
        return route.fulfill(content_type=MIMES[place.suffix], body=place.read_bytes())

    def connect():
        context = _browser.context()
        context.route("**/*", answer)
        page = context.new_page()
        page.goto(headless.ORIGIN + "/")
        page.add_script_tag(path=str(headless.script("ui")))
        return context, page

    while not _browser.turn.acquire(timeout=0.5):
        check_cancelled()
    try:
        context, page = _do(connect)
        try:
            yield View(store, document, page, check_cancelled)
        finally:
            with suppress(Exception):
                _browser.call(context.close)
    finally:
        _browser.turn.release()


def draw(store: Store, document: dict[str, Any], artboard_id: str, *, check_cancelled: Callable[[], None] = lambda: None, **how) -> bytes:
    with view(store, document, check_cancelled=check_cancelled) as page:
        return page.draw(artboard_id, **how)


def measure(store: Store, document: dict[str, Any], artboard_id: str, *, check_cancelled: Callable[[], None] = lambda: None, **how) -> dict[str, Any]:
    with view(store, document, check_cancelled=check_cancelled) as page:
        return page.measure(artboard_id, **how)


def paint(store: Store, document: dict[str, Any], artboard_id: str, node_ids: Sequence[str], *, check_cancelled: Callable[[], None] = lambda: None, **how) -> dict[str, Paint]:
    with view(store, document, check_cancelled=check_cancelled) as page:
        return page.paint(artboard_id, node_ids, **how)


def svg(store: Store, document: dict[str, Any], artboard_id: str, *, check_cancelled: Callable[[], None] = lambda: None, **how) -> tuple[str, list[str]]:
    with view(store, document, check_cancelled=check_cancelled) as page:
        return page.svg(artboard_id, **how)
