"""Pictures and fonts of interface documents. A file goes by an id made from its content, so a document that names it
finds the same one everywhere."""

from __future__ import annotations

import hashlib
import io
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

from ..i18n import tr
from ..image_limits import MAX_TEXTURE_SIDE
from ..references import open_picture
from ..store import Problem, Store
from .schema import DATA, FACES, FILE

FONTS = DATA / "fonts"
PICTURE_ENDS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
FONT_ENDS = {b"\x00\x01\x00\x00": ".ttf", b"true": ".ttf", b"OTTO": ".otf"}
# Faces of the default font, by weight. They have the Latin letters; what they lack is drawn with a font of the system.
DEFAULT_FACES = {weight: FONTS / f"IBMPlexSans-{weight}.ttf" for weight in (400, 500, 600)}
MONOSPACED = FONTS / "IBMPlexMono-500.ttf"


def folder(store: Store) -> Path:
    return store.root / "ui_files"


def _id(data: bytes, end: str) -> str:
    return hashlib.sha256(data).hexdigest()[:16] + end


@lru_cache(maxsize=1)
def shipped() -> dict[str, Path]:
    """Fonts that come with the app, by id."""
    return {_id(place.read_bytes(), place.suffix): place for place in sorted(FONTS.glob("*.ttf"))}


def keep(store: Store, data: bytes) -> dict[str, Any]:
    """Stores a picture or font and describes it."""
    end = FONT_ENDS.get(data[:4]) or _picture_end(data)
    file_id = _id(data, end)
    about = describe(data, end)
    place = folder(store) / file_id
    if file_id not in shipped() and not place.is_file():
        place.parent.mkdir(parents=True, exist_ok=True)
        fresh = place.with_name(place.name + ".new")
        fresh.write_bytes(data)
        fresh.replace(place)
    return {"id": file_id, **about}


def _picture_end(data: bytes) -> str:
    try:
        with open_picture(io.BytesIO(data), list(PICTURE_ENDS)) as picture:
            size = picture.size
            picture.verify()
            end = PICTURE_ENDS[picture.format]
    except (OSError, SyntaxError, ValueError, KeyError) as exc:
        raise Problem(422, tr("只能添加 PNG、JPEG、WebP 图片和 TTF、OTF 字体"), code="UI_FILE") from exc
    if max(size) > MAX_TEXTURE_SIDE:
        raise Problem(422, tr("这张图片是 {width}×{height}，游戏引擎的贴图边长最多 {limit}，请先缩小", width=size[0], height=size[1],
                              limit=MAX_TEXTURE_SIDE), code="UI_FILE")
    return end


def find(store: Store, file_id: str) -> Path | None:
    if not FILE.fullmatch(file_id):
        return None
    place = shipped().get(file_id) or folder(store) / file_id
    return place if place.is_file() else None


def describe(data: bytes, end: str) -> dict[str, Any]:
    if end in FACES:
        return {"kind": "font", **font(data)}
    with Image.open(io.BytesIO(data)) as picture:
        return {"kind": "picture", "width": picture.width, "height": picture.height}


# -------------------------------------------------------------------------------------------------------------- fonts
def _tables(data: bytes) -> dict[str, bytes]:
    count, = struct.unpack_from(">H", data, 4)
    out = {}
    for i in range(count):
        tag, _, at, length = struct.unpack_from(">4sLLL", data, 12 + 16 * i)
        out[tag.decode("latin-1")] = data[at:at + length]
    return out


def font(data: bytes) -> dict[str, Any]:
    """Names of the family and of the style in it, weight, what it says about its licence, and whether its maker lets it be
    passed on inside of other work (OS/2 fsType)."""
    try:
        tables = _tables(data)
        weight, _, rights = struct.unpack_from(">HHH", tables["OS/2"], 4)
        return {"family": _name(tables["name"], 16, 1), "style": _name(tables["name"], 17, 2), "weight": weight, "embeddable": not rights & 2, "licence": licence(data)}
    except (KeyError, struct.error, UnicodeDecodeError) as exc:
        raise Problem(422, tr("这个字体文件读不出来"), code="UI_FILE") from exc


def licence(data: bytes) -> str:
    """What the font says about its licence, "" when it says nothing."""
    names = _tables(data)["name"]
    return "\n".join(filter(None, (_name(names, 13), _name(names, 14))))


def extents(data: bytes) -> tuple[float, float]:
    """How far the letters reach above and below the line, as shares of the size."""
    tables = _tables(data)
    unit, = struct.unpack_from(">H", tables["head"], 18)
    use_typographic = struct.unpack_from(">H", tables["OS/2"], 62)[0] & 1 << 7
    above, below = struct.unpack_from(">hh", tables["OS/2"], 68) if use_typographic else struct.unpack_from(">hh", tables["hhea"], 4)
    return above / unit, -below / unit


def _name(table: bytes, *kinds: int) -> str:
    """The text of the first of these kinds that the font has, in English where it says it in several languages."""
    _, count, start = struct.unpack_from(">HHH", table, 0)
    found: dict[int, str] = {}
    for i in range(count):
        platform, _, language, kind, length, at = struct.unpack_from(">HHHHHH", table, 6 + 12 * i)
        if kind in kinds and platform in (0, 3) and (kind not in found or (platform, language) == (3, 0x409)):
            found[kind] = table[start + at:start + at + length].decode("utf-16-be")
    return next((found[kind] for kind in kinds if kind in found), "")


@lru_cache(maxsize=64)
def letters(place: Path) -> frozenset[int]:
    """Characters a font can draw."""
    table = _tables(place.read_bytes())["cmap"]
    count, = struct.unpack_from(">H", table, 2)
    out: set[int] = set()
    for i in range(count):
        platform, _, at = struct.unpack_from(">HHL", table, 4 + 8 * i)
        kind, = struct.unpack_from(">H", table, at)
        if platform not in (0, 3):
            continue
        if kind == 4:
            pairs, = struct.unpack_from(">H", table, at + 6)
            ends = struct.unpack_from(f">{pairs // 2}H", table, at + 14)
            starts = struct.unpack_from(f">{pairs // 2}H", table, at + 16 + pairs)
            for first, last in zip(starts, ends):
                out.update(range(first, last + 1))
        elif kind == 12:
            groups, = struct.unpack_from(">L", table, at + 12)
            for g in range(groups):
                first, last, _ = struct.unpack_from(">LLL", table, at + 16 + 12 * g)
                out.update(range(first, last + 1))
    return frozenset(out - {0xFFFF})
