"""Pictures a set is made of: skies all round, colours, slopes and roughness of materials. A picture goes by an id made from
its content, so a set that names it finds the same one everywhere."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..i18n import tr
from ..image_limits import MAX_FILE_BYTES, MAX_PIXELS
from ..store import Problem, Store
from .color import linear as from_srgb

ENDS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
RADIANCE = ".hdr"
MIMES = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp", RADIANCE: "image/vnd.radiance"}
NAME = re.compile(r"[0-9a-f]{16}\.(png|jpg|webp|hdr)")


def folder(store: Store) -> Path:
    return store.root / "scene_pictures"


def fits(size: int) -> None:
    if size > MAX_FILE_BYTES:
        raise Problem(413, tr("图片太大：最多 {n} MB", n=MAX_FILE_BYTES >> 20), code="SCENE_PICTURE")


def _unreadable() -> Problem:
    return Problem(422, tr("只能添加 PNG、JPEG、WebP 和 Radiance HDR 图片，每张最多 {n} 百万像素", n=MAX_PIXELS // 1_000_000), code="SCENE_PICTURE")


def _read(data: bytes) -> tuple[np.ndarray, str]:
    """Pixels [row, column, rgb] as they are stored, and the ending of the kind of file."""
    if data[:2] == b"#?":
        size = re.search(rb"\n-Y (\d+) \+X (\d+)\n", data[:4096])
        pixels = cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR) if size and int(size[1]) * int(size[2]) <= MAX_PIXELS else None
        if pixels is None or not np.isfinite(pixels).all():
            raise _unreadable()
        return pixels[..., ::-1], RADIANCE
    try:
        with Image.open(io.BytesIO(data), formats=tuple(ENDS)) as picture:
            if picture.width * picture.height > MAX_PIXELS:
                raise _unreadable()
            return np.asarray(picture.convert("RGB")), ENDS[picture.format]
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise _unreadable() from exc


def keep(store: Store, data: bytes) -> dict[str, Any]:
    fits(len(data))
    pixels, end = _read(data)
    name = hashlib.sha256(data).hexdigest()[:16] + end
    place = folder(store) / name
    if not place.is_file():
        place.parent.mkdir(parents=True, exist_ok=True)
        fresh = place.with_name(place.name + ".new")
        fresh.write_bytes(data)
        fresh.replace(place)
    return {"id": name, "width": pixels.shape[1], "height": pixels.shape[0]}


def find(store: Store, name: str) -> Path:
    place = folder(store) / name
    if not NAME.fullmatch(name) or not place.is_file():
        raise Problem(404, tr("没有图片 {id}，先把它加进来", id=name), code="SCENE_PICTURE")
    return place


def stored(store: Store, name: str) -> np.ndarray:
    """[row, column, rgb] from 0 to 1 as written in the file, or the light itself for a Radiance picture."""
    pixels, end = _read(find(store, name).read_bytes())
    return pixels.astype("f4") if end == RADIANCE else pixels.astype("f4") / 255


def linear(store: Store, name: str) -> np.ndarray:
    pixels = stored(store, name)
    return pixels if name.endswith(RADIANCE) else from_srgb(pixels).astype("f4")
