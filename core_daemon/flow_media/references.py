"""Validate an inbound reference and stage only decoded pixels for media providers."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from ..i18n import tr
from ..store import Problem


def archive_once(path: Path, data: bytes) -> None:
    """Publish a fully written, immutable file. Concurrent identical imports share it."""
    if path.is_file():
        return
    fd, name = tempfile.mkstemp(dir=path.parent)
    staging = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        try:
            os.link(staging, path)
        except FileExistsError:
            pass
    finally:
        staging.unlink(missing_ok=True)


# A generated picture keeps the size the provider drew it at (Flow and agents decide their own upper limit).
GENERATED = {"max_side": 8192, "max_bytes": 96 * 1024 * 1024, "max_pixels": 8192 * 8192}


def clean_image(store, path: Path, *, max_side: int = 2048, max_bytes: int = 25 * 1024 * 1024,
                max_pixels: int = 24_000_000) -> Path:
    """`path` as a metadata-free PNG in the inputs archive. References sent to a provider are reduced to `max_side`;
    generated pictures pass `GENERATED`."""
    try:
        if not path.is_file() or not 0 < path.stat().st_size <= max_bytes:
            raise ValueError
        with Image.open(path, formats=["PNG", "JPEG", "WEBP", "BMP"]) as img:
            if img.width * img.height > max_pixels or getattr(img, "is_animated", False):
                raise ValueError
            pixels = ImageOps.exif_transpose(img).convert("RGBA")
            pixels.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            pixels.info.clear()
            data = io.BytesIO()
            pixels.save(data, format="PNG")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise Problem(422, tr("请使用有效的 PNG、JPEG、WebP 或 BMP 参考图"), code="MEDIA_REFERENCE") from exc
    content = data.getvalue()
    folder = store.root / "workflow_inputs" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (hashlib.sha256(content).hexdigest() + ".png")
    archive_once(target, content)
    return target


def workshop_images(store, attachments) -> list[str]:
    if not attachments:
        return []
    if not isinstance(attachments, list) or len(attachments) > 8:
        raise Problem(422, tr("最多添加 8 张参考图"), code="MEDIA_REFERENCE")
    roots = [(folder / "agent_attachments").resolve() for folder in (store.root, store.exports)]
    result = []
    for item in attachments:
        try:
            path = Path(item["path"]).resolve(strict=True)
            if not any(path.is_relative_to(root) for root in roots):
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise Problem(422, tr("找不到上传的参考图"), code="MEDIA_REFERENCE") from exc
        result.append(str(clean_image(store, path)))
    return result
