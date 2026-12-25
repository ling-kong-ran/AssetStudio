"""Validate an inbound reference and stage only decoded pixels for media providers."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from .i18n import tr
from .image_limits import MAX_FILE_BYTES, MAX_PIXELS, MAX_SIDE
from .store import Problem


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
GENERATED = {"max_side": MAX_SIDE}


def clean_image(store, path: Path, *, max_side: int = 2048) -> Path:
    """`path` as a metadata-free PNG in the inputs archive. References sent to a provider are reduced to `max_side`;
    generated pictures pass `GENERATED`. A disk that is full or cannot be written raises its own error: nothing is wrong
    with the picture then."""
    return _archive(store, _opened(path), max_side)


def cleaned(path: Path, *, max_side: int = 2048) -> bytes:
    """The same without keeping it."""
    return _png(_opened(path), max_side)


def _opened(path: Path) -> Image.Image:
    try:
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_FILE_BYTES:
            raise ValueError
        with Image.open(path, formats=["PNG", "JPEG", "WEBP", "BMP"]) as img:
            if img.width * img.height > MAX_PIXELS or getattr(img, "is_animated", False):
                raise ValueError
            return ImageOps.exif_transpose(img).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise Problem(422, tr("请使用有效的 PNG、JPEG、WebP 或 BMP 参考图"), code="MEDIA_REFERENCE") from exc


def _png(image: Image.Image, max_side: int) -> bytes:
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    image.info.clear()
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def _archive(store, image: Image.Image, max_side: int) -> Path:
    content = _png(image, max_side)
    folder = store.root / "workflow_inputs" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (hashlib.sha256(content).hexdigest() + ".png")
    archive_once(target, content)
    return target


def _uploaded(store, attachments) -> list[Path]:
    if not attachments:
        return []
    if not isinstance(attachments, list) or len(attachments) > 8:
        raise Problem(422, tr("最多添加 8 个参考文件"), code="MEDIA_REFERENCE")
    roots = [(folder / "agent_attachments").resolve() for folder in (store.root, store.exports)]
    result = []
    for item in attachments:
        try:
            path = Path(item["path"]).resolve(strict=True)
            if not any(path.is_relative_to(root) for root in roots):
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise Problem(422, tr("找不到上传的参考图"), code="MEDIA_REFERENCE") from exc
        result.append(path)
    return result


def workshop_images(store, attachments) -> list[str]:
    return [str(clean_image(store, path)) for path in _uploaded(store, attachments)]


VIDEO_FRAMES = 16
VIDEO_SECONDS = 60


def _telling_moments(changes: list[float], count: int) -> list[int]:
    """Frames that tell what happens: half of the way through a video is its time, the other half how much the picture
    changes, so a flash of a few frames is not lost between two evenly spaced moments. `changes` holds how much every
    frame differs from the one before it."""
    last, whole = len(changes) - 1, sum(changes)
    chosen, passed, want = {0, last}, 0.0, 1
    for at, change in enumerate(changes):
        passed += change
        way = at / last if whole == 0 else 0.5 * at / last + 0.5 * passed / whole
        if way >= want / (count - 1):
            chosen.add(at)
            while way >= want / (count - 1):
                want += 1
    while len(chosen) < min(count, len(changes)):  # a cut takes several steps at once
        order = sorted(chosen)
        a, b = max(zip(order, order[1:]), key=lambda pair: pair[1] - pair[0])
        chosen.add((a + b) // 2)
    return sorted(chosen)


def video_frames(path: Path, count: int = VIDEO_FRAMES) -> list[tuple[float, Image.Image]] | None:
    """The telling moments of a video with their time in seconds, or None when the file is not a video."""
    import cv2
    import numpy as np

    def read():
        # Reading on is exact, seeking lands on key frames in many formats.
        video = cv2.VideoCapture(str(path))
        try:
            while video.isOpened():
                ok, frame = video.read()
                if not ok:
                    return
                yield frame
        finally:
            video.release()

    video = cv2.VideoCapture(str(path))
    try:
        total, rate = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or total < 2 or not rate > 0:
            return None
    finally:
        video.release()
    if total / rate > VIDEO_SECONDS:
        raise Problem(422, tr("参考视频最长 {n} 秒，请先剪出要参考的那一段", n=VIDEO_SECONDS), code="MEDIA_REFERENCE")
    changes, before = [], None
    for frame in read():
        small = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
        changes.append(0.0 if before is None else float(np.abs(small - before).mean()))
        before = small
    if len(changes) < 2:
        return None
    wanted = set(_telling_moments(changes, count))
    return [(round(at / rate, 2), Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            for at, frame in enumerate(read()) if at in wanted]


def workshop_pictures(store, attachments) -> list[dict]:
    """Uploaded pictures and videos as pictures with the second they show, None for a still."""
    result = []
    for path in _uploaded(store, attachments):
        moments = video_frames(path)
        if moments is None:
            try:
                result.append({"path": str(clean_image(store, path)), "seconds": None})
            except Problem as exc:
                raise Problem(422, tr("「{name}」不是能读取的图片或视频", name=path.name.split("_", 1)[-1]), code="MEDIA_REFERENCE") from exc
            continue
        with ThreadPoolExecutor(8) as pool:
            files = list(pool.map(lambda moment: _archive(store, moment[1], 1280), moments))
        result += [{"path": str(file), "seconds": seconds} for file, (seconds, _) in zip(files, moments)]
    if len(result) > 24:
        raise Problem(422, tr("参考画面最多 24 张，一段视频会取 {n} 张", n=VIDEO_FRAMES), code="MEDIA_REFERENCE")
    return result
