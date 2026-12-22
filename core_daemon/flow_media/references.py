"""Validate an inbound reference and stage only decoded pixels for media providers."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from ..i18n import tr
from ..image_limits import MAX_FILE_BYTES, MAX_PIXELS, MAX_SIDE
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
GENERATED = {"max_side": MAX_SIDE}


def clean_image(store, path: Path, *, max_side: int = 2048) -> Path:
    """`path` as a metadata-free PNG in the inputs archive. References sent to a provider are reduced to `max_side`;
    generated pictures pass `GENERATED`."""
    try:
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_FILE_BYTES:
            raise ValueError
        with Image.open(path, formats=["PNG", "JPEG", "WEBP", "BMP"]) as img:
            if img.width * img.height > MAX_PIXELS or getattr(img, "is_animated", False):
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


def _uploaded(store, attachments) -> list[Path]:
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
        result.append(path)
    return result


def workshop_images(store, attachments) -> list[str]:
    return [str(clean_image(store, path)) for path in _uploaded(store, attachments)]


VIDEO_FRAMES = 12
VIDEO_SECONDS = 60


def video_frames(path: Path, count: int = VIDEO_FRAMES) -> list[tuple[float, Image.Image]] | None:
    """Moments spread evenly over a video with their time in seconds, or None when the file is not a video."""
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        total, rate = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or total < 2 or not rate > 0:
            return None
        if total / rate > VIDEO_SECONDS:
            raise Problem(422, tr("参考视频最长 {n} 秒，请先剪出要参考的那一段", n=VIDEO_SECONDS), code="MEDIA_REFERENCE")
        wanted, out = sorted({round(i * (total - 1) / (count - 1)) for i in range(count)}), []
        for at in range(wanted[-1] + 1):
            # Reading on is exact, seeking lands on key frames in many formats.
            if not video.grab():
                break
            if at in wanted:
                ok, frame = video.retrieve()
                if ok:
                    out.append((round(at / rate, 2), Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        return out or None
    finally:
        video.release()


def workshop_pictures(store, attachments) -> list[dict]:
    """Uploaded pictures and videos as pictures with the second they show, None for a still."""
    result = []
    for path in _uploaded(store, attachments):
        moments = video_frames(path)
        if moments is None:
            result.append({"path": str(clean_image(store, path)), "seconds": None})
            continue
        for seconds, image in moments:
            image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            with tempfile.TemporaryDirectory(dir=store.stage) as folder:
                image.save(Path(folder) / "frame.png")
                result.append({"path": str(clean_image(store, Path(folder) / "frame.png")), "seconds": seconds})
    if len(result) > 24:
        raise Problem(422, tr("参考画面最多 24 张，一段视频会取 {n} 张", n=VIDEO_FRAMES), code="MEDIA_REFERENCE")
    return result
