"""Validate an inbound reference and stage only decoded pixels for media providers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import os
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageOps

from .i18n import tr
from .image_limits import MAX_TEXTURE_SIDE
from .storage import need_room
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


def open_picture(source, formats: list[str]) -> Image.Image:
    """A picture from outside, not decoded yet. Its header may promise more pixels than would fit into memory: Pillow opens
    none above the number that image_limits sets."""
    try:
        return Image.open(source, formats=formats)
    except Image.DecompressionBombError as exc:
        raise too_many_pixels() from exc


def too_many_pixels() -> Problem:
    return Problem(413, tr("这张图片的像素太多，最多能打开 {side}×{side}（{n} 百万像素）的图片，请先缩小", side=MAX_TEXTURE_SIDE,
                           n=MAX_TEXTURE_SIDE ** 2 // 1_000_000), code="PICTURE_TOO_LARGE")


# A generated picture keeps the size the provider drew it at (Flow and agents decide their own upper limit), as far as a
# texture can hold it.
GENERATED = {"max_side": MAX_TEXTURE_SIDE}


def clean_image(store, path: Path, *, max_side: int = 2048) -> Path:
    """`path` as a metadata-free PNG in the inputs archive. References sent to a provider are reduced to `max_side`;
    generated pictures pass `GENERATED`. A disk that is full or cannot be written raises its own error: nothing is wrong
    with the picture then."""
    return _archive(store, _opened(path), max_side)


def cleaned(path: Path, *, max_side: int = 2048) -> bytes:
    """The same without keeping it."""
    return _png(_opened(path), max_side)


def sent_picture(image_base64: str) -> Image.Image:
    """A picture the front sends inside a request, as base64 or a data URL."""
    raw = image_base64.split(",", 1)[1] if image_base64.strip().startswith("data:") else image_base64
    try:
        data = base64.b64decode(raw, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise Problem(422, tr("参考图不是有效的 base64 图片")) from exc
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:
        raise Problem(422, tr("无法读取参考图（支持 PNG / JPG / WebP）")) from exc
    if min(im.size) < 128:
        raise Problem(422, tr("参考图太小：至少需要 128 像素"))
    return im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")


def _opened(path: Path) -> Image.Image:
    try:
        with open_picture(path, ["PNG", "JPEG", "WEBP", "BMP"]) as img:
            if getattr(img, "is_animated", False):
                raise ValueError
            return ImageOps.exif_transpose(img).convert("RGBA")
    except (OSError, ValueError) as exc:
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


def uploaded(store, attachments) -> list[Path]:
    """The files that a request names, all of them uploaded before."""
    if not attachments:
        return []
    if not isinstance(attachments, list):
        raise Problem(422, tr("找不到上传的参考图"), code="MEDIA_REFERENCE")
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


VIDEO_FRAMES = 16
# Of several videos every one is shown with fewer moments, down to these: a model takes its time for every picture.
VIDEO_FRAMES_LEAST = 4


def telling_moments(changes: Sequence[float], count: int) -> list[int]:
    """Frames that tell what happens: half of the way through a video is its time, the other half how much the picture
    changes, so a flash of a few frames is not lost between two evenly spaced moments. `changes` holds how much every
    frame differs from the one before it."""
    import numpy as np

    frames, before = len(changes), np.asarray(changes, float)
    if count >= frames:
        return list(range(frames))
    around = (before + np.r_[before[1:], before[-1:]]) / 2  # a change lies between two frames, and both show it
    time = np.full(frames, 1 / frames)
    share = time + (around / around.sum() if around.any() else time)
    way = np.cumsum(share) - share / 2
    chosen = {int(np.abs(way - at).argmin()) for at in np.linspace(way[0], way[-1], count)}
    while len(chosen) < count:  # a cut takes several steps at once
        order = sorted(chosen)
        a, b = max(zip(order, order[1:]), key=lambda pair: pair[1] - pair[0])
        chosen.add((a + b) // 2)
    return sorted(chosen)


def is_video(path: Path) -> bool:
    import cv2

    # Where OpenCV has no decoder for a picture, as on Windows, it opens "p1.png" as a film of all the pictures numbered like it.
    try:
        with Image.open(path) as picture:
            if not getattr(picture, "is_animated", False):
                return False
    except Image.DecompressionBombError:
        return False
    except (OSError, ValueError):
        pass
    video = cv2.VideoCapture(str(path))
    try:
        return video.isOpened() and int(video.get(cv2.CAP_PROP_FRAME_COUNT)) >= 2 and video.get(cv2.CAP_PROP_FPS) > 0
    finally:
        video.release()


def video_frames(path: Path, count: int = VIDEO_FRAMES) -> list[tuple[float, Image.Image]] | None:
    """The telling moments of a video with their time in seconds, or None when the file is not a video."""
    import cv2
    import numpy as np

    if not is_video(path):
        return None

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
    rate = video.get(cv2.CAP_PROP_FPS)
    video.release()
    changes, before = [], None
    for frame in read():
        small = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
        changes.append(0.0 if before is None else float(np.abs(small - before).mean()))
        before = small
    if len(changes) < 2:
        return None
    wanted = set(telling_moments(changes, count))
    return [(round(at / rate, 2), Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            for at, frame in enumerate(read()) if at in wanted]


def _kept_film(store, path: Path) -> Path:
    """An uploaded video in the inputs archive, as it is."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    folder = store.root / "workflow_inputs" / "films"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (digest.hexdigest() + path.suffix.lower())
    if not target.is_file():
        need_room(folder, path.stat().st_size)
        staging = folder / f"{target.name}.{uuid.uuid4().hex}"
        try:
            shutil.copyfile(path, staging)
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
    return target


def seen(store, path: Path) -> list[dict]:
    """What there is to see of a file of any kind, in the rows of `workshop_pictures`; nothing when it is no picture and no video."""
    if is_video(path):
        return _moments(store, path, VIDEO_FRAMES)
    try:
        return [{"path": str(clean_image(store, path)), "seconds": None}]
    except Problem as exc:
        if exc.code == "PICTURE_TOO_LARGE":
            raise
        return []


def _moments(store, path: Path, count: int) -> list[dict]:
    moments = video_frames(path, count) or []
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(lambda moment: _archive(store, moment[1], 1280), moments))
    return [{"path": str(file), "seconds": seconds} for file, (seconds, _) in zip(files, moments)]


def workshop_pictures(store, attachments, *, keep_videos: bool = False) -> list[dict]:
    """Uploaded pictures and videos as pictures with the second they show, None for a still. A moment of a video also has the
    number of its video, and with `keep_videos` the file `film`, which is kept with the inputs."""
    return pictures_of(store, uploaded(store, attachments), keep_videos=keep_videos)


def pictures_of(store, paths: Sequence[Path], *, keep_videos: bool = False) -> list[dict]:
    """The same of files that the caller has checked."""
    films = {path for path in paths if is_video(path)}
    count = max(VIDEO_FRAMES_LEAST, VIDEO_FRAMES // max(1, len(films)))
    result: list[dict] = []
    videos = 0
    for path in paths:
        moments = _moments(store, path, count) if path in films else []
        if not moments:
            try:
                result.append({"path": str(clean_image(store, path)), "seconds": None})
            except Problem as exc:
                if exc.code == "PICTURE_TOO_LARGE":
                    raise
                raise Problem(422, tr("「{name}」不是能读取的图片或视频", name=path.name.split("_", 1)[-1]), code="MEDIA_REFERENCE") from exc
            continue
        videos += 1
        film = {"film": str(_kept_film(store, path))} if keep_videos else {}
        result += [{**moment, "video": videos, **film} for moment in moments]
    return result
