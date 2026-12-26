"""A reference video at the rate an effect plays, and the stretches of it in which most happens. Nothing here knows what a
video shows: it only sees how much one picture differs from the one before."""

from __future__ import annotations

from typing import Iterator

import numpy as np
from PIL import Image

from ..i18n import tr
from ..store import Problem
from .schema import FPS

SMALL = 64  # pixels across, for telling how much a picture changes
SAME = 2.0  # of 255: pictures that differ by less look alike
CLOSE = 32  # pictures of the busiest stretches
BETWEEN = 16  # pictures of everything else in which something changes
RUN = 4  # of them one after another at least, so that a movement can be followed


def frames(path) -> Iterator[tuple[float, np.ndarray]]:
    """Every picture of a video as (seconds, RGB), no more than FPS in a second. It is read from the front: seeking lands on key frames in
    many formats."""
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        rate = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or rate <= 0:
            raise Problem(422, tr("无法打开或解码视频文件：{video_path}", video_path=str(path)), code="MEDIA_REFERENCE")
        at, due = 0, 0.0
        while video.grab():
            if at / rate >= due - 1e-6:
                ok, picture = video.retrieve()
                if not ok:
                    return
                yield at / rate, cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
                due += max(1 / FPS, 1 / rate)
            at += 1
    finally:
        video.release()


def small(picture: np.ndarray) -> np.ndarray:
    import cv2

    high, wide = picture.shape[:2]
    scale = SMALL / max(high, wide)
    return cv2.resize(picture, (max(1, round(wide * scale)), max(1, round(high * scale))), interpolation=cv2.INTER_AREA)


def _change(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How much every pixel differs between two pictures, from 0 to 255."""
    return np.abs(a.astype(np.int16) - b).max(-1).astype(np.float32)


def _far(a: np.ndarray, b: np.ndarray) -> float:
    """How far two small pictures are apart, from 0 to 255. What changes a place a lot counts for more than a little everywhere."""
    return float(np.sqrt((_change(a, b) ** 2).mean()))


def told_apart(pictures: list[np.ndarray]) -> list[int]:
    """The small pictures without those that look like the last one that is kept."""
    kept = [0]
    for at in range(1, len(pictures)):
        if _far(pictures[at], pictures[kept[-1]]) > SAME:
            kept.append(at)
    return kept


def busiest(pictures: list[np.ndarray], room: int = CLOSE) -> list[int]:
    """At most `room` of the small pictures: the stretches in which they change fastest, each without a gap. What changes all the time in
    the same way counts for little beside what happens once."""
    order = told_apart(pictures)
    if len(order) <= room:
        return order if len(order) > 1 else []
    steps = np.stack([_change(pictures[a], pictures[b]) / (b - a) for a, b in zip(order, order[1:])])
    usual = np.median(steps, 0)
    speed = np.concatenate([[0.0], np.sqrt((np.maximum(steps - usual, 0) ** 2).mean((1, 2))) + 0.1 * np.sqrt((steps ** 2).mean((1, 2)))])
    chosen: set[int] = set()
    while True:
        # A stretch may begin inside another one: only what it adds counts, by the picture.
        more = [[at for at in range(first, first + RUN) if at not in chosen] for first in range(len(order) - RUN + 1)]
        best = max((new for new in more if new and len(new) <= room - len(chosen)), key=lambda new: (float(speed[new].mean()), -new[0]), default=None)
        if best is None:
            break
        chosen |= set(best)
    return [order[at] for at in sorted(chosen)]


def cut(picture: np.ndarray, part) -> np.ndarray:
    """`part` of a picture: [left, top, right, bottom] as shares of it."""
    high, wide = picture.shape[:2]
    left, top, right, bottom = part
    return picture[round(top * high) : round(bottom * high), round(left * wide) : round(right * wide)]


def _evenly(rows: list[int], count: int) -> list[int]:
    return rows if len(rows) <= count else [rows[round(i * (len(rows) - 1) / max(1, count - 1))] for i in range(count)]


def closely(times: list[float], pictures: list[np.ndarray], *, asked=(), room: int = CLOSE) -> list[int]:
    """Which of the small pictures of a film are shown because they lie close together: the stretches `asked` for, [from, to] in seconds,
    and with the room that is left those that change fastest."""
    chosen: set[int] = set()
    for begin, end in asked:
        inside = [at for at, seconds in enumerate(times) if begin - 1e-6 <= seconds <= end + 1e-6]
        if inside:
            apart = told_apart(pictures[inside[0] : inside[-1] + 1])
            chosen |= {inside[0] + at for at in _evenly(apart, max(1, room // len(asked)))}
    if len(chosen) < room:
        chosen |= set(busiest(pictures, room - len(chosen)))
    return sorted(chosen)


def between(pictures: list[np.ndarray], shown: list[int], room: int = BETWEEN) -> list[int]:
    """At most `room` of the small pictures beside those that are `shown`, so that nothing that happens in a film is left out: as much
    changes from each to the next."""
    order = [at for at in told_apart(pictures) if at not in shown]
    if len(order) <= room:
        return order
    way = np.cumsum([0.0, *(_far(pictures[a], pictures[b]) for a, b in zip(order, order[1:]))])
    return sorted({order[int(np.argmin(np.abs(way - part)))] for part in np.linspace(0, way[-1], room)})


def picked(path, wanted, part=(0, 0, 1, 1)) -> dict[int, Image.Image]:
    """`part` of the pictures of a film with these numbers."""
    wanted = set(wanted)
    return {at: Image.fromarray(cut(picture, part)) for at, (_, picture) in enumerate(frames(path)) if at in wanted}


def at(path, seconds: float, part=(0, 0, 1, 1)) -> Image.Image | None:
    """`part` of the picture of a film that is nearest to a second, None when it has ended by then."""
    best = None
    for when, picture in frames(path):
        if best is None or abs(when - seconds) < abs(best[0] - seconds):
            best = when, picture
        if when > seconds:
            break
    return Image.fromarray(cut(best[1], part)) if best and best[0] > seconds - 2 / FPS else None


def close(path, *, part=(0, 0, 1, 1), asked=(), room: int = CLOSE, rest: int = 0) -> list[tuple[float, Image.Image]]:
    """The moments of a film that `closely` shows, as (seconds, picture), and as many as `rest` of what is `between` them."""
    times, pictures = [], []
    for seconds, picture in frames(path):
        times.append(seconds)
        pictures.append(small(cut(picture, part)))
    shown = closely(times, pictures, asked=asked, room=room)
    if rest:
        shown += between(pictures, shown, rest)
    return [(round(times[at], 2), picture) for at, picture in picked(path, shown, part).items()]
