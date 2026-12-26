"""The place of a reference that a texture is painted after, cut out for whoever paints it.

A design names the place in the fields of `schema.REFERENCE`. Here it is held against the references a run has, and cut out of them in
their full size. What lies flat on the ground is straightened to how it looks from above, through the camera with which the reference
video is compared (`against.as_filmed`). Nothing here knows what is seen there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from ..formats import SpecError, fail
from ..i18n import tr
from ..store import Problem
from . import against, film, stage
from .schema import check_reference

SIDE = 2048  # the longest side of a straightened place, as of every reference that is sent
GRAZING = 2  # degrees: ground that is seen flatter than that reaches so far that nothing is left of it from above


@dataclass(frozen=True)
class References:
    """What the textures of a run can be painted after. `stills`: pictures by the number n of their label REFERENCE n. `films`: the videos.
    `view`: how the video was filmed, None while nobody has said."""

    stills: dict[int, str] = field(default_factory=dict)
    films: list[against.Film] = field(default_factory=list)
    view: dict[str, Any] | None = None


def problems(textures: dict[str, Any], shown: References | None) -> list[SpecError]:
    """What is wrong with the places these entries name. One that does not even fit the format is left to schema.validate."""
    wrong = []
    for name, entry in textures.items():
        where, path = entry.get("reference") if isinstance(entry, dict) else None, f"textures.{name}.reference"
        if where is None:
            continue
        try:
            check_reference(where, path)
        except SpecError:
            continue
        try:
            _check(where, path, shown or References())
        except SpecError as exc:
            wrong.append(exc)
    return wrong


def _check(where: dict[str, Any], path: str, shown: References) -> None:
    if not shown.stills and not shown.films:
        fail(path, "这里没有参考图片或参考视频，去掉 reference")
    picture = _still(where, path, shown) if where.get("picture") is not None else _moment(where, path, shown)
    tall = picture.height / picture.width
    low, high = where["up"]
    if low < -tall / 2 or high > tall / 2:
        fail(f"{path}.up", f"超出画面，需要在 {_within(-tall / 2)} 到 {_within(tall / 2)} 之间")
    if not where["flat"]:
        return
    if where.get("picture") is not None:
        fail(f"{path}.flat", "参考图片的机位没有人知道，不能拉正，写 false")
    if shown.view is None:
        fail(f"{path}.flat", "还不知道参考视频是怎么拍的，不能拉正，写 false")
    if _camera(shown.view, picture)[0][1] <= 0:
        fail(f"{path}.flat", "按 view，机位不在地面以上，看不到地面，写 false")
    horizon = _lens(tall) * math.tan(math.radians(shown.view["down"] - GRAZING))
    if horizon <= -tall / 2:
        fail(f"{path}.flat", "按 view，画面里看不到地面，写 false")
    if high > horizon:
        fail(f"{path}.up", f"按 view，这么高的地方已经不是地面，最高 {_within(horizon)}")


def _within(limit: float) -> str:
    """A limit in three digits that are never beyond it."""
    return f"{math.trunc(limit * 1000) / 1000:g}"


def _still(where, path, shown) -> Image.Image:
    if where["picture"] not in shown.stills:
        fail(f"{path}.picture", f"可用的参考图片是 {', '.join(map(str, shown.stills))}" if shown.stills else "没有参考图片，只有参考视频，写 seconds")
    return _opened(shown.stills[where["picture"]])


def _moment(where, path, shown) -> Image.Image:
    """Any of the moments: they all have the shape of the video."""
    if not shown.films:
        fail(f"{path}.seconds", f"没有参考视频，写 picture，可用的参考图片是 {', '.join(map(str, shown.stills))}")
    if len(shown.films) > 1:
        fail(f"{path}.seconds", f"参考视频有 {len(shown.films)} 段，秒数说不清是哪一段，去掉 reference")
    moments = shown.films[0].moments
    last = max(seconds for seconds, _ in moments)
    if where["seconds"] > last:
        fail(f"{path}.seconds", f"需要在 0 到 {last:g} 之间")
    return against.wanted(_opened(moments[0][1]), shown.view)


def _opened(path: str) -> Image.Image:
    with Image.open(path) as picture:
        return picture.convert("RGB")


def cut(where: dict[str, Any], shown: References) -> Image.Image:
    """The place of a checked entry."""
    if where.get("picture") is not None:
        picture = _opened(shown.stills[where["picture"]])
    else:
        picture = film.at(shown.films[0].path, where["seconds"], shown.view["part"] if shown.view else (0, 0, 1, 1))
        if picture is None:
            raise Problem(422, tr("参考视频在第 {seconds} 秒没有画面", seconds=f"{where['seconds']:g}"), code="MEDIA_REFERENCE")
    return _from_above(picture, where, shown.view) if where["flat"] else _upright(picture, where)


def _upright(picture: Image.Image, where) -> Image.Image:
    wide, high = picture.size
    left, right = (wide * (0.5 + at) for at in where["across"])
    bottom, top = (high / 2 - wide * at for at in where["up"])
    return picture.crop((max(0, math.floor(left)), max(0, math.floor(top)), min(wide, math.ceil(right)), min(high, math.ceil(bottom))))


def _lens(tall: float) -> float:
    """How far in front of the eye the picture stands, in widths of it."""
    return tall / 2 / math.tan(math.radians(stage.FOV / 2))


def _camera(view, picture: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Where the eye is, and as rows what lies to the right of it, up in the picture and ahead."""
    _, placed = against.as_filmed(view, picture, 1)
    eye = np.array(placed["eye"])
    ahead = np.array(placed["target"]) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.array([1.0, 0.0, 0.0])  # it never leans
    return eye, np.stack([right, np.cross(right, ahead), ahead])


def _from_above(picture: Image.Image, where, view) -> Image.Image:
    """The smallest upright rectangle of the ground that holds the place, the far side on top. Black is what the picture does not show."""
    import cv2

    eye, axes = _camera(view, picture)
    lens = _lens(picture.height / picture.width)

    def ground(across, up):
        ray = np.array([across, up, lens]) @ axes
        return (eye - ray * eye[1] / ray[1])[[0, 2]]

    def seen(x, z):
        right, up, ahead = axes @ (np.array([x, 0, z]) - eye)
        return (0.5 + lens * right / ahead) * picture.width, picture.height / 2 - lens * up / ahead * picture.width

    corners = np.array([ground(across, up) for across in where["across"] for up in where["up"]])
    (left, far), (right, near) = corners.min(0), corners.max(0)
    # As fine as the picture shows the near side, which is where it shows most.
    begin, end = (seen(x, near)[0] for x in (left, right))
    fine = (end - begin) / (right - left)
    if (most := SIDE / max(right - left, near - far)) < fine:
        picture = picture.resize([max(1, round(side * most / fine)) for side in picture.size], Image.Resampling.LANCZOS)
        fine = most
    size = max(1, round((right - left) * fine)), max(1, round((near - far) * fine))
    there = np.float32([seen(x, z) for x, z in ((left, far), (right, far), (right, near), (left, near))])
    here = np.float32([(0, 0), (size[0], 0), size, (0, size[1])])
    # Pixels are counted from their middle, places from the edge.
    turn = cv2.getPerspectiveTransform(here - 0.5, there - 0.5)
    return Image.fromarray(cv2.warpPerspective(np.asarray(picture), turn, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
