"""What is seen behind everything, as an all-round picture in cd/m2, and the sun that belongs to it.

Row 0 looks straight up. The middle column looks along +x, a quarter of the width to its right along +z. The lower half belongs to the
sky that is written or shown; that of the open air has none before `below` puts the ground of the set there.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..workflow import procs
from . import air, clouds, pictures
from .color import LUMINANCE, written

WIDTH, HEIGHT = 2048, 1024
HALF = HEIGHT // 2
SUN_WIDTH = 2 * air.SUN_RADIUS
# A brightest spot of a picture is its sun when it is this narrow and gives this share of all the light on a surface that faces it.
SPOT, SHARE = 5.0, 0.15
WEAKEST = 0.01  # share of the light of the sky below which a sun casts no shadow that could be seen


@dataclass
class Sky:
    """`picture` [rows, columns, rgb]. `sun`: `light` rgb lux on a surface that faces it, `height`, `side`, `width` of its disc in degrees.
    `lost`: rgb share of light the air takes per metre, where the lower half is still missing. `notes`: names in `sets.NOTES`."""

    picture: np.ndarray
    sun: dict[str, Any] | None = None
    lost: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)


UP = np.pi / 2 - (np.arange(HEIGHT) + 0.5) * np.pi / HEIGHT  # height over the horizon of the middle of each row, radians
ROUND = ((np.arange(WIDTH) + 0.5) / WIDTH - 0.5) * 2 * np.pi  # angle from +x towards +z of the middle of each column


def direction(height: float, side: float) -> np.ndarray:
    """Degrees over the horizon and around the scene, 0 in front (+z), 90 at its left (+x)."""
    height, side = np.radians(height), np.radians(side)
    return np.array([np.sin(side) * np.cos(height), np.sin(height), np.cos(side) * np.cos(height)])


def light_on_ground(picture: np.ndarray) -> np.ndarray:
    """rgb lux on a level surface under the upper half."""
    return (np.sin(UP) * np.cos(UP))[:HALF] @ picture[:HALF].mean(1) * (np.pi / HEIGHT) * 2 * np.pi


def mean_light(picture: np.ndarray) -> np.ndarray:
    """Mean brightness of all directions, in a picture of any size."""
    share = np.sin((np.arange(len(picture)) + 0.5) * np.pi / len(picture))
    return share @ picture.mean(1) / share.sum()


def horizon(picture: np.ndarray) -> np.ndarray:
    """The colour just over the horizon in every direction, [column, rgb]."""
    band = picture[HALF - 12:HALF].mean(0, keepdims=True)
    return cv2.blur(np.concatenate([band[:, -64:], band, band[:, :64]], 1), (33, 1))[0, 64:-64]


# ---------------------------------------------------------------------------------------------- the three kinds of sky
def colors(sky: dict[str, Any], ground: np.ndarray, store: Any) -> Sky:
    top, level, below = (written(sky[k]) * sky["strength"] for k in ("top", "horizon", "ground"))
    up = np.sin(UP)[:, None]
    rises = level + (top - level) * (1 - np.exp(-3 * up)) / (1 - np.exp(-3))
    falls = level + (below - level) * (1 - np.exp(-np.clip(up / 0.06, -50, 0) ** 2))
    return Sky(np.repeat(np.where(up > 0, rises, falls)[:, None], WIDTH, 1).astype("f4"))


def open_air(sky: dict[str, Any], ground: np.ndarray, store: Any) -> Sky:
    height, side, haze, layer = sky["sun"]["height"], sky["sun"]["side"], sky["haze"], sky.get("clouds")
    ground = (ground + ground @ LUMINANCE) / 2  # air and clouds get light from many kilometres of land, which is not all of one colour
    sent_back = tuple(ground.round(2).tolist())
    picture = np.zeros((HEIGHT, WIDTH, 3), "f4")
    with ThreadPoolExecutor(1) as pool:
        block = pool.submit(procs.carried(clouds.block), layer) if layer else None
        picture[:HALF] = air.picture(haze, height, sent_back, UP[:HALF], ROUND - np.radians(90 - side)) * sky["strength"]
    light = air.sunlight(haze, height) * sky["strength"]
    if layer:
        above = light_on_ground(picture) / np.pi
        below = ground * (above + light * max(np.sin(np.radians(height)), 0) / np.pi)
        picture[:HALF], through = clouds.over(picture[:HALF], layer, block.result(), haze=haze, height=height, middle=np.radians(90 - side), up=UP[:HALF],
                                              around=ROUND, strength=sky["strength"], sky=above, ground=below)
        light = light * through
    sun = dict(light=light, height=max(height, 0.05), side=side, width=SUN_WIDTH) if light @ LUMINANCE > WEAKEST * (light_on_ground(picture) @ LUMINANCE) else None
    return Sky(picture, sun, air.fading(haze))


def shown(sky: dict[str, Any], ground: np.ndarray, store: Any) -> Sky:
    """A picture of the library. Its middle comes to stand at `turn`, counted like the side of the sun."""
    source = pictures.linear(store, sky["asset"]) * sky["strength"]
    much = source.shape[1] > WIDTH
    picture = cv2.resize(source.astype("f4"), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA if much else cv2.INTER_CUBIC)
    picture = np.maximum(np.roll(picture, round((90 - sky["turn"]) / 360 * WIDTH), 1), 0)
    sun = _sun_of(picture)
    return Sky(picture, sun, notes=[] if sun else ["no-sun"])


def _sun_of(picture: np.ndarray) -> dict[str, Any] | None:
    """Takes the sun out of a picture: the lamp that stands for it, while the picture keeps what is around it."""
    bright = picture @ LUMINANCE.astype("f4")
    row, column = np.unravel_index(np.argmax(cv2.blur(bright[:HALF], (5, 5), borderType=cv2.BORDER_REPLICATE)), (HALF, WIDTH))
    ways = np.stack([np.cos(UP)[:, None] * np.cos(ROUND), np.repeat(np.sin(UP)[:, None], WIDTH, 1), np.cos(UP)[:, None] * np.sin(ROUND)], -1)
    away = np.degrees(np.arccos(np.clip(ways @ ways[row, column], -1, 1)))
    around = np.median(picture[(away > SPOT) & (away < 2 * SPOT)], 0)
    spot = (away <= SPOT) & (bright > 4 * (around @ LUMINANCE))
    pixel = (np.cos(UP) * (np.pi / HEIGHT) * (2 * np.pi / WIDTH))[:, None] * np.ones(WIDTH)
    light = ((picture[spot] - around) * pixel[spot][:, None]).sum(0)
    facing = (bright * np.maximum(ways @ ways[row, column], 0) * pixel).sum()
    if light @ LUMINANCE <= SHARE * facing:  # also in a black picture
        return None
    middle = (ways[spot] * (bright[spot] * pixel[spot])[:, None]).sum(0)
    middle /= np.linalg.norm(middle)
    core = pixel[spot & (bright > bright[spot].max() / 2)].sum()
    picture[spot] = around
    return dict(light=np.maximum(light, 0), height=float(np.degrees(np.arcsin(middle[1]))), side=float(np.degrees(np.arctan2(middle[0], middle[2]))),
                width=max(float(np.degrees(2 * np.sqrt(core / np.pi))), SUN_WIDTH))


KINDS = {"air": open_air, "colors": colors, "picture": shown}


def make(sky: dict[str, Any], ground: np.ndarray, store: Any) -> Sky:
    """`ground`: the share of light the ground sends back, rgb."""
    return KINDS[sky["type"]](sky, ground, store)


# ---------------------------------------------------------------------------------------------- haze in front of it
def through_haze(picture: np.ndarray, color: np.ndarray | None, density: float, falloff: float) -> np.ndarray:
    """The picture behind haze that fills all the air. `color` cd/m2, or None for that of the horizon in each direction."""
    color = horizon(picture)[None] if color is None else color
    thin = max(falloff, 1 / air.MOLECULES)  # no haze reaches higher than the air
    up = np.sin(UP)
    amount = np.where(up > 0, np.exp(-thin * air.EYE), 1 - np.exp(-thin * air.EYE)) / (thin * np.abs(up))
    left = np.exp(-density * amount)[:, None, None]
    return (picture * left + color * (1 - left)).astype("f4")
