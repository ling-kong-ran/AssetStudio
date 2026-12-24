"""The ground going on for ever, as somebody sees it who stands on it: what the lower half of the sky picture shows, so that the ground of
a set can dissolve into it. It is shaded like the ground itself: matt light, and the glare of the sun and of the sky (GGX)."""

from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np

from . import air, sky

SMOOTHEST = 0.25  # a sun mirrored as a dot would spoil the light that a view takes from the picture
VIEWS, TIMES = (32, 64), 256  # directions, [down, around], the sky is mirrored for, and rays for each


def _bend(rough: float, height: np.ndarray) -> np.ndarray:
    return np.sqrt(rough**4 + (1 - rough**4) * height**2)


def _shine(shine: np.ndarray, towards: np.ndarray) -> np.ndarray:
    """Share of light mirrored by a facet that is seen at this cosine; `shine` is that seen from above."""
    return shine + (1 - shine) * ((1 - np.clip(towards, 0, 1)) ** 5)[..., None]


def _sun(view: np.ndarray, light: np.ndarray, rough: float, shine: np.ndarray) -> np.ndarray:
    """rgb of light sent towards `view` for each lux on a level surface."""
    half = view + light
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    seen, lit, square = view[..., 1], light[1], rough**4
    peak = square / (np.pi * (half[..., 1] ** 2 * (square - 1) + 1) ** 2)
    return (peak * 0.5 / (lit * _bend(rough, seen) + seen * _bend(rough, lit)))[..., None] * _shine(shine, half @ light)


def _sky(picture: np.ndarray, downs: np.ndarray, rough: float, shine: np.ndarray) -> np.ndarray:
    """rgb of the sky mirrored, for eyes that look down by `downs`, [down, around, rgb]. The rays meet the facets that can be seen
    (Heitz 2018), the same ones all around."""
    source = cv2.copyMakeBorder(cv2.resize(picture[:sky.HALF], (256, 64), interpolation=cv2.INTER_AREA).astype("f4"), 0, 0, 1, 1, cv2.BORDER_WRAP)
    square, seen = rough**2, np.maximum(np.sin(downs), 1e-3)[:, None]
    k = np.arange(TIMES)
    out, turn = np.sqrt((k + 0.5) / TIMES), 2 * np.pi * (k * 0.6180339887498949 % 1)
    # The eye is on the side of +x, y is up.
    x, y = np.sqrt(1 - seen**2) * square, seen
    long = np.hypot(x, y)
    x, y = x / long, y / long
    across, along = out * np.cos(turn), out * np.sin(turn)
    lean = (1 + y) / 2
    along = (1 - lean) * np.sqrt(1 - across**2) + lean * along
    rest = np.sqrt(np.maximum(1 - across**2 - along**2, 0))
    facet = np.stack([square * (rest * x - along * y), np.maximum(rest * y + along * x, 1e-6), square * np.broadcast_to(across, rest.shape)], -1)
    facet /= np.linalg.norm(facet, axis=-1, keepdims=True)
    eye = np.stack([np.sqrt(1 - seen**2), seen, np.zeros_like(seen)], -1)
    towards = (eye * facet).sum(-1)
    light = 2 * towards[..., None] * facet - eye
    lit = np.maximum(light[..., 1], 0)
    passes = lit * (seen + _bend(rough, seen)) / np.maximum(seen * _bend(rough, lit) + lit * _bend(rough, seen), 1e-9)
    share = (passes[..., None] * _shine(shine, towards)).astype("f4") / TIMES
    turns = ((np.arange(VIEWS[1]) + 0.5) / VIEWS[1] - 0.5) * 2 * np.pi
    column = ((turns[:, None, None] + np.arctan2(light[..., 2], -light[..., 0])) / (2 * np.pi) + 0.5) % 1 * 256 + 0.5
    row = np.broadcast_to((1 - np.arcsin(np.clip(lit, 0, 1)) / (np.pi / 2)) * 64 - 0.5, column.shape)
    met = cv2.remap(source, column.reshape(-1, TIMES).astype("f4"), row.reshape(-1, TIMES).astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.einsum("adkc,dkc->dac", met.reshape(*column.shape, 3), share)


def ground(picture: np.ndarray, suns: Iterable[dict[str, Any]], *, color: np.ndarray, rough: float, metal: float, lost: np.ndarray) -> np.ndarray:
    """cd/m2 of the lower half. `picture`: that of the sky, `suns`: rows of the list of lights, `color`: share of light the ground sends
    back, `lost`: rgb share of light the air takes per metre."""
    up, rough = sky.UP[sky.HALF:], max(rough, SMOOTHEST)
    shine = (0.04 * (1 - metal) + color * metal).astype("f4")
    lit = sky.light_on_ground(picture)

    mirrored = _sky(picture, np.linspace(0, 1, VIEWS[0]) ** 2 * np.pi / 2, rough, shine)
    wide = cv2.copyMakeBorder(mirrored.astype("f4"), 0, 0, 4, 4, cv2.BORDER_WRAP)
    column, row = np.meshgrid((np.arange(sky.WIDTH) + 0.5) / sky.WIDTH * VIEWS[1] + 3.5, np.sqrt(-up / (np.pi / 2)) * (VIEWS[0] - 1))
    out = np.maximum(cv2.remap(wide, column.astype("f4"), row.astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0)

    level, around = np.meshgrid(up, sky.ROUND, indexing="ij")
    view = -np.stack([np.cos(level) * np.cos(around), np.sin(level), np.cos(level) * np.sin(around)], -1).astype("f4")
    for sun in suns:
        way = np.subtract(sun["at"], sun["to"])
        way = (way / np.linalg.norm(way)).astype("f4")
        if way[1] > 0:
            falls = np.array(sun["color"]) * sun["strength"] * way[1]
            lit = lit + falls
            out += (_sun(view, way, rough, shine) * falls).astype("f4")
    out += (color * (1 - metal) * lit / np.pi).astype("f4")
    left = np.exp(-lost * (air.EYE / np.sin(-up))[:, None])[:, None]
    return (out * left + sky.horizon(picture) * (1 - left)).astype("f4")
