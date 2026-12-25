"""The ground going on for ever, as somebody sees it who stands on it: what the lower half of the sky picture shows, so that the ground of
a set can dissolve into it. It is shaded like the ground itself as the picture of a scene and game engines draw it: matt light, the glare
of the sun (GGX), and for that of the sky one look into the blurred sky. Summed up exactly it would shine more at a flat angle, and the
rim of the ground would be seen."""

from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np

from . import air, sky

SMOOTHEST = 0.25  # a sun mirrored as a dot would spoil the light that a view takes from the picture
DOWNS, VIEWS = 32, (128, 64)  # heights the sky is mirrored for, and the size of the picture it is taken from
# How far the sky is blurred, in radians, for each roughness: as three.js has it (PMREMGenerator, cube_uv_reflection_fragment).
BLUR = (0.21, 0.305, 0.4, 0.533, 0.667, 0.8, 1), (0.0625, 0.125, 0.215, 0.35, 0.446, 0.526, 0.582)


def _bend(rough: float, height: np.ndarray) -> np.ndarray:
    return np.sqrt(rough**4 + (1 - rough**4) * height**2)


def _shine(shine: np.ndarray, towards: np.ndarray) -> np.ndarray:
    """Share of light mirrored by a facet that is seen at this cosine; `shine` is that seen from above."""
    return shine + (1 - shine) * ((1 - np.clip(towards, 0, 1)) ** 5)[..., None]


def _shares(towards: np.ndarray, rough: float) -> tuple[np.ndarray, np.ndarray]:
    """How much of the blurred sky is mirrored, seen at this cosine: the factor of what is mirrored from above, and what is added to it."""
    r = rough * np.array([-1, -0.0275, -0.572, 0.022]) + [1, 0.0425, 1.04, -0.04]
    flat = np.minimum(r[0] ** 2, np.exp2(-9.28 * towards)) * r[0] + r[1]
    return -1.04 * flat + r[2], 1.04 * flat + r[3]


def _sun(view: np.ndarray, light: np.ndarray, rough: float, shine: np.ndarray) -> np.ndarray:
    """rgb of light sent towards `view` for each lux on a level surface."""
    half = view + light
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    seen, lit, square = view[..., 1], light[1], rough**4
    peak = square / (np.pi * (half[..., 1] ** 2 * (square - 1) + 1) ** 2)
    return (peak * 0.5 / (lit * _bend(rough, seen) + seen * _bend(rough, lit)))[..., None] * _shine(shine, half @ light)


def _sky(picture: np.ndarray, downs: np.ndarray, rough: float) -> np.ndarray:
    """What of the all-round `picture` a level surface mirrors for eyes that look down by `downs`, [down, around, rgb]: the picture blurred,
    looked up nearer to the zenith the rougher the surface is."""
    small = cv2.resize(picture, VIEWS, interpolation=cv2.INTER_AREA).astype("f4")
    bent = rough**2
    leads = np.arctan2((1 - bent) * np.sin(downs) + bent, (1 - bent) * np.cos(downs))[:, None, None]
    up, turns = np.pi / 2 - (np.arange(VIEWS[1])[:, None] + 0.5) * np.pi / VIEWS[1], np.arange(VIEWS[0]) / VIEWS[0] * 2 * np.pi
    apart = np.arccos(np.clip(np.sin(leads) * np.sin(up) + np.cos(leads) * np.cos(up) * np.cos(turns), -1, 1))
    lobe = np.exp(-((apart / np.interp(rough, *BLUR)) ** 2) / 2) * np.cos(up)
    lobe /= lobe.sum((1, 2), keepdims=True)
    # The lobe is the same all round, so it is laid over the picture at every turn at once.
    return np.fft.irfft(np.einsum("drk,rkc->dkc", np.fft.rfft(lobe, axis=2), np.fft.rfft(small, axis=1)), n=VIEWS[0], axis=1)


def ground(picture: np.ndarray, suns: Iterable[dict[str, Any]], *, color: np.ndarray, rough: float, metal: float, lost: np.ndarray) -> np.ndarray:
    """cd/m2 of the lower half. `picture`: that of the sky, `suns`: rows of the list of lights, `color`: share of light the ground sends
    back, `lost`: rgb share of light the air takes per metre."""
    up, rough = sky.UP[sky.HALF:], max(rough, SMOOTHEST)
    shine = (0.04 * (1 - metal) + color * metal).astype("f4")
    open_, falls = sky.light_on_ground(picture), []
    for sun in suns:
        way = np.subtract(sun["at"], sun["to"])
        way = (way / np.linalg.norm(way)).astype("f4")
        if way[1] > 0:
            falls.append((way, np.array(sun["color"]) * sun["strength"] * way[1]))
    matt = (color * (1 - metal) * (open_ + sum(light for _, light in falls)) / np.pi).astype("f4")

    downs = np.linspace(0, 1, DOWNS) ** 2 * np.pi / 2
    # The shares of the mirrored sky (Karis' fit), and of light that is mirrored more than once (Fdez-Aguera).
    straight, extra = _shares(np.sin(downs)[:, None], rough)
    once = shine * straight + extra
    mean = shine + (1 - shine) / 21
    lost_once = 1 - straight - extra
    again = once * mean / (1 - lost_once * mean) * lost_once
    whole = np.concatenate([picture[:sky.HALF], np.broadcast_to(matt, picture[:sky.HALF].shape)])
    mirrored = _sky(whole, downs, rough) * once[:, None] + ((again - (once + again).max(-1, keepdims=True) * color * (1 - metal)) * open_ / np.pi)[:, None]
    wide = cv2.copyMakeBorder(mirrored.astype("f4"), 0, 0, 4, 4, cv2.BORDER_WRAP)
    column, row = np.meshgrid((np.arange(sky.WIDTH) + 0.5) / sky.WIDTH * VIEWS[0] + 3.5, np.sqrt(-up / (np.pi / 2)) * (DOWNS - 1))
    out = cv2.remap(wide, column.astype("f4"), row.astype("f4"), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    level, around = np.meshgrid(up, sky.ROUND, indexing="ij")
    view = -np.stack([np.cos(level) * np.cos(around), np.sin(level), np.cos(level) * np.sin(around)], -1).astype("f4")
    for way, light in falls:
        out += (_sun(view, way, rough, shine) * light).astype("f4")
    out = np.maximum(out + matt, 0)
    left = np.exp(-lost * (air.EYE / np.sin(-up))[:, None])[:, None]
    return (out * left + sky.horizon(picture) * (1 - left)).astype("f4")
