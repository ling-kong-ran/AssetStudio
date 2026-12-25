"""A layer of drops in the air: a block of it that repeats is filled with density, the light of the sun is followed through it, and
the sky is looked at through it.

Inside a cloud light is scattered so often that its direction is lost. What is left of it at a depth follows the diffusion of light
in a thick layer, 1 / (1 + SPREADS * depth); only light that is hardly scattered keeps its forward peak, the bright rim.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np
from scipy import fft

from ..workflow import procs
from . import air

ACROSS, LAYERS = 768, 32  # points of the block
WIDE = 9.0  # edge of the block in sizes of a cloud
THICK = 0.045  # share lost per metre inside of a full cloud
SPREADS = 0.11
FORWARD = 0.8
LOWEST = 4.0  # degrees; light of a lower sun is followed as if it stood here, or it would pass through all clouds of the block
AT_ONCE = 16  # parts of the picture that are made one by one


def block(clouds: dict[str, Any]) -> np.ndarray:
    """Density from 0 to 1, [layer from the bottom, z, x]."""
    return _block(clouds["cover"], clouds["size"], clouds["depth"], clouds["seed"])


@functools.lru_cache(maxsize=1)
def _block(cover: float, size: float, depth: float, seed: int) -> np.ndarray:
    point = size * WIDE / ACROSS
    rng = np.random.default_rng((seed, 501))

    def filtered(shape, spots, less):
        """Noise whose largest spots have this size in metres; smaller ones are `less` times as strong for each half."""
        noise = rng.standard_normal(shape, "f4")
        procs.check_stop()
        waves = fft.rfftn(noise, workers=4)
        steps = (depth / LAYERS, point, point)[-len(shape):]
        axes = [fft.fftfreq(n, d) for n, d in zip(shape[:-1], steps[:-1])] + [fft.rfftfreq(shape[-1], steps[-1])]
        far = np.sqrt(sum(np.square(axis.astype("f4")).reshape([-1 if i == j else 1 for j in range(len(shape))]) for i, axis in enumerate(axes)))
        procs.check_stop()
        slope = np.log2(1 / less) + len(shape) / 2
        gain = np.where(far * spots < 0.5, 0, np.maximum(far * spots, 1) ** -slope).astype("f4")
        procs.check_stop()
        out = fft.irfftn(waves * gain, s=shape, workers=4)
        procs.check_stop()
        return out / out.std()

    ground = filtered((ACROSS, ACROSS), size, 0.42)
    # A closed cover is thick and thin in turn, and nowhere open.
    low = np.quantile(ground[::4, ::4], 1 - cover) - 0.4 * cover**8
    rise = np.clip((ground - low) / (1.6 + 5.5 * cover**8), -1, 1.2)
    puffs = np.abs(filtered((LAYERS, ACROSS, ACROSS), size / 5, 0.55))
    procs.check_stop()
    share = ((np.arange(LAYERS) + 0.5) / LAYERS)[:, None, None].astype("f4")
    # Flat below, heaped above: the higher, the more of the middle of a cloud is needed.
    shape = rise[None] - 0.95 * share**1.3 + 0.12 - 0.22 * (1 - puffs) * (0.5 + 0.8 * share)
    procs.check_stop()
    foot = np.clip(share * 12, 0, 1)
    return (np.clip(shape / 0.16, 0, 1) * foot).astype("f4")


def _light(block: np.ndarray, point: float, step: float, height: float, side: float) -> np.ndarray:
    """Depth of cloud between each point and the sun, in lengths over which light is lost to a third."""
    up = np.radians(max(height, LOWEST))
    shift = step / np.tan(up) / point
    # Radians `side` from +x towards +z.
    move = np.array([[1, 0, shift * np.cos(side)], [0, 1, shift * np.sin(side)]], "f4")
    out = np.zeros_like(block)
    for layer in range(LAYERS - 2, -1, -1):
        procs.check_stop()
        above = out[layer + 1] + block[layer + 1] * (THICK * step / np.sin(up))
        out[layer] = cv2.warpAffine(above, move, (ACROSS, ACROSS), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP)
    return out


def over(picture: np.ndarray, clouds: dict[str, Any], block: np.ndarray, *, haze: float, height: float, middle: float, up: np.ndarray, around: np.ndarray,
         strength: float, sky: np.ndarray, ground: np.ndarray) -> tuple[np.ndarray, float]:
    """The sky with clouds before it, and the share of the light of the sun that comes through them where people stand.

    `picture` [up, around, rgb] cd/m2. `height`, `middle`: of the sun, degrees and radians from +x towards +z. `sky`, `ground`: mean
    brightness of the sky and of the ground."""
    size, depth, base = clouds["size"], clouds["depth"], clouds["height"]
    point, step = size * WIDE / ACROSS, depth / LAYERS
    shade = _light(block, point, step, height, middle)
    start, through = _gap(block, point, step, base, height, middle, clouds["seed"])
    small = [np.stack([block, shade], -1)]
    while small[-1].shape[1] > 3:
        procs.check_stop()
        small.append(np.stack([cv2.resize(layer, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for layer in small[-1]]))

    above = np.radians(height)
    cosine = np.sin(up)[:, None] * np.sin(above) + np.cos(up)[:, None] * np.cos(above) * np.cos(around - middle)
    g = FORWARD
    peak = ((1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * cosine) ** 1.5)).astype("f4")
    sun = (air.sunlight(haze, height, base) * strength).astype("f4")
    turn = np.stack([np.cos(around), np.sin(around)]).astype("f4")
    slant = step / np.maximum(np.sin(up), 0.06).astype("f4")[:, None]

    # The farther away, the smaller the copy of the block that is looked at, so that nothing flickers from point to point.
    def reach(at):
        return -air.EARTH * np.sin(up) + np.sqrt((air.EARTH * np.sin(up)) ** 2 + 2 * air.EARTH * at + at * at)

    middle_way = reach(base + depth / 2)
    pixel = up[0] - up[1]
    covers = middle_way * pixel * np.sqrt(1 / np.maximum(np.sin(up), 0.02)) / point
    level = np.clip(np.log2(np.maximum(covers, 1e-6)), 0, len(small) - 1)

    def sampled(layer, rows):
        """Density and shade of a layer along the lines of sight of some rows."""
        far, out = reach(base + (layer + 0.5) * step)[rows] * np.cos(up[rows]), 0
        for k in range(int(level[rows].min()), int(np.ceil(level[rows].max())) + 1):
            weight = np.clip(1 - np.abs(level[rows] - k), 0, 1).astype("f4")[:, None, None]
            x, z = ((far[:, None] * turn[i] / point + start[i]) / 2**k - 0.5 for i in range(2))
            out = out + weight * cv2.remap(small[k][layer], x.astype("f4"), z.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        return out[..., 0], out[..., 1]

    def followed(rows):
        """Along these lines of sight: what is left of the light from behind, and what the cloud adds."""
        left = np.ones((len(rows), len(around)), "f4")
        lit, soft, high = (np.zeros_like(left) for _ in range(3))
        for layer in range(LAYERS):
            procs.check_stop()
            dense, dark = sampled(layer, rows)
            passes = np.exp(-THICK * dense * slant[rows])
            here = left * (1 - passes)
            soft += here * (0.8 / np.pi / (1 + SPREADS * dark))
            lit += here * np.exp(-0.6 * dark)
            high += here * ((layer + 0.5) / LAYERS)
            left *= passes
        return left, lit, soft, high

    with ThreadPoolExecutor(4) as pool:
        left, lit, soft, high = map(np.concatenate, zip(*pool.map(procs.carried(followed), np.array_split(np.arange(len(up)), AT_ONCE))))
    procs.check_stop()
    shown = 1 - left
    whole = (soft + 0.35 * lit * peak)[..., None] * sun + (high[..., None] * sky + (shown - high)[..., None] * (0.35 * sky + ground)) * 0.8
    # Air between the eye and the cloud, bright with what the sky shows there.
    clear = np.exp(-(air.below(haze, base + depth / 3)[None] * (middle_way / (base + depth / 2))[:, None]))[:, None].astype("f4")
    return picture * (1 - shown[..., None] * clear) + whole * clear, through


def _gap(block, point, step, base, height, middle, seed):
    """Where in the block the scene stands: of 64 places the one with the clearest view of the sun."""
    places = np.random.default_rng((seed, 502)).random((64, 2)) * ACROSS
    up = np.radians(max(height, LOWEST))
    at = (base + (np.arange(LAYERS) + 0.5) * step) / np.tan(up) / point
    lost = np.zeros(len(places))
    for layer in range(LAYERS):
        soft = cv2.blur(block[layer], (9, 9), borderType=cv2.BORDER_REPLICATE)
        x, z = ((places[:, i] + at[layer] * way) % ACROSS for i, way in enumerate((np.cos(middle), np.sin(middle))))
        lost += soft[z.astype(int), x.astype(int)] * THICK * step / np.sin(up)
    best = int(np.argmin(lost))
    return places[best], float(np.exp(-lost[best]))
