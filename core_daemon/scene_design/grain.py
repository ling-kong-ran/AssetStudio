"""Computed surfaces: colour, slope, roughness and occlusion that all come from one field of heights.

Everything is made of `cells.noise` by steps that stay within the reach of a cell's border, so the texture never shows where one
cell ends. Lengths inside this module are in points of the texture.
"""

from __future__ import annotations

import functools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import fft

from ..workflow import procs
from . import cells
from .color import written

SIDE = 2048  # points along the texture
CELL = SIDE // cells.ACROSS
LARGEST = CELL // 8  # the largest spot that fits into the border of a cell
SMALLEST_BODY = 6
CELL_METRES = (0.5, 2.0)
_workers = ThreadPoolExecutor(3, thread_name_prefix="set-bodies")
EDGE = 0.3  # over which what fills the low places runs out, in spreads of the height


@dataclass
class Surface:
    """[row, column] over SIDE points. `slope`: rise per metre to the right and downwards in the picture."""

    color: np.ndarray  # rgb, share of light sent back
    slope: np.ndarray
    rough: np.ndarray
    open: np.ndarray  # share of the sky that reaches the point


def cell_of(material: dict[str, Any]) -> float:
    """Edge of a cell of a material, the largest there is for one without grain."""
    return cell_metres(material["grain"]) if material.get("grain") else CELL_METRES[1]


def cell_metres(grain: dict[str, Any]) -> float:
    """Edge of a cell: large enough for the largest spots, small enough to be sharp under the feet. What is longer than an eighth of
    the largest cell shows only as tone over larger stretches. Pieces laid in rows fill it."""
    if grain.get("pieces"):
        return _counts(grain["pieces"])[0]
    return float(np.clip(8 * grain["scale"] * (grain.get("stretch") or 1.0), *CELL_METRES))


# ---------------------------------------------------------------------------------------------- steps that go round the texture
def _round(field: np.ndarray, reach: int, step) -> np.ndarray:
    procs.check_stop()
    return step(cv2.copyMakeBorder(field, reach, reach, reach, reach, cv2.BORDER_WRAP))[reach:-reach, reach:-reach]


def blur(field: np.ndarray, sigma: float) -> np.ndarray:
    """Large blurs are done on a smaller copy."""
    less = max(1, int(sigma / 4))
    less = 2 ** int(np.log2(less))
    small = cv2.resize(field, None, fx=1 / less, fy=1 / less, interpolation=cv2.INTER_AREA) if less > 1 else field
    reach = int(np.ceil(3 * sigma / less)) + 2
    done = _round(small, reach, lambda f: cv2.GaussianBlur(f, (0, 0), sigma / less))
    return grown(done, less) if less > 1 else done


def grown(field: np.ndarray, times: int) -> np.ndarray:
    return _round_cut(cv2.resize(cv2.copyMakeBorder(field, 2, 2, 2, 2, cv2.BORDER_WRAP), None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC), 2 * times)


def _round_cut(field, reach):
    return field[reach:-reach, reach:-reach]


def moved(field: np.ndarray, right: np.ndarray, down: np.ndarray, how: int) -> np.ndarray:
    """The field looked up somewhere else, by distances smaller than an eighth of a cell."""
    reach = CELL // 8
    rows, columns = np.indices(field.shape, "f4")
    wide = cv2.copyMakeBorder(field, reach, reach, reach, reach, cv2.BORDER_WRAP)
    return cv2.remap(wide, columns + reach + right, rows + reach + down, how, borderMode=cv2.BORDER_REPLICATE)


def clouds(seed: int, layer: int, sizes: list[float], shares: list[float], stretch: float = 1.0) -> np.ndarray:
    """Spots of these sizes that run into one another, with spread 1 when the shares have the length 1."""
    waves = fft.rfft2(cells.noise(seed, layer, CELL), workers=4)
    down, along = fft.fftfreq(SIDE).astype("f4")[:, None] ** 2, (fft.rfftfreq(SIDE).astype("f4") * stretch)[None] ** 2
    square = down + along
    passes = np.zeros_like(square)
    for size, share in zip(sizes, shares):
        procs.check_stop()
        sigma = size / 4
        fall = np.exp(-2 * (np.pi * sigma) ** 2 * square)
        twice = fall * fall
        band = fall - twice * twice  # less a blur of twice the width
        power = 2 * (band**2).mean()
        passes += band * (share / np.sqrt(power / 2))
    return fft.irfft2(waves * passes, s=(SIDE, SIDE), workers=4)


def octaves(largest: float, less: float, smallest: float = 2.5) -> tuple[list[float], list[float]]:
    """Sizes from the largest spot down to a grain of the texture, each half of the one before and `less` times as strong."""
    sizes = [largest / 2**k for k in range(int(np.log2(max(largest / smallest, 1))) + 1)]
    shares = less ** np.arange(len(sizes))
    return sizes, (shares / np.sqrt((shares**2).sum())).tolist()


# ---------------------------------------------------------------------------------------------- separate bodies side by side
def bodies(seed: int, layer: int, size: float, present: float) -> tuple[np.ndarray, np.ndarray]:
    """Round-edged bodies that press against each other: height as share of their size, and a number from 0 to 1 for each body.
    `present`: the share of them that is there at all."""
    count = max(2 * round(CELL / size / 2), 4)  # along a cell
    pitch = CELL / count
    draw = [cells.noise(seed, layer + i, count, uniform=True) for i in range(5)]
    across = count * cells.ACROSS
    rows, columns = np.indices((across, across))
    reach = int(2.5 * pitch) + 2
    # Every second row stands between those of the one before, as closely packed things do.
    y, x = (((lines + 0.5 + 0.8 * (d - 0.5)) * pitch).astype(int) for lines, d in ((rows, draw[0]), (columns + rows % 2 / 2 - 0.25, draw[1])))
    seeds = np.full((SIDE, SIDE), 255, "u1")
    seeds[y % SIDE, x % SIDE] = 0
    owner = np.zeros((SIDE, SIDE), "i4")
    owner[y % SIDE, x % SIDE] = np.arange(across**2).reshape(across, across)
    wide = cv2.copyMakeBorder(seeds, reach, reach, reach, reach, cv2.BORDER_WRAP)
    _, label = cv2.distanceTransformWithLabels(wide, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    names = np.zeros(label.max() + 1, "i4")
    points = wide == 0
    names[label[points]] = cv2.copyMakeBorder(owner, reach, reach, reach, reach, cv2.BORDER_WRAP)[points]
    whose = names[label]
    border = np.zeros(whose.shape, bool)
    border[:, 1:] |= whose[:, 1:] != whose[:, :-1]
    border[1:] |= whose[1:] != whose[:-1]
    inside = cv2.distanceTransform((~border).astype("u1"), cv2.DIST_L2, 5)
    # Corners as round as the edges: only what a ball that rolls inside of the body can reach.
    ball = 0.3 * pitch
    apart = cv2.distanceTransform((inside < ball).astype("u1"), cv2.DIST_L2, 5)
    inside, apart, whose = (field[reach:-reach, reach:-reach] for field in (inside, apart, whose))
    tall, there, own = (d.ravel()[whose] for d in draw[2:])
    rise = np.clip(1.08 - apart / ball, 0, 1)
    dome = 0.75 + 0.25 * np.clip(inside / (0.5 * pitch), 0, 1)
    height = np.sqrt(1 - (1 - rise) ** 2) * dome * (0.5 + 0.5 * tall) * (there < present) * 0.5
    bent = [clouds_small(seed, layer + 5 + i, 0.6 * pitch) * 0.06 * pitch for i in range(2)]
    return moved(height, *bent, cv2.INTER_LINEAR), moved(own, *bent, cv2.INTER_NEAREST)


def clouds_small(seed: int, layer: int, size: float) -> np.ndarray:
    """One size of spots with spread 1, made on the smallest grid that holds them."""
    less = 2 ** int(np.log2(max(1, min(size / 4, CELL // 16))))
    field = cells.noise(seed, layer, CELL // less)
    sigma = max(size / 4 / less, 0.5)
    field = _round(field, int(3 * sigma) + 2, lambda f: cv2.GaussianBlur(f, (0, 0), sigma))
    field /= field.std()
    return grown(field, less) if less > 1 else field


# ---------------------------------------------------------------------------------------------- pieces laid in rows
@functools.lru_cache(maxsize=32)
def _fitting(wide: float, high: float, shift: float) -> tuple[float, int, int]:
    def off(across, rows):
        """How much the pieces have to be stretched, how far the shift of the rows is from closing, and how coarse it gets."""
        whole = rows * shift % 1
        return abs(math.log(across * wide / (rows * high))) + 2 * min(whole, 1 - whole) + 0.05 * max(across * wide, rows * high)

    fits = [(a, r) for a in range(1, 41) for r in range(1, 41) if max(a * wide, r * high) <= CELL_METRES[1] * 1.01 and (a * wide >= CELL_METRES[0] or r * high >= CELL_METRES[0])]
    across, rows = min(fits or [(1, 1)], key=lambda n: off(*n))
    return float(np.clip(math.sqrt(across * wide * rows * high), CELL_METRES[0] / 2, CELL_METRES[1])), across, rows


def _counts(pieces: dict[str, Any]) -> tuple[float, int, int]:
    """Edge of a cell, and how many pieces lie in it across and in rows. They are stretched a little to fill it."""
    return _fitting(*pieces["size"], pieces["shift"])


def _laid(pieces: dict[str, Any], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Height in points, a number from 0 to 1 for each piece, and which points belong to one and not to a joint."""
    cell, across, rows = _counts(pieces)
    point, uneven = cell / CELL, pieces["uneven"]
    wide, high = CELL / across, CELL / rows
    gap = max(pieces["gap"] / point, 1.5)
    y, x = np.indices((SIDE, SIDE), "f4")
    worn = uneven * min(0.25 * gap + 0.012 * min(wide, high), CELL / 40)
    if worn:
        x, y = (at + worn * clouds_small(seed, 50 + i, max(0.35 * min(wide, high), 8)).astype("f4") for i, at in enumerate((x, y)))
    row = np.floor(y / high)
    aside = (row % rows * pieces["shift"] % 1) * wide
    column = np.floor((x + aside) / wide)
    left, top = column * wide - aside, row * high
    # A piece that lies across the border of two cells takes its numbers from the border, where both have the same.
    border = np.ceil(left / CELL) * CELL
    middle = np.where((border > left) & (border < left + wide), border, left + wide / 2)
    at = (top + high / 2).astype(int) % SIDE, middle.astype(int) % SIDE
    own, up, lean, tip = (cells.noise(seed, 60 + i, CELL // 8, uniform=True)[at[0] // 8, at[1] // 8] for i in range(4))
    along, down = (x - left) / wide, (y - top) / high
    inside = np.minimum(np.minimum(along, 1 - along) * wide, np.minimum(down, 1 - down) * high) - gap / 2
    edge = max(0.6 * gap, 2.0) * (1 + uneven)
    whole = np.clip(inside / edge + 0.5, 0, 1)
    whole = whole * whole * (3 - 2 * whole)
    lies = 0.05 * uneven * min(wide, high) * ((up - 0.5) + (lean - 0.5) * (along - 0.5) + (tip - 0.5) * (down - 0.5))
    return whole * (min(gap, 0.12 * min(wide, high) + 2) + lies), own, whole


# ---------------------------------------------------------------------------------------------- the surface
def mean_of(material: dict[str, Any]) -> np.ndarray:
    """rgb: share of light that a material with grain sends back on the whole. Its grain makes places lighter and darker, never all of it."""
    color, fill = written(material["color"]), material["grain"].get("fill")
    return color + (written(fill["color"]) - color) * fill["share"] if fill else color


def surface(material: dict[str, Any]) -> tuple[Surface, float]:
    """What a material with grain looks like, and the edge of one of its cells in metres."""
    grain = material["grain"]
    cell = cell_metres(grain)
    point = cell / CELL  # metres
    seed, lumps, fine, stretch = grain["seed"], grain["lumps"], grain["fine"], grain.get("stretch") or 1.0
    size = max(min(grain["scale"] / point, LARGEST / stretch), 2.5)
    flow = clouds(seed, 0, *octaves(size, 0.2 + 0.35 * fine), stretch)
    tone = clouds(seed, 1, *octaves(size, 0.4 + 0.4 * fine), stretch)
    height, own = 0.13 * size * flow, tone
    if lumps:
        pile, told = _pile(seed, size, fine, flow, tone)
        height = height * (1 - lumps) + pile * lumps
        own = own * (1 - lumps) + told * lumps
    height *= grain["bump"]
    if pieces := grain.get("pieces"):
        laid, number, whole = _laid(pieces, seed)
        height = height * (0.3 + 0.7 * whole) + laid
        own = own * 0.7 + 3 * pieces["uneven"] * (number - 0.5) * whole
    color = written(material["color"]).astype("f4")
    warm = clouds_small(seed, 3, min(2 * size, LARGEST))
    sky = _open(height)
    contrast = grain["contrast"]
    change = 0.6 * contrast * own
    tint = np.exp(np.stack([change + 0.05 * contrast * warm, change, change - 0.10 * contrast * warm], -1))
    shade = tint * (1 - 0.5 * contrast * (1 - sky))[..., None]
    rough = np.clip(material["rough"] * (1 + 0.25 * contrast * tone), 0.02, 1)
    if fill := grain.get("fill"):
        height, shade, rough, sky = _filled(fill, seed, size, height, shade, color, rough)
    else:
        shade = _of_mean(shade, color, 1.0)
    slope = np.stack([(np.roll(height, -1, axis) - np.roll(height, 1, axis)) / 2 for axis in (1, 0)], -1)
    return Surface(np.clip(shade, 0, 1), slope, rough.astype("f4"), sky), cell


def _pile(seed, size, fine, flow, tone):
    """Bodies of one size, or with `fine` smaller and smaller ones between them, on a bed of what is too small to be told apart."""
    height, own = 0.04 * size * flow, tone * 0.5
    sizes, _ = octaves(size, 1, SMALLEST_BODY)
    kept = sizes[: 1 + round(fine * (len(sizes) - 1))]
    # The smallest ones close the ground.
    made = _workers.map(procs.carried(lambda k: bodies(seed, 10 * (k + 1), kept[k], 1.0 if k == len(kept) - 1 else 1 - 0.65 * fine)),
                        reversed(range(len(kept))))
    for one, (rise, number) in zip(reversed(kept), made):
        rise = rise * one * (1 + 0.12 * flow)
        over = rise > height
        height = np.where(over, rise, height)
        own = np.where(over, 2.2 * (number - 0.5) + 0.35 * tone, own)
    return height, own


def _of_mean(shade, color, where):
    """The shade with this mean colour over the places it counts for, and nothing elsewhere."""
    shade = shade * where
    return shade * (color * np.mean(where) / np.maximum(shade.mean((0, 1)), 1e-9)).astype("f4")


def _filled(fill, seed, size, height, shade, color, rough):
    """What lies in the low places, like something that has settled there. Together it covers its share."""
    spread = height.std() or 1.0
    where = height / spread + 0.6 * clouds_small(seed, 4, LARGEST)
    some = where[::8, ::8].ravel()
    # Its edge is EDGE wide; the share counts half covered places as half.
    edge = -EDGE * np.sin(np.arcsin(1 - 2 * (np.arange(len(some)) * 0.6180339887 % 1)) / 3)
    level = np.quantile(some + edge, fill["share"])
    under = np.clip((level - where) / EDGE + 0.5, 0, 1)
    under = under * under * (3 - 2 * under)
    own = clouds(seed, 5, *octaves(max(size / 4, 2.5), 0.5))
    top = blur(np.where(where < level, height + (level - where) * spread, height), 4) + 0.05 * size * fill["bump"] * own
    height = height + (top - height) * under
    fine = np.exp((0.05 + 0.2 * fill["bump"]) * own + 0.1 * clouds_small(seed, 6, LARGEST))[..., None]
    covers = under[..., None]
    shade = _of_mean(shade, color, 1 - covers) + _of_mean(fine, written(fill["color"]), covers)
    return height, shade, rough * (1 - under) + fill["rough"] * under, _open(height)


def _open(height):
    """How much of the sky reaches each point, from how far it lies below what is around it."""
    def left(field, sigmas, points):
        out = np.ones_like(field)
        for sigma in sigmas:
            out *= 1 - 0.45 * np.clip((blur(field, sigma / points) - field) * (1.25 / sigma), 0, 1)
        return out

    wide = left(cv2.resize(height, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (6.0, 18.0, 30.0), 2)
    return np.clip(left(height, (2.0,), 1) * grown(wide, 2), 0, 1)
