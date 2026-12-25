"""How high the ground is anywhere: hills from uneven fields, and the gullies that run down their slopes.

It is worked out once on a grid that is fine around the middle and coarse far away, and read from there.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, spline_filter

from ..workflow import procs

POINTS = 1024  # along the grid
BEND = 2.6  # how much finer the grid is in the middle: its points lie cosh(BEND) times closer there than at the edge
HILLS, GULLIES = 6, 6  # sizes of each, every one about half as large as the one before
STEEP = 0.55  # rise per metre from which on water cuts with all its strength
DEEP = 0.12  # depth of a gully, as share of the distance to the next
LIES = 0.45, 0.95  # rise per metre at which what lies on the ground begins to slide off, and at which none is left
BACK = 0.04  # width of the back of a ridge, for each metre of distance
SHOWS = 3, 8  # points of the grid along a spot from which on it begins to show, and shows as it is
ENDS = 0.7, 0.98  # shares of the way from the middle to the edge between which the hills run out
GENTLE = 48  # points of the grid that shows only the large shapes
AROUND, WAYS = (0.01, 0.025, 0.06, 0.14, 0.33, 0.8), 8  # distances in sizes of a hill, and directions, in which each point looks for what rises
_workers = ThreadPoolExecutor(4, thread_name_prefix="set-relief")


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------------------------------------- uneven fields without an end
@functools.lru_cache(maxsize=64)
def _drawn(seed: int, what: int) -> np.ndarray:
    return np.random.default_rng((seed, what)).random((256, 256), "f4")


def waves(at: np.ndarray, size: float, seed: int) -> np.ndarray:
    """Hills and hollows between about -1 and 1, `size` from one to the next, at points [n, 2]; turned another way for each seed."""
    return rolling(at[:, 0], at[:, 1], size, seed)[0]


def rolling(x, z, size, seed):
    """The field and its rise per metre along x and z."""
    angle, less = seed * 2.399963 + 0.5, 1.6 / size
    cos, sin = float(np.cos(angle) * less), float(np.sin(angle) * less)
    a, b = x * cos + z * sin + 0.37, z * cos - x * sin + 0.37
    ka, kb = np.floor(a), np.floor(b)
    a, b, ka, kb = a - ka, b - kb, ka.astype("i4"), kb.astype("i4")
    turn = _drawn(seed, 77) * (2 * np.pi)
    way = np.cos(turn), np.sin(turn)
    ease_a, ease_b = (t**3 * (t * (t * 6 - 15) + 10) for t in (a, b))
    rise_a, rise_b = (30 * t * t * (t * (t - 2) + 1) for t in (a, b))
    out = along = across = 0
    for da, db in ((0, 0), (1, 0), (0, 1), (1, 1)):
        where = (ka + da) & 255, (kb + db) & 255
        ga, gb = way[0][where], way[1][where]
        dot = ga * (a - da) + gb * (b - db)
        wa, wb = ease_a if da else 1 - ease_a, ease_b if db else 1 - ease_b
        out = out + wa * wb * dot
        along = along + wa * wb * ga + (rise_a if da else -rise_a) * wb * dot
        across = across + wa * wb * gb + (rise_b if db else -rise_b) * wa * dot
    return out * 1.5, (along * cos - across * sin) * 1.5, (along * sin + across * cos) * 1.5


def _furrows(x, z, rise_x, rise_z, size, seed):
    """Furrows about `size` apart that run down the slope: -1 at the bottom to 1 between them, and their rise per metre."""
    steep = np.maximum(np.hypot(rise_x, rise_z), 1e-9)
    side_x, side_z = -rise_z / steep, rise_x / steep
    a, b = x / size, z / size
    ka, kb = np.floor(a), np.floor(b)
    a, b, ka, kb = a - ka, b - kb, ka.astype("i4"), kb.astype("i4")
    first, second = _drawn(seed, 78), _drawn(seed, 79)
    total = even = odd = 0
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            where = (ka + da) & 255, (kb + db) & 255
            to_a, to_b = a - da - first[where], b - db - second[where]
            weight = np.maximum(1 - (to_a * to_a + to_b * to_b) / 2.25, 0) ** 3
            phase = 2 * np.pi * (to_a * side_x + to_b * side_z)
            total = total + weight
            even = even + weight * np.cos(phase)
            odd = odd + weight * np.sin(phase)
    total = np.maximum(total, 1e-6)
    turn = -2 * np.pi / size * odd / total
    return even / total, turn * side_x, turn * side_z


def _hill(x, z, size, seed, ridge):
    """One size of hills, with the narrow backs of ridges as far as asked for. A back is round close by, and wide enough to be seen
    from the middle: the faces of a mesh make teeth of a narrower one."""
    one, dx, dz = rolling(x, z, size, seed)
    away = np.sqrt(one * one + 0.004 + (BACK / size) ** 2 * (x * x + z * z))
    slope = 1 - ridge - 2 * ridge * one / away
    return one * (1 - ridge) + (1 - 2 * away) * ridge, slope * dx, slope * dz


# ---------------------------------------------------------------------------------------------- the grid
class Grid:
    """A square around the middle, [row along z, column along x], whose points lie closer together in the middle."""

    def __init__(self, half: float):
        self.half = half

    def lines(self, points: int) -> np.ndarray:
        """Metres from the middle of each point along the grid."""
        share = (np.arange(points) + 0.5) / points * 2 - 1
        return (self.half * np.sinh(BEND * share) / np.sinh(BEND)).astype("f4")

    def share(self, metres: np.ndarray) -> np.ndarray:
        """Where on the grid a place is, 0 at one edge and 1 at the other."""
        return np.arcsinh(metres / self.half * np.sinh(BEND)) / BEND / 2 + 0.5

    def over(self, size: float, work, points: int, *given: np.ndarray) -> list[np.ndarray] | None:
        """The fields that `work(x, z, *given)` makes of spots of this size, weaker where the grid is too coarse to show them; None when it
        is so everywhere. They are made on the coarsest grid that does."""
        few = next((n for n in (points // 4, points // 2) if size > 9 * float(np.diff(self.lines(n))[0])), points)
        line = self.lines(few)
        shows = ease((size / np.gradient(line) - SHOWS[0]) / (SHOWS[1] - SHOWS[0])).astype("f4")
        seen = np.flatnonzero(shows)
        if not len(seen):
            return None
        part = slice(seen[0], seen[-1] + 1)
        line, shows = line[part], shows[part]
        given = [(g if few == points else cv2.resize(g, (few, few), interpolation=cv2.INTER_AREA))[part, part] for g in given]

        def rows(r):
            x, z = np.broadcast_to(line, (len(r), len(line))), np.broadcast_to(line[r, None], (len(r), len(line)))
            return [field * np.minimum(shows[r, None], shows) for field in work(x, z, *(g[r] for g in given))]

        made = []
        for pieces in zip(*_workers.map(procs.carried(rows), np.array_split(np.arange(len(line)), 8))):
            whole = np.zeros((few, few), "f4")
            whole[part, part] = np.concatenate(pieces)
            made.append(whole if few == points else finer(whole, points))
        return made

    def reach(self, size: float) -> float:
        """Metres from the middle to where spots of this size are lost between the points of the grid."""
        line = self.lines(POINTS)
        return float(np.abs(line[size / np.gradient(line) >= sum(SHOWS) / 2]).max(initial=0))

    def read(self, field: np.ndarray, at: np.ndarray) -> np.ndarray:
        """A field of the grid at points [n, 2]."""
        where = self.share(at[:, ::-1].T) * len(field) - 0.5
        return map_coordinates(field, where, order=1, mode="nearest")


@functools.lru_cache(maxsize=8)
def _between(few: int, many: int) -> np.ndarray:
    """What each of `many` points takes from each of `few` along the same edge, by a smooth curve through them."""
    where = np.clip((np.arange(many) + 0.5) * few / many - 0.5, 0, few - 1)
    return CubicSpline(np.arange(few), np.eye(few))(where).astype("f4")


def finer(field: np.ndarray, points: int) -> np.ndarray:
    """A field [n, n] with `points` along its edge."""
    across = _between(len(field), points)
    return across @ field @ across.T


class Relief(Grid):
    """Height of the ground in metres. Level in the middle, as high as asked for in between, level again at the edge. `relief` is None
    where no hill has room between the two, or all are too small for ground of this size."""

    def __init__(self, relief: dict[str, Any] | None, half: float):
        super().__init__(half)
        self.relief = relief if relief and relief["height"] and relief["flat"] < min(ENDS[0] * half, self.reach(relief["scale"])) else None
        if self.relief:
            self.high = self._made()
            self.curve = spline_filter(self.high, order=3, mode="nearest", output="f4")
            self.open, self.hollow, self.holds = self._places()

    def _made(self) -> np.ndarray:
        relief, sharp = self.relief, self.relief["sharp"]
        size, share = relief["scale"], 1.0
        wide = min(size, self.half)
        high = np.zeros((3, POINTS, POINTS), "f4")  # height, and its rise along x and z
        for k in range(HILLS):
            procs.check_stop()
            made = self.over(size, functools.partial(_hill, size=size, seed=relief["seed"] + k, ridge=sharp * (1 if k < 2 else 0.35)), POINTS)
            if made is None:
                break
            for field, more in zip(high, made):
                field += share * more
            size, share = size / 2.03, share * 0.42 * (1 - 0.55 * sharp)
        base = np.clip(0.5 + 0.42 * high[0], 0, None)
        high[1:] *= 1.4 * 0.42 * base**0.4
        high[0] = base**1.4

        line = self.lines(POINTS)
        far = np.hypot(line[:, None], line)
        level = ease((far - relief["flat"]) / (0.75 * wide)) * (1 - ease((far / self.half - ENDS[0]) / (ENDS[1] - ENDS[0])))
        high[1:] = high[1:] * level + high[0] * np.stack([np.gradient(level, line, axis=1), np.gradient(level, line, axis=0)])
        high[0] *= level
        high *= relief["height"] / max(float(high[0].max()), 1e-9)

        size = wide / 3.5
        for k in range(GULLIES if sharp else 0):
            procs.check_stop()
            steep = np.hypot(high[1], high[2])
            made = self.over(size, functools.partial(_furrows, size=size, seed=relief["seed"] + 100 + k), POINTS, high[1], high[2])
            if made is None:
                break
            high += DEEP * sharp * size * ease(steep / STEEP) * np.minimum(steep, 1.2) * np.stack([made[0] - 0.5, *made[1:]])
            size /= 2
        return high[0] * (relief["height"] / max(float(high[0].max()), 1e-9))

    def _places(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For points of a coarser grid: the share of the sky they see, -1 on a back to 1 in a hollow, and how much of what lies on
        the ground stays there."""
        points = POINTS // 2
        line, high = self.lines(points), cv2.resize(self.high, (points, points), interpolation=cv2.INTER_AREA)

        def look(turn):
            top, around = np.zeros_like(high), 0
            for far in AROUND:
                procs.check_stop()
                far *= self.relief["scale"]
                column, row = ((self.share(line + far * way) * points - 0.5).astype("f4") for way in (np.cos(turn), np.sin(turn)))
                there = cv2.remap(high, np.tile(column, (points, 1)), np.repeat(row[:, None], points, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                top = np.maximum(top, (there - high) / far)
                around = around + np.clip((there - high) / (0.25 * far), -1, 1) / len(AROUND)
            return top * top / (1 + top * top), around

        hidden, around = (np.mean(part, 0) for part in zip(*_workers.map(procs.carried(look), np.arange(WAYS) * 2 * np.pi / WAYS)))
        steep = np.hypot(np.gradient(high, line, axis=1), np.gradient(high, line, axis=0))
        return tuple(field.astype("f4") for field in (1 - hidden, around, 1 - ease((steep - LIES[0]) / (LIES[1] - LIES[0]))))

    def large(self, points: int) -> np.ndarray:
        """Rise per metre along x and z of the large shapes alone, [row, column, 2] on a grid. The faces of a mesh can follow it anywhere."""
        line, high = self.lines(points), finer(cv2.resize(self.high, (GENTLE, GENTLE), interpolation=cv2.INTER_AREA), points)
        return np.dstack([np.gradient(high, line, axis=1), np.gradient(high, line, axis=0)]).astype("f4")

    def height(self, at: np.ndarray) -> np.ndarray:
        """At points [n, 2]."""
        if not self.relief:
            return np.zeros(len(at))
        high = map_coordinates(self.curve, self.share(at[:, ::-1].T) * POINTS - 0.5, order=3, mode="nearest", prefilter=False).astype(float)
        return np.where(np.hypot(*at.T) > self.relief["flat"], high, 0)  # the curve swings a little beside the first hill

    def slopes(self, at: np.ndarray, step: np.ndarray | float) -> np.ndarray:
        """Rise per metre along x and z, over a distance of `step`."""
        if not self.relief:
            return np.zeros((len(at), 2))
        step = np.broadcast_to(step, len(at))
        sides = [self.height(at + sign * step[:, None] * np.array(way)) for way in ((1, 0), (0, 1)) for sign in (1, -1)]
        return np.stack([sides[0] - sides[1], sides[2] - sides[3]], -1) / (2 * step[:, None])

