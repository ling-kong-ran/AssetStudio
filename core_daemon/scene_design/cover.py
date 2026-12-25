"""What the ground looks like over longer stretches than its pictures show: lighter and darker, bare where it is steep, dim in hollows.

The ground around the middle takes it as colours of its vertices. The ground far away has a picture made for the place where it lies,
which shows every slope of it.
"""

from __future__ import annotations

import functools

import cv2
import numpy as np
from scipy.special import ndtr

from ..workflow import procs
from . import skins
from .relief import POINTS, Relief, finer, rolling, waves

FAR = 130.0  # metres from the middle to where the picture of the far ground begins
PICTURE = 2 * POINTS  # points along it
STRETCHES = [5 * 2.3**k for k in range(5)]  # in cells
PLACES = ("open", "hollow", "holds")
PATCHES = [1.6 * 2.2**k for k in range(5)]  # in cells: what gathers in the far ground, seen as separate places
SPREAD = 0.324  # of `rolling`, one size of it
SOFT = 0.4  # how far the edges of patches run out


def _tone(fields) -> np.ndarray:
    return np.clip(sum(fields) / 1.4, -1.5, 1.5)


def _level(fields) -> np.ndarray:
    """Any value from 0 to 1 as often as any other."""
    return ndtr(sum(fields) / (SPREAD * len(PATCHES) ** 0.5))


def _patches(wanted, level):
    """Separate places that are covered, together `wanted` of the ground."""
    return np.clip((wanted * (1 + SOFT) - level) / SOFT, 0, 1)


def _at(points, sizes, cell, seed):
    return (waves(points, size * cell, seed + k) for k, size in enumerate(sizes))


def tone(points: np.ndarray, cell: float, skin: skins.Skin, places: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """rgb [n, 3]: what the pictures of the skin are multiplied by at points [n, 2]. `places`: what is known of them from the relief."""
    places = places or {}
    light = _tone(_at(points, STRETCHES, cell, skin.seed + 40)) if skin.change else np.zeros(len(points))
    covered = None
    if skin.share:
        wanted = skin.covered(_tone(_at(points, STRETCHES, cell, skin.seed + 60)), places.get("hollow", 0.0), places.get("holds", 1.0))
        covered = _patches(wanted, _level(_at(points, PATCHES, cell, skin.seed + 80)))
    return skin.dimmed(skin.looks(light, covered, places.get("open", 1.0)))


class Cover:
    def __init__(self, skin: skins.Skin, land: Relief, cell: float):
        self.skin, self.land, self.cell = skin, land, cell

    @property
    def uneven(self) -> bool:
        return bool(self.skin.change or self.skin.share or self.land.relief)

    def at(self, points: np.ndarray) -> np.ndarray:
        return tone(points, self.cell, self.skin, {k: self.land.read(getattr(self.land, k), points) for k in PLACES} if self.land.relief else None)

    def large_slopes(self, points: np.ndarray) -> np.ndarray:
        """Rise per metre along x and z at points [n, 2], as the picture of the far ground takes it for that of the mesh."""
        if not self.land.relief:
            return np.zeros((len(points), 2))
        return np.stack([self.land.read(self._large[..., i], points) for i in (0, 1)], -1)

    @functools.cached_property
    def _large(self) -> np.ndarray:
        return self.land.large(POINTS)

    def shows_far(self, radius: float) -> bool:
        """Whether the far ground gets a picture of its own. One of the library is laid over all of it, and a plain floor needs none."""
        return radius > FAR and not self.skin.material.get("maps") and bool(self.skin.levels or self.land.relief)

    def picture(self) -> skins.Level:
        """Colour, slopes and roughness of the ground from above, on the grid of its relief."""
        skin, land, rng = self.skin, self.land, np.random.default_rng((self.skin.seed, 91))
        few, line = POINTS // 2, land.lines(PICTURE)

        def uneven(sizes, seed, points):
            made = [land.over(size * self.cell, functools.partial(_height, size=size * self.cell, seed=seed + k), points) for k, size in enumerate(sizes)]
            return [m[0] for m in made if m] or [np.zeros((points, points), "f4")]

        def large(field):
            return cv2.resize(field, (PICTURE, PICTURE), interpolation=cv2.INTER_LINEAR)

        light = large(_tone(uneven(STRETCHES, skin.seed + 40, few))) if skin.change else np.zeros((PICTURE, PICTURE), "f4")
        procs.check_stop()
        places = {k: large(getattr(land, k)) for k in PLACES} if land.relief else {}
        grain = rng.standard_normal((PICTURE, PICTURE), "f4")
        procs.check_stop()
        covered = None
        if skin.share:
            wanted = skin.covered(large(_tone(uneven(STRETCHES, skin.seed + 60, few))), places.get("hollow", 0.0), places.get("holds", 1.0))
            covered = _patches(wanted, large(_level(uneven(PATCHES, skin.seed + 80, POINTS)).astype("f4")) + 0.06 * grain)
        procs.check_stop()
        color = skin.looks(light + grain if skin.change else light, covered, places.get("open", 1.0))
        procs.check_stop()
        slope = np.zeros((PICTURE, PICTURE, 2), "f4")
        if land.relief:
            high = finer(land.high, PICTURE)
            slope = np.dstack([np.gradient(high, line, axis=1), np.gradient(high, line, axis=0)]).astype("f4")
        procs.check_stop()
        slope += min(0.12, 0.25 * skin.uneven**0.5) * rng.standard_normal(slope.shape, "f4")
        rough = cv2.resize(skin.roughness(covered), (POINTS, POINTS), interpolation=cv2.INTER_AREA)
        procs.check_stop()
        # What is never seen of it takes no room in the file.
        far = np.hypot(line[:, None], line)
        unseen = (far < 0.95 * FAR) | (far > 1.02 * land.half)
        color[unseen], slope[unseen] = skin.mean, 0
        return skins.pictures_of(color, slope, np.full_like(rough, skin.open), rough, land.large(PICTURE) if land.relief else None)


def _height(x, z, *, size, seed):
    return [rolling(x, z, size, seed)[0]]
