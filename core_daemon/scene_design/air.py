"""The light of the sun in the air around the earth: what the sky looks like and what reaches the ground, from one calculation.

Scattering at molecules (Rayleigh) and at haze (Mie), absorption by ozone and by the haze, and light the ground sends back.
Light that is scattered once is followed exactly through a round atmosphere; what is scattered more often is taken to come from
all sides alike (Hillaire, A Scalable and Production Ready Sky and Atmosphere Rendering Technique, 2020). All of it is done for
single wavelengths and becomes a colour only at the end.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, spline_filter

from ..workflow import procs
from .color import LUMINANCE, XYZ_TO_RGB, observer

EARTH, TOP = 6.36e6, 6.46e6  # metres from the middle of the earth
EYE = 1.6  # metres over the ground
SUN_RADIUS = 0.2666  # degrees
# Every 10 nm from 360 nm: sunlight outside of the air, W/m2/nm (ASTM G173), and how much of it a molecule of ozone takes, 1e-25 m2.
SUNLIGHT = np.array([
    1.11776, 1.14259, 1.01249, 1.14716, 1.72765, 1.73054, 1.6887, 1.61253, 1.91198, 2.03474, 2.02042, 2.02212, 1.93377, 1.95809, 1.91686, 1.8298,
    1.8685, 1.8931, 1.85149, 1.8504, 1.8341, 1.8345, 1.8147, 1.78158, 1.7533, 1.6965, 1.68194, 1.64654, 1.6048, 1.52143, 1.55622, 1.5113, 1.474,
    1.4482, 1.41018, 1.36775, 1.34188, 1.31429, 1.28303, 1.26758, 1.2367, 1.2082, 1.18737])
OZONE = np.array([
    .0118, .002182, .002818, .006636, .01527, .02763, .0552, .08451, .1582, .2316, .3669, .4924, .7752, .9016, 1.48, 1.602, 2.139, 2.755, 3.091, 3.5,
    4.266, 4.672, 4.398, 4.701, 5.019, 4.305, 3.74, 3.215, 2.662, 2.238, 1.852, 1.473, 1.209, .9423, .7455, .6566, .5105, .415, .4228, .3237, .2451,
    .2801, .2534])
WAVES = np.arange(395.0, 725.0, 30.0)  # nm, middle of each band
OZONE_AMOUNT = 300 * 2.687e20 / 15000  # molecules per m3 where it is densest, for 300 Dobson units
MOLECULES, DROPS = 8000.0, 1200.0  # metres over which each thins out to a third
FORWARD = 0.76  # how much the haze throws light forward
KEEPS = 0.92  # share of the light that a grain of haze sends on
NIGHT = 2e-4  # cd/m2 of a moonless sky overhead, away from towns


def _bands(table):
    """Mean of each 30 nm of a table with a value every 10 nm from 360."""
    nm = 360 + 10.0 * np.arange(len(table))
    fine = np.linspace(-15, 15, 31)
    return np.interp(WAVES[:, None] + fine, nm, table).mean(1)


def _to_rgb():
    fine = np.linspace(-15, 15, 31)
    eye = observer((WAVES[:, None] + fine).ravel()).reshape(len(WAVES), len(fine), 3).mean(1)
    return (683 * 30.0 * eye @ XYZ_TO_RGB.T).astype("f4")


TO_RGB = _to_rgb()  # [wave, rgb]: W/m2/sr/nm to cd/m2


@dataclass(frozen=True)
class Air:
    """What is in the air, per metre at the ground and for each wave."""

    haze: float  # 0..1

    @property
    def molecules(self):
        return 1.24062e-6 * (WAVES / 1000) ** -4

    @property
    def drops(self):
        """Clean mountain air dims the sun overhead by 2 %, a milky sky by two thirds. Fine haze is bluish, thick haze white."""
        return 0.02 * 50**self.haze * (WAVES / 550) ** (-1.3 * (1 - self.haze**2)) / DROPS

    @property
    def ozone(self):
        return _bands(OZONE) * 1e-25 * OZONE_AMOUNT

    def fades(self, columns):
        """Share of the light left behind columns [..., molecules, drops, ozone] of metres of ground air."""
        return np.exp(-(columns @ np.stack([self.molecules, self.drops, self.ozone])).astype("f4"))


def _amounts(height):
    """Molecules, haze and ozone at a height, as shares of what each has where it is densest."""
    return np.stack([np.exp(-height / MOLECULES), np.exp(-height / DROPS), np.clip(1 - np.abs(height - 25000) / 15000, 0, None)], -1)


def _way_out(r, mu, sphere):
    """Metres from a point at distance r from the middle, in the direction with this cosine to the vertical, to the far side of a sphere."""
    return -r * mu + np.sqrt(np.maximum(sphere**2 - r**2 * (1 - mu**2), 0))


def _along(length, count, bend):
    """Middles and widths of `count` pieces of a way; bend above 1 makes them short at the beginning."""
    ends = np.linspace(0, 1, count + 1) ** bend
    return length[..., None] * (ends[1:] + ends[:-1]) / 2, length[..., None] * np.diff(ends)


# ---------------------------------------------------------------------------------------------- columns of air towards the sun
_ROWS, _COLUMNS = 64, 256


def _level(r):
    return np.sqrt(np.maximum(r**2 - EARTH**2, 0))


@functools.lru_cache(maxsize=1)
def _columns():
    """Metres of ground air on the way out of the atmosphere, for heights and directions down to the horizon (Bruneton's axes)."""
    reach = np.sqrt(TOP**2 - EARTH**2)
    level = np.linspace(0, 1, _ROWS)[:, None] * reach
    r = np.sqrt(level**2 + EARTH**2)
    near, far = TOP - r, level + reach
    way = near + np.linspace(0, 1, _COLUMNS) * (far - near)
    mu = np.where(way > 0, (reach**2 - level**2 - way**2) / np.maximum(2 * r * way, 1e-9), 1).clip(-1, 1)
    at, step = _along(way, 300, 1.0)
    height = np.sqrt(np.maximum(r[..., None] ** 2 + at**2 + 2 * r[..., None] * mu[..., None] * at, 0)) - EARTH
    return np.stack([spline_filter((_amounts(height)[..., i] * step).sum(-1), order=3, mode="nearest") for i in range(3)])


def _towards_sun(r, mu):
    """Columns on the way to the sun, and the share of its disc that the earth leaves in sight."""
    reach, level = np.sqrt(TOP**2 - EARTH**2), _level(r)
    lowest = -level / r
    way = _way_out(r, np.maximum(mu, lowest), TOP)
    near, far = TOP - r, level + reach
    where = np.stack([level / reach * (_ROWS - 1), (way - near) / np.maximum(far - near, 1e-9) * (_COLUMNS - 1)])
    columns = np.stack([map_coordinates(c, where, order=3, mode="nearest", prefilter=False) for c in _columns()], -1)
    over = (np.arcsin(mu.clip(-1, 1)) - np.arcsin(lowest)) / np.radians(SUN_RADIUS)
    return np.maximum(columns, 0), disc_over(over)


def disc_over(height):
    """Share of a disc of radius 1 that is above a line, by the height of its middle."""
    h = np.clip(height, -1, 1)
    return 0.5 + (h * np.sqrt(1 - h**2) + np.arcsin(h)) / np.pi


# ---------------------------------------------------------------------------------------------- light scattered more than once
_HEIGHTS, _SUNS = 24, 48


@functools.lru_cache(maxsize=8)
def _often(air: Air, albedo: tuple[float, ...]):
    """What light that was scattered at least twice brings to a point from all sides, [height, sun, wave], per unit of sunlight."""
    share = np.linspace(0, 1, _HEIGHTS) ** 2
    r = EARTH + 1 + share * (TOP - EARTH - 2)
    sun = _sun_axis(np.linspace(0, 1, _SUNS))
    k = np.arange(48) + 0.5
    up, turn = 1 - k / 24, k * np.pi * (1 + 5**0.5)
    flat = np.sqrt(1 - up**2) * np.cos(turn)  # towards the sun
    hits = (up < 0) & (r[:, None] ** 2 * (1 - up**2) < EARTH**2)
    down = -r[:, None] * up - np.sqrt(np.maximum(EARTH**2 - r[:, None] ** 2 * (1 - up**2), 0))
    way = np.where(hits, down, _way_out(r[:, None], up, TOP))
    at, step = _along(way, 24, 1.5)  # [height, direction, step]
    here = np.sqrt(r[:, None, None] ** 2 + at**2 + 2 * r[:, None, None] * up[:, None] * at)
    amounts = _amounts(here - EARTH)
    passed = np.cumsum(amounts * step[..., None], 2) - amounts * step[..., None] / 2
    sends = amounts[..., 0:1] * air.molecules + amounts[..., 1:2] * air.drops * KEEPS
    arrives = (air.fades(passed) * sends * step[..., None]).astype("f4")
    again = arrives.sum(2).mean(1)  # [height, wave]: share scattered once more
    out = np.zeros((_HEIGHTS, _SUNS, len(WAVES)), "f4")
    colour = np.asarray(albedo)
    for i, mu in enumerate(sun):
        procs.check_stop()
        cosine = (r[:, None, None] * mu + at * (up * mu + flat * np.sqrt(1 - mu**2))[None, :, None]) / here
        columns, seen = _towards_sun(here, cosine)
        once = (arrives * air.fades(columns) * seen[..., None]).sum(2) / (4 * np.pi)
        foot = (r[:, None] * mu + down * (up * mu + flat * np.sqrt(1 - mu**2))) / EARTH
        columns, seen = _towards_sun(np.full_like(foot, EARTH + 1), foot)
        whole = air.fades((amounts * step[..., None]).sum(2))
        once += np.where(hits, 1, 0)[..., None] * whole * air.fades(columns) * (seen * foot.clip(0))[..., None] * colour / np.pi
        out[:, i] = once.mean(1)
    return _smooth(out / (1 - again[:, None]))


def _smooth(table):
    return np.stack([spline_filter(table[..., i].astype(float), order=3, mode="nearest") for i in range(table.shape[-1])])


def _sun_axis(share):
    """Cosines of the height of the sun, close together around the horizon."""
    x = 2 * share - 1
    return np.where(x < 0, 0.35 * -(x**2), x**2)


def _sun_share(mu):
    return (np.where(mu < 0, -np.sqrt(np.clip(-mu, 0, 0.35) / 0.35), np.sqrt(np.maximum(mu, 0))) + 1) / 2


def _from_all_sides(table, r, mu):
    where = np.stack([np.sqrt(((r - EARTH) / (TOP - EARTH)).clip(0, 1)) * (_HEIGHTS - 1), _sun_share(mu) * (_SUNS - 1)])
    return np.maximum(np.stack([map_coordinates(t, where, order=3, mode="nearest", prefilter=False) for t in table], -1), 0).astype("f4")


# ---------------------------------------------------------------------------------------------- what the eye sees
STEPS, TURNS, LEVELS = 96, 16, 128
_LEVEL_AXIS = np.linspace(0, 1, LEVELS)  # square roots of heights over the horizon, 1 is straight up


@functools.lru_cache(maxsize=8)
def _seen(haze: float, sun_height: float, albedo: tuple[float, float, float]) -> CubicSpline:
    """Three pictures of the sky over the heights of _LEVEL_AXIS, [3, k, rgb] at each, as sums of k * cos(k * angle from the sun
    around the horizon): light sent on by molecules and by haze, each without the share it sends in the direction of the eye, and
    light that comes from all sides alike."""
    air, height, r = Air(haze), np.radians(sun_height), EARTH + EYE
    up = _LEVEL_AXIS**2 * np.pi / 2
    at, step = _along(_way_out(r, np.sin(up), TOP), STEPS, 1.6)
    here = np.sqrt(r**2 + at**2 + 2 * r * np.sin(up)[:, None] * at)
    amounts = _amounts(here - EARTH)
    passed = np.cumsum(amounts * step[..., None], 1) - amounts * step[..., None] / 2
    left = air.fades(passed) * step[..., None]
    molecules, drops = left * amounts[..., 0:1] * air.molecules, left * amounts[..., 1:2] * air.drops * KEEPS
    table, light = _often(air, _waves_of(albedo)), _bands(SUNLIGHT)[:, None] * TO_RGB

    def towards(angle):
        cosine = (r * np.sin(height) + at * (np.sin(up) * np.sin(height) + np.cos(up) * np.cos(height) * np.cos(angle))[:, None]) / here
        columns, share = _towards_sun(here, cosine)
        direct = air.fades(columns) * share[..., None]
        return np.stack([(sent * lit).sum(1) @ light for sent, lit in
                         ((molecules, direct), (drops, direct), (molecules + drops, _from_all_sides(table, here, cosine)))])

    turn = (np.arange(TURNS) + 0.5) * np.pi / TURNS
    with ThreadPoolExecutor(4) as pool:
        found = np.stack(list(pool.map(procs.carried(towards), turn)))  # [turn, part, level, rgb]
    waves = np.cos(np.outer(np.arange(TURNS), turn)) * 2 / TURNS
    waves[0] /= 2
    return CubicSpline(_LEVEL_AXIS, np.einsum("kt,tplc->lpkc", waves, found))


def _waves_of(albedo):
    """A colour as what each wave keeps of itself."""
    red, green, blue = albedo
    return tuple(np.interp(WAVES, [470, 510, 570, 610], [blue, green, green, red]).round(4).tolist())


def picture(haze: float, sun_height: float, albedo: tuple[float, float, float], up: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """cd/m2 [up, angle, rgb] without the sun itself. `up`: radians over the horizon, `angle`: radians around it from the sun."""
    parts = _seen(haze, sun_height, albedo)(np.sqrt(up / (np.pi / 2))).astype("f4")
    waves = np.cos(np.outer(np.arange(TURNS), angle)).astype("f4")
    once, thrown, often = (np.moveaxis(np.moveaxis(parts[:, i], 1, 2) @ waves, 1, 2) for i in range(3))
    height, g = np.radians(sun_height), FORWARD
    cosine = (np.sin(up)[:, None] * np.sin(height) + np.cos(up)[:, None] * np.cos(height) * np.cos(angle)).astype("f4")[..., None]
    forward = 3 / (8 * np.pi) * (1 - g * g) / (2 + g * g) * (1 + cosine**2) / (1 + g * g - 2 * g * cosine) ** 1.5
    return np.maximum(once * (3 / (16 * np.pi)) * (1 + cosine**2) + thrown * forward + often, 0) + _night(haze, up)[:, None]


def _night(haze, up):
    """The faint glow of the upper air and of the stars. It is a layer, so there is more of it near the horizon, where the air
    in front of it shines with what it catches from everywhere."""
    far = 1 / np.sqrt(1 - (EARTH / (EARTH + 9e4) * np.cos(up)) ** 2)
    columns, _ = _towards_sun(np.full_like(up, EARTH + EYE), np.sin(up))
    left = Air(haze).fades(columns)
    return (NIGHT * (left * far[:, None] + 1 - left) @ TO_RGB / (TO_RGB.sum(0) @ LUMINANCE)).astype("f4")


def sunlight(haze: float, sun_height: float, over_ground: float = EYE) -> np.ndarray:
    """rgb lux on a surface that faces the sun."""
    columns, share = _towards_sun(np.array([EARTH + over_ground]), np.array([np.sin(np.radians(sun_height))]))
    return np.maximum((_bands(SUNLIGHT) * Air(haze).fades(columns)[0]) @ TO_RGB, 0) * share[0]


def fading(haze: float) -> np.ndarray:
    """rgb: how much of it is lost over a metre at the ground."""
    air = Air(haze)
    return ((air.molecules + air.drops) * _bands(SUNLIGHT)) @ np.maximum(TO_RGB, 0) / (_bands(SUNLIGHT) @ np.maximum(TO_RGB, 0))


def below(haze: float, height: float) -> np.ndarray:
    """rgb: how much light straight down is lost under this height, as an exponent."""
    air = Air(haze)
    waves = air.molecules * MOLECULES * (1 - np.exp(-height / MOLECULES)) + air.drops * DROPS * (1 - np.exp(-height / DROPS))
    return (waves * _bands(SUNLIGHT)) @ np.maximum(TO_RGB, 0) / (_bands(SUNLIGHT) @ np.maximum(TO_RGB, 0))
