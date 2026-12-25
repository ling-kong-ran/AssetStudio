"""Simple bodies of a set: a box, a cylinder or a ball, whole or broken, cut into square cells that carry the pictures of a skin.

Each is a cube whose six sides are bent into its shape. Everything that moves a point depends on nothing but where the point is, so that
the sides fit together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from ..workflow import procs
from . import cells
from .cover import tone
from .glb import Glb
from .relief import ease
from .skins import LEVELS, TIMES, Skin
from .terrain import REACH, corner_states, grid_faces

# Outward, to the right and up on each side, seen from outside. The first four go round.
SIDES = [(np.array(out, float), np.array(right, float), np.array(up, float)) for out, right, up in (
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)))]
AROUND = 4
FINEST = {True: 56, False: 14}  # parts of a side that is bent, broken ones and whole ones, when it is as large as it is far away
FEWEST = 5
TRIANGLES = 500_000  # of all copies of a row
KINDS = 5  # different ones that the copies of a broken body are made from
TONES = 3  # parts of a cell, whose tone is not the same all over
CREASE = math.cos(math.radians(50))  # sides that meet at a sharper angle keep their edge
MEET = 16  # points at one place whose sides are compared; more only meet in a tip
LIES = 0.35, 0.8  # upward share of the normal between which what lies on a body begins to hold


@dataclass
class Thing:
    """What copies are made of, standing on its foot at [0, 0, 0]: (material in the file, triangles, columns of its points) for each part."""

    parts: list[tuple[int, np.ndarray, dict[str, np.ndarray]]]
    low: np.ndarray
    high: np.ndarray

    @property
    def triangles(self) -> int:
        return sum(faces.size // 3 for _, faces, _ in self.parts)

    def sunk(self, share: float) -> Thing:
        """With this share of its height below its foot."""
        down = np.array([0, share * self.high[1], 0])
        return Thing([(material, faces, {**rows, "position": rows["position"] - down}) for material, faces, rows in self.parts], self.low - down, self.high - down)


def level_of(cell: float | None, near: float) -> int:
    """The level of the pictures for a body whose nearest copy is so far from the middle."""
    return next((k for k in range(LEVELS - 1) if near <= REACH * (cell or 0) * TIMES**k), LEVELS - 1) if cell else 0


def things(glb: Glb, name: str, skin: Skin, level: int, solid: dict[str, Any], near: float, copies: int, largest: float) -> list[Thing]:
    """The bodies that the copies of a row are made from. `largest`: the largest scale of a copy."""
    kinds = min(copies, KINDS) if solid["uneven"] else 1
    seen = max(solid["size"]) * largest / max(near, 1.0)
    parts = FINEST[solid["uneven"] > 0] * min(1.0, seen)
    parts = max(FEWEST, min(round(parts), int(math.sqrt(TRIANGLES / 12 / copies))))
    material = skin.put(glb, name, level, False)
    return [_thing(material, skin, level, solid, parts, solid["seed"] + k) for k in range(kinds)]


def _thing(material: int, skin: Skin, level: int, solid: dict[str, Any], parts: int, seed: int) -> Thing:
    half = np.array(solid["size"], float) / 2
    edge = skin.cell * TIMES**level if skin.cell else None
    sides, start = [], 0
    for which in range(len(SIDES)):
        procs.check_stop()
        sides.append(_side(which, solid, half, edge, skin, level, parts, seed))
        sides[-1]["faces"] += start
        start += len(sides[-1]["position"])
    position, faces = np.concatenate([s["position"] for s in sides]), np.concatenate([s["faces"] for s in sides])
    corners = position[faces.reshape(-1, 3)]
    faces = faces.reshape(-1, 3)[np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) > 1e-7 * half.max() ** 2]
    normal = _normals(position, faces, half.max())
    position[:, 1] -= position[:, 1].min()
    rows = dict(position=position, normal=normal, uv=np.concatenate([s["uv"] for s in sides]))
    if skin.change or skin.share:
        holds = ease((normal[:, 1] - LIES[0]) / (LIES[1] - LIES[0]))
        # Two ways across the body, so that none of its sides shows streaks.
        points = np.stack([position[:, 0] + position[:, 1], position[:, 2] - position[:, 1]], -1) + 13.7 * seed
        bright = tone(points, edge or 1.0, skin, dict(holds=holds, hollow=holds))
        rows["color"] = np.round(np.column_stack([bright, np.ones(len(bright))]) * 255).astype("u1")
    return Thing([(material, faces.reshape(-1), rows)], position.min(0), position.max(0))


# ---------------------------------------------------------------------------------------------- one side
def _lengths(shape: str, half: np.ndarray, which: int) -> tuple[float, float]:
    """Metres across a side and up, as they are on the body."""
    _, right, up = SIDES[which]
    wide, high = 2 * abs(half @ right), 2 * abs(half @ up)
    if shape == "ball":
        return wide * math.pi / 4, high * math.pi / 4
    if shape == "cylinder":  # its ends are cut like a quarter of its round side, so that they share the points of the rim
        quarter = (half[0] + half[2]) * math.pi / 4
        return quarter, high if which < AROUND else quarter
    return wide, high


def _lines(length: float, edge: float | None, least: int, extra: list[float]) -> tuple[np.ndarray, ...]:
    """Where a side is cut: shares of its length, the number of the cell and the place in it, for each line. Two lines lie where a cell ends
    and the next begins."""
    count = max(1, round(length / edge)) if edge else 1
    span = min(1.0, length / edge) if edge else length
    share, cell, place = [], [], []
    for one in range(count):
        some = max(1, math.ceil(least / count))
        inside = {k / some for k in range(some + 1)} | {x for x in (e * count - one for e in extra) if 1e-3 < x < 1 - 1e-3}
        line = np.array(sorted(inside))
        share.append((one + line) / count)
        cell.append(np.full(len(line), one))
        place.append(line * span)
    return np.concatenate(share), np.concatenate(cell), np.concatenate(place)


def _bends(solid: dict[str, Any], half: np.ndarray, which: int) -> tuple[list[float], list[float]]:
    """Shares of the length of a side, across and up, at which its rounded edges need lines."""
    radius = min(solid["edge"], half.min())
    if not radius or solid["shape"] == "ball":
        return [], []

    def at(long):
        return [s for t in (1.0, 0.414) for s in (t * radius / long / 2, 1 - t * radius / long / 2)]

    _, right, up = SIDES[which]
    if solid["shape"] == "cylinder":
        level = at(min(half[0], half[2]))
        return level, at(half[1]) if which < AROUND else level
    return at(abs(half @ right)), at(abs(half @ up))


def _side(which, solid, half, edge, skin, level, parts, seed) -> dict[str, np.ndarray]:
    shape, broken = solid["shape"], solid["uneven"] > 0
    _, right, up = SIDES[which]
    across, high = _lengths(shape, half, which)
    share = np.array([across, high]) / (max(half) * (math.pi / 2 if shape == "ball" else 2))
    bent = broken or shape == "ball", broken or shape == "ball"
    if shape == "cylinder" and not broken:
        bent = True, which >= AROUND
        share[:] = 1
    least = [max(2, round(parts * min(s, 1))) if b else 1 for s, b in zip(share, bent)]
    if edge and (skin.change or skin.share):
        least = [max(n, TONES * round(long / edge)) for n, long in zip(least, (across, high))]
    extra = _bends(solid, half, which)
    (a, column, u), (b, row, v) = _lines(across, edge, least[0], extra[0]), _lines(high, edge, least[1], extra[1])
    x, y = np.meshgrid(2 * a - 1, 1 - 2 * b)  # rows from the top down
    position = _shaped(solid, half, which, x.ravel(), y.ravel(), seed)
    corner = np.stack(np.meshgrid(column, row), -1).reshape(-1, 2)
    inside = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
    if edge:
        count = column.max() + 1
        first = np.array([which * count, 0]) if shape == "cylinder" and which < AROUND else np.array([0, 101 * (which + 1)])
        turns = AROUND * count if shape == "cylinder" and which < AROUND else None

        def state(c):
            at = corner + first + c
            return corner_states(np.stack([at[:, 0] % turns if turns else at[:, 0], at[:, 1]], -1), level, skin.seed + seed)

        # A side smaller than a cell shows some part of one.
        inside += np.random.default_rng((seed, which)).random(2) * (1 - inside.max(0))
        uv = (cells.places()[cells.kind(*(state(c) for c in ((0, 0), (1, 0), (0, 1), (1, 1))))][:, ::-1] + inside) / cells.ACROSS
        uv = np.round(uv * 65535).astype("u2")
    else:
        uv = inside / skin.tile
    faces = grid_faces(1, len(b) - 1, len(a) - 1).reshape(len(b) - 1, len(a) - 1, 6)
    whole = (np.diff(row) == 0)[:, None] & (np.diff(column) == 0)[None]
    return dict(position=position, uv=uv, faces=faces[whole].reshape(-1))


# ---------------------------------------------------------------------------------------------- its shape
def _shaped(solid: dict[str, Any], half: np.ndarray, which: int, a: np.ndarray, b: np.ndarray, seed: int) -> np.ndarray:
    """[n, 3] points of a side, whose own coordinates run from -1 to 1 to the right and up."""
    shape = solid["shape"]
    out, right, up = SIDES[which]
    radius = min(solid["edge"], half.min())
    if shape == "ball":
        way = out + np.tan(a * math.pi / 4)[:, None] * right + np.tan(b * math.pi / 4)[:, None] * up
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        point, away = way * half, way / half
    elif shape == "cylinder":
        if which < AROUND:
            way, far, high = np.cos(a * math.pi / 4)[:, None] * out + np.sin(a * math.pi / 4)[:, None] * right, np.ones(len(a)), b
        else:
            first = np.abs(a) >= np.abs(b)
            far, less = np.where(first, a, b), np.where(first, b, a)
            turn = math.pi / 4 * less / np.where(far == 0, 1, far)
            along, aside = far * np.cos(turn), far * np.sin(turn)
            flat = np.where(first, along, aside)[:, None] * right + np.where(first, aside, along)[:, None] * up
            far = np.abs(far)
            way, high = flat / np.maximum(far, 1e-9)[:, None], np.full(len(a), out[1])
        wide = min(half[0], half[2])
        near, bow = _rounded(np.stack([far * wide, high * half[1]], -1), np.array([wide, half[1]]), radius)
        point = way * near[:, :1] / wide * half + near[:, 1:] * [0, 1, 0]
        away = way * bow[:, :1] + bow[:, 1:] * [0, 1, 0]
    else:
        point, away = _rounded((out + a[:, None] * right + b[:, None] * up) * half, half, radius)
    if solid["uneven"]:
        point = _broken(point, away / np.linalg.norm(away, axis=1, keepdims=True), solid, half, seed)
    if solid.get("taper"):
        point = point * np.where([True, False, True], 1 - solid["taper"] * np.clip(point[:, 1:2] / half[1] / 2 + 0.5, 0, 1), 1)
    return point


def _rounded(point: np.ndarray, half: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Points of a box moved onto its rounded edges, and which way is out there. That direction goes over smoothly from side to side, also
    where the edge is sharp."""
    core = np.clip(point, radius - half, half - radius)
    way = point - core
    long = np.linalg.norm(way, axis=1, keepdims=True)
    soft = 0.35 * half.min()
    away = point - np.clip(point, soft - half, half - soft)
    return (core + way / np.maximum(long, 1e-12) * radius if radius else point), away


def _broken(point: np.ndarray, away: np.ndarray, solid: dict[str, Any], half: np.ndarray, seed: int) -> np.ndarray:
    """Pieces split off along planes, and an uneven face."""
    uneven, rng = solid["uneven"], np.random.default_rng((seed, 31))
    ways = rng.standard_normal((18, 3))
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    size = np.abs(ways)
    reach = {"box": size.sum(1), "ball": np.ones(len(ways)), "cylinder": np.hypot(size[:, 0], size[:, 2]) + size[:, 1]}[solid["shape"]]
    cut = reach * (1 - uneven * rng.uniform(0.04, 0.42, len(ways)))
    share = point / half
    point = point * np.minimum(1, (cut / np.maximum(share @ ways.T, 1e-6)).min(1))[:, None]
    deep, spot, strength = np.zeros(len(point)), 0.9 * half.min(), 1.0
    for k in range(5):
        one = _uneven(point / spot, seed + 40 + k)
        deep += strength * (one if k % 2 else 0.6 - 2 * np.abs(one))
        spot, strength = spot / 2.1, strength * 0.5
    return point + away * (0.13 * uneven * half.min() * deep)[:, None]


def _uneven(at: np.ndarray, seed: int) -> np.ndarray:
    """Hills and hollows in space, one apart from the next, between about -1 and 1."""
    drawn = np.random.default_rng((seed, 32)).random((16, 16, 16)) * 2 - 1
    return map_coordinates(drawn, (at + 100.3).T, order=3, mode="grid-wrap")


def _normals(position: np.ndarray, faces: np.ndarray, size: float) -> np.ndarray:
    """Smooth across the sides, but for the edges that are sharp."""
    corners = position[faces]
    flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    own = np.zeros_like(position)
    for k in range(3):
        np.add.at(own, faces[:, k], flat)
    unit = own / np.maximum(np.linalg.norm(own, axis=1, keepdims=True), 1e-20)
    _, same = np.unique(np.round(position / size * 1e5).astype("i8"), axis=0, return_inverse=True)
    order = np.argsort(same.ravel(), kind="stable")
    place = same.ravel()[order]
    out = own.copy()
    for step in range(1, min(int(np.bincount(place).max(initial=1)), MEET)):
        pair = place[step:] == place[:-step]
        first, second = order[:-step][pair], order[step:][pair]
        close = (unit[first] * unit[second]).sum(1) > CREASE
        np.add.at(out, first[close], own[second[close]])
        np.add.at(out, second[close], own[first[close]])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)
