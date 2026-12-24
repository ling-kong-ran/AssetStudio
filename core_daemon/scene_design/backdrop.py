"""The back of a set: a wall all round that can rise from the ground in a bend. It is seen from inside only."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import cells
from .cover import tone
from .glb import Glb
from .skins import LEVELS, TIMES, Skin
from .terrain import REACH, cell_edge, corner_states, grid_faces

TURN = math.radians(6)  # the most that one flat piece bends
TONES = 3  # least parts of a cell, whose tone is not the same all over
MOST = 16  # parts of a cell
VERTICES = 25_000
SUNK = 0.002  # metres of its foot below the ground, so that the two meet in one clean line


@dataclass(frozen=True)
class Wall:
    """The wall unrolled into square cells of one level, whose rows are counted from its top."""

    level: int
    edge: float  # metres
    around: int
    bend: float
    length: float  # metres from its top to its foot, along the bend
    wide: int  # parts of a cell
    tall: np.ndarray  # parts of the cells of each row

    @property
    def vertices(self) -> int:
        return self.around * (self.wide + 1) * int((self.tall + 1).sum())


def wall(cell: float, back: dict[str, Any]) -> Wall:
    """`cell`: edge of a cell of the finest level. The level is the finest for this distance, or a coarser one for a wall that is very high."""
    radius, bend = back["radius"], min(back["bend"], back["height"], back["radius"])
    arc = bend * math.pi / 2
    length = arc + back["height"] - bend

    def parts(edge, bow):
        return min(max(TONES, math.ceil(edge / bow / TURN)), MOST)

    for level in range(LEVELS):
        edge = cell * TIMES**level
        rows = np.arange(math.ceil(length / edge))
        tall = np.where((rows + 1) * edge > length - arc, parts(edge, bend), TONES) if bend else np.full(len(rows), TONES)
        made = Wall(level, edge, max(round(2 * math.pi * radius / edge), 3), bend, length, parts(edge, radius), tall)
        if radius <= REACH * edge and made.vertices <= VERTICES:
            break
    return made


def put(glb: Glb, name: str, skin: Skin, back: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Adds the wall. Returns its lowest and highest corner."""
    made = wall(cell_edge(skin, back["radius"], False), back)
    blocks, start = [], 0
    for tall in np.unique(made.tall):
        blocks.append(_rows(made, skin, back["radius"], np.flatnonzero(made.tall == tall), int(tall)))
        blocks[-1]["faces"] += start
        start += len(blocks[-1]["position"])
    joined = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    glb.node(name, [glb.primitive(skin.put(glb, name, made.level, False), joined.pop("faces"), **joined)])
    return joined["position"].min(0), joined["position"].max(0)


def _rows(made: Wall, skin: Skin, radius: float, rows: np.ndarray, tall: int) -> dict[str, np.ndarray]:
    edge, around, bend = made.edge, made.around, made.bend
    arc = bend * math.pi / 2
    inside = np.stack(np.meshgrid(np.arange(made.wide + 1) / made.wide, np.arange(tall + 1) / tall), -1)  # [row downwards, column, (around, down)]
    corner = np.stack(np.meshgrid(np.arange(around), rows), -1).reshape(-1, 2)
    at = corner[:, None, None] + inside
    at[..., 1] = np.minimum(at[..., 1], made.length / edge)  # the last cells end at the foot
    inside, at = (at - corner[:, None, None]), at.reshape(-1, 2)
    way = made.length - at[:, 1] * edge  # along the wall, from its foot
    angle, turned = at[:, 0] / around * 2 * math.pi, np.clip(way / bend, 0, math.pi / 2) if bend else np.full(len(at), math.pi / 2)
    out = np.where(way < arc, radius - bend + bend * np.sin(turned), radius)
    high = np.where(way < arc, bend * (1 - np.cos(turned)), way - arc + bend) - SUNK
    position = np.stack([out * np.cos(angle), high, out * np.sin(angle)], -1)
    normal = np.stack([-np.sin(turned) * np.cos(angle), np.cos(turned), -np.sin(turned) * np.sin(angle)], -1)
    if skin.cell:
        states = [corner_states(np.stack([(corner[:, 0] + c[0]) % around, corner[:, 1] + c[1]], -1), made.level, skin.seed) for c in ((0, 0), (1, 0), (0, 1), (1, 1))]
        uv = ((cells.places()[cells.kind(*states)][:, None, None, ::-1] + inside) / cells.ACROSS).reshape(-1, 2)
        uv = np.round(uv * 65535).astype("u2")
    else:
        uv = at * edge / skin.tile
    # The unrolled wall would show a seam where it closes; a turn in the plane has none.
    bright = tone(np.stack([position[:, 0] + position[:, 1], position[:, 2] - position[:, 1]], -1), edge, skin)
    color = np.round(np.column_stack([bright, np.ones(len(bright))]) * 255).astype("u1")
    faces = grid_faces(len(corner), tall, made.wide).reshape(-1, 3)
    corners = position[faces]
    faces = faces[np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) > 1e-9]
    return dict(position=position, normal=normal, uv=uv, color=color, faces=faces)
