"""The mesh of the ground: square cells that are fine in the middle and coarse far away, cut finer where its shape shows."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass

import numpy as np

from ..workflow import procs
from . import cells
from .cover import FAR, Cover
from .glb import Glb
from .relief import Relief, ease
from .skins import LEVELS, TIMES, Level, Skin

REACH = 28  # cells of the finest level from the middle to where the next one begins
PLAIN_CELL = (0.05, 2.0)
PLAIN = 12  # cells from the middle to the edge where there is nothing to see but the edge
FADES = 0.72  # share of the way from the middle to the edge where the ground begins to dissolve
VERTICES = 62_000  # of the whole ground
FINEST = (4, 8, 16)  # parts along the edge of a cell, by level
FINEST_RIM = 64  # where the ground dissolves; a cell that needs so many is as large as all of the ground
TONES = 2.0, 0.04  # metres between vertices that carry the tone of the ground, as far as that at least and for each metre of distance
BENDS = 32.0  # metres between vertices that only carry a picture
SHOWS = 0.0004  # metres off, for each metre of distance, that nobody sees


@dataclass
class Patch:
    """Square cells of one level: `corner` [n, 2] in cells, and in how many parts each edge is cut."""

    level: int
    edge: float
    corner: np.ndarray
    parts: np.ndarray


def _patches(cell: float, radius: float) -> list[Patch]:
    """Cells that cover a disc: the finest as far as REACH of them, the next as far as FAR, always whole cells of the level after."""
    last = LEVELS - 1
    edge = cell * TIMES**last
    count = int(np.ceil(radius / edge))
    line = np.arange(-count, count)
    left = np.stack(np.meshgrid(line, line), -1).reshape(-1, 2)
    out = []
    for level in range(last, -1, -1):
        edge = cell * TIMES**level
        near = _nearest(left, edge)
        left, near = left[near < radius], near[near < radius]
        split = near < (0, REACH * cell, FAR)[level]
        out.append(Patch(level, edge, left[~split], np.ones(int((~split).sum()), int)))
        inner = np.stack(np.meshgrid(np.arange(TIMES), np.arange(TIMES)), -1).reshape(-1, 2)
        left = (left[split][:, None] * TIMES + inner).reshape(-1, 2)
    return [p for p in out if len(p.corner)]


def _off(patch: Patch, land: Relief, parts: int) -> np.ndarray:
    """How far the ground lies off the faces of each cell, cut in so many parts, in metres at the worst place."""
    line = np.arange(2 * parts + 1) / (2 * parts)
    at = (patch.corner[:, None, None] + np.stack(np.meshgrid(line, line), -1)) * patch.edge
    high = land.read(land.high, at.reshape(-1, 2)).reshape(at.shape[:3])
    along = np.abs(high[:, ::2, 1::2] - (high[:, ::2, :-2:2] + high[:, ::2, 2::2]) / 2).max((1, 2))
    across = np.abs(high[:, 1::2, ::2] - (high[:, :-2:2, ::2] + high[:, 2::2, ::2]) / 2).max((1, 2))
    middle = np.abs(high[:, 1::2, 1::2] - (high[:, 2::2, :-2:2] + high[:, :-2:2, 2::2]) / 2).max((1, 2))
    return np.maximum(np.maximum(along, across), middle)


def _nearest(corner: np.ndarray, edge: float) -> np.ndarray:
    """Metres from the middle to the nearest point of each cell."""
    return np.hypot(*(np.clip(0, corner, corner + 1) * edge).T)


def _cut(patches: list[Patch], cover: Cover, radius: float, fades: float, pictured: bool) -> None:
    """Cuts the cells whose shape shows most, seen from the middle, until the vertices are used up. `pictured`: the far ground has a
    picture of its own."""
    land, steps = cover.land, []  # [how much it shows, patch, cell, parts it gets]
    for which, patch in enumerate(patches):
        middle = (patch.corner + 0.5) * patch.edge
        # The edge dissolves smoothly only over several vertices.
        rim = np.hypot(*(np.abs(middle) + patch.edge / 2).T) > fades
        least = np.where(rim, np.ceil(4 * patch.edge / (radius - fades)), 1)
        if cover.uneven:
            carries = not pictured or patch.level < LEVELS - 1
            least = np.maximum(least, patch.edge / (np.maximum(TONES[0], TONES[1] * _nearest(patch.corner, patch.edge)) if carries else BENDS))
        patch.parts = np.minimum(2 ** np.ceil(np.log2(least)), np.where(rim, FINEST_RIM, FINEST[patch.level])).astype(int)
        if not land.relief:
            continue
        shows, far = np.full(len(middle), np.inf), np.maximum(np.hypot(*middle.T), 4)
        parts = 1
        while parts < FINEST[patch.level]:
            procs.check_stop()
            shows = np.minimum(shows, _off(patch, land, parts) / far)
            more = np.flatnonzero((shows > SHOWS) & (patch.parts <= parts))
            steps.append(np.column_stack([shows[more], np.full(len(more), which), more, np.full(len(more), 2 * parts)]))
            parts *= 2
    if not land.relief:
        return
    steps = np.concatenate(steps)
    steps = steps[np.lexsort((steps[:, 3], -steps[:, 0]))]
    which, parts = steps[:, 1].astype(int), steps[:, 3].astype(int)
    # Cells that show one picture share the vertices of their edges.
    shared = np.array([pictured and patch.level == LEVELS - 1 for patch in patches])
    left = VERTICES - sum(int(((p.parts + (not s)) ** 2).sum()) for p, s in zip(patches, shared))
    steps = steps[np.cumsum((parts + ~shared[which]) ** 2 - (parts // 2 + ~shared[which]) ** 2) <= left].astype(int)
    for which, patch in enumerate(patches):
        mine = steps[steps[:, 1] == which]
        np.maximum.at(patch.parts, mine[:, 2], mine[:, 3])


class _Edges:
    """Heights of the vertices on the edges of cells. Beside a coarser cell they follow the straight lines that cell makes, so that
    nothing gapes between the two."""

    def __init__(self, patches: list[Patch], land: Relief):
        self.land, self.steps = land, []
        for patch in patches:
            first = patch.corner.min(0)
            step = np.zeros(patch.corner.max(0) - first + 1)
            step[tuple((patch.corner - first).T)] = patch.edge / patch.parts
            self.steps.append((patch.edge, first, step))

    def _step(self, at):
        """How far apart the vertices are in the cell around each point."""
        out = np.zeros(len(at))
        for edge, first, step in self.steps:
            where = np.floor(at / edge).astype(int) - first
            known = ((where >= 0) & (where < step.shape)).all(1)
            out[known] = np.maximum(out[known], step[tuple(where[known].T)])
        return out

    def heights(self, at: np.ndarray, again: bool = True) -> np.ndarray:
        nudge = min(edge for edge, _, _ in self.steps) / 64
        step = np.max([self._step(at + nudge * np.array(way)) for way in ((-1, -1), (-1, 1), (1, -1), (1, 1))], 0)[:, None]
        low = np.floor(at / step + 1e-6) * step
        share = (at - low) / step
        between = share > 1e-3
        height = self.land.height(at)
        chosen = np.flatnonzero(between.any(1))
        if len(chosen):
            ends = low[chosen], low[chosen] + step[chosen] * between[chosen]
            made = [self.heights(end, False) if again else self.land.height(end) for end in ends]
            share = share[chosen].max(1)
            height[chosen] = made[0] * (1 - share) + made[1] * share
        return height


def cell_edge(skin: Skin, radius: float, shaped: bool) -> float:
    """Metres along the edge of a cell. A skin without cells of its own gets some for its changes of tone and for the shape."""
    if skin.cell:
        return skin.cell
    return float(np.clip(radius / REACH, *PLAIN_CELL)) if shaped or skin.change else radius / PLAIN


def levels_of(cell: float | None, radius: float) -> tuple[int, ...]:
    """The levels of a skin whose pictures the ground uses, when those of the far ground are its own."""
    return (0,) if cell and radius <= REACH * cell else (0, 1)


def put(glb: Glb, name: str, cover: Cover, radius: float, fades: float, far: Future[Level] | None) -> tuple[np.ndarray, np.ndarray]:
    """Adds the ground: a disc of this radius that dissolves from `fades` on. Returns its lowest and highest corner. `far`: the
    picture of the ground from FAR on."""
    patches = _patches(cover.cell, radius)
    _cut(patches, cover, radius, fades, far is not None)
    edges = _Edges(patches, cover.land)
    parts_of: dict[tuple[int, bool], list] = {}
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for patch in patches:
        away = np.hypot(*(np.maximum(np.abs(patch.corner), np.abs(patch.corner + 1)) * patch.edge).T)
        for parts in np.unique(patch.parts):
            for rim in (False, True):
                procs.check_stop()
                chosen = (patch.parts == parts) & ((away > fades) == rim)
                if not chosen.any():
                    continue
                corner = patch.corner[chosen]
                corner = corner[np.argsort(-np.hypot(*(corner + 0.5).T), kind="stable")]  # far ones first, they lie behind
                parts_of.setdefault((patch.level, rim), []).append(_block(edges, patch, corner, int(parts), cover, radius, fades, far))
    primitives = []
    for (level, rim), blocks in sorted(parts_of.items()):
        procs.check_stop()
        start, faces = 0, []
        for block in blocks:
            faces.append(block["faces"] + start)
            start += len(block["position"])
        joined, faces = {k: np.concatenate([b[k] for b in blocks]) for k in ("position", "normal", "uv", "color")}, np.concatenate(faces)
        own = far.result() if far and level == LEVELS - 1 else None
        if own:
            _, kept, now = np.unique(np.round(joined["position"][:, [0, 2]] * 1000).astype("i8") @ [1 << 32, 1], return_index=True, return_inverse=True)
            joined, faces = {k: rows[kept] for k, rows in joined.items()}, now[faces]
        faces = faces.reshape(-1, 3)
        kept, now = np.unique(faces[(joined["color"][faces, 3] > 0).any(1)], return_inverse=True)
        if not len(kept):
            continue  # all of it is past the edge
        joined, faces = {k: rows[kept] for k, rows in joined.items()}, now.reshape(-1)
        low, high = np.minimum(low, joined["position"].min(0)), np.maximum(high, joined["position"].max(0))
        primitives.append(glb.primitive(cover.skin.put(glb, name, level, rim, own), faces, **joined))
    glb.node(name, primitives)
    return low, high


def corner_states(corner: np.ndarray, level: int, seed: int) -> np.ndarray:
    """0 or 1 for every corner of the ground, without a pattern."""
    x, z = (corner[..., i].astype("i8").astype("u8") for i in (0, 1))
    mixed = x * np.uint64(0x9E3779B97F4A7C15) ^ z * np.uint64(0xC2B2AE3D27D4EB4F) ^ np.uint64((seed * 31 + level) * 0x165667B1)
    mixed ^= mixed >> np.uint64(29)
    mixed *= np.uint64(0xBF58476D1CE4E5B9)
    mixed ^= mixed >> np.uint64(32)
    return (mixed >> np.uint64(7) & np.uint64(1)).astype(int)


def _whole(share):
    return np.round(np.clip(share, 0, 1) * 65535).astype("u2")


def grid_faces(count: int, down: int, across: int, turned: np.ndarray | None = None) -> np.ndarray:
    """Corners of the triangles of `count` grids of vertices, each (down + 1) x (across + 1) of them, row by row. `turned` [count,
    down, across]: whether a square is cut along its other diagonal."""
    first = np.arange(count)[:, None, None] * (down + 1) * (across + 1) + np.arange(down)[:, None] * (across + 1) + np.arange(across)
    right, below = first + 1, first + across + 1
    faces = np.stack([first, below, right, right, below, below + 1], -1)
    if turned is not None:
        faces[turned] = np.stack([first, below, below + 1, first, below + 1, right], -1)[turned]
    return faces.reshape(-1)


def _block(edges, patch, corner, parts, cover, radius, fades, far):
    skin, land = cover.skin, cover.land
    own = bool(far) and patch.level == LEVELS - 1
    line = np.arange(parts + 1) / parts
    inside = np.stack(np.meshgrid(line, line), -1)  # [row along z, column along x, (x, z)]
    at = (corner[:, None, None] + inside) * patch.edge
    flat = at.reshape(-1, 2)
    height = land.height(flat)
    if land.relief:
        border = np.broadcast_to(((inside == 0) | (inside == 1)).any(-1), at.shape[:3]).reshape(-1)
        height[border] = edges.heights(flat[border])
    # The picture of the far ground shows the slopes that its vertices are too far apart for.
    rise = cover.large_slopes(flat) if own else land.slopes(flat, patch.edge / parts / 2)
    normal = np.stack([-rise[:, 0], np.ones(len(flat)), -rise[:, 1]], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    if own:
        uv = _whole(land.share(flat))
    elif skin.cell:
        states = [corner_states(corner + np.array(c), patch.level, skin.seed) for c in ((0, 0), (1, 0), (0, 1), (1, 1))]
        place = cells.places()[cells.kind(*states)]
        uv = _whole(((place[:, None, None, ::-1] + inside) / cells.ACROSS).reshape(-1, 2))
    else:
        uv = flat / skin.tile
    color = np.ones((len(flat), 4))
    if not own:
        color[:, :3] = cover.at(flat)
    color[:, 3] = 1 - ease((np.hypot(*flat.T) - fades) / (radius - fades))
    turned = None
    if land.relief:  # along the diagonal that lies closer to the ground, so that it follows ridges and hollows
        high = height.reshape(at.shape[:3])
        middle = land.read(land.high, (at[:, :-1, :-1] + patch.edge / parts / 2).reshape(-1, 2)).reshape(len(corner), parts, parts)
        turned = np.abs(high[:, :-1, :-1] + high[:, 1:, 1:] - 2 * middle) < np.abs(high[:, :-1, 1:] + high[:, 1:, :-1] - 2 * middle)
    faces = grid_faces(len(corner), parts, parts, turned)
    return dict(position=np.column_stack([flat[:, 0], height, flat[:, 1]]), normal=normal, uv=uv, color=np.round(color * 255).astype("u1"), faces=faces)
