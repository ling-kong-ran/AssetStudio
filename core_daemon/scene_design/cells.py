"""Patterns that never repeat, from one texture: square cells whose borders fit wherever their corners agree (Wang corner tiles).

Every corner of the ground has a state, 0 or 1. The texture holds a cell for each of the 16 ways to set four corners, laid out so
that neighbours in the texture fit too: it can be filtered like any other, and repeats without a seam. A pattern fits when it is
made of `noise` by steps that look no further than BORDER of a cell around each point.
"""

from __future__ import annotations

import functools

import numpy as np

from ..workflow import procs

ACROSS = 4  # cells along each edge of the texture
BORDER = 0.2  # share of a cell, on each side of a border, that depends only on the corners of that border


# Corner states of the texture, going round, in which each cell of four states occurs once.
LAYOUT = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 1, 1], [0, 1, 1, 1]])


def kind(near_left, near_right, far_left, far_right):
    """Number of a cell by the states of its corners; near is the first row."""
    return near_left * 8 + near_right * 4 + far_left * 2 + far_right


@functools.lru_cache(maxsize=1)
def places() -> np.ndarray:
    """[row, column] in the texture of each kind of cell."""
    corners = LAYOUT
    kinds = kind(corners, np.roll(corners, -1, 1), np.roll(corners, -1, 0), np.roll(corners, -1, (0, 1)))
    out = np.empty((16, 2), int)
    out[kinds.ravel()] = np.argwhere(kinds >= 0)
    return out


def noise(seed: int, layer: int, size: int, *, uniform: bool = False) -> np.ndarray:
    """Independent numbers for a texture whose cells have `size` points along an edge: normal, or from 0 to 1."""
    rng = np.random.default_rng((seed, layer, size))
    draw = (lambda *shape: rng.random(shape, "f4")) if uniform else (lambda *shape: rng.standard_normal(shape, "f4"))
    wide = min(max(2, int(size * BORDER)), size // 2)
    corners, whole = LAYOUT, draw(size * ACROSS, size * ACROSS)
    down, along, corner = draw(4, size, 2 * wide), draw(4, 2 * wide, size), draw(2, 2 * wide, 2 * wide)
    # Moved by `wide`, no border is cut by the edge of the array.
    for r in range(ACROSS):
        procs.check_stop()
        for c in range(ACROSS):
            y, x, here = r * size, c * size, corners[r, c]
            rows, columns = (np.arange(y + wide, y + wide + size) % len(whole)), (np.arange(x + wide, x + wide + size) % len(whole))
            whole[rows, x:x + 2 * wide] = down[here * 2 + corners[(r + 1) % ACROSS, c]]
            whole[y:y + 2 * wide, columns] = along[here * 2 + corners[r, (c + 1) % ACROSS]]
    for r in range(ACROSS):
        for c in range(ACROSS):
            whole[r * size:r * size + 2 * wide, c * size:c * size + 2 * wide] = corner[corners[r, c]]
    return np.roll(whole, (-wide, -wide), (0, 1))
