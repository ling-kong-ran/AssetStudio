"""What of a set stands in the way of a camera: the hills of its ground and the bodies on it, as `set.glb` has them. The wall all round
is seen from inside only and never stands in the way."""

from __future__ import annotations

import functools
import json
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..store import Store
from ..workflow import procs
from . import sets, spread

STEPS = 96  # places along a look at which the ground is measured
OVER = 0.02  # metres the ground has to rise over a look to hide something
ALL_ROUND, CLOSED, BEHIND = 24, 20, 0.8  # looks from a point; how many must meet something, and what share of those the inside of it, for the point to be inside


class Rays:
    """Triangles [n, 3, 3] for looks through them."""

    def __init__(self, triangles: np.ndarray):
        from ..solid_bake import _Scene

        self.triangles = triangles
        self.scene = _Scene(triangles.astype(np.float32)) if len(triangles) else None

    def before(self, eye: np.ndarray, points: np.ndarray) -> np.ndarray:
        """For each point the triangle that stands before it, or -1."""
        found = np.full(len(points), -1)
        if self.scene is None or not len(points):
            return found
        way = points - eye
        far = np.linalg.norm(way, axis=1)
        hit = self.scene.hit(np.broadcast_to(eye, points.shape), way / np.maximum(far, 1e-9)[:, None])
        there = (hit["primID"] >= 0) & (hit["tfar"] < far * 0.995 - 0.002)
        found[there] = hit["primID"][there]
        return found

    def around(self, eye: np.ndarray) -> np.ndarray:
        """The triangles whose inside is seen from a point that they close around; none when they do not."""
        nothing = np.zeros(0, int)
        if self.scene is None:
            return nothing
        k = np.arange(ALL_ROUND) + 0.5
        up, turn = 1 - 2 * k / ALL_ROUND, k * np.pi * (1 + 5**0.5)
        level = np.sqrt(1 - up**2)
        ways = np.stack([np.cos(turn) * level, up, np.sin(turn) * level], 1)
        hit = self.scene.hit(np.broadcast_to(eye, ways.shape), ways)
        there = hit["primID"] >= 0
        if there.sum() < CLOSED:
            return nothing
        met = hit["primID"][there]
        corners = self.triangles[met]
        out = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        inside = np.einsum("nk,nk->n", out, ways[there]) > 0
        return met[inside] if inside.mean() >= BEHIND else nothing


class Obstacles:
    def __init__(self, store: Store, set_: dict[str, Any]):
        self.land = sets.land_of(set_)
        self.rows = []  # (looks through one thing, middle and radius of the ball around it, places, turns, sizes of its copies)
        for stand in spread.shapes(store, set_.get("spread") or [], set_.get("solids") or [], self.land):
            for k, thing in enumerate(stand.made):
                procs.check_stop()
                rays = Rays(np.concatenate([rows["position"][faces.reshape(-1, 3)] for _, faces, rows in thing.parts]))
                place, turn, size = stand.of(k)
                self.rows.append((rays, (thing.low + thing.high) / 2, float(np.linalg.norm(thing.high - thing.low)) / 2, place, Rotation.from_quat(turn), size))

    def hidden(self, eye: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Which of the points something stands in front of."""
        lost = self._behind_hills(eye, points)
        for rays, copy, place, turn, size in self._near(eye, points):
            left = np.flatnonzero(~lost)
            if not len(left):
                break
            lost[left] = rays.before(*(turn.inv().apply(at - place) / size for at in (eye, points[left]))) >= 0
        return lost

    def around(self, eye: np.ndarray) -> bool:
        """Whether a point is inside of something."""
        return any(len(rays.around(turn.inv().apply(eye - place) / size)) for rays, _, place, turn, size in self._near(eye, eye[None]))

    def _near(self, eye, points):
        """The copies that come near a look from the eye to one of the points: their thing, number, place, turn and size."""
        if not len(points):  # No rays remain when the shot has no subjects or they are all already occluded.
            return
        way = points - eye
        far = np.linalg.norm(way, axis=1)
        way = way / np.maximum(far, 1e-9)[:, None]
        for rays, middle, radius, place, turn, size in self.rows:
            to = place + turn.apply(middle * size[:, None]) - eye
            along = np.clip(to @ way.T, 0, far)
            apart = np.linalg.norm(to[:, None] - along[..., None] * way, axis=-1).min(1)
            for copy in np.flatnonzero(apart <= radius * size):
                procs.check_stop()
                yield rays, copy, place[copy], turn[int(copy)], size[copy]

    def _behind_hills(self, eye, points):
        if not self.land.relief or not len(points):
            return np.zeros(len(points), bool)
        looks = eye + (points - eye)[:, None] * np.linspace(0, 1, STEPS + 2)[1:-1, None]
        return (self.land.height(looks[..., [0, 2]].reshape(-1, 2)).reshape(len(points), STEPS) > looks[..., 1] + OVER).any(1)


def of(store: Store, set_: dict[str, Any]) -> Obstacles:
    return _of(store, json.dumps({k: set_.get(k) for k in ("ground", "back", "spread", "solids")}, sort_keys=True))


@functools.lru_cache(maxsize=3)
def _of(store: Store, said: str) -> Obstacles:
    return Obstacles(store, json.loads(said))
