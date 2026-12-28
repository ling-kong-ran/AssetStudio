"""When the feet of a model come down in one of its motions, measured from the surface of the feet themselves."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..i18n import tr
from ..motion_doc import ground_at
from ..motion_edit import raise_rig_map_required, resolve_rig_map
from ..store import Problem
from .bounds import Model, model

RATE = 60  # looks per second
NEAR = 0.025  # of the height of the model: a foot this close to the ground stands on it
AWAY = 0.035  # and one so far from it has left it
BEFORE = 0.2  # seconds before a touch that say how fast it was
AFTER = 0.07  # seconds a foot may take to roll or slide until it stands
CAUGHT = 0.25  # of its fastest speed in the air: a foot that slides slower than this over the ground goes with it
ENDED = 0.5  # of the speed it came down with: slower than this the fall is over
POINTS = 64  # of one foot
KNOWN = 512  # motions whose steps are kept in memory
ENOUGH = 600  # moves that say how fast the ground goes by
# The slots of a rig map that stand on the ground, those of two legs and those of four.
FEET = (("left_foot", "right_foot"), ("left_front_paw", "right_front_paw", "left_hind_paw", "right_hind_paw"))


@dataclass(frozen=True)
class Step:
    seconds: float  # after the beginning of the round
    speed: float  # down, just before; units of the file per second
    foot: str


@dataclass(frozen=True)
class Steps:
    seconds: float  # length of the motion
    first: tuple[Step, ...]  # while it plays for the first time; a foot that stands from the beginning does not come down
    again: tuple[Step, ...]  # in every later round, when it loops
    missing: tuple[str, ...]  # feet that the rig map does not name


class _Foot:
    """What one foot does: `points` [look, point, 3], its rest height `ground`, and its support offset at each look."""

    def __init__(self, points: np.ndarray, ground: float | np.ndarray, level: float | np.ndarray = 0.0):
        looks = np.arange(len(points))
        heights = points[..., 1] - ground
        self.lowest = heights.argmin(1)
        sole = heights[looks, self.lowest]
        self.height = sole - level
        # Changing the intended support alone does not move the foot or cause an impact.
        self.down = np.r_[0.0, sole[:-1] - sole[1:]] * RATE
        self.over = np.diff(points[..., [0, 2]], axis=0, prepend=points[:1, :, [0, 2]]) * RATE  # [look, point, 2]

    def on_ground(self, near: float) -> np.ndarray:
        """How its lowest point moves [look, 2] while it is close to the ground."""
        on = np.flatnonzero(self.height[1:] <= near) + 1
        return self.over[on, self.lowest[on]]

    def rounds(self, n: int) -> None:
        """Plays on from the beginning at the end. What the last pose jumps to there is no movement."""
        turn = np.r_[len(self.height) - 1, 1:len(self.height) - 1]
        for name in ("lowest", "height", "down", "over"):
            here = getattr(self, name)
            once = here[turn] if name in ("down", "over") else here[:-1]
            setattr(self, name, np.concatenate([once] * n))

    def touches(self, near: float, away: float, belt: np.ndarray):
        """(look, speed) of every time it comes down: when it goes with the ground, close to it, after it was off."""
        looks, height, down = np.arange(len(self.height)), self.height, self.down
        slide = np.linalg.norm(self.over[looks, self.lowest] - belt, axis=1)
        before, after = round(BEFORE * RATE), round(AFTER * RATE)
        falls = np.array([down[max(0, at - before):at + 1].max() for at in looks])  # the fastest it just came down
        speed, over = np.hypot(slide, down), down <= ENDED * falls
        aloft, fastest, hit = height[0] > near, speed[0], None
        for at in looks[1:]:
            if height[at] > away:
                if hit is not None:
                    yield int(hit), float(falls[hit])
                fastest, aloft, hit = max(fastest, speed[at]) if aloft else speed[at], True, None
            elif aloft:
                fastest = max(fastest, speed[at])
                if height[at] > near or not over[at]:
                    continue
                if slide[at] <= CAUGHT * fastest:
                    # A long slide was heard at impact. During a short roll, horizontal
                    # motion may stop before or after contact, even across a loop seam.
                    first = hit if hit is not None else at
                    if hit is None and height[at - 1] <= height[at]:
                        first = at - 1
                    touch = first
                    if at - first <= after:
                        # Use the first bottom, or the sample already within half a frame
                        # of the plane at the measured descent rate.
                        stop = min(first + after, len(height) - 1)
                        touch = next((i for i in range(first, stop) if height[i] <= near and
                                      (height[i] <= height[i + 1] or height[i] < down[i] / (2 * RATE))), at)
                    if falls[touch] > 0:
                        yield int(touch), float(falls[touch])
                    aloft, hit = False, None
                elif hit is None and height[at] >= -near and slide[at] <= falls[at] and falls[at - 1] > 0:
                    hit = at - 1
        if hit is not None:
            yield int(hit), float(falls[hit])


def _belt(moves: np.ndarray) -> np.ndarray:
    """How the ground goes by under a motion that stays in place. Feet that stand all move with it, and those that swing low
    over it do not, so it is where most of the `moves` [n, 2] lie closest together."""
    if not len(moves):
        return np.zeros(2)
    moves = moves[np.linspace(0, len(moves) - 1, min(len(moves), ENOUGH)).astype(int)]
    apart = np.linalg.norm(moves[:, None] - moves[None], axis=2)
    alike = np.argsort(apart, axis=1)[:, :len(moves) // 3 + 1]
    return moves[alike[np.take_along_axis(apart, alike, axis=1)[:, -1].argmin()]].mean(0)


def _surface(body: Model, node: int, clip: int, seconds: np.ndarray) -> tuple[np.ndarray, float | np.ndarray]:
    """The points [look, point, 3] a foot can stand on, and how high the lowest of them is when the model stands. Joints have
    no sole: for them it is how high each one is."""
    which = body.below(node)
    if not len(which):  # nothing visible hangs on it: its joints say where it is
        joints = sorted(body.branch(node))
        return body.pose(clip, seconds)[0][:, joints, :3, 3], body.pose(None, np.zeros(1))[0][0, joints, 1, 3]
    still = body.placed(None, np.zeros(1), which)[0]
    # Those that lie lowest in one lean of the foot or another.
    turns = np.linspace(0, 2 * np.pi, POINTS // 2, endpoint=False)
    ways = np.concatenate([np.stack([np.cos(turns) * lean, np.full(len(turns), -1.0), np.sin(turns) * lean], 1) for lean in (0.3, 1.0)])
    keep = np.unique(np.r_[still[:, 1].argmin(), (still @ ways.T).argmax(0)])
    return body.placed(clip, seconds, which[keep]), float(still[:, 1].min())


def measured(body: Model, clip: int, loop: bool, feet: dict[str, int]) -> Steps:
    """`feet`: slot -> node."""
    length = body.clips[clip]["length"]
    looks = round(length * RATE)
    if not looks:
        return Steps(length, (), (), ())
    still = body.placed(None, np.zeros(1), body.few)[0] if len(body.points) else body.pose(None, np.zeros(1))[0][0, body.order, :3, 3]
    tall = float(np.ptp(still[:, 1]))
    near, away = NEAR * tall, AWAY * tall
    times = np.minimum(np.arange(looks + 1) / RATE, length)
    levels = dict(zip(FEET[0], ground_at(body.doc.gltf["animations"][clip], times).T))
    surfaces = {slot: _surface(body, node, clip, times) for slot, node in feet.items()}
    ground = np.min([lowest for _, lowest in surfaces.values() if isinstance(lowest, float)], initial=np.inf)
    tracks = {slot: _Foot(points, ground if isinstance(lowest, float) else lowest, levels.get(slot, 0.0))
              for slot, (points, lowest) in surfaces.items()}
    belt = _belt(np.concatenate([foot.on_ground(near) for foot in tracks.values()]))
    rounds: tuple[list[Step], list[Step]] = [], []
    for slot, foot in tracks.items():
        if loop and looks > 1:
            foot.rounds(3)  # the last one only shows how a fall at the end goes on
        for look, speed in foot.touches(near, away, belt):
            number, at = divmod(look, looks) if loop else (0, look)
            if number < 2:
                rounds[number].append(Step(at / RATE, speed, slot))
    first, again = (tuple(sorted(found, key=lambda step: step.seconds)) for found in rounds)
    return Steps(length, first, again, ())


_known: dict[tuple, Steps] = {}


def steps(store, asset: str, clip: int, loop: bool) -> Steps:
    """The steps of a motion of a model of the library. Which bones are its feet says its rig map, its VRM extension or the
    skeleton standard it is saved with; without any of them it is refused with RIG_MAP_REQUIRED."""
    body = model(store, asset)
    if clip >= len(body.clips):
        raise Problem(422, tr("这个模型没有第 {index} 个动作，脚落地的时刻量不出来。", index=clip) if body.clips
                      else tr("这个模型没有动作，脚不会落地。先给它一个动作。"), code="SCENE_NO_CLIP")
    rig = resolve_rig_map(body.doc.gltf, candidate_nodes=body.order, store=store, asset_id=asset, allow_empty=True).slot_map
    legs = [slots for slots in FEET if any(slot in rig for slot in slots)]
    if not legs:
        raise_rig_map_required(asset, FEET[0])
    feet = {slot: rig[slot] for slots in legs for slot in slots if slot in rig}
    key = (asset, clip, loop, tuple(feet.items()))
    found = _known.get(key)
    if found is None:
        found = measured(body, clip, loop, feet)
        if len(_known) >= KNOWN:
            _known.clear()
        _known[key] = found
    return replace(found, missing=tuple(slot for slots in legs for slot in slots if slot not in rig))
