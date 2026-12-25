"""The rule by which pose keys change a clip.

A key holds the pose of one joint at one frame. What it changes there is a correction on top of the motion. Between two keys
of a joint the correction of the first runs into that of the second, the shorter way round; where no other key follows, it
fades out over the reach of the key. The first and the last frame of a loop are the same moment. `src/motion/poseKeys.ts` is
the same rule for the stage; both are held to `tests/motion-keys.json`."""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np


class Mark(NamedTuple):
    """Where a key lies, and over how many frames it fades out on a side that has no other key. A side without a number
    fades up to the end of the clip."""
    frame: int
    ease: str = "smooth"
    before: int | None = None
    after: int | None = None


def ease(u: float, mode: str) -> float:
    return u * u * (3.0 - 2.0 * u) if mode == "smooth" else u


def _fade(distance: float, room: float, mode: str) -> float:
    if distance == 0:
        return 1.0
    return ease(1.0 - distance / room, mode) if distance < room else 0.0


def _run_together(marks: Sequence[Mark], left: int, right: int, last: int) -> bool:
    """Whether the correction of one mark runs into that of the next, and does not fade out before it. Over the seam of a loop
    it does so only where both reach that far."""
    if left < right:
        return True
    at, to = marks[left].frame, marks[right].frame
    after, before = marks[left].after, marks[right].before
    return min((last - at or last) if after is None else after, (to or last) if before is None else before) >= to + last - at


def influence(marks: Sequence[Mark], last: int, loop: bool, frame: float) -> list[tuple[int, float]]:
    """(index of the mark, weight) of what acts at `frame`: at most the key before it and the one after it.

    `marks` are in the order of their frames, one per frame; `last` is the last frame of the clip. Between two keys the ease
    of the first one counts; `step` holds its key. In a clip that loops, a reach given in frames runs over the seam, and a key
    on the first or the last frame lies on both."""
    if not marks:
        return []
    line = [(mark.frame, index) for index, mark in enumerate(marks)]
    first, final = marks[0], marks[-1]
    if loop and (final.after is not None or final.frame == last) and final.frame - last < first.frame:
        line.insert(0, (final.frame - last, len(marks) - 1))
    if loop and (first.before is not None or first.frame == 0) and first.frame + last > final.frame:
        line.append((first.frame + last, 0))
    left = next((row for row in reversed(line) if row[0] <= frame), None)
    right = next((row for row in line if row[0] > frame), None)
    neighbours = first.frame <= frame < final.frame
    # The most a key can reach: to the next one, or in a loop from the last one over the seam to the first.
    gap = right[0] - left[0] if neighbours else first.frame + last - final.frame if loop else float("inf")
    found = []
    if left:
        at, index = left
        mark = marks[index]
        room = gap if neighbours else min(last - at if mark.after is None else mark.after, gap)
        if mark.ease != "step":
            found.append((index, _fade(frame - at, room, mark.ease)))
        elif neighbours or mark.after is None or frame == at or frame - at < room:
            return [(index, 1.0)]
    if right:
        at, index = right
        mark = marks[index]
        mode = marks[left[1]].ease if left and _run_together(marks, left[1], index, last) else mark.ease
        room = gap if neighbours else min(at if mark.before is None else mark.before, gap)
        if mode != "step":
            found.append((index, _fade(at - frame, room, mode)))
    return [(index, weight) for index, weight in found if weight > 0]


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _turn_of(q: np.ndarray) -> np.ndarray:
    """The shorter way of a rotation, as its axis times its angle."""
    q = q if q[3] >= 0 else -q
    length = float(np.linalg.norm(q[:3]))
    return q[:3] * (2.0 if length < 1e-9 else 2.0 * np.arctan2(length, q[3]) / length)


def _nearest(turn: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The same rotation as `turn`, from the side that is nearer to `other`."""
    angle = float(np.linalg.norm(turn))
    round_ = turn if angle < 1e-9 else turn * (1 - 2 * np.pi / angle)
    return round_ if np.linalg.norm(round_ - other) < np.linalg.norm(turn - other) else turn


def _rotation_of(turn: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(turn))
    return np.append(turn * (0.5 if angle < 1e-9 else np.sin(angle / 2) / angle), np.cos(angle / 2))


def laid_on(motion: np.ndarray, marks: Sequence[Mark], poses: Sequence[Sequence[float]], loop: bool) -> np.ndarray:
    """The track of a joint, one row per frame, with keys on it: quaternions (x, y, z, w) or places, as its rows are."""
    last, turning = len(motion) - 1, motion.shape[1] == 4
    out = np.array(motion, dtype=np.float64)
    exact, corrections = {}, []
    for mark, pose in zip(marks, poses):
        there, pose = out[mark.frame].copy(), np.asarray(pose, dtype=np.float64)
        if turning:
            pose = pose / np.linalg.norm(pose)
        exact[mark.frame] = pose
        corrections.append(_turn_of(_product(there * (-1, -1, -1, 1) / (there @ there), pose)) if turning else pose - there)
    for frame in range(len(out)):
        if frame in exact:
            out[frame] = exact[frame]
            continue
        acting = influence(marks, last, loop, frame)
        if acting:
            turns = [corrections[index] for index, _ in acting]
            if turning and len(acting) == 2 and _run_together(marks, acting[0][0], acting[1][0], last):
                turns[1] = _nearest(turns[1], turns[0])
            change = sum(weight * turn for (_, weight), turn in zip(acting, turns))
            out[frame] = _product(out[frame], _rotation_of(change)) if turning else out[frame] + change
    return out
