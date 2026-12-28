"""Arms, hands and legs that reach for a place. Everything takes all frames at once."""

from __future__ import annotations

import functools

import numpy as np

from . import curves
from .rig import ID, PLACE, STEP, X, Y, Z, Motion, about, across, between, between_degrees, dot, frame, inv, mix, mul, rot, turned, unit

SIDES = {"left": 1.0, "right": -1.0}
STAND = np.array([0.0, -0.02, 0.0])  # the hips of a relaxed standing body: soft knees
HANG = np.array([0.27, 0.80, 0.07])  # its left hand
ANKLE = PLACE["LeftFoot"][1]  # above the sole
# From the point of the sole under the ankle.
BALL = np.array([0, PLACE["LeftToeBase"][1], PLACE["LeftToeBase"][2] - PLACE["LeftFoot"][2]])
HEEL = np.array([0, 0, -0.045])
WRIST = 50.0  # degrees a hand bends easily against the forearm; it ends 15 degrees further
PALM = (0.085, 0.03)  # the middle of a closed hand: from the wrist along the fingers, and out of the palm
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
RELAXED = (0.2, 0.22, 0.27, 0.32, 0.37)
# Degrees of a closed finger, added up joint by joint.
CURL = np.cumsum((78.0, 77.0, 76.0))
# The left thumb of a closed fist against the hand, joint by joint, taken from the library's clips.
THUMB = unit(np.array([[0.062, 0.074, -0.038, 0.995], [0.192, 0.248, -0.021, 0.949], [0.471, 0.742, 0.016, 0.477]]))


def names_of(side: str) -> dict[str, str]:
    start = "Left" if side == "left" else "Right"
    return {part: start + part for part in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot", "ToeBase")}


def _bone(joint):
    """Length and rest direction of the bone that ends in a joint."""
    return float(np.linalg.norm(STEP[joint])), unit(STEP[joint])


def leg_length(side: str) -> float:
    names = names_of(side)
    return _bone(names["LowerLeg"])[0] + _bone(names["Foot"])[0]


def bend_offset(way, toward, near, upper, lower):
    """From shoulder/hip to elbow/knee, given a reachable distance, unit direction and bend plane."""
    along = (upper ** 2 + near ** 2 - lower ** 2) / (2 * near)
    out = np.sqrt(np.maximum(upper ** 2 - along ** 2, 0))
    return way * along + across(toward, way) * out


def _bend(root, target, upper, lower, toward, give, rest):
    """The middle and end of two bones from `root` to `target`, bent `toward` a direction. The last bit
    of the way is slowed down (`give`), or a limb that gets straight would snap."""
    way = target - root
    far = np.linalg.norm(way, axis=1, keepdims=True)
    # At a fully folded target the line has no direction. Keep the rest axis in the parent's frame so
    # the bones retain their lengths and the distance to this unreachable point can still be measured.
    way, whole = unit(np.where(far > 1e-9, way, rest)), upper + lower
    soft, hard = whole * give, whole * 0.9995
    near = np.where(far > soft, soft + (hard - soft) * (1 - np.exp(-np.maximum(far - soft, 0) / (hard - soft))),
                    np.maximum(far, abs(upper - lower) + 0.02))
    return root + bend_offset(way, toward, near, upper, lower), root + way * near


# ---------------------------------------------------------------- arms
def _collar(side, chest, way, far):
    """The collar bone goes along with the arm: up when the arm is lifted, forward when it reaches out in front."""
    s, local = SIDES[side], rot(inv(chest), way)
    lifted = np.degrees(np.arccos(np.clip(-local[:, 1], -1, 1)))
    up = 30 * curves.rise((lifted - 40) / 140)
    front = 14 * local[:, 2] * curves.rise((far - 0.75) / 0.25) + 12 * np.clip(-s * local[:, 0], 0, 1)
    return mul(chest, mul(about(Z, s * up), about(Y, -s * front)))


def _elbow(side, chest, way, swivel):
    """Where the elbow points: down while the hand is in front, back while the arm hangs, and `swivel` degrees outward.
    It is carried along from an arm that reaches forward, so it only turns over behind the back."""
    s = SIDES[side]
    ahead = unit(np.array([0.35 * s, -0.35, 0.87]))
    down = across(np.array([0.3 * s, -1.0, -0.05]), ahead)
    return rot(about(way, s * swivel), rot(chest, rot(between(ahead, rot(inv(chest), way)), down)))


def _steady(direction, alignment):
    """As two axes become parallel, a projected direction loses leverage. Share that fraction
    of the free rotation with adjacent frames, retaining the original endpoints."""
    out = direction.copy()
    out[1:-1] += alignment[1:-1] ** 2 * (direction[:-2] + direction[2:]) / 2
    # Opposing neighbours can cancel the centre exactly. Its own axis is still defined.
    return np.where(np.linalg.norm(out, axis=1, keepdims=True) > 1e-9, out, direction)


def _hand(fore, easy, thumb, fingers, palm_offset):
    """Directions of fingers and thumb, and the degrees the hand stays off the wanted ones because no wrist bends that far.
    Without a wanted direction of the fingers they follow the forearm as well as the thumb lets them."""
    up = unit(thumb(easy))
    along = np.abs(dot(fore, up))
    # When the thumb points along the forearm, projecting the forearm alone can flip the fingers on
    # each iteration as the wrist passes the thumb axis. Gradually project the longer elbow-to-grip
    # line instead. Only if that too is parallel is its direction in the palm plane undefined.
    guide = fore + curves.rise(along) * palm_offset
    level = np.where(np.linalg.norm(np.cross(guide, up), axis=1, keepdims=True) > 1e-9,
                     across(guide, up), rot(between(easy, up), fore))
    # Only the free direction is smoothed. Explicit finger keys still supply their own values.
    ahead = across(fingers(across(_steady(level, along), up)), up)
    bent = between_degrees(ahead, fore)
    off = np.where(bent > WRIST, bent - WRIST - 15 * (1 - np.exp(-np.maximum(bent - WRIST, 0) / 15)), 0)
    axis = np.cross(ahead, fore)
    # If the fingers point straight back along the forearm, use the hand's own normal.
    # A zero rotation axis would leave that impossible pose in place despite reporting a limit.
    axis = np.where(np.linalg.norm(axis, axis=1, keepdims=True) > 1e-9, axis, np.cross(ahead, up))
    back = about(unit(axis), off)
    return rot(back, ahead), rot(back, up), off


def arm(side, chest, chest_at, grip, swivel, thumb, fingers):
    """Turns of collar bone, arm and hand with the middle of the closed hand at `grip`; the metres it falls short; the
    degrees the hand stays off its direction. `thumb` and `fingers` take the direction the relaxed hand would have,
    (frames, 3), and return the wanted one."""
    names, s = names_of(side), SIDES[side]
    upper, rest_upper = _bone(names["LowerArm"])
    lower, rest_lower = _bone(names["Hand"])
    base = chest_at + rot(chest, STEP[names["Shoulder"]])
    wrist, shoulder = grip, base + rot(chest, STEP[names["UpperArm"]])
    for iteration in range(8):
        way = wrist - shoulder
        collar = _collar(side, chest, unit(way), np.linalg.norm(way, axis=1) / (upper + lower))
        shoulder = base + rot(collar, STEP[names["UpperArm"]])
        out = _elbow(side, chest, unit(wrist - shoulder), swivel)
        elbow, end = _bend(shoulder, wrist, upper, lower, out, 0.96, rot(collar, rest_upper))
        above, fore = unit(elbow - shoulder), unit(end - elbow)
        easy = across(-out, fore)
        ahead, up, off = _hand(fore, easy, thumb, fingers, (grip - end) / lower)
        wanted = grip - ahead * PALM[0] + np.cross(up, ahead) * (s * PALM[1])
        # After the hand and collar have both moved, damp the coupled iteration. In a folded arm
        # a small change at the wrist can otherwise send the next estimate to the opposite side.
        wrist = wanted if iteration < 2 else (wrist + wanted) / 2
    # The palm offset is identical at the solved and requested wrists. Their distance includes
    # incomplete convergence and both ends of the reachable interval, even at full flexion.
    short = np.linalg.norm(end - wanted, axis=1)
    # Leave part of the twist at the wrist. Scaling the signed angle itself
    # would make the forearm snap back whenever the hand passed ±180°.
    # A sine remainder keeps the same 60% response to small turns and is
    # continuous over any number of turns, including across a loop seam.
    # Undo wrist flexion before reading the twist. A thumb along the forearm by itself
    # carries no roll information, but the hand's two axes do.
    level = rot(between(ahead, fore), up)
    sine = dot(np.cross(easy, level), fore)[:, 0]
    twist = np.arctan2(sine, dot(easy, level)[:, 0])
    roll = np.degrees(twist - .4 * sine)
    rolled = _steady(rot(about(fore, roll), easy), dot(fore, up))
    return {
        names["Shoulder"]: collar,
        names["UpperArm"]: mul(frame(above, across(out, above)), inv(frame(rest_upper, -Z))),
        names["LowerArm"]: mul(frame(fore, rolled), inv(frame(rest_lower, Z))),
        names["Hand"]: mul(frame(ahead, up), inv(frame(X * s, Z))),
    }, short, off


def curled(side, curls):
    """Turns of the fingers against the hand. `curls`: (frames, 5), thumb first, 0 straight and 1 closed."""
    s, turns = SIDES[side], {}
    for i, name in enumerate(FINGERS):
        for joint in range(3):
            turns[f"{name}_{joint + 1:02d}_{side[0]}"] = (
                mix(np.broadcast_to(ID, (len(curls), 4)), THUMB[joint] * np.array([1.0, s, s, 1.0]), curls[:, i])
                if name == "thumb" else about(np.array([0, 0, -s]), curls[:, i] * CURL[joint]))
    return turns


# ---------------------------------------------------------------- legs
def leg(side, hips, hips_at, ankle, foot, toe, knee, kept=None):
    """Turns of the leg with its ankle in place and the knee towards `knee`, and the metres it falls short. `kept`: turns
    of thigh and shin in a clip and how much (frames,) they hold: the bones then only swing to where they have to point."""
    names = names_of(side)
    upper, rest_upper = _bone(names["LowerLeg"])
    lower, rest_lower = _bone(names["Foot"])
    root, give = hips_at + rot(hips, STEP[names["UpperLeg"]]), 0.985
    if kept:  # a leg that was straighter in the clip may be so again
        thigh, shin, weight = kept
        stretched = np.linalg.norm(rot(thigh, STEP[names["LowerLeg"]]) + rot(shin, STEP[names["Foot"]]), axis=1) / (upper + lower)
        give = np.clip(np.where(weight > 0.999, stretched, 0), give, 0.9994)[:, None]
    middle, end = _bend(root, ankle, upper, lower, knee, give, rot(hips, rest_upper))
    short = np.linalg.norm(end - ankle, axis=1)
    thigh, shin = unit(middle - root), unit(end - middle)
    front = across(knee, unit(end - root))
    turns = [mul(frame(way, across(front, way)), inv(frame(rest, Z))) for way, rest in ((thigh, rest_upper), (shin, rest_lower))]
    if kept:
        *clip, weight = kept
        turns = [mix(turn, mul(between(rot(own, rest), way), own), weight)
                 for turn, own, way, rest in zip(turns, clip, (thigh, shin), (rest_upper, rest_lower))]
    return {names["UpperLeg"]: turns[0], names["LowerLeg"]: turns[1], names["Foot"]: foot, names["ToeBase"]: toe}, short


def knee_way(motion, side):
    """Where the knee of every frame points: away from the line between hip and ankle, or with the shin while the leg is straight."""
    names = names_of(side)
    at = motion.places((names["UpperLeg"], names["LowerLeg"], names["Foot"]))
    root, middle, end = (at[names[part]] for part in ("UpperLeg", "LowerLeg", "Foot"))
    line = unit(end - root)
    out = (middle - root) - line * dot(middle - root, line)
    return out + rot(motion.turn(names["LowerLeg"]), Z) * np.maximum(0.03 - np.linalg.norm(out, axis=1, keepdims=True), 0)


def on_ground(at, yaw, pitch):
    """The ankle of a foot that touches the ground: with its heel up it stands on the ball, with its toes up on the heel."""
    pivot = np.where((pitch >= 0)[:, None], BALL, HEEL)
    return at + rot(turned(np.stack([0 * yaw, yaw, 0 * yaw], -1)), pivot + rot(about(X, pitch), Y * ANKLE - pivot))


def heel_up(root, at, yaw, least, length):
    """At least `least`, or as many degrees as the heel has to come up for the leg to be long enough."""
    steps, rows = np.arange(0, 71, 5.0), np.arange(len(at))
    far = np.stack([np.linalg.norm(root - on_ground(at, yaw, np.full(len(at), step)), axis=1) for step in steps])
    limit = length * 0.985
    enough = far <= limit
    first = np.where(enough.any(0), enough.argmax(0), len(steps) - 1)
    before = far[np.maximum(first - 1, 0), rows]
    part = np.clip((before - limit) / np.maximum(before - far[first, rows], 1e-6), 0, 1)
    need = np.where(first > 0, steps[first] - 5 + 5 * part, 0)
    return np.maximum(least, np.maximum(need, curves.soften(need)))


@functools.cache
def standing() -> Motion:
    """A relaxed standing body, one frame."""
    chest, turns = ID[None], {name: ID[None] for name in ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftFoot", "RightFoot",
                                                          "LeftToeBase", "RightToeBase", "LeftLowerLeg", "RightLowerLeg")}
    for side, s in SIDES.items():
        limb, _, _ = arm(side, chest, PLACE["Spine2"][None] + STAND, HANG[None] * np.array([s, 1, 1]), np.zeros(1),
                         lambda natural: natural, lambda natural: natural)
        turns.update(limb)
        hand = limb[names_of(side)["Hand"]]
        turns.update({name: mul(hand, turn) for name, turn in curled(side, np.array([RELAXED])).items()})
    return Motion(turns, PLACE["Hips"][None] + STAND)
