"""The body: its skeleton, forward kinematics, and motions as clips.

A pose holds for every joint how far it has turned in the world from the rest pose, in which the arms point sideways.
A joint that does nothing of its own then has the turn of its parent. Every function takes all frames at once: vectors
are (frames, 3), rotations (frames, 4) as x, y, z, w.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import glb_file, motion_doc
from .skeleton import JOINTS, STANDARD

FPS = 30
NAMES = tuple(name for name, *_ in JOINTS)
PARENT = {name: JOINTS[up][0] if up is not None else None for name, up, *_ in JOINTS}
ID = np.array([0.0, 0.0, 0.0, 1.0])
X, Y, Z = np.eye(3)


# ---------------------------------------------------------------- vectors and rotations
def frame_index(seconds):
    """Nearest stage frame, with an exact half-frame rounded up as on the timeline."""
    return int(np.floor(seconds * FPS + .5))


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def dot(a, b):
    return np.sum(np.asarray(a, float) * np.asarray(b, float), axis=-1, keepdims=True)


def across(v, axis):
    """The part of v at a right angle to a unit axis, as a unit vector."""
    return unit(v - axis * dot(v, axis))


def mul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a, float), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def inv(q):
    return np.asarray(q, float) * np.array([-1.0, -1.0, -1.0, 1.0])


def rot(q, v):
    q, v = np.asarray(q, float), np.asarray(v, float)
    xyz = q[..., :3]
    t = 2 * np.cross(xyz, v)
    return v + q[..., 3:] * t + np.cross(xyz, t)


def about(axis, degrees):
    half = np.radians(np.asarray(degrees, float))[..., None] / 2
    turned = np.asarray(axis, float) * np.sin(half)
    return np.concatenate([turned, np.broadcast_to(np.cos(half), (*turned.shape[:-1], 1))], axis=-1)


def between(a, b):
    """The shortest turn that brings direction a to direction b."""
    a, b = np.broadcast_arrays(unit(a), unit(b))
    w = 1 + dot(a, b)
    side = np.where(np.abs(a[..., :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    q = np.where(w > 1e-6, np.concatenate([np.cross(a, b), w], axis=-1),
                 np.concatenate([np.cross(a, side), np.zeros_like(w)], axis=-1))
    return unit(q)


def mix(a, b, weight):
    """From rotation a (weight 0) to b (weight 1) by the shorter way."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    w = np.asarray(weight, float)
    w = w[..., None] if w.ndim == a.ndim - 1 else w
    cos = dot(a, b)
    b, cos = np.where(cos < 0, -b, b), np.clip(np.abs(cos), 0, 1)
    angle = np.arccos(cos)
    sine = np.sin(angle)
    near = sine < 1e-5
    safe = np.where(near, 1, sine)
    return unit(np.where(near, a + (b - a) * w, (a * np.sin((1 - w) * angle) + b * np.sin(w * angle)) / safe))


def from_axes(x, y, z):
    """The rotation whose columns are three unit vectors at right angles."""
    m = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    d0, d1, d2 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    # Four ways to read the quaternion; the one with the largest divisor is exact.
    all_ = np.stack([
        np.stack([1 + d0 - d1 - d2, m[..., 1, 0] + m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] - m[..., 1, 2]], -1),
        np.stack([m[..., 1, 0] + m[..., 0, 1], 1 - d0 + d1 - d2, m[..., 2, 1] + m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0]], -1),
        np.stack([m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] + m[..., 1, 2], 1 - d0 - d1 + d2, m[..., 1, 0] - m[..., 0, 1]], -1),
        np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1], 1 + d0 + d1 + d2], -1),
    ], axis=-2)
    best = np.argmax(np.stack([d0 - d1 - d2, d1 - d0 - d2, d2 - d0 - d1, d0 + d1 + d2], -1), axis=-1)
    return unit(np.take_along_axis(all_, best[..., None, None], axis=-2)[..., 0, :])


def frame(first, second):
    """A rotation from a main direction and one roughly at a right angle to it."""
    first = unit(first)
    second = across(second, first)
    return from_axes(first, second, np.cross(first, second))


def turned(turn):
    """Rotation of [forward, left, side] degrees: first tilts, then bends forward, then turns to the left."""
    turn = np.asarray(turn, float)
    return mul(mul(about(Y, turn[..., 1]), about(X, turn[..., 0])), about(Z, -turn[..., 2]))


def angle(a, b):
    """Degrees between two rotations."""
    return np.degrees(2 * np.arccos(np.clip(np.abs(dot(a, b))[..., 0], 0, 1)))


def between_degrees(a, b):
    return np.degrees(np.arccos(np.clip(dot(unit(a), unit(b))[..., 0], -1, 1)))


# ---------------------------------------------------------------- the rest pose
def _rest():
    place, turn = {}, {}
    for name, _, t, q in JOINTS:
        up = PARENT[name]
        turn[name] = unit(np.array(q, float)) if up is None else mul(turn[up], unit(np.array(q, float)))
        place[name] = np.array(t, float) if up is None else place[up] + rot(turn[up], np.array(t, float))
    return place, turn


PLACE, TURN = _rest()
# From each joint's parent to it, in the rest pose.
STEP = {name: PLACE[name] - PLACE[PARENT[name]] if PARENT[name] else PLACE[name] for name in NAMES}


@dataclass
class Motion:
    """`turns`: joint to (frames, 4), how far it has turned from the rest pose; `hips`: (frames, 3) in metres."""

    turns: dict[str, np.ndarray]
    hips: np.ndarray
    ground: dict[str, np.ndarray] = field(default_factory=dict)  # Per foot: metres above the rest floor.

    @property
    def frames(self) -> int:
        return len(self.hips)

    def turn(self, name: str) -> np.ndarray:
        while name not in self.turns:
            if PARENT[name] is None:
                return np.tile(ID, (self.frames, 1))
            name = PARENT[name]
        return self.turns[name]

    def places(self, names=NAMES) -> dict[str, np.ndarray]:
        """Where the joints are."""
        out = {"Hips": self.hips}

        def of(name):
            if name not in out:
                up = PARENT[name]
                out[name] = np.zeros_like(self.hips) if up is None else of(up) + rot(self.turn(up), STEP[name])
            return out[name]

        return {name: of(name) for name in names}


# ---------------------------------------------------------------- clips
def library_indices(nodes: list[dict]) -> dict[str, int]:
    """The library's explicit joint names must each correspond to a single node."""
    index = {}
    for i, node in enumerate(nodes):
        name = node.get("name")
        if name in PARENT:
            if name in index:
                raise ValueError(f"library skeleton joint {name!r} corresponds to nodes {index[name]} and {i}")
            index[name] = i
    missing = [name for name in NAMES if name not in index]
    if missing:
        raise ValueError(f"not on the library's skeleton: {', '.join(missing)}")
    return index


def read_clip(glb: bytes) -> Motion:
    """A clip on the library's skeleton, sampled at FPS."""
    from .. import motion_edit

    clip = motion_edit._SampledClip(motion_edit._load_glb(glb), 0, FPS, skeleton_standard=STANDARD)
    index = library_indices(clip.nodes)
    world, place = {}, {}
    for name in NAMES:
        up, node = PARENT[name], index[name]
        turn, step = unit(clip.track(node, "rotation")), np.asarray(clip.track(node, "translation"), float)
        world[name] = turn if up is None else mul(world[up], turn)
        place[name] = step if up is None else place[up] + rot(world[up], step)
    levels = motion_doc.ground_at(clip.anim, clip.times)
    return Motion({name: mul(world[name], inv(TURN[name])) for name in NAMES[1:]}, place["Hips"],
                  {"left": levels[:, 0], "right": levels[:, 1]})


def write_clip(motion: Motion, name: str, *, extras: dict | None = None, loop: bool | None = None) -> bytes:
    """GLB 2.0 with the skeleton as a skin and one animation, like the clips of the library."""
    blob, accessors, views = bytearray(), [], []

    def add(values, kind):
        values = np.asarray(values, np.float32)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": values.nbytes})
        entry = {"bufferView": len(views) - 1, "componentType": 5126, "count": len(values), "type": kind}
        if kind == "SCALAR":
            entry.update(min=[float(values.min())], max=[float(values.max())])
        accessors.append(entry)
        blob.extend(values.tobytes())
        return len(accessors) - 1

    nodes = []
    for i, (joint, _, t, q) in enumerate(JOINTS):
        children = [k for k, row in enumerate(JOINTS) if row[1] == i]
        nodes.append({"name": joint, "translation": list(map(float, t)), "rotation": list(map(float, unit(np.array(q, float)))),
                      **({"children": children} if children else {})})
    binds = np.tile(np.eye(4), (len(NAMES), 1, 1))
    for i, joint in enumerate(NAMES):
        back = inv(TURN[joint])
        # Columns, as GLTF stores a matrix.
        binds[i, :3, :3], binds[i, 3, :3] = rot(np.tile(back, (3, 1)), np.eye(3)), -rot(back, PLACE[joint])
    binds = add(binds.reshape(-1, 16), "MAT4")
    seconds = np.arange(motion.frames) / FPS
    times = add(seconds, "SCALAR")
    channels, samplers = [], []
    for i, joint in enumerate(NAMES[1:], 1):
        world, up = mul(motion.turn(joint), TURN[joint]), mul(motion.turn(PARENT[joint]), TURN[PARENT[joint]])
        local = unit(mul(inv(up), world))
        # Neighbouring keys on the same side, or a player that interpolates turns the long way round.
        flip = np.cumprod(np.where(np.r_[1.0, np.sum(local[1:] * local[:-1], axis=1)] < 0, -1.0, 1.0))
        samplers.append({"input": times, "output": add(local * flip[:, None], "VEC4"), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": "rotation"}})
    samplers.append({"input": times, "output": add(motion.hips, "VEC3"), "interpolation": "LINEAR"})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": 1, "path": "translation"}})
    doc = {"asset": {"version": "2.0", "generator": "AssetStudio", **({"extras": extras} if extras else {})},
           "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
           "skins": [{"name": "Armature", "skeleton": 0, "joints": list(range(len(NAMES))), "inverseBindMatrices": binds}], "accessors": accessors, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}], "animations": [{"name": name, "channels": channels, "samplers": samplers}]}
    animation = doc["animations"][0]
    motion_doc.write_loop(animation, loop)
    if motion.ground:
        motion_doc.write_ground(animation, seconds, np.column_stack([motion.ground["left"], motion.ground["right"]]))
    return glb_file.dump(doc, blob)
