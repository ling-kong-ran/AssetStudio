"""Curves, tracks, gradients and seeded randomness of a design."""

from __future__ import annotations

import colorsys
import hashlib

import numpy as np


def rng(seed: int, *names) -> np.random.Generator:
    """An independent stream per use: adding a layer never changes the look of another one."""
    raw = hashlib.sha256("/".join([str(seed), *map(str, names)]).encode()).digest()
    return np.random.default_rng(int.from_bytes(raw[:8], "little"))


def curve(value, t):
    t = np.clip(np.asarray(t, float), 0, 1)
    if not isinstance(value, list):
        return np.full(t.shape, float(value))
    return np.interp(t, [k[0] for k in value], [k[1] for k in value])


def times(value) -> list[float]:
    """Where a curve, a track or a gradient has its keys."""
    return [k[0] for k in value] if isinstance(value, list) and value and isinstance(value[0], list) else []


def places(n, *values) -> np.ndarray:
    """`n` moments from 0 to 1 to keep these curves by: spread evenly, except that every key of them is one. Without any of the keys
    when there are more of them than moments."""
    even = np.linspace(0, 1, n)
    keys = np.unique(np.concatenate([[], *map(times, values)]))
    free = np.ones(n, bool)
    free[[0, -1]] = False
    own = []
    for key in keys:
        if np.abs(even - key).min() < 1e-9:
            free[np.abs(even - key).argmin()] = False
        else:
            own.append(key)
    if len(own) > free.sum():
        return even
    left = even.copy()
    for key in own:
        i = np.flatnonzero(free)[np.abs(even[free] - key).argmin()]
        left[i], free[i] = key, False
    return np.sort(left)


def kept(value, at, sample):
    """`sample(value, moments)` at the moments `at`, for who draws straight lines between them. A key that lies between two of them and would
    be cut off is put on the nearer one. Also whether every key can still be told apart then."""
    out, keys = sample(value, at), times(value)
    true = sample(value, keys) if keys else out[:0]
    taken, whole = {}, True
    for key, own in zip(keys, true):
        i = int(np.abs(at - key).argmin())
        lost = float(np.abs(own - np.array([np.interp(key, at, line) for line in np.reshape(out, (len(at), -1)).T]).reshape(np.shape(own))).max())
        if lost <= 0.02 * float(np.ptp(np.r_[true, out], axis=0).max()):
            taken.setdefault(i, 0.0)
        elif lost > taken.get(i, 0.0):
            whole, taken[i], out[i] = whole and i not in taken, lost, own
        else:
            whole = False
    return out, whole


def highest(value) -> float:
    """Of a curve, wherever its keys are."""
    return max(k[1] for k in value) if isinstance(value, list) else value


def _ease(name, u):
    if name == "in":
        return u * u
    if name == "out":
        return 1 - (1 - u) ** 2
    if name == "smooth":
        return u * u * (3 - 2 * u)
    if name == "hold":
        return np.where(u >= 1, 1.0, 0.0)
    return u


def track(value, t, size):
    """(len(t), size). A key's third entry is the easing of the segment that ends at it."""
    t = np.clip(np.atleast_1d(np.asarray(t, float)), 0, 1)
    fixed = not isinstance(value, list) or (size > 1 and not isinstance(value[0], list))
    if fixed:
        return np.tile(np.reshape(np.asarray(value, float), (1, size)), (len(t), 1))
    at = np.array([k[0] for k in value], float)
    v = np.array([np.reshape(k[1], size) for k in value], float)
    out = np.tile(v[0], (len(t), 1))
    for i in range(1, len(at)):
        inside = t >= at[i - 1]
        u = np.clip((t[inside] - at[i - 1]) / (at[i] - at[i - 1]), 0, 1)
        u = _ease(value[i][2] if len(value[i]) > 2 else "linear", u)
        out[inside] = v[i - 1] + (v[i] - v[i - 1]) * u[:, None]
    return out


def linear(color: str) -> np.ndarray:
    return from_srgb(np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255)


def from_srgb(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def gradient(keys, t, recolor=None):
    """Linear light RGB at t. Mixing happens in linear light, as the players blend."""
    t = np.clip(np.asarray(t, float), 0, 1)
    c = np.array([linear(recolor(k[1]) if recolor else k[1]) for k in keys])
    at = [k[0] for k in keys]
    return np.stack([np.interp(t, at, c[:, i]) for i in range(3)], -1)


def recolorer(source: str, target: str | None):
    """Turn every colour of a design by the hue between its key colour and the one picked for the scene item.
    Greys stay grey; lightness is untouched, so a white hot core stays white."""
    if target is None or source.lower() == target.lower():
        return None

    def hsv(c):
        return colorsys.rgb_to_hsv(*(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)))

    a, b = hsv(source), hsv(target)
    if a[1] < 0.02:
        return None
    turn, gain = b[0] - a[0], b[1] / a[1]

    def apply(color):
        h, s, v = hsv(color)
        r = colorsys.hsv_to_rgb((h + turn) % 1, min(1.0, s * gain), v)
        return "#" + "".join(f"{round(x * 255):02x}" for x in r)

    return apply


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], -1)


def quat_axis(axis, angle):
    axis = np.asarray(axis, float)
    half = np.asarray(angle, float)[..., None] / 2
    return np.concatenate([axis * np.sin(half), np.cos(half)], -1)


def quat_euler(degrees):
    """Ry(yaw) Rx(pitch) Rz(roll) of (..., 3) pitch, yaw, roll."""
    r = np.radians(np.asarray(degrees, float))
    x, y, z = (quat_axis(np.eye(3)[i], r[..., i]) for i in range(3))
    return quat_mul(quat_mul(y, x), z)


def rotate(q, v):
    u, w = q[..., :3], q[..., 3:]
    v = np.asarray(v, float)
    c = np.cross(u, v)
    return v + 2 * (w * c + np.cross(u, c))


def quat_up_to(direction):
    """Shortest turn from +Y to each unit direction."""
    d = np.asarray(direction, float)
    q = np.stack([d[..., 2], np.zeros(d.shape[:-1]), -d[..., 0], 1 + d[..., 1]], -1)
    down = d[..., 1] < -0.99999
    q[down] = (1, 0, 0, 0)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def swirl(p, scale, streams):
    """Divergence free acceleration field, built from the curls of a few plane waves."""
    out = np.zeros_like(p)
    for k, a, phase in streams:
        arg = p @ k * (2 * np.pi / scale) + phase
        out += np.cross(k, a) * np.cos(arg)[..., None]
    return out


def swirl_streams(gen):
    streams = []
    for octave in (1, 1, 1, 2.1, 2.1, 4.3):
        k = gen.normal(size=3)
        k /= np.linalg.norm(k)
        a = gen.normal(size=3)
        a -= k * (a @ k)
        a /= np.linalg.norm(a)
        streams.append((k * octave, a / octave, gen.uniform(0, 2 * np.pi)))
    return streams
