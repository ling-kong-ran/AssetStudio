"""Curves through the keys of a design. Speed is continuous in a key unless the key says otherwise, so a body part does
not stop at every key on its way."""

from __future__ import annotations

import numpy as np

EASES = {
    "smooth": "passes through without a stop when the motion goes on in the same direction, turns round softly otherwise",
    "stop": "comes to rest in this key and leaves it from rest",
    "hit": "gets faster and faster up to this key and stops dead in it",
    "linear": "constant speed to and from this key",
}


def slopes(times, values, eases):
    """(incoming, outgoing) speed in every key. `values` is (keys, size); the ends are at rest unless they are linear."""
    t, v = np.asarray(times, float), np.asarray(values, float)
    count = len(t)
    into, out = np.zeros_like(v), np.zeros_like(v)
    step = np.diff(t)[:, None]
    slope = np.diff(v, axis=0) / np.maximum(step, 1e-6) if count > 1 else np.zeros((0, v.shape[1]))
    for i in range(count):
        before, after = slope[i - 1] if i else None, slope[i] if i < count - 1 else None
        ease = eases[i]
        if ease == "linear":
            into[i], out[i] = 0 if before is None else before, 0 if after is None else after
        elif ease == "hit":
            # Constant acceleration from the preceding key, then an immediate stop. The mean
            # velocity must be the secant. Ending at three times the mean first brakes whenever
            # the preceding velocity is nonzero.
            if before is not None:
                into[i] = 2 * before - out[i - 1]
        elif ease == "smooth" and before is not None and after is not None:
            # The weighted harmonic mean (Fritsch and Butland): never swings past a key, zero where the direction turns.
            left, right = step[i - 1], step[i]
            a, b = 2 * right + left, right + 2 * left
            same = before * after > 0
            safe = np.where(same, before * after, 1)
            speed = np.where(same, (a + b) * safe / np.where(same, a * after + b * before, 1), 0)
            if eases[i + 1] == "hit":
                # A start faster than the mean would require decelerating into the hit.
                speed = np.sign(after) * np.minimum(np.abs(speed), np.abs(after))
            into[i] = out[i] = speed
    return into, out


def weights(u, step):
    """How much start, speed at the start, end and speed at the end count at u in 0..1."""
    u = np.asarray(u, float)[:, None]
    return (1 + 2 * u) * (1 - u) ** 2, u * (1 - u) ** 2 * step, u * u * (3 - 2 * u), u * u * (u - 1) * step


def through(times, values, eases, at, *, into=None, out=None):
    """The curve at the seconds `at`; constant before the first and after the last key. Given speeds replace its own."""
    t, v, at = np.asarray(times, float), np.asarray(values, float), np.asarray(at, float)
    if into is None:
        into, out = slopes(t, v, eases)
    result = np.where(at[:, None] <= t[0], v[0], v[-1])
    for i in range(len(t) - 1):
        here = (at > t[i]) & (at < t[i + 1])
        if here.any():
            step = t[i + 1] - t[i]
            a, da, b, db = weights((at[here] - t[i]) / step, step)
            result[here] = a * v[i] + da * out[i] + b * v[i + 1] + db * into[i + 1]
        result[at == t[i]] = v[i]
    return result


def rise(u):
    """0 to 1, at rest at both ends."""
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def soften(values, frames=1.0, *, envelope=False):
    """Blur the series, or take its upper envelope when each value is a required clearance."""
    reach = int(np.ceil(3 * frames))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / frames) ** 2)
    padded = np.pad(np.asarray(values, float), reach, mode="edge")
    if envelope:
        return np.max(np.lib.stride_tricks.sliding_window_view(padded, len(kernel)) * kernel, axis=1)
    return np.convolve(padded, kernel / kernel.sum(), mode="valid")
