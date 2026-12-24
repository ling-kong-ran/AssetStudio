"""The place a sound is heard in, as the answer it gives to a single click."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .files import RATE
from .sources import DECAY

ROOM = 7  # one room for all takes and all sounds: only the numbers of `space` change it
OCTAVES = 31.25 * 2.0 ** np.arange(10)


def answer(space: dict) -> np.ndarray:
    """(samples, 2) with the energy of a click: some first walls, then ever denser echo in which the high tones die first."""
    rng = np.random.default_rng(ROOM)
    early, count = space["early"] / 1000, int(RATE * (space["seconds"] * 1.05 + space["early"] / 1000)) + 1
    t = np.arange(count) / RATE
    first = int(early * RATE)
    rush, tail = rng.standard_normal((count, 2)), np.zeros((count, 2))
    for freq in OCTAVES:
        falls = space["seconds"] / (1 + (freq / space["damping"]) ** 2)
        band = signal.sosfilt(signal.butter(1, [freq / 2 ** 0.5, min(freq * 2 ** 0.5, 0.49 * RATE)], "bandpass", fs=RATE, output="sos"), rush, axis=0)
        tail += band * np.exp(-DECAY / falls * np.maximum(0.0, t - early))[:, None]
    # The walls answer one by one before their echoes run together.
    tail *= np.clip((t - early) / (early + 0.01), 0, 1)[:, None] ** 2
    tail /= np.sqrt(np.sum(tail ** 2, axis=0)) + 1e-12
    walls = np.zeros((count, 2))
    for i in range(8):
        at = first + int((early + 0.004) * RATE * (i + rng.random(2)).max() * 0.35) if i else first
        if at < count:
            walls[at] += rng.choice([-1, 1]) * (1 - 0.6 * np.array([rng.random(), rng.random()])) / (1 + 0.5 * i)
    walls = _duller(walls, space["damping"], 1)
    walls /= np.sqrt(np.sum(walls ** 2, axis=0)) + 1e-12
    out = 0.8 * tail + 0.6 * walls
    again = space.get("repeat")
    if again is None:
        return out
    every, times = again["every"] / 1000, int(60 / again["fall"])
    long = np.zeros((max(count, int((early + every * times) * RATE) + RATE // 20), 2))
    long[:count] = out
    for i in range(1, times + 1):
        click = np.zeros((RATE // 20, 2))
        click[0] = 1 + 0.3 * (-1) ** i * np.array([1, -1])
        at = first + int(every * i * RATE)
        long[at:at + len(click)] += 10 ** (-again["fall"] * i / 20) * _duller(click, space["damping"], i)
    return long


def _duller(x: np.ndarray, damping: float, times: int) -> np.ndarray:
    return signal.sosfilt(signal.butter(1, min(0.45 * RATE, 2 * damping / times ** 0.5), "lowpass", fs=RATE, output="sos"), x, axis=0)
