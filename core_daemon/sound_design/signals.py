"""Curves, movements, coloured noise and filters: what every source is shaped with. A signal is (samples, channels).
`closed` means that the end runs on into the beginning."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from .files import RATE
from .schema import SILENT

LOWEST, HIGHEST = 12.0, 0.46 * RATE  # Hz a filter can stand at


def along(keys, u: np.ndarray, *, octaves: bool = False, closed: bool = False) -> np.ndarray:
    """A curve at the places `u` of its layer. It holds its last value after 1."""
    if not isinstance(keys, list):
        return np.full(len(u), float(keys))
    at, value = np.array([k[0] for k in keys], float), np.array([k[1] for k in keys], float)
    if octaves:
        value = np.log2(value)
    if closed:
        at, value = np.concatenate([[at[-1] - 1], at, [at[0] + 1]]), np.concatenate([[value[-1]], value, [value[0]]])
    out = np.interp(u, at, value)
    return 2.0 ** out if octaves else out


def factor(decibels: np.ndarray) -> np.ndarray:
    """A gain curve as a factor, exactly nothing at SILENT."""
    least = 10 ** (SILENT / 20)
    return np.maximum(0.0, 10 ** (decibels / 20) - least) / (1 - least)


def turns(rate: np.ndarray, closed: bool) -> np.ndarray:
    """How many turns have passed at every sample. In a closed layer it comes out at a whole number."""
    passed = np.concatenate([[0.0], np.cumsum(rate) / RATE])
    if closed and passed[-1] > 0:
        passed *= max(1, round(passed[-1])) / passed[-1]
    return passed[:-1]


def movement(shape: str, passed: np.ndarray, rng: np.random.Generator, closed: bool) -> np.ndarray:
    """-1..1 at every sample."""
    if shape == "sine":
        return np.sin(2 * np.pi * passed)
    if shape == "random":
        count = max(1, round(float(passed[-1] + (passed[-1] - passed[-2] if len(passed) > 1 else 0)))) if closed else int(passed[-1]) + 1
        places = rng.uniform(-1, 1, count)
        places = np.append(places, places[0] if closed else rng.uniform(-1, 1))
        i = np.minimum(passed.astype(int), count - 1)
        part = passed - i
        part = part * part * (3 - 2 * part)
        return places[i] * (1 - part) + places[i + 1] * part
    part = passed % 1.0
    out = np.where(part < 0.5, 1.0, -1.0) if shape == "square" else 2 * part - 1
    # A jump of 2 ms does not click.
    width = min(len(out), int(0.002 * RATE) | 1)
    window = np.hanning(width + 2)[1:-1]
    padded = np.pad(out, width // 2, mode="wrap" if closed else "edge")
    return np.convolve(padded, window / window.sum(), mode="valid")[:len(out)]


def noise(rng: np.random.Generator, count: int, channels: int, slope: float) -> np.ndarray:
    """Noise that falls or rises by `slope` dB per octave, and whose end runs on into its beginning."""
    size = max(count, 4096)
    spectrum = np.fft.rfft(rng.standard_normal((size, channels)), axis=0)
    spectrum *= tilt(size, slope)[:, None]
    out = np.fft.irfft(spectrum, size, axis=0)[:count]
    return out / (math.sqrt(float(np.mean(out ** 2))) + 1e-12)


def tilt(size: int, slope: float, low: float = 20.0) -> np.ndarray:
    """A spectrum of that slope for an rfft of `size`, 1 at 1 kHz and falling to nothing below `low`."""
    f = np.fft.rfftfreq(size, 1 / RATE)
    shape = (np.maximum(f, low) / 1000) ** (slope / 6.0206)
    return shape * np.minimum(1.0, f / low) ** 2


# -------------------------------------------------------------------------------------------------------------- filters
def _biquad(kind: str, freq: float, q: float, gain: float) -> np.ndarray:
    """The filters of the Audio EQ Cookbook; band is 0 dB at its middle."""
    w = 2 * math.pi * freq / RATE
    c, alpha = math.cos(w), math.sin(w) / (2 * q)
    a = 10 ** (gain / 40)
    if kind == "low":
        b, d = ((1 - c) / 2, 1 - c, (1 - c) / 2), (1 + alpha, -2 * c, 1 - alpha)
    elif kind == "high":
        b, d = ((1 + c) / 2, -1 - c, (1 + c) / 2), (1 + alpha, -2 * c, 1 - alpha)
    elif kind == "band":
        b, d = (alpha, 0.0, -alpha), (1 + alpha, -2 * c, 1 - alpha)
    elif kind == "peak":
        b, d = (1 + alpha * a, -2 * c, 1 - alpha * a), (1 + alpha / a, -2 * c, 1 - alpha / a)
    else:  # shelf
        root = 2 * math.sqrt(a) * alpha
        b = (a * (a + 1 + (a - 1) * c + root), -2 * a * (a - 1 + (a + 1) * c), a * (a + 1 + (a - 1) * c - root))
        d = (a + 1 - (a - 1) * c + root, 2 * (a - 1 - (a + 1) * c), a + 1 - (a - 1) * c - root)
    return np.array([[*(v / d[0] for v in b), 1.0, d[1] / d[0], d[2] / d[0]]])


def settling(freq: float, q: float) -> int:
    """Samples until a filter has forgotten what came before."""
    return int(RATE * min(2.0, 0.01 + 2.2 * q / max(freq, LOWEST)))


def filtered(x: np.ndarray, kind: str, freq: np.ndarray, q: float, gain: float = 0.0) -> np.ndarray:
    """One filter whose frequency moves: a row of fixed ones side by side, faded from one to the next, so that it
    makes no steps however fast the frequency moves."""
    place = np.log2(np.clip(freq, LOWEST, HIGHEST))
    low, high = float(place.min()), float(place.max())
    if high - low < 1e-4:
        return signal.sosfilt(_biquad(kind, 2 ** low, q, gain), x, axis=0)
    spacing = min(1 / 6, 0.5 / q)
    count = max(2, math.ceil((high - low) / spacing) + 1)
    at = (place - low) / (high - low) * (count - 1)
    out = np.zeros_like(x)
    for i in range(count):
        weight = np.maximum(0.0, 1 - np.abs(at - i))
        used = np.flatnonzero(weight)
        if not len(used):
            continue
        middle = 2 ** (low + (high - low) * i / (count - 1))
        first, last = max(0, used[0] - settling(middle, q)), used[-1] + 1
        out[first:last] += weight[first:last, None] * signal.sosfilt(_biquad(kind, middle, q, gain), x[first:last], axis=0)
    return out


def resonant(x: np.ndarray, rows: list[tuple[np.ndarray, float, float]]) -> np.ndarray:
    """Resonances side by side, (frequency, q, dB) each. Neighbours sound in opposite phase, so that nothing cancels between them."""
    out = np.zeros_like(x)
    for i, (freq, q, gain) in enumerate(sorted(rows, key=lambda row: float(row[0][0]))):
        out += (-1) ** i * 10 ** (gain / 20) * filtered(x, "band", freq, q)
    return out


def driven(x: np.ndarray, drive: float) -> np.ndarray:
    """`x` at a level of about 1 pushed into a soft limit, a little more on one side than on the other as real things do."""
    push = 0.25 * 60 ** drive
    up = signal.resample_poly(x, 4, 1, axis=0) * push
    bias = 0.25 * drive
    return signal.resample_poly(np.tanh(up + bias) - math.tanh(bias), 1, 4, axis=0)[:len(x)] / push
