"""How loud a sound is. Loudness follows ITU-R BS.1770-4: K-weighting, blocks of 400 ms with 75 % overlap, absolute gate
-70 LUFS and relative gate -10 LU. A sound shorter than one block is measured as if silence followed it."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from .files import as_frames

LOWEST = -70.0


def db(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-12))


def amount(decibels):
    """Decibels as a factor."""
    return 10.0 ** (np.asarray(decibels, float) / 20)


def k_weighting(sr: int) -> np.ndarray:
    """BS.1770 pre-filter (high shelf) and RLB high-pass, designed for any rate as in pyloudnorm."""
    f0, gain, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10 ** (gain / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = np.array([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
                      1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    hp = np.array([1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    return np.vstack([shelf, hp])


def block_power(x: np.ndarray, sr: int, win_s: float, hop_s: float) -> np.ndarray:
    win, hop = int(round(win_s * sr)), max(1, int(round(hop_s * sr)))
    if x.shape[0] < win:
        x = np.vstack([x, np.zeros((win - x.shape[0], x.shape[1]))])
    kw = signal.sosfilt(k_weighting(sr), x, axis=0)
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(kw ** 2, axis=0)])
    starts = np.arange(0, x.shape[0] - win + 1, hop)
    p = ((cs[starts + win] - cs[starts]) / win).sum(axis=1)
    # A mono file plays on both speakers: measure it as dual mono so it levels like its stereo source.
    return p * 2 if x.shape[1] == 1 else p


def lufs(p):
    return -0.691 + 10 * np.log10(np.maximum(p, 1e-20))


def integrated(x: np.ndarray, sr: int) -> float:
    p = block_power(as_frames(x), sr, 0.4, 0.1)
    p = p[lufs(p) > LOWEST]
    if p.size == 0:
        return LOWEST
    p = p[lufs(p) > lufs(p.mean()) - 10]
    return float(lufs(p.mean()))


def loudest(x: np.ndarray, sr: int, seconds: float = 0.4) -> float:
    """Loudness of the loudest stretch of that many seconds."""
    return float(lufs(block_power(as_frames(x), sr, seconds, 0.01).max()))


def true_peak(x: np.ndarray) -> float:
    x = as_frames(x)
    return db(float(np.max(np.abs(signal.resample_poly(x, 4, 1, axis=0))))) if x.size else -240.0


def envelope(mono: np.ndarray, sr: int, frame_s: float = 0.001) -> np.ndarray:
    """Peaks of short frames in dB relative to the loudest one."""
    fr = max(1, int(round(frame_s * sr)))
    n = len(mono) // fr
    if n == 0:
        return np.array([-240.0])
    env = np.abs(mono[: n * fr]).reshape(n, fr).max(axis=1)
    return 20 * np.log10(env / (env.max() + 1e-12) + 1e-12)
