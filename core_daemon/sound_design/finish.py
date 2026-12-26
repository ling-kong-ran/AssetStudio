"""The last treatment of a finished mix, once: offset, tail, loudness and peaks."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from . import levels

CEILING = -1.0  # dBTP
MOST_LIMITING = 3.0  # dB; more costs the attacks their edge, so a mix that would need it stays quieter and is reported
FLOOR = -60.0  # dB below the peak, where a tail may end


def without_offset(x: np.ndarray, sr: int, *, periodic: bool = False) -> np.ndarray:
    """Takes out what lies below hearing. It runs forward only, so that nothing sounds before its attack."""
    sos = signal.butter(2, 12.0, "highpass", fs=sr, output="sos")
    if not periodic:
        return signal.sosfilt(sos, x, axis=0)
    lead = np.take(x, np.arange(-sr // 2, 0), axis=0, mode="wrap")
    return signal.sosfilt(sos, np.concatenate([lead, x]), axis=0)[len(lead):]


def trim_tail(x: np.ndarray, sr: int, floor_db: float = FLOOR) -> np.ndarray:
    """Cut after the decay crosses the floor; a truncated source gets a fade long enough to reach it."""
    fr = max(1, int(round(0.001 * sr)))
    # Opposite phases can cancel in mono while a stereo tail is still clearly audible.
    env = levels.envelope(np.abs(x).max(axis=1), sr, 0.001)
    hot = np.flatnonzero(env > floor_db)
    # Keep 6 ms past the last frame above the floor so the final 5 ms are all below it.
    end = min(len(x), (int(hot[-1]) + 7) * fr) if hot.size else len(x)
    y = x[:end].copy()
    peak = float(np.max(np.abs(y))) + 1e-12
    tail_db = levels.db(float(np.max(np.abs(y[-max(1, int(0.005 * sr)):])))) - levels.db(peak)
    if tail_db > floor_db:
        # Cut-off source: an exponential fade over the end, 2 ms per dB it must lose (20 to 300 ms).
        need = tail_db - (floor_db - 6)
        n = min(len(y) // 2, int(sr * min(0.3, max(0.02, need * 0.002))))
        if n > 8:
            y[-n:] *= np.exp(np.linspace(0.0, -need / 20 * math.log(10), n))[:, None]
    return y


def limit(x: np.ndarray, sr: int, ceiling_db: float = CEILING - 0.1, lookahead_ms: float = 1.5,
          release_ms: float = 60.0) -> tuple[np.ndarray, float]:
    """Look-ahead limiter on 4x oversampled peaks. The gain curve reaches its value before each peak
    (min-hold over the look-ahead, then an averaging attack of the same length) so peaks are turned down
    whole instead of clipped, and recovers with an exponential release."""
    ceil = 10 ** (ceiling_db / 20)
    y = x
    worst = 0.0
    for _ in range(6):
        up = np.abs(signal.resample_poly(y, 4, 1, axis=0)).max(axis=1)
        tp = up[: len(y) * 4].reshape(len(y), 4).max(axis=1)
        if tp.max() <= ceil * 1.0005:
            break
        need = np.minimum(1.0, ceil / np.maximum(tp, 1e-12))
        la = max(1, int(round(lookahead_ms * 0.001 * sr)))
        padded = np.concatenate([need, np.ones(la)])
        hold = np.lib.stride_tricks.sliding_window_view(padded, la + 1).min(axis=1)[: len(need)]
        rel = math.exp(-1.0 / (release_ms * 0.001 * sr))
        env = np.empty_like(hold)
        g = 1.0
        for i, h in enumerate(hold.tolist()):
            g = h if h < g else h + (g - h) * rel
            env[i] = g
        # Each averaged value comes from env samples whose hold window covers this sample, so gain <= need.
        gain = np.convolve(np.concatenate([np.ones(la), env]), np.ones(la + 1) / (la + 1), mode="valid")[: len(env)]
        y = y * gain[:, None]
        worst = max(worst, -20 * math.log10(max(float(gain.min()), 1e-9)))
    # Interpolated peaks move a little with the gain; a last static trim guarantees the ceiling.
    over = levels.true_peak(y) - (ceiling_db + 0.05)
    if over > 0:
        y = y * 10 ** (-over / 20)
    return y, round(worst, 2)


def loudness(x: np.ndarray, sr: int, loop: bool) -> float:
    """A loop is as loud as it is on the whole, a single sound as its loudest 400 ms."""
    return levels.integrated(x, sr) if loop else levels.loudest(x, sr)


def to_loudness(x: np.ndarray, sr: int, target: float, loop: bool) -> tuple[np.ndarray, float]:
    """The mix at its loudness, or as near as its peaks allow, and the factor that was applied before limiting."""
    gain = target - loudness(x, sr, loop)
    gain = min(gain, CEILING - 0.1 + MOST_LIMITING - levels.true_peak(x))
    x = x * 10 ** (gain / 20)
    if not loop:
        return limit(x, sr)[0], 10 ** (gain / 20)
    pad = min(len(x), sr // 2)
    return limit(np.concatenate([x[-pad:], x, x[:pad]]), sr)[0][pad:pad + len(x)], 10 ** (gain / 20)


def crossed(out: np.ndarray, into: np.ndarray) -> np.ndarray:
    """`out` fading over to `into`, both of one length."""
    corr = float(np.mean(out * into) / (math.sqrt(float(np.mean(out ** 2) * np.mean(into ** 2))) + 1e-12))
    u = np.linspace(0.0, 1.0, len(out))[:, None]
    if corr > 0.5:
        return into * u + out * (1.0 - u)
    return into * np.sin(u * math.pi / 2) + out * np.cos(u * math.pi / 2)
