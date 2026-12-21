"""Procedural recipes: the original synthesis voices (filtered noise, modal pings, pitch sweeps), kept as one
internal source of candidates and addressed by sound class. Their audit defects are fixed by construction:
no soft-clip limiter (the mastering stage levels and limits), no low-pass at neutral brightness (brightness is
a tilt around 1 kHz), no fade-in over the attack, tails end in mastering, reverb only for classes that carry
one, and one-shots are folded to mono by mastering."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal

from . import sfx_classes
from .sfx_classes import SOUND_CLASSES, WEIGHTS, is_loop

SAMPLE_RATE = 44100
LAYER_NAMES = ("onset", "body", "transient", "tail")


class UnsupportedRecipeError(ValueError):
    """Raised when no procedural recipe exists for the requested (soundClass, material, weight)."""

def _one_pole_lowpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    n = len(x)
    if n < 8:
        return x
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    gain = 1.0 / np.sqrt(1.0 + (freqs / max(25.0, cutoff_hz)) ** 4)
    return np.fft.irfft(spec * gain, n=n)


def _highpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    n = len(x)
    if n < 8:
        return x
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    gain = 1.0 / np.sqrt(1.0 + (max(15.0, cutoff_hz) / np.maximum(freqs, 1.0)) ** 4)
    return np.fft.irfft(spec * gain, n=n)


def _bandpass(x: np.ndarray, low_hz: float, high_hz: float, sr: int) -> np.ndarray:
    n = len(x)
    if n < 8:
        return x
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    lo = 1.0 / np.sqrt(1.0 + (max(12.0, low_hz) / np.maximum(freqs, 1.0)) ** 4)
    hi = 1.0 / np.sqrt(1.0 + (freqs / max(low_hz + 40.0, high_hz)) ** 4)
    return np.fft.irfft(spec * lo * hi, n=n)



def _env_ad(t: np.ndarray, attack: float, decay: float) -> np.ndarray:
    att = np.clip(t / max(0.001, attack), 0.0, 1.0)
    dec = np.exp(-np.maximum(0.0, t - attack) / max(0.008, decay))
    return att * dec


def _pitch_sweep(t: np.ndarray, f_start: float, f_end: float, tau: float, sr: int) -> np.ndarray:
    inst_f = (f_start - f_end) * np.exp(-t / max(0.005, tau)) + f_end
    phase = 2.0 * math.pi * np.cumsum(np.maximum(12.0, inst_f)) / sr
    return np.sin(phase)


def _modal_ping(
    t: np.ndarray,
    onset_s: float,
    freqs: list[float],
    decays: list[float],
    amps: list[float],
) -> np.ndarray:
    dt = np.maximum(0.0, t - onset_s)
    active = (t >= onset_s).astype(np.float64)
    acc = np.zeros_like(t)
    for f, d, a in zip(freqs, decays, amps):
        if f >= SAMPLE_RATE * 0.45:
            continue
        acc += a * np.sin(2.0 * math.pi * f * dt) * np.exp(-dt / max(0.008, d))
    return acc * active


def _shift_stereo(lr: np.ndarray, delay_ms: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    shift = int(round(max(0.0, delay_ms) * 0.001 * sr))
    if shift <= 0:
        return lr
    n = lr.shape[0]
    if shift >= n:
        return np.zeros_like(lr)
    out = np.zeros_like(lr)
    out[shift:] = lr[: n - shift]
    return out


def _schroeder_convolve_reverb(
    stereo: np.ndarray,
    reverb_pct: float,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Fast FFT convolution with a stereo Schroeder-style early-reflection + velvet-noise IR."""
    amt = max(0.0, min(100.0, float(reverb_pct))) / 100.0
    if amt < 0.02:
        return stereo
    n = stereo.shape[0]
    rt60 = 0.25 + amt * 1.45
    ir_len = min(int(rt60 * sr), int(2.2 * sr))
    if ir_len < 128:
        return stereo
    ir_t = np.linspace(0.0, ir_len / sr, ir_len, endpoint=False)
    decay = np.exp(-6.2 * ir_t / max(0.15, rt60))
    # Stereo decorrelated dense diffuse tail + sparse early reflections
    ir_l = rng.standard_normal(ir_len) * decay * 0.35
    ir_r = rng.standard_normal(ir_len) * decay * 0.35
    # Early taps (comb-like primes)
    for tap_ms, gain in ((11, 0.55), (19, 0.45), (29, 0.38), (43, 0.32), (61, 0.24), (83, 0.18)):
        idx_l = int(tap_ms * 0.001 * sr)
        idx_r = int((tap_ms + 3.7) * 0.001 * sr)
        if idx_l < ir_len:
            ir_l[idx_l] += gain
        if idx_r < ir_len:
            ir_r[idx_r] -= gain * 0.92
    # Warm high-frequency damping in room tail
    ir_l = _one_pole_lowpass(ir_l, 3200.0 + (1.0 - amt) * 3200.0, sr)
    ir_r = _one_pole_lowpass(ir_r, 3000.0 + (1.0 - amt) * 3200.0, sr)
    norm = max(1e-5, float(np.sqrt(np.sum(ir_l ** 2))))
    ir_l /= norm
    ir_r /= norm

    fft_n = 1 << int(math.ceil(math.log2(n + ir_len)))
    wet_l = np.fft.irfft(np.fft.rfft(stereo[:, 0], n=fft_n) * np.fft.rfft(ir_l, n=fft_n), n=fft_n)[:n]
    wet_r = np.fft.irfft(np.fft.rfft(stereo[:, 1], n=fft_n) * np.fft.rfft(ir_r, n=fft_n), n=fft_n)[:n]
    wet = np.stack([wet_l, wet_r], axis=1)
    mix = 0.06 + amt * 0.52
    return stereo * (1.0 - mix * 0.35) + wet * mix


def _apply_grit(stereo: np.ndarray, grit_pct: float) -> np.ndarray:
    g = max(0.0, min(100.0, float(grit_pct))) / 100.0
    if g < 0.03:
        return stereo
    drive = 1.0 + g * 5.5
    # Warm asymmetric saturation
    sat = np.tanh(stereo * drive + 0.08 * g * (stereo ** 2)) / math.tanh(drive)
    if g > 0.55:
        # Subtle harmonic crunch quantization blend
        levels = max(16.0, 256.0 * (1.15 - g))
        crushed = np.round(sat * levels) / levels
        sat = sat * (1.0 - (g - 0.55) * 0.55) + crushed * ((g - 0.55) * 0.55)
    return stereo * (1.0 - g * 0.72) + sat * (g * 0.72)


def _apply_punch(stereo: np.ndarray, punch_pct: float, sr: int) -> np.ndarray:
    """Fast/slow envelope transient shaper controlled by punch (0..100, neutral 50)."""
    p = (max(0.0, min(100.0, float(punch_pct))) - 50.0) / 50.0  # -1..+1
    if abs(p) < 0.04:
        return stereo
    mono_abs = np.mean(np.abs(stereo), axis=1)
    fast = _one_pole_lowpass(mono_abs, 38.0, sr)
    slow = _one_pole_lowpass(mono_abs, 4.5, sr)
    trans_diff = np.clip(fast - slow, 0.0, 1.0)
    peak = float(np.max(trans_diff)) or 1.0
    env_boost = 1.0 + p * 0.85 * (trans_diff / peak)
    return stereo * env_boost[:, None]



def _colored_noise(rng: np.random.Generator, n: int, slope: float = 1.0) -> np.ndarray:
    """Noise with 1/f^(slope/2) magnitude (slope=1 pink, slope=2 brown), normalized to unit RMS."""
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    scale = 1.0 / np.maximum(freqs, 20.0) ** (slope * 0.5)
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n)
    rms = float(np.sqrt(np.mean(out ** 2))) + 1e-12
    return out / rms


def _periodic_bandpass(x: np.ndarray, lo: float, hi: float, sr: int) -> np.ndarray:
    """Zero-seam bandpass for an exact-period loop buffer (FFT multiplication is already circular)."""
    return _bandpass(x, lo, hi, sr)


def _calm_loop_start(stereo: np.ndarray, sr: int) -> int:
    """Rotate a mathematically periodic loop so t=0 sits on a quiet, spectrally steady boundary rather than a pop or drip."""
    n = stereo.shape[0]
    w = int(0.05 * sr)
    hop = max(1, w // 2)
    if n < 6 * w:
        return 0
    mono = stereo.mean(axis=1)
    # Match sfx_master.loop_check's 50 ms Hann frames so the chosen boundary sits near the bottom of inner steps.
    frames = np.lib.stride_tricks.sliding_window_view(np.concatenate([mono, mono[:w]]), w)[::hop]
    m = len(frames)
    if m < 4:
        return 0
    win = np.hanning(w)
    spec = 20.0 * np.log10(np.abs(np.fft.rfft(frames * win, axis=1))[:, 1:w // 4] + 1e-9)
    lvl = 10.0 * np.log10((frames ** 2).mean(axis=1) + 1e-12)
    # Frame `k` ends near `(k + 1) * hop` and frame `k + 1` starts near `(k + 1) * hop`: pick the calmest transition.
    next_idx = (np.arange(m) + 1) % m
    d_lvl = np.abs(lvl[next_idx] - lvl)
    d_spec = np.sqrt(((spec[next_idx] - spec) ** 2).mean(axis=1))
    # Also ensure the sample jump right at the wrap is tiny and neither neighbouring frame holds a sharp transient.
    d_lvl_s = np.maximum(d_lvl, np.roll(d_lvl, 1))
    d_spec_s = np.maximum(d_spec, np.roll(d_spec, 1))
    score = d_lvl_s / max(1.0, float(np.percentile(d_lvl, 95))) + d_spec_s / max(1.0, float(np.percentile(d_spec, 95)))
    best_frame = int(np.argmin(score))
    # Place the wrap at the midpoint between frame `best_frame` and `best_frame + 1` (the exact seam index loop_check tests).
    return ((best_frame + 1) * hop) % n


def _periodic_grain_cloud(
    rng: np.random.Generator,
    n: int,
    count: int,
    decay_ms: tuple[float, float],
    amp_range: tuple[float, float],
    sr: int,
    *,
    stereo: bool = True,
    band: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Circularly wrapped grain cloud of exact period n (every grain wraps modulo n cleanly)."""
    l, r = np.zeros(n), np.zeros(n)
    if n < 32 or count <= 0:
        return l, r
    for _ in range(count):
        idx = int(rng.integers(0, n))
        tau = float(rng.uniform(decay_ms[0], decay_ms[1])) * 0.001 * sr
        gl = min(max(16, int(tau * 6.0)), n)
        k = np.arange(gl, dtype=np.float64)
        att = np.minimum(1.0, k / max(1.0, min(6.0, tau * 0.15)))
        burst = rng.standard_normal(gl) * att * np.exp(-k / max(1.5, tau)) * float(rng.uniform(amp_range[0], amp_range[1]))
        pos = (idx + np.arange(gl)) % n
        if stereo:
            pan = float(rng.uniform(0.15, 0.85))
            l[pos] += burst * math.cos(pan * math.pi * 0.5)
            r[pos] += burst * math.sin(pan * math.pi * 0.5)
        else:
            l[pos] += burst
            r[pos] += burst
    if band is not None:
        l = _periodic_bandpass(l, band[0], band[1], sr)
        r = _periodic_bandpass(r, band[0], band[1], sr) if stereo else l
    return l, r


def _grain_cloud(
    rng: np.random.Generator,
    n: int,
    count: int,
    t_range: tuple[float, float],
    decay_ms: tuple[float, float],
    amp_range: tuple[float, float],
    sr: int,
    *,
    stereo: bool = True,
    band: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum of short exponentially decaying noise micro-grains (grit, grass crunch, embers, rain drops)."""
    l, r = np.zeros(n), np.zeros(n)
    s0 = max(0, int(t_range[0] * sr))
    s1 = min(n - 16, int(t_range[1] * sr))
    if s1 <= s0 or count <= 0:
        return l, r
    for _ in range(count):
        idx = int(rng.integers(s0, s1))
        tau = float(rng.uniform(decay_ms[0], decay_ms[1])) * 0.001 * sr
        gl = min(max(16, int(tau * 6.0)), n - idx)
        if gl < 8:
            continue
        k = np.arange(gl, dtype=np.float64)
        att = np.minimum(1.0, k / max(1.0, min(6.0, tau * 0.15)))
        burst = rng.standard_normal(gl) * att * np.exp(-k / max(1.5, tau)) * float(rng.uniform(amp_range[0], amp_range[1]))
        if stereo:
            pan = float(rng.uniform(0.15, 0.85))
            l[idx:idx + gl] += burst * math.cos(pan * math.pi * 0.5)
            r[idx:idx + gl] += burst * math.sin(pan * math.pi * 0.5)
        else:
            l[idx:idx + gl] += burst
            r[idx:idx + gl] += burst
    if band is not None:
        l = _bandpass(l, band[0], band[1], sr)
        r = _bandpass(r, band[0], band[1], sr) if stereo else l
    return l, r


def _wind_formant_filter(
    x: np.ndarray, sr: int, formants: list[tuple[np.ndarray, float, float]], rolloff_hz: float = 2400.0
) -> np.ndarray:
    """Time-varying resonant wind formants via STFT: each entry is (center_hz_per_sample, q, gain)."""
    nperseg = 1024
    hop = 256
    f, times, z = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, boundary="zeros", padded=True)
    idx = np.clip((times * sr).astype(int), 0, len(x) - 1)
    h = np.zeros_like(z, dtype=np.float64)
    f_col = f[:, None]
    for f_curve, q_val, gain in formants:
        fc_val = f_curve[idx] if isinstance(f_curve, np.ndarray) else np.full(len(idx), float(f_curve))
        fc = np.maximum(40.0, fc_val)[None, :]
        bw = fc / max(0.8, q_val)
        h += gain / np.sqrt(1.0 + ((f_col - fc) / bw) ** 2 + ((f_col - fc) / (bw * 1.4)) ** 4)
    # Gentle air roll-off so wind never reads as broadband static.
    h *= 1.0 / np.sqrt(1.0 + (f_col / rolloff_hz) ** 4)
    _, y = signal.istft(z * h, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, input_onesided=True)
    return y[:len(x)]


def _mk_lr(l: np.ndarray, r: np.ndarray | None = None) -> np.ndarray:
    if r is None:
        r = l
    return np.stack([l, r], axis=1)


def _gen_4layers(
    archetype: str,
    flavor: str,
    duration: float,
    pitch_ratio: float,
    rng: np.random.Generator,
    loop: bool = False,
    loop_period: float | None = None,
    warmup_s: float = 0.0,
    material: str = "",
    weight: str = "medium",
) -> dict[str, np.ndarray]:
    sr = SAMPLE_RATE
    n = max(1024, int(round(duration * sr)))
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float64)
    u = t / max(0.01, duration)
    nl = rng.standard_normal(n)
    nr = rng.standard_normal(n)

    def pf(hz: float) -> float:
        return max(24.0, min(sr * 0.44, hz * pitch_ratio))

    onset = np.zeros((n, 2), dtype=np.float64)
    body = np.zeros((n, 2), dtype=np.float64)
    transient = np.zeros((n, 2), dtype=np.float64)
    tail = np.zeros((n, 2), dtype=np.float64)

    if archetype in ("weapon_slash", "slash"):
        heavy = flavor in ("heavy_cleave", "armor_break")
        dagger = flavor == "dagger_stab"
        # Onset: Doppler air whoosh sweep
        w_center = 0.22 if not heavy else 0.26
        w_width = 0.11 if dagger else (0.19 if heavy else 0.14)
        w_env = np.exp(-((u - w_center) / w_width) ** 2)
        lo_hz = pf(220.0 if heavy else (680.0 if dagger else 380.0))
        hi_hz = pf(2400.0 if heavy else (5200.0 if dagger else 3800.0))
        onset = _mk_lr(
            _bandpass(nl, lo_hz, hi_hz, sr) * w_env,
            _bandpass(nr, lo_hz * 1.12, hi_hz * 1.08, sr) * np.exp(-((u - w_center - 0.03) / w_width) ** 2),
        )
        # Body: Visceral low air-cut thud + metallic blade body
        sub_f0 = pf(115.0 if heavy else 165.0)
        sub_f1 = pf(36.0 if heavy else 58.0)
        thud = _pitch_sweep(t, sub_f0, sub_f1, 0.055 if heavy else 0.032, sr) * _env_ad(t, 0.008, 0.16 if heavy else 0.09)
        blade_hum = _bandpass(nl, pf(480.0), pf(1950.0), sr) * _env_ad(t, 0.015, 0.18 if heavy else 0.11)
        body = _mk_lr(0.75 * thud + 0.45 * blade_hum, 0.75 * thud + 0.42 * np.roll(blade_hum, 18))
        # Transient: Razor steel bite / armor crunch
        if flavor == "armor_break":
            clang_l = _modal_ping(t, 0.0, [pf(410), pf(980), pf(1720), pf(3180)], [0.18, 0.14, 0.1, 0.07], [0.55, 0.45, 0.35, 0.28])
            clang_r = _modal_ping(t, 0.004, [pf(430), pf(1020), pf(1790), pf(3310)], [0.17, 0.13, 0.09, 0.06], [0.5, 0.44, 0.35, 0.25])
            crack = _bandpass(nl, pf(1600), pf(7600), sr) * np.exp(-t / 0.035)
            transient = _mk_lr(0.7 * clang_l + 0.65 * crack, 0.7 * clang_r + 0.65 * _bandpass(nr, pf(1500), pf(7400), sr) * np.exp(-t / 0.035))
        else:
            bite = _modal_ping(t, 0.0, [pf(1240), pf(2780), pf(4650)], [0.09, 0.07, 0.045], [0.45, 0.35, 0.25])
            snap = _bandpass(nl, pf(2200), pf(8200), sr) * np.exp(-t / 0.022)
            transient = _mk_lr(0.65 * bite + 0.65 * snap, 0.6 * np.roll(bite, 12) + 0.65 * _bandpass(nr, pf(2400), pf(8400), sr) * np.exp(-t / 0.022))
        # Tail: Blade shimmer & air decay
        shimmer = _modal_ping(t, 0.0, [pf(880), pf(2140), pf(3920)], [duration * 0.32, duration * 0.26, duration * 0.18], [0.35, 0.28, 0.18])
        air = _bandpass(nr, pf(240), pf(1400), sr) * np.exp(-t / max(0.12, duration * 0.34))
        tail = _mk_lr(0.55 * shimmer + 0.45 * air, 0.52 * np.roll(shimmer, 28) + 0.45 * _bandpass(nl, pf(260), pf(1500), sr) * np.exp(-t / max(0.12, duration * 0.34)))

    elif archetype == "weapon_metal":
        if flavor == "unsheathe":
            # Sliding metallic scrape rising in pitch + bright ring
            scrape_env = np.exp(-((u - 0.34) / 0.26) ** 2)
            scrape_f = pf(1650.0) * (1.0 + 0.55 * u)
            scrape_l = (np.sin(2 * math.pi * np.cumsum(scrape_f) / sr) * 0.22 + _bandpass(nl, pf(2400), pf(7800), sr) * 0.78) * scrape_env
            scrape_r = (np.sin(2 * math.pi * np.cumsum(scrape_f * 1.013) / sr) * 0.22 + _bandpass(nr, pf(2600), pf(8200), sr) * 0.78) * scrape_env
            onset = _mk_lr(scrape_l, scrape_r)
            ring_l = _modal_ping(t, 0.0, [pf(1420), pf(2980), pf(4890), pf(6950)], [0.38, 0.28, 0.2, 0.14], [0.42, 0.36, 0.26, 0.16])
            ring_r = _modal_ping(t, 0.005, [pf(1432), pf(3010), pf(4930), pf(7020)], [0.36, 0.27, 0.19, 0.13], [0.4, 0.34, 0.25, 0.15])
            body = _mk_lr(ring_l, ring_r)
            transient = _mk_lr(
                _bandpass(nl, pf(3200), pf(9500), sr) * np.exp(-t / 0.025),
                _bandpass(nr, pf(3400), pf(9600), sr) * np.exp(-t / 0.025),
            )
            tail = _mk_lr(ring_l * np.exp(-t / max(0.2, duration * 0.45)) * 0.65, ring_r * np.exp(-t / max(0.2, duration * 0.45)) * 0.65)
        else:
            # Parry metallic clang + sizzling sparks
            onset = _mk_lr(
                _bandpass(nl, pf(500), pf(3200), sr) * np.exp(-t / 0.045) * 0.6,
                _bandpass(nr, pf(550), pf(3400), sr) * np.exp(-t / 0.045) * 0.6,
            )
            modes = [pf(740), pf(1390), pf(2280), pf(3640), pf(5420), pf(7310)]
            decays = [0.48, 0.38, 0.30, 0.22, 0.16, 0.11]
            amps = [0.45, 0.42, 0.38, 0.32, 0.24, 0.16]
            body = _mk_lr(
                _modal_ping(t, 0.0, modes, decays, amps),
                _modal_ping(t, 0.002, [m * 1.014 for m in modes], decays, amps),
            )
            impact = _bandpass(nl, pf(1800), pf(10500), sr) * np.exp(-t / 0.018)
            sparks = np.zeros(n)
            for _ in range(12):
                s_idx = int(rng.integers(int(0.01 * sr), max(int(0.02 * sr) + 1, min(n - 200, int(0.45 * sr)))))
                sparks[s_idx:s_idx + 180] += rng.standard_normal(180) * np.exp(-np.arange(180) / 28.0) * 0.45
            sparks_f = _bandpass(sparks, pf(4200), pf(12500), sr)
            transient = _mk_lr(0.85 * impact + 0.6 * sparks_f, 0.85 * _bandpass(nr, pf(1900), pf(10800), sr) * np.exp(-t / 0.018) + 0.6 * np.roll(sparks_f, 35))
            tail = _mk_lr(body[:, 0] * (1.0 - np.exp(-t / 0.04)) * 0.55, body[:, 1] * (1.0 - np.exp(-t / 0.04)) * 0.55)

    elif archetype in ("element_fire", "fire"):
        whoosh_mode = flavor == "fireball_whoosh"
        # Onset: Ignition whoosh inhale
        o_env = np.exp(-((u - (0.3 if whoosh_mode else 0.12)) / (0.22 if whoosh_mode else 0.1)) ** 2)
        onset = _mk_lr(
            _bandpass(nl, pf(160), pf(1800), sr) * o_env,
            _bandpass(nr, pf(190), pf(2000), sr) * o_env,
        )
        # Body: Combustion low roar + sub-drop
        boom = _pitch_sweep(t, pf(140.0), pf(34.0), 0.09, sr) * np.exp(-t / max(0.22, duration * 0.34))
        roar_env = _env_ad(t, 0.03 if not whoosh_mode else 0.12, max(0.28, duration * 0.48))
        roar_l = _one_pole_lowpass(nl, pf(580.0), sr) * roar_env
        roar_r = _one_pole_lowpass(nr, pf(620.0), sr) * roar_env
        body = _mk_lr((0.45 if whoosh_mode else 0.78) * boom + 0.72 * roar_l, (0.45 if whoosh_mode else 0.78) * boom + 0.72 * roar_r)
        # Transient: Burst snap + blazing ember crackles
        crackles = np.zeros(n)
        for _ in range(max(16, int(duration * 26))):
            idx = int(rng.integers(0, max(1, n - 320)))
            dec = np.exp(-np.arange(320) / float(rng.uniform(18.0, 72.0)))
            crackles[idx:idx + 320] += rng.standard_normal(320) * dec * float(rng.uniform(0.2, 0.6))
        cr_f = _bandpass(crackles, pf(1100), pf(6800), sr) * np.exp(-u * 1.1)
        snap = _bandpass(nl, pf(900), pf(5200), sr) * np.exp(-t / 0.032)
        transient = _mk_lr(0.65 * snap + 0.72 * cr_f, 0.62 * snap + 0.72 * np.roll(cr_f, 44))
        # Tail: Rolling warm flame rumble
        tail = _mk_lr(
            _bandpass(nl, pf(95), pf(680), sr) * _env_ad(t, 0.08, max(0.35, duration * 0.55)),
            _bandpass(nr, pf(110), pf(740), sr) * _env_ad(t, 0.08, max(0.35, duration * 0.55)),
        )

    elif archetype in ("element_frost", "frost"):
        shatter = flavor == "ice_shatter"
        # Onset: Cold crystalline wind sweep
        onset = _mk_lr(
            _bandpass(nl, pf(900), pf(6200), sr) * _env_ad(t, 0.06 if not shatter else 0.01, 0.25),
            _bandpass(nr, pf(1050), pf(6800), sr) * _env_ad(t, 0.06 if not shatter else 0.01, 0.25),
        )
        # Body: Sub brittle snap + glacial glass tones
        snap = _pitch_sweep(t, pf(210.0), pf(54.0), 0.04, sr) * np.exp(-t / 0.15)
        body_l = 0.45 * snap
        body_r = 0.45 * snap
        for i in range(8):
            o_s = duration * (0.01 if shatter else 0.04) * i
            f0 = pf(float(rng.uniform(980.0, 3200.0)))
            tone = _modal_ping(t, o_s, [f0, f0 * 1.618, f0 * 2.414], [0.28, 0.2, 0.14], [0.22, 0.14, 0.09])
            pan = float(rng.uniform(0.18, 0.82))
            body_l += tone * (1.0 - pan)
            body_r += tone * pan
        body = _mk_lr(body_l, body_r)
        # Transient: Cascading razor ice shards
        sh_l = np.zeros(n)
        sh_r = np.zeros(n)
        shard_count = 18 if shatter else 10
        for _ in range(shard_count):
            o_s = float(rng.uniform(0.0, duration * (0.32 if shatter else 0.45)))
            f0 = pf(float(rng.uniform(1900.0, 6200.0)))
            shard = _modal_ping(t, o_s, [f0, f0 * 1.48], [float(rng.uniform(0.04, 0.18)), 0.06], [0.24, 0.14])
            pan = float(rng.uniform(0.1, 0.9))
            sh_l += shard * (1.0 - pan)
            sh_r += shard * pan
        transient = _mk_lr(sh_l + 0.35 * _bandpass(nl, pf(2800), pf(10500), sr) * np.exp(-t / 0.04), sh_r + 0.35 * _bandpass(nr, pf(3000), pf(10800), sr) * np.exp(-t / 0.04))
        # Tail: Shimmering icy air
        tail = _mk_lr(
            _bandpass(nl, pf(1600), pf(7600), sr) * np.exp(-t / max(0.22, duration * 0.46)) * 0.65,
            _bandpass(nr, pf(1800), pf(8200), sr) * np.exp(-t / max(0.22, duration * 0.46)) * 0.65,
        )

    elif archetype in ("element_lightning", "lightning"):
        # Onset: Static ionization crackle buildup
        onset = _mk_lr(
            _bandpass(nl, pf(2200), pf(9500), sr) * _env_ad(t, 0.008, 0.075),
            _bandpass(nr, pf(2400), pf(9800), sr) * _env_ad(t, 0.008, 0.075),
        )
        # Body: Jagged FM plasma discharge + multi-bolt arcs
        fm = np.sin(2.0 * math.pi * pf(220.0) * t + 8.5 * np.sin(2.0 * math.pi * pf(1340.0) * t)) * np.exp(-t / 0.14)
        zap_env = np.exp(-t / 0.075) + 0.65 * np.exp(-np.maximum(0.0, t - 0.11) / 0.06) + 0.42 * np.exp(-np.maximum(0.0, t - 0.23) / 0.05)
        arc_l = _bandpass(nl, pf(1400), pf(8800), sr) * zap_env
        arc_r = _bandpass(nr, pf(1500), pf(9200), sr) * zap_env
        body = _mk_lr(0.5 * fm + 0.72 * arc_l, 0.48 * fm + 0.72 * arc_r)
        # Transient: Razor electric whip cracks
        cr_env = np.exp(-t / 0.018) + 0.75 * np.exp(-np.maximum(0.0, t - 0.11) / 0.015)
        transient = _mk_lr(
            _bandpass(nl, pf(2800), pf(12000), sr) * cr_env,
            _bandpass(nr, pf(3000), pf(12000), sr) * cr_env,
        )
        # Tail: Rolling low thunder rumble
        th_l = _one_pole_lowpass(nl, pf(240.0), sr) * _env_ad(t, 0.04, max(0.38, duration * 0.58))
        th_r = _one_pole_lowpass(nr, pf(260.0), sr) * _env_ad(t, 0.04, max(0.38, duration * 0.58))
        tail = _mk_lr(th_l * 1.1, th_r * 1.1)

    elif archetype in ("element_arcane", "summon"):
        holy = flavor == "holy_heal"
        base_f = pf(261.6 if holy else 65.4)
        swell = np.sin(math.pi * np.clip(u, 0.0, 1.0)) ** 0.85
        # Onset: Ethereal wind / portal swell
        onset = _mk_lr(
            _bandpass(nl, pf(240 if not holy else 600), pf(1600 if not holy else 4200), sr) * np.exp(-((u - 0.25) / 0.22) ** 2),
            _bandpass(nr, pf(280 if not holy else 680), pf(1800 if not holy else 4600), sr) * np.exp(-((u - 0.28) / 0.22) ** 2),
        )
        # Body: Warm chordal pad or dark ritual choir drone
        if holy:
            chord = (
                0.42 * np.sin(2 * math.pi * base_f * t)
                + 0.30 * np.sin(2 * math.pi * base_f * 1.25 * t)
                + 0.26 * np.sin(2 * math.pi * base_f * 1.5 * t)
                + 0.20 * np.sin(2 * math.pi * base_f * 2.0 * t + 0.3 * np.sin(2 * math.pi * 4.5 * t))
            ) * swell
            shimmer_l = _bandpass(nl, pf(1200), pf(5200), sr) * swell * 0.24
            shimmer_r = _bandpass(nr, pf(1400), pf(5600), sr) * swell * 0.24
            body = _mk_lr(chord + shimmer_l, chord + shimmer_r)
        else:
            sub = np.sin(2 * math.pi * (base_f + 3.0 * np.sin(2 * math.pi * 0.45 * t)) * t)
            fifth = np.sin(2 * math.pi * (base_f * 1.498) * t + 0.45 * np.sin(2 * math.pi * 2.1 * t))
            choir_l = _bandpass(nl, pf(260), pf(1450), sr) * (0.65 + 0.35 * np.sin(2 * math.pi * 1.3 * t))
            choir_r = _bandpass(nr, pf(300), pf(1650), sr) * (0.65 + 0.35 * np.cos(2 * math.pi * 1.15 * t))
            body = _mk_lr((0.48 * sub + 0.26 * fifth + 0.44 * choir_l) * swell, (0.48 * sub + 0.26 * fifth + 0.44 * choir_r) * swell)
        # Transient: Crystalline rune/harp chimes arpeggio
        ch_l = np.zeros(n)
        ch_r = np.zeros(n)
        ratios = (1.0, 1.25, 1.5, 1.875, 2.0, 2.5) if holy else (1.0, 1.189, 1.498, 1.782, 2.0, 2.378)
        mult = 2.0 if holy else 6.0
        for idx, ratio in enumerate(ratios):
            o_s = duration * (0.04 + idx * 0.095)
            f0 = pf(base_f * mult * ratio)
            bell = _modal_ping(t, o_s, [f0, f0 * 2.0 if holy else f0 * 2.756], [duration * 0.26, duration * 0.14], [0.28, 0.13])
            pan = 0.2 + 0.6 * (idx / max(1, len(ratios) - 1))
            ch_l += bell * (1.0 - pan)
            ch_r += bell * pan
        transient = _mk_lr(ch_l, ch_r)
        # Tail: Resonant cathedral shimmer
        tail = _mk_lr(
            _bandpass(nl, pf(480), pf(3600), sr) * np.exp(-t / max(0.3, duration * 0.55)) * 0.45 + ch_l * 0.35,
            _bandpass(nr, pf(520), pf(3800), sr) * np.exp(-t / max(0.3, duration * 0.55)) * 0.45 + ch_r * 0.35,
        )

    elif archetype in ("element_vortex", "vortex"):
        # Onset: Reverse-like vacuum suction hiss
        o_env = np.exp(-((u - 0.22) / 0.18) ** 2)
        onset = _mk_lr(
            _bandpass(nl, pf(800), pf(4800), sr) * o_env,
            _bandpass(nr, pf(900), pf(5200), sr) * o_env,
        )
        # Body: Downward gravitational pitch bend + swirling stereo chorus
        f_sweep = pf(132.0) * np.exp(-1.4 * u) + pf(36.0)
        core = np.sin(2.0 * math.pi * np.cumsum(f_sweep) / sr) * (0.65 + 0.35 * np.sin(2 * math.pi * 6.5 * t))
        sub = np.sin(2.0 * math.pi * pf(44.0) * t + 1.8 * np.sin(2 * math.pi * 1.6 * t))
        sw_l = _bandpass(nl, pf(130), pf(1250), sr) * (0.5 + 0.5 * np.sin(2 * math.pi * 2.4 * t))
        sw_r = _bandpass(nr, pf(145), pf(1350), sr) * (0.5 + 0.5 * np.cos(2 * math.pi * 2.4 * t))
        env = _env_ad(t, min(0.22, duration * 0.16), max(0.35, duration * 0.55))
        body = _mk_lr((0.55 * core + 0.32 * sub + 0.55 * sw_l) * env, (0.55 * core + 0.32 * sub + 0.55 * sw_r) * env)
        # Transient: Singularity collapse snap
        transient = _mk_lr(
            _bandpass(nl, pf(1200), pf(6200), sr) * np.exp(-t / 0.045),
            _bandpass(nr, pf(1350), pf(6600), sr) * np.exp(-t / 0.045),
        )
        # Tail: Deep abyss sub drone
        tail = _mk_lr(
            _one_pole_lowpass(nl, pf(280), sr) * np.exp(-t / max(0.35, duration * 0.55)),
            _one_pole_lowpass(nr, pf(300), sr) * np.exp(-t / max(0.35, duration * 0.55)),
        )

    elif archetype == "impact_explosion":
        # Onset: blast pre-suck
        onset = _mk_lr(
            _bandpass(nl, pf(120), pf(1200), sr) * np.exp(-t / 0.04) * 0.65,
            _bandpass(nr, pf(130), pf(1250), sr) * np.exp(-t / 0.04) * 0.65,
        )
        # Body: Massive seismic drop + broadband shockwave
        sub = _pitch_sweep(t, pf(165.0), pf(28.0), 0.11, sr) * np.exp(-t / max(0.28, duration * 0.36))
        blast_l = _one_pole_lowpass(nl, pf(640.0), sr) * _env_ad(t, 0.008, max(0.36, duration * 0.45))
        blast_r = _one_pole_lowpass(nr, pf(680.0), sr) * _env_ad(t, 0.008, max(0.36, duration * 0.45))
        body = _mk_lr(0.88 * sub + 0.78 * blast_l, 0.88 * sub + 0.78 * blast_r)
        # Transient: Shockwave crack + flying debris
        crack = _bandpass(nl, pf(800), pf(8500), sr) * np.exp(-t / 0.028)
        debris = np.zeros(n)
        for _ in range(22):
            idx = int(rng.integers(int(0.01 * sr), max(int(0.02 * sr) + 1, n - 400)))
            debris[idx:idx + 380] += rng.standard_normal(380) * np.exp(-np.arange(380) / float(rng.uniform(25, 110))) * 0.42
        deb_f = _bandpass(debris, pf(700), pf(5800), sr) * np.exp(-u * 1.2)
        transient = _mk_lr(0.85 * crack + 0.6 * deb_f, 0.85 * _bandpass(nr, pf(850), pf(8800), sr) * np.exp(-t / 0.028) + 0.6 * np.roll(deb_f, 55))
        # Tail: Cavernous boom rumble
        tail = _mk_lr(
            _one_pole_lowpass(nl, pf(220.0), sr) * _env_ad(t, 0.05, max(0.45, duration * 0.58)),
            _one_pole_lowpass(nr, pf(240.0), sr) * _env_ad(t, 0.05, max(0.45, duration * 0.58)),
        )

    elif archetype == "impact_material":
        if flavor == "glass_shatter":
            onset = _mk_lr(_bandpass(nl, pf(2400), pf(9000), sr) * np.exp(-t / 0.018), _bandpass(nr, pf(2500), pf(9200), sr) * np.exp(-t / 0.018))
            body = _mk_lr(_pitch_sweep(t, pf(260), pf(90), 0.025, sr) * np.exp(-t / 0.06) * 0.55)
            sh_l, sh_r = np.zeros(n), np.zeros(n)
            for i in range(24):
                o_s = 0.0 if i < 6 else float(rng.uniform(0.02, duration * 0.62))
                f0 = pf(float(rng.uniform(2400.0, 8800.0)))
                p = _modal_ping(t, o_s, [f0, f0 * 1.37], [float(rng.uniform(0.025, 0.14)), 0.05], [0.24, 0.12])
                pan = float(rng.uniform(0.08, 0.92))
                sh_l += p * (1.0 - pan)
                sh_r += p * pan
            transient = _mk_lr(sh_l, sh_r)
            tail = _mk_lr(_bandpass(nl, pf(3200), pf(11000), sr) * np.exp(-t / 0.22) * 0.45, _bandpass(nr, pf(3400), pf(11200), sr) * np.exp(-t / 0.22) * 0.45)
        elif flavor == "wood_crate":
            onset = _mk_lr(_bandpass(nl, pf(280), pf(1600), sr) * np.exp(-t / 0.025), _bandpass(nr, pf(300), pf(1650), sr) * np.exp(-t / 0.025))
            wood_modes = [pf(190), pf(340), pf(620), pf(1150)]
            body = _mk_lr(
                _modal_ping(t, 0.0, wood_modes, [0.09, 0.07, 0.05, 0.035], [0.6, 0.5, 0.35, 0.25]),
                _modal_ping(t, 0.004, [m * 1.03 for m in wood_modes], [0.09, 0.07, 0.05, 0.035], [0.55, 0.48, 0.34, 0.24]),
            )
            spl_l, spl_r = np.zeros(n), np.zeros(n)
            for i in range(10):
                o_s = float(rng.uniform(0.0, min(0.32, duration * 0.4)))
                f0 = pf(float(rng.uniform(520, 2200)))
                crack = _modal_ping(t, o_s, [f0, f0 * 1.82], [0.025, 0.015], [0.35, 0.22])
                pan = float(rng.uniform(0.2, 0.8))
                spl_l += crack * (1.0 - pan)
                spl_r += crack * pan
            transient = _mk_lr(spl_l + 0.55 * _bandpass(nl, pf(900), pf(5200), sr) * np.exp(-t / 0.022), spl_r + 0.55 * _bandpass(nr, pf(950), pf(5400), sr) * np.exp(-t / 0.022))
            tail = _mk_lr(_bandpass(nl, pf(220), pf(1400), sr) * np.exp(-t / 0.16) * 0.5, _bandpass(nr, pf(240), pf(1500), sr) * np.exp(-t / 0.16) * 0.5)
        elif flavor == "rock_crumble":
            onset = _mk_lr(_one_pole_lowpass(nl, pf(480), sr) * np.exp(-t / 0.05) * 0.65)
            body = _mk_lr(
                _pitch_sweep(t, pf(125), pf(38), 0.07, sr) * np.exp(-t / 0.22) * 0.8 + _bandpass(nl, pf(90), pf(620), sr) * np.exp(-t / 0.38) * 0.55,
                _pitch_sweep(t, pf(122), pf(38), 0.07, sr) * np.exp(-t / 0.22) * 0.8 + _bandpass(nr, pf(100), pf(650), sr) * np.exp(-t / 0.38) * 0.55,
            )
            tr_l, tr_r = np.zeros(n), np.zeros(n)
            for _ in range(18):
                o_s = float(rng.uniform(0.0, duration * 0.65))
                idx = int(o_s * sr)
                seg = min(900, n - idx)
                if seg > 20:
                    burst = rng.standard_normal(seg) * np.exp(-np.arange(seg) / float(rng.uniform(65, 220))) * float(rng.uniform(0.25, 0.65))
                    pan = float(rng.uniform(0.15, 0.85))
                    tr_l[idx:idx + seg] += burst * (1.0 - pan)
                    tr_r[idx:idx + seg] += burst * pan
            transient = _mk_lr(_bandpass(tr_l, pf(320), pf(3400), sr), _bandpass(tr_r, pf(340), pf(3600), sr))
            tail = _mk_lr(_bandpass(nl, pf(120), pf(1200), sr) * np.exp(-t / max(0.25, duration * 0.45)) * 0.65, _bandpass(nr, pf(130), pf(1250), sr) * np.exp(-t / max(0.25, duration * 0.45)) * 0.65)
        else:
            # Heavy thud
            onset = _mk_lr(_one_pole_lowpass(nl, pf(280), sr) * np.exp(-t / 0.03) * 0.55)
            body = _mk_lr(_pitch_sweep(t, pf(115), pf(34), 0.06, sr) * np.exp(-t / 0.22) * 1.1)
            transient = _mk_lr(_bandpass(nl, pf(140), pf(1400), sr) * np.exp(-t / 0.025) * 0.85, _bandpass(nr, pf(150), pf(1500), sr) * np.exp(-t / 0.025) * 0.85)
            tail = _mk_lr(_one_pole_lowpass(nl, pf(180), sr) * np.exp(-t / 0.28) * 0.65, _one_pole_lowpass(nr, pf(190), sr) * np.exp(-t / 0.28) * 0.65)

    elif archetype == "scifi_gun":
        if flavor == "pistol_reload":
            # 3 crisp mechanical clicks: mag out (0.02s), mag in (0.28s), slide rack (0.58s)
            c1 = _modal_ping(t, 0.01, [pf(1450), pf(2920), pf(4800)], [0.035, 0.025, 0.018], [0.45, 0.35, 0.22])
            c2 = _modal_ping(t, duration * 0.28, [pf(720), pf(1820), pf(3600)], [0.05, 0.03, 0.02], [0.58, 0.42, 0.25])
            c3 = _modal_ping(t, duration * 0.58, [pf(1180), pf(2650), pf(5400)], [0.06, 0.04, 0.025], [0.6, 0.48, 0.3])
            onset = _mk_lr(c1 + _bandpass(nl, pf(1800), pf(6400), sr) * np.exp(-t / 0.025) * 0.45)
            body = _mk_lr(c2, np.roll(c2, 10))
            slide = _bandpass(nl, pf(2200), pf(8500), sr) * np.exp(-((t - duration * 0.56) / 0.035) ** 2) * 0.7
            transient = _mk_lr(c3 + slide, np.roll(c3, 12) + slide)
            tail = _mk_lr(_bandpass(nr, pf(900), pf(4200), sr) * np.exp(-np.maximum(0.0, t - duration * 0.6) / 0.1) * (t >= duration * 0.58) * 0.4)
        else:
            shots = [0.0, 0.11, 0.22] if flavor == "rifle_burst" else [0.0]
            heavy = flavor == "heavy_sniper"
            b_l, b_r, tr_l, tr_r = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
            for s_t in shots:
                dt = np.maximum(0.0, t - s_t)
                act = (t >= s_t).astype(np.float64)
                punch_s = _pitch_sweep(dt, pf(210 if not heavy else 155), pf(42 if not heavy else 30), 0.035 if not heavy else 0.07, sr) * np.exp(-dt / (0.08 if not heavy else 0.2)) * act
                blast = _one_pole_lowpass(nl, pf(1400 if not heavy else 880), sr) * np.exp(-dt / (0.065 if not heavy else 0.18)) * act
                crack = _bandpass(nl, pf(1800), pf(11000), sr) * np.exp(-dt / 0.016) * act
                bolt = _modal_ping(t, s_t + 0.04, [pf(1850), pf(3950)], [0.022, 0.015], [0.25, 0.18])
                b_l += 0.85 * punch_s + 0.72 * blast
                b_r += 0.85 * punch_s + 0.72 * _one_pole_lowpass(nr, pf(1450 if not heavy else 920), sr) * np.exp(-dt / (0.065 if not heavy else 0.18)) * act
                tr_l += 1.05 * crack + 0.45 * bolt
                tr_r += 1.05 * _bandpass(nr, pf(1900), pf(11200), sr) * np.exp(-dt / 0.016) * act + 0.42 * bolt
            onset = _mk_lr(_bandpass(nl, pf(900), pf(5200), sr) * np.exp(-t / 0.012) * 0.55)
            body = _mk_lr(b_l, b_r)
            transient = _mk_lr(tr_l, tr_r)
            tail = _mk_lr(
                _bandpass(nl, pf(140), pf(1200), sr) * _env_ad(t, 0.03, max(0.22, duration * 0.48)) * (0.95 if heavy else 0.65),
                _bandpass(nr, pf(160), pf(1300), sr) * _env_ad(t, 0.03, max(0.22, duration * 0.48)) * (0.95 if heavy else 0.65),
            )

    elif archetype == "scifi_energy":
        if flavor == "energy_charge":
            f_up = pf(110.0) * (1.0 + 7.5 * (u ** 1.7))
            ph = 2.0 * math.pi * np.cumsum(f_up) / sr
            ramp = (0.55 * np.sin(ph) + 0.28 * np.sin(2.0 * ph) + 0.18 * np.sin(3.0 * ph + 2.0 * np.sin(2 * math.pi * 18 * t))) * (u ** 0.75) * np.exp(-np.maximum(0.0, u - 0.86) * 14.0)
            onset = _mk_lr(_bandpass(nl, pf(400), pf(3200), sr) * (u ** 1.4) * np.exp(-np.maximum(0.0, u - 0.88) * 12.0))
            body = _mk_lr(ramp, np.roll(ramp, 14))
            transient = _mk_lr(_modal_ping(t, duration * 0.82, [pf(1240), pf(2480), pf(3720)], [0.16, 0.12, 0.08], [0.55, 0.35, 0.22]))
            tail = _mk_lr(_bandpass(nr, pf(600), pf(4800), sr) * np.exp(-np.maximum(0.0, t - duration * 0.78) / 0.18) * (t >= duration * 0.78) * 0.6)
        elif flavor == "laser_fire":
            onset = _mk_lr(_bandpass(nl, pf(1800), pf(8800), sr) * np.exp(-t / 0.02) * 0.6)
            f_dn = pf(2600.0) * np.exp(-t / 0.085) + pf(190.0)
            ph = 2.0 * math.pi * np.cumsum(f_dn) / sr
            laser = (np.sin(ph + 2.4 * np.sin(2 * math.pi * pf(310) * t)) * 0.75 + 0.32 * np.sin(2 * ph)) * np.exp(-t / max(0.14, duration * 0.34))
            body = _mk_lr(laser, np.roll(laser, 11))
            transient = _mk_lr(_pitch_sweep(t, pf(4200), pf(600), 0.018, sr) * np.exp(-t / 0.03) * 0.85)
            tail = _mk_lr(_bandpass(nl, pf(500), pf(3600), sr) * np.exp(-t / max(0.16, duration * 0.38)) * 0.55, _bandpass(nr, pf(550), pf(3800), sr) * np.exp(-t / max(0.16, duration * 0.38)) * 0.55)
        else:
            # Heavy mech step: servo whine onset + massive metallic stomp + pneumatic hiss tail
            servo_f = pf(280.0) * (1.0 + 0.65 * np.exp(-((t - 0.08) / 0.06) ** 2))
            onset = _mk_lr(np.sin(2 * math.pi * np.cumsum(servo_f) / sr) * np.exp(-((t - 0.06) / 0.06) ** 2) * 0.55)
            body = _mk_lr(_pitch_sweep(t, pf(120), pf(32), 0.075, sr) * np.exp(-t / 0.25) * 1.05)
            clank = _modal_ping(t, 0.0, [pf(240), pf(580), pf(1120), pf(2340)], [0.14, 0.1, 0.07, 0.04], [0.5, 0.4, 0.3, 0.2])
            transient = _mk_lr(clank + _bandpass(nl, pf(600), pf(4200), sr) * np.exp(-t / 0.035) * 0.6)
            tail = _mk_lr(_bandpass(nl, pf(1400), pf(6500), sr) * _env_ad(t, 0.04, 0.24) * 0.55, _bandpass(nr, pf(1500), pf(6800), sr) * _env_ad(t, 0.04, 0.24) * 0.55)

    elif archetype == "foley_step":
        if flavor == "step_grass":
            onset = _mk_lr(_bandpass(nl, pf(900), pf(4800), sr) * _env_ad(t, 0.015, 0.08) * 0.7)
            body = _mk_lr(_bandpass(nl, pf(420), pf(2400), sr) * _env_ad(t, 0.02, 0.12) * 0.85, _bandpass(nr, pf(460), pf(2600), sr) * _env_ad(t, 0.02, 0.12) * 0.85)
            transient = _mk_lr(_bandpass(nl, pf(2200), pf(7600), sr) * np.exp(-t / 0.03) * 0.55)
            tail = _mk_lr(_bandpass(nr, pf(1200), pf(5200), sr) * np.exp(-t / 0.14) * 0.4)
        elif flavor == "step_metal":
            onset = _mk_lr(_bandpass(nl, pf(600), pf(3200), sr) * np.exp(-t / 0.018) * 0.5)
            body = _mk_lr(_modal_ping(t, 0.0, [pf(280), pf(640), pf(1340), pf(2680)], [0.14, 0.11, 0.08, 0.05], [0.52, 0.44, 0.34, 0.22]))
            transient = _mk_lr(_bandpass(nl, pf(1600), pf(7800), sr) * np.exp(-t / 0.014) * 0.9, _bandpass(nr, pf(1750), pf(8000), sr) * np.exp(-t / 0.014) * 0.9)
            tail = _mk_lr(body[:, 0] * 0.55, np.roll(body[:, 1], 22) * 0.55)
        elif flavor == "step_water":
            onset = _mk_lr(_bandpass(nl, pf(450), pf(2600), sr) * np.exp(-t / 0.03) * 0.75)
            # Bubbly splash modulation
            bub = np.zeros(n)
            for _ in range(14):
                o_s = float(rng.uniform(0.01, duration * 0.55))
                dt = np.maximum(0.0, t - o_s)
                act = (t >= o_s).astype(np.float64)
                f0 = pf(float(rng.uniform(320, 1400)))
                bub += np.sin(2 * math.pi * (f0 * (1.0 + 1.8 * dt)) * dt) * np.exp(-dt / 0.032) * act * 0.25
            body = _mk_lr(_bandpass(nl, pf(600), pf(4200), sr) * _env_ad(t, 0.015, 0.16) * 0.78 + bub, _bandpass(nr, pf(650), pf(4500), sr) * _env_ad(t, 0.015, 0.16) * 0.78 + np.roll(bub, 30))
            transient = _mk_lr(_bandpass(nl, pf(1800), pf(8200), sr) * np.exp(-t / 0.025) * 0.85, _bandpass(nr, pf(1950), pf(8500), sr) * np.exp(-t / 0.025) * 0.85)
            tail = _mk_lr(_bandpass(nl, pf(900), pf(5200), sr) * np.exp(-t / 0.2) * 0.55, _bandpass(nr, pf(950), pf(5400), sr) * np.exp(-t / 0.2) * 0.55)
        elif flavor in ("roll_cloth", "roll_leather", "roll_stone", "roll_grass"):
            # Multi-band Gaussian-enveloped foley roll: smooth organic surface friction modulated by
            # band-limited random texture envelopes (avoiding synthetic STFT sweeps and brittle impulse crackles).
            pink_l = _colored_noise(rng, n, 1.0)
            pink_r = _colored_noise(rng, n, 1.0)
            brown_l = _colored_noise(rng, n, 1.8)
            env_sw = np.exp(-((u - 0.36) / 0.24) ** 2)
            env_body = np.exp(-((u - 0.45) / 0.26) ** 2)
            env_tuck = np.exp(-((u - 0.28) / 0.14) ** 2)
            env_settle = np.exp(-((u - 0.68) / 0.17) ** 2)
            # Smooth irregular micro-dynamics (18-32 Hz low-passed noise) gives natural surface rustle without digital crackle.
            tex_env = _one_pole_lowpass(np.abs(rng.standard_normal(n)), 24.0, sr)
            tex_env = np.clip(tex_env / (float(np.mean(tex_env)) + 1e-9), 0.35, 1.85)
            cloth_l = _bandpass(nl, pf(280), pf(1900), sr) * env_sw * 0.84
            cloth_r = _bandpass(nr, pf(320), pf(2100), sr) * env_sw * 0.84
            cloth_mid = _bandpass(nl, pf(180), pf(1150), sr) * env_body * 0.74
            cloth_hi = _bandpass(nl, pf(1100), pf(4200), sr) * np.exp(-((u - 0.32) / 0.14) ** 2) * 0.42
            cloth_tail = _bandpass(nr, pf(340), pf(2200), sr) * (np.exp(-t / 0.24) * 0.36 + env_settle * 0.34)
            if flavor == "roll_stone":
                # Heavy cloth roll + grounded body-weight impact + organic modulated stone scrape + soft settling brush.
                thump = (
                    _pitch_sweep(np.maximum(0.0, t - 0.08), pf(95), pf(42), 0.045, sr) * (t >= 0.08) * np.exp(-np.maximum(0.0, t - 0.08) / 0.10) * 0.38
                    + _bandpass(brown_l, pf(52), pf(185), sr) * (0.95 * env_tuck + 0.7 * env_body)
                )
                scrape_l = _bandpass(pink_l, pf(520), pf(2900), sr) * env_body * tex_env * 0.68
                scrape_r = _bandpass(pink_r, pf(560), pf(3100), sr) * env_body * tex_env * 0.68
                grit_l = _bandpass(pink_l, pf(1500), pf(4800), sr) * np.exp(-((u - 0.42) / 0.18) ** 2) * (tex_env ** 1.4) * 0.34
                onset = _mk_lr(0.88 * cloth_l + 0.62 * thump, 0.88 * cloth_r + 0.62 * thump)
                body = _mk_lr(0.85 * thump + 0.72 * cloth_mid + 0.58 * scrape_l, 0.85 * thump + 0.72 * cloth_mid + 0.58 * scrape_r)
                transient = _mk_lr(0.58 * cloth_hi + 0.52 * scrape_l + 0.45 * grit_l, 0.58 * cloth_hi + 0.52 * scrape_r + 0.45 * grit_l)
                tail = _mk_lr(0.68 * cloth_tail + 0.32 * scrape_r * env_settle)
            elif flavor == "roll_grass":
                # Grounded earth compression + natural cloth/turf roll + lush irregular grass rustle (smooth, never brittle).
                thump = (
                    _pitch_sweep(np.maximum(0.0, t - 0.07), pf(88), pf(38), 0.045, sr) * (t >= 0.07) * np.exp(-np.maximum(0.0, t - 0.07) / 0.11) * 0.36
                    + _bandpass(brown_l, pf(48), pf(170), sr) * (0.95 * env_tuck + 0.72 * env_body)
                )
                grass_l = _bandpass(pink_l, pf(750), pf(3800), sr) * env_sw * (0.55 + 0.55 * tex_env) * 0.68
                grass_r = _bandpass(pink_r, pf(800), pf(4000), sr) * env_body * (0.55 + 0.55 * tex_env) * 0.68
                leaf_hi = _bandpass(nl, pf(2400), pf(6200), sr) * np.exp(-((u - 0.38) / 0.18) ** 2) * (tex_env ** 1.5) * 0.28
                onset = _mk_lr(0.82 * cloth_l + 0.65 * thump + 0.38 * grass_l, 0.82 * cloth_r + 0.65 * thump + 0.38 * grass_r)
                body = _mk_lr(0.85 * thump + 0.76 * cloth_mid + 0.62 * grass_l, 0.85 * thump + 0.76 * cloth_mid + 0.62 * grass_r)
                transient = _mk_lr(0.48 * cloth_hi + 0.62 * grass_l + 0.45 * leaf_hi, 0.48 * cloth_hi + 0.62 * grass_r + 0.45 * leaf_hi)
                tail = _mk_lr(0.62 * cloth_tail + 0.42 * grass_r * env_settle)
            elif flavor == "roll_leather":
                # Grounded heavy cloth-and-leather brush + warm muffled tumble + smooth damped hide flexes.
                thump = (
                    _pitch_sweep(np.maximum(0.0, t - 0.08), pf(92), pf(42), 0.042, sr) * (t >= 0.08) * np.exp(-np.maximum(0.0, t - 0.08) / 0.10) * 0.34
                    + _bandpass(brown_l, pf(52), pf(175), sr) * (0.92 * env_tuck + 0.68 * env_body)
                )
                hide_l = _bandpass(brown_l, pf(150), pf(680), sr) * np.exp(-((u - 0.42) / 0.21) ** 2) * 0.85
                hide_r = _bandpass(pink_r, pf(165), pf(720), sr) * np.exp(-((u - 0.44) / 0.21) ** 2) * 0.74
                flex_env = (
                    0.75 * np.exp(-((u - 0.24) / 0.055) ** 2)
                    + 1.0 * np.exp(-((u - 0.48) / 0.07) ** 2)
                    + 0.55 * np.exp(-((u - 0.67) / 0.055) ** 2)
                )
                flex = _bandpass(pink_l, pf(240), pf(1150), sr) * flex_env * (0.65 + 0.4 * tex_env) * 0.62
                onset = _mk_lr(0.84 * cloth_l + 0.65 * thump, 0.84 * cloth_r + 0.65 * thump)
                body = _mk_lr(0.82 * thump + 0.8 * hide_l + 0.64 * cloth_mid, 0.82 * thump + 0.8 * hide_r + 0.64 * cloth_mid)
                transient = _mk_lr(0.64 * cloth_hi + 0.78 * flex, 0.64 * cloth_hi + 0.72 * flex)
                tail = _mk_lr(0.62 * cloth_tail + 0.34 * hide_r * env_settle)
            else:
                # Cloth combat roll: natural airy fabric swoosh + subtle tucked body weight + clean cloth settle.
                thump = _bandpass(brown_l, pf(58), pf(185), sr) * (0.72 * env_tuck + 0.46 * env_body)
                onset = _mk_lr(cloth_l + 0.38 * thump, cloth_r + 0.38 * thump)
                body = _mk_lr(0.84 * cloth_mid + 0.6 * thump)
                transient = _mk_lr(cloth_hi)
                tail = _mk_lr(cloth_tail)
        elif flavor.startswith("land_") or flavor == "jump_land":
            # Realistic body landing: tightly damped sub-weight (consistent mass across seeds) + brown-noise body thud
            # + 2-foot micro-stagger (stays 1 event) + surface-specific contact texture + natural gear/cloth settle.
            heavy = weight == "heavy"
            light = weight == "light"
            mat = material
            pink_l = _colored_noise(rng, n, 1.0)
            brown_l = _colored_noise(rng, n, 2.0)
            stagger = 0.015 if heavy else (0.008 if light else 0.011)
            t2 = np.maximum(0.0, t - stagger)
            a2 = (t >= stagger).astype(np.float64)
            # Consistent physical body mass: tightly damped sub-bass drop + damped brown noise (never boomy, never thin)
            if heavy:
                sub_mass = _pitch_sweep(t, pf(90.0 if mat == "grass" else 98.0), pf(30.0 if mat == "grass" else 34.0), 0.032, sr) * np.exp(-t / (0.084 if mat == "grass" else 0.080)) * 1.04
            elif light:
                sub_mass = _pitch_sweep(t, pf(148.0), pf(58.0), 0.018, sr) * np.exp(-t / 0.036) * 0.48
            else:
                sub_mass = _pitch_sweep(t, pf(115.0), pf(42.0), 0.024, sr) * np.exp(-t / 0.058) * 0.68
            body_lo = pf(36.0 if heavy else (74.0 if light else 52.0))
            body_hi = pf(148.0 if heavy else (245.0 if light else 185.0))
            body_dec = 0.080 if heavy else (0.038 if light else 0.055)
            thud_env = _env_ad(t, 0.003, body_dec) + 0.62 * _env_ad(t2, 0.003, body_dec * 0.9) * a2
            thud = _bandpass(brown_l, body_lo, body_hi, sr) * thud_env + sub_mass
            res_f = pf(66.0 if heavy else (118.0 if light else 90.0))
            res = _bandpass(brown_l, res_f * 0.8, res_f * 1.25, sr) * _env_ad(t, 0.004, body_dec * 1.15) * (0.42 if heavy else 0.30)
            settle_env = _env_ad(np.maximum(0.0, t - 0.022), 0.014, 0.115 if heavy else (0.058 if light else 0.075)) * (t >= 0.022)
            settle = _bandpass(pink_l, pf(280), pf(1450), sr) * settle_env * (0.36 if heavy else (0.16 if light else 0.22))
            if mat == "grass":
                # Soft damped earth turf impact + lush organic grass/foliage crush that settles naturally
                slap_env = _env_ad(t, 0.004, 0.036 if heavy else 0.028) + 0.6 * _env_ad(t2, 0.004, 0.032 if heavy else 0.025) * a2
                turf = _bandpass(pink_l, pf(140), pf(720), sr) * slap_env * (0.68 if heavy else 0.56)
                if heavy:
                    bed = _bandpass(pink_l, pf(380), pf(2200), sr) * _env_ad(t, 0.005, 0.11) * 0.64
                    stalk_l, _ = _grain_cloud(rng, n, 76, (0.0, 0.17), (2.2, 6.0), (0.18, 0.52), sr, stereo=False, band=(pf(760), pf(3200)))
                    leaf_l, _ = _grain_cloud(rng, n, 42, (0.0, 0.19), (1.2, 3.4), (0.10, 0.30), sr, stereo=False, band=(pf(2600), pf(5800)))
                    crunch = bed + (0.65 * stalk_l + 0.32 * leaf_l) * np.exp(-t / 0.115)
                    onset = _mk_lr(0.75 * turf + 0.5 * crunch)
                    body = _mk_lr(1.15 * thud + res + 0.58 * turf)
                    transient = _mk_lr(0.82 * crunch + 0.44 * turf)
                    tail = _mk_lr(settle + 0.4 * (bed + 0.45 * stalk_l) * np.exp(-t / 0.14))
                else:
                    g_dur = 0.072 if light else 0.095
                    stalk_l, _ = _grain_cloud(rng, n, 38, (0.0, g_dur), (1.5, 4.8), (0.28, 0.85), sr, stereo=False, band=(pf(1150), pf(4000)))
                    leaf_l, _ = _grain_cloud(rng, n, 32, (0.0, g_dur * 1.2), (0.8, 2.5), (0.20, 0.68), sr, stereo=False, band=(pf(3600), pf(8200)))
                    crunch_env = np.exp(-t / (0.042 if light else 0.056))
                    crunch = (0.78 * stalk_l + 0.58 * leaf_l) * crunch_env
                    onset = _mk_lr(0.75 * turf + 0.55 * crunch)
                    body = _mk_lr(0.92 * thud + res + 0.54 * turf)
                    transient = _mk_lr(0.92 * crunch + 0.38 * turf)
                    tail = _mk_lr(settle + 0.38 * leaf_l * np.exp(-t / (0.062 if light else 0.075)))
            elif mat == "wood":
                modes = [pf(128), pf(268), pf(510), pf(960)]
                dec_s = 1.25 if heavy else (0.75 if light else 1.0)
                plank = _modal_ping(t, 0.0, modes, [0.065 * dec_s, 0.045 * dec_s, 0.028 * dec_s, 0.016 * dec_s], [0.55, 0.42, 0.25, 0.14])
                plank += 0.55 * _modal_ping(t, stagger, [m * 1.04 for m in modes], [0.055 * dec_s, 0.038 * dec_s, 0.024 * dec_s, 0.014 * dec_s], [0.5, 0.38, 0.22, 0.12])
                slap = _bandpass(pink_l, pf(500), pf(2800), sr) * (_env_ad(t, 0.001, 0.016) + 0.55 * _env_ad(t2, 0.001, 0.014) * a2)
                onset = _mk_lr(0.7 * slap)
                body = _mk_lr(0.95 * thud + 0.65 * plank + res)
                transient = _mk_lr(0.85 * slap + 0.45 * plank)
                tail = _mk_lr(settle + 0.35 * plank * np.exp(-t / 0.08))
            elif mat == "metal":
                modes = [pf(210), pf(485), pf(1040), pf(2180)]
                plate = _modal_ping(t, 0.0, modes, [0.11, 0.08, 0.05, 0.03], [0.45, 0.38, 0.28, 0.18])
                plate += 0.5 * _modal_ping(t, stagger, [m * 1.03 for m in modes], [0.09, 0.07, 0.04, 0.025], [0.4, 0.32, 0.24, 0.15])
                clank = _bandpass(pink_l, pf(900), pf(5800), sr) * (_env_ad(t, 0.001, 0.014) + 0.5 * _env_ad(t2, 0.001, 0.012) * a2)
                onset = _mk_lr(0.65 * clank)
                body = _mk_lr(0.9 * thud + 0.7 * plate + res)
                transient = _mk_lr(0.95 * clank + 0.5 * plate)
                tail = _mk_lr(settle + 0.45 * plate)
            elif mat == "dirt":
                soil_env = _env_ad(t, 0.003, 0.028) + 0.6 * _env_ad(t2, 0.003, 0.024) * a2
                pat = _bandpass(pink_l, pf(220), pf(1400), sr) * soil_env * 0.65
                grit_l, _ = _grain_cloud(rng, n, 42 if heavy else 26, (0.0, 0.12 if heavy else 0.07), (1.2, 4.5), (0.3, 0.85), sr, stereo=False, band=(pf(700), pf(4400)))
                onset = _mk_lr(0.75 * pat)
                body = _mk_lr((1.1 if heavy else 0.85) * thud + res + 0.45 * pat)
                transient = _mk_lr(0.7 * pat + 0.85 * grit_l * np.exp(-t / (0.08 if heavy else 0.045)))
                tail = _mk_lr(settle + 0.35 * grit_l * np.exp(-t / 0.1))
            else:
                # Stone landing: solid hard-sole slap (2-foot micro-stagger) + stone knock + restrained natural grit + damped body weight.
                slap_env = _env_ad(t, 0.001, 0.016 if light else 0.022) + 0.62 * _env_ad(t2, 0.001, 0.014 if light else 0.018) * a2
                slap = _bandpass(pink_l, pf(380), pf(2500), sr) * slap_env
                # Deterministic short sole-to-stone knock keeps hard-boot contact consistent across every seed.
                boot_tap = _pitch_sweep(t, pf(420), pf(145), 0.006, sr) * np.exp(-t / 0.011) * (0.42 if heavy else 0.28)
                knock = _bandpass(brown_l, pf(180), pf(620), sr) * (_env_ad(t, 0.001, 0.020) + 0.55 * _env_ad(t2, 0.001, 0.016) * a2) * 0.58 + boot_tap
                crack = _bandpass(pink_l, pf(1300), pf(4800), sr) * (_env_ad(t, 0.001, 0.008) + 0.5 * _env_ad(t2, 0.001, 0.007) * a2)
                grit_l, _ = _grain_cloud(rng, n, 14 if heavy else (9 if light else 12), (0.004, 0.12 if heavy else 0.055), (1.0, 3.2), (0.14, 0.46), sr, stereo=False, band=(pf(1400), pf(4800)))
                grit = grit_l * np.exp(-t / (0.085 if heavy else 0.042))
                onset = _mk_lr(0.75 * slap + 0.55 * knock + 0.3 * crack)
                body = _mk_lr((1.24 if heavy else (0.86 if light else 1.0)) * thud + res + 0.48 * knock)
                transient = _mk_lr((0.76 if light else 0.9) * slap + 0.42 * crack + (0.42 if heavy else 0.45) * grit)
                tail = _mk_lr(settle + 0.34 * grit)
        elif flavor == "punch_hit":
            onset = _mk_lr(_bandpass(nl, pf(380), pf(2800), sr) * np.exp(-t / 0.022) * 0.65)
            body = _mk_lr(_pitch_sweep(t, pf(145), pf(44), 0.032, sr) * np.exp(-t / 0.11) * 1.1)
            transient = _mk_lr(_bandpass(nl, pf(700), pf(5200), sr) * np.exp(-t / 0.016) * 1.1, _bandpass(nr, pf(750), pf(5400), sr) * np.exp(-t / 0.016) * 1.1)
            tail = _mk_lr(_one_pole_lowpass(nl, pf(360), sr) * np.exp(-t / 0.14) * 0.55)
        else:
            # Stone footstep
            onset = _mk_lr(_bandpass(nl, pf(400), pf(2600), sr) * np.exp(-t / 0.012) * 0.55)
            body = _mk_lr(_pitch_sweep(t, pf(185), pf(65), 0.018, sr) * np.exp(-t / 0.055) * 0.85 + _bandpass(nl, pf(320), pf(1800), sr) * np.exp(-t / 0.04) * 0.55)
            transient = _mk_lr(_bandpass(nl, pf(1200), pf(6400), sr) * np.exp(-t / 0.012) * 0.95, _bandpass(nr, pf(1300), pf(6800), sr) * np.exp(-t / 0.012) * 0.95)
            tail = _mk_lr(_bandpass(nl, pf(350), pf(2200), sr) * np.exp(-t / 0.08) * 0.45)

    elif archetype == "mech_gear":
        if flavor == "hydraulic_lift":
            hum_f = pf(92.0) * (1.0 + 0.42 * (1.0 - np.exp(-t / 0.45)))
            ph = 2.0 * math.pi * np.cumsum(hum_f) / sr
            hum = (0.55 * np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.14 * np.sin(3 * ph)) * _env_ad(t, 0.12, max(0.5, duration * 0.7))
            onset = _mk_lr(_bandpass(nl, pf(1600), pf(6400), sr) * np.exp(-t / 0.12) * 0.65)
            body = _mk_lr(hum, np.roll(hum, 16))
            transient = _mk_lr(_modal_ping(t, 0.02, [pf(460), pf(1280)], [0.09, 0.06], [0.5, 0.35]))
            tail = _mk_lr(_bandpass(nr, pf(280), pf(1600), sr) * _env_ad(t, 0.15, max(0.45, duration * 0.65)) * 0.55)
        else:
            # Chest unlock or lever click
            is_chest = flavor == "chest_unlock"
            p1 = _modal_ping(t, 0.0, [pf(1280), pf(2740), pf(4900)], [0.04, 0.028, 0.018], [0.52, 0.4, 0.25])
            p2 = _modal_ping(t, 0.14 if is_chest else 0.08, [pf(680), pf(1620), pf(3280)], [0.08, 0.05, 0.03], [0.65, 0.48, 0.28])
            onset = _mk_lr(p1)
            body = _mk_lr(p2, np.roll(p2, 12))
            if is_chest:
                creak = _bandpass(nl, pf(340), pf(1650), sr) * np.exp(-((t - 0.46) / 0.16) ** 2) * 0.65
                transient = _mk_lr(p1 * 0.5 + creak, p2 * 0.4 + _bandpass(nr, pf(380), pf(1800), sr) * np.exp(-((t - 0.46) / 0.16) ** 2) * 0.65)
            else:
                transient = _mk_lr(_bandpass(nl, pf(1600), pf(7600), sr) * np.exp(-np.maximum(0.0, t - 0.08) / 0.016) * (t >= 0.08) * 0.9)
            tail = _mk_lr(_bandpass(nr, pf(400), pf(2200), sr) * np.exp(-t / 0.2) * 0.38)

    elif archetype in ("ambient_loop", "ambient"):
        # Mathematically seamless loops: when loop=True, render one exact period N_L using circularly periodic
        # colored noise, integer-cycle modulations, tiled filtering and wrapped grains so t=0 and t=L match identically.
        L = max(1.0, float(loop_period or duration))
        np_len = max(1024, int(round(L * sr))) if loop else n
        tp = np.arange(np_len, dtype=np.float64) / sr
        fade = np.ones(np_len) if loop else np.minimum(np.clip(tp / 0.25, 0.0, 1.0), np.clip((duration - tp) / 0.28, 0.0, 1.0))
        bp = _periodic_bandpass if loop else _bandpass
        w1 = 2.0 * math.pi / (np_len / sr)
        ph1, ph2, ph3 = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0, 2 * math.pi))
        pink_l = _colored_noise(rng, np_len, 1.0)
        pink_r = _colored_noise(rng, np_len, 1.0)
        brown_l = _colored_noise(rng, np_len, 1.9)
        brown_r = _colored_noise(rng, np_len, 1.9)
        if flavor == "campfire":
            flicker_l = 0.78 + 0.08 * np.sin(w1 * tp + ph3) + 0.09 * np.sin(2 * w1 * tp + ph1) + 0.06 * np.sin(3 * w1 * tp + ph2) + 0.04 * np.sin(5 * w1 * tp + ph3)
            flicker_r = 0.78 + 0.08 * np.cos(w1 * tp + ph3 + 0.4) + 0.09 * np.cos(2 * w1 * tp + ph1 + 0.6) + 0.06 * np.sin(4 * w1 * tp + ph2) + 0.04 * np.cos(5 * w1 * tp + ph3)
            rumble_l = bp(brown_l, pf(48), pf(195), sr) * flicker_l * 0.82 * fade
            rumble_r = bp(brown_r, pf(52), pf(205), sr) * flicker_r * 0.82 * fade
            flame_l = bp(brown_l, pf(180), pf(520), sr) * (0.72 + 0.28 * np.sin(3 * w1 * tp + ph2) ** 2) * 0.44 * fade
            flame_r = bp(brown_r, pf(190), pf(550), sr) * (0.72 + 0.28 * np.cos(3 * w1 * tp + ph1) ** 2) * 0.44 * fade
            if loop:
                pop_l, pop_r = _periodic_grain_cloud(rng, np_len, max(10, int(L * 3.2)), (1.1, 3.4), (0.30, 0.90), sr, stereo=True, band=(pf(950), pf(3400)))
                spark_l, spark_r = _periodic_grain_cloud(rng, np_len, max(48, int(L * 14)), (0.35, 1.4), (0.20, 0.80), sr, stereo=True, band=(pf(3400), pf(9600)))
            else:
                pop_l, pop_r = _grain_cloud(rng, np_len, max(10, int(L * 3.2)), (0.05, duration - 0.05), (1.1, 3.4), (0.30, 0.90), sr, stereo=True, band=(pf(950), pf(3400)))
                spark_l, spark_r = _grain_cloud(rng, np_len, max(48, int(L * 14)), (0.02, duration - 0.02), (0.35, 1.4), (0.20, 0.80), sr, stereo=True, band=(pf(3400), pf(9600)))
            sizzle_l = bp(pink_l, pf(1100), pf(3400), sr) * flicker_l * 0.05 * fade
            sizzle_r = bp(pink_r, pf(1200), pf(3600), sr) * flicker_r * 0.05 * fade
            onset = _mk_lr(rumble_l, rumble_r)
            body = _mk_lr(0.8 * rumble_l + flame_l, 0.8 * rumble_r + flame_r)
            transient = _mk_lr((0.9 * pop_l + 0.88 * spark_l) * fade, (0.9 * pop_r + 0.88 * spark_r) * fade)
            tail = _mk_lr(0.45 * flame_l + sizzle_l, 0.45 * flame_r + sizzle_r)
        elif flavor == "rain":
            ebb_l = 0.92 + 0.08 * np.sin(w1 * tp + ph1)
            ebb_r = 0.92 + 0.08 * np.sin(w1 * tp + ph1 + 0.5)
            sheet_l = bp(pink_l, pf(420), pf(6200), sr) * ebb_l * 0.34 * fade
            sheet_r = bp(pink_r, pf(450), pf(6500), sr) * ebb_r * 0.34 * fade
            warm_l = bp(brown_l, pf(160), pf(460), sr) * ebb_l * 0.18 * fade
            warm_r = bp(brown_r, pf(170), pf(490), sr) * ebb_r * 0.18 * fade
            if loop:
                mid_l, mid_r = _periodic_grain_cloud(rng, np_len, max(200, int(L * 62)), (0.9, 2.8), (0.22, 0.72), sr, stereo=True, band=(pf(950), pf(3800)))
                hi_l, hi_r = _periodic_grain_cloud(rng, np_len, max(290, int(L * 88)), (0.35, 1.3), (0.18, 0.62), sr, stereo=True, band=(pf(3400), pf(8800)))
            else:
                mid_l, mid_r = _grain_cloud(rng, np_len, max(200, int(L * 62)), (0.01, duration - 0.01), (0.9, 2.8), (0.22, 0.72), sr, stereo=True, band=(pf(950), pf(3800)))
                hi_l, hi_r = _grain_cloud(rng, np_len, max(290, int(L * 88)), (0.01, duration - 0.01), (0.35, 1.3), (0.18, 0.62), sr, stereo=True, band=(pf(3400), pf(8800)))
            plop_l, plop_r = np.zeros(np_len), np.zeros(np_len)
            for _ in range(max(14, int(L * 5.0))):
                idx = int(rng.integers(0, np_len))
                gl = min(int(0.022 * sr), np_len)
                dt = np.arange(gl) / sr
                f0 = pf(float(rng.uniform(540, 1320)))
                plop = np.sin(2 * math.pi * f0 * (1.0 + 4.2 * dt) * dt) * np.exp(-dt / float(rng.uniform(0.004, 0.008))) * float(rng.uniform(0.07, 0.16))
                pan = float(rng.uniform(0.15, 0.85))
                pos = (idx + np.arange(gl)) % np_len
                plop_l[pos] += plop * math.cos(pan * math.pi * 0.5)
                plop_r[pos] += plop * math.sin(pan * math.pi * 0.5)
            onset = _mk_lr(0.58 * sheet_l + 0.45 * warm_l, 0.58 * sheet_r + 0.45 * warm_r)
            body = _mk_lr(0.68 * sheet_l + 0.76 * mid_l + warm_l, 0.68 * sheet_r + 0.76 * mid_r + warm_r)
            transient = _mk_lr((0.86 * mid_l + 0.88 * hi_l + plop_l) * fade, (0.86 * mid_r + 0.88 * hi_r + plop_r) * fade)
            tail = _mk_lr(0.55 * warm_l + 0.36 * sheet_l, 0.55 * warm_r + 0.36 * sheet_r)
        elif flavor == "wild_wind":
            gust_l = 0.60 + 0.24 * np.sin(w1 * tp + ph1) + 0.12 * np.sin(2 * w1 * tp + ph2)
            gust_r = 0.60 + 0.24 * np.sin(w1 * tp + ph1 + 0.45) + 0.12 * np.sin(2 * w1 * tp + ph2 + 0.35)
            f1_l = pf(200.0) + pf(115.0) * (0.5 + 0.5 * np.sin(w1 * tp + ph1))
            f2_l = pf(460.0) + pf(250.0) * (0.5 + 0.5 * np.sin(w1 * tp + ph1 + 0.25))
            f1_r = pf(210.0) + pf(110.0) * (0.5 + 0.5 * np.sin(w1 * tp + ph1 + 0.45))
            f2_r = pf(485.0) + pf(240.0) * (0.5 + 0.5 * np.sin(w1 * tp + ph1 + 0.7))
            if loop:
                pad = min(np_len, 4096)
                wrap = lambda a: np.concatenate([a[-pad:], a, a[:pad]])
                howl_l = _wind_formant_filter(wrap(pink_l), sr, [(wrap(f1_l), 2.7, 0.85), (wrap(f2_l), 3.1, 0.55)], rolloff_hz=3600.0)[pad:pad + np_len] * gust_l
                howl_r = _wind_formant_filter(wrap(pink_r), sr, [(wrap(f1_r), 2.7, 0.85), (wrap(f2_r), 3.1, 0.55)], rolloff_hz=3600.0)[pad:pad + np_len] * gust_r
            else:
                howl_l = _wind_formant_filter(pink_l, sr, [(f1_l, 2.7, 0.85), (f2_l, 3.1, 0.55)], rolloff_hz=3600.0) * gust_l * fade
                howl_r = _wind_formant_filter(pink_r, sr, [(f1_r, 2.7, 0.85), (f2_r, 3.1, 0.55)], rolloff_hz=3600.0) * gust_r * fade
            low_l = bp(brown_l, pf(42), pf(220), sr) * (0.64 + 0.36 * gust_l) * 0.60 * fade
            low_r = bp(brown_r, pf(46), pf(235), sr) * (0.64 + 0.36 * gust_r) * 0.60 * fade
            breath_env_l = np.clip((gust_l - 0.48) / 0.52, 0.0, 1.0) ** 1.3
            breath_env_r = np.clip((gust_r - 0.48) / 0.52, 0.0, 1.0) ** 1.3
            air_l = bp(pink_l, pf(850), pf(3400), sr) * breath_env_l * 0.30 * fade
            air_r = bp(pink_r, pf(920), pf(3550), sr) * breath_env_r * 0.30 * fade
            onset = _mk_lr(0.7 * low_l, 0.7 * low_r)
            body = _mk_lr(0.95 * howl_l + 0.42 * low_l, 0.95 * howl_r + 0.42 * low_r)
            transient = _mk_lr(air_l, air_r)
            tail = _mk_lr(0.60 * low_l + 0.32 * howl_l, 0.60 * low_r + 0.32 * howl_r)
        else:
            # Enclosed damp stone cavern / dungeon: circularly periodic room bed + natural distant water plinks.
            drift_l = 0.88 + 0.12 * np.sin(w1 * tp + ph1)
            drift_r = 0.88 + 0.12 * np.sin(w1 * tp + ph1 + 0.8)
            stone_l = bp(brown_l, pf(58), pf(280), sr) * drift_l * 0.82 * fade
            stone_r = bp(brown_r, pf(64), pf(300), sr) * drift_r * 0.82 * fade
            air_l = bp(pink_l, pf(160), pf(580), sr) * (0.86 + 0.14 * np.sin(2 * w1 * tp + ph2)) * 0.30 * fade
            air_r = bp(pink_r, pf(175), pf(620), sr) * (0.86 + 0.14 * np.cos(2 * w1 * tp + ph2)) * 0.30 * fade
            vault_l = bp(brown_l, pf(68), pf(120), sr) * drift_l * 0.38 * fade
            vault_r = bp(brown_r, pf(72), pf(128), sr) * drift_r * 0.38 * fade
            drip_l, drip_r = np.zeros(np_len), np.zeros(np_len)
            n_drips = max(2, min(16, int(round(L * 0.45))))
            spacing = L / n_drips
            for k in range(n_drips):
                o_s = (k + 0.5) * spacing + float(rng.uniform(-0.35 * spacing, 0.35 * spacing))
                idx = int(round((o_s % L) * sr)) % np_len
                gl = min(int(0.024 * sr), np_len)
                dt = np.arange(gl) / sr
                f0 = pf(float(rng.uniform(1050, 1750)))
                # Mostly natural damped water-drop plink with tiny subtle bubble body (never a synthetic sine bloop).
                plink = _bandpass(rng.standard_normal(gl), f0 * 0.82, min(f0 * 2.1, 5600.0), sr) * np.exp(-dt / 0.0045)
                inst_f = f0 * (1.0 + 0.28 * (1.0 - np.exp(-dt / 0.005)))
                bubble = np.sin(2.0 * math.pi * np.cumsum(inst_f) / sr) * _env_ad(dt, 0.0008, float(rng.uniform(0.005, 0.009)))
                d_sig = (0.72 * plink + 0.28 * bubble) * float(rng.uniform(0.055, 0.088))
                pan = float(rng.uniform(0.22, 0.78))
                pos = (idx + np.arange(gl)) % np_len
                drip_l[pos] += d_sig * math.cos(pan * math.pi * 0.5)
                drip_r[pos] += d_sig * math.sin(pan * math.pi * 0.5)
            onset = _mk_lr(0.65 * stone_l + 0.5 * air_l, 0.65 * stone_r + 0.5 * air_r)
            body = _mk_lr(0.82 * stone_l + vault_l + 0.52 * air_l, 0.82 * stone_r + vault_r + 0.52 * air_r)
            transient = _mk_lr(drip_l, drip_r)
            tail = _mk_lr(0.55 * stone_l + 0.38 * vault_l, 0.55 * stone_r + 0.38 * vault_r)

    else:
        # ui_feedback (6 crisp musical / tactile UI presets)
        if flavor == "coin_pickup":
            c1 = _modal_ping(t, 0.0, [pf(1318.5), pf(2637.0), pf(3955.5)], [0.22, 0.14, 0.08], [0.55, 0.32, 0.18])
            c2 = _modal_ping(t, 0.085, [pf(1760.0), pf(3520.0), pf(5280.0)], [0.36, 0.22, 0.12], [0.62, 0.34, 0.18])
            onset = _mk_lr(_bandpass(nl, pf(3200), pf(9500), sr) * np.exp(-t / 0.015) * 0.35)
            body = _mk_lr(c1 + c2, np.roll(c1, 8) + np.roll(c2, 12))
            transient = _mk_lr(_modal_ping(t, 0.0, [pf(4186)], [0.035], [0.45]) + _modal_ping(t, 0.085, [pf(5274)], [0.04], [0.48]))
            tail = _mk_lr(c2 * 0.45, np.roll(c2, 24) * 0.45)
        elif flavor == "level_up":
            notes = [523.25, 659.25, 783.99, 1046.5, 1318.5]
            b_l, b_r, tr_l, tr_r = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
            for idx, nf in enumerate(notes):
                o_s = idx * 0.095
                f0 = pf(nf)
                note = _modal_ping(t, o_s, [f0, f0 * 2.0, f0 * 3.0], [0.65, 0.38, 0.2], [0.35, 0.18, 0.09])
                spark = _modal_ping(t, o_s, [f0 * 4.0], [0.09], [0.16])
                pan = 0.22 + 0.56 * (idx / max(1, len(notes) - 1))
                b_l += note * (1.0 - pan)
                b_r += note * pan
                tr_l += spark * (1.0 - pan)
                tr_r += spark * pan
            onset = _mk_lr(_bandpass(nl, pf(900), pf(4800), sr) * _env_ad(t, 0.04, 0.18) * 0.35)
            body = _mk_lr(b_l, b_r)
            transient = _mk_lr(tr_l, tr_r)
            tail = _mk_lr(b_l * 0.45, b_r * 0.45)
        elif flavor == "quest_unlock":
            n1 = _modal_ping(t, 0.0, [pf(587.33), pf(1174.66)], [0.45, 0.24], [0.48, 0.22])
            n2 = _modal_ping(t, 0.13, [pf(880.0), pf(1760.0), pf(2640.0)], [0.62, 0.34, 0.18], [0.55, 0.26, 0.12])
            onset = _mk_lr(_bandpass(nl, pf(800), pf(3800), sr) * np.exp(-t / 0.05) * 0.28)
            body = _mk_lr(n1 + n2, np.roll(n1, 10) + np.roll(n2, 14))
            transient = _mk_lr(_modal_ping(t, 0.13, [pf(3520)], [0.06], [0.3]))
            tail = _mk_lr(n2 * 0.5, np.roll(n2, 22) * 0.5)
        elif flavor == "hover_tick":
            click = _modal_ping(t, 0.0, [pf(2400), pf(4800)], [0.018, 0.01], [0.55, 0.28])
            onset = _mk_lr(click * 0.25)
            body = _mk_lr(click * 0.85)
            transient = _mk_lr(_bandpass(nl, pf(3500), pf(9500), sr) * np.exp(-t / 0.008) * 0.45)
            tail = _mk_lr(click * 0.2)
        else:
            # Crisp UI button click
            pop = _pitch_sweep(t, pf(1650), pf(520), 0.012, sr) * np.exp(-t / 0.028)
            chime = _modal_ping(t, 0.0, [pf(1480), pf(2960)], [0.045, 0.025], [0.42, 0.22])
            onset = _mk_lr(_bandpass(nl, pf(2000), pf(7200), sr) * np.exp(-t / 0.008) * 0.4)
            body = _mk_lr(0.75 * pop + 0.55 * chime)
            transient = _mk_lr(_bandpass(nl, pf(2800), pf(9600), sr) * np.exp(-t / 0.009) * 0.65)
            tail = _mk_lr(chime * 0.32)

    return {"onset": onset, "body": body, "transient": transient, "tail": tail}


# ---------------------------------------------------------------------------
# Class recipes: voice, length, layer gains/delays (onset, body, transient, tail) and the voice's tone
# (pitch st, brightness, punch, reverb, grit). Not shown to users; reached through sound classes.
# ---------------------------------------------------------------------------

RECIPES: dict[str, tuple[str, float, tuple[float, ...], tuple[float, ...]]] = {
    "light_slash": ("weapon_slash", 0.72, (0.9, 0, 0.95, 18, 0.85, 36, 0.5, 60), (3.0, 72, 64, 22, 14)),
    "heavy_cleave": ("weapon_slash", 1.25, (1.0, 0, 1.15, 35, 1.0, 75, 0.85, 110), (-4.0, 48, 84, 38, 36)),
    "parry": ("weapon_metal", 1.15, (0.45, 0, 1.0, 5, 1.25, 0, 0.9, 30), (2.0, 82, 92, 42, 28)),
    "dagger_stab": ("weapon_slash", 0.55, (0.75, 0, 0.88, 10, 1.18, 22, 0.4, 40), (5.0, 76, 88, 16, 24)),
    "armor_break": ("weapon_slash", 1.35, (0.85, 0, 1.2, 20, 1.3, 28, 0.95, 65), (-5.0, 58, 96, 44, 52)),
    "fire_burst": ("element_fire", 1.85, (0.9, 0, 1.15, 22, 1.05, 18, 0.92, 65), (-2.0, 56, 82, 42, 40)),
    "fireball_whoosh": ("element_fire", 1.45, (1.05, 0, 1.0, 40, 0.65, 90, 0.85, 120), (1.0, 62, 56, 34, 30)),
    "frost_freeze": ("element_frost", 1.65, (0.95, 0, 1.0, 35, 0.9, 85, 0.88, 120), (2.0, 80, 54, 52, 14)),
    "ice_shatter": ("element_frost", 1.5, (0.5, 0, 0.92, 12, 1.25, 0, 0.9, 45), (3.0, 88, 90, 46, 22)),
    "chain_lightning": ("element_lightning", 1.75, (0.78, 0, 1.1, 15, 1.25, 10, 0.95, 55), (0.0, 76, 92, 48, 58)),
    "arcane_chant": ("element_arcane", 2.4, (0.95, 0, 1.05, 60, 0.85, 160, 1.0, 200), (0.0, 60, 45, 68, 14)),
    "void_vortex": ("element_vortex", 2.35, (1.0, 0, 1.15, 45, 0.75, 140, 0.98, 170), (-3.0, 44, 62, 62, 34)),
    "holy_heal": ("element_arcane", 2.1, (0.88, 0, 1.0, 45, 0.92, 95, 1.0, 140), (5.0, 82, 38, 72, 6)),
    "big_explosion": ("impact_explosion", 2.4, (0.82, 0, 1.25, 12, 1.25, 0, 1.1, 45), (-3.0, 50, 96, 58, 56)),
    "rock_crumble": ("impact_material", 1.75, (0.6, 0, 1.05, 15, 1.15, 8, 0.92, 60), (-2.0, 48, 82, 40, 42)),
    "wood_crate": ("impact_material", 1.05, (0.45, 0, 1.05, 8, 1.25, 0, 0.65, 35), (1.0, 60, 88, 26, 34)),
    "glass_shatter": ("impact_material", 1.35, (0.35, 0, 0.85, 6, 1.3, 0, 0.95, 25), (4.0, 92, 90, 36, 18)),
    "heavy_thud": ("impact_material", 0.95, (0.5, 0, 1.25, 5, 1.0, 0, 0.72, 30), (-5.0, 32, 92, 32, 24)),
    "heavy_sniper": ("scifi_gun", 1.75, (0.55, 0, 1.25, 6, 1.35, 0, 1.1, 35), (-3.0, 66, 98, 62, 60)),
    "single_shot": ("scifi_gun", 0.95, (0.4, 0, 1.1, 4, 1.3, 0, 0.85, 25), (0.0, 68, 96, 36, 52)),
    "pistol_reload": ("scifi_gun", 1.15, (0.95, 0, 1.0, 140, 1.15, 240, 0.45, 280), (2.0, 76, 84, 16, 20)),
    "energy_charge": ("scifi_energy", 1.65, (1.05, 0, 1.0, 50, 0.88, 220, 0.72, 240), (1.0, 74, 52, 36, 26)),
    "laser_fire": ("scifi_energy", 0.92, (0.72, 0, 1.15, 8, 1.1, 0, 0.78, 35), (2.0, 80, 86, 34, 32)),
    "mech_step": ("scifi_energy", 1.1, (0.95, 0, 1.25, 95, 1.15, 90, 0.85, 130), (-5.0, 48, 92, 36, 44)),
    "step_stone": ("foley_step", 0.36, (0.55, 0, 0.95, 4, 1.15, 0, 0.42, 16), (0.0, 58, 82, 22, 18)),
    "step_grass": ("foley_step", 0.42, (0.85, 0, 0.95, 12, 0.65, 8, 0.48, 25), (1.0, 64, 46, 16, 10)),
    "step_metal": ("foley_step", 0.45, (0.5, 0, 1.0, 4, 1.2, 0, 0.68, 18), (2.0, 74, 86, 32, 24)),
    "step_water": ("foley_step", 0.58, (0.72, 0, 1.0, 12, 1.05, 6, 0.78, 35), (1.0, 72, 66, 28, 12)),
    "jump_land": ("foley_step", 0.50, (0.65, 0, 1.1, 4, 0.95, 2, 0.45, 12), (-1.0, 52, 72, 20, 14)),
    "land_stone_light": ("foley_step", 0.32, (0.72, 0, 0.85, 2, 1.05, 0, 0.35, 8), (2.0, 62, 68, 16, 10)),
    "land_stone": ("foley_step", 0.46, (0.7, 0, 1.05, 3, 1.0, 1, 0.45, 10), (0.0, 56, 74, 20, 14)),
    "land_stone_heavy": ("foley_step", 0.62, (0.75, 0, 1.25, 4, 1.02, 2, 0.58, 14), (-3.0, 48, 78, 24, 18)),
    "land_grass_light": ("foley_step", 0.34, (0.75, 0, 0.82, 3, 1.05, 2, 0.42, 10), (1.5, 60, 56, 12, 8)),
    "land_grass": ("foley_step", 0.48, (0.78, 0, 1.05, 4, 1.02, 3, 0.5, 12), (0.0, 56, 62, 14, 10)),
    "land_grass_heavy": ("foley_step", 0.64, (0.8, 0, 1.25, 5, 1.0, 3, 0.6, 14), (-2.5, 50, 68, 16, 12)),
    "land_wood": ("foley_step", 0.48, (0.7, 0, 1.1, 3, 1.0, 1, 0.48, 10), (0.0, 56, 74, 20, 12)),
    "land_metal": ("foley_step", 0.54, (0.68, 0, 1.08, 3, 1.05, 0, 0.52, 12), (0.5, 64, 78, 26, 16)),
    "land_dirt": ("foley_step", 0.50, (0.72, 0, 1.08, 4, 0.98, 2, 0.5, 12), (-1.0, 54, 68, 16, 12)),
    "roll_cloth": ("foley_step", 0.64, (0.85, 0, 1.0, 8, 0.72, 14, 0.45, 22), (0.0, 56, 52, 14, 8)),
    "roll_leather": ("foley_step", 0.68, (0.85, 0, 1.05, 8, 0.78, 14, 0.48, 22), (-1.0, 54, 56, 14, 12)),
    "roll_stone": ("foley_step", 0.68, (0.85, 0, 1.05, 6, 0.92, 10, 0.48, 18), (0.0, 58, 60, 18, 14)),
    "roll_grass": ("foley_step", 0.68, (0.82, 0, 1.02, 6, 0.98, 8, 0.5, 18), (0.5, 60, 54, 12, 8)),
    "punch_hit": ("foley_step", 0.48, (0.68, 0, 1.2, 8, 1.28, 4, 0.45, 22), (-2.0, 52, 96, 18, 38)),
    "chest_unlock": ("mech_gear", 1.15, (0.85, 0, 1.0, 90, 1.2, 60, 0.62, 160), (2.0, 72, 82, 28, 18)),
    "lever_click": ("mech_gear", 0.62, (0.72, 0, 1.0, 22, 1.25, 35, 0.45, 60), (1.0, 70, 90, 20, 24)),
    "hydraulic_lift": ("mech_gear", 2.1, (0.95, 0, 1.1, 45, 0.8, 30, 0.88, 120), (-2.0, 52, 60, 38, 32)),
    "dungeon_drone": ("ambient_loop", 12.0, (0.7, 0, 1.05, 0, 0.72, 0, 0.85, 0), (0.0, 50, 40, 42, 4)),
    "wild_wind": ("ambient_loop", 12.0, (0.85, 0, 1.1, 0, 0.42, 0, 0.75, 0), (0.0, 52, 42, 34, 4)),
    "campfire": ("ambient_loop", 12.0, (0.78, 0, 0.95, 0, 1.12, 0, 0.6, 0), (0.0, 58, 52, 14, 8)),
    "rain": ("ambient_loop", 12.0, (0.72, 0, 1.0, 0, 0.95, 0, 0.75, 0), (0.0, 54, 46, 28, 4)),
    "button_click": ("ui_feedback", 0.28, (0.4, 0, 0.95, 2, 1.15, 0, 0.35, 10), (2.0, 74, 84, 14, 4)),
    "hover_tick": ("ui_feedback", 0.24, (0.3, 0, 0.78, 0, 0.95, 0, 0.25, 8), (5.0, 80, 62, 12, 2)),
    "coin_pickup": ("ui_feedback", 0.78, (0.35, 0, 1.05, 6, 1.18, 0, 0.82, 35), (2.0, 88, 78, 34, 6)),
    "level_up": ("ui_feedback", 1.85, (0.8, 0, 1.1, 25, 1.0, 20, 1.05, 80), (0.0, 82, 58, 62, 6)),
    "quest_unlock": ("ui_feedback", 1.25, (0.6, 0, 1.0, 15, 0.95, 10, 0.92, 50), (0.0, 76, 52, 54, 4)),
}

def _expand_weights(
    entries: list[tuple[str, str, tuple[str, ...], str]],
) -> dict[tuple[str, str, str], str]:
    table: dict[tuple[str, str, str], str] = {}
    for cls, mat, weights, rid in entries:
        for wt in weights:
            table[(cls, mat, wt)] = rid
    return table


# Exact (soundClass, material, weight) -> recipe lookup with no wildcard or cross-material substitution.
CLASS_RECIPES: dict[tuple[str, str, str], str] = _expand_weights([
    ("footstep", "stone", WEIGHTS, "step_stone"),
    ("footstep", "grass", WEIGHTS, "step_grass"),
    ("footstep", "metal", ("light", "medium"), "step_metal"),
    ("footstep", "metal", ("heavy",), "mech_step"),
    ("footstep", "water", WEIGHTS, "step_water"),
    ("swing", "blade", ("light", "medium"), "light_slash"),
    ("swing", "blade", ("heavy",), "heavy_cleave"),
    ("swing", "blunt", WEIGHTS, "heavy_cleave"),
    ("impact", "flesh", WEIGHTS, "punch_hit"),
    ("impact", "metal", ("light", "medium"), "parry"),
    ("impact", "metal", ("heavy",), "armor_break"),
    ("impact", "wood", WEIGHTS, "wood_crate"),
    ("impact", "stone", WEIGHTS, "rock_crumble"),
    ("impact", "soft", WEIGHTS, "heavy_thud"),
    ("shot", "pistol", WEIGHTS, "single_shot"),
    ("shot", "rifle", WEIGHTS, "heavy_sniper"),
    ("shot", "laser", WEIGHTS, "laser_fire"),
    ("explosion", "", WEIGHTS, "big_explosion"),
    ("cast", "fire", ("light",), "fireball_whoosh"),
    ("cast", "fire", ("medium", "heavy"), "fire_burst"),
    ("cast", "ice", WEIGHTS, "frost_freeze"),
    ("cast", "lightning", WEIGHTS, "chain_lightning"),
    ("cast", "holy", WEIGHTS, "holy_heal"),
    ("cast", "arcane", ("light", "medium"), "arcane_chant"),
    ("cast", "arcane", ("heavy",), "void_vortex"),
    ("charge", "energy", WEIGHTS, "energy_charge"),
    ("charge", "arcane", WEIGHTS, "arcane_chant"),
    ("land", "grass", ("light",), "land_grass_light"),
    ("land", "grass", ("medium",), "land_grass"),
    ("land", "grass", ("heavy",), "land_grass_heavy"),
    ("land", "stone", ("light",), "land_stone_light"),
    ("land", "stone", ("medium",), "land_stone"),
    ("land", "stone", ("heavy",), "land_stone_heavy"),
    ("land", "wood", WEIGHTS, "land_wood"),
    ("land", "metal", WEIGHTS, "land_metal"),
    ("land", "dirt", WEIGHTS, "land_dirt"),
    ("roll", "cloth", WEIGHTS, "roll_cloth"),
    ("roll", "leather", WEIGHTS, "roll_leather"),
    ("roll", "stone", WEIGHTS, "roll_stone"),
    ("roll", "grass", WEIGHTS, "roll_grass"),
    ("shatter", "glass", WEIGHTS, "glass_shatter"),
    ("shatter", "ice", WEIGHTS, "ice_shatter"),
    ("shatter", "wood", WEIGHTS, "wood_crate"),
    ("shatter", "stone", WEIGHTS, "rock_crumble"),
    ("mechanism", "wood", WEIGHTS, "chest_unlock"),
    ("mechanism", "metal", ("light", "medium"), "lever_click"),
    ("mechanism", "metal", ("heavy",), "hydraulic_lift"),
    ("ui_click", "", ("light",), "hover_tick"),
    ("ui_click", "", ("medium", "heavy"), "button_click"),
    ("pickup", "coin", WEIGHTS, "coin_pickup"),
    ("pickup", "gem", WEIGHTS, "quest_unlock"),
    ("ambience", "dungeon", WEIGHTS, "dungeon_drone"),
    ("ambience", "fire", WEIGHTS, "campfire"),
    ("ambience", "wind", WEIGHTS, "wild_wind"),
    ("ambience", "rain", WEIGHTS, "rain"),
])


def supported_combinations(sound_class: str) -> list[tuple[str, str]]:
    return sorted({(mat, wt) for (cls, mat, wt) in CLASS_RECIPES if cls == sound_class})


def recipe_for(sound_class: str, material: str = "", weight: str = "") -> str:
    cid, mat, wt = sfx_classes.normalize(sound_class, material, weight)
    rid = CLASS_RECIPES.get((cid, mat, wt))
    if rid is None:
        supported = ", ".join(f"({m or '-'}, {w})" for m, w in supported_combinations(cid))
        raise UnsupportedRecipeError(
            f"no procedural recipe for ({cid}, {mat or '-'}, {wt}); supported for {cid}: {supported}"
        )
    return rid


def _tone(stereo: np.ndarray, brightness: float, sr: int) -> np.ndarray:
    """The recipe's designed tone: darker recipes keep a low-pass, neutral and brighter ones are left open
    (the old mapping put a 5.6 kHz low-pass on neutral), plus a gentle shelf around 2.4 kHz."""
    b = max(0.0, min(100.0, float(brightness)))
    n = stereo.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    h = 10.0 ** (((b - 55.0) * 0.14 / (1.0 + (2400.0 / np.maximum(freqs, 20.0)) ** 2)) / 20.0)
    if b < 55:
        h = h / np.sqrt(1.0 + (freqs / (20000.0 * 10 ** ((b - 55) / 25))) ** 4)
    return np.stack([np.fft.irfft(np.fft.rfft(stereo[:, c]) * h, n=n) for c in range(stereo.shape[1])], axis=1)


def render(sound_class: str, *, material: str = "", weight: str = "", params: dict[str, Any] | None = None,
           layers: dict[str, Any] | None = None, seed: int = 0, variation: int = 0,
           duration_sec: float | None = None) -> dict[str, Any]:
    """One take at 44.1 kHz, before mastering. Params are the shared knobs (weight, tightness, distance;
    brightness is applied by the shared finishing stage); `layers` overrides onset/body/transient/tail."""
    cid, mat, wt = sfx_classes.normalize(sound_class, material, weight)
    rid = recipe_for(cid, mat, wt)
    archetype, dur, lay, (pitch, bright, punch, reverb, grit) = RECIPES[rid]
    p = params or {}
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, variation, 7])
    loop = is_loop(cid)
    loop_len = float(duration_sec) if loop and duration_sec else min(dur, 12.0) if loop else None
    # The voices scale their envelopes with the length, so a one-shot is rendered inside its class range.
    # For loops, stems are generated at one exact period `loop_len`, then tiled before reverb/tone so t=0 and t=L match identically.
    dur = loop_len if loop_len is not None else min(dur, SOUND_CLASSES[cid]["length"][1] * 0.9)
    tight = float(p.get("tightness", 50.0)) / 100
    pitch += -(float(p.get("weight", 50.0)) - 50) / 50 * 3.0 + (float(rng.uniform(-0.4, 0.4)) if variation else 0.0)
    punch = max(0.0, min(100.0, punch + (tight - 0.5) * 50))
    reverb = (reverb + float(p.get("distance", 0.0)) * 0.4) if SOUND_CLASSES[cid].get("reverb") else 0.0
    stems = _gen_4layers(archetype, rid, dur, 2.0 ** (pitch / 12.0), rng, loop=loop, loop_period=loop_len, material=mat, weight=wt)
    n = stems["body"].shape[0]
    mix = np.zeros((n, 2))
    info = []
    for i, name in enumerate(LAYER_NAMES):
        ov = (layers or {}).get(name) or {}
        gain = lay[2 * i] * 10 ** (float(ov.get("gainDb", 0.0)) / 20)
        if name == "tail":
            gain *= 1.3 - 0.6 * tight
        delay = lay[2 * i + 1] + float(ov.get("offsetMs", 0.0)) + (float(rng.uniform(-6, 8)) if variation and i and not loop else 0.0)
        if ov.get("enabled") is False or gain <= 1e-4:
            continue
        stem = _shift_stereo(stems[name], max(0.0, delay), SAMPLE_RATE) * gain
        mix += stem
        info.append({"role": name, "gainDb": round(20 * math.log10(gain), 2), "offsetMs": round(delay, 1),
                     "source": f"recipe:{rid}", "peaks": np.abs(stem).max(axis=1)})
    if loop:
        # Process one exact period circularly (FFT punch/tone are already circular; reverb gets a wrap warm-up
        # longer than its IR), then rotate the circle so t=0 lands on a quiet, steady frame rather than a pop/drip.
        mix = _apply_punch(mix, punch, SAMPLE_RATE)
        mix = _tone(mix, bright, SAMPLE_RATE)
        mix = _apply_grit(mix, grit)
        pad = min(n, int(2.4 * SAMPLE_RATE))
        if reverb >= 2.0:
            warm = np.concatenate([mix[-pad:], mix], axis=0)
            mix = _schroeder_convolve_reverb(warm, reverb, rng, SAMPLE_RATE)[pad:pad + n]
        shift = _calm_loop_start(mix, SAMPLE_RATE)
        if shift:
            mix = np.roll(mix, -shift, axis=0)
        tail_n = min(n // 2, int(round(1.0 * SAMPLE_RATE)))
        mix = np.concatenate([mix, mix[:tail_n]], axis=0)
    else:
        mix = _apply_punch(mix, punch, SAMPLE_RATE)
        mix = _tone(mix, bright, SAMPLE_RATE)
        mix = _apply_grit(mix, grit)
        mix = _schroeder_convolve_reverb(mix, reverb, rng, SAMPLE_RATE)
        ramp = int(0.0005 * SAMPLE_RATE)
        mix[:ramp] *= np.linspace(0.0, 1.0, ramp)[:, None]
    out: dict[str, Any] = {"audio": mix, "sampleRate": SAMPLE_RATE, "recipe": rid, "layers": info}
    if loop_len is not None:
        out["loopSec"] = loop_len
    return out
