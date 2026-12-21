"""Measurements and the per-class quality gate for game sound effects (numpy/scipy only).

Audio is float (frames, channels) in [-1, 1]. Loudness follows ITU-R BS.1770-4: K-weighting, 400 ms
blocks with 75 % overlap, absolute gate -70 LUFS and relative gate -10 LU; clips shorter than one block
are zero-padded to 400 ms like the audit's reference measurements."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal

from .sfx_classes import SOUND_CLASSES, is_loop

TRUE_PEAK_LIMIT = -1.0
EVENT_RISE_DB = 15.0      # an onset rises this far above the preceding valley
EVENT_FLOOR_DB = -8.0     # and comes within this of the loudest frame: echoes, toe after heel and rattles are tail
EVENT_GAP_S = 0.06        # rises closer than this belong to the same event
PEAK_BOUND_DB = 0.5       # a one-shot this close to the true-peak ceiling cannot get louder without crushing it
PEAK_BOUND_SHORT_DB = 8.0 # how far such a sound may sit below its class loudness


def _db(v: float) -> float:
    return 20.0 * math.log10(max(float(v), 1e-12))


def as_frames(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return np.nan_to_num(x)


def _k_filter(sr: int) -> list[np.ndarray]:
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
    return [shelf, hp]


def _block_power(x: np.ndarray, sr: int, win_s: float, hop_s: float) -> np.ndarray:
    win, hop = int(round(win_s * sr)), max(1, int(round(hop_s * sr)))
    if x.shape[0] < win:
        x = np.vstack([x, np.zeros((win - x.shape[0], x.shape[1]))])
    kw = signal.sosfilt(np.vstack(_k_filter(sr)), x, axis=0)
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(kw ** 2, axis=0)])
    starts = np.arange(0, x.shape[0] - win + 1, hop)
    p = ((cs[starts + win] - cs[starts]) / win).sum(axis=1)
    # A mono file plays on both speakers: measure it as dual mono so it levels like its stereo source.
    return p * 2 if x.shape[1] == 1 else p


def _lufs(p: np.ndarray | float) -> Any:
    return -0.691 + 10 * np.log10(np.maximum(p, 1e-20))


def integrated_loudness(x: np.ndarray, sr: int) -> float:
    p = _block_power(as_frames(x), sr, 0.4, 0.1)
    p = p[_lufs(p) > -70]
    if p.size == 0:
        return -70.0
    p = p[_lufs(p) > _lufs(p.mean()) - 10]
    return float(_lufs(p.mean()))


def momentary_max(x: np.ndarray, sr: int) -> float:
    return float(_lufs(_block_power(as_frames(x), sr, 0.4, 0.01).max()))


def true_peak(x: np.ndarray) -> float:
    x = as_frames(x)
    return _db(float(np.max(np.abs(signal.resample_poly(x, 4, 1, axis=0))))) if x.size else -240.0


def class_loudness(x: np.ndarray, sr: int, sound_class: str) -> float:
    """Loops are levelled by integrated loudness, one-shots by their loudest 400 ms."""
    return integrated_loudness(x, sr) if is_loop(sound_class) else momentary_max(x, sr)


def envelope_db(mono: np.ndarray, sr: int, frame_s: float = 0.001) -> np.ndarray:
    """Peak envelope in dB relative to the loudest frame."""
    fr = max(1, int(round(frame_s * sr)))
    n = len(mono) // fr
    if n == 0:
        return np.array([-240.0])
    env = np.abs(mono[: n * fr]).reshape(n, fr).max(axis=1)
    return 20 * np.log10(env / (env.max() + 1e-12) + 1e-12)


def detect_events(mono: np.ndarray, sr: int) -> list[float]:
    """Onset times (s): rises of at least EVENT_RISE_DB above the running valley that reach EVENT_FLOOR_DB."""
    hop = max(1, int(sr * 0.0025))
    n = len(mono) // hop
    if n < 2:
        return []
    rms = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    sm = np.convolve(rms, np.ones(4) / 4, mode="same")
    e = 20 * np.log10(sm / (sm.max() + 1e-12) + 1e-12)
    onsets: list[float] = []
    # The file start counts as silence: trimmed one-shots begin right at their transient.
    valley, armed, last = -120.0, True, -1e9
    for i, v in enumerate(e):
        if armed:
            valley = min(valley, v)
            if v >= EVENT_FLOOR_DB and v - valley >= EVENT_RISE_DB and (i * hop / sr - last) >= EVENT_GAP_S:
                # Report the steepest rise before the crossing, where the transient starts.
                j0 = max(0, i - 8)
                k = j0 + int(np.argmax(np.diff(e[j0:i + 1], prepend=e[j0]))) if i > j0 else i
                onsets.append(max(0, k - 1) * hop / sr)
                last, armed, peak = i * hop / sr, False, v
        else:
            peak = max(peak, v)
            if v <= peak - EVENT_RISE_DB:
                armed, valley = True, v
    return onsets


def measure(audio: np.ndarray, sr: int) -> dict[str, Any]:
    x = as_frames(audio)
    n, ch = x.shape
    mono = x.mean(axis=1)
    peak = float(np.max(np.abs(x))) if n else 0.0
    out: dict[str, Any] = {"sampleRate": sr, "channels": ch, "durationSec": round(n / sr, 4)}
    if n == 0 or peak <= 1e-9:
        return {**out, "silent": True}
    out["truePeakDb"] = round(true_peak(x), 2)
    out["peakDb"] = round(_db(peak), 2)
    out["lufsI"] = round(integrated_loudness(x, sr), 2)
    out["lufsMMax"] = round(momentary_max(x, sr), 2)
    out["plrDb"] = round(out["truePeakDb"] - out["lufsI"], 2)
    out["clippedSamples"] = int(np.sum(np.abs(x) >= 0.999))
    # DC is what remains in the quietest stretches; a decaying hit's own asymmetry is not an offset.
    fr10 = max(1, int(0.01 * sr))
    nb = len(mono) // fr10
    dc = float(np.mean(mono))
    if nb >= 4:
        blocks = mono[: nb * fr10].reshape(nb, fr10)
        quiet = blocks[np.argsort((blocks ** 2).mean(axis=1))[: max(2, nb // 5)]]
        dc = float(quiet.mean())
        # A slow decay in the quiet part moves the mean too; only an offset that dominates it is DC.
        if abs(dc) < 0.7 * float(np.sqrt((quiet ** 2).mean())):
            dc = 0.0
    out["dcOffset"] = float(f"{dc:.3e}")
    env = envelope_db(mono, sr)
    active = np.flatnonzero(env > -50)
    a0, a1 = int(active[0]), int(active[-1])
    out["leadSilenceMs"] = a0
    fr = max(1, int(round(0.001 * sr)))
    seg = mono[a0 * fr:(a1 + 1) * fr]
    out["crestDb"] = round(_db(float(np.max(np.abs(seg))) / (float(np.sqrt(np.mean(seg ** 2))) + 1e-12)), 2)
    tail = x[-max(1, int(0.005 * sr)):]
    out["tailDb"] = round(_db(float(np.max(np.abs(tail)))) - _db(peak), 2)
    # The event lasts while it is audible next to its own peak (-40 dB); the decay below that is the tail,
    # which the tail check holds to -60 dB at the file end.
    out["eventLengthSec"] = round((int(np.flatnonzero(env > -40)[-1]) + 1 - a0) * fr / sr, 4)
    events = detect_events(mono, sr)
    out["events"] = len(events)
    out["eventTimesSec"] = [round(t, 4) for t in events[:32]]
    if ch >= 2:
        mid = x[:, :2].mean(axis=1)
        lr = float(np.sqrt(np.mean((x[:, 0] ** 2 + x[:, 1] ** 2) / 2))) + 1e-12
        out["monoLossDb"] = round(_db(float(np.sqrt(np.mean(mid ** 2))) / lr), 2)
    else:
        out["monoLossDb"] = 0.0
    nfft = 2048 if len(seg) >= 2048 else 1 << max(6, int(math.log2(max(64, len(seg)))))
    f, _, z = signal.stft(seg, sr, nperseg=nfft, noverlap=nfft * 3 // 4, boundary=None, padded=False) \
        if len(seg) >= nfft else signal.stft(np.pad(seg, (0, nfft - len(seg))), sr, nperseg=nfft, boundary=None, padded=False)
    pw = np.abs(z) ** 2 + 1e-20
    fe = pw.sum(axis=0)
    pk = pw[:, fe > fe.max() * 1e-4]
    out["centroidHz"] = int(np.mean((f[:, None] * pk).sum(0) / pk.sum(0)))
    avg = pk.mean(axis=1)
    out["energyAbove12kPct"] = round(100 * float(avg[f > 12000].sum() / avg.sum()), 2)
    return out


def gate_limits(sound_class: str) -> dict[str, Any]:
    """Technical defects only. Crest factor and PLR are measured and reported but do not fail a sound: in a
    blind listening test they did not track quality (procedural renders with low crest outscored recordings)."""
    c = SOUND_CLASSES[sound_class]
    loop = bool(c.get("loop"))
    return {
        "truePeakDb": TRUE_PEAK_LIMIT, "dcOffset": 1e-3,
        "clippedSamples": 0, "tailDb": None if loop else -60.0, "leadSilenceMs": None if loop else 5,
        "monoLossDb": -1.0, "events": c["events"], "lengthSec": c["length"], "loudness": c["loudness"],
        "loudnessTolDb": 1.5,
    }


def check(audio: np.ndarray, sr: int, sound_class: str, *, events: int | None = None,
          measured: dict[str, Any] | None = None, loop_report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pass/fail against the class thresholds. Failures carry a code and numbers, not text."""
    m = measured or measure(audio, sr)
    lim = gate_limits(sound_class)
    fails: list[dict[str, Any]] = []

    def fail(code: str, value: Any, limit: Any) -> None:
        fails.append({"code": code, "value": value, "limit": limit})

    if m.get("silent"):
        return {"pass": False, "failures": [{"code": "silent", "value": 0, "limit": None}], "soundClass": sound_class, "measures": m}
    loud = m["lufsI"] if is_loop(sound_class) else m["lufsMMax"]
    if abs(m["dcOffset"]) > lim["dcOffset"]:
        fail("dc", m["dcOffset"], lim["dcOffset"])
    if m["truePeakDb"] > lim["truePeakDb"] + 0.05:
        fail("truePeak", m["truePeakDb"], lim["truePeakDb"])
    if m["clippedSamples"] > 0:
        fail("clipped", m["clippedSamples"], 0)
    if lim["tailDb"] is not None and m["tailDb"] > lim["tailDb"]:
        fail("tail", m["tailDb"], lim["tailDb"])
    if lim["leadSilenceMs"] is not None and m["leadSilenceMs"] > lim["leadSilenceMs"]:
        fail("leadSilence", m["leadSilenceMs"], lim["leadSilenceMs"])
    if m["monoLossDb"] < lim["monoLossDb"]:
        fail("monoLoss", m["monoLossDb"], lim["monoLossDb"])
    want = events if events is not None else lim["events"]
    if want is not None and m["events"] != want:
        fail("events", m["events"], want)
    lo, hi = lim["lengthSec"]
    length = m["durationSec"] if is_loop(sound_class) else m["eventLengthSec"]
    if not lo <= length <= hi:
        fail("length", length, [lo, hi])
    # Momentary loudness integrates 400 ms, so a 50 ms click reads far quieter than it sounds. A short
    # one-shot that already peaks at the ceiling is as loud as it can be made without flattening it.
    short = lim["loudness"] - loud
    peak_bound = not is_loop(sound_class) and m["truePeakDb"] >= TRUE_PEAK_LIMIT - PEAK_BOUND_DB
    if loud - lim["loudness"] > lim["loudnessTolDb"] or (short > lim["loudnessTolDb"] and not (peak_bound and short <= PEAK_BOUND_SHORT_DB)):
        fail("loudness", loud, lim["loudness"])
    if is_loop(sound_class):
        if loop_report is None:
            from . import sfx_master

            loop_report = sfx_master.loop_check(as_frames(audio), sr)
        if not loop_report.get("pass"):
            fail("loopSeam", loop_report, {"pass": True})
    return {"pass": not fails, "failures": fails, "soundClass": sound_class, "measures": m}
