"""Mastering for game sound effects (numpy/scipy only): WAV I/O, DC removal, silence and tail trimming,
per-class loudness normalisation, a look-ahead true-peak limiter, loop crossfades and export."""
from __future__ import annotations

from fractions import Fraction
import io
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any

import numpy as np
from scipy import signal

from . import sfx_quality as q
from .sfx_classes import SOUND_CLASSES, is_loop

MASTER_RATE = 48000
TAIL_FLOOR_DB = -60.0
MAX_LIMIT_DB = 2.0   # more gain reduction than this costs crest factor; leave the clip quieter instead


# ---------------------------------------------------------------------------
# WAV I/O
# ---------------------------------------------------------------------------

def read_wav(data: bytes | str | Path) -> tuple[np.ndarray, int]:
    """PCM 8/16/24/32-bit and float 32/64 WAV, plain or WAVE_FORMAT_EXTENSIBLE -> float64 (frames, ch)."""
    raw = Path(data).read_bytes() if isinstance(data, (str, Path)) else bytes(data)
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt, payload = 12, None, None
    while pos + 8 <= len(raw):
        cid, size = raw[pos:pos + 4], struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        body = raw[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            payload = body
        pos += 8 + size + (size & 1)
    if fmt is None or payload is None or len(fmt) < 16:
        raise ValueError("missing fmt or data chunk")
    tag, ch, sr, _, align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = struct.unpack("<H", fmt[24:26])[0]
    if ch <= 0 or sr <= 0 or align <= 0:
        raise ValueError("invalid WAV header")
    payload = payload[: len(payload) // align * align]
    width = align // ch
    if tag == 3 and width in (4, 8):
        x = np.frombuffer(payload, dtype="<f4" if width == 4 else "<f8").astype(np.float64)
    elif tag == 1 and width == 1:
        x = (np.frombuffer(payload, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif tag == 1 and width == 2:
        x = np.frombuffer(payload, dtype="<i2") / 32768.0
    elif tag == 1 and width == 3:
        b = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        i = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(i & 0x800000, i - 0x1000000, i) / 8388608.0
    elif tag == 1 and width == 4:
        x = np.frombuffer(payload, dtype="<i4") / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV encoding (format {tag}, {width * 8}-bit)")
    return np.nan_to_num(x.reshape(-1, ch)), int(sr)


def encode_wav(audio: np.ndarray, sr: int, bits: int = 24) -> bytes:
    x = np.clip(q.as_frames(audio), -1.0, 1.0)
    if bits == 16:
        # TPDF dither keeps fades and tails free of truncation distortion.
        rng = np.random.default_rng(0)
        d = (rng.random(x.shape) - rng.random(x.shape)) / 32768.0
        pcm = np.clip(np.round((x + d) * 32767.0), -32768, 32767).astype("<i2").tobytes()
    elif bits == 24:
        i = np.clip(np.round(x * 8388607.0), -8388608, 8388607).astype(np.int32).reshape(-1)
        pcm = np.stack([i & 0xFF, (i >> 8) & 0xFF, (i >> 16) & 0xFF], axis=1).astype(np.uint8).tobytes()
    else:
        raise ValueError("bits must be 16 or 24")
    ch, width = x.shape[1], bits // 8
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, ch, sr,
                       sr * ch * width, ch * width, bits, b"data", len(pcm))
    return head + pcm


def _soundfile_module():
    try:
        import soundfile  # type: ignore[import-untyped]
        return soundfile
    except (ImportError, OSError):
        return None


def ffmpeg_path() -> str | None:
    explicit = os.environ.get("ASSET_STUDIO_FFMPEG", "").strip()
    return explicit if explicit and Path(explicit).is_file() else shutil.which("ffmpeg")


def ogg_encoder_available() -> bool:
    return _soundfile_module() is not None or ffmpeg_path() is not None


def read_ogg(data: bytes | str | Path) -> tuple[np.ndarray, int]:
    """Decode OGG Vorbis via bundled soundfile/libsndfile -> float64 (frames, ch)."""
    sf = _soundfile_module()
    if sf is None:
        raise RuntimeError("soundfile is not available")
    src = Path(data) if isinstance(data, (str, Path)) else io.BytesIO(bytes(data))
    x, sr = sf.read(src, dtype="float64", always_2d=True)
    return np.nan_to_num(x), int(sr)


def encode_ogg(audio: np.ndarray, sr: int, quality: int = 6) -> bytes | None:
    """OGG Vorbis via bundled soundfile/libsndfile (preferred) or ffmpeg with libvorbis as fallback; None if unavailable."""
    x = np.clip(q.as_frames(audio), -1.0, 1.0)
    sf = _soundfile_module()
    if sf is not None:
        buf = io.BytesIO()
        # libsndfile maps compression_level inversely to Vorbis quality (0.5 ≈ q5, 0.4 ≈ q6).
        cl = max(0.0, min(1.0, 1.0 - float(quality) / 10.0))
        sf.write(buf, x, int(sr), format="OGG", subtype="VORBIS", compression_level=cl)
        data = buf.getvalue()
        if data[:4] == b"OggS":
            return data
    exe = ffmpeg_path()
    if not exe:
        return None
    with tempfile.TemporaryDirectory(prefix="sfx_ogg_") as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.ogg"
        src.write_bytes(encode_wav(x, sr, 24))
        res = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-c:a", "libvorbis",
                              "-q:a", str(quality), str(dst)], capture_output=True, timeout=60,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if res.returncode != 0 or not dst.is_file():
            stderr = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg OGG encoding failed (exit {res.returncode}): {stderr or 'no output file'}")
        return dst.read_bytes()


def round_robin_names(base: str, count: int) -> list[str]:
    """Engine round-robin containers pick files by a shared stem and a two-digit index."""
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in base.strip()).strip("_") or "sfx"
    return [f"{stem}_{i + 1:02d}" for i in range(count)]


# ---------------------------------------------------------------------------
# Processing stages
# ---------------------------------------------------------------------------

def resample(x: np.ndarray, sr: int, target: int = MASTER_RATE) -> np.ndarray:
    if sr == target:
        return x
    r = Fraction(target, sr).limit_denominator(1000)
    return signal.resample_poly(x, r.numerator, r.denominator, axis=0)


def remove_dc(x: np.ndarray, sr: int, *, periodic: bool = False) -> np.ndarray:
    """Subtract the offset seen in the quietest stretches (a decaying hit is legitimately asymmetric, so its
    mean is not its DC). Files of a second or more also get a zero-phase 10 Hz high-pass against rumble;
    on shorter clips the filter's edge transients would move the peaks."""
    fr = max(1, int(0.01 * sr))
    n = len(x) // fr
    if n >= 4:
        blocks = x[: n * fr].reshape(n, fr, -1)
        quiet = blocks[np.argsort((blocks ** 2).mean(axis=(1, 2)))[: max(2, n // 5)]]
        dc = quiet.mean(axis=(0, 1))
        rms = np.sqrt((quiet ** 2).mean(axis=(0, 1)))
        # Only an offset that dominates the quiet stretches is DC; a slow decay there is signal.
        if np.max(np.abs(dc)) > 1e-4 and np.all(np.abs(dc) > 0.7 * rms):
            x = x - dc[None, :]
    if len(x) >= sr:
        sos = signal.butter(2, 10.0, "highpass", fs=sr, output="sos")
        if periodic:
            pad = min(len(x), sr)
            x = signal.sosfiltfilt(sos, np.concatenate([x[-pad:], x, x[:pad]], axis=0), axis=0)[pad:pad + len(x)]
        else:
            x = signal.sosfiltfilt(sos, x, axis=0)
    return x


def fold_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1, keepdims=True) if x.shape[1] > 1 else x


def narrow(x: np.ndarray, max_loss_db: float = 0.9) -> np.ndarray:
    """Scale the side signal so summing to mono loses at most max_loss_db (loss = M² / (M² + S²))."""
    mid, side = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    pm, ps = float(np.mean(mid ** 2)), float(np.mean(side ** 2)) + 1e-20
    k = min(1.0, math.sqrt(pm * (10 ** (max_loss_db / 10) - 1) / ps))
    return np.stack([mid + side * k, mid - side * k], axis=1)


def trim_lead(x: np.ndarray, sr: int, floor_db: float = -45.0, preroll_ms: float = 1.0) -> np.ndarray:
    # Room tone and handling noise before the onset sit below -45 dB; a game one-shot must start on its attack.
    env = q.envelope_db(x.mean(axis=1), sr, 0.0005)
    hot = np.flatnonzero(env > floor_db)
    if not hot.size:
        return x
    fr = max(1, int(round(0.0005 * sr)))
    pre = int(round(preroll_ms * 0.001 * sr))
    start = max(0, int(hot[0]) * fr - pre)
    y = x[start:].copy()
    if pre > 1:
        y[:pre] *= np.linspace(0.0, 1.0, pre)[:, None]
    return y


def trim_tail(x: np.ndarray, sr: int, floor_db: float = TAIL_FLOOR_DB) -> np.ndarray:
    """Cut after the decay crosses the floor; a truncated source gets a fade long enough to reach it."""
    fr = max(1, int(round(0.001 * sr)))
    env = q.envelope_db(x.mean(axis=1), sr, 0.001)
    hot = np.flatnonzero(env > floor_db)
    # Keep 6 ms past the last frame above the floor so the final 5 ms are all below it.
    end = min(len(x), (int(hot[-1]) + 7) * fr) if hot.size else len(x)
    y = x[:end].copy()
    peak = float(np.max(np.abs(y))) + 1e-12
    tail_db = q._db(float(np.max(np.abs(y[-max(1, int(0.005 * sr)):])))) - q._db(peak)
    if tail_db > floor_db:
        # Cut-off source: an exponential fade over the end, 2 ms per dB it must lose (20 to 300 ms).
        need = tail_db - (floor_db - 6)
        n = min(len(y) // 2, int(sr * min(0.3, max(0.02, need * 0.002))))
        if n > 8:
            y[-n:] *= np.exp(np.linspace(0.0, -need / 20 * math.log(10), n))[:, None]
    return y


def limit(x: np.ndarray, sr: int, ceiling_db: float = q.TRUE_PEAK_LIMIT - 0.1, lookahead_ms: float = 1.5,
          release_ms: float = 60.0) -> tuple[np.ndarray, float]:
    """Look-ahead limiter on 4x oversampled peaks. The gain curve reaches its value before each peak
    (min-hold over the look-ahead, then an averaging attack of the same length) so peaks are turned down
    whole instead of clipped, and recovers with an exponential release."""
    ceil = 10 ** (ceiling_db / 20)
    y = x
    worst = 0.0
    for _ in range(6):
        up = np.abs(signal.resample_poly(y, 4, 1, axis=0)).max(axis=1)
        tp = up[: len(y) * 4].reshape(len(y), 4).max(axis=1) if len(up) >= len(y) * 4 else np.resize(up, len(y))
        if tp.max() <= ceil * 1.0005:
            break
        need = np.minimum(1.0, ceil / np.maximum(tp, 1e-12))
        la = max(1, int(round(lookahead_ms * 0.001 * sr)))
        padded = np.concatenate([need, np.ones(la)])
        hold = np.lib.stride_tricks.sliding_window_view(padded, la + 1).min(axis=1)[: len(need)]
        rel = math.exp(-1.0 / (release_ms * 0.001 * sr))
        env = np.empty_like(hold)
        g = 1.0
        for i, h in enumerate(hold):
            g = h if h < g else h + (g - h) * rel
            env[i] = g
        # Each averaged value comes from env samples whose hold window covers this sample, so gain <= need.
        gain = np.convolve(np.concatenate([np.ones(la), env]), np.ones(la + 1) / (la + 1), mode="valid")[: len(env)]
        y = y * gain[:, None]
        worst = max(worst, -20 * math.log10(max(float(gain.min()), 1e-9)))
    # Interpolated peaks move a little with the gain; a last static trim guarantees the ceiling.
    over = q.true_peak(y) - (ceiling_db + 0.05)
    if over > 0:
        y = y * 10 ** (-over / 20)
    return y, round(worst, 2)


def loop_crossfade(x: np.ndarray, sr: int, length_s: float, xfade_s: float = 0.45) -> np.ndarray:
    """Fold the material after the loop end over its start (linear when already periodic, equal-power otherwise)."""
    n = int(round(length_s * sr))
    xf = min(int(round(xfade_s * sr)), max(0, len(x) - n), n // 3)
    if len(x) < n:
        reps = int(math.ceil(n / max(1, len(x)))) + 1
        x = np.concatenate([x] * reps)
        xf = min(int(round(xfade_s * sr)), n // 3)
    y = x[:n].copy()
    if xf > 1:
        a, b = x[:xf], x[n:n + xf]
        corr = float(np.mean(a * b) / (math.sqrt(float(np.mean(a ** 2) * np.mean(b ** 2))) + 1e-12))
        if corr > 0.5:
            w = np.linspace(0.0, 1.0, xf)[:, None]
            y[:xf] = a * w + b * (1.0 - w)
        else:
            t = np.linspace(0.0, math.pi / 2, xf)[:, None]
            y[:xf] = a * np.sin(t) + b * np.cos(t)
    return y


def loop_check(y: np.ndarray, sr: int) -> dict[str, Any]:
    """The seam must look like any other point of the file: compare the jump in short-term level and
    spectrum across the wrap with the same measures between neighbouring windows inside the file."""
    mono = y.mean(axis=1)
    w = int(0.05 * sr)
    if len(mono) < 6 * w:
        return {"pass": False, "reason": "too_short"}
    frames = np.lib.stride_tricks.sliding_window_view(np.concatenate([mono, mono[:w]]), w)[::w // 2]
    win = np.hanning(w)
    spec = 20 * np.log10(np.abs(np.fft.rfft(frames * win, axis=1))[:, 1:w // 4] + 1e-9)
    lvl = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-12)
    seam = len(mono) // (w // 2) - 1
    seam = min(seam, len(lvl) - 2)
    d_lvl, d_spec = np.abs(np.diff(lvl)), np.sqrt((np.diff(spec, axis=0) ** 2).mean(axis=1))
    inner = np.r_[0:max(1, seam - 1)]
    lvl_p95, spec_p95 = float(np.percentile(d_lvl[inner], 95)), float(np.percentile(d_spec[inner], 95))
    jump = float(abs(mono[-1] - mono[0]))
    step = float(np.percentile(np.abs(np.diff(mono)), 99.9))
    out = {"seamLevelDb": round(float(d_lvl[seam]), 2), "innerLevelP95Db": round(lvl_p95, 2),
           "seamSpectralDb": round(float(d_spec[seam]), 2), "innerSpectralP95Db": round(spec_p95, 2),
           "seamSampleStep": round(jump, 5), "innerSampleStepP999": round(step, 5)}
    out["pass"] = out["seamLevelDb"] <= max(1.0, lvl_p95) and out["seamSpectralDb"] <= max(1.0, spec_p95) and jump <= step
    return out


def master(audio: np.ndarray, sr: int, sound_class: str, *, mono: bool | None = None,
           loop_len_s: float | None = None, max_limit_db: float = MAX_LIMIT_DB) -> tuple[np.ndarray, dict[str, Any]]:
    """Full chain at 48 kHz. Returns the mastered frames and a report with before/after readings."""
    if sound_class not in SOUND_CLASSES:
        raise KeyError(sound_class)
    x = q.as_frames(audio)
    before = q.measure(x, sr)
    x = resample(x, sr, MASTER_RATE)
    sr = MASTER_RATE
    loop = is_loop(sound_class)
    steps: list[str] = []
    if not loop and x.shape[1] > 1 and (mono or (mono is None and SOUND_CLASSES[sound_class].get("mono"))):
        x = fold_mono(x)
        steps.append("mono")
    elif x.shape[1] > 1 and before.get("monoLossDb", 0.0) < -1.0:
        # Keep the width of stereo classes (shards, debris, tails) but not more side than mono can carry.
        x = narrow(x)
        steps.append("narrow")
    if loop:
        x = loop_crossfade(x, sr, loop_len_s or min(len(x) / sr * 0.8, 12.0))
        x = remove_dc(x, sr, periodic=True)
        steps += ["loop", "dc"]
    else:
        x = remove_dc(x, sr)
        steps.append("dc")
        x = trim_tail(trim_lead(x, sr), sr)
        steps += ["lead", "tail"]
    target = SOUND_CLASSES[sound_class]["loudness"]
    gain_db = target - q.class_loudness(x, sr, sound_class)
    # Keep the limiter in its transparent range: the peak may exceed the ceiling by max_limit_db at most.
    headroom = (q.TRUE_PEAK_LIMIT - 0.1 + max_limit_db) - (q.true_peak(x) + gain_db)
    capped = headroom < 0
    if capped:
        gain_db += headroom
    x = x * 10 ** (gain_db / 20)
    if loop:
        pad = min(len(x), sr // 2)
        padded, gr = limit(np.concatenate([x[-pad:], x, x[:pad]], axis=0), sr)
        x = padded[pad:pad + len(x)]
    else:
        x, gr = limit(x, sr)
    if not loop:
        # Trimming moved which stretches are quiet; take out any offset they still show.
        x = trim_tail(remove_dc(x, sr), sr)
    after = q.measure(x, sr)
    report: dict[str, Any] = {"soundClass": sound_class, "steps": steps + ["loudness", "limiter"], "gainDb": round(gain_db, 2),
                              "limiterDb": gr, "loudnessCapped": capped, "before": before, "after": after}
    if loop:
        report["loop"] = loop_check(x, sr)
    return x, report
