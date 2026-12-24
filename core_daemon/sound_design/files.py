"""Sound files in and out. Sound is float (frames, channels) in -1..1."""

from __future__ import annotations

import io
import os
import shutil
import struct
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal

from .. import run_program
from ..i18n import tr
from ..store import Problem

RATE = 48000
FFMPEG_SECONDS = 120


def as_frames(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    return np.nan_to_num(x[:, None] if x.ndim == 1 else x)


def resample(x: np.ndarray, sr: int, target: int = RATE) -> np.ndarray:
    if sr == target:
        return x
    r = Fraction(target, sr).limit_denominator(1000)
    return signal.resample_poly(x, r.numerator, r.denominator, axis=0)


# ------------------------------------------------------------------------------------------------------------------ WAV
def _content(raw: bytes) -> tuple[int, int, int, int, bytes]:
    """What a WAV holds: its encoding (1 whole numbers, 3 floats), channels, rate, bytes per value, and the samples as they lie there."""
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
    return tag, ch, int(sr), align // ch, payload[: len(payload) // align * align]


def read_wav(data: bytes | str | Path) -> tuple[np.ndarray, int]:
    """PCM 8/16/24/32-bit and float 32/64 WAV, plain or WAVE_FORMAT_EXTENSIBLE -> float64 (frames, ch)."""
    tag, ch, sr, width, payload = _content(Path(data).read_bytes() if isinstance(data, (str, Path)) else bytes(data))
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
    return np.nan_to_num(x.reshape(-1, ch)), sr


def encode_wav(audio: np.ndarray, sr: int, bits: int = 24) -> bytes:
    x = np.clip(as_frames(audio), -1.0, 1.0)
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
    return _wav(pcm, x.shape[1], sr, bits // 8)


def _wav(pcm: bytes, ch: int, sr: int, width: int, more: bytes = b"") -> bytes:
    body = pcm + b"\0" * (len(pcm) & 1) + more if more else pcm
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(body), b"WAVE", b"fmt ", 16, 1, ch, sr,
                       sr * ch * width, ch * width, width * 8, b"data", len(pcm))
    return head + body


def shape(wav: bytes) -> tuple[int, int]:
    """The channels and the rate of a WAV."""
    return _content(wav)[1:3]


def wav_for_engine(data: bytes, *, loop: bool) -> bytes:
    """A WAV as every game engine imports it: 16 or 24 bit, with nothing in it but the samples, and for a loop the mark that it
    goes on from its last sample with its first."""
    tag, ch, sr, width, pcm = _content(data)
    if tag != 1 or width not in (2, 3):
        return wav_for_engine(encode_wav(*read_wav(data)), loop=loop)
    last = len(pcm) // (ch * width) - 1
    mark = struct.pack("<4s10I6I", b"smpl", 60, 0, 0, round(1e9 / sr), 60, 0, 0, 0, 1, 0, 0, 0, 0, last, 0, 0)
    return _wav(pcm, ch, sr, width, mark if loop else b"")


# ------------------------------------------------------------------------------------------------------- other formats
def soundfile_module():
    try:
        import soundfile  # type: ignore[import-untyped]
        return soundfile
    except (ImportError, OSError):
        return None


def ffmpeg_path() -> str | None:
    explicit = os.environ.get("ASSET_STUDIO_FFMPEG", "").strip()
    return explicit if explicit and Path(explicit).is_file() else shutil.which("ffmpeg")


def _ffmpeg(folder: Path, *args: str) -> None:
    """RuntimeError: ffmpeg refused what it was given. Problem: it did not come to an end of its own, which says nothing about that."""
    try:
        code, _, err, late = run_program.run([str(ffmpeg_path()), "-hide_banner", "-loglevel", "error", "-y", *args], cwd=folder, timeout=FFMPEG_SECONDS)
    except OSError as exc:
        raise Problem(503, tr("ffmpeg 没有运行完：{reason}", reason=exc), code="SOUND_FFMPEG") from exc
    if late or code < 0 or code >= 0xC0000000:  # a signal, or the status of a crash on Windows
        raise Problem(502, tr("ffmpeg 没有运行完：{reason}", reason=f"{FFMPEG_SECONDS} s" if late else f"exit {code}"), code="SOUND_FFMPEG")
    if code != 0:
        raise RuntimeError(f"ffmpeg failed (exit {code}): {err.decode('utf-8', errors='replace').strip() or 'no message'}")


def read_ogg(data: bytes | str | Path) -> tuple[np.ndarray, int]:
    """Any format libsndfile reads (OGG, FLAC, MP3, AIFF) -> float64 (frames, ch)."""
    sf = soundfile_module()
    if sf is None:
        raise RuntimeError("soundfile is not available")
    x, sr = sf.read(Path(data) if isinstance(data, (str, Path)) else io.BytesIO(bytes(data)), dtype="float64", always_2d=True)
    return np.nan_to_num(x), int(sr)


def encode_ogg(audio: np.ndarray, sr: int, quality: int = 6) -> bytes | None:
    """OGG Vorbis via bundled soundfile/libsndfile (preferred) or ffmpeg with libvorbis as fallback; None if unavailable."""
    x = np.clip(as_frames(audio), -1.0, 1.0)
    sf = soundfile_module()
    if sf is not None:
        buf = io.BytesIO()
        # libsndfile maps compression_level inversely to Vorbis quality (0.5 ≈ q5, 0.4 ≈ q6).
        sf.write(buf, x, int(sr), format="OGG", subtype="VORBIS", compression_level=max(0.0, min(1.0, 1.0 - float(quality) / 10.0)))
        data = buf.getvalue()
        if data[:4] == b"OggS":
            return data
    if not ffmpeg_path():
        return None
    with tempfile.TemporaryDirectory(prefix="sfx_ogg_") as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.ogg"
        src.write_bytes(encode_wav(x, sr, 24))
        _ffmpeg(Path(tmp), "-i", str(src), "-c:a", "libvorbis", "-q:a", str(quality), str(dst))
        return dst.read_bytes()


def _media_foundation(path: Path) -> tuple[np.ndarray, int]:
    """The sound of a media file read by Windows' own decoders, through OpenCV."""
    import cv2

    cap = cv2.VideoCapture()
    if not cap.open(str(path), cv2.CAP_MSMF, [cv2.CAP_PROP_AUDIO_STREAM, 0, cv2.CAP_PROP_VIDEO_STREAM, -1,
                                              cv2.CAP_PROP_AUDIO_DATA_DEPTH, cv2.CV_16S]):
        raise RuntimeError("no sound that Windows can decode")
    try:
        sr, channels = int(cap.get(cv2.CAP_PROP_AUDIO_SAMPLES_PER_SECOND)), int(cap.get(cv2.CAP_PROP_AUDIO_TOTAL_CHANNELS))
        base, blocks = int(cap.get(cv2.CAP_PROP_AUDIO_BASE_INDEX)), []
        while cap.grab():
            blocks.append(np.stack([cap.retrieve(flag=base + c)[1].reshape(-1) for c in range(channels)], axis=1))
    finally:
        cap.release()
    if not blocks:
        raise RuntimeError("no sound that Windows can decode")
    return np.concatenate(blocks) / 32768.0, sr


def read(path: Path) -> tuple[np.ndarray, int]:
    """The sound in a recording or a video, whatever its format. Raises when no decoder on this computer reads it."""
    with path.open("rb") as fh:
        if fh.read(4) == b"RIFF" and path.suffix.lower() == ".wav":
            return read_wav(path)
    reasons = []
    for way in (read_ogg, *((_media_foundation,) if sys.platform == "win32" else ()), *((_through_ffmpeg,) if ffmpeg_path() else ())):
        try:
            return way(path)
        except Problem:
            raise
        except Exception as exc:  # every decoder has errors of its own; all of them are said when none reads the file
            reasons.append(str(exc))
    raise ValueError("; ".join(reasons))


def _through_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory(prefix="sound_") as tmp:
        out = Path(tmp) / "out.wav"
        _ffmpeg(Path(tmp), "-i", str(path.resolve()), "-vn", "-c:a", "pcm_s24le", str(out))
        return read_wav(out)
