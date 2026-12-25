"""Sound files in and out. Sound is float (frames, channels) in -1..1."""

from __future__ import annotations

import io
import math
import os
import shutil
import struct
import sys
import tempfile
from collections.abc import Iterable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy import signal

from .. import run_program
from ..i18n import tr
from ..store import Problem

RATE = 48000
BLOCK = 1 << 20  # frames of a long sound that are in memory at once
FFMPEG_SECONDS = 120
MOST_BYTES = 2 ** 32 - 256  # a WAV counts its bytes in 32 bits
TOO_LONG = "more than 4 GiB as a WAV, which is all that this format holds; cut it into shorter files first"


def as_frames(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    return np.nan_to_num(x[:, None] if x.ndim == 1 else x)


def resample(x: np.ndarray, sr: int, target: int = RATE) -> np.ndarray:
    if sr == target:
        return x
    r = Fraction(target, sr).limit_denominator(1000)
    return signal.resample_poly(x, r.numerator, r.denominator, axis=0)


# ------------------------------------------------------------------------------------------------------------------ WAV
def _head(file: BinaryIO) -> tuple[int, int, int, int, int, int]:
    """What a WAV holds: its encoding (1 whole numbers, 3 floats), channels, rate, bytes per value, and where its samples lie and how many
    bytes they are."""
    whole = file.seek(0, os.SEEK_END)
    file.seek(0)
    head = file.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt, samples = 12, None, None
    while pos + 8 <= whole:
        file.seek(pos)
        cid, size = struct.unpack("<4sI", file.read(8))
        if cid == b"fmt ":
            fmt = file.read(size)
        elif cid == b"data":
            samples = pos + 8, min(size, whole - pos - 8)
        pos += 8 + size + (size & 1)
    if fmt is None or samples is None or len(fmt) < 16:
        raise ValueError("missing fmt or data chunk")
    tag, ch, sr, _, align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = struct.unpack("<H", fmt[24:26])[0]
    if ch <= 0 or sr <= 0 or align <= 0:
        raise ValueError("invalid WAV header")
    return tag, ch, int(sr), align // ch, samples[0], samples[1] // align * align


def _content(raw: bytes) -> tuple[int, int, int, int, bytes]:
    """The same of a WAV in memory, with the samples as they lie there."""
    *kind, start, size = _head(io.BytesIO(raw))
    return *kind, raw[start:start + size]


KNOWN = {(1, 1), (1, 2), (1, 3), (1, 4), (3, 4), (3, 8)}


def _values(tag: int, width: int, payload: bytes) -> np.ndarray:
    if tag == 3:
        return np.nan_to_num(np.frombuffer(payload, dtype="<f4" if width == 4 else "<f8").astype(np.float64))
    if width == 1:
        return (np.frombuffer(payload, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    if width == 2:
        return np.frombuffer(payload, dtype="<i2") / 32768.0
    if width == 3:
        b = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        i = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        return np.where(i & 0x800000, i - 0x1000000, i) / 8388608.0
    return np.frombuffer(payload, dtype="<i4") / 2147483648.0


class Wav:
    """A WAV file (PCM of 8 to 32 bits, floats of 32 or 64, plain or WAVE_FORMAT_EXTENSIBLE) whose samples are read where they are
    asked for, so that its length costs no memory."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as file:
            self._tag, self.channels, self.rate, self._width, self._start, size = _head(file)
        if (self._tag, self._width) not in KNOWN:
            raise ValueError(f"unsupported WAV encoding (format {self._tag}, {self._width * 8}-bit)")
        self._frame = self.channels * self._width
        self.frames = size // self._frame

    def read(self, first: int, last: int) -> np.ndarray:
        """The frames [first, last) as float64 (frames, channels)."""
        with self.path.open("rb") as file:
            file.seek(self._start + first * self._frame)
            return _values(self._tag, self._width, file.read((last - first) * self._frame)).reshape(-1, self.channels)

    def blocks(self, first: int = 0, last: int | None = None) -> Iterator[np.ndarray]:
        end = self.frames if last is None else last
        for at in range(first, end, BLOCK):
            yield self.read(at, min(at + BLOCK, end))


class Samples:
    """The sound of a WAV at RATE in one or two channels, read where it is asked for: `samples[a:b]` is float64 (frames, channels)."""

    def __init__(self, wav: Wav):
        r = Fraction(RATE, wav.rate).limit_denominator(1000)
        self._wav, self._up, self._down = wav, r.numerator, r.denominator
        # What the filter of `resample` hears before and after a place, in steps of `down` frames.
        self._near = math.ceil(10 * max(r.numerator, r.denominator) / (r.numerator * r.denominator)) + 1
        self.shape = (-(-wav.frames * r.numerator // r.denominator), min(wav.channels, 2))

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, part: slice) -> np.ndarray:
        a, b, step = part.indices(len(self))
        if step != 1:
            raise ValueError("samples are read in one piece")
        b = max(a, b)
        begin = max(0, a // self._up - self._near)
        x = self._wav.read(begin * self._down, min(self._wav.frames, (b // self._up + 1 + self._near) * self._down))
        x = resample(x, self._wav.rate)[a - begin * self._up:b - begin * self._up]
        return x if x.shape[1] <= 2 else x.mean(axis=1, keepdims=True)

    def blocks(self) -> Iterator[np.ndarray]:
        for at in range(0, len(self), BLOCK):
            yield self[at:at + BLOCK]


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """A whole WAV in memory -> float64 (frames, ch)."""
    tag, ch, sr, width, payload = _content(bytes(data))
    if (tag, width) not in KNOWN:
        raise ValueError(f"unsupported WAV encoding (format {tag}, {width * 8}-bit)")
    return _values(tag, width, payload).reshape(-1, ch), sr


def _pcm24(x: np.ndarray) -> bytes:
    i = np.clip(np.round(np.clip(x, -1.0, 1.0) * 8388607.0), -8388608, 8388607).astype(np.int32).reshape(-1)
    return np.stack([i & 0xFF, (i >> 8) & 0xFF, (i >> 16) & 0xFF], axis=1).astype(np.uint8).tobytes()


def write_wav(path: Path, blocks: Iterable[np.ndarray], channels: int, sr: int) -> Wav:
    """A 24 bit WAV from a sound that comes in pieces."""
    size = 0
    with path.open("wb") as file:
        file.write(_wav(b"", channels, sr, 3))
        for block in blocks:
            pcm = _pcm24(block)
            size += len(pcm)
            if size > MOST_BYTES:
                raise ValueError(TOO_LONG)
            file.write(pcm)
        file.write(b"\0" * (size & 1))
        file.seek(0)
        file.write(_wav(b"", channels, sr, 3, size=size))
    return Wav(path)


def encode_wav(audio: np.ndarray, sr: int, bits: int = 24) -> bytes:
    x = np.clip(as_frames(audio), -1.0, 1.0)
    if bits == 16:
        # TPDF dither keeps fades and tails free of truncation distortion.
        rng = np.random.default_rng(0)
        d = (rng.random(x.shape) - rng.random(x.shape)) / 32768.0
        pcm = np.clip(np.round((x + d) * 32767.0), -32768, 32767).astype("<i2").tobytes()
    elif bits == 24:
        pcm = _pcm24(x)
    else:
        raise ValueError("bits must be 16 or 24")
    return _wav(pcm, x.shape[1], sr, bits // 8)


def _wav(pcm: bytes, ch: int, sr: int, width: int, more: bytes = b"", size: int | None = None) -> bytes:
    """`size`: that many bytes of samples follow later."""
    body = pcm + b"\0" * (len(pcm) & 1) + more if more else pcm
    size = len(pcm) if size is None else size
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + size + len(body) - len(pcm), b"WAVE", b"fmt ", 16, 1, ch, sr,
                       sr * ch * width, ch * width, width * 8, b"data", size)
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


def _ffmpeg(source: Path, out: Path, *args: str) -> None:
    """RuntimeError: ffmpeg refused what it was given. Problem: it did not come to an end of its own, which says nothing about that."""
    allowed = FFMPEG_SECONDS + 2 * source.stat().st_size / 2 ** 20  # a long recording takes as long as it is large
    try:
        code, _, err, late = run_program.run([str(ffmpeg_path()), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source.resolve()), *args, str(out.resolve())],
                                             cwd=out.parent, timeout=allowed)
    except OSError as exc:
        raise Problem(503, tr("ffmpeg 没有运行完：{reason}", reason=exc), code="SOUND_FFMPEG") from exc
    if late or run_program.crashed(code):
        raise Problem(502, tr("ffmpeg 没有运行完：{reason}", reason=f"{allowed:.0f} s" if late else f"exit {code}"), code="SOUND_FFMPEG")
    if code != 0:
        raise RuntimeError(f"ffmpeg failed (exit {code}): {err.decode('utf-8', errors='replace').strip() or 'no message'}")


def _through_soundfile(path: Path, out: Path) -> Wav:
    """Any format libsndfile reads (OGG, FLAC, MP3, AIFF)."""
    sf = soundfile_module()
    if sf is None:
        raise RuntimeError("soundfile is not available")
    with sf.SoundFile(str(path)) as file:
        return write_wav(out, (np.nan_to_num(block) for block in file.blocks(BLOCK, dtype="float64", always_2d=True)), file.channels, int(file.samplerate))


def encode_ogg(wav: Wav, quality: int = 6) -> bytes | None:
    """OGG Vorbis via bundled soundfile/libsndfile (preferred) or ffmpeg with libvorbis as fallback; None if unavailable."""
    sf = soundfile_module()
    if sf is not None:
        buf = io.BytesIO()
        # libsndfile maps compression_level inversely to Vorbis quality (0.5 ≈ q5, 0.4 ≈ q6).
        with sf.SoundFile(buf, "w", samplerate=wav.rate, channels=wav.channels, format="OGG", subtype="VORBIS",
                          compression_level=max(0.0, min(1.0, 1.0 - float(quality) / 10.0))) as out:
            for block in wav.blocks():
                out.write(np.clip(block, -1.0, 1.0))
        data = buf.getvalue()
        if data[:4] == b"OggS":
            return data
    if not ffmpeg_path():
        return None
    with tempfile.TemporaryDirectory(prefix="sfx_ogg_") as tmp:
        dst = Path(tmp) / "out.ogg"
        _ffmpeg(wav.path, dst, "-c:a", "libvorbis", "-q:a", str(quality))
        return dst.read_bytes()


def _media_foundation(path: Path, out: Path) -> Wav:
    """The sound of a media file read by Windows' own decoders, through OpenCV."""
    import cv2

    cap = cv2.VideoCapture()
    if not cap.open(str(path), cv2.CAP_MSMF, [cv2.CAP_PROP_AUDIO_STREAM, 0, cv2.CAP_PROP_VIDEO_STREAM, -1,
                                              cv2.CAP_PROP_AUDIO_DATA_DEPTH, cv2.CV_16S]):
        raise RuntimeError("no sound that Windows can decode")
    try:
        sr, channels = int(cap.get(cv2.CAP_PROP_AUDIO_SAMPLES_PER_SECOND)), int(cap.get(cv2.CAP_PROP_AUDIO_TOTAL_CHANNELS))
        base = int(cap.get(cv2.CAP_PROP_AUDIO_BASE_INDEX))

        def blocks():
            while cap.grab():
                yield np.stack([cap.retrieve(flag=base + c)[1].reshape(-1) for c in range(channels)], axis=1) / 32768.0

        wav = write_wav(out, blocks(), channels, sr)
    finally:
        cap.release()
    if not wav.frames:
        raise RuntimeError("no sound that Windows can decode")
    return wav


def _through_ffmpeg(path: Path, out: Path) -> Wav:
    _ffmpeg(path, out, "-vn", "-c:a", "pcm_s24le")
    if out.stat().st_size > MOST_BYTES:
        raise ValueError(TOO_LONG)
    return Wav(out)


def opened(path: Path, out: Path) -> Wav:
    """The sound in a recording or a video, whatever its format: the file itself when it is a usual WAV, or one that is written to
    `out`. Raises when no decoder on this computer reads it."""
    reasons = []
    try:
        return Wav(path)
    except ValueError as exc:
        with path.open("rb") as file:
            if file.read(4) == b"RIFF":
                reasons.append(str(exc))  # a kind of WAV that only a decoder knows
    for way in (_through_soundfile, *((_media_foundation,) if sys.platform == "win32" else ()), *((_through_ffmpeg,) if ffmpeg_path() else ())):
        try:
            return way(path, out)
        except Problem:
            raise
        except Exception as exc:  # every decoder has errors of its own; all of them are said when none reads the file
            reasons.append(str(exc))
    raise ValueError("; ".join(reasons))
