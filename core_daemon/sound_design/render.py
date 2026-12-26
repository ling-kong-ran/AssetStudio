"""A design as sound. The same design, seed and take always give the same samples."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

from . import finish, levels
from .files import RATE
from .schema import fills, length
from .signals import driven, factor, filtered, movement, resonant, settling, tilt, turns
from .sources import SOURCES, Span, placed, round_and_round
from .space import answer

MOMENT = 0.03  # seconds; the loudest such stretch of a layer is what its gain counts from
MADE_UP = 40.0  # dB resonances and filters may take away before the layer gets quieter by the rest
END = 0.005  # seconds in which a layer that is still sounding is cut off
STEP = 0.01  # seconds from one value of an envelope to the next
FRAME, HOP = 2048, 960  # of the maps that tell which layer is heard where


@dataclass
class Layer:
    name: str
    start: float
    seconds: float
    loudness: float  # LUFS of its loudest 0.4 s in the finished sound
    envelope: np.ndarray  # dB every STEP from the start of the sound, 0 the loudest moment of all layers
    energy: np.ndarray  # (frames, bands), every HOP samples
    cut: bool  # its end does not run on into its beginning


@dataclass
class Sound:
    audio: np.ndarray  # (samples, 2)
    loop: bool
    layers: list[Layer]


def _stream(*parts: Any) -> np.random.Generator:
    """Chance of its own for every part, so that moving or removing one layer changes nothing in the others."""
    return np.random.default_rng(np.random.SeedSequence([p if isinstance(p, int) else zlib.crc32(str(p).encode()) for p in parts]))


def render(design: dict[str, Any], clips: dict[str, np.ndarray] | None = None, *, seed: int = 0, take: int = 0) -> Sound:
    """`design` has passed `schema.problems`; `clips` are recordings at RATE. Take 0 is the design as written, the others
    are varied by its `vary`."""
    loop, total = design["loop"], round(design["seconds"] * RATE)
    vary = (design.get("vary") or {}) if take else {}
    chance = _stream(seed, take, "vary")
    pitch, slope = (vary.get(key, 0) * chance.uniform(-1, 1) for key in ("pitch", "tilt"))
    parts, cuts = [], []
    for layer in design["layers"]:
        own = _stream(seed, take, "vary", layer["name"])
        begin, dry, cut = _layer(design, layer, clips or {}, seed, take, pitch, vary)
        if layer.get("start") and vary.get("time"):
            begin = max(0, begin + int(vary["time"] / 1000 * RATE * own.uniform(-1, 1)))
        parts.append((begin % total if loop else begin, dry * 10 ** (vary.get("gain", 0) * own.uniform(-1, 1) / 20)))
        cuts.append(cut)

    size = total if loop else max(total, *(begin + len(dry) for begin, dry in parts))
    space = design.get("space")
    room = answer(space) if space and space["amount"] > 0 else None
    mix, echo, maps = np.zeros((size, 2)), np.zeros((size, 2)), []
    for layer, (begin, dry) in zip(design["layers"], parts, strict=True):
        there = _at(dry, begin, size, loop)
        wet = (space["amount"] if room is not None else 0) * (1.0 if layer.get("send") is None else layer["send"]) * math.pi / 2
        mix += math.cos(wet) * there
        echo += math.sin(wet) * there
        maps.append((levels.loudest(there, RATE), _envelope(there), _energy(there)))
    if room is not None and np.any(echo):
        sounding = signal.oaconvolve(echo, room, axes=0)
        mix = mix + round_and_round(sounding, size) if loop else sounding + np.pad(mix, ((0, len(sounding) - size), (0, 0)))
    mix = _tilted(mix, slope, loop)
    mix = finish.without_offset(mix, RATE, periodic=loop)
    if not loop:
        mix = finish.trim_tail(mix, RATE)
    gain = 0.0
    if np.any(mix):
        mix, applied = finish.to_loudness(mix, RATE, design["loudness"], loop)
        gain = 20 * math.log10(applied)
    top = max(float(envelope.max()) for _, envelope, _ in maps)
    return Sound(mix, loop, [
        Layer(layer["name"], begin / RATE, length(layer, design["seconds"]), loud + gain, envelope - top, energy, cut)
        for layer, (begin, _), (loud, envelope, energy), cut in zip(design["layers"], parts, maps, cuts, strict=True)])


# ---------------------------------------------------------------------------------------------------------------- layer
def _layer(design, layer, clips, seed, take, pitch, vary) -> tuple[int, np.ndarray, bool]:
    """Where a layer begins, in samples, its sound on both sides, and whether it breaks off where it should go round."""
    source, name = layer["source"], layer["name"]
    count = max(1, round(length(layer, design["seconds"]) * RATE))
    closed = design["loop"] and fills(layer, design["seconds"])
    span = Span(count, closed, np.zeros(count), layer.get("width") or 0.0, _stream(seed, take, name, "source"),
                (vary.get("time") or 0) / 1000, clips)
    moved: dict[str, np.ndarray] = {}
    for i, move in enumerate(layer.get("moves") or []):
        passed = turns(span.curve(move["rate"], octaves=True), closed)
        rng = _stream(seed, take, "together", move["together"]) if move.get("together") else _stream(seed, take, name, "move", i)
        value = movement(move["shape"], passed, rng, closed)
        for key in ("pitch", "filter", "gain", "pan"):
            if move.get(key) is not None:
                far = span.curve(move[key])
                moved[key] = moved.get(key, 0.0) + (far * value - np.abs(far)) * 0.5 if key == "gain" else moved.get(key, 0.0) + far * value
    span.pitch = np.broadcast_to(np.asarray(moved.get("pitch", 0.0)) + pitch, count)
    x, below = SOURCES[source["type"]](source, span)
    whole = _loud(x)
    x = _shaped(x, layer, span, moved.get("filter", 0.0) + pitch)
    x = x * 10 ** (below / 20) / max(_loud(x), whole * 10 ** (-MADE_UP / 20))
    if layer.get("drive"):
        x = driven(np.take(x, np.arange(-64, len(x) + 64), axis=0, mode="wrap" if closed else "clip"), layer["drive"])[64:64 + len(x)] \
            if closed else driven(x, layer["drive"])
        x = x * 10 ** (below / 20) / _loud(x)
    gain = factor(span.curve(layer["gain"]) + moved.get("gain", 0.0))
    pan = np.clip((span.curve(layer["pan"]) if layer.get("pan") is not None else 0.0) + moved.get("pan", np.zeros(count)), -1, 1)
    rings = source["type"] == "hits"
    if not closed:
        attack = layer.get("attack")
        come = min(count, int((attack if attack is not None else 0 if rings else 1) / 1000 * RATE))
        if come > 1:
            gain[:come] *= np.sin(np.linspace(0, math.pi / 2, come)) ** 2
        if not rings:
            go = min(count // 2, int(END * RATE))
            gain[count - go:] *= np.cos(np.linspace(0, math.pi / 2, go)) ** 2
    if len(x) > count:  # what still rings after the end keeps the last values
        gain, pan = (np.concatenate([value, np.full(len(x) - count, value[-1])]) for value in (gain, pan))
    sides = placed(pan) if np.any(pan) else np.ones((1, 2))
    return round((layer.get("start") or 0) * RATE), x * gain[:len(x), None] * sides, span.cut


def _shaped(x, layer, span, higher):
    """Resonances and filters. In a layer that never stops they are given the end of it to settle on."""
    def places(row):
        at = span.curve(row["freq"], octaves=True) * 2 ** (np.asarray(higher) / 12)
        return np.concatenate([at, np.full(max(0, len(x) - len(at)), at[-1])])

    resonances = [(places(row), row["q"], row["gain"]) for row in layer.get("resonances") or []]
    filters = [(row["type"], places(row), row.get("q") or 0.7, row.get("gain") or 0.0) for row in layer.get("filters") or []]
    if not resonances and not filters:
        return x
    lead = max(settling(float(freq.min()), q) for freq, q in [(f, q) for f, q, _ in resonances] + [(f, q) for _, f, q, _ in filters]) if span.closed else 0
    if lead:
        back = np.arange(-lead, len(x)) % len(x)
        x, resonances, filters = x[back], [(f[back], q, g) for f, q, g in resonances], [(k, f[back], q, g) for k, f, q, g in filters]
    if resonances:
        x = resonant(x, resonances)
    for kind, freq, q, gain in filters:
        x = filtered(x, kind, freq, q, gain)
    return x[lead:]


def _loud(x: np.ndarray) -> float:
    """Level of the loudest MOMENT as the ear weighs it."""
    window = int(MOMENT * RATE)
    heard = np.mean(signal.sosfilt(levels.k_weighting(RATE), np.pad(x, ((0, window), (0, 0))), axis=0) ** 2, axis=1)
    passed = np.concatenate([[0.0], np.cumsum(heard)])
    return math.sqrt(max(float(np.max(passed[window:] - passed[:-window])) / window, 1e-24))


# ----------------------------------------------------------------------------------------------------------------- mix
def _at(x, begin, size, loop):
    if not loop:
        return np.pad(x, ((begin, size - begin - len(x)), (0, 0)))
    return round_and_round(np.pad(x, ((begin, 0), (0, 0))), size)


def _tilted(x, slope, loop):
    if not slope:
        return x
    # What the filter puts before an attack comes round to the end: into silence that is cut off, not into the sound.
    size = len(x) if loop else len(x) + RATE
    return np.fft.irfft(np.fft.rfft(x, size, axis=0) * tilt(size, slope)[:, None], size, axis=0)[:len(x)]


def _envelope(x: np.ndarray) -> np.ndarray:
    step = int(STEP * RATE)
    power = np.add.reduceat(np.mean(x ** 2, axis=1), np.arange(0, len(x), step)) / step
    return 10 * np.log10(power + 1e-20)


BANDS = 125 * 2 ** (np.arange(-6, 22) / 3)  # third octaves from 31 Hz to 16 kHz


def _energy(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((FRAME // 2, FRAME), (0, 0)))
    window, power = np.hanning(FRAME), 0.0
    for side in padded.T:
        frames = np.lib.stride_tricks.sliding_window_view(side, FRAME)[: len(x)][::HOP]
        power = power + np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    edges = np.searchsorted(np.fft.rfftfreq(FRAME, 1 / RATE), np.append(BANDS * 2 ** (-1 / 6), BANDS[-1] * 2 ** (1 / 6)))
    return np.stack([power[:, a:max(b, a + 1)].sum(axis=1) for a, b in zip(edges[:-1], edges[1:], strict=True)], axis=1)
