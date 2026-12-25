"""The four sources of a layer. Each returns (samples, channels) and the dB by which its loudest moment lies below full level."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal

from . import finish
from .files import RATE
from .signals import along, noise

TABLE = 16384
FINE = 6  # tables to an octave of overtones
CARRIED = 20000.0  # Hz; overtones above are left out instead of folded back
DECAY = math.log(1000)  # 60 dB
BODIES = 48  # different strikes among any number of them


@dataclass
class Span:
    """The stretch of time a source fills."""
    count: int  # samples of the layer itself
    closed: bool  # the end runs on into the beginning
    pitch: np.ndarray  # semitones on top of what is written, at every sample
    width: float
    rng: np.random.Generator
    event_time: float = 0.0  # seconds by which events of this take may differ
    clips: dict[str, np.ndarray] = field(default_factory=dict)
    cut: bool = False  # set by a source whose end could not be led into its beginning

    @property
    def u(self) -> np.ndarray:
        return np.arange(self.count) / self.count

    def curve(self, keys: Any, *, octaves: bool = False) -> np.ndarray:
        return along(keys, self.u, octaves=octaves, closed=self.closed)


def blown(source: dict, span: Span) -> tuple[np.ndarray, float]:
    """Noise. With width both sides hear partly the same and partly each its own."""
    if not span.width:
        return noise(span.rng, span.count, 1, source["slope"]), 0.0
    parts = noise(span.rng, span.count, 3, source["slope"])
    return math.sqrt(1 - span.width) * parts[:, :1] + math.sqrt(span.width) * parts[:, 1:], 0.0


# ----------------------------------------------------------------------------------------------------------------- tone
def _tables(slope: float, odd: bool, most: float) -> list[tuple[float, np.ndarray]]:
    """One turn of the wave with more and more overtones, from one alone on."""
    out, count = [], 1.0
    while True:
        k = np.arange(1, int(count) + 1)
        k = k[k % 2 == 1] if odd else k
        spectrum = np.zeros(TABLE // 2 + 1, complex)
        spectrum[k] = -0.5j * TABLE * k.astype(float) ** (slope / 6.0206)
        out.append((count, np.append(wave := np.fft.irfft(spectrum, TABLE), wave[0])))
        if count >= min(most, TABLE // 8):
            return out
        count *= 2 ** (1 / FINE)


def _waves(tables, passed: np.ndarray, carried: np.ndarray) -> np.ndarray:
    """The wave at every phase, faded between two tables whose overtones all fit below the limit of hearing there."""
    at = np.clip(FINE * np.log2(np.maximum(carried, 1.0)) - 1, 0, len(tables) - 1)
    place = (passed % 1.0) * TABLE
    i = np.minimum(place.astype(int), TABLE - 1)
    part, out = place - i, np.zeros(len(passed))
    for n in range(math.floor(at.min()), math.ceil(at.max()) + 1):
        weight = np.maximum(0.0, 1 - np.abs(at - n))
        used = np.flatnonzero(weight)
        table, j = tables[n][1], i[used]
        out[used] += weight[used] * (table[j] * (1 - part[used]) + table[j + 1] * part[used])
    return out


def _whole(ratio: float, around: int) -> float:
    """In a layer that never stops, the nearest ratio that comes out even at its end."""
    return max(1, round(ratio * around)) / around if around else ratio


def sung(source: dict, span: Span) -> tuple[np.ndarray, float]:
    fm, spread, rows = source.get("fm"), source.get("spread"), source.get("partials")
    pitch = np.minimum(span.curve(source["pitch"], octaves=True) * 2 ** (span.pitch / 12), CARRIED)
    index = span.curve(fm["index"]) if fm else None
    reach = float(np.max(pitch * (1 + (index + 1) * fm["ratio"]))) if fm else 0.0
    finer = 1 if reach < CARRIED else 2 if reach < 2 * CARRIED else 4
    if finer > 1:
        places = np.arange(span.count * finer) / finer
        pitch, index = np.interp(places, np.arange(span.count), pitch), np.interp(places, np.arange(span.count), index)
    seconds = np.arange(len(pitch)) / (RATE * finer)
    tables = _tables(source["harmonics"]["slope"], bool(source["harmonics"].get("odd")), CARRIED / float(pitch.min())) if source.get("harmonics") else None

    voices = spread["voices"] if spread else 1
    offsets = np.linspace(-1, 1, voices) if voices > 1 else np.zeros(1)
    out = np.zeros((len(pitch), 2 if span.width and voices > 1 else 1))
    for v, offset in enumerate(offsets):
        own = pitch * 2 ** (offset * (spread["cents"] if spread else 0) / 1200)
        passed = np.concatenate([[0.0], np.cumsum(own)[:-1]]) / (RATE * finer)
        whole = passed[-1] + own[-1] / (RATE * finer)
        turn = max(1, round(whole)) if span.closed else 0
        if turn:
            passed = passed * turn / whole
        phase, highest = passed + (span.rng.random() if voices > 1 else 0.0), own
        if fm:
            speed = _whole(fm["ratio"], turn)
            phase = phase + index * np.sin(2 * np.pi * speed * passed) / (2 * np.pi)
            highest = own * (1 + index * speed)
        if tables:
            wave = _waves(tables, phase, np.minimum(CARRIED / own, CARRIED * finer / highest))
        else:
            wave = np.zeros(len(pitch))
            for row in rows or [{"ratio": 1.0, "gain": 0.0}]:
                r = _whole(row["ratio"], turn)
                heard = np.clip((CARRIED + 1000 - r * own) / 1000, 0, 1) * 10 ** (row["gain"] / 20)
                if row.get("fade") is not None:
                    heard = heard * np.exp(-DECAY / row["fade"] * seconds)
                wave += heard * np.sin(2 * np.pi * r * phase)
        place = (1 if v % 2 else -1) * abs(offset) * span.width if out.shape[1] == 2 else 0.0
        out += wave[:, None] * (placed(place) if out.shape[1] == 2 else 1.0)
    return (signal.resample_poly(out, 1, finer, axis=0)[:span.count] if finer > 1 else out), 0.0


def placed(place: float | np.ndarray) -> np.ndarray:
    """Left and right factor of a place from -1 to 1, 1 and 1 in the middle."""
    turn = (np.asarray(place, float) + 1) * np.pi / 4
    return math.sqrt(2) * np.stack([np.cos(turn), np.sin(turn)], axis=-1)


# ----------------------------------------------------------------------------------------------------------------- hits
def _when(source: dict, span: Span) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Second, dB and semitones of every strike."""
    rng, scatter = span.rng, source.get("scatter") or {}
    if source.get("events") is not None:
        rows = source["events"]
        jitter = (scatter.get("time") or 0) / 1000
        t = np.array([row["t"] for row in rows], float) + jitter * rng.uniform(-1, 1, len(rows)) + span.event_time * rng.uniform(-1, 1, len(rows))
        length = span.count / RATE
        t = t % length if span.closed else np.maximum(0.0, t)
        gain, pitch = (np.array([row.get(key) or 0 for row in rows], float) for key in ("gain", "pitch"))
    else:
        rate, uneven = span.curve(source["rate"]), source.get("uneven") or 0.0
        passed = np.cumsum(rate) / RATE
        total = float(passed[-1])
        if total <= 0:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        count = max(1, round(total)) if span.closed else int(total + 6 * uneven * math.sqrt(total) + 20)
        gaps = rng.gamma(1 / uneven ** 2, uneven ** 2, count) if uneven > 0 else np.ones(count)
        if span.closed:
            gaps *= total / max(gaps.sum(), 1e-12)
        at = np.cumsum(gaps) - gaps[0] * (1 - min(1.0, uneven) * rng.random())
        at = np.sort(at % total) if span.closed else at[at < total]
        t = np.interp(at, np.concatenate([[0.0], passed]), np.arange(len(passed) + 1)) / RATE
        gain, pitch = np.zeros(len(t)), np.zeros(len(t))
    gain = gain - rng.uniform(0, 1, len(t)) * (scatter.get("gain") or 0)
    pitch = pitch + rng.uniform(-1, 1, len(t)) * (scatter.get("pitch") or 0)
    return t, gain, pitch + span.pitch[np.minimum((t * RATE).astype(int), len(span.pitch) - 1)]


def _body(source: dict, semitones: float, rng: np.random.Generator) -> np.ndarray:
    """One strike. A higher one is a smaller thing of the same material: contact and ring are shorter by as much."""
    scale = 2 ** (semitones / 12)
    spot = (source.get("scatter") or {}).get("spot") or 0
    rows, hiss, bend = source.get("modes") or [], source.get("noise"), source.get("bend") or 0
    rings = [row["ring"] for row in rows] + ([hiss["ring"]] if hiss else [])
    a = source["strike"] / 1000 / 4 / scale
    count = int(RATE * (1.1 * max(rings) / scale + 12 * a)) + 2
    out = np.zeros(count)
    for row in rows:
        gain = 10 ** ((row["gain"] + rng.uniform(-spot, spot)) / 20)
        ring = row["ring"] / scale
        t = np.arange(min(count, int(RATE * 1.1 * ring) + 2)) / RATE
        if bend:
            freq = row["freq"] * scale * 2 ** (bend / 12 * (1 - np.exp(-5 * t / ring)))
            wave = np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.clip((CARRIED - freq) / 1000, 0, 1)
        else:
            freq = row["freq"] * scale
            wave = np.sin(2 * np.pi * freq * t) if freq < CARRIED else np.zeros(len(t))
        out[:len(t)] += gain * wave * np.exp(-DECAY / ring * t)
    if hiss:
        ring = hiss["ring"] / scale
        length = min(count, int(RATE * 1.1 * ring) + 2)
        gain = 10 ** ((hiss["gain"] + rng.uniform(-spot, spot)) / 20) / math.sqrt(2)
        out[:length] += gain * noise(rng, length, 1, hiss["slope"])[:, 0] * np.exp(-DECAY / ring * np.arange(length) / RATE)
    # The force of the contact, t exp(-t/a): it takes the edge off above 1/(2 pi a) and has no holes in its spectrum.
    keep = math.exp(-1 / (a * RATE))
    return signal.lfilter([(1 - keep) ** 2], [1, -2 * keep, keep ** 2], out)


def struck(source: dict, span: Span) -> tuple[np.ndarray, float]:
    t, gain, pitch = _when(source, span)
    if not len(t):
        return np.zeros((span.count, 1)), 0.0
    longest = max([row["ring"] for row in source.get("modes") or []] + ([source["noise"]["ring"]] if source.get("noise") else []))
    effort = longest * 2 ** (-float(pitch.min()) / 12) * RATE * (len(source.get("modes") or []) + 1)
    kinds = min(len(t), max(6, min(BODIES, int(3e7 / effort))))
    # Strikes of about the same pitch share one body; without differences in pitch chance decides who shares.
    order = np.argsort(pitch + span.rng.uniform(0, 1e-3, len(t)))
    out = np.zeros((span.count, 2 if span.width else 1))
    where = span.rng.uniform(-span.width, span.width, len(t))
    sides = placed(where) if span.width else np.ones((len(t), 1))
    for group in np.array_split(order, kinds):
        body = _body(source, float(np.median(pitch[group])), span.rng)
        out = _laid(out, t[group] * RATE, 10 ** (gain[group] / 20), sides[group], body)
    return (round_and_round(out, span.count) if span.closed else out), float(gain.max())


def _laid(out, at, level, sides, body):
    """Adds one body at every place in `at`. A strike between two samples is shared by both."""
    first = at.astype(int)
    late, end = at - first, int(first.max()) + len(body) + 1
    if len(out) < end:
        out = np.concatenate([out, np.zeros((end - len(out), out.shape[1]))])
    if len(at) * (len(body) + 9000) < 60 * end:
        for i, begin in enumerate(first):
            one = np.append(body, 0.0) * (1 - late[i]) + np.append(0.0, body) * late[i]
            out[begin:begin + len(one)] += level[i] * one[:, None] * sides[i]
        return out
    train = np.zeros((int(first.max()) + 2, out.shape[1]))
    np.add.at(train, first, (level * (1 - late))[:, None] * sides)
    np.add.at(train, first + 1, (level * late)[:, None] * sides)
    out[:end] += signal.oaconvolve(train, body[:, None], axes=0)[:end]
    return out


def round_and_round(x: np.ndarray, count: int) -> np.ndarray:
    """What sounds past `count` samples goes on at the beginning."""
    rounds = -(-len(x) // count)
    return np.pad(x, ((0, rounds * count - len(x)), (0, 0))).reshape(rounds, count, -1).sum(axis=0) if rounds > 1 or len(x) < count else x


# ----------------------------------------------------------------------------------------------------------------- clip
CROSSED = 0.45  # seconds over which a repeated recording fades into itself, at most a quarter of it


def _read(x: np.ndarray, at: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """The recording at the places `at`, nothing outside of it. What would rise above hearing at that speed is taken out before."""
    levels = np.clip(2 * np.log2(np.maximum(speed, 1.0)), 0, None)
    out = np.zeros((len(at), x.shape[1]))
    for n in range(math.floor(levels.min()), math.ceil(levels.max()) + 1):
        weight = np.maximum(0.0, 1 - np.abs(levels - n))
        used = np.flatnonzero(weight)
        if not len(used):
            continue
        version = x if n == 0 else signal.sosfiltfilt(signal.butter(6, CARRIED / math.sqrt(2) ** n, "lowpass", fs=RATE, output="sos"), x, axis=0)
        version = np.pad(signal.resample_poly(version, 2, 1, axis=0), ((2, 4), (0, 0)))
        place = np.clip(at[used] * 2, -1, 2 * len(x)) + 2
        i = np.clip(place.astype(int), 1, len(version) - 3)
        f = (place - i)[:, None]
        a, b, c, d = (version[i + k] for k in (-1, 0, 1, 2))
        out[used] += weight[used, None] * (b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a))))
    out[(at < 0) | (at >= len(x))] = 0
    return out


def played(source: dict, span: Span) -> tuple[np.ndarray, float]:
    whole = span.clips[source["clip"]]
    first, last = int(source["from"] * RATE), min(len(whole), int(math.ceil(source["to"] * RATE)))
    speed = (span.curve(source["speed"], octaves=True) if source.get("speed") is not None else np.ones(span.count)) * 2 ** (span.pitch / 12)
    # A layer that never stops is played on past its end and faded into its beginning.
    extra = min(int(CROSSED * RATE), span.count // 3) if span.closed else 0
    speed = np.concatenate([speed, speed[:extra]])
    at = np.concatenate([[0.0], np.cumsum(speed)[:-1]])
    cross = max(1, min(int(CROSSED * RATE), (last - first) // 4))
    turn = last - first - cross
    again = source.get("repeat") and at[-1] >= turn
    # Of a long recording only what is played, and a second more: the filters of `_read` hear less than that ahead.
    if not again and (played_ := math.ceil(at[-1]) + RATE) < last - first:
        first, last = (last - played_, last) if source.get("reverse") else (first, first + played_)
    x = whole[first:last]
    if source.get("reverse"):
        x = x[::-1]
    if again:
        round_ = np.concatenate([finish.crossed(x[turn:], x[:cross]), x[cross:turn]])
        x = np.concatenate([x[:turn], round_, round_[:8]])
        at = np.where(at < turn, at, turn + (at - turn) % turn)
    out = _read(x, at, speed)
    if x.shape[1] == 2:
        middle = out.mean(axis=1, keepdims=True)
        out = middle + span.width * (out - middle) if span.width else middle
    past = out[span.count:]
    if len(past) > 1 and np.any(past):
        out = np.concatenate([finish.crossed(past, out[:len(past)]), out[len(past):span.count]])
    elif span.closed:
        span.cut = _broken(out[:span.count])
    return out[:span.count], 0.0


def _broken(x: np.ndarray) -> bool:
    """Whether the end of `x` jumps or breaks off when its beginning follows."""
    near = RATE // 100
    around = np.concatenate([x[-near:], x[:near]])
    steps = np.abs(np.diff(around, axis=0)).max(axis=1)
    level = [float(np.sqrt(np.mean(part ** 2))) + 1e-9 for part in (x[-near:], x[:near])]
    return bool(steps[near - 1] > 4 * np.percentile(steps, 95) + 1e-6 or level[0] > 10 * level[1])


SOURCES: dict[str, Callable[[dict, Span], tuple[np.ndarray, float]]] = {"noise": blown, "tone": sung, "hits": struck, "clip": played}
