"""What a sound is in numbers, and what is wrong with it: against the design it was made from, never against an idea of
what it shows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..i18n import tr
from . import finish, levels
from .files import RATE
from .render import BANDS, HOP, STEP, Sound

OFF = 1.0  # dB the loudness may miss its target
RISE = 6.0  # dB by which a band has to grow within a few hundredths of a second to be heard as something new
NEAR = 0.035  # seconds between a mark and what is heard for it
HIDDEN = -9.0  # dB below all other layers, in every third octave at every moment: nobody hears it
FLOOR = -50.0  # dB below the loudest place, where nothing counts any more
LOW = 120.0  # Hz small speakers begin at
HELD = 0.1  # seconds a level has to last for its sudden end to be heard as a cut
SAME = 1.5  # dB two takes have to differ on average to be heard as two
OCTAVES = 31.25 * 2.0 ** np.arange(10)


@dataclass
class Finding:
    part: str  # the layer or mark, empty for the whole sound
    at: float | None  # seconds
    what: str
    fails: bool = True

    def __str__(self):
        where = " ".join(piece for piece in (self.part, "" if self.at is None else f"{self.at:.2f} s") if piece)
        return f"{where}: {self.what}" if where else self.what

    def out(self) -> dict[str, Any]:
        return {"part": self.part, "at": None if self.at is None else round(self.at, 3), "what": str(self), "fails": self.fails}


# ------------------------------------------------------------------------------------------------------------- onsets
def _octaves(audio: np.ndarray, window: int, hop: int) -> np.ndarray:
    """(moments, octaves) power, moment i being the `window` samples from i * hop on."""
    size = max(256, 2 ** int(np.ceil(np.log2(window))))
    padded = np.pad(audio, ((0, window), (0, 0)))
    count = -(-len(audio) // hop)
    edges = np.searchsorted(np.fft.rfftfreq(size, 1 / RATE), np.append(OCTAVES / 2 ** 0.5, 20000))
    out = np.zeros((count, len(OCTAVES)))
    shape = np.hanning(window + 2)[1:-1]
    for i in range(0, count, 2000):
        at = np.arange(i, min(count, i + 2000)) * hop
        for side in padded.T:
            passed = np.cumsum(np.abs(np.fft.rfft(side[at[:, None] + np.arange(window)] * shape, size, axis=1)) ** 2, axis=1)
            out[i:i + 2000] += passed[:, edges[1:]] - passed[:, edges[:-1]]
    return out


def rises(audio: np.ndarray, loop: bool, window: float = 0.012, hop: float = 0.0025) -> tuple[np.ndarray, float]:
    """By how many dB something new sounds at every moment, and the seconds between two moments. A band counts as far as
    it is heard at all at that moment."""
    step, width = int(hop * RATE), int(window * RATE)
    lead = width * 4
    before = np.take(audio, np.arange(-lead, 0), axis=0, mode="wrap") if loop else np.zeros((lead, audio.shape[1]))
    power = _octaves(np.concatenate([before, audio]), width, step)
    whole = power.sum(axis=1)
    floor = max(float(whole.max()), 1e-20) * 10 ** (FLOOR / 10)
    first, back, wide = lead // step, max(1, width // step), max(1, 2 * width // step)
    out = np.zeros(len(power) - first)
    for i in range(first, len(power)):
        past = power[i - back - wide:i - back + 1].max(axis=0)
        heard = (power[i] > floor) & (power[i] > 0.03 * whole[i])
        out[i - first] = np.max(np.where(heard, 10 * np.log10((power[i] + floor) / (past + floor)), 0), initial=0)
    return out, step / RATE


def onsets(audio: np.ndarray, loop: bool = False) -> list[float]:
    """Seconds at which something begins."""
    rise, step = rises(audio, loop)
    out: list[tuple[float, float]] = []
    for i in np.flatnonzero(rise >= RISE):
        if rise[i] < rise[max(0, i - 4):i + 5].max():
            continue
        # The window sees an attack as soon as it reaches into it.
        at = i * step + 0.004
        if out and at - out[-1][0] < 0.03:
            out[-1] = max(out[-1], (at, float(rise[i])), key=lambda one: one[1])
        else:
            out.append((at, float(rise[i])))
    return sorted(round(float(at % (len(audio) / RATE) if loop else at), 3) for at, _ in out)


# -------------------------------------------------------------------------------------------------------------- facts
def facts(audio: np.ndarray, loop: bool = False) -> dict[str, Any]:
    """A sound in numbers, for somebody who cannot hear it."""
    starts, seconds = onsets(audio, loop), len(audio) / RATE
    power = _octaves(audio, 2048, 1024)
    share = 10 * np.log10(power.sum(axis=0) + 1e-20)
    loudest = int(np.argmax(power.sum(axis=1)))
    # The time holding the middle 90% of the energy survives gain changes and silent padding.
    energy = np.cumsum(np.sum(audio ** 2, axis=1))
    spread = np.searchsorted(energy, energy[-1] * np.array([.05, .95])) / RATE if energy[-1] else None
    return {
        "samplePeak": round(levels.db(float(np.max(np.abs(audio)))), 2),
        "energy90": [round(float(t), 4) for t in spread] if spread is not None else None,
        "onsetIntervals": np.diff(starts).round(3).tolist(),
        "seconds": round(seconds, 3), "loudness": round(finish.loudness(audio, RATE, loop), 1), "peak": round(levels.true_peak(audio), 1),
        "loudestAt": round(loudest * 1024 / RATE, 2),
        "onsets": starts[:40], **({"moreOnsets": len(starts) - 40} if len(starts) > 40 else {}),
        "octaves": {f"{freq:g} Hz": round(float(value), 1) for freq, value in zip(OCTAVES.round(), share - share.max(), strict=True)},
        "falls": _falls(audio, loudest * 1024), "tones": tones(audio, starts, loudest * 1024 / RATE),
    }


def _falls(audio: np.ndarray, start: int) -> dict[str, float]:
    """Seconds from the loudest moment until the sound stays that far below it."""
    step = RATE // 100
    count = max(1, len(audio) // step)
    level = 10 * np.log10(np.mean(audio[:count * step] ** 2, axis=1).reshape(count, -1).mean(axis=1) + 1e-20) if len(audio) >= step else np.zeros(1)
    first = min(start // step, count - 1)
    out = {}
    for down in (10, 20, 40):
        over = np.flatnonzero(level[first:] > level[first:].max() - down)
        if first + over[-1] + 1 < count:
            out[f"by {down} dB"] = round(float(over[-1] + 1) * step / RATE, 2)
    return out


def tones(audio: np.ndarray, starts: list[float], loudest: float, most: int = 8) -> list[dict[str, float]]:
    """The strongest single tones after the onset nearest to the loudest moment, and how long they ring."""
    begin = int(min(starts, key=lambda at: abs(at - loudest), default=loudest) * RATE)
    later = [int(at * RATE) for at in starts if int(at * RATE) > begin + 0.08 * RATE]
    part = audio[begin:min([len(audio), begin + 2 * RATE, *later])].mean(axis=1)
    size = 8192
    if len(part) < 1024:
        return []
    part = np.pad(part, (0, max(0, 2 * size - len(part))))
    first = np.abs(np.fft.rfft(part[:size] * np.hanning(size)))
    around = np.array([np.median(first[max(0, i - 40):i + 41]) for i in range(len(first))])
    level = 20 * np.log10(first + 1e-9)
    peaks = [i for i in range(4, len(first) - 1) if first[i] >= first[i - 3:i + 4].max() and first[i] > 6 * around[i]]
    peaks = sorted(peaks, key=lambda i: -level[i])[:most]
    peaks = [i for i in peaks if level[i] > max((level[k] for k in peaks), default=0) - 45]
    out = []
    hop = size // 8
    frames = np.lib.stride_tricks.sliding_window_view(part, size)[::hop][:80] * np.hanning(size)
    spectrum = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9)
    for i in sorted(peaks):
        line = spectrum[:, i - 1:i + 2].max(axis=1)
        use = np.flatnonzero(line < line[0] - 30)
        end = int(use[0]) if len(use) else len(line)
        fall = -np.polyfit(np.arange(end) * hop / RATE, line[:end], 1)[0] if end > 2 else 0.0
        row = {"Hz": round(i * RATE / size), "dB": round(float(level[i] - max(level[k] for k in peaks)), 1)}
        out.append(row | ({"ring": round(float(60 / fall), 2)} if fall > 3 else {}))
    return out


# ----------------------------------------------------------------------------------------------------------- findings
def findings(design: dict[str, Any], sound: Sound) -> list[Finding]:
    """What is wrong with one take, the failing ones first."""
    audio, loop, seconds = sound.audio, sound.loop, len(sound.audio) / RATE
    if not np.any(np.abs(audio) > 1e-4):
        return [Finding("", None, tr("整个声音是静音"))]
    out = []
    loud = finish.loudness(audio, RATE, loop)
    if abs(loud - design["loudness"]) > OFF:
        out.append(Finding("", None, tr("响度只有 {loud} LUFS，目标是 {target}：峰值远高于平均。请降低「响度」（loudness），或让最响的图层衰减得慢一些、「接触时间」（strike）长一些、加「过载」（drive）",
                                        loud=f"{loud:.1f}", target=f"{design['loudness']:g}")))
    out += _marks(design, audio, loop) + _layers(sound)
    power = _octaves(audio, 4096, 4096).sum(axis=0)
    if power[OCTAVES < LOW].sum() > 0.9 * power.sum():
        out.append(Finding("", None, tr("九成以上的能量在 {hz} Hz 以下，手机和笔记本的扬声器几乎放不出来", hz=f"{LOW:g}"), fails=False))
    if not loop:
        begin = float(np.argmax(np.abs(audio).max(axis=1) > np.abs(audio).max() / 300)) / RATE
        if begin > 0.05:
            out.append(Finding("", begin, tr("前面有 {ms} 毫秒是静音，游戏里触发后会晚这么久才听到", ms=round(begin * 1000)), fails=False))
        stop = _cut(audio)
        if stop is not None:
            out.append(Finding("", stop, tr("声音在这里还很响就突然停了，像被切断。如果不是有意的，让「音量」（gain）在末尾落下来"), fails=False))
        if seconds > design["seconds"] + max(1.0, design["seconds"]):
            out.append(Finding("", design["seconds"], tr("写的是 {seconds} 秒，余音让它长到 {all} 秒", seconds=f"{design['seconds']:g}", all=f"{seconds:.1f}"), fails=False))
    return sorted(out, key=lambda one: not one.fails)


def _cut(audio: np.ndarray) -> float | None:
    """The second at which a level that was held breaks off within a few hundredths."""
    frame = RATE // 100
    level = 10 * np.log10((np.pad(audio, ((0, -len(audio) % frame), (0, 0))).reshape(-1, frame * 2) ** 2).mean(axis=1) + 1e-12)
    last, held = int(np.flatnonzero(level > level.max() - 15)[-1]), round(HELD * 100)
    if last < held or np.ptp(level[last - held:last]) > 6 or level[last + 3:].max(initial=-120.0) > level[last - 1] - 30:
        return None
    return (last + 1) / 100


def _marks(design, audio, loop):
    wanted = [mark for mark in design.get("marks") or [] if mark.get("onset")]
    if not wanted:
        return []
    # A soft beginning takes longer to be heard than a hard one.
    quick, slow = rises(audio, loop), rises(audio, loop, 0.05, 0.005)
    room = NEAR + ((design.get("vary") or {}).get("time") or 0) / 1000
    out = []
    for mark in wanted:
        heard = max(float(rise[max(0, int((mark["t"] - room) / step)):int((mark["t"] + room) / step) + 1].max(initial=0)) for rise, step in (quick, slow))
        if heard < RISE:
            out.append(Finding(mark["name"], mark["t"], tr("这里标了要听到开始，实际没有新的声音出现：检查这一刻的图层有没有开始，或者是不是被别的图层盖住")))
    return out


def _layers(sound: Sound) -> list[Finding]:
    out, energies = [], [layer.energy for layer in sound.layers]
    whole = np.sum(energies, axis=0)
    floor = whole.max() * 10 ** (FLOOR / 10)
    for layer, energy in zip(sound.layers, energies, strict=True):
        if energy.max() <= floor:
            out.append(Finding(layer.name, None, tr("这一层听不到：它几乎是静音。检查「音量」（gain）、「共鸣」（resonances）和「滤波」（filters）有没有把它全部滤掉")))
        elif len(energies) > 1:
            rest = np.maximum(whole - energy, 0)
            over = np.where(energy > floor, 10 * np.log10((energy + 1e-20) / (rest + floor * 0.1)), -99.0)
            best = np.unravel_index(int(np.argmax(over)), over.shape)
            if over[best] < HIDDEN:
                out.append(Finding(layer.name, best[0] * HOP / RATE, tr(
                    "这一层听不到：在最明显的地方（{hz} Hz 附近）也比其他图层低 {db} dB。提高「音量」（gain）、换到别的频段或时刻，或者删掉它", hz=round(float(BANDS[best[1]])), db=round(-float(over[best])))))
        if layer.cut:
            out.append(Finding(layer.name, 0.0, tr("循环接缝处录音没有接上。让「录音终点」（to）比需要的多 0.5 秒，或者用「接续重复」（repeat）")))
    return out


def alike(takes: list[Sound]) -> list[Finding]:
    """Says when takes of one sound hardly differ."""
    maps = []
    for take in takes:
        energy = np.sum([layer.energy for layer in take.layers], axis=0)
        maps.append(10 * np.log10(energy / max(float(energy.max()), 1e-20) + 1e-5))
    count = min((len(m) for m in maps), default=0)
    if len(maps) < 2 or not count:
        return []
    apart = []
    for i, a in enumerate(maps):
        for b in maps[i + 1:]:
            # Compare each pair through its longer tail. A shorter third take cannot erase a difference.
            end = max(len(a), len(b))
            left, right = (np.pad(x, ((0, end - len(x)), (0, 0)), constant_values=FLOOR) for x in (a, b))
            delta = np.abs(left - right)[np.maximum(left, right) > -40]
            if delta.size:
                apart.append(float(np.mean(delta)))
    if not apart:
        return []
    if min(apart) >= SAME:
        return []
    return [Finding("", None, tr("各条之间只差 {db} dB，听起来几乎一样。声音会反复播放时，放宽「每条变体的差异」（vary）或「每次的差异」（scatter）", db=f"{min(apart):.1f}"), fails=False)]


def levels_of(sound: Sound) -> dict[str, dict[str, float]]:
    """How loud every layer comes out and when it is loudest."""
    return {layer.name: {"start": round(layer.start, 5), "loudness": round(layer.loudness, 1), "loudestAt": round(int(np.argmax(layer.envelope)) * STEP, 2)} for layer in sound.layers}


def compare(current: dict, reference: dict) -> dict:
    """Differences after removing overall gain. No ranking or inferred correspondence between events."""
    def span(row):
        return row["energy90"][1] - row["energy90"][0]

    out = {"gainToMatchDb": round(reference["loudness"] - current["loudness"], 2),
           "octaveShapeDeltaDb": {band: round(level - reference["octaves"][band], 1)
                                  for band, level in current["octaves"].items()},
           "decayDeltaSec": {level: round(t - reference["falls"][level], 3)
                             for level, t in current["falls"].items() if level in reference["falls"]}}
    if current["onsets"] and reference["onsets"]:
        out["firstOnsetDeltaSec"] = round(current["onsets"][0] - reference["onsets"][0], 3)
    if current.get("energy90") and reference.get("energy90"):
        out["energySpanDeltaSec"] = round(span(current) - span(reference), 4)
    return out
