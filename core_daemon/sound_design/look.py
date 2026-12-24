"""A sound as one picture: its wave and level, its spectrum over time, and below them when each layer sounds. A recording is
drawn the same way, so the two can be held side by side."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .files import RATE
from .render import STEP

WIDE, WAVE, SPECTRUM, ROW, EDGE, AXIS = 1240, 130, 420, 24, 58, 22
LOW, HIGH = 30.0, 20000.0  # Hz, bottom and top of the spectrum
DEPTH = 75.0  # dB from white to black
PANES = ((4096, 300.0), (1024, 3000.0), (256, HIGH))  # window in samples up to a frequency: low tones need long ones, clicks short ones
BACK, GRID, INK, FAINT, MARK, START = (16, 17, 22), (58, 62, 74), (232, 234, 240), (150, 156, 170), (255, 214, 64), (90, 220, 255)
HEAT = np.array([(0, 0, 0), (32, 16, 72), (102, 26, 120), (190, 50, 95), (243, 112, 60), (253, 192, 80), (255, 255, 225)], float)
LAYER = ((112, 184, 255), (255, 158, 100), (150, 220, 130), (226, 140, 255), (255, 214, 90), (120, 230, 220))


def picture(audio: np.ndarray, *, layers=(), marks=(), onsets=(), loop: bool = False) -> bytes:
    """`layers`: render.Layer, `marks`: of the design, `onsets`: seconds."""
    seconds = len(audio) / RATE
    high = WAVE + SPECTRUM + AXIS + (len(layers) * ROW + 8 if layers else 0)
    canvas = Image.new("RGB", (EDGE + WIDE + 12, high), BACK)
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=13)

    def x(at: float) -> float:
        return EDGE + at / seconds * WIDE

    heat = _heat(audio, loop)
    canvas.paste(Image.fromarray(heat), (EDGE, WAVE))
    _wave(draw, audio, font)
    for freq in (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
        y = WAVE + SPECTRUM * (1 - np.log(freq / LOW) / np.log(HIGH / LOW))
        draw.line([(EDGE - 5, y), (EDGE, y)], fill=FAINT)
        for left in range(EDGE, EDGE + WIDE, 12):
            draw.point((left, y), fill=FAINT)
        draw.text((EDGE - 8, y), f"{freq // 1000}k" if freq >= 1000 else str(freq), fill=FAINT, font=font, anchor="rm" if y > WAVE + 6 else "rt")
    step = next((s for s in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5) if seconds / s <= 16), 10)
    for i in range(int(seconds / step) + 1):
        draw.line([(x(i * step), WAVE + SPECTRUM), (x(i * step), WAVE + SPECTRUM + 4)], fill=FAINT)
        draw.text((x(i * step), WAVE + SPECTRUM + 6), f"{i * step:g} s", fill=FAINT, font=font, anchor="mt" if i else "lt")
    for at in onsets:
        draw.polygon([(x(at) - 4, WAVE - 8), (x(at) + 4, WAVE - 8), (x(at), WAVE)], fill=START)
    for i, mark in enumerate(marks, 1):
        at = x(min(mark["t"], seconds))
        for y in range(0, WAVE + SPECTRUM, 9):
            draw.line([(at, y), (at, y + 4)], fill=MARK)
        words = _writable(mark["name"], i)
        room = draw.textlength(words, font=font) + 6
        draw.text((at + 4 if at + room < EDGE + WIDE else at - room, 3 + 15 * ((i - 1) % 3)), words, fill=MARK, font=font)
    top = WAVE + SPECTRUM + AXIS + 4
    for i, layer in enumerate(layers):
        y, colour = top + i * ROW, LAYER[i % len(LAYER)]
        columns = np.minimum((np.arange(WIDE) / WIDE * seconds / STEP).astype(int), len(layer.envelope) - 1)
        tall = np.clip(1 + layer.envelope[columns] / 60, 0, 1) * (ROW - 4)
        for column, height in enumerate(tall):
            if height > 0.5:
                draw.line([(EDGE + column, y + ROW - 2), (EDGE + column, y + ROW - 2 - height)], fill=colour)
        draw.line([(EDGE, y + ROW - 1), (EDGE + WIDE, y + ROW - 1)], fill=GRID)
        begin = x(layer.start % seconds)
        words = _writable(layer.name, i + 1)
        at = min(begin + 4, EDGE + WIDE - draw.textlength(words, font=font) - 4)
        draw.text((at, y + 3), words, fill=INK, font=font, stroke_width=2, stroke_fill=BACK)
        draw.text((EDGE - 8, y + ROW / 2), str(i + 1), fill=colour, font=font, anchor="rm")
    data = io.BytesIO()
    canvas.save(data, "PNG")
    return data.getvalue()


def _writable(words: str, number: int) -> str:
    """The font that comes along knows Latin letters only; other names are told by their number."""
    return words if all(ord(letter) < 0x250 for letter in words) else str(number)


def _wave(draw, audio, font):
    middle, half = WAVE / 2, WAVE / 2 - 10
    edges = np.linspace(0, len(audio), WIDE + 1).astype(int)
    mono = audio.mean(axis=1)
    for column, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        part = mono[a:max(b, a + 1)]
        draw.line([(EDGE + column, middle - half * float(part.max())), (EDGE + column, middle - half * float(part.min()))], fill=(96, 120, 170))
    # Level: 0 dB at the top of the pane, -60 at its bottom, against the loudest moment.
    window = max(int(0.01 * RATE), len(audio) // WIDE)
    power = np.convolve(np.mean(audio ** 2, axis=1), np.ones(window) / window, mode="same")[np.minimum(edges[:-1], len(audio) - 1)]
    level = 10 * np.log10(np.maximum(power, 0) / max(float(power.max()), 1e-20) + 1e-9)
    line = [(EDGE + column, 10 + (WAVE - 20) * min(1.0, -value / 60)) for column, value in enumerate(level)]
    draw.line(line, fill=INK, width=1)
    for value in (0, -20, -40, -60):
        draw.text((EDGE - 8, 10 + (WAVE - 20) * -value / 60), f"{value} dB", fill=FAINT, font=font, anchor="rm")


def _heat(audio: np.ndarray, loop: bool) -> np.ndarray:
    """Energy per octave, so that a full rush is even from bottom to top."""
    freqs = LOW * (HIGH / LOW) ** (1 - (np.arange(SPECTRUM) + 0.5) / SPECTRUM)
    out, below, mono = np.zeros((SPECTRUM, WIDE)), 0.0, audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    shorter = 1 if len(audio) > 0.25 * RATE else 2
    for size, upto in PANES:
        window = np.hanning(size // shorter + 2)[1:-1]
        size //= shorter
        hop = min(len(audio) / WIDE, size / 2)
        count = max(1, int(len(audio) / hop))
        padded = np.pad(mono, (size // 2, size), mode="wrap" if loop else "constant")
        at = (np.arange(count) * hop).astype(int)
        rows = np.flatnonzero((freqs > below) & (freqs <= upto))
        spectrum = np.zeros((count, size // 2 + 1))
        for i in range(0, count, 4000):
            frames = padded[at[i:i + 4000, None] + np.arange(size)]
            spectrum[i:i + 4000] = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
        spectrum /= np.sum(window ** 2) * RATE
        place = freqs[rows] * size / RATE
        low = np.minimum(place.astype(int), size // 2 - 1)
        part = place - low
        energy = (spectrum[:, low] * (1 - part) + spectrum[:, low + 1] * part) * freqs[rows]
        column = np.minimum((np.arange(count) * WIDE / count).astype(int), WIDE - 1)
        pooled = np.zeros((WIDE, len(rows)))
        np.maximum.at(pooled, column, energy)
        out[rows] = pooled.T
        below = upto
    level = 10 * np.log10(out + 1e-20)
    shade = np.clip(1 + (level - level.max()) / DEPTH, 0, 1) * (len(HEAT) - 1)
    i = np.minimum(shade.astype(int), len(HEAT) - 2)
    part = (shade - i)[..., None]
    return (HEAT[i] * (1 - part) + HEAT[i + 1] * part).astype(np.uint8)


