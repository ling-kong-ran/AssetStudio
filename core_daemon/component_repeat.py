"""Estimate the dominant angular repeat in a face-on circular component."""

from __future__ import annotations

import cv2
import numpy as np

# One or two bright sides of the light look like one or two repeats. A ring is read at SAMPLES places, and a repeat with
# fewer than 8 of them has no shape to be recognised by.
SAMPLES = 720
COUNTS = (3, SAMPLES // 8)


def radial_repeat(rgb: np.ndarray, mask: np.ndarray) -> dict[str, int | float] | None:
    """Return the repeats per revolution, within COUNTS, or None for weak or ambiguous evidence.

    Confidence is the power-weighted median fraction of angular contrast
    explained per ring by the fundamental and its harmonics.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    if len(outline) < 5:
        return None
    (cx, cy), (width, height), angle = cv2.fitEllipse(outline)
    if min(width, height) < 40 or min(width, height) < 0.8 * max(width, height):
        return None
    area_ratio = cv2.contourArea(outline) / (np.pi * width * height / 4)
    if not 0.92 <= area_ratio <= 1.05:
        return None

    # Leave the hub and rim out. Sample the RGB even at gaps in the mask:
    # through-holes can show the background, which is itself useful contrast.
    radii = np.linspace(0.16, 0.92, 96, dtype=np.float32)[:, None]
    theta = np.linspace(0, 2 * np.pi, SAMPLES, endpoint=False, dtype=np.float32)
    u = width / 2 * radii * np.cos(theta)
    v = height / 2 * radii * np.sin(theta)
    a = np.deg2rad(angle)
    x = cx + u * np.cos(a) - v * np.sin(a)
    y = cy + u * np.sin(a) + v * np.cos(a)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rings = cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)

    # Average neighbours radially to suppress noise, then pool power (not
    # phase) across rings so curved spokes are allowed to change angle.
    rings = cv2.blur(rings.astype(np.float32), (1, 5))
    power = 2 * np.abs(np.fft.rfft(rings, axis=1) / rings.shape[1]) ** 2
    # Reject weak contrast and rings dominated by one- or two-sided
    # lighting. Otherwise a faint harmonic of a highlight can look periodic.
    contrast = power[:, 3:].sum(axis=1)
    active = contrast > np.maximum(8**2, power[:, 1:3].sum(axis=1))
    if np.count_nonzero(active) < 4:
        return None
    spectrum = power[active].sum(axis=0)
    count = COUNTS[0] + int(np.argmax(spectrum[COUNTS[0]:COUNTS[1] + 1]))
    # A narrow slot has many strong harmonics. Require the fundamental
    # itself to stand out against frequencies unrelated to this repeat.
    unrelated = np.arange(3, len(spectrum)) % count != 0
    if spectrum[count] < 2 * spectrum[3:][unrelated].max():
        return None
    # A hub or rim with different detail can lower the whole-face average.
    # Require agreement over at least half of the contrast power, and
    # several distinct radii so that one sharp edge cannot decide the count.
    weights = contrast[active]
    fractions = power[active, count::count].sum(axis=1) / weights
    order = np.argsort(fractions)
    middle = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    confidence = float(fractions[order[middle]])
    if confidence < 0.55 or np.count_nonzero(fractions >= 0.55) < 4:
        return None
    return {"count": count, "confidence": round(min(1.0, confidence), 4)}
