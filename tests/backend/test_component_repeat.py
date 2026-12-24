"""Synthetic orthographic faces with and without repeated detail."""

import numpy as np
import pytest

from core_daemon.component_repeat import radial_repeat


def _face(count=0, *, spokes=False, noise=0):
    y, x = np.indices((260, 316))
    x, y = x - 171, y - 124
    radius = np.hypot(x, y)
    mask = radius <= 110
    gray = np.where(mask, 180.0, 245.0)
    if spokes:
        angle = np.arctan2(y, x) + 0.004 * radius
        gray[(radius > 30) & (radius < 90) & (np.cos(count * angle) > 0.5)] = 45
    else:
        for angle in np.linspace(0, 2 * np.pi, count, endpoint=False) + 0.37:
            gray[np.hypot(x - 71 * np.cos(angle), y - 71 * np.sin(angle)) < 6] = 20
    gray += np.random.default_rng(7).normal(0, noise, gray.shape)
    return np.repeat(gray.clip(0, 255).astype(np.uint8)[:, :, None], 3, axis=2), mask


@pytest.mark.parametrize("count, spokes", [(3, True), (8, False), (17, True), (24, False)])
def test_repeats_with_noise(count, spokes):
    result = radial_repeat(*_face(count, spokes=spokes, noise=13))
    assert result is not None
    assert result["count"] == count
    assert 0.55 <= result["confidence"] <= 1


def test_through_holes_survive_foreground_mask():
    rgb, mask = _face(7)
    mask &= rgb[:, :, 0] > 40
    rgb[~mask] = 245
    assert radial_repeat(rgb, mask)["count"] == 7


def test_repeated_band_with_unrelated_hub_and_rim_texture():
    rgb, mask = _face()
    y, x = np.indices(mask.shape)
    radius = np.hypot(x - 171, y - 124)
    angle = np.arctan2(y - 124, x - 171)
    band = 60 * np.cos(11 * angle) + 30 * np.cos(12 * angle)
    texture = 40 * np.sin(5 * angle) + 35 * np.cos(7 * angle)
    gray = 128 + np.where((radius > 42) & (radius < 82), band, texture)
    rgb[mask] = gray[mask, None]
    assert radial_repeat(rgb, mask)["count"] == 11


def test_abstain_without_clear_repeat():
    faces = {f"{count} marks, noise {noise}": _face(count, noise=noise) for count, noise in ((0, 0), (0, 48), (1, 0), (2, 0))}
    rgb, mask = _face(9)
    faces["empty mask"] = rgb, np.zeros_like(mask)
    faces["not circular"] = rgb, np.ones_like(mask)
    # A broad highlight with a weaker harmonic.
    rgb, mask = _face()
    y, x = np.indices(mask.shape)
    angle = np.arctan2(y - 124, x - 171)
    rgb[mask] = (128 + 85 * np.cos(angle) + 24 * np.cos(3 * angle))[mask, None]
    faces["highlight"] = rgb, mask
    for name, face in faces.items():
        assert radial_repeat(*face) is None, name
