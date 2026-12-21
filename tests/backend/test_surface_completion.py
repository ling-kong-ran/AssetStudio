"""Synthetic projections. No external source images or model files."""

import json

import numpy as np
import pytest

from core_daemon.surface_completion import _fill, complete_shell


def _pair():
    return {
        "shape": "rounded",
        "confidence": 0.92,
        "members": [
            {
                "bbox01": {"x": [0.10, 0.30], "y": [0.25, 0.75], "z": [0.3, 0.7]},
                "outline01": [[0.1, 0.35], [0.3, 0.35], [0.3, 0.65], [0.1, 0.65]],
            }
        ],
        "sideOutline01": [[0.35, 0.3], [0.65, 0.3], [0.65, 0.7], [0.35, 0.7]],
    }


@pytest.mark.parametrize("scale", [1, 2])
def test_registered_pair_removed_from_shell_preserving_other_paint(scale):
    h, w = 100 * scale, 200 * scale
    row, col = np.indices((h, w)) + 0.5
    x, y = col / w, row / h
    bg = np.full((h, w, 3), 120, np.uint8)
    side = bg.copy()
    side[(abs(x - 0.5) < 0.15) & (abs(y - 0.5) < 0.2)] = [225, 56, 16]
    # A point inside the rectangular bounds but outside the rounded envelope.
    label = (x < 0.28) & (x > 0.25) & (y > 0.30) & (y < 0.33)
    side[label] = [13, 245, 154]
    front = bg.copy()
    # Same luma as the background. The front camera is also displaced.
    disks = ((np.minimum(x, 1 - x) - 0.20) / 0.1) ** 2 + ((y - 0.59) / 0.2) ** 2 < 1
    front[disks] = [40, 120, 200]
    front[:, int(w * 0.46) : int(w * 0.54)] = [37, 18, 226]
    fg = np.ones((h, w), bool)
    orig_side, orig_front = side.copy(), front.copy()
    s, f, stats = complete_shell(side, fg, front, fg, [_pair()])
    json.dumps(stats, allow_nan=False)
    assert stats["right"]["completedPixels"] and stats["front"]["completedPixels"]
    np.testing.assert_array_equal(side, orig_side)
    np.testing.assert_array_equal(front, orig_front)
    np.testing.assert_array_equal(s[label], side[label])
    np.testing.assert_array_equal(f[:, w // 2], front[:, w // 2])
    np.testing.assert_allclose(s[h // 2, w // 2], 120, atol=1)
    np.testing.assert_allclose(f[disks], 120, atol=2)


@pytest.mark.parametrize("transpose", [False, True])
def test_recover_axis_aligned_paint_gradient_without_one_sided_streaks(transpose):
    row = np.arange(100, dtype=float)[:, None, None]
    rgb = np.broadcast_to(50 + row, (100, 160, 3)).astype(np.uint8)
    hole = np.zeros((100, 160), bool)
    hole[20:80, 45:115] = True
    rgb[50, 44] = [248, 16, 4]
    rgb[hole] = [17, 33, 210]
    if transpose:
        rgb, hole = rgb.transpose(1, 0, 2), hole.T
    cleaned, _ = _fill(rgb, np.ones_like(hole), hole)
    np.testing.assert_array_equal(cleaned[~hole], rgb[~hole])
    if transpose:
        cleaned = cleaned.transpose(1, 0, 2)
    np.testing.assert_allclose(cleaned[40, 56:108], 90, atol=2)
    assert np.ptp(cleaned[50, 78:82]) < 6


def test_background_does_not_tint_one_sided_completion():
    rgb = np.zeros((100, 200, 3), np.uint8)
    fg = np.indices(rgb.shape[:2])[0] >= 30
    rgb[fg] = [96, 140, 175]
    hole = np.zeros_like(fg)
    hole[:70, :80] = True
    rgb[hole & fg] = 255
    source = rgb.copy()
    source[fg] = [96, 140, 175]
    output, _ = _fill(rgb, fg, hole)
    np.testing.assert_array_equal(output, source)
    np.testing.assert_array_equal(_fill(rgb, fg, fg)[0], rgb)


def test_matching_fine_bands_take_precedence_over_blank_background():
    rgb = np.full((100, 140, 3), 74, np.uint8)
    rgb[47:50] = [216, 186, 39]
    hole = np.zeros(rgb.shape[:2], bool)
    hole[30:70, 34:106] = True
    rgb[hole] = [10, 199, 40]
    output, _ = _fill(rgb, np.ones_like(hole), hole)
    np.testing.assert_allclose(output[48, 69], [216, 186, 39], atol=10)
    np.testing.assert_array_equal(output[46, 69], [74, 74, 74])


def test_background_gap_blocks_continuation_from_disconnected_islands():
    rgb = np.full((100, 140, 3), 117, np.uint8)
    rgb[:, :20] = rgb[:, 120:] = [244, 31, 51]
    fg = np.ones(rgb.shape[:2], bool)
    fg[:, 20:40] = fg[:, 100:120] = False
    hole = np.zeros_like(fg)
    hole[40:60, 40:100] = True
    rgb[hole] = 255
    output, _ = _fill(rgb, fg, hole)
    np.testing.assert_array_equal(output[hole], 117)


def test_no_angular_support_or_weak_candidate_leaves_observations_untouched():
    image = np.full((100, 200, 3), 90, np.uint8)
    image[:, 95:105] = 220
    fg = np.ones(image.shape[:2], bool)
    pair = _pair()
    pair["confidence"] = 0.25
    s, f, stats = complete_shell(image, fg, image, fg, [pair])
    assert not stats["front"]["completedPixels"] and not stats["right"]["completedPixels"]
    np.testing.assert_array_equal(s, image)
    np.testing.assert_array_equal(f, image)
    pair["confidence"] = 0.90
    _, _, stats = complete_shell(image, fg, image, fg, [pair])
    assert stats["front"]["completedPixels"] == 0


def test_tapered_side_extrapolates_observed_shift_without_erasing_far_end():
    pair = _pair()
    pair["shape"] = "tapered"
    pair["members"][0]["pivot01"] = [0.3, 0.5, 0.65]
    pair["members"][0]["outline01"] = [[0.1, 0.45], [0.3, 0.45], [0.3, 0.7]]
    pair["sideOutline01"] = [[0.3, 0.68], [0.52, 0.64], [0.56, 0.3]]
    side = np.full((100, 200, 3), 90, np.uint8)
    side[39:49, 58:67] = [25, 65, 208]
    side[43, 154] = [217, 8, 61]
    fg = np.ones(side.shape[:2], bool)
    clean, _, stats = complete_shell(side, fg, side, fg, [pair])
    assert stats["right"]["completedPixels"] > 0
    np.testing.assert_allclose(clean[44, 62], 90, atol=1)
    np.testing.assert_array_equal(clean[43, 154], side[43, 154])
