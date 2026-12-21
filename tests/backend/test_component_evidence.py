"""Synthetic projection comparisons. Similarity can prompt review but cannot decide semantics."""

import json

import numpy as np
import pytest

from core_daemon.component_evidence import isolation, placement_warnings


def _panel():
    # Asymmetric outline with two broad colour blocks and a small aperture.
    mask = np.zeros((112, 176), bool)
    mask[22:94, 20:148] = True
    mask[22:44, 20:58] = False
    mask[49:61, 114:128] = False
    rgb = np.full((*mask.shape, 3), (160, 126, 113), np.uint8)
    rgb[:, :64] = (77, 104, 162)
    return rgb, mask


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_detects_rotated_and_rescaled_repeated_projections(turns):
    rgb, mask = _panel()
    other = tuple(np.rot90(a.repeat(2, axis=0).repeat(2, axis=1), -turns) for a in (rgb, mask))
    evidence = isolation({"top": (rgb, mask)}, {"top": (rgb, mask), "front": other})
    assert evidence["wholeViewMatches"] == ["top"]
    (pair,) = evidence["similarViewPairs"]
    assert pair["views"] == ["top", "front"]
    assert pair["rotateSecondCCW"] == turns * 90
    assert pair["silhouetteIoU"] == pair["normalizedShapeIoU"] == 1
    assert pair["coarseRgbError"] == 0
    warnings = placement_warnings({"check": {"isolation": evidence}})
    assert warnings[0].startswith("与整机原图高度")
    assert warnings[1].startswith("组件视角疑似重复")
    assert ("°" in warnings[1]) == bool(turns)
    json.dumps(evidence, allow_nan=False)


def test_detects_redraw_with_distorted_proportions_and_changed_fine_detail():
    rgb, mask = _panel()
    # Preserve the projection but add high-frequency detail, alter proportions
    # and remove the hole. Pixel-for-pixel matching is not sufficient here.
    y, x = np.indices(mask.shape)
    textured = (rgb + np.where((x + y) % 2, 32, -32)[:, :, None]).astype(np.uint8)
    changed = mask.copy()
    changed[49:61, 114:128] = True
    rows = np.arange(0, len(rgb), 1.28).astype(int)
    evidence = isolation({}, {"iso": (rgb, mask), "front": (textured[rows], changed[rows])})
    (pair,) = evidence["similarViewPairs"]
    assert pair["coarseRgbError"] < 20 < pair["meanRgbError"]
    assert pair["silhouetteIoU"] < pair["normalizedShapeIoU"]
    assert pair["rotateSecondCCW"] == 0


def test_different_internal_colors_and_empty_foreground_are_not_duplicates():
    rgb, mask = _panel()
    blank = np.zeros_like(mask)
    evidence = isolation(
        {},
        {
            "top": (rgb, mask),
            "front": (rgb + 38, mask),
            "iso": (rgb, blank),
            "right": (rgb, blank),
        },
    )
    assert not evidence["similarViewPairs"]
    assert placement_warnings({"check": {"isolation": evidence}}) == []
    # Legacy persisted evidence has no pair information.
    assert placement_warnings({"check": {"isolation": {"wholeViewMatches": []}}}) == []


def test_distributed_landmarks_find_relit_object_but_ignore_one_shared_patch():
    import cv2

    rng = np.random.default_rng(991)
    texture = rng.integers(35, 180, size=(144, 144), dtype=np.uint8)
    rgb = np.repeat(cv2.resize(texture, (320, 320))[:, :, None], 3, axis=2)
    mask = np.ones(rgb.shape[:2], bool)
    relit = rgb + 45
    other = np.full_like(relit, 200)
    other[120:200, 120:200] = relit[120:200, 120:200]
    result = isolation(
        {"iso": (rgb, mask), "top": (rgb, mask)},
        {"iso": (relit, mask), "top": (other, mask)},
    )
    assert result["wholeViewMatches"] == ["iso"]
    match = result["comparison"]["iso"]
    assert match["meanRgbError"] > 25 and match["sharedLandmarks"] > 18
    json.dumps(result, allow_nan=False)
