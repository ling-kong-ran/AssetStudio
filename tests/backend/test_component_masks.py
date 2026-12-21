"""Single-view selections use the coordinates of the complete source tile."""

import json

import numpy as np
import pytest

from core_daemon.component_masks import extract_mask


@pytest.fixture
def view():
    rgb = np.full((10, 20, 3), [30, 90, 110], dtype=np.uint8)
    fg = np.ones(rgb.shape[:2], dtype=bool)
    fg[0] = False
    return rgb, fg


def test_polygon_preserves_concavity_holes_and_foreground(view):
    rgb, fg = view
    region = {
        "polygon": [[0, 0], [1, 0], [1, 0.4], [0.5, 0.4], [0.5, 1], [0, 1]],
        "holes": [[[0.2, 0.2], [0.25, 0.2], [0.25, 0.8], [0.2, 0.8]]],
    }
    mask, info = extract_mask(rgb, fg, region)
    expected = fg.copy()
    expected[4:, 10:] = False
    expected[2:8, 4] = False
    assert mask.dtype == bool and np.array_equal(mask, expected)
    assert info["bboxPx"] == [0, 1, 20, 10]
    assert info["pixels"] == expected.sum() and info["holes"] == 1
    assert np.array_equal(fg[1:], np.ones((9, 20), dtype=bool))
    json.dumps(info, allow_nan=False)


def test_box_and_fractional_polygon_agree_at_pixel_centers(view):
    poly = [[0.22, 0.17], [0.37, 0.17], [0.37, 0.9], [0.22, 0.9]]
    box, info = extract_mask(*view, {"box": [0.22, 0.17, 0.37, 0.9]})
    assert info["bboxPx"] == [4, 2, 7, 9] and info["pixels"] == 21
    assert np.array_equal(box, extract_mask(*view, {"polygon": poly[::-1]})[0])


def test_seeded_box_stops_at_contrasting_boundary_and_foreground_gap(view):
    rgb, fg = view
    rgb[:, 11] = 230
    fg[:, 4] = False
    mask, info = extract_mask(rgb, fg, {"box": [0.1, 0, 0.95, 0.8], "include": [[0.4, 0.5]]})
    assert info["method"] == "seeded" and info["bboxPx"] == [5, 1, 11, 8]
    assert mask.sum() == 42


@pytest.mark.parametrize("shade", [30, 45])
def test_negative_click_separates_touching_similar_colors(view, shade):
    rgb, fg = view
    rgb[:, 10:, 0] = shade
    mask, info = extract_mask(rgb, fg, {
        "box": [0.1, 0.2, 0.9, 1], "include": [[0.25, 0.5]], "exclude": [[0.7, 0.5]],
    })
    assert info["bboxPx"] == [2, 2, 10, 10]
    assert mask.sum() == 64


def test_union_of_disjoint_and_overlapping_selections(view):
    boxes = [{"box": [0, 0, 0.3, 1]}, {"box": [0.2, 0, 0.4, 1]},
             {"box": [0.9, 0, 1, 1], "include": [[1, 1]]}]
    mask, info = extract_mask(*view, {"unions": boxes})
    assert info["method"] == "union" and len(info["regions"]) == 3
    assert info["pixels"] == 90 and not mask[:, 8:18].any()
    assert np.array_equal(mask, extract_mask(*view, {**boxes[0], "unions": boxes[1:]})[0])
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("region", [
    None, {}, {"unions": []}, {"unions": [None]}, {"polygon": [[0, 0], [1, 1]]},
    {"polygon": [[0, 0], [0.5, 0.5], [1, 1]]}, {"box": [0, 0, 1, 0.1]},
    {"box": [0, 0, np.nan, 1]}, {"box": [False, 0, 1, 1]}, {"box": [-1, 0, 1, 1]},
    {"box": [1, 0, 0, 1]}, {"box": [0, 0, 1, 1], "holes": []},
    {"box": [0, 0, 1, 1], "include": [[0.4, 0.03]]},
    {"box": [0, 0, 0.4, 1], "include": [[0.6, 0.5]]},
    {"box": [0, 0, 1, 1], "include": [[0.4, 0.5]], "exclude": [[0.41, 0.5]]},
    {"box": [0, 0, 1, 1], "exclude": [[0.4, 0.3]]},
])
def test_reject_invalid_or_empty_selection(view, region):
    with pytest.raises(ValueError):
        extract_mask(*view, region)


def test_mismatched_images(view):
    rgb, fg = view
    with pytest.raises(ValueError):
        extract_mask(rgb, fg.T, {"box": [0, 0, 1, 1]})
