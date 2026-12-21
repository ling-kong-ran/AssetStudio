"""Explicit per-view colour checks must remain local and advisory."""

import json

import numpy as np
import pytest

from core_daemon.component_landmarks import landmark_report, validate_landmarks


def _spec(**changes):
    return {
        "name": "edge markers",
        "color": "#20CE90",
        "views": {"front": [0, 0, 1, 0.45, 2]},
        **changes,
    }


def _view(scale=1):
    # The subject is off centre. A third matching colour is below the ROI.
    rgb = np.full((160, 220, 3), 190, np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[56:156, 20:180] = True
    rgb[mask] = [45, 50, 70]
    rgb[65:75, 42:54] = [32, 206, 144]
    rgb[65:75, 47:49] = 255  # White reflection across the first marker.
    rgb[68:76, 129:141] = [16, 120, 85]  # Similar hue in shadow.
    rgb[125:135, 50:65] = [32, 206, 144]
    rgb[69:71, 153:155] = [32, 206, 144]  # Speck.
    rgb[65:77, 75:86] = [32, 206, 144]
    mask[65:77, 75:86] = False  # Matching background through a hole.
    return tuple(a.repeat(scale, axis=0).repeat(scale, axis=1) for a in (rgb, mask))


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_subject_relative_count_merges_highlights_and_rejects_noise(scale):
    rgb, mask = _view(scale)
    rgb.flags.writeable = mask.flags.writeable = False
    report = landmark_report({"front": (rgb, mask), "top": _view()}, [_spec()])
    assert report["status"] == "consistent" and not report["issues"]
    [row] = report["measurements"]
    assert row["view"] == "front" and row["count"] == row["expected"] == 2
    assert row["matches"][0]["bboxPx"] == [n * scale for n in (42, 65, 12, 10)]
    assert row["matches"][0]["pixelCount"] == 100 * scale**2
    json.dumps(report, allow_nan=False)


def test_matching_lower_detail_does_not_satisfy_upper_region():
    rgb, mask = _view()
    rgb[:100] = [90, 90, 95]
    report = landmark_report(
        {"front": _view(), "iso": (rgb, mask), "right": (rgb, mask)},
        [
            _spec(
                views={
                    "front": [0, 0, 1, 0.45, 2],
                    "iso": [0, 0, 1, 0.45, 1],
                    "right": [0, 0, 1, 0.45, 1],
                },
            ),
            _spec(name="lower marker", views={"right": [0, 0.45, 1, 1, 1]}),
        ],
    )
    assert report["status"] == "advisory"
    assert [row["count"] for row in report["measurements"]] == [2, 0, 0, 1]
    assert {i["view"] for i in report["issues"]} == {"iso", "right"}
    assert all("edge markers" in i["message"] for i in report["issues"])


def test_excess_count_and_unmeasurable_views_are_advisory():
    spec = _spec(
        views={
            "front": [0, 0, 1, 1, 1],
            "right": [0, 0, 1, 1, 1],
            "top": [0, 0, 1, 1, 1],
            "iso": [0, 0, 0.001, 0.001, 1],
        }
    )
    rgb, mask = _view()
    views = {"front": _view(), "right": (rgb, np.zeros_like(mask)), "iso": _view()}
    report = landmark_report(views, [spec])
    assert [row["count"] for row in report["measurements"]] == [3, None, None, None]
    assert len(report["issues"]) == 4
    json.dumps(report, allow_nan=False)


def test_neutral_target_and_off_hue_distractor():
    rgb, mask = _view()
    rgb[85:94, 68:82] = [135, 123, 126]
    spec = _spec(color="#808080", views={"top": [0.2, 0, 0.8, 1, 1]})
    report = landmark_report({"top": (rgb, mask)}, [spec])
    assert report["status"] == "consistent"
    assert report["measurements"][0]["matches"][0]["bboxPx"] == [68, 85, 14, 9]


def test_clear_checks_and_upper_limit():
    assert not landmark_report({}, [])["measurements"]
    validate_landmarks([_spec(views={"iso": [0, 0, 1, 1, 32]})])


@pytest.mark.parametrize(
    "value",
    [
        None,
        _spec(),
        [False],
        [_spec(), _spec(name=" EDGE MARKERS ")],
        [_spec(name=" ")],
        [_spec(extra=True)],
        [_spec(color="#fff")],
        [_spec(color="#FF99Z0")],
        [_spec(color=[255, 16, 32])],
        [_spec(views={})],
        [_spec(views={"side": [0, 0, 1, 1, 1]})],
    ],
)
def test_reject_ambiguous_contract(value):
    with pytest.raises(ValueError):
        validate_landmarks(value)


@pytest.mark.parametrize(
    "region",
    [
        "all",
        [0, 0, 1, 1],
        [-0.1, 0, 1, 1, 1],
        [0, 0, 1, 1.1, 1],
        [0.4, 0, 0.4, 1, 1],
        [0, 0.6, 1, 0.3, 2],
        [False, 0, 1, 1, 1],
        [0, float("nan"), 1, 1, 1],
        [0, 0, 1, 1, 0],
        [0, 0, 1, 1, 33],
        [0, 0, 1, 1, True],
        [0, 0, 1, 1, 1.0],
    ],
)
def test_reject_invalid_bounds_or_count(region):
    with pytest.raises(ValueError):
        landmark_report({}, [_spec(views={"front": region})])
