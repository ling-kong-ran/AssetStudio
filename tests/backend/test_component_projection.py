"""Projection checks use the generated masks, independent of tile zoom."""

import json

import numpy as np
import pytest

from core_daemon.component_projection import analyze_projection, repair_edges


def test_repair_edges_tracks_new_and_persistent_cuts_in_tile_space():
    a = np.full((64, 96, 3), 50, np.uint8)
    mask = np.zeros(a.shape[:2], bool)
    mask[10:40, 12:32] = True
    b = a.copy()
    b[mask] = 245
    issues = list(repair_edges("top", a, b, mask))
    assert {tuple(i["segmentPx"]) for i in issues} == {
        (12, 10, 32, 10), (12, 40, 32, 40), (12, 10, 12, 40), (32, 10, 32, 40)
    }
    assert not any(i["persistent"] for i in issues)
    repeat = list(repair_edges("front", b, b, mask))
    assert len(repeat) == 4 and all(i["persistent"] for i in repeat)
    json.dumps(repeat, allow_nan=False)


def test_repair_edges_ignores_interior_details_and_low_contrast_background():
    a = np.zeros((80, 90, 3), np.uint8)
    b = a.copy()
    mask = np.zeros(a.shape[:2], bool)
    mask[:60, :50] = True
    b[mask] = 9
    b[10:20, 10:40] = 250
    b[58:60, 20:24] = 240
    assert list(repair_edges("right", a, b, mask)) == []


def _view(mask):
    mask = np.pad(mask, ((3, 7), (5, 2)))
    return np.zeros((*mask.shape, 3), np.uint8), mask


def _box(x=2, y=1, z=6, turn=None):
    planes = {"front": (x, y, 20), "right": (z, y, 12), "top": (z, x, 16)}
    views = {}
    for key, (w, h, zoom) in planes.items():
        mask = np.ones((h * zoom, w * zoom), bool)
        views[key] = _view(mask.T if key == turn else mask)
    return views


def test_independent_scale_and_offsets_ignore_iso():
    result = analyze_projection({**_box(), "iso": None}, [2, 1, 6])
    assert result["status"] == "consistent"
    assert result["crossViewErrorPct"] == 0
    assert result["issues"] == result["redrawViews"] == []
    assert result["views"]["top"]["expectedAspect"] == 3
    assert result["views"]["top"]["axes"] == ["-Z", "+X"]
    json.dumps(result, allow_nan=False)


def test_front_down_top_matches_width_over_depth_and_rejects_legacy_rotation():
    ok = analyze_projection(_box(turn="top"), [2, 1, 6], top_front="down")
    assert ok["status"] == "consistent" and ok["crossViewErrorPct"] == 0
    assert ok["views"]["top"]["axes"] == ["+X", "+Z"]
    assert ok["views"]["top"]["expectedAspect"] == ok["views"]["top"]["plannedAspect"] == 0.3333
    turned = analyze_projection(_box(), [2, 1, 6], top_front="down")
    assert turned["status"] == "mismatch" and turned["redrawViews"] == ["top"]
    assert "前端朝下" in turned["correction"] and "前端朝左" not in turned["correction"]


@pytest.mark.parametrize("key, size", [("front", None), ("right", [2, 1, 6]), ("top", [1, 1, 1])])
def test_clear_rotation_localized_without_altering_input(key, size):
    views = _box(turn=key)
    for rgb, mask in views.values():
        rgb.flags.writeable = mask.flags.writeable = False
    result = analyze_projection(views, size)
    assert result["status"] == "mismatch"
    assert result["redrawViews"] == [key]
    assert result["issues"][0]["code"] == "quarter_turn"
    assert "90°" in result["issues"][0]["message"]
    assert ("顶部朝上" if key == "front" else "前端朝左") in result["correction"]
    json.dumps(result, allow_nan=False)


def test_direction_cue_with_square_bounds_is_advisory_only():
    views = _box(1, 1, 1)
    shape = np.ones((60, 60), bool)
    shape[:24, :14] = shape[:24, -14:] = False
    views["right"] = _view(shape.T)
    views["top"] = _view(shape)
    result = analyze_projection(views)
    assert result["crossViewErrorPct"] == 0
    assert result["status"] == "advisory"
    assert result["redrawViews"] == ["top"]
    assert result["issues"][0]["code"] == "symmetry_axis"
    assert "前端朝左" in result["correction"]
    assert analyze_projection(views, top_front="down")["status"] == "consistent"
    down = analyze_projection({**views, "top": _view(shape.T)}, top_front="down")
    assert down["issues"][0]["code"] == "symmetry_axis" and "前端朝下" in down["correction"]
    for top in (shape.T, np.ones_like(shape)):
        views["top"] = _view(top)
        assert analyze_projection(views)["status"] == "consistent"


@pytest.mark.parametrize(
    "views, size, code",
    [
        pytest.param(_box(x=1, y=1, z=3, turn="top"), None, "aspect_conflict", id="either_of_two_views_could_be_turned"),
        pytest.param(_box(x=1, y=1, z=3, turn="top"), [1, 1, 1], "aspect_conflict", id="size_supports_neither_view"),
        pytest.param(_box(x=1, y=1, z=1), [1, 1, 3], "size_conflict", id="symmetric_views_against_the_planned_size"),
        pytest.param(_box(), [1, 1, 1], "size_conflict", id="views_agree_and_only_the_size_differs"),
    ],
)
def test_ambiguous_evidence_is_advisory_and_blames_no_view(views, size, code):
    result = analyze_projection(views, size)
    assert result["status"] == "advisory" and result["redrawViews"] == []
    assert result["issues"][0]["code"] == code


def test_planned_size_settles_which_of_two_views_is_turned():
    assert analyze_projection(_box(x=1, y=1, z=3, turn="top"), [1, 1, 3])["redrawViews"] == ["top"]


def test_oblique_top_can_preserve_aspect_but_break_pair_symmetry():
    views = _box(1, 1, 1)
    front = np.ones((80, 80), bool)
    front[:34, 10:70] = False
    top = np.ones((80, 80), bool)
    top[:48, :48] = False
    views.update(front=_view(front), top=_view(top))
    check = analyze_projection(views)
    assert check["status"] == "advisory"
    assert check["crossViewErrorPct"] == 0
    assert check["issues"][0]["code"] == "bilateral_conflict"
    assert check["redrawViews"] == ["top"]
    views["top"] = _view(front.T)
    assert analyze_projection(views)["status"] == "consistent"


def test_missing_and_tiny_masks():
    views = {"front": _view(np.zeros((12, 12), bool)), "top": _view(np.eye(3))}
    result = analyze_projection(views)
    assert result["status"] == "advisory"
    assert result["crossViewErrorPct"] is None
    assert len(result["issues"]) == 3
    json.dumps(result, allow_nan=False)


def _studio_view(fragment, *, include_in_mask=False):
    mask = np.zeros((120, 240), bool)
    mask[30:60, 30:210] = True
    rgb = np.full((*mask.shape, 3), 250, np.uint8)
    rgb[mask] = [145, 130, 170]
    rgb[fragment] = [80, 60, 90]
    if include_in_mask:
        mask[fragment] = True
    return rgb, mask


def test_contrast_recovers_filtered_fragments_without_affecting_geometry():
    views = _box()
    for key in ("iso", "right"):
        rgb, mask = _studio_view(np.s_[71:81, 12:21])
        rgb.flags.writeable = mask.flags.writeable = False
        views[key] = (rgb, mask)
    result = analyze_projection(views)
    assert result["status"] == "advisory" and result["crossViewErrorPct"] == 0
    assert not result["redrawViews"] and not result["correction"]
    assert {i["view"] for i in result["issues"]} == {"iso", "right"}
    for issue in result["issues"]:
        assert issue["code"] == "detached_fragment" and issue["status"] == "advisory"
        assert issue["position"] == "左下方" and issue["bboxPx"] == [12, 71, 9, 10]
        assert issue["distancePx"] > 10
        assert issue["areaRatio"] == pytest.approx(90 / 5400, abs=1e-5)
    json.dumps(result, allow_nan=False)

    # A fragment does not widen the retry a turned view already needs.
    turned = _box(turn="top")
    correction = analyze_projection(turned)["correction"]
    result = analyze_projection({**turned, "iso": _studio_view(np.s_[71:81, 12:21], include_in_mask=True)})
    assert result["status"] == "mismatch" and result["redrawViews"] == ["top"]
    assert result["correction"] == correction
    assert result["issues"][-1]["code"] == "detached_fragment"


def test_specks_nearby_detail_peer_pieces_and_busy_backgrounds_are_not_fragments():
    fragments = {"noise": np.s_[90:93, 8:11], "one pixel apart": np.s_[46:56, 19:29], "peers": np.s_[76:106, 30:210]}
    views = {name: _studio_view(fragment, include_in_mask=True) for name, fragment in fragments.items()}
    rgb, mask = _studio_view(np.s_[71:81, 12:21])
    rgb[0, ::2] = 0
    views["busy background"] = rgb, mask
    for name, view in views.items():
        assert analyze_projection({**_box(), "iso": view})["status"] == "consistent", name

    # A single speck must not turn a view's bounds into a quarter turn.
    speck = np.zeros((288, 96), bool)
    speck[:32] = True
    speck[-1, 9] = True
    result = analyze_projection({**_box(), "top": _view(speck)})
    assert result["status"] == "advisory" and not result["redrawViews"]
    assert result["views"]["top"]["trimmedAspect"] == 3
