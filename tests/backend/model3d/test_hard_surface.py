"""Synthetic local edge evidence, cross-sections and shading continuity."""

import numpy as np
import pytest

from core_daemon.hard_surface import Ledge, find_ledge, weighted_normals


def _profile(
    *,
    boundaries=(0.20, 0.40, 0.52, 0.58),
    paints=(154, 55, 196, 136, 65),
    shoulder=0.05,
    slope=0.0,
    ridges=(),
    stripe=3,
    continued=None,
    height=200,
    width=400,
):
    """Draw a tilted multi-level test piece in its own local height frame."""
    ys = np.linspace(0, 1, 57)
    ceiling = 0.85 - slope * (ys - 0.5)
    thickness = np.full_like(ys, 0.70)
    extra = np.where((0.10 <= ys) & (ys <= 0.90), shoulder, 0.0)
    y = (np.arange(width) + 0.5) / width
    top = 1 - np.interp(y, ys, ceiling)
    fraction = ((np.arange(height)[:, None] + 0.5) / height - top) / np.interp(y, ys, thickness)
    tone = np.asarray(paints)[np.digitize(fraction, boundaries)]
    for center in ridges:
        dx = np.arange(width) - round(center * width)
        highlight = (dx >= 0) & (dx < stripe)
        vertical = highlight & (fraction >= boundaries[0])
        tone[vertical & (fraction < (boundaries[1] if continued is None else boundaries[-1]))] = (
            175 if continued is None else continued
        )
    side = np.repeat(tone[:, :, None], 3, axis=2).astype(np.uint8)
    return side, ys, ceiling, thickness, extra


@pytest.mark.parametrize(
    "profile",
    [
        pytest.param({"paints": (130, 130, 130, 130, 130)}, id="flat"),
        pytest.param({"paints": (122, 117, 125, 119, 114)}, id="low_contrast"),
        pytest.param({"paints": (140, 40, 198, 98, 98)}, id="stripe_without_a_return"),
        pytest.param({"paints": (60, 197, 55, 112, 185)}, id="reversed_signs"),
        pytest.param({"shoulder": 0.0, "ridges": (0.2, 0.4, 0.6)}, id="bands_without_depth"),
        pytest.param({"shoulder": 0.004, "ridges": (0.2, 0.4, 0.6)}, id="bands_with_too_little_depth"),
    ],
)
def test_incomplete_or_inverted_evidence_is_no_ledge(profile):
    assert find_ledge(*_profile(**profile), []) is None


def test_ignore_a_fully_occluded_span_even_when_the_paint_matches():
    profile = _profile(ridges=(0.25, 0.40))
    occluder = {"shape": "rounded", "members": [{"bbox01": {"y": [0.05, 0.95]}}]}
    assert find_ledge(*profile, []) is not None
    assert find_ledge(*profile, [occluder]) is None


def test_lone_exposed_ridge_is_insufficient_when_the_others_are_occluded():
    profile = _profile(ridges=(0.23, 0.36, 0.65))
    occluder = {"shape": "rounded", "members": [{"bbox01": {"y": [0.10, 0.45]}}]}
    assert len(find_ledge(*profile, []).ridges) == 3
    visible = find_ledge(*profile, [occluder])
    assert visible is not None and not visible.ridges


def test_the_same_signal_relocates_the_support_when_translated():
    first, second = 0.32, 0.48
    before = find_ledge(*_profile(ridges=(first, 0.72)), [])
    after = find_ledge(*_profile(ridges=(second, 0.72)), [])
    assert before is not None and after is not None
    depth, baseline = before.levels()
    np.testing.assert_array_equal(after.levels()[0], depth)

    def relief(item, y):
        return np.max(item.section(y + 1.5 / 400, depth, baseline) - baseline)

    assert relief(before, first) > 0.5 and relief(before, second) == 0
    assert relief(after, second) > 0.5 and relief(after, first) == 0


@pytest.mark.parametrize(
    "depths,slope",
    [
        ((0.14, 0.30, 0.44, 0.50), -0.18),
        ((0.26, 0.49, 0.61, 0.69), 0.20),
    ],
)
def test_profile_depths_follow_measured_local_boundaries(depths, slope):
    ledge = find_ledge(*_profile(boundaries=depths, slope=slope), [])
    assert isinstance(ledge, Ledge)
    measured = ledge.start, ledge.rise, ledge.crest, ledge.foot
    np.testing.assert_allclose(measured, depths, atol=0.012)
    levels, amount = ledge.levels()
    assert np.all(np.diff(levels) > 0)
    assert levels[0] > 0 and levels[-1] == 1
    assert np.all((amount >= 0) & (amount <= 1))
    assert levels[amount.argmax()] == pytest.approx(depths[2], abs=0.025)
    np.testing.assert_array_equal(amount[levels > ledge.foot], 0)
    assert not ledge.ridges


@pytest.mark.parametrize(
    "marks",
    [
        pytest.param({"ridges": (0.32,), "stripe": 2}, id="one_thin_highlight"),
        pytest.param({"ridges": (0.32,), "stripe": 5}, id="one_wide_highlight"),
        pytest.param({"ridges": (0.26, 0.44, 0.62), "continued": 124}, id="dark_marks_across_both_facets"),
        pytest.param({"ridges": (0.26, 0.44, 0.62), "continued": 250}, id="bright_marks_across_both_facets"),
    ],
)
def test_marks_on_the_paint_are_not_supports(marks):
    ledge = find_ledge(*_profile(**marks), [])
    assert ledge is not None and not ledge.ridges


@pytest.mark.parametrize(
    "centers,stripe",
    [
        ((0.24, 0.43), 2),
        ((0.32, 0.58, 0.70), 5),
    ],
)
def test_independent_peaks_anchor_local_beveled_supports_only_above_the_break(centers, stripe):
    side, ys, *rest = _profile(ridges=centers, stripe=stripe)
    ledge = find_ledge(side, ys, *rest, [])
    assert ledge is not None
    width = side.shape[1]
    expected = [(y + stripe * 0.5 / width, stripe / width) for y in centers]
    np.testing.assert_allclose(ledge.ridges, expected, atol=0.55 / width)
    stations = ledge.stations(ys)
    assert stations[0] == 0.0 and stations[-1] == 1.0
    assert np.all(np.diff(stations) > 0)
    levels, amount = ledge.levels()
    for center, size in ledge.ridges:
        nearby = stations[abs(stations - center) < size]
        assert len(nearby) >= 4 and nearby.min() < center < nearby.max()
        supported = ledge.section(center, levels, amount)
        assert np.max(supported - amount) > 0.5
        # The end of a support cannot grow below the measured ledge.
        outside = (levels < ledge.start) | (levels >= ledge.crest)
        np.testing.assert_array_equal(supported[outside], amount[outside])
        np.testing.assert_array_equal(ledge.section(center + 2 * size, levels, amount), amount)


@pytest.mark.parametrize("scale", [0.0001, 100.0])
def test_narrow_bevel_cannot_rotate_the_broad_face_by_an_equal_vote(scale):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.01]], float) * scale
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    normals, length = weighted_normals(points, faces)
    assert np.isfinite(normals).all() and np.all(length > 0)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert 0 < normals[0, 1] < 0.15 and normals[0, 2] > 0.98
    # The acute corner at the far end of the strip has even less influence.
    assert 0 < normals[1, 1] < normals[0, 1] * 0.1
    np.testing.assert_allclose(normals[2:], [[0, 0, 1], [0, 1, 0]])


def test_equal_area_fan_uses_corner_angles_instead_of_triangle_count():
    # Two 45-degree wedges face up. One 90-degree wedge faces forward.
    # All three triangles have equal area.
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [3, 4, 5]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 4]])
    normals, length = weighted_normals(points, faces)
    np.testing.assert_allclose(normals[0], np.array([0, 1, 1]) / np.sqrt(2))
    reverse, _ = weighted_normals(points, faces[::-1, ::-1])
    np.testing.assert_allclose(reverse, -normals, atol=1.0e-12)
    assert length[-1] == 0 and not normals[-1].any()
