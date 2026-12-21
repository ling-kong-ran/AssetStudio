"""Procedural relief and profile tests use synthetic inputs only."""

import numpy as np
import pytest

from core_daemon import solid_model as sm
from core_daemon import solid_ops, surface_offsets


@pytest.mark.parametrize("options", [{"high_poly": True}, {"simplify": 0}, {"simplify": 3}])
def test_flush_stack_stays_bound_to_surface_and_preserves_legacy(options):
    recipe = [
        ["box", "paint", 0, 0, 0, 100, 100, 100],
        ["box", "border", 0, 45, 0, 86, 10, 60],
        ["box", "label", 0, 49, 0, 50, 2, 40],
    ]
    size = [3.0, 0.8, 1.0]
    old = sm.construct(recipe, size, construction_version=5, **options)
    new = sm.construct(recipe, size, construction_version=6, **options)
    np.testing.assert_allclose([s.points[:, 1].max() for s in old], 0.4)
    tops = [s.points[:, 1].max() for s in new]
    assert all(1e-5 < gap < 0.0004 for gap in np.diff(tops))
    np.testing.assert_allclose(np.ptp(np.vstack([s.points for s in new]), axis=0), size, atol=1e-6)
    for a, b in zip(new, old):
        np.testing.assert_array_equal(a.faces, b.faces)
        np.testing.assert_array_equal(a.points[:, (0, 2)], b.points[:, (0, 2)])
        assert a.source == b.source and a.finishes == b.finishes
    np.testing.assert_allclose(sm.construct(recipe, size, construction_version=5, **options)[0].points, old[0].points)


def test_coincident_sloping_caps_separate_along_their_shared_normal():
    recipe = [
        ["box", "p", 0, 0, 0, 100, 100, 100],
        ["box", "q", 0, 45, 0, 25, 10, 25],
    ]
    base = sm.construct(recipe, [1, 1, 1], construction_version=5)
    matrix = sm._rot(2, 37)
    moved = [sm.replace(s, points=s.points @ matrix) for s in base]
    body, facing = surface_offsets.separate(moved, [1, 1, 1])
    np.testing.assert_array_equal(body.points, moved[0].points)
    delta = (facing.points - moved[1].points) @ matrix.T
    np.testing.assert_allclose(delta[:, (0, 2)], 0, atol=1e-8)
    np.testing.assert_allclose(delta[:, 1].max(), 1e-4, atol=1e-8)
    np.testing.assert_allclose(delta[:, 1].min(), 0, atol=1e-8)


@pytest.mark.parametrize("recipe", [
    [["box", "a", -25, 0, 0, 50, 50, 90], ["box", "a", 25, 0, 0, 50, 50, 90]],
    [["box", "a", 0, 0, 0, 90, 90, 90], ["box", "a", 0, 48, 0, 10, 6, 10]],
    [["tube", "a", 0, 0, 0, 100, 10, 100, {"hole": 70}], ["box", "a", 0, 0, 0, 15, 10, 15]],
    [["box", "a", 0, 0, 0, 70, 90, 70], ["box", "a", 0, 42, 0, 10, 5, 10]],
])
def test_seating_seams_holes_and_nonzero_depth_are_untouched(recipe):
    for a, b in zip(*(sm.construct(recipe, [1, 1, 1], construction_version=v) for v in (5, 6))):
        np.testing.assert_array_equal(a.points, b.points)


def test_concave_profile_never_crosses_the_opposite_segment():
    # The notch tips approach the base before any outer edge collapses.
    points = np.array([[0, 0], [8, 0], [8, 6], [5, 6], [5, 1], [3, 1], [3, 6], [0, 6]], float)
    speed, limit = solid_ops.outline_offsets(points)
    assert limit == pytest.approx(0.48)
    inset = points + speed * limit
    assert inset[4, 1] > inset[0, 1]


@pytest.mark.parametrize("opt", [{"bevel": 14}, {"bevelEnds": [17, 4]}])
@pytest.mark.parametrize("rev", [False, True])
def test_oblique_odd_profiles_have_parallel_insets_no_folded_uvs(opt, rev):
    outline = [[-50, -50], [-18, -50], [50, 39], [46, 50], [-50, 50]]
    if rev:
        outline.reverse()
    p = sm._outline(outline, np.array([0.3, 1.45]))
    assert len(p) == 10
    velocity, limit = solid_ops.outline_offsets(p)
    inset = p + velocity * limit
    edge = np.roll(p, -1, axis=0) - p
    inner = np.roll(inset, -1, axis=0) - inset
    np.testing.assert_allclose(sm._cross(edge, inner), 0, atol=1e-9)
    np.testing.assert_allclose(sm._cross(edge, inset - p) / np.linalg.norm(edge, axis=1), limit)
    assert ((edge * inner).sum(1) > 0).all()
    recipe = [["prism", "paint", 25, 0, 0, 45, 100, 100, dict(opt, axis="x", outline=outline, mirror="x")]]
    for shell in sm.construct(recipe, [0.98, 0.3, 1.45], construction_version=6, high_poly=True):
        a, b, c, d = shell.charts.transpose(1, 0, 2)
        assert (sm._cross(b - a, c - a) * sm._cross(c - a, d - a) > 0).all()
