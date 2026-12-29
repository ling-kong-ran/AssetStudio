"""Float32 precision on repeating material charts, including a CSG cut boundary."""
from dataclasses import replace

import numpy as np
import pytest

from core_daemon import solid_model, solid_surfaces as surface, stage_quality
from core_daemon.workflow.model3d.geometry_cache import mesh_digest


def _strip(uv):
    faces = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])
    points = np.array([[x, y, 0.] for y in (0, 1) for x in (0, 1, 2)])
    return solid_model.Shell(points, faces, ("a", "a"), uv, False, 0, 0, 3)


def _chart():
    # The thin and the broad quad share an edge. Float32 maps both
    # sides of the thin one to U=1 when the phase is near a tile edge.
    q = np.array([[x, y] for y in (0, .25) for x in (1., 1. + 1.e-8, 1.25)])
    return q[[[0, 1, 4, 3], [1, 2, 5, 4]]]


@pytest.mark.parametrize("swap, sign", [(False, 1), (False, -1), (True, 1), (True, -1)])
def test_whole_island_moves_by_one_period_and_preserves_the_join(swap, sign):
    uv = _chart() * sign
    if swap:
        uv = uv[..., ::-1]
    original = _strip(uv)
    repaired = replace(original, precise_tiles=True)
    old = surface.material_uv(original, 0, 1)
    new = surface.material_uv(repaired, 0, 1)
    shift = [0, sign] if swap else [sign, 0]
    np.testing.assert_array_equal(new, old - shift)
    np.testing.assert_array_equal(new[0, [1, 2]], new[1, [0, 3]])
    assert surface.precision_repair([original], [repaired], 1)
    assert mesh_digest([original]) == mesh_digest([repaired])
    assert not surface.precision_repair([repaired], [repaired], 1)


def test_a_disconnected_chart_keeps_its_exact_uv_and_nonperiodic_changes_are_rejected():
    uv = _chart()
    uv[1, :, 0] += 1
    first = _strip(uv)
    second = replace(first, precise_tiles=True)
    # Preserve the explicit UV seam in this test. The two faces lie in
    # perpendicular planes and cannot form a single planar chart.
    p = first.points.copy()
    p[[2, 5], 0], p[[2, 5], 2] = 1., 1.
    first, second = replace(first, points=p), replace(second, points=p)
    new = surface.material_uv(second, 0, 1)
    np.testing.assert_array_equal(new[1], uv[1])
    assert surface.precision_repair([first], [second], 1)
    assert not surface.precision_repair([first], [replace(second, finishes=("a", "b"))], 1)
    assert not surface.precision_repair([first], [replace(second, points=p * 2)], 1)
    assert not surface.precision_repair([first], [replace(second, charts=uv + .1)], 1)
    clean = replace(first, charts=_chart() - [1, 0])
    assert not surface.precision_repair([clean], [replace(clean, precise_tiles=True)], 1)


def test_near_parallel_triangles_with_nonzero_float32_areas_must_keep_both_signs():
    # All four points remain distinct. Only one triangle of the first
    # quad inverts at float32 precision. A length-only test misses it.
    q = _chart()
    q[0] = [[1, 0], [1.00021, .001], [1.00042 - 2.e-9, .002], [1.0001365 - 2.e-9, .00065]]
    old = _strip(q)
    p = old.points.copy()
    p[[2, 5], 0], p[[2, 5], 2] = 1., 1.
    old = replace(old, points=p)
    rounded = surface._tile_areas(q[:1].astype(np.float32).astype(float))
    assert rounded[0, 0] * rounded[0, 1] < 0
    assert (surface._tile_areas(q[:1]).prod(axis=1) > 0).all()
    after = replace(old, precise_tiles=True)
    assert surface.precision_repair([old], [after], 1)


@pytest.mark.parametrize("swap, sign", [(False, 1), (False, -1), (True, 1), (True, -1)])
def test_near_collinear_mid_tile_rounds_each_shared_corner_once(swap, sign):
    # At this phase a whole-period shift cannot improve precision. One
    # triangle inverts even though all corners still have distinct UVs.
    uv = np.array([[[.4, 0], [.40021, .001], [.40042 - 2.e-9, .002], [.4001365 - 2.e-9, .00065]],
                   [[.40021, .001], [.41, .001], [.41, .002], [.40042 - 2.e-9, .002]]]) * sign
    if swap:
        uv = uv[..., ::-1]
    reference = surface._tile_areas(uv)
    assert surface._rounded_folds(uv, reference).tolist() == [True, False]
    rounded = surface._precise_tiles(_strip(uv), uv, 1)
    nearest = uv.astype(np.float32)
    assert (rounded >= np.nextafter(nearest, np.float32(-np.inf))).all()
    assert (rounded <= np.nextafter(nearest, np.float32(np.inf))).all()
    np.testing.assert_array_equal(rounded[0, [1, 2]], rounded[1, [0, 3]])
    assert not surface._rounded_folds(rounded, reference).any()
    np.testing.assert_array_equal(rounded, surface._precise_tiles(_strip(uv), uv, 1))


def test_an_original_fold_or_unrepresentable_chart_does_not_pass_as_repaired():
    uv = _chart()
    uv[0, [0, 3]] = uv[0, [3, 0]]
    with pytest.raises(ValueError, match="original material UV"):
        surface.material_uv(replace(_strip(uv), precise_tiles=True), 0, 1)
    # At the middle of a tile, no whole-period rebase can provide a
    # finer spacing on both sides of the coordinate.
    uv = _chart() - [.5, 0]
    with pytest.raises(ValueError, match="float32"):
        surface.material_uv(replace(_strip(uv), precise_tiles=True), 0, 1)


def test_ordinary_bent_and_cut_charts_are_unchanged_and_pass_real_glb_checks(tmp_path):
    ops = [
        ["box", "a", 0, 0, 0, 60, 60, 60, {"difference": [["box", "a", 0, 0, 0, 20, 120, 18]]}],
        ["cylinder", "b", 46, 0, 0, 8, 28, 10, {"n": 24, "bevel": 3}],
    ]
    pal = {"a": ["7790cc", .25, .1], "b": ["6a8650", .6, 0.]}
    models = []
    for version in (18, 19):
        shells = solid_model.construct(ops, [.7, .5, .8], high_poly=True, construction_version=version)
        models.append(surface.export_glb(shells, pal, tile_size=128))
    assert models[0] == models[1]
    path = tmp_path / "tiles.glb"
    path.write_bytes(models[1])
    uv = stage_quality.check_uvs(path, platform="pc")
    assert all(t["passed"] for t in uv["checks"]), uv
    assert uv["metrics"]["verifiedTiledSets"] == uv["metrics"]["textureSetCount"] == 2
