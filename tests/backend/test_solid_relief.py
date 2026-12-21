"""Profile-aware sweep bends and nested off-centre details on convex caps."""

import numpy as np
import pytest

from core_daemon import solid_bake, solid_model, solid_ops, solid_surfaces, stage_quality
from core_daemon.workflow.model3d import module_build, module_lods


def _closed(shell):
    xyz = shell.points[shell.faces]
    triangles = shell.faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    measured = stage_quality._analyze_part_topology(shell.points, triangles, None)
    assert not len(measured["boundaryEdges"]) and not len(measured["nonManifoldEdges"])
    assert not any(measured[k].any() for k in ("inwardMask", "degenerateMask", "duplicateMask"))
    normals = solid_surfaces._normals(shell, xyz)
    tangents = solid_surfaces._tangents(xyz, shell.charts, normals)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1, atol=1.e-6)
    np.testing.assert_allclose(np.linalg.norm(tangents[..., :3], axis=2), 1, atol=1.e-6)
    assert np.isfinite(shell.charts).all()


@pytest.mark.parametrize("shape", [{"n": 24}, {"cut": 12}, {}, {"outline": [[-45,-50],[50,-50],[32,50],[-50,40]]}])
@pytest.mark.parametrize("loop", [False, True])
def test_curved_sweep_has_one_skin_and_stable_bake_identity_across_levels(shape, loop):
    path = [[-32, 0, -39], [31, 17, -38], [40, 0, 25], [10, 0, 36], [-32, 0, 39]]
    if loop:
        path.append(path[0])
    op = ["sweep", "rail", path, 3, 4, {**shape, "cap": "plug", "bendRadius": 11, "up": [0, 1, 0]}]
    recipe = {"size": [2., 1.5, 2.7], "constructionVersion": 12, "solids": [op], "purpose": "highpoly"}
    high = module_lods.detail_shells(recipe)
    assert len(high) == 1 and high[0].smooth and ("plug" in high[0].finishes) != loop
    _closed(high[0])
    assert len(high[0].faces) > (len(path) - 1) * high[0].sides
    n = len(high[0].faces)
    for level in range(5):
        low = module_lods.detail_shells({**recipe, "purpose": "game", "resolutions": {"0": level}})
        _closed(low[0])
        assert ("plug" in low[0].finishes) != loop
        assert len(low[0].faces) <= n
        n = len(low[0].faces)
        mapping, missing = solid_bake._correspondence(high, low, [])
        assert mapping == [0] and not missing.any()


def test_bend_preserves_tangents_and_touches_requested_circle():
    pts = [[-50, 0, 0], [0, 0, 0], [0, 0, 50]]
    path, axes, lengths = solid_ops._path(pts, np.ones(3))
    x, d, _ = solid_ops._fillet_path(path, axes, lengths, .12, .02, False, True, 0)
    np.testing.assert_allclose(x[[0, -1]], path[[0, -1]])
    np.testing.assert_allclose(d[[0, -1]], axes, atol=1.e-8)
    centre = np.array([-.12, 0., .12])
    np.testing.assert_allclose(np.linalg.norm(np.cross(centre - x[:-1], d), axis=1), .12)
    assert len(x) == 14
    assert np.max(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1., 1.))) < .14


def test_bend_does_not_change_legacy_construction_or_reinterpret_tight_corners():
    op = ["sweep", "tube", [[-40, 0, 0], [0, 0, 0], [0, 0, 40]], 8, 8, {"n": 12}]
    (old,) = solid_model.construct([op], [1, 1, 1], high_poly=True, construction_version=11)
    (new,) = solid_model.construct([op], [1, 1, 1], high_poly=True, construction_version=12)
    np.testing.assert_array_equal(old.points, new.points)
    np.testing.assert_array_equal(old.charts, new.charts)
    edited = module_build._edit_fields(op, {"bendRadius": 3})
    with pytest.raises(ValueError, match="version 12"):
        solid_model.construct([edited], [1, 1, 1], construction_version=11)
    with pytest.raises(ValueError, match="tight bend"):
        solid_model.construct([edited], [1, 1, 1], construction_version=12)
    with pytest.raises(ValueError, match="require a sweep"):
        solid_model.construct([["box", "rim", 0, 0, 0, 90, 80, 90, {"up": [0,1,0]}]], [1]*3,
                              construction_version=12)


@pytest.mark.parametrize("shape", ["box", "cylinder"])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_offset_panel_is_one_continuous_nested_shell_with_a_recessed_floor(shape, axis):
    steps = [[58, 54, 4, "rim", 10, -6], [48, 42, -23, "well", 10, -6]]
    opt = {"axis": axis, "cap": "button", "inset": steps}
    if shape == "cylinder":
        opt["n"] = 24
    op = [shape, "casing", 0, 0, 0, 100, 100, 100, opt]
    for level in (0, 2, 4):
        shell, = solid_model.construct([op], [1] * 3, high_poly=level == 0, simplify=level, construction_version=12)
        _closed(shell)
        well = shell.points[shell.faces[np.array(shell.finishes) == "well"]]
        off = np.delete(well.mean((0, 1)), "xyz".index(axis))
        np.testing.assert_allclose(np.sort(np.abs(off)), [.06, .1], atol=.003)
        assert "rim" in shell.finishes and "button" in shell.finishes


def test_offset_detail_rejects_wall_exit_and_non_nested_relief():
    op = ["box", "casing", 0, 0, 0, 100, 100, 100]
    for steps in ([[60, 40, -5, "panel", 21, 0]], [[60, 40, 3, "rim", -12, 0], [40, 30, -6, "panel", 4, 0]]):
        with pytest.raises(ValueError, match="nest"):
            solid_model.construct([op + [{"inset": steps}]], [1]*3, construction_version=12)
    narrow = ["loft", "casing", 0, 0, 0, 100, 100, 100,
              {"rings": [[-50, 24, 24], [50, 100, 100]], "inset": [[40, 50, -70, "well", 15, 0]]}]
    with pytest.raises(ValueError, match="exits side"):
        solid_model.construct([narrow], [1]*3, construction_version=12)
