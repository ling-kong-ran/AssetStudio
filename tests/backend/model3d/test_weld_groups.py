"""Only explicitly related closed shells may share a boundary."""
import numpy as np
import pytest
from core_daemon import solid_model, solid_surfaces, stage_quality
from core_daemon.workflow.model3d import module_lods


def rows():
    return [["box", "a", -25, 0, 0, 50, 100, 100, {"weldGroup": 8}],
            ["box", "b", 25, 0, 0, 50, 100, 100, {"weldGroup": 8}]]


def form(operations):
    return solid_model.construct(operations, [1., 1., 1.], construction_version=14)


def normals(shell):
    return solid_surfaces._normals(shell, shell.points[shell.faces])


def test_explicit_join_preserves_exterior_surfaces_uv_and_sharp_normals(tmp_path):
    ops = rows()
    free = form([op[:-1] for op in ops])
    assert len(free) == 2  # coincidence establishes no relation
    joined, = form(ops)
    assert joined.joined == (0, 1) and len(joined.faces) == 10
    assert len(joined.points) == 12 and set(joined.finishes) == {"a", "b"}
    assert not joined.smooth
    exterior = []
    for s in free:
        for q, uv, n in zip(s.points[s.faces], s.charts, normals(s), strict=True):
            if not np.all(q[:, 0] == 0):
                exterior.append((q, uv, n))
    for outer, (q, uv, n) in zip(exterior, zip(joined.points[joined.faces], joined.charts, normals(joined), strict=True), strict=True):
        for actual, expected in zip((q, uv, n), outer, strict=True):
            np.testing.assert_array_equal(actual, expected)
    palette = solid_surfaces.validate_palette({"a": ["314271", .35, .8], "b": ["550033", .6, .1]})
    glb = tmp_path / "closed.glb"
    glb.write_bytes(solid_surfaces.export_glb([joined], palette, tile_size=64))
    assert stage_quality.check_topology(glb, high_poly=True, require_closed=True)["passed"]


@pytest.mark.parametrize("change", ["different_group", "gap", "partial", "setting", "invalid", "missing", "version"])
def test_invalid_explicit_weld_does_not_emit_an_unjoined_or_open_shell(change):
    ops = rows()
    if change == "different_group":
        ops[0][-1]["weldGroup"] = 7
    elif change == "gap":
        ops[1][2] += .001
    elif change == "partial":
        ops[1][3] += 4
    elif change == "setting":
        ops[0][-1]["smooth"] = True
    elif change == "invalid":
        ops[0][-1]["weldGroup"] = False
    elif change == "missing":
        ops[1][2] = -25
    with pytest.raises(ValueError, match="weldGroup"):
        solid_model.construct(ops, [1., 1., 1.], construction_version=13 if change == "version" else 14)


def test_explicit_weld_of_copies_does_not_change_undeclared_neighbours_phase_or_geometry(tmp_path):
    free = [["sweep", "s", [[0, 0, 0], [22, 0, 0], [22, 33, 0]], 7, 7,
             {"n": 12, "bendRadius": 8, "up": [0, 0, 1], "smooth": True, "mirror": "x"}],
            ["box", "s", 0, -23, 0, 50, 8, 11]]
    *split, sibling = form(free)
    assert len(split) == 2
    free[0][-1]["weldGroup"] = 0
    recipe = {"size": [1., 1., 1.], "solids": free, "constructionVersion": 14, "purpose": "highpoly"}
    palette = solid_surfaces.validate_palette({"s": ["aabbcc", .15, .2]})
    for purpose in ("highpoly", "game"):
        welded, other = module_lods.detail_shells({**recipe, "purpose": purpose})
        assert welded.joined == (0,) and welded.smooth and not other.joined
        np.testing.assert_allclose(np.linalg.norm(normals(welded), axis=-1), 1., atol=1.e-6)
        np.testing.assert_array_equal(sibling.points, other.points)
        np.testing.assert_array_equal(solid_surfaces.material_uv(sibling, 2, .5), solid_surfaces.material_uv(other, 1, .5))
        glb = tmp_path / (purpose + ".glb")
        glb.write_bytes(solid_surfaces.export_glb([welded, other], palette, tile_size=64))
        assert stage_quality.check_topology(glb, high_poly=True, require_closed=True)["passed"]
