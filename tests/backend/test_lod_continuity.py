"""Quantitative regressions against the exported files, not recipe metadata."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from core_daemon import lod_visual, solid_model, solid_surfaces, stage_quality
from core_daemon.workflow.model3d import delivery_checks, module_lods
from core_daemon.workflow.model3d.deliver_steps import _measure_glb_mesh_stats

PALETTE = {"body": ["457ec3", 0.4, 0.2], "bead": ["d09b52", 0.35, 0.5]}


def _write(path, parts, palette=PALETTE):
    path.write_bytes(solid_surfaces.export_glb(parts, palette, tile_size=128))
    return path


@pytest.mark.parametrize(
    "cut",
    [
        {"difference": [["box", "bead", 10, 0, 0, 40, 135, 60]]},
        {"fracture": [6, 18, 123], "rim": "bead"},
    ],
)
def test_distant_csg_restores_closed_oriented_triangle_boundary(tmp_path, cut):
    shells = solid_model.construct(
        [["box", "body", 0, 0, 0, 100, 100, 100, cut], ["box", "bead", 52, 0, 0, 4, 14, 8]], [1.2, 1.0, 1.0]
    )
    compact = [module_lods._compact(s) for s in shells]
    assert compact[0].facets and not compact[1].facets and not shells[0].facets
    assert module_lods._count(compact[:1]) * 6 == module_lods._count(shells[:1])
    one = _write(tmp_path / "close.glb", shells)
    two = _write(tmp_path / "far.glb", compact)
    info = _measure_glb_mesh_stats(two)
    assert info["triangles"] == module_lods._count(compact)
    assert 0 < info["quadRatio"] < 1.0
    a, b = (stage_quality._glb_lod_snapshot(x) for x in (one, two))

    def volume(row):
        x, y, z = row["trisWorld"].transpose(1, 0, 2)
        return (np.cross(x, y) * z).sum() / 6

    assert b["boundaryEdges"] == 0
    assert volume(b) == pytest.approx(volume(a), rel=1.0e-5) and volume(b) > 0
    assert b["verifiedBindings"] == a["verifiedBindings"]
    assert lod_visual.compare([one, two], stage_quality.load_stage_thresholds("lod"), size=96)["passed"]
    # A sculpted split is not a safe candidate for reversion.
    moved = shells[0].points.copy()
    moved[shells[0].faces[0, 1], 2] += 0.01
    assert not module_lods._compact(replace(shells[0], points=moved)).facets


def test_camera_keeps_the_same_world_space_and_measures_real_material(tmp_path):
    ops = [["box", "body", 0, 0, 0, 100, 100, 100]]
    parts = solid_model.construct(ops, [1.0, 1.0, 1.0])
    source = _write(tmp_path / "source.glb", parts)
    changed = _write(tmp_path / "coating.glb", parts, {"body": ["fc1418", 0.9, 0.8]})
    result = lod_visual.compare([source, source, changed], stage_quality.load_stage_thresholds("lod"), size=80)
    assert not result["passed"] and len(result["rows"]) == 3 * len(lod_visual.VIEWS)
    for row in result["rows"]:
        assert row["silhouetteIoUPct"] == 100
        assert ("meanColorShift" in row["failed"]) == (row["to"] == 2)
        assert ("meanSurfaceShift" in row["failed"]) == (row["to"] == 2)


def test_reuse_requires_identical_run_settings_and_bytes(tmp_path):
    ctx = SimpleNamespace(store=SimpleNamespace(root=tmp_path), root_run_id="one", check_cancelled=lambda: None)
    source = tmp_path / "clip.glb"
    source.write_bytes(b"clip-a")
    calls = []

    def measure(configuration=True):
        def run():
            calls.append(True)
            return {"passed": configuration, "metrics": {"x": len(calls)}}

        return delivery_checks.measured(ctx, "lod", [source], configuration, run)

    measure()["metrics"]["x"] = 777
    assert measure()["metrics"]["x"] == 1
    source.write_bytes(b"clip-b")
    assert measure()["metrics"]["x"] == 2
    ctx.root_run_id = "two"
    assert measure()["metrics"]["x"] == 3
    assert not measure(False)["passed"]
    assert measure(False)["metrics"]["x"] == 5

    def mutate():
        source.write_bytes(b"clip-c")
        return {"passed": True}

    # Not a ValueError: that is how a check says that this model cannot be checked.
    with pytest.raises(RuntimeError, match="changed"):
        delivery_checks.measured(ctx, "lod", [source], None, mutate)


def test_trim_does_not_refit_the_neighbouring_component():
    recipe = {
        "size": [2.0, 1.0, 1.0],
        "solids": [
            ["box", "body", 0, 0, 0, 55, 80, 75],
            ["cylinder", "bead", 33, 0, 0, 40, 95, 40, {"n": 12, "rotate": [0, 45, 0]}],
        ],
    }
    a = module_lods._groups(recipe, 0)
    b = module_lods._groups(recipe, 4)
    ref = replace(a[0][0], tile_index=13)
    aligned = module_lods._in_frame(b[0][0], ref, recipe["size"])
    np.testing.assert_allclose(aligned.points, ref.points, atol=1.0e-6)
    assert aligned.tile_index == 13
    assert not np.allclose(b[0][0].points, ref.points)
