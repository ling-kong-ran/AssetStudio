"""Continuous developments must keep the input geometry and the old construction version reproducible."""

import numpy as np
import pytest

from core_daemon import solid_model, solid_surfaces, stage_quality, strip_uv
from core_daemon.workflow.model3d.geometry_cache import mesh_digest


def _lengths(s):
    xyz = s.points[s.faces].reshape(-1, 3)
    uv = solid_surfaces.material_uv(s, 0, .5).reshape(-1, 2)
    faces = (np.arange(len(s.faces))[:, None] * 4 + [0, 1, 2, 0, 2, 3]).reshape(-1, 3)
    return stage_quality._measure_flat_visible_seams(xyz, faces, uv)


@pytest.mark.parametrize("high", [True, False])
@pytest.mark.parametrize("operation,size", [
    (["sweep", "wall", [[-40, 0, -45], [-40, 0, 20], [10, 15, 20], [30, 42, 40]], 4, 4,
      {"up": [0, 1, 0], "n": 12, "bendRadius": 15}], [.75, .62, .8]),
    (["loft", "wall", 0, 0, 0, 100, 100, 100,
      {"n": 40, "rings": [[-50, 85], [-30, 98], [28, 95], [50, 80]],
       "difference": [["cylinder", "lining", 0, 0, 0, 56, 150, 56, {"n": 24}]]}], [.25, .65, .25]),
])
def test_curved_walls_reuse_same_cross_section_edges_after_export(operation, size, high, monkeypatch):
    def build(version):
        return solid_model.construct([operation], size, high_poly=high, construction_version=version)

    old, = build(15)
    new, = build(16)
    assert np.array_equal(old.points, new.points) and np.array_equal(old.faces, new.faces)
    assert old.smooth == new.smooth and old.finishes == new.finishes
    before, after = _lengths(old), _lengths(new)
    assert after[0] < .25 * before[0] and after[1] < before[1]
    # Original fan caps may run in the opposite UV direction. Check both triangles
    # of every quad in the same orientation and ensure no cap changed handedness.
    charts = new.charts.copy()
    u, v = charts[:, 1] - charts[:, 0], charts[:, 2] - charts[:, 0]
    reversed_uv = u[:, 0] * v[:, 1] < u[:, 1] * v[:, 0]
    assert np.array_equal(new.charts[reversed_uv], old.charts[reversed_uv])
    charts[reversed_uv, :, 0] *= -1
    assert strip_uv._valid(new.points[new.faces][None], charts[None])
    assert mesh_digest([new]) == mesh_digest(build(16))
    monkeypatch.setattr(strip_uv, "radial_chart", lambda *_: pytest.fail("reinterpreted archived cuts"))
    monkeypatch.setattr(strip_uv, "join_sections", lambda *_: pytest.fail("reinterpreted archived sections"))
    assert mesh_digest([old]) == mesh_digest(build(15))


@pytest.mark.parametrize("size", [[1., 1., 1.], [.1, 1.5, .15], [3.9, .2, 1.9]])
def test_changing_the_wall_chart_does_not_split_its_existing_cap_connections(size):
    sketch = [["box", "wall", 0, 0, 0, 100, 100, 100, {"bevel": 3}]]
    old, = solid_model.construct(sketch, size, high_poly=True, construction_version=15)
    new, = solid_model.construct(sketch, size, high_poly=True, construction_version=16)
    assert _lengths(new)[0] <= _lengths(old)[0]


def test_metric_open_arcs_match_the_actual_width_in_each_row():
    rings = np.array([[[0, y, 0], [scale, y, 0], [3 * scale, y, 0]] for y, scale in [(0, 1.), (2, .8), (4, .6)]])
    charts = strip_uv._metric_strip(rings)
    assert np.array_equal(charts[0, :, [3, 2]], charts[1, :, [0, 1]])
    assert np.array_equal(charts[:, 0, [1, 2]], charts[:, 1, [0, 3]])
    assert np.allclose(np.linalg.norm(charts[:, :, 1] - charts[:, :, 0], axis=2), [[1., 2.], [.8, 1.6]])


def test_planar_patch_cannot_be_mistaken_for_a_revolved_wall():
    q = np.array([[[0., 0, 0], [1., 0, 0], [1., 1, 0], [0., 1, 0]]])
    assert strip_uv.radial_chart(q, np.array([[0., 0., 1.]])) is None


def _taper(sides, shift):
    rings = [[-50, 22, 35, shift, 0], [-47, 56, 67, 2, 0], [-42, 73, 96, -10, 0], [-32, 85, 95, -15, 0],
             [32, 85, 95, -15, 0], [42, 73, 96, -10, 0], [47, 56, 67, 2, 0], [50, 22, 35, shift, 0]]
    return [["loft", "paint", 0, 0, 0, 100, 100, 100, {"rings": rings, "detail": 3, "n": sides}]]


@pytest.mark.parametrize(("sides", "shift"), [(12, 0), (20, 8)])
def test_tapered_development_shortens_both_seam_lengths_and_preserves_surfaces(sides, shift):
    solids, size = _taper(sides, shift), [.12, 1.2, .14]

    def build(version):
        return solid_model.construct(solids, size, high_poly=True, construction_version=version)[0]

    old, new = build(16), build(17)
    assert mesh_digest([old]) == mesh_digest([build(16)])
    assert np.array_equal(old.points, new.points) and np.array_equal(old.faces, new.faces)
    assert old.finishes == new.finishes and old.smooth == new.smooth
    before, after = _lengths(old), _lengths(new)
    assert after[0] < .5 * before[0] and after[1] < before[1]
    count = len(new.bands) * sides
    assert np.array_equal(old.charts[count:], new.charts[count:])  # independent end caps
    order = [0, 3, 2, 1] if new.faces[0, 1] != new.faces[1, 0] else [0, 1, 2, 3]
    assert strip_uv._valid(new.points[new.faces[:count, order]][None], new.charts[:count, order][None])


def test_taper_does_not_cut_a_connected_cap():
    old, new = (solid_model.construct(_taper(20, 18), [.2, .75, .2], high_poly=True, construction_version=v)[0]
                for v in (16, 17))
    assert np.array_equal(new.charts, old.charts)


def test_pending_uv_change_is_measured_and_requires_a_separate_explicit_choice(tmp_path):
    from _workflow_model3d_helpers import FakeStore, run_context
    from core_daemon.workflow.model3d import assembly_review, module_build as worker, seam_repair, shared_finishes

    size = [.12, 1.2, .14]
    palette = solid_surfaces.validate_palette({"paint": ["778899", .45, .3]})
    recipe = {"size": size, "palette": palette, "solids": _taper(20, 8), "purpose": "highpoly",
              "density": 1024, "tileSize": 128, "constructionVersion": 16}
    component = {"id": "one", "placements": [{"id": "one_1", "sizeYUp": size}]}
    members = {"one": {"component": component}}
    with run_context(FakeStore(tmp_path)) as ctx:
        prior = worker._compile_stage({"members": members, "round": 1}, "maps", {"one": recipe})["drafts"]["one"]
        prior["checks"] = worker._check_member("one", prior, members["one"], "pc")
        prior["viewReview"] = {"passed": False}
        root = {"inputKind": "concept", "assetType": "rigid_assembly", "built": {"one": prior}, "components": {"one": component},
                "modulePlan": {"reviewMode": assembly_review.MODE, "palette": palette}}
        assert prior["checks"]["ok"] and prior["checks"]["metrics"]["uv"]["flatVisibleSeamPct"] > 15
        # Before check version 4 that share of seams refused the mesh. Such a record can still be repaired.
        prior["checks"].update(ok=False, failedMetrics=[["uv", "seam_placement"]], issues=["uv: seam_placement"],
                               faults=[{"id": "module", "what": "uv: seam_placement", "from": "shape"}])
        current = {**prior, "review": {"mode": assembly_review.MODE, "pending": True}}
        current.pop("viewReview")
        root["buildFromByPart"] = {"one": "mat"}
        built = {"one": current}
        proposed = {"trim": {"other": ["776655", .25, .2]}}
        options = seam_repair.pending(ctx, root, built, proposed)
        assert options["one"]["checks"]["ok"] and "viewReview" not in options["one"]
        assert current["checks"]["ok"] is False
        data = seam_repair.information(current, options["one"])
        assert data["sourceSha256"] == current["sha256"] and data["candidateSha256"] == options["one"]["sha256"]
        assert data["candidate"]["flatVisibleSeamPct"] < data["current"]["flatVisibleSeamPct"]
        decision = {"decisions": {"trim": {"source": "other"}}}
        for choice in [decision, {**decision, "uvLayouts": {"one": "auto"}},
                       {**decision, "uvLayouts": {"other": "candidate"}}]:
            with pytest.raises(ValueError, match="uvLayouts"):
                shared_finishes._choices(choice, proposed, options)
        for action in ("current", "candidate"):
            shared_finishes._choices({**decision, "uvLayouts": {"one": action}}, proposed, options)
        assert not seam_repair.pending(ctx, root, built, {"paint": {}})
        for change in [{"repaint": {"paint": ["776655", .25, .2]}}, {"inputKind": "edit"},
                       {"finishLocks": {"paint": ["776655", .25, .2]}}, {"personRound": 1, "reviewRound": 1},
                       {"buildFromByPart": {"one": "shape"}}]:
            assert not seam_repair.pending(ctx, {**root, **change}, built, proposed)
        metrics = current["checks"]["metrics"]
        for change in [{"accepted": True}, {"review": {}}, {"checkHistory": [{"accepted": True}]},
                       {"checks": {**current["checks"], "failedMetrics": [["uv", "angle_stretch"]]}},
                       {"checks": {**current["checks"], "metrics": {"uv": {**metrics["uv"], "bakeAtlases": 1}}}}]:
            assert not seam_repair.pending(ctx, root, {"one": {**current, **change}}, proposed)
