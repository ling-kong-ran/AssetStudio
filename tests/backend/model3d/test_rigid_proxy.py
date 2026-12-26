"""Conservative splitting, guarded skin fitting, and exact independent inspection."""

from itertools import product

import manifold3d as md
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from core_daemon import collider_decomp as cd
from core_daemon import rigid_proxy as rp
from core_daemon import stage_quality as sq


def _box(name, low, dims, i, *, frame=True):
    body = md.Manifold.cube(dims)
    mesh = body.to_mesh64()
    m = np.eye(4)
    m[:3, 3] = low
    return {
        "name": name,
        "nodeIndex": i,
        "worldMatrix": m,
        "localPoints": np.asarray(mesh.vert_properties)[:, :3],
        "faces": mesh.tri_verts,
        "rigidGroup": "static" if frame else None,
    }


def test_bounded_memory_containment_matches_full_planes_with_duplicate_vertices():
    rng = np.random.default_rng(342)
    coords = rng.random((49000, 3))
    points = coords[rng.integers(0, len(coords), size=81000)]
    spaces = []
    dense = []
    for _ in range(3):
        eq = ConvexHull(rng.random((35, 3))).equations
        spaces.append((eq[:, :3], eq[:, 3]))
        dense.append(np.maximum(0.0, (points @ eq[:, :3].T + eq[:, 3]).max(1)))
    got = sq._protrusions(points, spaces)
    np.testing.assert_allclose(got, np.minimum.reduce(dense), atol=1.0e-14)
    assert len(got) == len(points)


def test_mandatory_plane_protects_motion_and_never_launders_unsatisfiable_probes():
    frame = np.array(list(product([0.0, 1.0], repeat=3)))
    probes = np.array([[0.5, 0.993, 0.5], [0.65, 1.02, 0.53], [0.93, 0.04, 0.989]])
    proxy = rp._protected_hull(frame, probes, 0.012, 64, 64)
    assert proxy is not None
    xyz, vol, gap = proxy
    assert 0 < gap <= 0.012 and 0 < vol < 1
    assert np.all(rp._outside(probes, ConvexHull(xyz).equations) >= -1.0e-8)
    assert rp._protected_hull(frame, probes, 0.002, 64, 64) is None
    assert rp._protected_hull(frame, probes, 0.012, 4, 4) is None


def test_budget_fallback_respects_connected_static_frames_pivots_and_coverage():
    fixed = _box("block", [0.0, 0.0, 0.0], [5.0, 1.0, 2.0], 0)
    land = _box("step", [5.0, 0.0, 0.0], [5.0, 0.99, 2.0], 1)
    joint = _box("slide", [5.8, 0.995, 0.8], [0.3, 0.06, 0.4], 2, frame=False)

    def build(rows, **kw):
        return cd.build_model_colliders(rows, thresholds={"maxPieces": 2, **kw})

    rows = [fixed, land, joint]
    result, report = build(rows)
    assert report["withinLimit"] and not report["decomposedParts"]
    assert {k["name"] for k in result} == {"slide", "block"}
    fit = report["rigidFit"]
    assert fit["movablePieces"] == 1 and fit["staticPieces"] == 1
    assert 0 < fit["maxSupportGapM"] < fit["skinLimitM"]
    assert fit["uncoveredVolumePct"] <= 0.5 and fit["minMemberCoveragePct"] >= 80
    proxy = next(k for k in result if "members" in k)
    assert set(proxy["members"]) == {"step", "block"}
    active = next(k for k in result if k["name"] == "slide")
    np.testing.assert_allclose(active["matrix"], joint["worldMatrix"].T.ravel())
    assert max(active["points"])[0] == pytest.approx(0.3)
    planes = ConvexHull(sq._collider_world_points(proxy)).equations
    assert rp._outside(joint["worldMatrix"][:3, 3][None], planes)[0] >= -1.0e-8
    strict = build(rows, containmentTolRel=0.0, containmentTolAbsMinMeters=0.0)[1]
    assert not strict["withinLimit"] and strict["pieceCount"] == 3 and "rigidFit" not in strict
    for case in [
        [fixed, {**land, "rigidGroup": "other"}, joint],
        [fixed, {**land, "rigidGroup": None}, joint],
        [fixed, _box("off", [10.0, 0.0, 0.0], [5.0, 0.99, 2.0], 1), joint],
    ]:
        blocked = build(case)[1]
        assert not blocked["withinLimit"] and blocked["pieceCount"] == 3 and "rigidFit" not in blocked
