"""Topology, UVs and support planes of two distinct CSG boundaries."""
import manifold3d
import numpy as np
import pytest

from core_daemon import solid_model, solid_ops, solid_surfaces, stage_quality
from core_daemon.workflow.model3d.geometry_cache import mesh_digest


def test_subgrid_intersections_can_rebuild_a_failed_archive_without_changing_the_design(tmp_path, monkeypatch):
    import json
    from core_daemon.workflow.model3d import mesh_repair, module_build, module_lods, plan

    # A cut grazes the turnaround of a curved surface. After splitting into
    # quads its very short edges lost a half in the exporter's weld grid.
    cutter = ["box", "a", 24.99913, 0, 0, 50, 40, 125]
    solids = [["cylinder", "a", 0, 0, 0, 100, 100, 100, {"difference": [cutter]}]]
    recipe = {"purpose": "highpoly", "constructionVersion": 19, "palette": {"a": ["777777", .6, .1]},
              "size": [1., 1., 1.], "density": 1024, "tileSize": 512, "solids": solids}

    def export(source, path):
        data = solid_surfaces.export_glb(module_lods.detail_shells(source), source["palette"], stage="maps",
                                         texels_per_metre=source["density"], tile_size=source["tileSize"])
        path.write_bytes(data)
        return stage_quality.check_topology(path, high_poly=True, require_closed=True)

    archive, glb = tmp_path / "original.json", tmp_path / "original.glb"
    archive.write_text(json.dumps(recipe), encoding="utf8")
    failed = export(recipe, glb)
    assert failed["metrics"]["degenerateFaces"] > 0
    part = {"backend": "procedural", "glbPath": str(glb), "sha256": plan._file_sha(glb),
            "constructionPath": str(archive), "constructionSha256": plan._file_sha(archive)}
    checks = {"ok": False, "source": module_build._check_source(part),
              "failedMetrics": [["topology", c["name"]] for c in failed["checks"] if not c["passed"]]}
    part["checks"] = checks
    from core_daemon.workflow.model3d import assemble

    monkeypatch.setattr(assemble, "_max_rework", lambda: 2)
    issue = {"componentId": "part", "from": "shape", "source": "moduleCheck", "what": "mesh inspection"}
    review = {"order": ["part"], "modulePlan": {"palette": recipe["palette"]}, "assetType": "rigid_assembly",
              "inputKind": "text", "verdict": {"issues": [issue]},
              "built": {"part": {**part, "viewReview": {"passed": True}}}}
    choice = assemble.judge_highpoly(review)
    assert choice == {"action": "revise", "formValues": {"repairMesh": {"part": part["sha256"]}}}
    assert mesh_repair.request(review, choice, [])["buildFromByPart"] == {"part": "mesh"}
    assert "formValues" not in assemble.judge_highpoly({**review, "built": {"part": part}})
    assert "formValues" not in assemble.judge_highpoly({**review, "reviewRound": 2})
    other = {**issue, "source": "visual"}
    assert "formValues" not in assemble.judge_highpoly({**review, "verdict": {"issues": [issue, other]}})
    row = {"start": "mesh", "previous": part, "assemblyRevision": 1}
    state = {"members": {"part": row}, "design": {"palette": recipe["palette"]}}
    fixed = mesh_repair.recipes(state, ["part"])["part"]
    assert fixed == {**recipe, "constructionVersion": 20}
    result = tmp_path / "fixed.glb"
    assert all(c["passed"] for c in export(fixed, result)["checks"])
    assert all(c["passed"] for c in stage_quality.check_uvs(result, platform="pc")["checks"])
    assert mesh_repair._upgrade(fixed, checks) is None
    assert mesh_repair._upgrade({**recipe, "solids": [solids[0][:-1]]}, checks) is None
    again = tmp_path / "replayed.glb"
    export(recipe, again)
    assert again.read_bytes() == glb.read_bytes()


@pytest.mark.parametrize("protected", ["original", "seam", "extreme", "neither"])
def test_only_new_interior_intersections_of_a_single_finish_can_be_contracted(protected):
    tip = [4e-6, 1e-6, -1e-6 if protected == "extreme" else 1e-6]
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], tip], float)
    faces = np.array([[0, 2, 4], [4, 2, 1], [0, 4, 3], [4, 1, 3], [0, 3, 2], [1, 2, 3]])
    names = np.array(["a", "b" if protected == "seam" else "a", "a", "a", "a", "a"])
    inputs = [pts if protected == "original" else pts[:4]]
    xyz, tris, slots = solid_ops._straight_cuts(pts, faces, names, 1e-5, originals=inputs)
    np.testing.assert_array_equal(xyz, pts[:4] if protected == "neither" else pts)
    assert set(slots) == set(names)
    solid_ops._triangle_quads(xyz, tris, slots)
    if protected != "neither":
        np.testing.assert_array_equal(tris, faces)


def test_diagonal_half_edges_cannot_weld_opposite_midpoints_into_a_duplicate_face():
    # No original edge is shorter than two cells. The two midpoints seen
    # from the far corner of a triangle occupy the same diagonal cell.
    weld = 1e-5
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1.2e-5] * 3]) - .3 * weld
    triangles = np.array([[0, 2, 4], [4, 2, 1], [0, 4, 3], [4, 1, 3], [0, 3, 2], [1, 2, 3]])
    names = np.array(["a"] * 6)
    assert np.linalg.norm(points[4] - points[0]) > 2 * weld

    def run(diagonal, original_count):
        cut = solid_ops._straight_cuts(points, triangles, names, weld,
                                       originals=[points[:original_count]], diagonal=diagonal)
        xyz, quads, _, _ = solid_ops._triangle_quads(*cut)
        faces = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        return cut[0], stage_quality._analyze_part_topology(xyz, faces, None)

    previous, failed = run(False, 4)
    np.testing.assert_array_equal(previous, points)
    assert failed["duplicateMask"].any()
    current, repaired = run(True, 4)
    np.testing.assert_array_equal(current, points[:4])
    assert repaired["isClosed"] and not repaired["degenerateMask"].any() and not repaired["duplicateMask"].any()
    np.testing.assert_array_equal(run(True, 5)[0], points)


def _pyramid():
    # A genuine corner almost on the diagonal across a planar cap.
    points = [[-.5, 0, 0], [.5, 0, 0], [-.1, 3e-10, 0], [0, -.3, 0], [0, 0, -.25]]
    triangles = [[0, 1, 2], [1, 0, 3], [2, 1, 4], [0, 2, 4], [3, 0, 4], [1, 3, 4]]
    return np.array(points), np.array(triangles), np.array(["cap"] * 2 + ["rim"] * 4)


def _tetrahedron():
    # 5 lies on the edge 0-1. Removing it directly would flatten 4-2-5,
    # since 4 lies on 0-2. The planar fan must be retriangulated first.
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, .7, 0], [4.5e-6, 0, 0]]
    triangles = [[0, 4, 5], [4, 2, 5], [2, 1, 5], [0, 5, 3], [5, 1, 3], [4, 0, 3], [2, 4, 3], [1, 2, 3]]
    names = ["base"] * 3 + ["top"] * 2 + ["side"] * 2 + ["last"]
    return np.array(points), np.array(triangles), np.array(names)


def _boundary(points, triangles, names, improve):
    source = manifold3d.Manifold.reserve_ids(1)
    mesh = manifold3d.Mesh64(
        points, triangles.astype(np.uint64), run_index=np.array([0, 3 * len(triangles)], np.uint64),
        run_original_id=np.array([source], np.uint32), face_id=np.arange(len(triangles), dtype=np.uint64),
    )
    body = manifold3d.Manifold(mesh)
    assert body.status() == manifold3d.Error.NoError
    result = solid_ops._quad_mesh(body, {source: names}, "unknown", weld=1.e-5, retessellate=improve)
    return solid_model.Shell(*result, smooth=False, sides=0, detail=0, source=0)


def _measures(shell):
    triangles = shell.points[shell.faces][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    volume = np.einsum("ij,ij->", a, normals) / 6
    labels = np.repeat(shell.finishes, 2)
    area = np.linalg.norm(normals, axis=1) / 2
    return volume, {k: area[labels == k].sum() for k in shell.finishes}


@pytest.mark.parametrize("boundary", [_pyramid, _tetrahedron])
def test_same_planes_and_material_areas_survive_a_real_round_trip(tmp_path, boundary):
    source = boundary()
    old = _boundary(*source, improve=False)
    old_faces = old.faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    failed = stage_quality._analyze_part_topology(old.points, old_faces, None)
    assert failed["degenerateMask"].any() and len(failed["boundaryEdges"])
    new = _boundary(*source, improve=True)
    assert mesh_digest([new]) == mesh_digest([_boundary(*source, improve=True)])
    # The original corner coordinates survive. Only the redundant edge
    # point on the tetrahedron may disappear. Check before GLB rounding.
    required = source[0] if boundary is _pyramid else source[0][:-1]
    assert set(map(tuple, new.points[new.faces[:, 0]])) == set(map(tuple, required))
    old_volume, old_areas = _measures(old)
    volume, areas = _measures(new)
    assert volume == pytest.approx(old_volume, rel=1e-13)
    assert areas == pytest.approx(old_areas, rel=1e-13)
    assert set(areas) == set(source[2])
    path = tmp_path / "surface.glb"
    palette = {k: ["5683a0", .39, .1] for k in new.finishes}
    path.write_bytes(solid_surfaces.export_glb([new], palette, tile_size=128))
    topology = stage_quality.check_topology(path, high_poly=True, require_closed=True)
    uv = stage_quality.check_uvs(path, platform="pc")
    assert all(t["passed"] for t in topology["checks"]), topology
    assert all(t["passed"] for t in uv["checks"]), uv
    assert uv["metrics"]["verifiedTiledSets"] == uv["metrics"]["textureSetCount"] > 0
    assert uv["metrics"]["overlapAreaPct"] == 0


@pytest.mark.parametrize("feature", ["seam", "ridge", "concave", "safe", "existing"])
def test_a_short_altitude_never_justifies_changing_a_feature(feature):
    points, triangles, names = _pyramid()
    if feature == "seam":
        names[1] = "tip"
    elif feature == "ridge":
        points[3, 2] = 1.e-6
    elif feature == "concave":
        points[2, 0] = -.5
        points[3, 0] = -.8
    elif feature == "safe":
        points[2, 1] = .1
    elif feature == "existing":
        # On a tetrahedron the prospective diagonal already exists.
        triangles = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]])
        names = names[:4]
    old = points.copy(), triangles.copy(), names.copy()
    new = solid_ops._retessellate_cuts(points, triangles, names, 1e-5)
    for x, y in zip(old, new, strict=True):
        np.testing.assert_array_equal(x, y)


def test_versioned_cut_keeps_previous_masters_replayable(monkeypatch):
    operations = [["box", "body", 0, 0, 0, 100, 100, 100, {
        "difference": [["box", "rim", 0, 0, 0, 20, 130, 24]], "rim": "rim",
    }]]
    calls = []
    improve = solid_ops._retessellate_cuts

    def note(*args):
        calls.append(True)
        return improve(*args)

    monkeypatch.setattr(solid_ops, "_retessellate_cuts", note)
    previous = solid_model.construct(operations, [1, 1, 1], high_poly=True, construction_version=17)
    assert not calls
    current = solid_model.construct(operations, [1, 1, 1], high_poly=True, construction_version=18)
    assert calls == [True]
    assert mesh_digest(previous) == mesh_digest(current)
