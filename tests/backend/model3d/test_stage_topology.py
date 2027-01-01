"""Topology: defects found, repaired before delivery, or refused with the part and the defect named."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core_daemon import delivery_diagnostics as diagnostics
from core_daemon.delivery_audit import audit_delivery
from core_daemon.game_asset import _check_geometry, build_game_asset
from core_daemon.geometry_repair import repair_glb_geometry
from core_daemon.stage_quality import _analyze_part_topology, check_scale_and_pivots, check_topology
from core_daemon.store import Problem, Store

from stage_quality_helpers import failed_checks, make_box_mesh, write_glb_parts


def _unit_cube_indexed() -> tuple[np.ndarray, np.ndarray]:
    """8-vertex closed unit cube grounded at y=0, outward CCW winding (12 tris)."""
    pts = np.array([
        [-0.5, 0.0, -0.5],  # 0
        [0.5, 0.0, -0.5],   # 1
        [0.5, 0.0, 0.5],    # 2
        [-0.5, 0.0, 0.5],   # 3
        [-0.5, 1.0, -0.5],  # 4
        [0.5, 1.0, -0.5],   # 5
        [0.5, 1.0, 0.5],    # 6
        [-0.5, 1.0, 0.5],   # 7
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # -Y bottom
        [4, 6, 5], [4, 7, 6],  # +Y top
        [3, 2, 6], [3, 6, 7],  # +Z front
        [1, 0, 4], [1, 4, 5],  # -Z back
        [2, 1, 5], [2, 5, 6],  # +X right
        [0, 3, 7], [0, 7, 4],  # -X left
    ], dtype=np.uint32)
    return pts, faces


CUBE, FACES = _unit_cube_indexed()
FRONT = [3, 2, 6]
PARTITION = [[0, 2, 6], [0, 6, 4]]  # diagonal wall inside the cube
FIN = [0.95, 0.5, 0.85]


def _more(points=(), faces=()) -> dict:
    """The cube with extra vertices and faces."""
    return {
        "positions": np.vstack([CUBE, np.reshape(np.float32(points), (-1, 3))]),
        "faces": np.vstack([FACES, np.reshape(np.uint32(faces), (-1, 3))]),
    }


def _turned_front() -> dict:
    faces = FACES.copy()
    faces[4] = [3, 6, 2]
    return {"positions": CUBE, "faces": faces}


def _dense_box() -> dict:
    points, faces, _, _ = make_box_mesh((1.0, 1.0, 1.0), (0.0, 0.5, 0.0), subdiv=15)
    return {"positions": points, "faces": faces}


@pytest.mark.parametrize(
    "part, options, check, metric",
    [
        pytest.param({"positions": CUBE, "faces": np.delete(FACES, 3, axis=0)}, {}, "closed_watertight", "boundaryEdges", id="hole"),
        pytest.param(_more(FIN, [2, 6, 8]), {"require_closed": False}, "non_manifold_edges", "nonManifoldEdges", id="fin"),
        pytest.param(_more(faces=PARTITION), {}, "interior_faces", "interiorFaces", id="inner_wall"),
        pytest.param(_more(faces=FRONT), {}, "duplicate_faces", "duplicateFaces", id="duplicate_face"),
        pytest.param(_more([0.0, 1.0, 0.5], [7, 6, 8]), {}, "degenerate_faces", "degenerateFaces", id="sliver"),
        pytest.param(_turned_front(), {}, "outward_normals", "inwardFaces", id="inward_face"),
        pytest.param({**_more(), "mesh_extras": {"ngonCount": 2}}, {"polygon_face_sizes": [4, 4, 4, 4, 5, 6]}, "no_ngons", "ngonFaces", id="ngon"),
        pytest.param(_dense_box(), {}, "triangle_budget", "triangles", id="over_budget"),
    ],
)
def test_topology_check_reports_the_planted_defect(tmp_path: Path, part: dict, options: dict, check: str, metric: str) -> None:
    glb = write_glb_parts(tmp_path / "part.glb", [{"name": "Part", **part}])
    report = check_topology(glb, **{"category": "small_prop", "platform": "pc", "require_closed": True, **options})
    assert check in failed_checks(report)
    assert report["metrics"][metric] > 0


def test_clean_mesh_has_no_topology_defects(tmp_path: Path) -> None:
    glb = write_glb_parts(tmp_path / "part.glb", [{"name": "Part", **_more()}])
    report = check_topology(glb, category="small_prop", platform="pc", require_closed=True)
    assert not failed_checks(report) and report["defects"] == []


def _beside(shift) -> dict:
    return _more(CUBE + np.float32(shift), FACES + len(CUBE))


def test_solids_that_touch_along_an_edge_are_no_defect(tmp_path: Path) -> None:
    glb = write_glb_parts(tmp_path / "part.glb", [{"name": "Part", **_beside([1, 1, 0])}])
    report = check_topology(glb, category="small_prop", platform="pc", require_closed=True)
    topology = report["metrics"]
    assert not failed_checks(report) and topology["interiorFaces"] == topology["nonManifoldEdges"] == 0


def test_a_wall_or_a_fin_beside_a_touching_solid_is_still_found(tmp_path: Path) -> None:
    both = _beside([1, 1, 0])
    wall = {**both, "faces": np.vstack([both["faces"], np.uint32(PARTITION)])}
    fin = {"positions": np.vstack([both["positions"], np.float32([FIN])]), "faces": np.vstack([both["faces"], np.uint32([[2, 6, 16]])])}
    for part, check in ((wall, "interior_faces"), (fin, "non_manifold_edges")):
        glb = write_glb_parts(tmp_path / f"{check}.glb", [{"name": "Part", **part}])
        report = check_topology(glb, category="small_prop", platform="pc", require_closed=False)
        assert check in failed_checks(report)


def test_closed_winding_reuses_welds_and_keeps_shells_separate(monkeypatch):
    pts, faces = _unit_cube_indexed()
    # Opposite winding in components sharing just one corner. Reindex all
    # corners independently as an exporter does for UV and normal seams.
    pts = np.vstack([pts, pts + np.ptp(pts, axis=0)])
    faces = np.vstack([faces, faces[:, ::-1] + len(pts)//2])
    pts = pts[faces.ravel()].astype(np.float64)
    faces = np.arange(len(pts)).reshape(-1,3)
    old = diagnostics._check_face_orientation
    calls = []

    def track(*args):
        calls.append(1)
        return old(*args)
    monkeypatch.setattr(diagnostics, "_check_face_orientation", track)
    for k in range(2):
        expected, closed = old(pts, faces, None)
        result = _analyze_part_topology(pts, faces, None)
        np.testing.assert_array_equal(result["inwardMask"], expected)
        assert result["isClosed"] == closed
        assert len(calls)==k
        faces[0] = faces[0,::-1]


def test_product_pipeline_blocks_duplicate_faces(tmp_path: Path) -> None:
    report = audit_delivery(write_glb_parts(tmp_path / "dup.glb", [{"name": "Part", **_more(faces=FRONT)}]))
    assert report["topology"]["metrics"]["duplicateFaces"] == 1
    assert any("拓扑检查" in w for w in report["warnings"])
    with pytest.raises(Problem) as error:
        _check_geometry(report, report)
    assert error.value.status == 422
    assert "Part" in str(error.value) and "duplicate" in str(error.value)


# A second copy of vertex 6 within the merge distance.
NEAR = [0.50005, 1.0, 0.5]


@pytest.mark.parametrize(
    "part, repair, notice",
    [
        pytest.param(_more(faces=FRONT), "remove_duplicate_faces", "重复", id="duplicate_face"),
        pytest.param(_more(faces=PARTITION), "remove_interior_faces", "内部面", id="inner_wall"),
        pytest.param(_more(NEAR, [3, 2, 8]), "merge_vertices", "合并", id="near_duplicate_vertex"),
        pytest.param({**_more(), "translation": [0.2, 0.0, -0.1], "scale": [2.0, 0.5, 1.5]}, "apply_node_scale", "缩放", id="node_scale"),
        pytest.param({**_more(), "scale": [-1.0, 1.0, 1.0]}, "apply_node_scale", "缩放", id="reflection"),
    ],
)
def test_repairable_defects_are_fixed_and_reported_on_delivery(tmp_path: Path, part: dict, repair: str, notice: str) -> None:
    source = write_glb_parts(tmp_path / "source.glb", [{"name": "Box", **part}])
    result = build_game_asset(Store(tmp_path / "store"), source_glb_path=str(source), budget=2000)
    assert any(r["type"] == repair and r["part"] == "Box" for r in result["repairs"])
    assert any("Box" in w and notice in w for w in result["warnings"])
    assert not failed_checks(check_topology(result["path"], category="small_prop", require_closed=True))
    scale = check_scale_and_pivots(result["path"])
    assert not failed_checks(scale)
    # The look does not change: the box keeps its world size.
    assert np.allclose(scale["metrics"]["size"], np.abs(part.get("scale", [1.0, 1.0, 1.0])), atol=1e-3)


def test_open_crack_within_the_merge_distance_heals(tmp_path: Path) -> None:
    part = _more(NEAR)
    part["faces"][4] = [3, 2, 8]
    source = write_glb_parts(tmp_path / "crack.glb", [{"name": "CrackBox", **part}])
    repaired = tmp_path / "repaired.glb"
    result = repair_glb_geometry(source, repaired)
    assert result["repaired"] is True
    assert any(r["type"] == "merge_vertices" and r["part"] == "CrackBox" for r in result["repairs"])
    assert not failed_checks(check_topology(repaired, category="small_prop", require_closed=True))


def test_triangles_near_a_bend_are_the_same_as_when_every_pair_is_compared() -> None:
    rng = np.random.default_rng(3)
    for case in range(40):
        count, radius = int(rng.integers(1, 700)), float(rng.choice([0.05, 0.15, 0.5, 3.0]))
        centres = rng.random((count, 3)) * [1, 1, (0, 0.02, 1)[case % 3]]
        if case % 4 == 0:
            centres = np.rint(centres * 20) / 20  # some pairs lie exactly on the radius
        flat = np.where(rng.random((count, 1)) < 0.03, [1.0, 0, 0], [0, 0, 1.0])
        normals = flat if case % 2 else centres - 0.5
        normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        asked = rng.random(count) < 0.7
        apart = centres[:, None] - centres[None]
        near = np.einsum("abi,abi->ab", apart, apart) < radius * radius
        wanted = asked & (near & (np.einsum("ai,bi->ab", normals, normals) < 0.96)).any(axis=1)
        assert np.array_equal(diagnostics._near_angled(centres, normals, asked, radius, 0.96), wanted)


def test_unrepairable_defect_is_refused_naming_part_and_defect(tmp_path: Path) -> None:
    source = write_glb_parts(tmp_path / "fin.glb", [{"name": "FinPart", **_more(FIN, [2, 6, 8])}])
    with pytest.raises(Problem) as error:
        build_game_asset(Store(tmp_path / "store"), source_glb_path=str(source), budget=2000)
    assert error.value.status == 422
    assert "FinPart" in str(error.value) and "non-manifold" in str(error.value)
