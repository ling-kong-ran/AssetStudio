"""Collision stage: convexity, budget, containment and overshoot volume."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core_daemon import collider_decomp
from core_daemon.collider_decomp import build_model_colliders
from core_daemon.engine_lods import build_engine_lods
from core_daemon.stage_quality import check_collision

from stage_quality_helpers import box_part, failed_checks, make_box_mesh, write_glb_parts

# An L-bracket standing on y=0: a vertical post and a horizontal foot.
POST = ((0.16, 1.0, 0.3), (-0.42, 0.5, 0.0))
FOOT = ((0.84, 0.16, 0.3), (0.08, 0.08, 0.0))


def test_clipping_handles_mixed_triangle_orientations_and_preserves_area():
    def area(points, triangles):
        a, b, c = points[triangles].transpose(1, 0, 2)
        return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2

    points, triangles = make_box_mesh((1.0, 1.5, 0.5), (0.0, 0.0, 0.0))[:2]
    normal = np.array([1.0, -1.0, 1.0])
    left, right = collider_decomp._clip_triangles_by_plane(points, triangles, normal, 0.)
    assert left is not None and right is not None
    assert max(left[0] @ normal) <= 1e-7 and min(right[0] @ normal) >= -1e-7
    assert area(*left) + area(*right) == pytest.approx(area(points, triangles))


def _corners(box: tuple, scale: float = 1.0) -> np.ndarray:
    points = np.unique(make_box_mesh(*box)[0].astype(np.float64), axis=0)
    centre = points.mean(axis=0)
    return centre + (points - centre) * scale


def test_merges_reuse_unchanged_hulls_without_losing_equal_cost_pair_order(monkeypatch):
    # Every pair is a candidate at this size. Each update adds one new
    # cluster and only its own pair costs need computing from scratch.
    positions = [0, 25, 10, 13, 28, 3, 55, 52, 90]
    parts = [{"id": i, "hull_pts": _corners(((1, 1, 1), (x, 0, 0))), "hull_vol": 1.0}
             for i, x in enumerate(positions)]
    real = collider_decomp.ConvexHull
    calls = 0

    def calculate(points):
        nonlocal calls
        calls += 1
        return real(points)

    monkeypatch.setattr(collider_decomp, "ConvexHull", calculate)
    groups = collider_decomp._cluster_components_split(parts, max_clusters=5)
    assert [[p["id"] for p in group] for group in groups] == [[0, 5], [1, 4], [2, 3], [6, 7], [8]]
    n = len(parts)
    # One recomputation per selected pair can recover its hull from a cached scalar.
    assert calls <= n * (n - 1) // 2 + sum(range(4, n - 1)) + (n - 5)


def _convex(*pieces: np.ndarray) -> list[dict]:
    return [{"name": f"Col_{i}", "type": "convex", "points": points.tolist()} for i, points in enumerate(pieces)]


def _concave() -> list[dict]:
    """The same bracket as one closed L-shaped prism."""
    outline = [(-0.5, 0.0), (0.5, 0.0), (0.5, 0.16), (-0.34, 0.16), (-0.34, 1.0), (-0.5, 1.0)]
    points = [[x, y, z] for z in (-0.15, 0.15) for x, y in outline]
    faces = [(6, 6 + i, 7 + i) for i in range(1, 5)] + [(0, i + 1, i) for i in range(1, 5)]
    for i in range(6):
        j = (i + 1) % 6
        faces += [(i, j, j + 6), (i, j + 6, i + 6)]
    return [{"name": "Concave", "type": "mesh", "points": points, "faces": faces}]


def _sphere(count: int, radius: float) -> np.ndarray:
    """Fibonacci sphere around the middle of the bracket."""
    y = 1.0 - np.arange(count) / (count - 1) * 2.0
    angle = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(count)
    ring = np.sqrt(1.0 - y * y)
    return np.column_stack([np.cos(angle) * ring, y, np.sin(angle) * ring]) * radius + [0.0, 0.5, 0.0]


@pytest.mark.parametrize(
    "colliders, defect",
    [
        pytest.param(_convex(_corners(POST), _corners(FOOT)), None, id="tight_convex_pieces"),
        pytest.param(_convex(np.vstack([_corners(POST), _corners(FOOT)])), "overshoot_volume", id="one_hull_over_the_gap"),
        pytest.param(_concave(), "convex_pieces", id="concave_piece"),
        pytest.param(_convex(_corners(POST, 0.6), _corners(FOOT, 0.6)), "visual_containment", id="model_sticks_out"),
        pytest.param(_convex(_sphere(120, 0.9)), "piece_and_vertex_budget", id="too_many_vertices"),
    ],
)
def test_collision_check_reports_the_planted_defect(tmp_path: Path, colliders: list[dict], defect: str | None) -> None:
    glb = write_glb_parts(tmp_path / "bracket.glb", [box_part("Post", *POST), box_part("Foot", *FOOT)])
    failed = failed_checks(check_collision(glb, colliders))
    assert defect in failed if defect else not failed


def _make_welded_doorway_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Single watertight connected mesh: rectangular archway/doorway frame with a large open window.

    Outer 1.2w x 1.4h x 0.2d, inner opening 0.8w x 1.0h -> solid vol = 0.176 m^3,
    single-hull vol = 0.336 m^3 (~91% overshoot).
    """
    import manifold3d as md

    outer = md.Manifold.cube([1.2, 1.4, 0.2], center=True).translate([0.0, 0.7, 0.0])
    hole = md.Manifold.cube([0.8, 1.0, 0.4], center=True).translate([0.0, 0.7, 0.0])
    frame = outer - hole
    m = frame.to_mesh()
    return np.asarray(m.vert_properties[:, :3], dtype=np.float32), np.asarray(m.tri_verts, dtype=np.uint32)


def test_collider_decomposition_opens_a_welded_doorway_within_the_piece_budget(tmp_path: Path) -> None:
    points, faces = _make_welded_doorway_mesh()
    glb = write_glb_parts(tmp_path / "doorway.glb", [{"name": "Doorway", "positions": points, "faces": faces}])
    engine = build_engine_lods(glb, tmp_path / "doorway", budget=2000)
    quality = engine["collisionQuality"]
    assert quality["passed"] is True, quality["defects"]
    assert len(engine["colliders"]) >= 3
    assert quality["metrics"]["overshootPct"] <= 60.0 and quality["metrics"]["maxProtrusionMeters"] <= 1e-3
    assert engine["colliderDecomposition"]["decomposedParts"] == ["Doorway"]
    assert any("Doorway" in w and "溢出体积" in w for w in engine["warnings"])

    def decompose(max_pieces: int) -> tuple[list, dict]:
        part = {"nodeIndex": 0, "name": "Doorway", "localPoints": points.astype(np.float64),
                "faces": faces.astype(np.int64), "worldMatrix": np.eye(4)}
        return build_model_colliders([part], thresholds={"maxPieces": max_pieces, "maxOvershootVolumeRatio": 0.10})

    pieces, summary = decompose(12)
    assert len(pieces) <= 12 and summary["withinLimit"] is True and summary["overshootPct"] <= 10.0
    # A budget too small to clear the opening is respected, and the rest is reported.
    pieces, summary = decompose(2)
    assert len(pieces) <= 2 and summary["withinLimit"] is False and summary["overshootPct"] > 10.0


def test_disconnected_pieces_of_one_node_get_their_own_colliders(tmp_path: Path) -> None:
    bars = [
        make_box_mesh((1.2, 0.15, 0.2), (0.0, 0.075, 0.0)),
        make_box_mesh((1.2, 0.15, 0.2), (0.0, 1.325, 0.0)),
        make_box_mesh((0.15, 1.08, 0.2), (-0.525, 0.7, 0.0)),
        make_box_mesh((0.15, 1.08, 0.2), (0.525, 0.7, 0.0)),
    ]
    faces = np.vstack([bar[1] + i * len(bars[0][0]) for i, bar in enumerate(bars)])
    glb = write_glb_parts(
        tmp_path / "frame.glb", [{"name": "Frame", "positions": np.vstack([bar[0] for bar in bars]), "faces": faces}]
    )
    engine = build_engine_lods(glb, tmp_path / "frame", budget=2000)
    quality = engine["collisionQuality"]
    assert len(engine["colliders"]) == 4
    assert quality["passed"] is True, quality["defects"]
    assert quality["metrics"]["overshootPct"] < 5.0
