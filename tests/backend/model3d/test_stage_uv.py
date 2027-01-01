"""UVs: overlap, mapping, stretch, texel density, padding, packing and seams."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core_daemon.delivery_audit import audit_delivery
from core_daemon.delivery_diagnostics import _WIDE_PIXELS, _rasterize_uv_triangles
from core_daemon.stage_quality import check_uvs

from stage_quality_helpers import failed_checks, make_box_mesh, make_checker_png, write_glb_parts


@pytest.fixture
def uv_graph():
    class Vertex:
        def __init__(self, index):
            self.index = index
            self.link_edges = []

    class Edge:
        def __init__(self, index, a, b, length=1):
            self.index = index
            self.verts = (a, b)
            self.length = length
            for vertex in self.verts:
                vertex.link_edges.append(self)

        def other_vert(self, vertex):
            return self.verts[1] if vertex is self.verts[0] else self.verts[0]

    return Vertex, Edge


def test_multiple_uv_boundaries_use_one_weighted_traversal_and_keep_prior_cuts(uv_graph):
    from core_daemon.scripts.studio_uv import _boundary_paths

    Vertex, Edge = uv_graph
    vertices = [Vertex(i) for i in range(201)]
    chain = {Edge(i, vertices[i], vertices[i + 1], 1) for i in range(len(vertices) - 1)}
    long = Edge(201, vertices[0], vertices[-1], 400)
    blocked = Edge(202, vertices[0], vertices[-1], 0.1)
    permitted = chain | {long}
    calls = []

    def weight(edge):
        calls.append(edge)
        return edge.length

    groups = [[v] for v in vertices[::4]]
    assert _boundary_paths(groups, permitted, weight) == chain
    assert blocked not in calls and len(calls) <= 2 * len(permitted)
    assert _boundary_paths(groups[::-1], permitted, weight) == chain
    assert _boundary_paths([groups[0], groups[-1]], permitted | {blocked}, weight) == {blocked}
    assert _boundary_paths([groups[0], groups[-1]], permitted, weight) == chain
    with pytest.raises(ValueError, match="disconnected"):
        _boundary_paths(groups, chain - {next(iter(chain))}, weight)


def test_shared_uv_paths_trace_each_branch_to_its_own_boundary(uv_graph):
    from core_daemon.scripts.studio_uv import _boundary_paths

    Vertex, Edge = uv_graph
    points = [Vertex(i) for i in range(7)]
    edges = {Edge(i, points[a], points[b]) for i, (a, b) in enumerate([(0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (5, 6)])}
    groups = [[points[i]] for i in (0, 3, 4, 6)]
    assert _boundary_paths(groups, edges, lambda _: 1) == edges


def _clean_box_uv(side_m: float = 0.6, pad: float = 0.025) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """6-face cube packed neatly in a 3x2 grid with uniform density, ~48% coverage, generous padding, 0 flat seams."""
    pts, faces, norms, uvs = make_box_mesh((side_m, side_m, side_m), (0.0, side_m * 0.5, 0.0))
    # Re-pack 6 faces into 3x2 cells of size (0.28 x 0.28) each -> 6 * 0.0784 = 47.0% packing, padding >= 0.04 (~82px@2048)
    cell_w, cell_h = 1.0 / 3.0, 1.0 / 2.0
    side_uv = 0.28
    new_uvs = np.zeros_like(uvs)
    for fi in range(6):
        col, row = fi % 3, fi // 3
        u0 = col * cell_w + (cell_w - side_uv) * 0.5
        v0 = row * cell_h + (cell_h - side_uv) * 0.5
        # Each face has 4 verts in order (0,0), (1,0), (0,1), (1,1)
        b = fi * 4
        new_uvs[b + 0] = [u0, v0]
        new_uvs[b + 1] = [u0 + side_uv, v0]
        new_uvs[b + 2] = [u0, v0 + side_uv]
        new_uvs[b + 3] = [u0 + side_uv, v0 + side_uv]
    return pts, faces, norms, new_uvs


def _cube_glb(path: Path, points, faces, normals, uvs) -> Path:
    # At 2048 px the clean layout has about 956 px/m, close to the PC target.
    return write_glb_parts(
        path, [{"name": "Cube", "positions": points, "faces": faces, "normals": normals, "uvs": uvs}],
        images_png=[make_checker_png(2048, tiles=32)],
    )


def _rescaled(faces: tuple[int, ...], factor: tuple[float, float]) -> tuple:
    """The clean cube with some of its islands scaled about their centre."""
    points, triangles, normals, uvs = _clean_box_uv(0.6)
    for face in faces:
        island = uvs[face * 4 : face * 4 + 4]
        island[:] = island.mean(axis=0) + (island - island.mean(axis=0)) * factor
    return points, triangles, normals, uvs


def _overlapping() -> tuple:
    points, faces, normals, uvs = _clean_box_uv(0.6)
    uvs[4:8] = uvs[0:4]
    return points, faces, normals, uvs


def _badly_unwrapped() -> tuple:
    """One face without UV area, tiny islands one pixel apart, and seams across flat faces."""
    points, faces, normals, uvs = make_box_mesh((0.6, 0.6, 0.6), (0.0, 0.3, 0.0), subdiv=2)
    uvs = uvs * 0.35 + 0.05
    uvs[5 * 9 :] = [0.5, 0.5]
    uvs[9:18, 0] -= uvs[9:18, 0].min() - uvs[:9, 0].max() - 0.0005
    corners = faces.ravel()
    uvs = uvs[corners]
    for face in range(4):
        for triangle in (2, 3, 6, 7):
            start = (face * 8 + triangle) * 3
            uvs[start : start + 3, 0] += 0.22
    return points[corners], np.arange(len(corners), dtype=np.uint32).reshape(-1, 3), normals[corners], uvs


@pytest.mark.parametrize(
    "cube, defects",
    [
        pytest.param(_clean_box_uv(0.6), set(), id="uniform_atlas"),
        pytest.param(_overlapping(), {"no_overlap"}, id="islands_overlap"),
        pytest.param(_rescaled((0, 2), (1 / 6, 1.0)), {"angle_stretch"}, id="islands_squashed"),
        pytest.param(_rescaled((0, 1, 2), (0.25, 0.25)), {"texel_density_uniformity", "area_distortion"}, id="uneven_density"),
        pytest.param(
            _badly_unwrapped(), {"every_face_mapped", "island_padding"},
            id="unmapped_tight_and_cut",
        ),
    ],
)
def test_uv_check_reports_the_planted_defect(tmp_path: Path, cube: tuple, defects: set[str]) -> None:
    failed = failed_checks(check_uvs(_cube_glb(tmp_path / "cube.glb", *cube), platform="pc"))
    assert defects <= failed and bool(defects) == bool(failed)


def test_wasted_space_and_seams_in_sight_are_said_but_refuse_nothing(tmp_path: Path) -> None:
    bad = check_uvs(_cube_glb(tmp_path / "bad.glb", *_badly_unwrapped()), platform="pc")
    poor = {c["name"] for c in bad["checks"] if c.get("advisory") and not c["passed"]}
    assert poor == {"packing_efficiency", "seam_placement"} and len(bad["warnings"]) == 2
    assert not any(name in text for name in poor for text in bad["defects"]) and bad["defects"]


def test_product_delivery_audit_includes_uv_quality(tmp_path: Path) -> None:
    report = audit_delivery(_cube_glb(tmp_path / "overlap.glb", *_overlapping()))
    assert report["uvQuality"]["passed"] is False
    assert any("UV 质量检查" in w for w in report["warnings"])


def test_uv_raster_matches_a_face_by_face_count():
    """Large faces are tested on a grid of their own and small ones packed together; neither may change the result."""
    size, rng = 96, np.random.default_rng(11)
    centre = rng.random((60, 1, 2)) * 1.4 - 0.2
    tris = centre + rng.normal(size=(60, 3, 2)) * rng.choice([0.02, 0.1, 0.6], size=(60, 1, 1))
    tris[40:] = tris[:20]  # copies lie exactly on top of each other
    values = rng.random(60).astype(np.float32)
    flat = rng.random(60) > 0.5
    groups = rng.integers(-1, 3, 60).astype(np.int32)
    box = np.clip(np.floor(tris * size - 0.5).max(1) + 1, 0, size) - np.clip(np.ceil(tris * size - 0.5).min(1), 0, size)
    boxes = np.maximum(box, 0).prod(1)
    assert boxes.max() > _WIDE_PIXELS > np.median(boxes), "both paths have to run"

    x, y = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    first = np.full((size, size), -1)
    scalar = np.zeros((size, size), np.float32)
    shared, accidental, planar = (np.zeros((size, size), bool) for _ in range(3))
    for i, (a, b, c) in enumerate(tris * size):
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        p = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / det
        q = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / det
        inside = (p > 1e-4) & (q > 1e-4) & (1.0 - p - q > 1e-4)
        again = inside & (first >= 0)
        same = again & (groups[i] >= 0) & (groups[first] == groups[i])
        shared |= same
        accidental |= again & ~same
        first[inside & (first < 0)] = i
        scalar[inside] = values[i]
        planar |= inside & flat[i]

    got = _rasterize_uv_triangles(tris, size, values=values, group_ids=groups, flat_mask=flat)
    expected = {"coverage": first >= 0, "overlap_accidental": accidental, "overlap_shared": shared,
                "scalar_map": scalar, "flat_interior": planar}
    assert got.keys() == expected.keys() and all(e.any() for e in expected.values())
    for name, page in expected.items():
        assert np.array_equal(got[name], page), name
