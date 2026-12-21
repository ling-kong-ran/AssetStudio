"""Stage 2 quality tests & sheet: Topology defect checks and color-coded overlays."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pytest

from core_daemon.delivery_audit import audit_delivery
from core_daemon.game_asset import _check_geometry, build_game_asset
from core_daemon.geometry_repair import repair_glb_geometry
from core_daemon.stage_quality import _analyze_part_topology, check_scale_and_pivots, check_topology, load_stage_thresholds
from core_daemon.store import Problem, Store

from stage_quality_helpers import (
    REAL_MODELS,
    SHEETS_DIR,
    compose_contact_sheet,
    load_glb_world_parts,
    make_box_mesh,
    render_shaded_tile,
    save_sheet_jpg,
    write_glb_parts,
)

SHEET_PATH = SHEETS_DIR / "topology.jpg"

DEFECT_COLORS = {
    "inward": (238, 56, 56),        # Red
    "non_manifold": (246, 148, 36), # Orange
    "boundary": (48, 206, 232),     # Cyan
    "interior": (224, 64, 214),     # Magenta
    "duplicate": (244, 224, 52),    # Yellow
    "degenerate": (120, 238, 72),   # Lime
    "ngon": (156, 102, 248),        # Purple
    "clean": (132, 142, 158),       # Neutral slate
}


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


def _build_fixtures(tmp_dir: Path) -> list[dict[str, Any]]:
    """Build 1 clean fixture + 8 single-defect fixtures where the planted defect is known."""
    pts, faces = _unit_cube_indexed()
    fixtures: list[dict[str, Any]] = []

    def add(
        fid: str,
        label: str,
        p: np.ndarray,
        f: np.ndarray,
        *,
        category: str = "small_prop",
        mesh_extras: dict[str, Any] | None = None,
        polygon_face_sizes: list[int] | None = None,
        expect_pass: bool = False,
        expect_failed: list[str] | None = None,
        require_closed: bool = True,
    ) -> None:
        glb = write_glb_parts(
            tmp_dir / f"{fid}.glb",
            [{"name": "Part", "positions": p, "faces": f, "mesh_extras": mesh_extras}],
        )
        fixtures.append({
            "id": fid,
            "label": label,
            "path": glb,
            "category": category,
            "polygon_face_sizes": polygon_face_sizes,
            "require_closed": require_closed,
            "expect_pass": expect_pass,
            "expect_failed": expect_failed or [],
        })

    # 1. Clean mesh
    add("clean_cube", "Clean: Watertight Cube", pts, faces, expect_pass=True)

    # 2. Open hole (remove one top triangle)
    add(
        "defect_open_hole",
        "Defect: Open Hole (1 tri missing)",
        pts,
        np.delete(faces, 3, axis=0),
        expect_failed=["closed_watertight"],
    )

    # 3. Non-manifold edge (fin triangle sticking out of edge (2, 6))
    pts_nm = np.vstack([pts, np.array([[0.95, 0.5, 0.85]], dtype=np.float32)])
    faces_nm = np.vstack([faces, np.array([[2, 6, 8]], dtype=np.uint32)])
    add(
        "defect_non_manifold",
        "Defect: Non-Manifold Fin Edge",
        pts_nm,
        faces_nm,
        require_closed=False,
        expect_failed=["non_manifold_edges"],
    )

    # 4. Interior partition face (diagonal wall inside cube spanning verts 0-2-6-4)
    # Wait: edges (0,4) and (2,6) are existing cube edges; edges (0,2) and (4,6) are ALREADY diagonals of bottom & top!
    # So all 4 outer edges of quad (0,2,6,4) lie on existing cube edges -> valence 3!
    faces_int = np.vstack([faces, np.array([[0, 2, 6], [0, 6, 4]], dtype=np.uint32)])
    add(
        "defect_interior_face",
        "Defect: Interior Partition Wall",
        pts,
        faces_int,
        expect_failed=["interior_faces"],
    )

    # 5. Duplicate face (duplicate front triangle [3, 2, 6])
    faces_dup = np.vstack([faces, np.array([[3, 2, 6]], dtype=np.uint32)])
    add(
        "defect_duplicate_face",
        "Defect: Duplicate Face",
        pts,
        faces_dup,
        expect_failed=["duplicate_faces"],
    )

    # 6. Degenerate sliver triangle (collinear vertices on front top edge)
    pts_deg = np.vstack([pts, np.array([[0.0, 1.0, 0.5]], dtype=np.float32)])
    faces_deg = np.vstack([faces, np.array([[7, 6, 8]], dtype=np.uint32)])
    add(
        "defect_degenerate_face",
        "Defect: Degenerate Sliver Face",
        pts_deg,
        faces_deg,
        expect_failed=["degenerate_faces"],
    )

    # 7. Inward normal (flip winding of front face triangle [3, 2, 6] -> [3, 6, 2])
    faces_inw = faces.copy()
    faces_inw[4] = [3, 6, 2]
    add(
        "defect_inward_normal",
        "Defect: Inward Flipped Normal",
        pts,
        faces_inw,
        expect_failed=["outward_normals"],
    )

    # 8. N-gon present in pre-export polygon mesh (2 pentagons/hexagons)
    add(
        "defect_ngon",
        "Defect: N-gon Faces (5/6-gon)",
        pts,
        faces,
        mesh_extras={"ngonCount": 2},
        polygon_face_sizes=[4, 4, 4, 4, 5, 6],
        expect_failed=["no_ngons"],
    )

    # 9. Over triangle budget (subdiv=15 box -> 6 * 15 * 15 * 2 = 2700 tris > 2000 small_prop PC)
    hi_p, hi_f, _, _ = make_box_mesh((1.0, 1.0, 1.0), (0.0, 0.5, 0.0), subdiv=15)
    add(
        "defect_over_budget",
        "Defect: Over Budget (2700>2000)",
        hi_p,
        hi_f,
        category="small_prop",
        expect_failed=["triangle_budget"],
    )

    return fixtures


def _render_topology_overlay_tile(
    glb_path: Path,
    *,
    is_ngon_defect: bool = False,
    width: int = 310,
    height: int = 230,
) -> Any:
    """Render a mesh with color-coded topology defect overlays (faces + boundary/non-manifold edges)."""
    parts = load_glb_world_parts(glb_path)
    meshes = []
    lines = []

    for part in parts:
        pts = part["points"]
        faces = part["faces"]
        topo = _analyze_part_topology(pts, faces, None)
        colors = np.broadcast_to(np.array(DEFECT_COLORS["clean"], dtype=np.uint8), (len(faces), 3)).copy()
        if is_ngon_defect and len(faces) >= 4:
            colors[4:6] = DEFECT_COLORS["ngon"]
        if topo["inwardMask"].any():
            colors[topo["inwardMask"]] = DEFECT_COLORS["inward"]
        if topo["interiorMask"].any():
            colors[topo["interiorMask"]] = DEFECT_COLORS["interior"]
        if topo["duplicateMask"].any():
            colors[topo["duplicateMask"]] = DEFECT_COLORS["duplicate"]
        if topo["degenerateMask"].any():
            colors[topo["degenerateMask"]] = DEFECT_COLORS["degenerate"]
            # Draw degenerate edges visibly so zero-area slivers show up on the tile!
            for tri in faces[topo["degenerateMask"]][:40]:
                lines.append((pts[tri[0]], pts[tri[1]], DEFECT_COLORS["degenerate"], 3))
                lines.append((pts[tri[1]], pts[tri[2]], DEFECT_COLORS["degenerate"], 3))
        meshes.append((pts, faces, colors))

        wpts = topo["weldedPoints"]
        # Draw boundary edges in cyan and non-manifold edges in thick orange (capped for readability)
        for u, v in topo["boundaryEdges"][:1200]:
            lines.append((wpts[u], wpts[v], DEFECT_COLORS["boundary"], 2))
        for u, v in topo["nonManifoldEdges"][:1200]:
            lines.append((wpts[u], wpts[v], DEFECT_COLORS["non_manifold"], 3))
        # Highlight interior faces with outline too so internal partition walls are visible through outer shell
        if topo["interiorMask"].any():
            for tri in faces[topo["interiorMask"]][:200]:
                lines.append((pts[tri[0]], pts[tri[1]], DEFECT_COLORS["interior"], 2))
                lines.append((pts[tri[1]], pts[tri[2]], DEFECT_COLORS["interior"], 2))
                lines.append((pts[tri[2]], pts[tri[0]], DEFECT_COLORS["interior"], 2))

    return render_shaded_tile(meshes, width, height, azimuth_deg=34.0, elevation_deg=22.0, lines=lines)


def run_stage_topology(sheet_path: Path | None = SHEET_PATH) -> dict[str, Any]:
    tiles = []
    results: dict[str, Any] = {"stage": "topology", "fixtures": {}, "real": {}}

    with TemporaryDirectory() as tmp:
        fixtures = _build_fixtures(Path(tmp))
        for fx in fixtures:
            rep = check_topology(
                fx["path"],
                category=fx["category"],
                platform="pc",
                require_closed=fx["require_closed"],
                polygon_face_sizes=fx["polygon_face_sizes"],
            )
            results["fixtures"][fx["id"]] = rep
            if sheet_path is not None:
                m = rep["metrics"]
                line = (
                    f"T={m['triangles']}/{m['triangleBudget']} b={m['boundaryEdges']} "
                    f"nm={m['nonManifoldEdges']} in={m['interiorFaces']} dp={m['duplicateFaces']} "
                    f"dg={m['degenerateFaces']} iw={m['inwardFaces']} ng={m['ngonFaces']}"
                )
                tiles.append((
                    _render_topology_overlay_tile(fx["path"], is_ngon_defect=(fx["id"] == "defect_ngon")),
                    fx["label"],
                    line,
                    rep["passed"],
                ))

        for name, info in REAL_MODELS.items():
            p = info["path"]
            if not p.is_file():
                continue
            rep = check_topology(p, category=info["category"], platform=info["platform"], require_closed=True)
            results["real"][name] = rep
            if sheet_path is not None:
                m = rep["metrics"]
                line = (
                    f"T={m['triangles']}/{m['triangleBudget']} b={m['boundaryEdges']} "
                    f"nm={m['nonManifoldEdges']} in={m['interiorFaces']} dp={m['duplicateFaces']} "
                    f"dg={m['degenerateFaces']} iw={m['inwardFaces']}"
                )
                tiles.append((
                    _render_topology_overlay_tile(p),
                    f"Real: {info['label']}",
                    line,
                    rep["passed"],
                ))

    if sheet_path is not None and tiles:
        cfg = load_stage_thresholds("topology")
        sheet = compose_contact_sheet(
            tiles,
            title="Stage 2: Topology Quality & Defect Overlays",
            subtitle=(
                f"Thresholds: nm<={cfg['maxNonManifoldEdges']}, bdy<={cfg['maxBoundaryEdgesWhenClosed']}, "
                f"int<={cfg['maxInteriorFaces']}, dup<={cfg['maxDuplicateFaces']}, deg<={cfg['maxDegenerateFaces']}, "
                f"inw<={cfg['maxInwardFaces']}, ngons<={cfg['maxNgonFaces']}, tris<=budget"
            ),
            cols=4,
            max_width=1280,
            footer_lines=[
                "Overlay Legend: RED=Inward Normal | ORANGE=Non-Manifold Edge | CYAN=Open Boundary Edge | "
                "MAGENTA=Interior Wall | YELLOW=Duplicate Face | LIME=Degenerate | PURPLE=N-gon"
            ],
        )
        save_sheet_jpg(sheet, sheet_path)
        results["sheetPath"] = str(sheet_path)

    return results


def test_closed_winding_reuses_welds_and_keeps_shells_separate(monkeypatch):
    from core_daemon import delivery_diagnostics as diagnostics
    from core_daemon import stage_quality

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
        result = stage_quality._analyze_part_topology(pts,faces,None)
        np.testing.assert_array_equal(result["inwardMask"], expected)
        assert result["isClosed"] == closed
        assert len(calls)==k
        faces[0] = faces[0,::-1]


@pytest.fixture(scope="module")
def topology_results(tmp_path_factory):
    sheet = tmp_path_factory.mktemp("topology") / "topology.jpg"
    res = run_stage_topology(sheet)
    assert sheet.is_file() and sheet.stat().st_size > 10_000
    return res


def test_stage_topology_single_defects_and_clean_mesh(topology_results):
    res = topology_results

    # Clean mesh reports zero defects
    clean = res["fixtures"]["clean_cube"]
    assert clean["passed"] is True, clean["defects"]
    assert clean["defects"] == []

    # Each planted defect fixture catches its exact defect!
    expected_map = {
        "defect_open_hole": ("closed_watertight", "boundaryEdges"),
        "defect_non_manifold": ("non_manifold_edges", "nonManifoldEdges"),
        "defect_interior_face": ("interior_faces", "interiorFaces"),
        "defect_duplicate_face": ("duplicate_faces", "duplicateFaces"),
        "defect_degenerate_face": ("degenerate_faces", "degenerateFaces"),
        "defect_inward_normal": ("outward_normals", "inwardFaces"),
        "defect_ngon": ("no_ngons", "ngonFaces"),
        "defect_over_budget": ("triangle_budget", None),
    }
    for fid, (chk_name, metric_key) in expected_map.items():
        rep = res["fixtures"][fid]
        assert rep["passed"] is False, f"{fid} should have failed"
        failed = {c["name"] for c in rep["checks"] if not c["passed"]}
        assert chk_name in failed, f"{fid} expected {chk_name} to fail, got {failed}"
        if metric_key:
            assert rep["metrics"][metric_key] > 0


@pytest.mark.parametrize("name", ["stall", "robot", "boombox"])
def test_stage_topology_real_model(name, topology_results):
    import os

    path = REAL_MODELS[name]["path"]
    if not path.is_file() and not os.environ.get("ASSET_STUDIO_STAGE_RUNS_DIR"):
        pytest.skip(f"Set ASSET_STUDIO_STAGE_RUNS_DIR to supply {path}")
    assert path.is_file(), path
    assert topology_results["real"][name]["checks"]


def test_product_pipeline_blocks_non_manifold_and_duplicate_faces(tmp_path: Path):
    """Verify delivery_audit exposes topology and game_asset._check_geometry blocks duplicate/non-manifold faces."""
    pts, faces = _unit_cube_indexed()
    dup_glb = write_glb_parts(
        tmp_path / "dup.glb",
        [{"name": "Part", "positions": pts, "faces": np.vstack([faces, [[3, 2, 6]]])}],
    )
    rep = audit_delivery(dup_glb)
    assert "topology" in rep
    assert rep["topology"]["metrics"]["duplicateFaces"] == 1
    assert any("拓扑检查" in w for w in rep["warnings"])

    with pytest.raises(Problem) as exc_info:
        _check_geometry(rep, rep)
    assert exc_info.value.status == 422
    assert "Part" in str(exc_info.value)
    assert "duplicate" in str(exc_info.value)


def test_repair_before_refusing_planted_defects_and_unrepairable(tmp_path: Path):
    """Each repairable planted defect is fixed without altering look and delivery proceeds with notices;
    unrepairable defects still refuse with 422 naming the part and defect."""
    pts, faces = _unit_cube_indexed()

    # 1. Duplicate face -> repaired & delivered
    dup_glb = write_glb_parts(
        tmp_path / "dup_box.glb",
        [{"name": "DupBox", "positions": pts, "faces": np.vstack([faces, [[3, 2, 6]]])}],
    )
    out_dup = build_game_asset(Store(tmp_path / "store_dup"), source_glb_path=str(dup_glb), budget=2000)
    assert any(r["type"] == "remove_duplicate_faces" and r["part"] == "DupBox" for r in out_dup["repairs"])
    assert any("DupBox" in w and "重复" in w for w in out_dup["warnings"])
    post_dup = check_topology(out_dup["path"], category="small_prop", require_closed=True)
    assert post_dup["passed"] is True, post_dup["defects"]

    # 2. Interior partition faces enclosed by closed shell -> repaired & delivered
    int_glb = write_glb_parts(
        tmp_path / "int_box.glb",
        [{"name": "IntWallBox", "positions": pts, "faces": np.vstack([faces, [[0, 2, 6], [0, 6, 4]]])}],
    )
    out_int = build_game_asset(Store(tmp_path / "store_int"), source_glb_path=str(int_glb), budget=2000)
    assert any(r["type"] == "remove_interior_faces" and r["part"] == "IntWallBox" for r in out_int["repairs"])
    assert any("IntWallBox" in w and "内部面" in w for w in out_int["warnings"])
    post_int = check_topology(out_int["path"], category="small_prop", require_closed=True)
    assert post_int["passed"] is True, post_int["defects"]

    # 3. Near-duplicate vertex within 1e-4m causing non-manifold edge -> merged & delivered
    # Duplicate vertex 6 at offset +5e-5m and add a face sharing edge (3, 2) with that near-coincident vertex
    pts_near = np.vstack([pts, np.array([[0.50005, 1.0, 0.5]], dtype=np.float32)])
    faces_near = np.vstack([faces, np.array([[3, 2, 8]], dtype=np.uint32)])
    near_glb = write_glb_parts(
        tmp_path / "near_box.glb",
        [{"name": "NearVertBox", "positions": pts_near, "faces": faces_near}],
    )
    out_near = build_game_asset(Store(tmp_path / "store_near"), source_glb_path=str(near_glb), budget=2000)
    assert any(r["type"] == "merge_vertices" and r["part"] == "NearVertBox" for r in out_near["repairs"])
    assert any("NearVertBox" in w and "合并" in w for w in out_near["warnings"])
    post_near = check_topology(out_near["path"], category="small_prop", require_closed=True)
    assert post_near["passed"] is True, post_near["defects"]

    # 3b. Small-distance open crack (boundary edges) also heals via repair_glb_geometry
    faces_crack = faces.copy()
    faces_crack[4] = [3, 2, 8]
    crack_glb = write_glb_parts(
        tmp_path / "crack_box.glb",
        [{"name": "CrackBox", "positions": pts_near, "faces": faces_crack}],
    )
    crack_out = tmp_path / "crack_repaired.glb"
    crack_res = repair_glb_geometry(crack_glb, crack_out)
    assert crack_res["repaired"] is True
    assert any(r["type"] == "merge_vertices" and r["part"] == "CrackBox" for r in crack_res["repairs"])
    assert check_topology(crack_out, category="small_prop", require_closed=True)["passed"] is True

    # 4a. Non-unit positive node scale -> applied & delivered with bounds and pivot preserved
    scaled_glb = write_glb_parts(
        tmp_path / "scaled_box.glb",
        [{
            "name": "ScaledBox",
            "positions": pts,
            "faces": faces,
            "translation": [0.2, 0.0, -0.1],
            "scale": [2.0, 0.5, 1.5],
        }],
    )
    out_sc = build_game_asset(Store(tmp_path / "store_sc"), source_glb_path=str(scaled_glb), budget=2000)
    assert any(r["type"] == "apply_node_scale" and r["part"] == "ScaledBox" for r in out_sc["repairs"])
    assert any("ScaledBox" in w and "缩放" in w for w in out_sc["warnings"])
    sp_post = check_scale_and_pivots(out_sc["path"])
    assert sp_post["passed"] is True, sp_post["defects"]
    assert np.allclose(sp_post["metrics"]["size"], [2.0, 0.5, 1.5], atol=1e-3)

    # 4b. Negative node scale (reflection) -> applied with winding flipped & outward normals preserved
    mirror_glb = write_glb_parts(
        tmp_path / "mirror_box.glb",
        [{"name": "MirrorBox", "positions": pts, "faces": faces, "scale": [-1.0, 1.0, 1.0]}],
    )
    out_mir = build_game_asset(Store(tmp_path / "store_mir"), source_glb_path=str(mirror_glb), budget=2000)
    assert any(r["type"] == "apply_node_scale" and r["part"] == "MirrorBox" for r in out_mir["repairs"])
    assert check_scale_and_pivots(out_mir["path"])["passed"] is True
    assert check_topology(out_mir["path"], category="small_prop", require_closed=True)["passed"] is True

    # 5. Unrepairable external non-manifold fin -> MUST still refuse with 422 naming part & defect
    pts_fin = np.vstack([pts, np.array([[0.95, 0.5, 0.85]], dtype=np.float32)])
    faces_fin = np.vstack([faces, np.array([[2, 6, 8]], dtype=np.uint32)])
    fin_glb = write_glb_parts(
        tmp_path / "fin_box.glb",
        [{"name": "FinPart", "positions": pts_fin, "faces": faces_fin}],
    )
    with pytest.raises(Problem) as fin_exc:
        build_game_asset(Store(tmp_path / "store_fin"), source_glb_path=str(fin_glb), budget=2000)
    assert fin_exc.value.status == 422
    assert "FinPart" in str(fin_exc.value)
    assert "non-manifold" in str(fin_exc.value)

    # 6. Real model stall: StallFrame's 4 duplicate + 4 interior faces repair cleanly
    stall_path = REAL_MODELS["stall"]["path"]
    if stall_path.is_file():
        repaired_stall = tmp_path / "stall_repaired.glb"
        rep_res = repair_glb_geometry(stall_path, repaired_stall)
        assert rep_res["repaired"] is True
        assert any(r["type"] == "remove_duplicate_faces" and r["part"] == "StallFrame" for r in rep_res["repairs"])
        assert any(r["type"] == "remove_interior_faces" and r["part"] == "StallFrame" for r in rep_res["repairs"])
        post_stall = check_topology(repaired_stall, category="large_prop", platform="pc", require_closed=True)
        assert post_stall["passed"] is True, post_stall["defects"]
