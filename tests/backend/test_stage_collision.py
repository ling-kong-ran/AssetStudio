"""Stage 5 quality tests & sheet: Collision (convexity, budget, containment, overshoot volume)."""
from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from core_daemon.engine_lods import build_engine_lods
from core_daemon.stage_quality import _collider_world_points, check_collision, load_stage_thresholds

from stage_quality_helpers import (
    REAL_MODELS,
    require_real_models,
    SHEETS_DIR,
    load_font,
    load_glb_world_parts,
    make_box_mesh,
    render_shaded_tile,
    save_sheet_jpg,
    write_glb_parts,
)

SHEET_PATH = SHEETS_DIR / "collision.jpg"


def _make_l_bracket_glb(path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    """Create a 2-part L-bracket (vertical post + horizontal foot, grounded at y=0).

    Returns (glb_path, leg_corners[8,3], foot_corners[8,3]).
    """
    # Vertical post: x in [-0.5, -0.34], y in [0.0, 1.0], z in [-0.15, 0.15] -> vol = 0.16 * 1.0 * 0.3 = 0.048 m^3
    leg_p, leg_f, leg_n, leg_u = make_box_mesh((0.16, 1.0, 0.3), (-0.42, 0.5, 0.0))
    # Horizontal foot: x in [-0.34, 0.5], y in [0.0, 0.16], z in [-0.15, 0.15] -> vol = 0.84 * 0.16 * 0.3 = 0.04032 m^3
    foot_p, foot_f, foot_n, foot_u = make_box_mesh((0.84, 0.16, 0.3), (0.08, 0.08, 0.0))
    write_glb_parts(
        path,
        [
            {"name": "Post", "positions": leg_p, "faces": leg_f, "normals": leg_n, "uvs": leg_u},
            {"name": "Foot", "positions": foot_p, "faces": foot_f, "normals": foot_n, "uvs": foot_u},
        ],
    )
    leg_u8 = np.unique(leg_p.astype(np.float64), axis=0)
    foot_u8 = np.unique(foot_p.astype(np.float64), axis=0)
    return path, leg_u8, foot_u8


def _make_concave_l_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Closed watertight non-convex L-prism mesh (12 verts, 20 tris) for testing concave collider detection."""
    # 2D L-profile in XY extruded along Z in [-0.15, +0.15]
    poly = [
        (-0.5, 0.0), (0.5, 0.0), (0.5, 0.16),
        (-0.34, 0.16), (-0.34, 1.0), (-0.5, 1.0),
    ]
    pts = []
    for z in (-0.15, 0.15):
        for x, y in poly:
            pts.append([x, y, z])
    pts_arr = np.asarray(pts, dtype=np.float64)
    # Front (+Z: 6..11) and back (-Z: 0..5) triangulated into 4 quads of the L
    front_tris = [(6, 7, 8), (6, 8, 9), (6, 9, 10), (6, 10, 11)]
    back_tris = [(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 5, 4)]
    side_tris = []
    n = 6
    for i in range(n):
        j = (i + 1) % n
        # back: i, j; front: i+6, j+6 -> outward normal
        side_tris.append((i, j, j + 6))
        side_tris.append((i, j + 6, i + 6))
    faces = np.asarray(front_tris + back_tris + side_tris, dtype=np.int64)
    return pts_arr, faces


def _fibonacci_sphere_points(n: int, radius: float, center: tuple[float, float, float]) -> np.ndarray:
    pts = []
    phi = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (i / float(n - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = phi * i
        pts.append([center[0] + math.cos(th) * r * radius, center[1] + y * radius, center[2] + math.sin(th) * r * radius])
    return np.asarray(pts, dtype=np.float64)


def _build_fixtures(tmp_dir: Path) -> list[dict[str, Any]]:
    l_glb, leg_pts, foot_pts = _make_l_bracket_glb(tmp_dir / "l_bracket.glb")
    fixtures: list[dict[str, Any]] = []

    # 1. Clean 2-piece convex collider tightly fitting the L-bracket
    fixtures.append({
        "id": "clean_2piece",
        "label": "Clean: 2-Piece Convex L",
        "path": l_glb,
        "colliders": [
            {"name": "Post_Col", "type": "convex", "points": leg_pts.tolist()},
            {"name": "Foot_Col", "type": "convex", "points": foot_pts.tolist()},
        ],
        "expect_pass": True,
        "expect_failed": [],
    })

    # 2. Single giant convex hull wrapping the whole L-bracket -> massive empty volume overshoot!
    all_pts = np.vstack([leg_pts, foot_pts])
    fixtures.append({
        "id": "defect_overshoot",
        "label": "Defect: Single-Hull Overshoot",
        "path": l_glb,
        "colliders": [
            {"name": "SingleHull_Col", "type": "convex", "points": all_pts.tolist()},
        ],
        "expect_pass": False,
        "expect_failed": ["overshoot_volume"],
    })

    # 3. Non-convex collider piece (explicit concave L mesh)
    c_pts, c_faces = _make_concave_l_mesh()
    fixtures.append({
        "id": "defect_concave",
        "label": "Defect: Concave Piece",
        "path": l_glb,
        "colliders": [
            {"name": "Concave_Col", "type": "mesh", "points": c_pts.tolist(), "faces": c_faces.tolist()},
        ],
        "expect_pass": False,
        "expect_failed": ["convex_pieces"],
    })

    # 4. Shrunk collider: visual mesh pokes outside by ~0.16m
    shrunk_leg = leg_pts.mean(axis=0) + (leg_pts - leg_pts.mean(axis=0)) * 0.6
    shrunk_foot = foot_pts.mean(axis=0) + (foot_pts - foot_pts.mean(axis=0)) * 0.6
    fixtures.append({
        "id": "defect_protrusion",
        "label": "Defect: Visual Protrudes",
        "path": l_glb,
        "colliders": [
            {"name": "ShrunkPost", "type": "convex", "points": shrunk_leg.tolist()},
            {"name": "ShrunkFoot", "type": "convex", "points": shrunk_foot.tolist()},
        ],
        "expect_pass": False,
        "expect_failed": ["visual_containment"],
    })

    # 5. Over vertex/face budget: 120-vertex sphere collider wrapping a small cube
    cube_p, cube_f, cube_n, cube_u = make_box_mesh((0.8, 0.8, 0.8), (0.0, 0.4, 0.0))
    cube_glb = write_glb_parts(
        tmp_dir / "cube.glb",
        [{"name": "Cube", "positions": cube_p, "faces": cube_f, "normals": cube_n, "uvs": cube_u}],
    )
    sph_pts = _fibonacci_sphere_points(120, 0.72, (0.0, 0.4, 0.0))
    fixtures.append({
        "id": "defect_over_budget",
        "label": "Defect: 120-Vert Hull > 64",
        "path": cube_glb,
        "colliders": [
            {"name": "HiPolySphere_Col", "type": "convex", "points": sph_pts.tolist()},
        ],
        "expect_pass": False,
        "expect_failed": ["piece_and_vertex_budget"],
    })

    return fixtures


def _collider_wire_segments(colliders: list[dict[str, Any]], piece_rows: list[dict[str, Any]]) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], int]]:
    """Extract wireframe edge segments of every collider piece (lime=convex, red=non-convex)."""
    lines: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], int]] = []
    for piece, prow in zip(colliders, piece_rows):
        pts = _collider_world_points(piece)
        col = (84, 242, 118) if prow.get("convex", True) else (246, 72, 72)
        if piece.get("faces") is not None:
            faces = np.asarray(piece["faces"], dtype=np.int64)
            edges_set = set()
            for a, b, c in faces:
                for u, v in ((a, b), (b, c), (c, a)):
                    edges_set.add((min(int(u), int(v)), max(int(u), int(v))))
            for u, v in edges_set:
                lines.append((pts[u], pts[v], col, 1))
        elif len(pts) >= 4:
            hull = ConvexHull(pts)
            # Draw only true convex ridge edges (between non-coplanar faces) for crisp wireframe readability
            nrm = hull.equations[:, :3]
            simplices = hull.simplices
            edge_faces: dict[tuple[int, int], list[int]] = {}
            for fi, (a, b, c) in enumerate(simplices):
                for u, v in ((a, b), (b, c), (c, a)):
                    key = (min(int(u), int(v)), max(int(u), int(v)))
                    edge_faces.setdefault(key, []).append(fi)
            for (u, v), flist in edge_faces.items():
                if len(flist) == 2 and float(np.dot(nrm[flist[0]], nrm[flist[1]])) > 0.999:
                    continue  # skip coplanar triangulation diagonal
                lines.append((pts[u], pts[v], col, 1))
    return lines


def _compose_collision_sheet(rows: list[tuple[str, Path, list[dict[str, Any]], dict[str, Any]]], sheet_path: Path) -> None:
    width = 1280
    pad = 8
    panel = 172
    header_h = 74
    row_h = panel + 28
    footer_h = 26
    total_h = header_h + len(rows) * (row_h + pad) + pad + footer_h

    sheet = Image.new("RGB", (width, total_h), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    f_title = load_font(17)
    f_sub = load_font(12)
    f_lbl = load_font(12)
    f_tbl = load_font(11)

    cfg = load_stage_thresholds("collision")
    draw.text((pad, 8), "Stage 5: Collision Hulls — Wireframe Over Visual Model (4 Sides) & Overshoot Volume", fill=(242, 246, 252), font=f_title)
    draw.text(
        (pad, 31),
        f"Thresholds: strictly convex (volRatio>={cfg['convexityVolRatioMin']}) | <= {cfg['maxPieces']} pieces, "
        f"<={cfg['maxVerticesPerPiece']}v/<={cfg['maxFacesPerPiece']}f | protrusion<={cfg['containmentTolRel']*100:.0f}%*L | "
        f"overshoot<={cfg['maxOvershootVolumeRatio']*100:.0f}% visual vol",
        fill=(170, 180, 196),
        font=f_sub,
    )
    draw.line([(0, 50), (width, 50)], fill=(52, 58, 68), width=1)

    xs = [pad, pad + (panel + pad), pad + 2 * (panel + pad), pad + 3 * (panel + pad), pad + 4 * (panel + pad)]
    views = [("Front", 0.0, 5.0), ("Right", 90.0, 5.0), ("Back", 180.0, 5.0), ("3/4 Oblique", 38.0, 24.0)]
    for x, (vt, _, _) in zip(xs, views):
        draw.text((x, 55), vt, fill=(165, 182, 206), font=f_tbl)
    draw.text((xs[4], 55), "Collision Metrics vs Thresholds", fill=(165, 182, 206), font=f_tbl)
    draw.line([(0, header_h - 2), (width, header_h - 2)], fill=(52, 58, 68), width=1)

    for ri, (label, glb_path, colliders, rep) in enumerate(rows):
        y0 = header_h + pad + ri * (row_h + pad)
        passed = rep["passed"]
        border = (52, 184, 104) if passed else (228, 66, 66)
        draw.rectangle([pad - 2, y0 - 1, width - pad + 2, y0 + row_h], fill=(24, 27, 33), outline=border, width=2)

        bcol = (44, 174, 96) if passed else (220, 58, 58)
        draw.rectangle([pad + 2, y0 + 3, pad + 44, y0 + 20], fill=bcol)
        draw.text((pad + 7, y0 + 4), "PASS" if passed else "FAIL", fill=(255, 255, 255), font=f_tbl)
        draw.text((pad + 50, y0 + 3), label, fill=(238, 242, 248), font=f_lbl)

        parts = load_glb_world_parts(glb_path)
        meshes = [(p["points"], p["faces"], (116, 134, 158)) for p in parts]
        wires = _collider_wire_segments(colliders, rep["metrics"]["pieces"])
        all_pts = [p["points"] for p in parts] + [_collider_world_points(c) for c in colliders if len(c.get("points", []))]
        stacked = np.vstack(all_pts)
        bounds = (stacked.min(axis=0), stacked.max(axis=0))

        py = y0 + 24
        for vi, (_, az, el) in enumerate(views):
            im = render_shaded_tile(meshes, panel, panel, azimuth_deg=az, elevation_deg=el, bounds=bounds, lines=wires)
            sheet.paste(im, (xs[vi], py))

        tx = xs[4] + 4
        ty = py + 4
        m = rep["metrics"]
        by_name = {c["name"]: c for c in rep["checks"]}
        lines_txt = [
            ("convex_pieces", f"Convex:     {m['pieceCount'] - m['nonConvexCount']}/{m['pieceCount']} valid convex pieces"),
            ("piece_and_vertex_budget", f"Budget:     {m['pieceCount']}p, max {m['maxVerticesPerPiece']}v / {m['maxFacesPerPiece']}f"),
            ("visual_containment", f"Protrusion: {m['maxProtrusionMeters']:.4f}m (tol {m['containmentTolMeters']:.4f}m, out {m['outsideVertexPct']:.1f}%)"),
            ("overshoot_volume", f"Overshoot:  +{m['overshootVolumeM3']:.4f} m3 ({m['overshootPct']:.1f}% <= {cfg['maxOvershootVolumeRatio']*100:.0f}%)"),
        ]
        for k, txt in lines_txt:
            ok = by_name[k]["passed"]
            draw.ellipse([tx, ty + 3, tx + 8, ty + 11], fill=(64, 212, 118) if ok else (244, 78, 78))
            draw.text((tx + 13, ty), txt[:62], fill=(224, 230, 240) if ok else (255, 168, 168), font=f_tbl)
            ty += 24
        ty += 6
        draw.text((tx, ty), f"Visual Vol:   {m['visualVolumeM3']:.5f} m3", fill=(172, 184, 202), font=f_tbl)
        ty += 18
        draw.text((tx, ty), f"Collider Vol: {m['colliderVolumeM3']:.5f} m3", fill=(172, 184, 202), font=f_tbl)
        ty += 18
        draw.text((tx, ty), f"Empty Claim:  {m['overshootVolumeM3']:.5f} m3", fill=(248, 210, 110) if m["overshootPct"] > 60 else (172, 184, 202), font=f_tbl)

    draw.text(
        (pad, total_h - 20),
        "Wireframe: LIME=Convex Collider | RED=Non-Convex Piece | Real model colliders generated via engine_lods.build_engine_lods()",
        fill=(170, 180, 196),
        font=f_tbl,
    )
    save_sheet_jpg(sheet, sheet_path)


def run_stage_collision(sheet_path: Path | None = SHEET_PATH) -> dict[str, Any]:
    rows: list[tuple[str, Path, list[dict[str, Any]], dict[str, Any]]] = []
    results: dict[str, Any] = {"stage": "collision", "fixtures": {}, "real": {}}

    with TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        fixtures = _build_fixtures(tmp_p)
        for fx in fixtures:
            rep = check_collision(fx["path"], fx["colliders"])
            results["fixtures"][fx["id"]] = rep
            if sheet_path is not None:
                rows.append((fx["label"], fx["path"], fx["colliders"], rep))

        for name, info in REAL_MODELS.items():
            p = info["path"]
            if not p.is_file():
                continue
            out_dir = tmp_p / f"col_{name}"
            eng = build_engine_lods(p, out_dir, budget=100_000)
            rep = eng["collisionQuality"]
            results["real"][name] = rep
            if sheet_path is not None:
                rows.append((f"Real: {info['label']}", p, eng["colliders"], rep))

        if sheet_path is not None and rows:
            _compose_collision_sheet(rows, sheet_path)
            results["sheetPath"] = str(sheet_path)

    return results


def test_stage_collision_fixtures_and_real_models():
    res = run_stage_collision(SHEET_PATH)
    assert SHEET_PATH.is_file() and SHEET_PATH.stat().st_size > 15_000

    # Clean 2-piece convex L-bracket passes all 4 checks
    clean = res["fixtures"]["clean_2piece"]
    assert clean["passed"] is True, clean["defects"]

    # Overshoot empty volume caught
    ov = res["fixtures"]["defect_overshoot"]
    assert ov["passed"] is False
    assert "overshoot_volume" in {c["name"] for c in ov["checks"] if not c["passed"]}

    # Concave piece caught
    conc = res["fixtures"]["defect_concave"]
    assert conc["passed"] is False
    assert "convex_pieces" in {c["name"] for c in conc["checks"] if not c["passed"]}

    # Visual mesh poking outside shrunk collider caught
    prot = res["fixtures"]["defect_protrusion"]
    assert prot["passed"] is False
    assert "visual_containment" in {c["name"] for c in prot["checks"] if not c["passed"]}

    # Over vertex/face budget caught
    bud = res["fixtures"]["defect_over_budget"]
    assert bud["passed"] is False
    assert "piece_and_vertex_budget" in {c["name"] for c in bud["checks"] if not c["passed"]}

    require_real_models()
    assert set(res["real"].keys()) == {"stall", "robot", "boombox"}
    # Real models (including the stall with its framed opening) must ALL pass collision quality!
    for model_name in ("stall", "robot", "boombox"):
        rep = res["real"][model_name]
        assert rep["passed"] is True, f"{model_name} failed collision: {rep['defects']}"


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


def test_collider_decomposition_openings_and_piece_budget(tmp_path: Path):
    """Test connected-piece splitting, single-component ACD on a welded doorway, and piece-budget cap."""
    from core_daemon.collider_decomp import build_model_colliders

    # 1. Single-component welded hollow doorway frame -> ACD splits opening cleanly under 60% overshoot
    dw_p, dw_f = _make_welded_doorway_mesh()
    dw_glb = write_glb_parts(
        tmp_path / "doorway.glb",
        [{"name": "Doorway", "positions": dw_p, "faces": dw_f}],
    )
    eng = build_engine_lods(dw_glb, tmp_path / "dw_out", budget=2000)
    assert len(eng["colliders"]) >= 3
    assert eng["collisionQuality"]["passed"] is True, eng["collisionQuality"]["defects"]
    # Single-hull doorway overshoots by ~91%; ACD stops once under the 60% limit
    assert eng["collisionQuality"]["metrics"]["overshootPct"] <= 60.0
    assert eng["collisionQuality"]["metrics"]["maxProtrusionMeters"] <= 1e-3
    assert eng["colliderDecomposition"]["decomposedParts"] == ["Doorway"]
    assert any("Doorway" in w and "溢出体积" in w for w in eng["warnings"])

    # With a tighter target (10%), ACD opens both halves of the doorway cleanly
    tight_cols, tight_sum = build_model_colliders(
        [{
            "nodeIndex": 0,
            "name": "Doorway",
            "localPoints": dw_p.astype(np.float64),
            "faces": dw_f.astype(np.int64),
            "worldMatrix": np.eye(4, dtype=np.float64),
        }],
        thresholds={"maxPieces": 12, "maxOvershootVolumeRatio": 0.10},
    )
    assert tight_sum["withinLimit"] is True
    assert tight_sum["overshootPct"] <= 10.0
    assert len(tight_cols) <= 12

    # 2. Multi-component frame (4 separate bars in 1 mesh node) -> splits by connected pieces first
    bars = [
        make_box_mesh((1.2, 0.15, 0.2), (0.0, 0.075, 0.0)),   # bottom (y: 0.00..0.15)
        make_box_mesh((1.2, 0.15, 0.2), (0.0, 1.325, 0.0)),   # top    (y: 1.25..1.40)
        make_box_mesh((0.15, 1.08, 0.2), (-0.525, 0.7, 0.0)),  # left  (y: 0.16..1.24, disconnected)
        make_box_mesh((0.15, 1.08, 0.2), (0.525, 0.7, 0.0)),   # right (y: 0.16..1.24, disconnected)
    ]
    p_l, f_l = [], []
    off = 0
    for bp, bf, _, _ in bars:
        p_l.append(bp)
        f_l.append(bf + off)
        off += len(bp)
    multi_glb = write_glb_parts(
        tmp_path / "multi_frame.glb",
        [{"name": "Frame", "positions": np.vstack(p_l), "faces": np.vstack(f_l)}],
    )
    eng_m = build_engine_lods(multi_glb, tmp_path / "multi_out", budget=2000)
    assert len(eng_m["colliders"]) == 4
    assert eng_m["collisionQuality"]["passed"] is True, eng_m["collisionQuality"]["defects"]
    assert eng_m["collisionQuality"]["metrics"]["overshootPct"] < 5.0

    # 3. Piece budget cap respected & remaining overshoot reported when budget too tight to clear opening
    capped_cols, capped_sum = build_model_colliders(
        [{
            "nodeIndex": 0,
            "name": "Doorway",
            "localPoints": dw_p.astype(np.float64),
            "faces": dw_f.astype(np.int64),
            "worldMatrix": np.eye(4, dtype=np.float64),
        }],
        thresholds={"maxPieces": 2, "maxOvershootVolumeRatio": 0.10},
    )
    assert len(capped_cols) <= 2
    assert capped_sum["withinLimit"] is False
    assert capped_sum["overshootPct"] > 10.0
