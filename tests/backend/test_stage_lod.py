"""Stage 4 quality tests & sheet: Levels of detail (ratios, screen-size silhouettes, UVs/materials, holes)."""
from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core_daemon.engine_lods import build_engine_lods
from core_daemon.stage_quality import _glb_lod_snapshot, _rasterize_silhouette_views, check_lods, load_stage_thresholds

from stage_quality_helpers import (
    REAL_MODELS,
    SHEETS_DIR,
    load_font,
    load_glb_world_parts,
    make_box_mesh,
    make_checker_png,
    render_shaded_tile,
    save_sheet_jpg,
    write_glb_parts,
)

SHEET_PATH = SHEETS_DIR / "lod.jpg"


def _build_subdivided_prop(path: Path) -> Path:
    """Build a 2-material, 768-tri watertight stepped pillar with clean UVs for LOD testing."""
    chk = make_checker_png(256, tiles=8)
    base_p, base_f, base_n, base_u = make_box_mesh((0.8, 0.5, 0.8), (0.0, 0.25, 0.0), subdiv=5)
    top_p, top_f, top_n, top_u = make_box_mesh((0.46, 0.7, 0.46), (0.0, 0.85, 0.0), subdiv=5)
    mats = [
        {"name": "BaseStone", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.7, "metallicFactor": 0.0}},
        {"name": "TopBrass", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.3, "metallicFactor": 0.8}},
    ]
    return write_glb_parts(
        path,
        [
            {"name": "Base", "positions": base_p, "faces": base_f, "normals": base_n, "uvs": base_u, "material": 0},
            {"name": "Top", "positions": top_p, "faces": top_f, "normals": top_n, "uvs": top_u, "material": 1},
        ],
        materials=mats,
        images_png=[chk],
    )


def _build_fixtures(tmp_dir: Path) -> list[dict[str, Any]]:
    """Build 1 clean LOD chain via `build_engine_lods` + 3 planted-defect LOD chains."""
    src = _build_subdivided_prop(tmp_dir / "source_prop.glb")
    clean_dir = tmp_dir / "clean_lods"
    eng = build_engine_lods(src, clean_dir, budget=600)
    clean_paths = [clean_dir / lv["file"] for lv in eng["lods"]]

    fixtures: list[dict[str, Any]] = [
        {
            "id": "clean_lods",
            "label": "Clean: Engine LOD0/1/2",
            "paths": clean_paths,
            "ratios": [1.0, 0.5, 0.25],
            "expect_pass": True,
            "expect_failed": [],
        }
    ]

    # Defect 1: Ratio barely reduced (LOD1 and LOD2 are identical to LOD0 -> ratio 1.0 instead of 0.5 / 0.25)
    d1_dir = tmp_dir / "defect_ratio"
    d1_dir.mkdir()
    p0 = d1_dir / "lod0.glb"
    p1 = d1_dir / "lod1.glb"
    p2 = d1_dir / "lod2.glb"
    shutil.copyfile(clean_paths[0], p0)
    shutil.copyfile(clean_paths[0], p1)
    shutil.copyfile(clean_paths[0], p2)
    fixtures.append({
        "id": "defect_ratio",
        "label": "Defect: Unreduced Ratios",
        "paths": [p0, p1, p2],
        "ratios": [1.0, 0.5, 0.25],
        "expect_pass": False,
        "expect_failed": ["ratio_accuracy"],
    })

    # Defect 2: Silhouette collapse (LOD1/LOD2 lose the upper column, keeping only the base shrunk to half height)
    d2_dir = tmp_dir / "defect_silhouette"
    d2_dir.mkdir()
    chk = make_checker_png(256, tiles=8)
    mats = [
        {"name": "BaseStone", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.7, "metallicFactor": 0.0}},
        {"name": "TopBrass", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.3, "metallicFactor": 0.8}},
    ]
    b1_p, b1_f, b1_n, b1_u = make_box_mesh((0.8, 0.5, 0.8), (0.0, 0.25, 0.0), subdiv=4)
    # Tiny buried top stub so material 1 stays present while silhouette is severely chopped
    t1_p, t1_f, t1_n, t1_u = make_box_mesh((0.12, 0.12, 0.12), (0.0, 0.55, 0.0), subdiv=3)
    d2_p0 = d2_dir / "lod0.glb"
    shutil.copyfile(clean_paths[0], d2_p0)
    d2_p1 = write_glb_parts(
        d2_dir / "lod1.glb",
        [
            {"name": "Base", "positions": b1_p, "faces": b1_f, "normals": b1_n, "uvs": b1_u, "material": 0},
            {"name": "Top", "positions": t1_p, "faces": t1_f, "normals": t1_n, "uvs": t1_u, "material": 1},
        ],
        materials=mats,
        images_png=[chk],
    )
    b2_p, b2_f, b2_n, b2_u = make_box_mesh((0.8, 0.5, 0.8), (0.0, 0.25, 0.0), subdiv=3)
    t2_p, t2_f, t2_n, t2_u = make_box_mesh((0.10, 0.10, 0.10), (0.0, 0.54, 0.0), subdiv=2)
    d2_p2 = write_glb_parts(
        d2_dir / "lod2.glb",
        [
            {"name": "Base", "positions": b2_p, "faces": b2_f, "normals": b2_n, "uvs": b2_u, "material": 0},
            {"name": "Top", "positions": t2_p, "faces": t2_f, "normals": t2_n, "uvs": t2_u, "material": 1},
        ],
        materials=mats,
        images_png=[chk],
    )
    fixtures.append({
        "id": "defect_silhouette",
        "label": "Defect: Silhouette Chopped",
        "paths": [d2_p0, d2_p1, d2_p2],
        "ratios": [1.0, 0.5, 0.25],
        "expect_pass": False,
        "expect_failed": ["silhouette_at_screen_size"],
    })

    # Defect 3: New holes opened + UV dropped + material slot 1 lost on LOD1
    d3_dir = tmp_dir / "defect_holes_uv"
    d3_dir.mkdir()
    d3_p0 = d3_dir / "lod0.glb"
    shutil.copyfile(clean_paths[0], d3_p0)
    bh_p, bh_f, bh_n, _ = make_box_mesh((0.8, 0.5, 0.8), (0.0, 0.25, 0.0), subdiv=4)
    th_p, th_f, th_n, _ = make_box_mesh((0.46, 0.7, 0.46), (0.0, 0.85, 0.0), subdiv=3)
    # Delete 6 faces on Base to open visible holes, omit UVs, assign everything to material 0 (dropping mat 1)
    d3_p1 = write_glb_parts(
        d3_dir / "lod1.glb",
        [
            {"name": "Base", "positions": bh_p, "faces": bh_f[6:], "normals": bh_n, "uvs": None, "material": 0},
            {"name": "Top", "positions": th_p, "faces": th_f, "normals": th_n, "uvs": None, "material": 0},
        ],
        materials=mats,
        images_png=[chk],
    )
    d3_p2 = d3_dir / "lod2.glb"
    shutil.copyfile(clean_paths[2], d3_p2)
    fixtures.append({
        "id": "defect_holes_uv",
        "label": "Defect: Holes + Lost UV/Mat",
        "paths": [d3_p0, d3_p1, d3_p2],
        "ratios": [1.0, 0.5, 0.25],
        "expect_pass": False,
        "expect_failed": ["no_new_holes", "materials_and_uvs_kept"],
    })

    return fixtures


def _render_lod_at_size(glb_path: Path, box_size: int, render_px: int, bounds: tuple[np.ndarray, np.ndarray]) -> Image.Image:
    """Render one LOD at its intended screen pixel size centered inside a `box_size`x`box_size` frame."""
    parts = load_glb_world_parts(glb_path)
    palette = [(150, 176, 208), (196, 158, 118), (138, 190, 152), (186, 144, 196)]
    meshes = [(p["points"], p["faces"], palette[i % len(palette)]) for i, p in enumerate(parts)]
    mini = render_shaded_tile(meshes, render_px, render_px, azimuth_deg=34.0, elevation_deg=20.0, bounds=bounds)
    frame = Image.new("RGB", (box_size, box_size), (20, 22, 28))
    off = (box_size - render_px) // 2
    frame.paste(mini, (off, off))
    # Draw crisp frame showing exact screen size
    draw = ImageDraw.Draw(frame)
    draw.rectangle([off, off, off + render_px - 1, off + render_px - 1], outline=(76, 86, 102), width=1)
    return frame


def _render_silhouette_diff(lod0_path: Path, lod_k_path: Path, scr_px: int, panel_size: int = 160) -> Image.Image:
    """Render a 2x2 silhouette difference picture (grey=match, red=missing, cyan=excess) at `scr_px`."""
    s0 = _glb_lod_snapshot(lod0_path)
    sk = _glb_lod_snapshot(lod_k_path)
    ref_m, anchors = _rasterize_silhouette_views(s0["trisWorld"], scr_px)
    cur_m, _ = _rasterize_silhouette_views(sk["trisWorld"], scr_px, anchors)
    half = panel_size // 2
    grid = Image.new("RGB", (panel_size, panel_size), (20, 22, 28))
    f_tiny = load_font(10)
    for vi, vn in enumerate(("front", "right", "top", "threeQuarter")):
        a, b = ref_m[vn], cur_m[vn]
        rgb = np.full((scr_px, scr_px, 3), (24, 27, 34), dtype=np.uint8)
        rgb[a & b] = (146, 156, 172)       # Match = grey
        rgb[a & ~b] = (238, 56, 56)        # Missing from LOD = red
        rgb[~a & b] = (48, 214, 236)       # Excess in LOD = cyan
        tile = Image.fromarray(rgb, mode="RGB").resize((half, half), Image.Resampling.NEAREST)
        ImageDraw.Draw(tile).text((3, 2), vn[:2].upper(), fill=(245, 225, 110), font=f_tiny)
        grid.paste(tile, ((vi % 2) * half, (vi // 2) * half))
    return grid


def _compose_lod_sheet(rows: list[tuple[str, list[Path], dict[str, Any]]], sheet_path: Path) -> None:
    width = 1280
    pad = 8
    panel = 164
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

    cfg = load_stage_thresholds("lod")
    draw.text((pad, 8), "Stage 4: Levels of Detail (LOD) — Intended Screen Sizes & Silhouette Diff", fill=(242, 246, 252), font=f_title)
    draw.text(
        (pad, 31),
        f"Thresholds: ratio tol=max({cfg['ratioAbsTol']:.2f}, {cfg['ratioRelTol']:.0%}*tgt) | "
        f"silhouette IoU>={cfg['minSilhouetteIoUPct']:.0f}% at screen sizes {cfg['screenSizesPx'][:3]}px | "
        f"new holes<={cfg['maxNewBoundaryEdges']} | UVs & material slots preserved",
        fill=(170, 180, 196),
        font=f_sub,
    )
    draw.line([(0, 50), (width, 50)], fill=(52, 58, 68), width=1)

    xs = [pad, pad + (panel + pad), pad + 2 * (panel + pad), pad + 3 * (panel + pad), pad + 4 * (panel + pad)]
    col_titles = [
        "LOD0 (Near 160px)",
        "LOD1 (Mid 128px->96px)",
        "LOD2 (Far 64px)",
        "Silh Diff (R=Miss C=Ext)",
        "LOD Metrics vs Thresholds",
    ]
    for x, ct in zip(xs, col_titles):
        draw.text((x, 55), ct, fill=(165, 182, 206), font=f_tbl)
    draw.line([(0, header_h - 2), (width, header_h - 2)], fill=(52, 58, 68), width=1)

    disp_px = [156, 96, 64]

    for ri, (label, paths, rep) in enumerate(rows):
        y0 = header_h + pad + ri * (row_h + pad)
        passed = rep["passed"]
        border = (52, 184, 104) if passed else (228, 66, 66)
        draw.rectangle([pad - 2, y0 - 1, width - pad + 2, y0 + row_h], fill=(24, 27, 33), outline=border, width=2)

        bcol = (44, 174, 96) if passed else (220, 58, 58)
        draw.rectangle([pad + 2, y0 + 3, pad + 44, y0 + 20], fill=bcol)
        draw.text((pad + 7, y0 + 4), "PASS" if passed else "FAIL", fill=(255, 255, 255), font=f_tbl)
        draw.text((pad + 50, y0 + 3), label, fill=(238, 242, 248), font=f_lbl)

        # Shared world bounds from LOD0
        p0_parts = load_glb_world_parts(paths[0])
        pts0 = np.vstack([p["points"] for p in p0_parts])
        bounds0 = (pts0.min(axis=0), pts0.max(axis=0))

        py = y0 + 24
        levels = rep["metrics"]["levels"]
        for li in range(min(3, len(paths))):
            im = _render_lod_at_size(paths[li], panel, disp_px[li], bounds0)
            lv = levels[li]
            ImageDraw.Draw(im).text(
                (4, panel - 15),
                f"L{li}: {lv['triangles']}t ({lv['actualRatio']:.0%})",
                fill=(220, 232, 248),
                font=f_tbl,
            )
            sheet.paste(im, (xs[li], py))

        # Silhouette diff against the worst LOD level (>0)
        worst_lv = min(levels[1:], key=lambda x: x["minSilhouetteIoU"])
        diff_im = _render_silhouette_diff(paths[0], paths[worst_lv["level"]], worst_lv["screenSizePx"], panel_size=panel)
        ImageDraw.Draw(diff_im).text(
            (4, panel - 15),
            f"vs LOD{worst_lv['level']}@{worst_lv['screenSizePx']}px: {worst_lv['minSilhouetteIoU']:.1f}%",
            fill=(245, 225, 110),
            font=f_tbl,
        )
        sheet.paste(diff_im, (xs[3], py))

        # Metrics column
        tx = xs[4] + 4
        ty = py + 2
        by_name = {c["name"]: c for c in rep["checks"]}
        lines = [
            ("ratio_accuracy", f"Ratios:  " + " / ".join(f"{lv['actualRatio']:.2f}({lv['targetRatio']:.2f})" for lv in levels)),
            ("silhouette_at_screen_size", f"SilhIoU: min={rep['metrics']['worstSilhouetteIoU']:.1f}% (>= {cfg['minSilhouetteIoUPct']:.0f}%)"),
            ("materials_and_uvs_kept", f"Mat/UV:  " + ("all kept" if by_name["materials_and_uvs_kept"]["passed"] else by_name["materials_and_uvs_kept"]["detail"][:36])),
            ("no_new_holes", f"Holes:   +{rep['metrics']['worstNewBoundaryEdges']} new bdy (<= {cfg['maxNewBoundaryEdges']})"),
        ]
        for k, txt in lines:
            ok = by_name[k]["passed"]
            draw.ellipse([tx, ty + 3, tx + 8, ty + 11], fill=(64, 212, 118) if ok else (244, 78, 78))
            draw.text((tx + 13, ty), txt[:62], fill=(224, 230, 240) if ok else (255, 168, 168), font=f_tbl)
            ty += 22

        # Per-level detail rows
        ty += 4
        for lv in levels:
            draw.text(
                (tx, ty),
                f"LOD{lv['level']} @{lv['screenSizePx']:3d}px: {lv['triangles']:5d}t | IoU={lv['minSilhouetteIoU']:5.1f}% | bdy={lv['boundaryEdges']} | UV={lv['uvMappedPct']:.0f}% | M={lv['materialSlotCount']}",
                fill=(172, 184, 202),
                font=f_tbl,
            )
            ty += 17

    draw.text(
        (pad, total_h - 20),
        "Silh Diff: GREY=Match | RED=Missing in LOD | CYAN=Excess in LOD | Real models built via core_daemon.engine_lods.build_engine_lods()",
        fill=(170, 180, 196),
        font=f_tbl,
    )
    save_sheet_jpg(sheet, sheet_path)


def run_stage_lod(sheet_path: Path | None = SHEET_PATH) -> dict[str, Any]:
    rows: list[tuple[str, list[Path], dict[str, Any]]] = []
    results: dict[str, Any] = {"stage": "lod", "fixtures": {}, "real": {}}

    with TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        fixtures = _build_fixtures(tmp_p)
        for fx in fixtures:
            rep = check_lods(fx["paths"], fx["ratios"])
            results["fixtures"][fx["id"]] = rep
            if sheet_path is not None:
                rows.append((fx["label"], fx["paths"], rep))

        for name, info in REAL_MODELS.items():
            p = info["path"]
            if not p.is_file():
                continue
            snap0 = _glb_lod_snapshot(p)
            out_dir = tmp_p / f"real_{name}"
            eng = build_engine_lods(p, out_dir, budget=snap0["triangles"])
            lod_paths = [out_dir / lv["file"] for lv in eng["lods"]]
            rep = eng["lodQuality"]
            results["real"][name] = rep
            if sheet_path is not None:
                rows.append((f"Real: {info['label']}", lod_paths, rep))

        if sheet_path is not None and rows:
            _compose_lod_sheet(rows, sheet_path)
            results["sheetPath"] = str(sheet_path)

    return results


@pytest.fixture(scope="module")
def lod_results(tmp_path_factory):
    sheet = tmp_path_factory.mktemp("lod") / "lod.jpg"
    res = run_stage_lod(sheet)
    assert sheet.is_file() and sheet.stat().st_size > 15_000
    return res


def test_stage_lod_fixtures_and_real_models(lod_results):
    res = lod_results

    # Clean LOD chain passes all checks
    clean = res["fixtures"]["clean_lods"]
    assert clean["passed"] is True, clean["defects"]

    # Unreduced ratio defect caught
    d_rat = res["fixtures"]["defect_ratio"]
    assert d_rat["passed"] is False
    assert "ratio_accuracy" in {c["name"] for c in d_rat["checks"] if not c["passed"]}

    # Silhouette collapse defect caught
    d_sil = res["fixtures"]["defect_silhouette"]
    assert d_sil["passed"] is False
    assert "silhouette_at_screen_size" in {c["name"] for c in d_sil["checks"] if not c["passed"]}

    # New holes + lost UVs + lost material slot defect caught
    d_hol = res["fixtures"]["defect_holes_uv"]
    assert d_hol["passed"] is False
    failed_hol = {c["name"] for c in d_hol["checks"] if not c["passed"]}
    assert {"no_new_holes", "materials_and_uvs_kept"} <= failed_hol


@pytest.mark.parametrize("name", ["stall", "robot", "boombox"])
def test_stage_lod_real_model(name, lod_results):
    import os

    path = REAL_MODELS[name]["path"]
    if not path.is_file() and not os.environ.get("ASSET_STUDIO_STAGE_RUNS_DIR"):
        pytest.skip(f"Set ASSET_STUDIO_STAGE_RUNS_DIR to supply {path}")
    assert path.is_file(), path
    assert lod_results["real"][name]["checks"]


def test_silhouette_union_matches_per_triangle_raster():
    import cv2

    from core_daemon.stage_quality import _silhouette_union

    rng = np.random.default_rng(1984)
    for size, radius in [(256, 1), (191, 7), (165, 36)]:
        origins = rng.integers(-2, size + 2, (19057, 1, 2), dtype=np.int32)
        faces = origins + rng.integers(0, radius + 1, (len(origins), 3, 2), dtype=np.int32)
        # Sparse islands, a clear middle, clipped edges and duplicates.
        faces[abs(origins[:, 0, 0] - size // 2) < size // 4] -= size
        faces[100:200] = faces[:100]
        expected = np.zeros((size, size), np.uint8)
        for tri in faces:
            cv2.fillConvexPoly(expected, tri, 1)
        np.testing.assert_array_equal(_silhouette_union(faces, size), expected > 0)
