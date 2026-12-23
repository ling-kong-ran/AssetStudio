"""Stage 3 quality tests & sheet: UVs (overlap, mapping, stretch, density, padding, packing, seams)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from core_daemon.delivery_audit import _geometry, _get, _instances, audit_delivery
from core_daemon.delivery_diagnostics import (
    _HEAT_LUT,
    _WIDE_PIXELS,
    _extract_base_image_idx,
    _extract_base_image_size,
    _rasterize_uv_triangles,
    _triangle_uv_metrics,
    _weighted_percentile,
)
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.quality_render import load_scene, render
from core_daemon.stage_quality import check_uvs, load_stage_thresholds

from stage_quality_helpers import (
    SHEETS_DIR,
    load_font,
    make_box_mesh,
    make_checker_png,
    save_sheet_jpg,
    write_glb_parts,
)

SHEET_PATH = SHEETS_DIR / "uv.jpg"


def _make_checker_array(size: int = 256, tiles: int = 16) -> np.ndarray:
    """RGBA uint8 checker texture for quality_render 4-side checker pass."""
    arr = np.full((size, size, 4), 255, dtype=np.uint8)
    step = max(1, size // tiles)
    yy, xx = np.mgrid[0:size, 0:size]
    chk = ((xx // step) + (yy // step)) % 2
    arr[chk == 0, :3] = (232, 236, 242)
    arr[chk == 1, :3] = (54, 66, 86)
    # Orange major grid every 4 cells + quadrant color accents so stretch & density jump out
    g4 = ((xx % (step * 4)) == 0) | ((yy % (step * 4)) == 0)
    arr[g4, :3] = (224, 112, 48)
    return arr


_CHECKER_TEX_256 = _make_checker_array(256, 16)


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


def _build_fixtures(tmp_dir: Path) -> list[dict[str, Any]]:
    """Build 1 clean UV fixture + 4 planted-defect UV fixtures (overlap, stretch, uneven density, unmapped/padding/seam)."""
    # Use a 2048x2048 checker texture so 0.6m box with side_uv=0.28 has ~956 px/m (~1024 PC budget)!
    chk_2048 = make_checker_png(2048, tiles=32)
    pts, faces, norms, uvs = _clean_box_uv(0.6)
    fixtures: list[dict[str, Any]] = []

    def add(fid: str, label: str, p, f, n, u, *, expect_pass: bool, expect_failed: list[str]) -> None:
        glb = write_glb_parts(
            tmp_dir / f"{fid}.glb",
            [{"name": "Cube", "positions": p, "faces": f, "normals": n, "uvs": u}],
            images_png=[chk_2048],
        )
        fixtures.append({
            "id": fid,
            "label": label,
            "path": glb,
            "expect_pass": expect_pass,
            "expect_failed": expect_failed,
        })

    # 1. Clean UV fixture -> passes ALL 9 checks!
    add("clean_uv", "Clean: Uniform 3x2 Atlas", pts, faces, norms, uvs, expect_pass=True, expect_failed=[])

    # 2. Planted overlap: face 1 placed directly on top of face 0 (without sharedUVGroup)
    uv_ov = uvs.copy()
    uv_ov[4:8] = uv_ov[0:4]
    add("defect_overlap", "Defect: Planted UV Overlap", pts, faces, norms, uv_ov, expect_pass=False, expect_failed=["no_overlap"])

    # 3. Planted stretch: face 0 & face 2 squashed 6x along U (6:1 anisotropic distortion)
    uv_str = uvs.copy()
    for fi in (0, 2):
        b = fi * 4
        u_min = uv_str[b : b + 4, 0].min()
        uv_str[b : b + 4, 0] = u_min + (uv_str[b : b + 4, 0] - u_min) / 6.0
    add(
        "defect_stretch",
        "Defect: Stretched Islands (6:1)",
        pts,
        faces,
        norms,
        uv_str,
        expect_pass=False,
        expect_failed=["angle_stretch", "area_distortion"],
    )

    # 4. Planted uneven texel density: faces 0,1,2 scaled down 4x in UV (4:1 texel density ratio)
    uv_td = uvs.copy()
    for fi in (0, 1, 2):
        b = fi * 4
        c = uv_td[b : b + 4].mean(axis=0)
        uv_td[b : b + 4] = c + (uv_td[b : b + 4] - c) * 0.25
    add(
        "defect_uneven_density",
        "Defect: Uneven Density (4:1)",
        pts,
        faces,
        norms,
        uv_td,
        expect_pass=False,
        expect_failed=["texel_density_uniformity", "area_distortion"],
    )

    # 5. Planted unmapped face + tiny packed islands (tight padding & low packing) + seam cutting a flat front face
    p2, f2, n2, u2 = make_box_mesh((0.6, 0.6, 0.6), (0.0, 0.3, 0.0), subdiv=2)
    # Collapse top face UVs to a single point (unmapped!), pack all islands tiny & touching (1px apart),
    # and split the front face along its middle vertical seam!
    # Re-build split triangles on front face (first 8 tris) to plant a flat visible UV seam:
    u_bad = u2.copy() * 0.35 + 0.05  # tiny packing ~ 6%
    # Collapse the last face's vertices (bottom/top) to (0.5, 0.5) -> zero UV area!
    verts_per_face = 9  # (subdiv+1)^2
    u_bad[5 * verts_per_face :] = [0.5, 0.5]
    # Push face 1 right next to face 0 (0.0005 UV gap ~ 1px @ 2048)
    f0_max_u = float(u_bad[:verts_per_face, 0].max())
    f1_min_u = float(u_bad[verts_per_face : 2 * verts_per_face, 0].min())
    u_bad[verts_per_face : 2 * verts_per_face, 0] -= (f1_min_u - f0_max_u - 0.0005)
    # Split front face triangles vertically with a UV jump (flat visible seam)
    p_split = p2[f2.ravel()].copy()
    n_split = n2[f2.ravel()].copy()
    u_split = u_bad[f2.ravel()].copy()
    f_split = np.arange(len(p_split), dtype=np.uint32).reshape(-1, 3)
    # Shift right half of 4 visible faces (front, back, right, left) by +0.18 in U so flat visible seams exceed 15%
    for face_idx in (0, 1, 2, 3):
        base_t = face_idx * 8
        for dt in (2, 3, 6, 7):
            ti = base_t + dt
            u_split[ti * 3 : ti * 3 + 3, 0] += 0.22
    add(
        "defect_unmapped_pack_seam",
        "Defect: Unmapped+Tight+FlatSeam",
        p_split,
        f_split,
        n_split,
        u_split,
        expect_pass=False,
        expect_failed=["every_face_mapped", "island_padding", "packing_efficiency", "seam_placement"],
    )

    return fixtures


def _render_uv_maps(glb_path: Path, panel_size: int = 180) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Render (uv_layout, stretch_heatmap, density_heatmap) square images for the primary texture set."""
    doc = _load_glb(glb_path)
    gltf = doc.gltf
    img_cache: dict[int, tuple[int, int]] = {}
    uv_tris_l, ang_l, tpm_l, area_l, grp_l, set_l = [], [], [], [], [], []
    shared_map: dict[str, int] = {}

    for _, node, world, _ in _instances(gltf):
        mesh = _get(gltf["meshes"], node["mesh"])
        ex = {**(mesh.get("extras") or {}), **(node.get("extras") or {})}
        gk = ex.get("sharedUVGroup")
        gid = shared_map.setdefault(str(gk), len(shared_map)) if gk else -1
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) not in (4, 5, 6) or "TEXCOORD_0" not in prim["attributes"]:
                continue
            pts, faces = _geometry(doc, prim, world)
            if not len(faces):
                continue
            a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            live = areas > 1e-12
            faces, areas = faces[live], areas[live]
            if not len(faces):
                continue
            uv = _read_accessor(doc, prim["attributes"]["TEXCOORD_0"], "VEC2").astype(np.float64)
            tex_sz = _extract_base_image_size(doc, prim, img_cache)
            sid = _extract_base_image_idx(doc, prim)
            ang, tpm, ok = _triangle_uv_metrics(pts, faces, areas, uv, tex_sz)
            if ok.any():
                uv_tris_l.append(uv[faces[ok]])
                ang_l.append(ang[ok])
                tpm_l.append(tpm[ok])
                area_l.append(areas[ok])
                grp_l.append(np.full(int(ok.sum()), gid, dtype=np.int32))
                set_l.append(np.full(int(ok.sum()), sid, dtype=np.int32))

    sz = 256
    bg = np.full((sz, sz, 3), (20, 22, 27), dtype=np.uint8)
    if not uv_tris_l:
        blank = Image.fromarray(bg).resize((panel_size, panel_size))
        return blank, blank.copy(), blank.copy()

    uv_all = np.concatenate(uv_tris_l, axis=0)
    ang_all = np.concatenate(ang_l)
    tpm_all = np.concatenate(tpm_l)
    area_all = np.concatenate(area_l)
    grp_all = np.concatenate(grp_l)
    set_all = np.concatenate(set_l)

    # Pick the largest baked texture set (most mapped area) to display cleanly
    uniq_sets = [int(s) for s in np.unique(set_all)]
    best_set = max(uniq_sets, key=lambda s: float(area_all[set_all == s].sum()))
    sm = set_all == best_set
    p50 = _weighted_percentile(tpm_all[sm], area_all[sm], 50.0)

    r_ang = _rasterize_uv_triangles(uv_all[sm], sz, values=ang_all[sm], group_ids=grp_all[sm])
    r_td = _rasterize_uv_triangles(uv_all[sm], sz, values=tpm_all[sm])
    cov = r_ang["coverage"]

    # 1. UV Layout
    lay = bg.copy()
    lay[cov] = (64, 108, 164)
    lay[r_ang["overlap_shared"]] = (232, 198, 56)
    lay[r_ang["overlap_accidental"]] = (238, 46, 46)
    lay_img = Image.fromarray(lay, mode="RGB")
    # Draw crisp island outline edges (subsampled if huge)
    draw = ImageDraw.Draw(lay_img)
    uv_s = uv_all[sm]
    quv = np.rint(uv_s * 10000.0).astype(np.int64)
    edges_q = np.vstack([quv[:, [0, 1]], quv[:, [1, 2]], quv[:, [2, 0]]])
    edges_f = np.vstack([uv_s[:, [0, 1]], uv_s[:, [1, 2]], uv_s[:, [2, 0]]])
    swap = (edges_q[:, 0, 0] > edges_q[:, 1, 0]) | ((edges_q[:, 0, 0] == edges_q[:, 1, 0]) & (edges_q[:, 0, 1] > edges_q[:, 1, 1]))
    canon = np.where(swap[:, None, None], edges_q[:, ::-1, :], edges_q).reshape(-1, 4)
    _, iu, cu = np.unique(canon, axis=0, return_index=True, return_counts=True)
    bdy_segs = edges_f[iu[cu == 1]] * sz
    for seg in bdy_segs[:4000]:
        draw.line([(float(seg[0, 0]), float(seg[0, 1])), (float(seg[1, 0]), float(seg[1, 1]))], fill=(198, 232, 255), width=1)

    # 2. Stretch Heatmap (1.0x blue -> 2.5x green -> 4.0x red)
    str_c = bg.copy()
    if cov.any():
        t = np.clip((r_ang["scalar_map"] - 1.0) / 3.0, 0.0, 1.0)
        idx = np.clip(np.rint(t * 255.0), 0, 255).astype(np.int32)
        str_c[cov] = _HEAT_LUT[idx[cov]]
    str_img = Image.fromarray(str_c, mode="RGB")

    # 3. Density Heatmap (log2(tpm / p50) in [-2, +1])
    td_c = bg.copy()
    cov_td = r_td["coverage"]
    if cov_td.any() and p50 > 0:
        rl = np.log2(np.maximum(r_td["scalar_map"], 1e-3) / max(p50, 1e-3))
        t = np.clip((rl + 2.0) / 3.0, 0.0, 1.0)
        idx = np.clip(np.rint(t * 255.0), 0, 255).astype(np.int32)
        td_c[cov_td] = _HEAT_LUT[idx[cov_td]]
    td_img = Image.fromarray(td_c, mode="RGB")

    return (
        lay_img.resize((panel_size, panel_size), Image.Resampling.BILINEAR),
        str_img.resize((panel_size, panel_size), Image.Resampling.BILINEAR),
        td_img.resize((panel_size, panel_size), Image.Resampling.BILINEAR),
    )


def _render_checker_4sides(glb_path: Path, panel_size: int = 180) -> Image.Image:
    """Render 4 orthographic sides (Front, Right, Back, Left) with a UV checker texture applied."""
    scene, lo, hi, _, _ = load_scene(glb_path)
    # Swap checker texture onto every primitive that has UVs
    doc = _load_glb(glb_path)
    gltf = doc.gltf
    uv_per_prim: list[np.ndarray | None] = []
    for _, node, world, _ in _instances(gltf):
        for raw in gltf["meshes"][node["mesh"]]["primitives"]:
            if raw.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = _geometry(doc, raw, world)
            a, b, c = pts[faces].transpose(1, 0, 2)
            if not np.any(np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0):
                continue
            if "TEXCOORD_0" in raw["attributes"]:
                uv_per_prim.append(_read_accessor(doc, raw["attributes"]["TEXCOORD_0"], "VEC2").astype(np.float32))
            else:
                uv_per_prim.append(None)

    checker_scene = []
    for (prim, normals), uv in zip(scene, uv_per_prim):
        if uv is not None and len(uv) == len(prim.points):
            cprim = replace(
                prim,
                uv=uv,
                image=_CHECKER_TEX_256,
                factor=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                colors=None,
                sampler={},
            )
        else:
            cprim = replace(prim, factor=np.array([0.85, 0.2, 0.2, 1.0], dtype=np.float32), image=None, colors=None)
        checker_scene.append((cprim, normals))

    half = panel_size // 2
    grid = Image.new("RGB", (panel_size, panel_size), (22, 24, 30))
    light = np.array([-0.3, -0.45, 0.84], dtype=np.float32)
    light /= np.linalg.norm(light)
    f_tiny = load_font(10)
    for vi, vname in enumerate(("front", "right", "back", "left")):
        frame = render(checker_scene, lo, hi, vname, "y_horiz", (False, False), size=128)
        alpha = frame.rgba[..., 3] > 0
        shade = 0.62 + 0.38 * np.clip(np.abs(frame.normal @ light), 0, 1)[..., None]
        rgb = np.where(alpha[..., None], np.clip(frame.rgba[..., :3] * shade, 0, 255), (24, 27, 34)).astype(np.uint8)
        tile = Image.fromarray(rgb, mode="RGB").resize((half, half), Image.Resampling.BILINEAR)
        ImageDraw.Draw(tile).text((3, 2), vname[0].upper(), fill=(255, 220, 90), font=f_tiny)
        grid.paste(tile, ((vi % 2) * half, (vi // 2) * half))
    return grid


def _compose_uv_sheet(rows: list[tuple[str, Path, dict[str, Any]]], sheet_path: Path) -> None:
    """Compose a full Stage 3 UV sheet: per row = UV Layout | 4-Side Checker | Stretch | Density | Metrics Table."""
    width = 1280
    pad = 8
    panel = 176
    header_h = 76
    row_h = panel + 28
    footer_h = 26
    total_h = header_h + len(rows) * (row_h + pad) + pad + footer_h

    sheet = Image.new("RGB", (width, total_h), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    f_title = load_font(17)
    f_sub = load_font(12)
    f_lbl = load_font(12)
    f_tbl = load_font(11)

    cfg = load_stage_thresholds("uv")
    draw.text((pad, 8), "Stage 3: UV Quality — Layout, 4-Side Checker, Stretch & Texel Density Heatmaps", fill=(242, 246, 252), font=f_title)
    draw.text(
        (pad, 31),
        f"Thresholds: ov<={cfg['maxOverlapAreaPct']}% | map=100% | angP95<={cfg['maxAngleStretchP95']}x | "
        f"areaP95<={cfg['maxAreaDistortionP95']}x | tdRatio<={cfg['maxTexelDensityP90P10Ratio']}x | "
        f"pack>={cfg['minPackingEfficiency']*100:.0f}% | flatSeam<={cfg['maxFlatVisibleSeamPct']:.0f}%",
        fill=(170, 180, 196),
        font=f_sub,
    )
    draw.line([(0, 52), (width, 52)], fill=(52, 58, 68), width=1)

    col_titles = ["UV Layout (Red=Overlap)", "4-Side Checker (F/R/B/L)", "Stretch (1x Blue->4x Red)", "Density (0.25x->2x p50)", "Metrics vs Thresholds"]
    xs = [pad, pad + (panel + pad), pad + 2 * (panel + pad), pad + 3 * (panel + pad), pad + 4 * (panel + pad)]
    for x, ct in zip(xs, col_titles):
        draw.text((x, 57), ct, fill=(165, 182, 206), font=f_tbl)
    draw.line([(0, header_h - 2), (width, header_h - 2)], fill=(52, 58, 68), width=1)

    for ri, (label, glb_path, rep) in enumerate(rows):
        y0 = header_h + pad + ri * (row_h + pad)
        passed = rep["passed"]
        border = (52, 184, 104) if passed else (228, 66, 66)
        draw.rectangle([pad - 2, y0 - 1, width - pad + 2, y0 + row_h], fill=(24, 27, 33), outline=border, width=2)

        # Row title bar
        badge_col = (44, 174, 96) if passed else (220, 58, 58)
        draw.rectangle([pad + 2, y0 + 3, pad + 44, y0 + 20], fill=badge_col)
        draw.text((pad + 7, y0 + 4), "PASS" if passed else "FAIL", fill=(255, 255, 255), font=f_tbl)
        draw.text((pad + 50, y0 + 3), label, fill=(238, 242, 248), font=f_lbl)

        lay_im, str_im, td_im = _render_uv_maps(glb_path, panel_size=panel)
        chk_im = _render_checker_4sides(glb_path, panel_size=panel)
        py = y0 + 24
        sheet.paste(lay_im, (xs[0], py))
        sheet.paste(chk_im, (xs[1], py))
        sheet.paste(str_im, (xs[2], py))
        sheet.paste(td_im, (xs[3], py))

        # Metrics table column
        tx = xs[4] + 4
        ty = py + 2
        m = rep["metrics"]
        by_name = {c["name"]: c for c in rep["checks"]}
        table_lines = [
            ("no_overlap", f"Overlap:    {m['overlapAreaPct']:5.2f}% (shr {m['sharedIslandAreaPct']:.1f}%) <= {cfg['maxOverlapAreaPct']}%"),
            ("every_face_mapped", f"Mapped:     {m['mappedFacePct']:5.1f}% ({m['mappedFaces']}/{m['totalFaces']}) == 100%"),
            ("angle_stretch", f"AngStretch: p95={m['p95AngleRatio']:.2f}x >2.5x={m['aboveAngleLimitAreaPct']:.1f}%"),
            ("area_distortion", f"AreaDist:   p95={m['p95AreaRatio']:.2f}x <= {cfg['maxAreaDistortionP95']}x"),
            ("texel_density_uniformity", f"TD Unif:    p90/p10={m['texelDensityRatio']:.2f}x <= {cfg['maxTexelDensityP90P10Ratio']}x"),
            ("texel_density_budget", f"TD Budget:  p50={m['texelDensityP50']:.0f} (tgt {m['targetTexelDensity']:.0f} px/m)"),
            ("island_padding", f"Padding:    min={m['minPaddingPx']:.1f}px close={m['closeBorderPct']:.1f}% (req {m['requiredPaddingPx']:.0f})"),
            ("packing_efficiency", f"Packing:    {m['packingEfficiencyPct']:5.1f}% >= {cfg['minPackingEfficiency']*100:.0f}%"),
            ("seam_placement", f"FlatSeams:  {m['flatVisibleSeamPct']:5.1f}% <= {cfg['maxFlatVisibleSeamPct']:.0f}%"),
        ]
        for k, txt in table_lines:
            ok = by_name[k]["passed"]
            dot_col = (64, 212, 118) if ok else (244, 78, 78)
            draw.ellipse([tx, ty + 3, tx + 8, ty + 11], fill=dot_col)
            draw.text((tx + 13, ty), txt, fill=(224, 230, 240) if ok else (255, 168, 168), font=f_tbl)
            ty += 19

    draw.text(
        (pad, total_h - 20),
        "Columns: [1] UV Layout (Blue=Island, Cyan=Border, Yellow=Shared, Red=Overlap) | [2] 4-Side Checker | [3] Stretch Heat | [4] Density Heat | [5] Check Table",
        fill=(170, 180, 196),
        font=f_tbl,
    )
    save_sheet_jpg(sheet, sheet_path)


def run_stage_uv(sheet_path: Path | None = SHEET_PATH) -> dict[str, Any]:
    rows: list[tuple[str, Path, dict[str, Any]]] = []
    results: dict[str, Any] = {"stage": "uv", "fixtures": {}}

    with TemporaryDirectory() as tmp:
        fixtures = _build_fixtures(Path(tmp))
        for fx in fixtures:
            rep = check_uvs(fx["path"], platform="pc")
            results["fixtures"][fx["id"]] = rep
            if sheet_path is not None:
                rows.append((fx["label"], fx["path"], rep))


        if sheet_path is not None and rows:
            _compose_uv_sheet(rows, sheet_path)
            results["sheetPath"] = str(sheet_path)

    return results


def test_stage_uv_fixtures(tmp_path):
    sheet = tmp_path / SHEET_PATH.name
    res = run_stage_uv(sheet)
    assert sheet.is_file() and sheet.stat().st_size > 15_000

    # Clean UV fixture passes all 9 checks
    clean = res["fixtures"]["clean_uv"]
    assert clean["passed"] is True, clean["defects"]

    # Planted overlap caught
    ov = res["fixtures"]["defect_overlap"]
    assert ov["passed"] is False
    assert "no_overlap" in {c["name"] for c in ov["checks"] if not c["passed"]}

    # Planted stretched island caught
    st = res["fixtures"]["defect_stretch"]
    assert st["passed"] is False
    failed_st = {c["name"] for c in st["checks"] if not c["passed"]}
    assert "angle_stretch" in failed_st

    # Planted uneven density caught
    td = res["fixtures"]["defect_uneven_density"]
    assert td["passed"] is False
    failed_td = {c["name"] for c in td["checks"] if not c["passed"]}
    assert {"texel_density_uniformity", "area_distortion"} <= failed_td

    # Planted unmapped + tight padding + low packing + flat visible seam caught
    bad = res["fixtures"]["defect_unmapped_pack_seam"]
    assert bad["passed"] is False
    failed_bad = {c["name"] for c in bad["checks"] if not c["passed"]}
    assert {"every_face_mapped", "island_padding", "packing_efficiency", "seam_placement"} <= failed_bad


def test_product_delivery_audit_includes_uv_quality(tmp_path: Path):
    """Verify delivery_audit runs check_uvs and flags planted UV defects."""
    chk_2048 = make_checker_png(2048, tiles=16)
    pts, faces, norms, uvs = _clean_box_uv(0.6)
    uv_ov = uvs.copy()
    uv_ov[4:8] = uv_ov[0:4]
    glb = write_glb_parts(
        tmp_path / "overlap.glb",
        [{"name": "Cube", "positions": pts, "faces": faces, "normals": norms, "uvs": uv_ov}],
        images_png=[chk_2048],
    )
    rep = audit_delivery(glb)
    assert rep["uvQuality"] is not None
    assert rep["uvQuality"]["passed"] is False
    assert any("UV 质量检查" in w for w in rep["warnings"])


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
