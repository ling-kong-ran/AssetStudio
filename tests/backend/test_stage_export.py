"""Stage 7 quality tests & sheet: Export and re-import round-trip (GLB, FBX, USD x engine presets)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from core_daemon.stage_quality import check_export_roundtrip, load_stage_thresholds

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

SHEET_PATH = SHEETS_DIR / "export.jpg"

_BLENDER_ROUNDTRIP_SCRIPT = r'''
import json, re, sys, traceback
from pathlib import Path
import bmesh, bpy
from mathutils import Matrix, Vector

REPO_ROOT = Path(sys.argv[sys.argv.index("--") + 3])
sys.path.insert(0, str(REPO_ROOT / "bridges"))
import blender_deliver as bd

def _inspect_meshes(objs, *, fmt=None, file_path=None):
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    tris = 0
    ngons = 0
    for o in objs:
        eo = o.evaluated_get(deps)
        for c in eo.bound_box:
            pts.append(eo.matrix_world @ Vector(c))
        me = eo.to_mesh()
        try:
            bm = bmesh.new()
            bm.from_mesh(me)
            tris += sum(max(0, len(f.verts) - 2) for f in bm.faces)
            ngons += sum(1 for f in bm.faces if len(f.verts) > 4)
            bm.free()
        finally:
            eo.to_mesh_clear()
    if pts:
        mn = [min(p[i] for p in pts) for i in range(3)]
        mx = [max(p[i] for p in pts) for i in range(3)]
        size = [round(mx[i] - mn[i], 5) for i in range(3)]
    else:
        size = [0.0, 0.0, 0.0]
    longest = round(max(size), 5) if size else 0.0
    mats = sorted({s.material.name for o in objs for s in o.material_slots if s.material})
    tex_refs, tex_by_role = bd._count_object_texture_channels(objs)
    if fmt == "usd" and file_path is not None:
        usd_occ_mats = bd._inspect_usd_file_occlusion_materials(Path(file_path))
        if usd_occ_mats:
            for o in objs:
                for s in o.material_slots:
                    m = s.material
                    if not m:
                        continue
                    ch = bd._inspect_material_texture_channels(m)
                    if "occlusion" not in ch and re.sub(r"[^A-Za-z0-9]+", "_", m.name).strip("_").lower() in usd_occ_mats:
                        tex_refs += 1
                        tex_by_role["occlusion"] = tex_by_role.get("occlusion", 0) + 1
    lod_objs = [o for o in objs if "_lod" in o.name.lower()]
    return {
        "triangles": tris,
        "ngons": ngons,
        "lodCount": len(lod_objs) if lod_objs else 1,
        "longest": longest,
        "size": size,
        "names": sorted(o.name for o in objs),
        "materialSlots": mats,
        "materialCount": len(mats),
        "textureRefCount": tex_refs,
        "textureChannels": tex_by_role,
        "nodeScales": [[round(float(v), 5) for v in o.scale] for o in objs],
    }

def _sync_mesh_names(objs):
    # Ensure mesh datablock name matches object name so USD UsdGeomMesh preserves visual names cleanly.
    for o in objs:
        if o.type == "MESH" and o.data and o.data.users == 1:
            o.data.name = o.name

def _export_fmt(objs, out_file: Path, fmt: str, engine: str, prep_dir: Path):
    prep_info = bd._prepare_materials_for_export(objs, fmt, prep_dir)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if fmt == "glb":
        bpy.ops.export_scene.gltf(
            filepath=str(out_file),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_apply=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
        )
    elif fmt == "fbx":
        if engine == "unreal":
            ax_fwd, ax_up = "X", "Z"
        elif engine == "unity":
            ax_fwd, ax_up = "-Z", "Y"
        else:
            ax_fwd, ax_up = "-Y", "Z"
        bpy.ops.export_scene.fbx(
            filepath=str(out_file),
            use_selection=True,
            use_custom_props=True,
            axis_forward=ax_fwd,
            axis_up=ax_up,
            global_scale=1.0,
            apply_scale_options="FBX_SCALE_NONE",
            mesh_smooth_type="FACE",
            use_tspace=True,
            path_mode="COPY",
            embed_textures=True,
        )
    elif fmt == "usd":
        bpy.ops.wm.usd_export(
            filepath=str(out_file),
            selected_objects_only=True,
            export_materials=True,
            export_uvmaps=True,
            export_normals=True,
        )
        bd._patch_usd_occlusion_maps(out_file, prep_info["usdOcclusionBindings"])
    else:
        raise ValueError(f"Unsupported format {fmt}")
    return prep_info

def _import_fmt(in_file: Path, fmt: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if fmt == "glb":
        bpy.ops.import_scene.gltf(filepath=str(in_file))
    elif fmt == "fbx":
        bpy.ops.import_scene.fbx(filepath=str(in_file))
    elif fmt == "usd":
        bpy.ops.wm.usd_import(filepath=str(in_file))
    bpy.context.view_layer.update()
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]

def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    out_json = Path(args[1])
    out_dir = Path(spec["workDir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for job in spec["jobs"]:
        jid = job["id"]
        src_glb = Path(job["source"])
        engines = job["engines"]
        formats = job["formats"]
        save_preview_fmts = set(job.get("savePreviewFormats") or [])

        # Load source once, bake world transforms cleanly, save clean .blend baseline
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(src_glb))
        bpy.context.view_layer.update()
        src_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        for o in src_objs:
            mw = o.matrix_world.copy()
            if o.parent is not None:
                o.parent = None
                o.matrix_world = mw
            o.data.transform(o.matrix_world)
            o.matrix_world = Matrix.Identity(4)
            o.data.update()
        _sync_mesh_names(src_objs)
        expected = _inspect_meshes(src_objs)
        base_blend = out_dir / f"{jid}_base.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(base_blend))

        for eng in engines:
            for fmt in formats:
                bpy.ops.wm.open_mainfile(filepath=str(base_blend))
                objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
                ext = "usdc" if fmt == "usd" else fmt
                exp_dir = out_dir / f"{jid}_{eng}_{fmt}"
                exp_dir.mkdir(parents=True, exist_ok=True)
                exp_file = exp_dir / f"{jid}_{eng}.{ext}"
                prep_dir = exp_dir / "_unpacked"
                err = None
                reimp = None
                preview_glb = None
                try:
                    prep_info = _export_fmt(objs, exp_file, fmt, eng, prep_dir)
                    re_objs = _import_fmt(exp_file, fmt)
                    reimp = _inspect_meshes(re_objs, fmt=fmt, file_path=exp_file)
                    reimp["explainedUnsupportedTextureRefs"] = prep_info["explainedUnsupportedCount"]
                    reimp["explainedUnsupportedMaps"] = prep_info["explainedUnsupportedMaps"]
                    reimp["notices"] = prep_info["notices"]
                    if eng == engines[0] and fmt in save_preview_fmts and re_objs:
                        preview_glb = str(out_dir / f"{jid}_reimp_{fmt}.glb")
                        bpy.ops.object.select_all(action="DESELECT")
                        for o in re_objs:
                            o.select_set(True)
                        bpy.ops.export_scene.gltf(
                            filepath=preview_glb,
                            export_format="GLB",
                            use_selection=True,
                            export_yup=True,
                            export_apply=True,
                            export_materials="NONE",
                        )
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                rows.append({
                    "id": jid,
                    "engine": eng,
                    "format": fmt,
                    "expected": expected,
                    "reimported": reimp,
                    "error": err,
                    "previewGlb": preview_glb,
                })

    out_json.write_text(json.dumps({"ok": True, "rows": rows}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
'''


def _find_blender() -> str:
    env_b = os.environ.get("ASSET_STUDIO_BLENDER")
    if env_b and Path(env_b).is_file():
        return env_b
    cand = Path("/home/workspace/as-env/blender-5.2.2-linux-x64/blender")
    if cand.is_file():
        return str(cand)
    raise RuntimeError("Blender binary not found; set ASSET_STUDIO_BLENDER")


def _make_asymmetric_fixture(path: Path) -> Path:
    """Asymmetric 2-part, 2-material textured prop (0.8w x 1.1h x 0.5d) so any axis swap is obvious."""
    chk = make_checker_png(256, tiles=8)
    base_p, base_f, base_n, base_u = make_box_mesh((0.8, 0.4, 0.5), (0.0, 0.2, 0.0))
    tower_p, tower_f, tower_n, tower_u = make_box_mesh((0.35, 0.7, 0.28), (-0.18, 0.75, 0.06))
    mats = [
        {"name": "BaseMetal", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.4, "metallicFactor": 0.8}},
        {"name": "TowerPaint", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.7, "metallicFactor": 0.1}},
    ]
    return write_glb_parts(
        path,
        [
            {"name": "BaseBlock", "positions": base_p, "faces": base_f, "normals": base_n, "uvs": base_u, "material": 0},
            {"name": "TowerArm", "positions": tower_p, "faces": tower_f, "normals": tower_n, "uvs": tower_u, "material": 1},
        ],
        materials=mats,
        images_png=[chk],
    )


def _compose_export_sheet(
    table_rows: list[dict[str, Any]],
    visual_pairs: list[tuple[str, Path, dict[str, Path]]],
    sheet_path: Path,
) -> None:
    """Render Stage 7 sheet: one table per format (GLB, FBX, USD) + Source vs Re-imported renders."""
    width = 1280
    pad = 10
    header_h = 58
    f_title = load_font(17)
    f_sub = load_font(12)
    f_sec = load_font(13)
    f_tbl = load_font(11)

    formats = ["glb", "fbx", "usd"]
    by_fmt = {fmt: [r for r in table_rows if r["format"] == fmt] for fmt in formats}
    max_rows_fmt = max((len(v) for v in by_fmt.values()), default=1)
    table_row_h = 18
    table_block_h = 34 + (max_rows_fmt + 1) * table_row_h + 10

    # Side-by-side renders: 4 rows (fixture + 3 real models), each row has Source | Re-imp GLB | Re-imp FBX | Re-imp USD
    panel = 152
    vis_row_h = panel + 24
    vis_block_h = 30 + len(visual_pairs) * (vis_row_h + pad)
    footer_h = 26
    total_h = header_h + pad + table_block_h + pad + vis_block_h + footer_h

    sheet = Image.new("RGB", (width, total_h), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)

    cfg = load_stage_thresholds("export")
    draw.text((pad, 8), "Stage 7: Export & Re-Import Round-Trip — Per-Format Tables & Source vs Re-Imported", fill=(242, 246, 252), font=f_title)
    draw.text(
        (pad, 31),
        f"Thresholds: tris<={cfg['maxTriangleErrPct']}% | scale<={cfg['maxScaleErrPct']}% | per-axis<={cfg['maxAxisSizeErrPct']}% | "
        f"|nodeS-1|<={cfg['maxNodeScaleErr']} | names, material slots & texture refs preserved",
        fill=(170, 180, 196),
        font=f_sub,
    )
    draw.line([(0, header_h - 2), (width, header_h - 2)], fill=(52, 58, 68), width=1)

    # Top: 3 side-by-side tables (one per format: GLB, FBX, USD)
    col_w = (width - pad * 4) // 3
    ty0 = header_h + pad
    for fi, fmt in enumerate(formats):
        x0 = pad + fi * (col_w + pad)
        frows = by_fmt[fmt]
        n_pass = sum(1 for r in frows if r["report"]["passed"])
        bcol = (52, 184, 104) if n_pass == len(frows) else (228, 66, 66)
        draw.rectangle([x0, ty0, x0 + col_w, ty0 + table_block_h], fill=(24, 27, 33), outline=bcol, width=2)
        draw.text((x0 + 8, ty0 + 7), f"{fmt.upper()} Round-Trip ({n_pass}/{len(frows)} PASS)", fill=(240, 244, 250), font=f_sec)
        y = ty0 + 28
        draw.text((x0 + 8, y), "Asset/Eng     Sc%  Ax% Nm  Mat   Tex   Tr OK", fill=(158, 174, 196), font=f_tbl)
        draw.line([(x0 + 4, y + 15), (x0 + col_w - 4, y + 15)], fill=(56, 62, 74), width=1)
        y += table_row_h
        for r in frows:
            rep = r["report"]
            m = rep["metrics"]
            by_c = {c["name"]: c["passed"] for c in rep["checks"]}
            tag = f"{r['id'][:7]}/{r['engine'][:3]}"
            ok_s = "PASS" if rep["passed"] else "FAIL"
            exp_sup = m.get("supportedExpectedTextureRefs", m["expectedTextureRefs"])
            expl_n = m.get("explainedUnsupportedTextureRefs", 0)
            tex_s = f"{m['reimportedTextureRefs']:2d}/{exp_sup:<2d}" + (f"+{expl_n}" if expl_n else "")
            mat_s = f"{m['reimportedMaterialCount']:2d}/{m['expectedMaterialCount']:<2d}"
            line = (
                f"{tag:11s} {m['scaleErrPct']:4.1f} {m['maxAxisErrPct']:4.1f} "
                f"{'ok' if by_c['names_preserved'] else 'NO':2s} "
                f"{mat_s:5s} {tex_s:8s} "
                f"{'ok' if by_c['counts_preserved'] else 'NO':2s} {ok_s}"
            )
            draw.text((x0 + 8, y), line, fill=(216, 238, 224) if rep["passed"] else (255, 152, 152), font=f_tbl)
            y += table_row_h

    # Bottom: Source vs Re-imported renders (4 columns per row: Source, GLB, FBX, USD + notes)
    vy0 = ty0 + table_block_h + pad
    draw.text((pad, vy0 + 2), "Visual Round-Trip: Source Beside Re-Imported (GLB / FBX / USD)", fill=(235, 240, 248), font=f_sec)
    vxs = [pad, pad + (panel + pad), pad + 2 * (panel + pad), pad + 3 * (panel + pad), pad + 4 * (panel + pad)]

    for ri, (label, src_glb, re_glbs) in enumerate(visual_pairs):
        y0 = vy0 + 26 + ri * (vis_row_h + pad)
        # Check if all formats passed for this model's generic preset
        model_rows = [r for r in table_rows if r["id"] == label.split(":")[0]]
        all_ok = all(r["report"]["passed"] for r in model_rows) if model_rows else True
        border = (52, 184, 104) if all_ok else (228, 66, 66)
        draw.rectangle([pad - 2, y0 - 1, width - pad + 2, y0 + vis_row_h], fill=(24, 27, 33), outline=border, width=2)
        draw.text((pad + 6, y0 + 4), label, fill=(238, 242, 248), font=f_sub)

        src_parts = load_glb_world_parts(src_glb)
        pts0 = np.vstack([p["points"] for p in src_parts])
        bounds0 = (pts0.min(axis=0), pts0.max(axis=0))
        palette = [(146, 174, 208), (196, 156, 118), (138, 190, 152), (186, 144, 196)]

        def _render_path(p: Path | None, tag_txt: str, tint_ok: bool = True) -> Image.Image:
            if p is None or not p.is_file():
                im = Image.new("RGB", (panel, panel), (36, 22, 24))
                ImageDraw.Draw(im).text((12, panel // 2 - 8), f"{tag_txt}: FAILED", fill=(255, 120, 120), font=f_tbl)
                return im
            parts = load_glb_world_parts(p)
            meshes = [(pt["points"], pt["faces"], palette[i % len(palette)]) for i, pt in enumerate(parts)]
            im = render_shaded_tile(meshes, panel, panel, azimuth_deg=34.0, elevation_deg=20.0, bounds=bounds0)
            ImageDraw.Draw(im).text((4, panel - 15), tag_txt, fill=(220, 236, 250) if tint_ok else (255, 140, 140), font=f_tbl)
            return im

        py = y0 + 22
        sheet.paste(_render_path(src_glb, "SOURCE"), (vxs[0], py))
        for fi, fmt in enumerate(formats):
            r_match = next((r for r in model_rows if r["format"] == fmt), None)
            ok_f = r_match["report"]["passed"] if r_match else False
            sheet.paste(_render_path(re_glbs.get(fmt), f"RE-{fmt.upper()}", tint_ok=ok_f), (vxs[fi + 1], py))

        # Summary notes column
        tx = vxs[4] + 4
        ty = py + 4
        for fmt in formats:
            f_list = [r for r in model_rows if r["format"] == fmt]
            if not f_list:
                continue
            r0 = f_list[0]
            rep = r0["report"]
            m = rep["metrics"]
            ok = all(x["report"]["passed"] for x in f_list)
            draw.ellipse([tx, ty + 3, tx + 8, ty + 11], fill=(64, 212, 118) if ok else (244, 78, 78))
            expl_n = m.get("explainedUnsupportedTextureRefs", 0)
            tex_note = f"{m['reimportedTextureRefs']}/{m.get('supportedExpectedTextureRefs', m['expectedTextureRefs'])}" + (f"(+{expl_n} AO n/a)" if expl_n else "")
            msg = (
                f"{fmt.upper()}: tris={m['reimportedTriangles']} size={m['reimportedSize']} mats={m['reimportedMaterialCount']} tex={tex_note}"
                if ok
                else f"{fmt.upper()} FAIL: {'; '.join(rep['defects'])}"
            )
            draw.text((tx + 13, ty), msg[:80], fill=(220, 232, 242) if ok else (255, 158, 158), font=f_tbl)
            ty += 24
            if not ok and len(msg) > 80:
                draw.text((tx + 13, ty - 6), msg[80:160], fill=(255, 158, 158), font=f_tbl)
                ty += 16

    draw.text(
        (pad, total_h - 20),
        "All GLB/FBX/USD round-trips executed in a single Blender 5.2 process via export + fresh-scene re-import.",
        fill=(170, 180, 196),
        font=f_tbl,
    )
    save_sheet_jpg(sheet, sheet_path)


def run_stage_export(sheet_path: Path | None = SHEET_PATH) -> dict[str, Any]:
    """Run planted round-trip defect unit checks + live Blender GLB/FBX/USD round-trips in ONE Blender process."""
    results: dict[str, Any] = {"stage": "export", "fixtures": {}, "roundtrips": [], "real": {}}

    # 1. Synthetic planted round-trip defect checks (verify every check fails on its planted bug)
    exp_base = {
        "triangles": 24,
        "lodCount": 1,
        "longest": 1.1,
        "size": [0.8, 0.5, 1.1],
        "names": ["BaseBlock", "TowerArm"],
        "materialSlots": ["BaseMetal", "TowerPaint"],
        "materialCount": 2,
        "textureRefCount": 2,
    }
    results["fixtures"]["clean_snapshot"] = check_export_roundtrip(
        exp_base,
        {**exp_base, "nodeScales": [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], "ngons": 0},
        fmt="glb",
        engine="generic",
    )
    results["fixtures"]["defect_scale_cm"] = check_export_roundtrip(
        exp_base,
        {**exp_base, "longest": 110.0, "size": [80.0, 50.0, 110.0], "nodeScales": [[100.0, 100.0, 100.0]], "ngons": 0},
        fmt="fbx",
        engine="unreal",
    )
    results["fixtures"]["defect_axes_swapped"] = check_export_roundtrip(
        exp_base,
        {**exp_base, "longest": 1.1, "size": [0.8, 1.1, 0.5], "nodeScales": [[1.0, 1.0, 1.0]], "ngons": 0},
        fmt="fbx",
        engine="unity",
    )
    results["fixtures"]["defect_lost_meta_and_tris"] = check_export_roundtrip(
        exp_base,
        {
            "triangles": 18,
            "lodCount": 1,
            "longest": 1.1,
            "size": [0.8, 0.5, 1.1],
            "names": ["Cube"],
            "materialSlots": ["BaseMetal"],
            "materialCount": 1,
            "textureRefCount": 0,
            "nodeScales": [[1.0, 1.0, 1.0]],
            "ngons": 0,
        },
        fmt="usd",
        engine="generic",
    )

    # 2. Real Blender 5.2 export + re-import batch in ONE single Blender process
    with TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        fx_glb = _make_asymmetric_fixture(tmp_p / "asymmetric_prop.glb")
        jobs: list[dict[str, Any]] = [
            {
                "id": "fixture",
                "source": str(fx_glb),
                "engines": ["generic", "unreal", "unity", "godot"],
                "formats": ["glb", "fbx", "usd"],
                "savePreviewFormats": ["glb", "fbx", "usd"],
            }
        ]
        for name, info in REAL_MODELS.items():
            if info["path"].is_file():
                # Run boombox across all 4 engines x 3 formats; stall & robot across generic x 3 formats (fast & thorough!)
                engs = ["generic", "unreal", "unity", "godot"] if name == "boombox" else ["generic"]
                jobs.append({
                    "id": name,
                    "source": str(info["path"]),
                    "engines": engs,
                    "formats": ["glb", "fbx", "usd"],
                    "savePreviewFormats": ["glb", "fbx", "usd"],
                })

        script_p = tmp_p / "roundtrip_runner.py"
        spec_p = tmp_p / "roundtrip_spec.json"
        out_p = tmp_p / "roundtrip_out.json"
        script_p.write_text(_BLENDER_ROUNDTRIP_SCRIPT, encoding="utf-8")
        spec_p.write_text(json.dumps({"workDir": str(tmp_p / "rt_work"), "jobs": jobs}, indent=2), encoding="utf-8")

        blender = _find_blender()
        repo_root = Path(__file__).resolve().parents[2]
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", str(script_p), "--", str(spec_p), str(out_p), str(repo_root)],
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        if proc.returncode != 0 or not out_p.is_file():
            raise RuntimeError(f"Blender round-trip failed (rc={proc.returncode}): {proc.stderr[-800:]}")

        raw_out = json.loads(out_p.read_text(encoding="utf-8"))
        table_rows: list[dict[str, Any]] = []
        preview_map: dict[str, dict[str, Path]] = {}

        for row in raw_out["rows"]:
            if row.get("error") or row.get("reimported") is None:
                rep = {
                    "stage": "export",
                    "format": row["format"],
                    "engine": row["engine"],
                    "passed": False,
                    "checks": [{"name": "export_reimport", "passed": False, "value": 0, "threshold": "no error", "detail": str(row.get("error"))}],
                    "defects": [str(row.get("error"))],
                    "metrics": {
                        "scaleErrPct": 100.0,
                        "maxAxisErrPct": 100.0,
                        "reimportedMaterialCount": 0,
                        "expectedMaterialCount": row["expected"]["materialCount"],
                        "reimportedTextureRefs": 0,
                        "reimportedTriangles": 0,
                        "reimportedSize": [0, 0, 0],
                    },
                }
            else:
                rep = check_export_roundtrip(
                    row["expected"],
                    row["reimported"],
                    fmt=row["format"],
                    engine=row["engine"],
                )
            entry = {"id": row["id"], "engine": row["engine"], "format": row["format"], "report": rep}
            table_rows.append(entry)
            results["roundtrips"].append(entry)
            if row.get("previewGlb"):
                preview_map.setdefault(row["id"], {})[row["format"]] = Path(row["previewGlb"])

        # Aggregate per-real-model summary
        for name in REAL_MODELS:
            m_rows = [r for r in table_rows if r["id"] == name]
            if not m_rows:
                continue
            all_checks = []
            all_defects = []
            for mr in m_rows:
                tag = f"{mr['engine']}/{mr['format']}"
                for c in mr["report"]["checks"]:
                    all_checks.append({**c, "name": f"{tag}:{c['name']}"})
                for d in mr["report"]["defects"]:
                    all_defects.append(f"{tag}: {d}")
            results["real"][name] = {
                "stage": "export",
                "passed": all(mr["report"]["passed"] for mr in m_rows),
                "checks": all_checks,
                "defects": all_defects,
                "roundtrips": m_rows,
            }

        if sheet_path is not None:
            visual_pairs: list[tuple[str, Path, dict[str, Path]]] = [
                ("fixture: Asymmetric 2-Mat Prop (generic)", fx_glb, preview_map.get("fixture", {})),
            ]
            for name, info in REAL_MODELS.items():
                if info["path"].is_file():
                    visual_pairs.append((f"{name}: {info['label']}", info["path"], preview_map.get(name, {})))
            _compose_export_sheet(table_rows, visual_pairs, sheet_path)
            results["sheetPath"] = str(sheet_path)

    return results


def test_stage_export_roundtrip_fixtures_and_real_models():
    res = run_stage_export(SHEET_PATH)
    assert SHEET_PATH.is_file() and SHEET_PATH.stat().st_size > 15_000

    # Planted snapshot defects are caught cleanly
    assert res["fixtures"]["clean_snapshot"]["passed"] is True

    d_sc = res["fixtures"]["defect_scale_cm"]
    assert d_sc["passed"] is False
    assert {"scale_preserved", "axes_preserved"} <= {c["name"] for c in d_sc["checks"] if not c["passed"]}

    d_ax = res["fixtures"]["defect_axes_swapped"]
    assert d_ax["passed"] is False
    assert "axes_preserved" in {c["name"] for c in d_ax["checks"] if not c["passed"]}

    d_meta = res["fixtures"]["defect_lost_meta_and_tris"]
    assert d_meta["passed"] is False
    assert {"names_preserved", "material_slots_preserved", "texture_refs_preserved", "counts_preserved"} <= {
        c["name"] for c in d_meta["checks"] if not c["passed"]
    }

    # Synthetic asymmetric fixture survives ALL 4 engines x 3 formats (12/12) in live Blender 5.2!
    fx_rows = [r for r in res["roundtrips"] if r["id"] == "fixture"]
    assert len(fx_rows) == 12
    for r in fx_rows:
        assert r["report"]["passed"] is True, f"fixture {r['engine']}/{r['format']} failed: {r['report']['defects']}"

    # All three real models were round-tripped across GLB, FBX, USD and MUST pass!
    assert set(res["real"].keys()) == {"stall", "robot", "boombox"}
    for model_name in ("stall", "robot", "boombox"):
        rep = res["real"][model_name]
        assert rep["passed"] is True, f"{model_name} failed export round-trip: {rep['defects']}"

    # Verify FBX carries Roughness & Metallic (unpacked from ORM) and records AO limitation in notices;
    # Verify USD carries Occlusion (UsdPreviewSurface.inputs:occlusion) + all ORM channels (0 unexplained loss).
    robot_fbx = next(r for r in res["roundtrips"] if r["id"] == "robot" and r["format"] == "fbx")
    assert robot_fbx["report"]["metrics"]["reimportedTextureRefs"] == 56  # 14 slots x (BaseColor, Normal, Roughness, Metallic)
    assert robot_fbx["report"]["metrics"]["explainedUnsupportedTextureRefs"] == 14  # 14 slots x AO
    assert any("AO" in n or "Occlusion" in n for n in robot_fbx["report"]["metrics"]["notices"])

    robot_usd = next(r for r in res["roundtrips"] if r["id"] == "robot" and r["format"] == "usd")
    assert robot_usd["report"]["metrics"]["reimportedTextureRefs"] == 70  # 14 slots x all 5 maps including Occlusion!
    assert robot_usd["report"]["metrics"]["explainedUnsupportedTextureRefs"] == 0


def test_export_roundtrip_explained_vs_unexplained_texture_drops():
    """Explained format-unsupported maps need explicit notices; unexplained drops still fail."""
    exp = {
        "triangles": 24,
        "lodCount": 1,
        "longest": 1.0,
        "size": [1.0, 1.0, 1.0],
        "names": ["Box"],
        "materialSlots": ["Mat"],
        "materialCount": 1,
        "textureRefCount": 5,
    }
    # 1. Dropped 1 map WITH explanation & notice -> passes as explained (4/4 supported = 100%)
    rep_ok = check_export_roundtrip(
        exp,
        {
            **exp,
            "textureRefCount": 4,
            "explainedUnsupportedTextureRefs": 1,
            "explainedUnsupportedMaps": [{"format": "fbx", "material": "Mat", "channel": "occlusion", "slotCount": 1}],
            "notices": ["FBX 材质格式不支持独立 AO 贴图通道"],
        },
        fmt="fbx",
        engine="generic",
    )
    assert rep_ok["passed"] is True, rep_ok["defects"]
    assert rep_ok["metrics"]["explainedUnsupportedTextureRefs"] == 1

    # 2. Claiming explainedUnsupportedTextureRefs WITHOUT notices -> ignored -> 4/5 = 80% < 90% -> FAILS!
    rep_no_notice = check_export_roundtrip(
        exp,
        {
            **exp,
            "textureRefCount": 4,
            "explainedUnsupportedTextureRefs": 1,
            "explainedUnsupportedMaps": [],
            "notices": [],
        },
        fmt="fbx",
        engine="generic",
    )
    assert rep_no_notice["passed"] is False
    assert "texture_refs_preserved" in {c["name"] for c in rep_no_notice["checks"] if not c["passed"]}

    # 3. Dropping a supported map (e.g. roughness lost: 3/4 supported = 75%) -> FAILS even with AO explained!
    rep_lost_rgh = check_export_roundtrip(
        exp,
        {
            **exp,
            "textureRefCount": 3,
            "explainedUnsupportedTextureRefs": 1,
            "explainedUnsupportedMaps": [{"format": "fbx", "material": "Mat", "channel": "occlusion", "slotCount": 1}],
            "notices": ["FBX 材质格式不支持独立 AO 贴图通道"],
        },
        fmt="fbx",
        engine="generic",
    )
    assert rep_lost_rgh["passed"] is False
    assert "texture_refs_preserved" in {c["name"] for c in rep_lost_rgh["checks"] if not c["passed"]}
