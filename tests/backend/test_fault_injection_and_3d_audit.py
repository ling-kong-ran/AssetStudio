"""Fault-Injection & 3D Interface Audit Verification Suite (Zero-LLM, Deterministic).

Validates every architectural upgrade from the GPT-6.2-Astra review:
  1. Crossbeam proud-step fault injection (+40mm) vs flush local-tangent crossbeam (0 defects)
  2. Proud surface panel fault injection (+45mm outward offset) vs BVH `surface_conform_panel` (0 defects)
  3. Flipped-normal winding fault masked by `doubleSided` (`use_backface_culling=False`) -> caught as P0
  4. Part-ID hotspot attribution + symmetric Interior Edge Precision penalty + `min_edge < 58` gate bugfix
  5. Exposure-only control -> 0 3D interface geometry regressions while only visual tone changes
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core_daemon import blueprint_vision as bv

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "bridges" / "blender_session_runner.py"


def _find_blender() -> str | None:
    env_bin = os.environ.get("BLENDER_EXECUTABLE") or os.environ.get("ASSET_STUDIO_BLENDER_PATH")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    try:
        from core_daemon import editors

        info = editors.discover_editor("blender")
        exe = (info or {}).get("path") or (info or {}).get("executable")
        if exe and Path(str(exe)).is_file():
            return str(exe)
    except Exception:
        pass
    for cand in (
        r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
    ):
        if Path(cand).is_file():
            return cand
    return None


def _run_blender_audit(tmp_path: Path, script_code: str) -> dict:
    blender = _find_blender()
    if not blender:
        pytest.skip("Blender executable not available")
    tmp_path.mkdir(parents=True, exist_ok=True)
    sp = tmp_path / "scene_build.py"
    sp.write_text(script_code, encoding="utf-8")
    req_p = tmp_path / "req.json"
    out_p = tmp_path / "out.json"
    blend_p = tmp_path / "session.blend"
    req_p.write_text(
        json.dumps(
            {
                "op": "exec",
                "blend_path": str(blend_p),
                "script_path": str(sp),
                "clear_scene": True,
                "save_blend": True,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [blender, "--background", "--factory-startup", "--python", str(RUNNER_PATH), "--", str(blend_p), str(req_p), str(out_p)],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"Blender failed: {proc.stderr[-500:]}"
    return json.loads(out_p.read_text(encoding="utf-8"))


def test_fault_injection_crossbeam_panel_winding_and_exposure_control(tmp_path: Path):
    """Real Blender 5.2 BVH fault injection:
    - Clean host-conformed scene (flush crossbeam + surface_conform_panel + closed hull) -> 0 3D P0 defects!
    - Inject +42mm crossbeam lift, +45mm proud panel offset, and flipped winding masked by doubleSided ->
      catches all 3 exact part names with millimeter measurements and caps local_cv <= 50!
    """
    clean_script = """
import math, bpy
import assetstudio_hardsurface_kit as hsk
bpy.ops.wm.read_factory_settings(use_empty=True)
pal = {key: bpy.data.materials.new(key) for key in ("silver", "purple")}
# 1. Clean curved hull shell
rows = []
for i in range(16):
    y = -1.5 + 3.0 * i / 15.0
    hw = 0.65 * (0.35 + 0.65 * math.sin(math.pi * (0.1 + 0.8 * i / 15.0)))
    ring = []
    for j in range(17):
        ang = math.pi * j / 16.0
        ring.append((-math.cos(ang) * hw, y, 0.8 - 0.6 * math.sin(ang)))
    rows.append(ring)
hull = hsk.loft_rings("Hull_MainBody", rows, pal["silver"], cap=True)
# 2. A declared joint between two flat reference surfaces.
for sign, name in ((-1, "host_a"), (1, "host_b")):
    hsk.bevel_box(name, (0, sign * 0.29, 0.70), (0.8, 0.48, 0.04), pal["silver"], bevel=0)
joint = hsk.bevel_box("member_01", (0, 0, 0.7125), (0.8, 0.1, 0.024), pal["silver"], bevel=0)
joint["as_interface_type"] = "flush_joint"
joint["as_host_name"] = "host_a,host_b"
joint["as_max_proud_mm"] = 10.0
# 3. Host-conformed purple inlay panel (projected onto Hull_MainBody BVH -> 0 defects!)
hsk.surface_conform_panel(
    "member_02",
    hull,
    y_start=0.2,
    y_end=1.1,
    z_bot_func=lambda t: 0.45 + 0.15 * t,
    z_top_func=lambda t: 0.72 + 0.04 * t,
    side_sign=1.0,
    mat=pal["purple"],
    thickness=0.012,
    recess_into_host=0.008,
    end_taper_frac=0.14,
)
"""
    clean_res = _run_blender_audit(tmp_path / "clean", clean_script)
    clean_ia = clean_res["interfaceAudit"]
    assert clean_ia["ok"] is True
    assert clean_ia["p0Count"] == 0, f"Expected 0 P0 defects on clean host-conformed scene, got: {clean_ia['defects']}"

    # Exposure-only control: identical geometry with brighter world exposure -> still 0 3D interface defects!
    exposure_script = clean_script + "\nbpy.context.scene.view_settings.exposure = 1.8\n"
    exp_res = _run_blender_audit(tmp_path / "exposure_ctrl", exposure_script)
    assert exp_res["interfaceAudit"]["p0Count"] == 0

    # Fault injection: +42mm crossbeam lift, +45mm proud panel shift, and inverted winding masked by doubleSided!
    fault_script = clean_script + """
import bmesh
# Fault 1: lift member_01 by +42mm
cb = bpy.data.objects["member_01"]
cb.location.z += 0.042
# Fault 2: push member_02 outward along +X by +48mm
pnl = bpy.data.objects["member_02"]
pnl.location.x += 0.048
# Fault 3: create closed solid with inverted normals + doubleSided material (use_backface_culling=False)
bad = hsk.bevel_box("Hull_FlippedPatch", (0.0, 0.0, 0.5), (0.3, 0.3, 0.3), pal["silver"], bevel=0.01)
bm = bmesh.new()
bm.from_mesh(bad.data)
bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
bm.to_mesh(bad.data)
bm.free()
bad_mat = pal["silver"].copy()
bad_mat.use_backface_culling = False
bad.data.materials[0] = bad_mat
"""
    fault_res = _run_blender_audit(tmp_path / "faulty", fault_script)
    ia = fault_res["interfaceAudit"]
    assert ia["p0Count"] >= 3, f"Expected >=3 P0 defects on fault-injected scene, got: {ia}"
    by_part = {d["partName"]: d for d in ia["defects"]}
    assert "member_01" in by_part and by_part["member_01"]["severity"] == "P0"
    assert by_part["member_01"]["measurementMm"]["foreStepMm"] >= 35.0
    assert "member_02" in by_part and by_part["member_02"]["severity"] == "P0"
    assert "Hull_FlippedPatch" in by_part and by_part["Hull_FlippedPatch"]["interfaceType"] == "winding_check"
    assert by_part["Hull_FlippedPatch"]["measurementMm"]["maskedByDoubleSided"] is True

    # Verify critic_audit merges 3D P0 defects & strictly caps score!
    rep = bv._build_local_cv_critic_report(
        dual_diff={"overallScore": 92.0, "perView": {"top": {"silhouetteIoU": 95.0, "edgeScore": 90.0}}, "contractViolations": []},
        microscope={"zones": {"TOP_FULL": {"shadingNccPct": 90.0}}},
        interface_audit=ia,
    )
    assert rep["criticScore"] <= 50.0, f"3D P0 defects must cap critic score harshly, got {rep['criticScore']}"
    assert rep["interfaceDefectCount"] >= 3

    # Fault 4: Coplanar Z-fighting shell overlap (two primary hull shells sharing same inner wall plane < 4.5mm)
    zf_script = clean_script + """
# Duplicate hull inner strip shifted by only 1mm -> severe coplanar Z-fighting!
dup_rows = []
for i in range(16):
    y = -1.5 + 3.0 * i / 15.0
    hw = 0.65 * (0.35 + 0.65 * math.sin(math.pi * (0.1 + 0.8 * i / 15.0))) + 0.001
    ring = []
    for j in range(17):
        ang = math.pi * j / 16.0
        ring.append((-math.cos(ang) * hw, y, 0.8 - 0.6 * math.sin(ang)))
    dup_rows.append(ring)
hsk.loft_rings("Hull_SternOverlap", dup_rows, pal["silver"], cap=True)
"""
    zf_res = _run_blender_audit(tmp_path / "zfighting", zf_script)
    zf_types = [d.get("interfaceType") for d in zf_res["interfaceAudit"]["defects"]]
    assert "coplanar_zfighting" in zf_types, f"Expected coplanar_zfighting P0 defect, got: {zf_res['interfaceAudit']}"


def test_part_id_attribution_edge_precision_and_min_edge_gate_bugfix(tmp_path: Path):
    """Verify:
    1. Part-ID map attributes hotspots directly to exact 3D source part names & preserves `box` + `boxNorm`.
    2. Symmetric Interior Edge Precision penalizes spurious hard-splice edges not in reference.
    3. `min_edge < 58` gate bugfix fires even when only `interiorEdgeRecall` is present (no `edgeScore` key!).
    """
    # Build synthetic 2x2 reference sheet (clean silver rect with 1 vertical groove)
    ref_sheet = Image.new("RGB", (512, 512), (245, 246, 250))
    for ox, oy in ((0, 0), (256, 0), (0, 256), (256, 256)):
        dr = ImageDraw.Draw(ref_sheet)
        dr.rectangle((ox + 48, oy + 64, ox + 208, oy + 192), fill=(150, 152, 160), outline=(90, 92, 100), width=2)
        dr.line((ox + 128, oy + 68, ox + 128, oy + 188), fill=(50, 52, 58), width=3)
    ref_p = tmp_path / "ref_4view.png"
    ref_sheet.save(ref_p)

    # Render has same silhouette + same center line PLUS 6 extra spurious grid splice lines & a dark defect patch on right!
    ren_views = {}
    pid_views = {}
    for k in ("top", "side", "front", "iso"):
        im = Image.new("RGB", (256, 256), (235, 236, 240))
        dr = ImageDraw.Draw(im)
        dr.rectangle((48, 64, 208, 192), fill=(150, 152, 160), outline=(90, 92, 100), width=2)
        dr.line((128, 68, 128, 188), fill=(50, 52, 58), width=3)
        # Spurious blocky splice seams
        for gx in (72, 92, 110, 146, 166, 186):
            dr.line((gx, 68, gx, 188), fill=(35, 35, 40), width=2)
        # Dark defect block over right part (PartID=2 -> "Nacelle_Right")
        dr.rectangle((152, 96, 196, 160), fill=(24, 24, 28))
        rp = tmp_path / f"ren_{k}.png"
        im.save(rp)
        ren_views[k] = str(rp)

        # Matching Part-ID flat image: left half = ID 1 (Hull_MainBody), right half = ID 2 (Nacelle_Right)
        pid_im = Image.new("RGB", (256, 256), (0, 0, 0))
        pdr = ImageDraw.Draw(pid_im)
        pdr.rectangle((48, 64, 128, 192), fill=(1, 0, 0))
        pdr.rectangle((129, 64, 208, 192), fill=(2, 0, 0))
        pp = tmp_path / f"pid_{k}.png"
        pid_im.save(pp)
        pid_views[k] = str(pp)

    legend = {"1": "Hull_MainBody", "2": "Nacelle_Right"}
    dd = bv.compute_dual_layer_diff(
        ren_views,
        str(ref_p),
        tmp_path / "diff.png",
        tile_size=320,
        part_id_views=pid_views,
        part_id_legend=legend,
    )
    fv = dd["perView"]["front"]
    assert "interiorEdgePrecision" in fv and "interiorEdgeF1" in fv and "edgeScore" in fv
    assert fv["interiorEdgePrecision"] < fv["interiorEdgeRecall"], "Spurious splice edges must lower precision below recall"
    hotspots = fv["autoHotspots"]
    assert hotspots and "box" in hotspots[0] and "boxNorm" in hotspots[0]
    attributed_names = [p["part"] for hs in hotspots for p in (hs.get("sourceParts") or [])]
    assert "Nacelle_Right" in attributed_names, f"Expected Nacelle_Right attribution, got {hotspots}"

    # Verify min_edge < 58 bugfix: even if legacy dict lacks `edgeScore` and only has `interiorEdgeRecall=40.9`, cap <= 74!
    legacy_rep = bv._build_local_cv_critic_report(
        dual_diff={
            "overallScore": 86.0,
            "perView": {
                "top": {"silhouetteIoU": 94.0, "interiorEdgeRecall": 85.0},
                "front": {"silhouetteIoU": 90.0, "interiorEdgeRecall": 40.9},
            },
            "contractViolations": [],
        },
        microscope={"zones": {"TOP_FULL": {"shadingNccPct": 88.0}}},
    )
    assert legacy_rep["criticScore"] <= 74.0, f"min_edge < 58 gate bugfix failed: {legacy_rep}"
    assert legacy_rep["worstViewEdgeScore"] == 40.9


def test_rectify_4view_blueprint_fixes_cross_view_contradictions_and_preserves_extent(tmp_path: Path):
    """Verify `rectify_4view_blueprint` reconciles cross-view FRONT aspect contradiction, enforces bilateral
    symmetry on TOP/FRONT, equalizes cross-view luminance spread, when requested and keeps the full silhouette.
    """
    sheet = Image.new("RGB", (1024, 1024), (245, 246, 250))
    dr = ImageDraw.Draw(sheet)
    # TL = ISO (bright 175)
    dr.ellipse((80, 120, 440, 380), fill=(175, 172, 174))
    # TR = TOP (length=360px from x=580..940, hull half-width=65px, PLUS sharp wing spikes at u=0.35 extending +/-120px + slight asymmetry!)
    dr.ellipse((580, 190, 940, 320), fill=(162, 160, 162))
    # Slight asymmetric hand-drawn bump on top edge only (symmetry < 1.0 before rectify!)
    dr.rectangle((700, 182, 760, 194), fill=(162, 160, 162))
    # Sharp lateral wings at x=705..745 (total wingspan = 240px -> W_top/L_top = 240/360 = 0.667)
    dr.rectangle((705, 136, 745, 376), fill=(120, 90, 185))
    # BR = SIDE (length=360px from x=580..940, height=130px -> H_side/L_side = 130/360 = 0.361; intentionally dark exposure 110!)
    dr.ellipse((580, 700, 940, 830), fill=(110, 108, 112))
    # BL = FRONT (theoretical W/H = 0.667/0.361 = 1.846; intentionally draw squished W/H = 1.40 -> ~24% aspect contradiction!)
    dr.ellipse((150, 680, 346, 820), fill=(155, 154, 158))

    src_p = tmp_path / "contradictory_4view.png"
    out_p = tmp_path / "rectified_4view.png"
    sheet.save(src_p)

    res = bv.rectify_4view_blueprint(str(src_p), out_p, target_length=5.25, enforce_symmetry=True)
    assert res["ok"] is True and out_p.is_file()
    raw_d = res["rawDiagnostics"]
    aft_d = res["afterDiagnostics"]
    assert raw_d["crossViewAspectErrorPct"] > 15.0
    assert aft_d["crossViewAspectErrorPct"] < raw_d["crossViewAspectErrorPct"] - 5.0
    assert aft_d["topSymmetryIoU"] >= 0.985
    assert aft_d["frontSymmetryIoU"] >= 0.985
    assert aft_d["luminanceSpread"] < raw_d["luminanceSpread"]
    curves = res["canonicalCurves"]
    assert "bodyHalfWidthM" not in curves and "zBotBodyM" not in curves
    assert abs(max(v for _, v in curves["totalHalfWidthM"]) - 5.25 * 120 / 360) < 0.1
    raw = bv.rectify_4view_blueprint(str(src_p), out_p, target_length=5.25)
    assert raw["afterDiagnostics"]["topSymmetryIoU"] < aft_d["topSymmetryIoU"]


def test_fault_injection_self_fold_ribbon_caught_before_bake(tmp_path: Path):
    """Verify Check 6 (`self_fold_artifact`) catches a folded accordion surface_panel BEFORE Cycles baking!"""
    fold_script = """
import bpy, math
import assetstudio_hardsurface_kit as hsk
bpy.ops.wm.read_factory_settings(use_empty=True)
pal = {"bright": bpy.data.materials.new("bright")}
# Deliberate accordion-folded surface_panel (rows zig-zag back in Y so adjacent quads fold 180 deg onto each other!)
rows = []
for i in range(10):
    y = 0.0 if (i % 2 == 0) else 0.12
    z = 0.5 + 0.05 * i
    rows.append([(-0.3, y, z), (0.0, y, z + 0.002), (0.3, y, z)])
obj = hsk.loft_rings("Hull_FoldedShield", rows, pal["bright"], cap=False)
obj["as_interface_type"] = "surface_panel"
obj["as_host_name"] = "Hull_FoldedShield"
"""
    res = _run_blender_audit(tmp_path / "self_fold", fold_script)
    types = [d.get("interfaceType") for d in res["interfaceAudit"]["defects"]]
    assert "self_fold_artifact" in types, f"Expected self_fold_artifact P0 defect, got: {res['interfaceAudit']}"


@pytest.mark.parametrize("module", ["blender_session_runner.py", "assetstudio_hardsurface_kit.py", "blender_mcp_runner.py"])
def test_blender_helpers_match_packaged_scripts(module):
    root = Path(__file__).resolve().parents[2]
    assert (root / "bridges" / module).read_bytes() == (root / "core_daemon" / "scripts" / module).read_bytes()
