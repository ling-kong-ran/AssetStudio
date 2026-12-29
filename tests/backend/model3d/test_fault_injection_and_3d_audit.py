"""Interface defects found on the real mesh, and what the picture comparison says about parts and edges."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from places import ROOT

from core_daemon import blender, blueprint_vision as bv

RUNNER_PATH = ROOT / "bridges" / "blender_session_runner.py"


def _run_blender_audit(tmp_path: Path, script_code: str) -> dict:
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
    blender.run(RUNNER_PATH, [blend_p, req_p, out_p], cwd=tmp_path, what="audit", timeout=120)
    return json.loads(out_p.read_text(encoding="utf-8"))


CLEAN_SCENE = """
import math, bpy
import assetstudio_hardsurface_kit as hsk
bpy.ops.wm.read_factory_settings(use_empty=True)
pal = {key: bpy.data.materials.new(key) for key in ("silver", "purple")}
# A curved hull.
def shell(name, wider):
    rows = []
    for i in range(16):
        half = 0.65 * (0.35 + 0.65 * math.sin(math.pi * (0.1 + 0.8 * i / 15.0))) + wider
        rows.append([(-math.cos(math.pi * j / 16.0) * half, -1.5 + 3.0 * i / 15.0, 0.8 - 0.6 * math.sin(math.pi * j / 16.0))
                     for j in range(17)])
    return hsk.loft_rings(name, rows, pal["silver"], cap=True)
hull = shell("Hull_MainBody", 0)
# A declared joint between two flat reference surfaces.
for sign, name in ((-1, "host_a"), (1, "host_b")):
    hsk.bevel_box(name, (0, sign * 0.29, 0.70), (0.8, 0.48, 0.04), pal["silver"], bevel=0)
joint = hsk.bevel_box("member_01", (0, 0, 0.7125), (0.8, 0.1, 0.024), pal["silver"], bevel=0)
joint["as_interface_type"] = "flush_joint"
joint["as_host_name"] = "host_a,host_b"
joint["as_face_normal"] = (0, 0, 1)
joint["as_max_proud_mm"] = 10.0
# An inlay panel that follows the hull.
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
    max_proud_mm=22.0,
)
"""
FAULTS = """
import bmesh
# The joint stands 42 mm proud of its hosts and the panel 48 mm off the hull.
bpy.data.objects["member_01"].location.z += 0.042
bpy.data.objects["member_02"].location.x += 0.048
# A closed solid with inverted normals, hidden by a double-sided material.
bad = hsk.bevel_box("Hull_FlippedPatch", (0.0, 0.0, 0.5), (0.3, 0.3, 0.3), pal["silver"], bevel=0.01)
bm = bmesh.new()
bm.from_mesh(bad.data)
bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
bm.to_mesh(bad.data)
bm.free()
bad.data.materials[0] = pal["silver"].copy()
bad.data.materials[0].use_backface_culling = False
# A second hull shell 1 mm outside the first.
shell("Hull_SternOverlap", 0.001)
# A panel folded back on itself like an accordion.
rows = [[(x, 0.12 * (i % 2), 0.5 + 0.05 * i + (0.002 if x == 5 else 0)) for x in (4.7, 5, 5.3)] for i in range(10)]
fold = hsk.loft_rings("Hull_FoldedShield", rows, pal["purple"], cap=False)
fold["as_interface_type"] = "surface_panel"
fold["as_host_name"] = "Hull_FoldedShield"
"""


@pytest.mark.blender
def test_geometry_faults_are_found_and_a_clean_scene_has_none(tmp_path: Path):
    clean = _run_blender_audit(tmp_path / "clean", CLEAN_SCENE + "bpy.context.scene.view_settings.exposure = 1.8\n")
    assert clean["interfaceAudit"]["ok"] is True
    assert clean["interfaceAudit"]["p0Count"] == 0, clean["interfaceAudit"]["defects"]

    ia = _run_blender_audit(tmp_path / "faulty", CLEAN_SCENE + FAULTS)["interfaceAudit"]
    found = {(d["partName"], d["interfaceType"]): d for d in ia["defects"]}
    lifted, shifted, flipped = (next((d for (part, _), d in found.items() if part == name), None)
                                for name in ("member_01", "member_02", "Hull_FlippedPatch"))
    assert ia["p0Count"] >= 5, ia
    assert lifted["severity"] == "P0" and lifted["measurementMm"]["stepMm"] == {"host_a": pytest.approx(46.5, abs=.1), "host_b": pytest.approx(46.5, abs=.1)}
    assert shifted["severity"] == "P0"
    assert flipped["interfaceType"] == "winding_check" and flipped["measurementMm"]["maskedByDoubleSided"] is True
    assert ("Hull_FoldedShield", "self_fold_artifact") in found
    assert "coplanar_zfighting" in {kind for _, kind in found}, ia

    # A geometry defect caps the critic score, however good the pictures are.
    rep = bv._build_local_cv_critic_report(
        dual_diff={"overallScore": 92.0, "perView": {"top": {"silhouetteIoU": 95.0, "edgeScore": 90.0}}, "contractViolations": []},
        microscope={"zones": {"TOP_FULL": {"shadingNccPct": 90.0}}},
        interface_audit=ia,
    )
    assert rep["criticScore"] <= 50.0 and rep["interfaceDefectCount"] >= 5


# A rail beside two plates and a badge on one of them, built level along Z and then turned and shrunk as a whole.
JOINED = """
import bpy
import assetstudio_hardsurface_kit as hsk
from mathutils import Euler, Matrix, Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
mat = bpy.data.materials.new("Tin")
hsk.bevel_box("plate_a", (0, -.5, 0), (1, .8, .2), mat, bevel=0)
hsk.bevel_box("plate_b", (0, .5, 0), (1, .8, .2), mat, bevel=0)
rail = hsk.bevel_box("rail", (0, 0, .02), (1, .2, .2), mat, bevel=0)
badge = hsk.bevel_box("badge", (0, .5, .14), (.2, .2, .04), mat, bevel=0)
loose = hsk.bevel_box("loose", (3, 0, 0), (.2, .2, .2), mat, bevel=0)
rail["as_interface_type"], rail["as_host_name"] = "flush_joint", "plate_a, plate_b"
badge["as_interface_type"], badge["as_host_name"] = "host_mount", "plate_b"
whole = Euler((.4, 1.1, -.7)).to_matrix().to_4x4() @ Matrix.Scale(SCALE, 4)
bpy.context.view_layer.update()
for o in (o for o in bpy.data.objects if o.type == "MESH"):
    o.matrix_world = whole @ o.matrix_world
rail["as_face_normal"] = tuple((whole.to_3x3() @ Vector((0, 0, 1))).normalized())
"""


@pytest.mark.blender
@pytest.mark.parametrize("scale", [1.0, 0.01])
def test_a_joint_is_measured_in_any_direction_and_judged_by_its_own_limits(tmp_path: Path, scale: float):
    def audit(name, more=""):
        found = _run_blender_audit(tmp_path / name, JOINED.replace("SCALE", str(scale)) + more)["interfaceAudit"]
        return {row["partName"]: row for row in found["measurements"]}, {d["partName"]: d for d in found["defects"]}

    def mm(value):
        return pytest.approx(value * scale, abs=.02)

    # Without limits there are numbers and no verdict, and a part that declares nothing is not measured.
    rows, defects = audit("plain")
    assert not defects and set(rows) == {"rail", "badge"}
    assert rows["rail"]["stepMm"] == {"plate_a": mm(20), "plate_b": mm(20)} and rows["rail"]["gapMm"]["plate_a"] == mm(0)
    assert rows["badge"]["gapMm"] == {"plate_b": mm(20)} and rows["badge"]["proudMm"]["max"] == mm(60)

    # The same gap is too far for one limit and fine for another.
    tight = f"rail['as_max_proud_mm'] = {19 * scale}\nbadge['as_max_gap_mm'] = {19 * scale}\n"
    assert set(audit("tight", tight)[1]) == {"rail", "badge"}
    assert not audit("wide", tight.replace(str(19 * scale), str(21 * scale)))[1]

    # What cannot be measured is said, not passed over.
    broken = "del rail['as_face_normal']\nbadge['as_host_name'] = 'plate_c'\nloose['as_interface_type'] = 'glued'\n"
    rows, defects = audit("broken", broken)
    assert not rows and set(defects) == {"rail", "badge", "loose"}


def test_hotspots_name_their_part_and_spurious_edges_cost_precision(tmp_path: Path):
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


def test_a_view_with_poor_edge_recall_caps_the_score():
    rep = bv._build_local_cv_critic_report(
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
    assert rep["criticScore"] <= 74.0
    assert rep["worstViewEdgeScore"] == 40.9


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
