"""Real-Blender & unit verification suite for AssetStudio's 4 foundational 3D modeling engines:

1. Removal of single-axis ship hull loft special-case (`studio_build_blueprint_hull`)
2. 6-view Voxel Space Carving + SDF Surface Nets (`core_daemon.voxel_carving` + `op="voxel_carve"`)
3. Surface-constrained Quad Fairing & Checkerboard Flow Optimizer (`bridges/assetstudio_topo_optimizer.py`)
4. Transactional Quad Topology Editing Primitives (`bridges/assetstudio_quad_kit.py`)
5. Topology Diagnostics + 6-View Quad-Wireframe Loop-Colorized Audit (`bridges/assetstudio_topo_audit.py` + `op="topo_audit"`)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon.production import ProductionError, find_blender_executable
from core_daemon.voxel_carving import carve_multiview_voxel_mesh

REPO_ROOT = Path(__file__).resolve().parents[2]
BRIDGES_DIR = REPO_ROOT / "bridges"
RUNNER_PATH = BRIDGES_DIR / "blender_session_runner.py"


def _blender_cmd() -> list[str]:
    try:
        exe = find_blender_executable()
    except ProductionError as exc:
        pytest.skip(str(exc))
    return [str(exe), "-b", "-t", "4", "--factory-startup", "--python-exit-code", "1"]


def _run_blender_expr(script_body: str, tmp_path: Path, timeout: int = 120) -> dict:
    script_p = tmp_path / "run_check.py"
    out_p = tmp_path / "out.json"
    full_script = (
        "import json, sys\n"
        f"sys.path.insert(0, r'{str(BRIDGES_DIR)}')\n"
        + script_body
        + f"\nwith open(r'{str(out_p)}', 'w', encoding='utf-8') as _f:\n"
        "    json.dump(RESULT, _f, ensure_ascii=False)\n"
    )
    script_p.write_text(full_script, encoding="utf-8")
    proc = subprocess.run(
        _blender_cmd() + ["--python", str(script_p)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    assert proc.returncode == 0, f"Blender failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(out_p.read_text(encoding="utf-8"))


def _run_session(work_dir: Path, payload: dict, timeout: int = 120) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    blend_p = work_dir / "session.blend"
    req_p = work_dir / "req.json"
    meta_p = work_dir / "meta.json"
    req_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        _blender_cmd() + ["--python", str(RUNNER_PATH), "--", str(blend_p), str(req_p), str(meta_p)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    assert proc.returncode == 0, f"Session runner failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(meta_p.read_text(encoding="utf-8"))


def test_ship_hull_loft_special_case_removed(tmp_path: Path):
    """Single-axis ship hull loft special-case must be completely removed from runner & builtins."""
    runner_src = RUNNER_PATH.read_text(encoding="utf-8")
    mirror_src = (REPO_ROOT / "core_daemon" / "scripts" / "blender_session_runner.py").read_text(encoding="utf-8")
    assert "studio_build_blueprint_hull" not in runner_src
    assert "deck_recess_depth" not in runner_src
    assert "studio_build_blueprint_hull" not in mirror_src

    check_script = tmp_path / "check_builtins.py"
    marker = tmp_path / "builtins.json"
    check_script.write_text(
        "import builtins, json\n"
        f"open(r'{str(marker)}', 'w').write(json.dumps({{\n"
        "  'has_ship_hull': hasattr(builtins, 'studio_build_blueprint_hull'),\n"
        "  'has_quad_kit': hasattr(builtins, 'assetstudio_quad_kit'),\n"
        "  'has_topo_opt': hasattr(builtins, 'assetstudio_topo_optimizer'),\n"
        "  'has_topo_audit': hasattr(builtins, 'assetstudio_topo_audit'),\n"
        "}))\n",
        encoding="utf-8",
    )
    _run_session(tmp_path / "sess", {"op": "init", "script_path": str(check_script), "save_blend": True})
    info = json.loads(marker.read_text(encoding="utf-8"))
    assert info["has_ship_hull"] is False
    assert info["has_quad_kit"] is True
    assert info["has_topo_opt"] is True
    assert info["has_topo_audit"] is True


def test_6view_voxel_carving_multi_branch_and_blender_import(tmp_path: Path):
    """6-view Voxel Space Carving builds a watertight all-quad multi-branch humanoid base mesh."""
    # Synthesize an asymmetric multi-branch humanoid volume (torso, head, 2 arms at different heights, 2 separated legs)
    g = np.zeros((64, 64, 64), dtype=bool)
    g[24:40, 26:38, 24:48] = True  # torso
    g[28:36, 28:36, 48:58] = True  # head
    g[12:24, 29:35, 36:42] = True  # left arm (lower)
    g[40:54, 29:35, 40:46] = True  # right arm (higher, asymmetric)
    g[25:31, 29:35, 6:24] = True   # left leg
    g[33:39, 29:35, 6:24] = True   # right leg

    views = {
        "front": g.any(axis=1).T[::-1],
        "back": g.any(axis=1)[::-1].T[::-1],
        "right": g.any(axis=0).T[::-1],
        "left": g.any(axis=0)[::-1].T[::-1],
        "top": g.any(axis=2).T[::-1],
        "bottom": g.any(axis=2).T,
    }
    npz_p = tmp_path / "humanoid_carved.npz"
    res = carve_multiview_voxel_mesh(
        views,
        resolution=68,
        target_extent=1.8,
        z_origin=0.0,
        sdf_smooth_sigma=0.8,
        taubin_iters=2,
        out_npz_path=npz_p,
    )
    assert res["ok"] is True
    assert res["viewCount"] == 6
    assert res["quadRatio"] == 1.0
    assert res["nonManifoldEdges"] == 0
    assert res["isWatertight"] is True
    assert res["meanSilhouetteIoU"] >= 98.0
    assert abs(res["bounds"]["size"][2] - 1.8) < 0.05
    assert npz_p.is_file()

    # Import into Blender via session runner `op="voxel_carve"`
    meta = _run_session(
        tmp_path / "carve_sess",
        {
            "op": "voxel_carve",
            "clear_scene": True,
            "voxel_carve_spec": {
                "voxelMeshNpz": str(npz_p),
                "asBaseMesh": True,
                "objectName": "Humanoid_Carved",
                "viewsUsed": res["viewsUsed"],
                "meanSilhouetteIoU": res["meanSilhouetteIoU"],
            },
            "save_blend": True,
        },
    )
    vc = meta["voxelCarve"]
    assert vc["created"] is True
    assert vc["mode"] == "voxel_sdf_surface_nets"
    assert vc["objectName"] == "Humanoid_Carved"
    assert vc["quads"] == res["quadCount"]


def test_quad_fairing_and_flow_optimizer_in_blender(tmp_path: Path):
    """Tangential fairing + checkerboard equalization reduces jitter & skew while staying locked to surface."""
    script = """
import bpy, bmesh, math, random
from mathutils import Vector
from assetstudio_topo_optimizer import optimize_quad_topology

bpy.ops.wm.read_factory_settings(use_empty=True)
# Build a clean curved cylinder-torso reference surface (all quads, open caps)
bm_ref = bmesh.new()
n_rings, n_seg = 16, 20
ring_verts = []
for i in range(n_rings):
    z = i * 0.12
    rad = 0.35 + 0.08 * math.sin(i * 0.45)
    row = []
    for j in range(n_seg):
        th = 2.0 * math.pi * j / n_seg
        row.append(bm_ref.verts.new((rad * math.cos(th), rad * math.sin(th), z)))
    ring_verts.append(row)
for i in range(n_rings - 1):
    for j in range(n_seg):
        nj = (j + 1) % n_seg
        bm_ref.faces.new((ring_verts[i][j], ring_verts[i][nj], ring_verts[i+1][nj], ring_verts[i+1][j]))
me_ref = bpy.data.meshes.new("RefTorso")
bm_ref.to_mesh(me_ref)
bm_ref.free()
obj_ref = bpy.data.objects.new("RefTorso", me_ref)
bpy.context.collection.objects.link(obj_ref)

# Copy and inject deliberate tangential high-frequency edge jitter + uneven Z spacing
me_jit = me_ref.copy()
me_jit.name = "JitterTorso"
obj_jit = bpy.data.objects.new("JitterTorso", me_jit)
bpy.context.collection.objects.link(obj_jit)
rng = random.Random(42)
bm_j = bmesh.new()
bm_j.from_mesh(me_jit)
for v in bm_j.verts:
    if v.is_boundary:
        continue
    ang = math.atan2(v.co.y, v.co.x)
    rad = math.hypot(v.co.x, v.co.y)
    # Zig-zag tangential perturbation in angle and Z
    ang += rng.uniform(-0.08, 0.08)
    v.co.x = rad * math.cos(ang)
    v.co.y = rad * math.sin(ang)
    v.co.z += rng.uniform(-0.028, 0.028)
bm_j.to_mesh(me_jit)
bm_j.free()

# Guide curve circling the waist at z = 0.96
waist_r = 0.35 + 0.08 * math.sin(8 * 0.45)
guide = [[waist_r * math.cos(2*math.pi*k/32), waist_r * math.sin(2*math.pi*k/32), 0.96] for k in range(33)]

RESULT = optimize_quad_topology(
    obj_jit,
    target_surface_obj=obj_ref,
    fair_iters=10,
    equalize_iters=8,
    guide_curves=[guide],
    guide_radius=0.12,
    max_drift_ratio=0.05,
)
"""
    res = _run_blender_expr(script, tmp_path)
    assert res["ok"] is True
    assert res["rolledBack"] is False
    assert res["after"]["turnJitterP95Deg"] < res["before"]["turnJitterP95Deg"] * 0.50, res
    assert res["after"]["quadAngleDevMeanDeg"] < res["before"]["quadAngleDevMeanDeg"] * 0.70, res
    assert res["after"]["quadAreaCV"] < res["before"]["quadAreaCV"], res
    assert res["maxSurfaceDrift"] < 0.01, res


def test_quad_kit_transitions_loops_poles_and_rollback(tmp_path: Path):
    """Verify QuadTransaction rollback, 3->1/2->1/4->2 transitions, concentric loops, and pole shift."""
    script = """
import bpy, bmesh
from assetstudio_quad_kit import (
    QuadTransaction,
    TopologyViolationError,
    build_transition_2to1_patch,
    build_transition_3to1_patch,
    build_transition_4to2_patch,
    find_poles,
    insert_concentric_loop_patch,
    refine_strip_with_3to1_caps,
    shift_pole,
    trace_edge_loop,
    trace_face_loop,
    validate_quad_bmesh,
)

bpy.ops.wm.read_factory_settings(use_empty=True)

# 1. Pure-quad standalone patch invariants: 3->1, 2->1, 4->2
patch_checks = {}
# 3->1
bm = bmesh.new()
top = [bm.verts.new((i, 1.0, 0.0)) for i in range(4)]
bot = [bm.verts.new((0.0, 0.0, 0.0)), bm.verts.new((3.0, 0.0, 0.0))]
build_transition_3to1_patch(bm, top, bot)
patch_checks["3to1"] = validate_quad_bmesh(bm)
bm.free()

# 2->1
bm = bmesh.new()
top = [bm.verts.new((i, 1.0, 0.0)) for i in range(3)]
bot = [bm.verts.new((0.0, 0.0, 0.0)), bm.verts.new((2.0, 0.0, 0.0))]
lmid = bm.verts.new((0.0, 0.5, 0.0))
build_transition_2to1_patch(bm, top, bot, lmid)
patch_checks["2to1"] = validate_quad_bmesh(bm)
bm.free()

# 4->2
bm = bmesh.new()
top = [bm.verts.new((i, 1.0, 0.0)) for i in range(5)]
bot = [bm.verts.new((i * 2.0, 0.0, 0.0)) for i in range(3)]
build_transition_4to2_patch(bm, top, bot)
patch_checks["4to2"] = validate_quad_bmesh(bm)
bm.free()

# 2. QuadTransaction rollback on illegal triangle creation
bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=2.0)
grid = bpy.context.active_object
orig_faces = len(grid.data.polygons)
rollback_ok = False
try:
    with QuadTransaction(grid, require_all_quad=True, require_manifold=True) as bm_t:
        bmesh.ops.triangulate(bm_t, faces=[bm_t.faces[0]])
except TopologyViolationError:
    rollback_ok = (len(grid.data.polygons) == orig_faces)

# 3. Localized 1->3->1 density refinement on a 4-quad strip inside the 6x6 grid (picked via trace_face_loop)
grid_loop = None
for _ei in range(len(grid.data.edges)):
    _tr = trace_face_loop(grid, _ei)
    if len(_tr["faceIndices"]) >= 4:
        grid_loop = _tr["faceIndices"][:4]
        break
strip_res = refine_strip_with_3to1_caps(grid, grid_loop)
bm_v = bmesh.new()
bm_v.from_mesh(grid.data)
strip_valid = validate_quad_bmesh(bm_v)
bm_v.free()

# 4. Concentric loop patch insertion + pole discovery + pole shift on a closed torus (all regular initially!)
bpy.ops.mesh.primitive_torus_add(major_segments=16, minor_segments=12, major_radius=1.0, minor_radius=0.3)
torus = bpy.context.active_object
fl = trace_face_loop(torus, 0)
el = trace_edge_loop(torus, 0)
poles_before = find_poles(torus)

# Pick a 2x2 connected quad patch around vertex 0's incident faces
bm_t = bmesh.new()
bm_t.from_mesh(torus.data)
bm_t.verts.ensure_lookup_table()
patch_ids = [f.index for f in bm_t.verts[0].link_faces]
bm_t.free()
concentric_res = insert_concentric_loop_patch(torus, patch_ids, rings=2)
poles_after_inset = find_poles(torus)

# Shift one of the newly created 5-poles across an interior edge
e_pole = next(p for p in poles_after_inset if p["valence"] == 5)
shift_res = shift_pole(torus, e_pole["incidentEdges"][0], spin_ccw=True)
bm_after = bmesh.new()
bm_after.from_mesh(torus.data)
torus_valid = validate_quad_bmesh(bm_after)
bm_after.free()

RESULT = {
    "patchChecks": patch_checks,
    "rollbackOk": rollback_ok,
    "stripRes": strip_res,
    "stripValid": strip_valid,
    "torusFaceLoopClosed": fl["isClosed"],
    "torusEdgeLoopClosed": el["isClosed"],
    "polesBeforeCount": len(poles_before),
    "concentricRes": concentric_res,
    "polesAfterInsetCount": len(poles_after_inset),
    "shiftRes": shift_res,
    "torusValidAfterShift": torus_valid,
}
"""
    res = _run_blender_expr(script, tmp_path)
    assert res["patchChecks"]["3to1"]["valid"] and res["patchChecks"]["3to1"]["quads"] == 4
    assert res["patchChecks"]["2to1"]["valid"] and res["patchChecks"]["2to1"]["quads"] == 3
    assert res["patchChecks"]["4to2"]["valid"] and res["patchChecks"]["4to2"]["quads"] == 6
    assert res["rollbackOk"] is True
    assert res["stripRes"]["ok"] is True
    assert res["stripValid"]["valid"] is True and res["stripValid"]["tris"] == 0 and res["stripValid"]["nonManifoldEdges"] == 0
    assert res["torusFaceLoopClosed"] is True
    assert res["torusEdgeLoopClosed"] is True
    assert res["polesBeforeCount"] == 0
    assert res["concentricRes"]["ringsInserted"] == 2
    assert res["polesAfterInsetCount"] > 0
    assert res["shiftRes"]["ok"] is True
    assert res["shiftRes"]["afterValences"]["u"] == res["shiftRes"]["beforeValences"]["u"] - 1
    assert res["torusValidAfterShift"]["valid"] is True and res["torusValidAfterShift"]["tris"] == 0


def test_topo_audit_diagnostics_and_6view_wireframe_sheet(tmp_path: Path):
    """Verify `op='topo_audit'` emits structured metrics and renders 6-view loop-colorized quad wireframe sheet."""
    init_script = tmp_path / "make_torso.py"
    init_script.write_text(
        "import bpy\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "bpy.ops.mesh.primitive_torus_add(major_segments=20, minor_segments=12, major_radius=0.8, minor_radius=0.25)\n"
        "obj = bpy.context.active_object\n"
        "obj.name = 'TestQuadTorus'\n",
        encoding="utf-8",
    )
    sess_dir = tmp_path / "audit_sess"
    _run_session(sess_dir, {"op": "init", "script_path": str(init_script), "save_blend": True})
    meta = _run_session(
        sess_dir,
        {
            "op": "topo_audit",
            "shots_dir": str(sess_dir / "shots"),
            "topo_audit_spec": {"render_views": True, "width": 320, "height": 320, "samples": 6},
        },
        timeout=180,
    )
    ta = meta["topoAudit"]
    assert ta["ok"] is True
    assert ta["overallTopologyScore"] >= 85.0
    assert len(ta["objects"]) == 1
    obj_diag = ta["objects"][0]
    assert obj_diag["quadRatio"] == 1.0
    assert obj_diag["isWatertight"] is True
    assert obj_diag["loops"]["closedRingCount"] > 0
    assert len(ta["views"]) == 6
    for vname, vp in ta["views"].items():
        assert Path(vp).is_file(), f"Missing rendered view {vname}: {vp}"

    sheet_p = Path(ta["sheetPath"])
    assert sheet_p.is_file()
    with Image.open(sheet_p) as im:
        assert im.size == (320 * 3, 320 * 2)
        arr = np.asarray(im.convert("RGB"))
        # Must contain rendered foreground colors (variance > 10 across channels, not a blank flat frame)
        assert float(arr.std()) > 15.0
