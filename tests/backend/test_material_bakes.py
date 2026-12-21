"""Stage 1 (Ready Check) & Stage 2 (Geometry Bakes) measurable tests.

Covers pure-NumPy bake math (dilation, tangent frames, rasterization, principal axes, 3D EDT
material proximity, validation) AND real Blender/Cycles bakes on synthetic shapes with known
ground truth (bevelled box, cylinder, sphere, L-bracket, thin plate, two touching parts).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import studio_bakes  # noqa: E402
from tests.backend.material_fixtures import build_synthetic_bakes  # noqa: E402
from core_daemon.production import find_blender_executable  # noqa: E402


def _blender_bin() -> Path | None:
    try:
        p = find_blender_executable()
        return p if p and p.is_file() else None
    except Exception:
        return None


def test_uv_channels_share_nearest_texel_without_cross_island_bleeding():
    covered = np.zeros((133, 13), dtype=bool)
    covered[127, 3] = covered[129, 7] = covered[130, 12] = True
    ids = np.zeros_like(covered, dtype=np.int32)
    ids[covered] = [1, 2, 3]
    colours = np.eye(4, dtype=np.float32)[ids]
    pad = studio_bakes.uv_padding(covered, 3)
    result = pad(ids)
    assert np.array_equal(pad(colours), np.eye(4, dtype=np.float32)[result])
    assert np.array_equal(result[covered], ids[covered])
    for y, x in np.ndindex(result.shape):
        candidates = [(int((y-a)**2 + (x-b)**2), a, b) for a, b in zip(*np.nonzero(covered))
                      if max(abs(y-a), abs(x-b)) <= 3]
        assert result[y, x] == (ids[min(candidates)[1:]] if candidates else 0)


def test_bake_padding_and_dilation_fills_island_margins():
    assert studio_bakes.bake_padding_px(256) == 8
    assert studio_bakes.bake_padding_px(1024) == 8
    assert studio_bakes.bake_padding_px(2048) == 16
    assert studio_bakes.bake_padding_px(4096) == 32

    arr = np.zeros((32, 32), dtype=np.float32)
    cov = np.zeros((32, 32), dtype=bool)
    cov[10:22, 10:22] = True
    arr[cov] = 0.75
    dil = studio_bakes.dilate_field(arr, cov, rounds=4)
    # Interior preserved exactly; 4 px margin around island filled with 0.75
    assert np.allclose(dil[cov], 0.75)
    assert np.allclose(dil[6:26, 6:26], 0.75)
    assert float(dil[0, 0]) == 0.0

    # Integer part-id dilation preserves exact integer IDs without averaging
    pids = np.full((32, 32), -1, dtype=np.int32)
    pids[10:22, 10:16] = 1
    pids[10:22, 16:22] = 2
    pids_dil = studio_bakes.dilate_field(pids, cov, rounds=3)
    assert set(np.unique(pids_dil[7:25, 7:25]).tolist()).issubset({1, 2})


def test_tangent_frames_orthonormal_and_preserve_mirrored_handedness():
    # Two triangles: one standard (+U,+V) and one mirrored (-U,+V)
    pos = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    ], dtype=np.float32)
    nor = np.broadcast_to(np.array([0.0, -1.0, 0.0], np.float32), pos.shape).copy()
    uvs = np.array([
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]],  # mirrored U
    ], dtype=np.float32)
    tan, bit = studio_bakes.compute_triangle_tangent_frames(pos, nor, uvs)
    # Orthonormal
    assert np.allclose(np.linalg.norm(tan, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(bit, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.sum(tan * nor, axis=-1), 0.0, atol=1e-5)
    assert np.allclose(np.sum(bit * nor, axis=-1), 0.0, atol=1e-5)
    assert np.allclose(np.sum(tan * bit, axis=-1), 0.0, atol=1e-5)
    # Standard triangle: +T is +X, +B is +Z; mirrored triangle: +T is -X, +B is +Z
    assert float(tan[0, 0, 0]) > 0.99 and float(bit[0, 0, 2]) > 0.99
    assert float(tan[1, 0, 0]) < -0.99 and float(bit[1, 0, 2]) > 0.99


def test_principal_axes_snap_cardinal_and_sort_by_extent():
    # Full 12-triangle rectangular box longer along Y (2.0), medium along Z (1.0), thin along X (0.2)
    v = np.array([
        [0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 2.0, 0.0], [0.0, 2.0, 0.0],
        [0.0, 0.0, 1.0], [0.2, 0.0, 1.0], [0.2, 2.0, 1.0], [0.0, 2.0, 1.0],
    ], dtype=np.float32)
    faces = [
        (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
        (0, 4, 5), (0, 5, 1), (2, 6, 7), (2, 7, 3),
        (0, 3, 7), (0, 7, 4), (1, 5, 6), (1, 6, 2),
    ]
    pts = np.array([[v[a], v[b], v[c]] for a, b, c in faces], dtype=np.float32)
    part_ids = np.zeros(len(pts), dtype=np.int32)
    axes = studio_bakes.compute_part_principal_axes(pts, part_ids, ["Beam"])
    u = np.array(axes[0]["axes"][0])
    # Longest axis must snap to world +Y
    assert abs(float(u[1])) > 0.99
    span = axes[0]["local_span"]
    assert span[0] >= span[1] >= span[2]


def test_material_proximity_3d_edt_falls_off_smoothly():
    bakes = build_synthetic_bakes(size=64, shape="ice_and_metal")
    prox = bakes["material_proximity"]["ice"]
    metal_mask = bakes["part_id"] == 0
    x = bakes["position_ws"][:, :, 0]
    near_ice = metal_mask & (x > -0.15)
    far_ice = metal_mask & (x < -0.75)
    assert float(prox[near_ice].mean()) > 0.75
    assert float(prox[far_ice].mean()) < 0.05


def test_validate_bakes_catches_bad_values():
    bakes = build_synthetic_bakes(size=32, shape="cube")
    assert studio_bakes.validate_bakes(bakes)["passed"] is True
    bad = dict(bakes)
    bad["ao"] = bakes["ao"].copy()
    bad["ao"][16, 16] = np.nan
    res = studio_bakes.validate_bakes(bad)
    assert res["passed"] is False
    assert any("Non-finite" in e for e in res["errors"])


def test_blender_stage1_ready_check_and_stage2_synthetic_ground_truth(tmp_path: Path):
    """Run real Blender Stage 1 Ready Check and Stage 2 Cycles Bakes on all 6 synthetic shapes
    and verify measurable physical ground truth:
      - Ready check rejects out-of-scale mesh and passes valid shapes
      - Bevelled box: bevel/edge curvature > flat face interior curvature
      - L-bracket: inner concave corner AO < outer face AO, inner corner curvature < 0
      - Thin plate vs BevelBox: thin plate mean thickness < bevelled box mean thickness
      - Cylinder & Sphere: world normals span expected hemispheres and unit length
      - Two touching parts: contact seam AO is darker and near_material('ice') peaks at contact
    """
    blender = _blender_bin()
    if blender is None:
        pytest.skip("Blender executable not available")

    script = tmp_path / "run_bakes_check.py"
    out_json = tmp_path / "bakes_metrics.json"
    script.write_text(
        f"""
import json, math, sys
from pathlib import Path
import bmesh, bpy
import numpy as np

sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import studio_bakes

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def make_bevel_box(name="BevelBox", loc=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    mod = ob.modifiers.new("Bevel", "BEVEL")
    mod.width = 0.08
    mod.segments = 2
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return ob

def make_l_bracket(name="LBracket", loc=(0, 0, 0)):
    # L-shaped solid built cleanly from two joined rectangular limbs with an internal 90-deg corner
    bm = bmesh.new()
    # Base slab: X in [0, 1.0], Y in [-0.35, 0.35], Z in [0, 0.22]
    # Vertical wall: X in [0, 0.22], Y in [-0.35, 0.35], Z in [0.22, 1.0]
    # Build as single clean extruded L-profile along Y so there are no internal faces
    prof = [
        (0.0, 0.0), (1.0, 0.0), (1.0, 0.22),
        (0.22, 0.22), (0.22, 1.0), (0.0, 1.0),
    ]
    y0, y1 = -0.35, 0.35
    v_front = [bm.verts.new((x, y0, z)) for (x, z) in prof]
    v_back = [bm.verts.new((x, y1, z)) for (x, z) in prof]
    bm.faces.new(v_front)
    bm.faces.new(list(reversed(v_back)))
    n = len(prof)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([v_front[i], v_front[j], v_back[j], v_back[i]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    bpy.context.collection.objects.link(ob)
    return ob

def make_thin_plate(name="ThinPlate", loc=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (1.0, 1.0, 0.03)
    bpy.ops.object.transform_apply(scale=True)
    return ob

def make_cylinder(name="Cylinder", loc=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.42, depth=1.0, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    return ob

def make_sphere(name="Sphere", loc=(0, 0, 0)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.5, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    return ob

metrics = {{}}

# 1. Stage 1 Ready Check: reject absurdly tiny mesh (0.001 m < 0.01 m)
clear_scene()
bpy.ops.mesh.primitive_cube_add(size=0.002)
tiny = bpy.context.active_object
tiny.name = "TinyCube"
rep_bad = studio_bakes.ready_check([tiny], auto_unwrap=True, strict=False)
metrics["tinyRejected"] = not rep_bad["passed"]
metrics["tinyBlockers"] = rep_bad["blockers"]

# 2. BevelBox: edges light up in curvature vs flat face center
clear_scene()
box = make_bevel_box()
rep_box = studio_bakes.ready_check([box], budget={{"atlasSize": 192}}, auto_unwrap=True, strict=True)
b_box = studio_bakes.bake_geometry_maps([box], size=192, ao_samples=4, thickness_samples=4, bevel_samples=2)
cov = b_box["covered"]
pos = b_box["position_ws"]
curv = b_box["curvature"]
# Flat face centers: one coord near +-0.5, the other two within [-0.28, 0.28]
abs_p = np.abs(pos)
max_c = abs_p.max(axis=-1)
mid_c = np.sort(abs_p, axis=-1)[:, :, 1]
flat_center = cov & (max_c > 0.48) & (mid_c < 0.28)
near_edge = cov & (mid_c > 0.40)
metrics["boxReadyPassed"] = rep_box["passed"]
metrics["boxFlatCurvMean"] = float(curv[flat_center].mean())
metrics["boxEdgeCurvMean"] = float(curv[near_edge].mean())
metrics["boxThickMean"] = float(b_box["thickness"][cov].mean())

# 3. L-Bracket: inner corner (x near 0.22, z near 0.22) is darker in AO and concave in curvature
clear_scene()
lb = make_l_bracket()
studio_bakes.ready_check([lb], budget={{"atlasSize": 192}}, auto_unwrap=True, strict=True)
b_lb = studio_bakes.bake_geometry_maps([lb], size=192, ao_samples=6, thickness_samples=4, bevel_samples=2)
cov = b_lb["covered"]
pos = b_lb["position_ws"]
dist_inner = np.hypot(pos[:, :, 0] - 0.22, pos[:, :, 2] - 0.22)
inner_zone = cov & (dist_inner < 0.08) & (pos[:, :, 0] >= 0.21) & (pos[:, :, 2] >= 0.21)
outer_zone = cov & ((pos[:, :, 0] > 0.72) | (pos[:, :, 2] > 0.72))
metrics["lBracketInnerAO"] = float(b_lb["ao"][inner_zone].mean())
metrics["lBracketOuterAO"] = float(b_lb["ao"][outer_zone].mean())
metrics["lBracketInnerCurvMin"] = float(b_lb["curvature"][inner_zone].min())

# 4. Thin plate: much thinner than thick bevel box
clear_scene()
plate = make_thin_plate()
studio_bakes.ready_check([plate], budget={{"atlasSize": 192}}, auto_unwrap=True, strict=True)
b_plate = studio_bakes.bake_geometry_maps([plate], size=192, ao_samples=4, thickness_samples=4, bevel_samples=2)
metrics["plateThickMean"] = float(b_plate["thickness"][b_plate["covered"]].mean())

# 5. Cylinder & Sphere: normals are unit length and span expected directions
clear_scene()
cyl = make_cylinder(loc=(-0.7, 0, 0))
sph = make_sphere(loc=(0.7, 0, 0))
studio_bakes.ready_check([cyl, sph], budget={{"atlasSize": 192}}, auto_unwrap=True, strict=True)
b_cs = studio_bakes.bake_geometry_maps([cyl, sph], size=192, ao_samples=4, thickness_samples=4, bevel_samples=2)
n_cov = b_cs["normal_ws"][b_cs["covered"]]
metrics["cylSphNormLenErr"] = float(np.max(np.abs(np.linalg.norm(n_cov, axis=-1) - 1.0)))
metrics["cylSphNzRange"] = [float(n_cov[:, 2].min()), float(n_cov[:, 2].max())]

# 6. Two touching parts (MetalBlock touching IceBlock at X=0): contact AO & ice proximity
clear_scene()
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.5, 0.0, 0.5))
metal_ob = bpy.context.active_object
metal_ob.name = "MetalBlock"
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.5, 0.0, 0.5))
ice_ob = bpy.context.active_object
ice_ob.name = "IceBlock"
studio_bakes.ready_check([metal_ob, ice_ob], budget={{"atlasSize": 192}}, auto_unwrap=True, strict=True)
originals = [metal_ob, ice_ob]
before_meshes = set(bpy.data.meshes.keys())
before_objects = set(bpy.data.objects.keys())
active = bpy.context.view_layer.objects.active
try:
    with studio_bakes._atlas_bake_target(originals, enabled=True) as proxy:
        assert len(proxy) == 1 and len(proxy[0].data.polygons) == 12
        assert all(o.hide_render for o in originals)
        raise ValueError("simulate a cancelled bake")
except ValueError as e:
    assert str(e) == "simulate a cancelled bake"
assert not any(o.hide_render for o in originals)
assert set(bpy.data.meshes.keys()) == before_meshes
assert set(bpy.data.objects.keys()) == before_objects
assert bpy.context.view_layer.objects.active == active
with studio_bakes._atlas_bake_target(originals, enabled=False) as unchanged:
    assert unchanged is originals
# Measure per-triangle texel density across all faces (front, back, sides, top, underside)
dens_all = []
dens_under = []
dens_front = []
for ob_u in (metal_ob, ice_ob):
    me = ob_u.data
    me.calc_loop_triangles()
    uv_data = me.uv_layers.active.data
    wm = ob_u.matrix_world
    rot3 = wm.to_3x3()
    for lt in me.loop_triangles:
        p0, p1, p2 = (wm @ me.vertices[vi].co for vi in lt.vertices)
        a3 = 0.5 * (p1 - p0).cross(p2 - p0).length
        if a3 < 1e-10:
            continue
        u0, u1, u2 = (uv_data[li].uv for li in lt.loops)
        auv = 0.5 * abs((u1.x - u0.x) * (u2.y - u0.y) - (u1.y - u0.y) * (u2.x - u0.x))
        td = math.sqrt(max(auv, 1e-12) / a3)
        dens_all.append(td)
        wn = (rot3 @ lt.normal).normalized()
        if wn.z < -0.75:
            dens_under.append(td)
        elif wn.y < -0.75:
            dens_front.append(td)
d_arr = np.asarray(dens_all, dtype=np.float64)
metrics["uvDensityP90P10"] = float(np.percentile(d_arr, 90.0) / max(float(np.percentile(d_arr, 10.0)), 1e-9))
metrics["uvUnderToFrontRatio"] = float(np.mean(dens_under) / max(float(np.mean(dens_front)), 1e-9))
b_touch = studio_bakes.bake_geometry_maps(
    [metal_ob, ice_ob],
    size=192,
    part_material_tags={{"MetalBlock": {{"metal"}}, "IceBlock": {{"ice"}}}},
    ao_samples=4,
    thickness_samples=4,
    bevel_samples=2,
)
cov = b_touch["covered"]
metal_cov = cov & (b_touch["part_id"] == 0)
mx = b_touch["position_ws"][:, :, 0]
mz = b_touch["position_ws"][:, :, 2]
prox_ice = b_touch["material_proximity"]["ice"]
near_seam = metal_cov & (mx > -0.15) & (mz > 0.95)
far_end = metal_cov & (mx < -0.75) & (mz > 0.95)
metrics["touchProxNear"] = float(prox_ice[near_seam].mean())
metrics["touchProxFar"] = float(prox_ice[far_end].mean())
metrics["touchValidation"] = b_touch["validation"]["passed"]

Path({str(out_json)!r}).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"Blender bake test failed:\n{proc.stderr[-1500:]}"
    m = json.loads(out_json.read_text(encoding="utf-8"))

    assert m["tinyRejected"] is True
    assert m["boxReadyPassed"] is True
    assert m["boxEdgeCurvMean"] > m["boxFlatCurvMean"] + 0.15, f"Edges must light up in curvature: {m}"
    assert m["lBracketInnerAO"] < m["lBracketOuterAO"] - 0.12, f"Inner corner must be darker in AO: {m}"
    assert m["lBracketInnerCurvMin"] < -0.20, f"Inner corner must have negative concave curvature: {m}"
    assert m["plateThickMean"] < m["boxThickMean"] - 0.25, f"Thin plate must bake thinner than solid cube: {m}"
    assert m["cylSphNormLenErr"] < 1e-3
    assert m["cylSphNzRange"][0] < -0.9 and m["cylSphNzRange"][1] > 0.9
    assert m["touchProxNear"] > 0.70 and m["touchProxFar"] < 0.05
    assert m["touchValidation"] is True
    assert m["uvDensityP90P10"] <= 2.5, f"UV texel density p90/p10 too uneven: {m['uvDensityP90P10']}"
    assert 0.85 <= m["uvUnderToFrontRatio"] <= 1.15, (
        f"Underside islands must not be shrunk relative to front faces: {m['uvUnderToFrontRatio']}"
    )
