"""Production-grade 3D motion QA & weapon-socket tooling backed by headless Blender + OpenCV.

Provides:
  1. ``attach_weapon_to_rig``: Parent any weapon/prop GLB (or built-in ``rune_staff`` preset)
     onto a character's target bone (resolving Mixamo/Tripo/VRM/generic aliases) while keeping
     all skins, animations, and PBR textures intact.
  2. ``render_motion_audit``: Render VFX-free close-up Front-3/4 & Side-Profile 12-frame
     contact sheets plus an optional 30 FPS side-by-side MP4 preview video so both humans
     and AI agents can audit skinning, foot contact, and weapon clearance frame by frame.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

from .i18n import tr
from .store import Store


_BLENDER_ATTACH_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Euler, Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["characterPath"])
# Strip stray unskinned glTF importer helper meshes (e.g. 2m Icosphere bone shape)
for _o in list(bpy.context.scene.objects):
    if _o.type == "MESH" and _o.parent is None and not any(m.type == "ARMATURE" for m in _o.modifiers):
        if any(tok in _o.name.lower() for tok in ("icosphere", "bone", "shape")):
            bpy.data.objects.remove(_o, do_unlink=True)

armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
if not armatures:
    raise RuntimeError("Target character GLB has no Armature/skeleton to attach weapon to")
arm = armatures[0]

def match_bone(arm_obj, requested: str) -> str:
    bones = [b.name for b in arm_obj.data.bones]
    if requested in bones:
        return requested
    low = requested.lower().replace(":", "").replace("_", "").replace("-", "").replace(" ", "")
    for b in bones:
        bl = b.lower().replace(":", "").replace("_", "").replace("-", "").replace(" ", "")
        if bl == low or bl.endswith(low):
            return b
    alias_map = {
        "righthand": ["righthand", "handr", "rhand", "wristr", "mixamorigrighthand", "rightwrist"],
        "lefthand": ["lefthand", "handl", "lhand", "wristl", "mixamoriglefthand", "leftwrist"],
        "head": ["head", "mixamorighead"],
        "chest": ["spine2", "chest", "upperchest", "spine1"],
    }
    for cand in alias_map.get(low, [low]):
        for b in bones:
            bl = b.lower().replace(":", "").replace("_", "").replace("-", "").replace(" ", "")
            if cand in bl and not any(tok in bl for tok in ("thumb", "index", "middle", "ring", "pinky", "end", "tip")):
                return b
    raise RuntimeError(f"Bone {requested!r} not found in armature; available={bones[:25]}")

target_bone = match_bone(arm, cfg["boneName"])

def make_mat(name, base_rgba, emit_rgba, emit_strength, rough=0.28, metal=0.4):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emit_rgba
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    return mat

existing = set(bpy.context.scene.objects)
if cfg.get("weaponPath"):
    bpy.ops.import_scene.gltf(filepath=cfg["weaponPath"])
    new_meshes = [o for o in bpy.context.scene.objects if o not in existing and o.type == "MESH"]
    if not new_meshes:
        raise RuntimeError("Weapon GLB contains no meshes")
    bpy.ops.object.select_all(action="DESELECT")
    for m in new_meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = new_meshes[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(new_meshes) > 1:
        bpy.ops.object.join()
    weapon = bpy.context.active_object
    # Remove any imported empties/armatures from the weapon file
    for obj in list(bpy.context.scene.objects):
        if obj not in existing and obj != weapon:
            bpy.data.objects.remove(obj, do_unlink=True)
else:
    # Procedural AAA dark-fantasy obsidian & glowing amethyst rune staff
    mat_wood = make_mat("StaffObsidian", (0.04, 0.035, 0.06, 1.0), (0.02, 0.01, 0.05, 1.0), 0.25, 0.35, 0.72)
    mat_metal = make_mat("StaffSilver", (0.32, 0.28, 0.38, 1.0), (0.14, 0.06, 0.28, 1.0), 0.4, 0.22, 0.92)
    mat_gem = make_mat("StaffAmethyst", (0.72, 0.28, 1.0, 1.0), (0.88, 0.42, 1.0, 1.0), 6.5, 0.08, 0.05)
    parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.015, depth=1.65, location=(0.0, 0.0, 0.16))
    s = bpy.context.active_object
    for poly in s.data.polygons:
        poly.use_smooth = True
    s.data.materials.append(mat_wood); parts.append(s)
    for rz, rad in [(0.78, 0.030), (0.86, 0.038), (-0.58, 0.024)]:
        bpy.ops.mesh.primitive_torus_add(major_radius=rad, minor_radius=0.008, location=(0.0, 0.0, rz))
        r = bpy.context.active_object; r.data.materials.append(mat_metal); parts.append(r)
    for ang_deg in (-65, 65, 180):
        ang = math.radians(ang_deg)
        bpy.ops.mesh.primitive_cone_add(
            vertices=8, radius1=0.016, radius2=0.004, depth=0.20,
            location=(math.cos(ang) * 0.054, math.sin(ang) * 0.054, 0.96),
            rotation=(math.sin(ang) * 0.22, -math.cos(ang) * 0.22, 0.0),
        )
        p = bpy.context.active_object; p.data.materials.append(mat_metal); parts.append(p)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.066, location=(0.0, 0.0, 1.00))
    g = bpy.context.active_object; g.scale = (0.85, 0.85, 1.35)
    bpy.ops.object.transform_apply(scale=True); g.data.materials.append(mat_gem); parts.append(g)
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    weapon = bpy.context.active_object

weapon.name = cfg.get("weaponName") or "Attached_Weapon"

# Measure exact character body height in world space (prioritize skinned character meshes only,
# ignoring any stray helper objects like glTF importer custom bone shapes / Icospheres!)
deps = bpy.context.evaluated_depsgraph_get()
all_existing_meshes = [o for o in existing if o.type == "MESH"]
char_meshes = [o for o in all_existing_meshes if any(m.type == "ARMATURE" for m in o.modifiers)] or all_existing_meshes
char_zs = []
for obj in char_meshes:
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    mw = ev.matrix_world
    for v in me.vertices:
        char_zs.append((mw @ v.co).z)
    ev.to_mesh_clear()
min_char_z = min(char_zs) if char_zs else 0.0
char_h = (max(char_zs) - min_char_z) if char_zs else 1.8

# Clean any stray hand/forearm/finger weights leaking onto lower robe skirt/hem (classic A-pose bleed)
if cfg.get("cleanSkirtArmWeights", True):
    hand_tokens = ("hand", "forearm", "lowerarm", "thumb", "index", "middle", "ring", "pinky", "wrist")
    lower_tokens = ("hips", "upleg", "thigh", "leg", "calf", "shin", "foot", "pelvis", "skirt", "coat")
    for obj in char_meshes:
        if not obj.vertex_groups:
            continue
        arm_vgs = [
            vg for vg in obj.vertex_groups
            if any(tok in vg.name.lower() for tok in hand_tokens)
        ]
        if not arm_vgs:
            continue
        mw = obj.matrix_world
        arm_vg_idx = {vg.index for vg in arm_vgs}
        lower_vg_idx = {
            vg.index for vg in obj.vertex_groups
            if any(tok in vg.name.lower() for tok in lower_tokens)
        }
        fallback_vg = next((vg for vg in obj.vertex_groups if "hips" in vg.name.lower() or "upleg" in vg.name.lower()), None)
        for v in obj.data.vertices:
            wp = mw @ v.co
            rel_h = (wp.z - min_char_z) / max(char_h, 1e-4)
            v_groups = list(v.groups)
            has_arm = any(g.group in arm_vg_idx and g.weight > 1e-4 for g in v_groups)
            if not has_arm:
                continue
            has_lower = any(g.group in lower_vg_idx and g.weight > 0.05 for g in v_groups)
            # Only sanitize vertices that genuinely share lower-body (hips/leg/skirt) weights below waist
            # — NEVER strip 100% pure hand vertices on naturally hanging or short-armed characters!
            if rel_h < 0.56 and has_lower:
                rem_total = sum(g.weight for g in v_groups if g.group not in arm_vg_idx)
                for vg in arm_vgs:
                    vg.remove([v.index])
                if rem_total > 1e-5:
                    for g in v.groups:
                        g.weight /= rem_total
                elif fallback_vg is not None:
                    fallback_vg.add([v.index], 1.0, "REPLACE")

# Bake exact heroic world length directly into weapon mesh vertices (so node scale stays 1.0!)
raw_pts = [v.co for v in weapon.data.vertices]
raw_span = max(
    max(p.x for p in raw_pts) - min(p.x for p in raw_pts),
    max(p.y for p in raw_pts) - min(p.y for p in raw_pts),
    max(p.z for p in raw_pts) - min(p.z for p in raw_pts),
    1e-4,
)
scale_mode = str(cfg.get("scaleMode", "relative")).lower()
pb = arm.pose.bones[target_bone]
bone_world_scale = max((arm.matrix_world @ pb.matrix).to_scale().length / math.sqrt(3.0), 1e-5)
if scale_mode == "metric":
    desired_len = raw_span * float(cfg.get("scale", 1.0))
    mesh_scale = float(cfg.get("scale", 1.0)) / bone_world_scale
else:
    desired_len = (char_h * 1.18 if not cfg.get("weaponPath") else char_h * 0.65) * float(cfg.get("scale", 1.0))
    mesh_scale = (desired_len / raw_span) / bone_world_scale
for v in weapon.data.vertices:
    v.co *= mesh_scale
weapon.data.update()

weapon.parent = arm
weapon.parent_type = "BONE"
weapon.parent_bone = target_bone
weapon.matrix_parent_inverse.identity()

# Auto-curl fingers around actual weapon cylinder radius R & keyframe across the action
# Exact circle-wrap geometry: for phalanx length L wrapping cylinder orbit radius R_orbit = R_shaft + r_skin,
# joint bend angle theta = 2 * atan(L / (2 * R_orbit)) (~44-58 deg per joint instead of over-curling into a tight knot!)
grip_applied = 0
tb_low = target_bone.lower()
side_prefix = "right" if ("right" in tb_low or tb_low.endswith("_r") or tb_low.endswith(".r")) else (
    "left" if ("left" in tb_low or tb_low.endswith("_l") or tb_low.endswith(".l")) else ""
)
if cfg.get("gripFingers", True) and side_prefix and ("hand" in tb_low or "wrist" in tb_low):
    # Measure actual baked weapon grip radius (cross-section half-width near origin z in [-0.15, 0.15])
    mid_xy = [math.hypot(v.co.x, v.co.y) for v in weapon.data.vertices if abs(v.co.z) <= 0.15 * desired_len / bone_world_scale]
    shaft_r_world = (min(max(mid_xy) if mid_xy else 0.011 * char_h, 0.025 * char_h)) * bone_world_scale
    skin_r_world = 0.0065 * char_h
    orbit_r = max(0.014 * char_h, shaft_r_world + skin_r_world)
    # Estimate typical finger phalanx length from Middle1->Middle2
    m1_b = next((b for b in arm.data.bones if side_prefix in b.name.lower() and "middle1" in b.name.lower()), None)
    m2_b = next((b for b in arm.data.bones if side_prefix in b.name.lower() and "middle2" in b.name.lower()), None)
    phalanx_len = ((m2_b.head_local - m1_b.head_local).length * bone_world_scale) if (m1_b and m2_b) else (0.016 * char_h)
    base_wrap_deg = max(36.0, min(62.0, math.degrees(2.0 * math.atan2(phalanx_len, 2.0 * orbit_r))))
    j1 = base_wrap_deg * 0.96
    j2 = base_wrap_deg * 1.18
    j3 = base_wrap_deg * 0.92
    s_dir = 1.0 if side_prefix == "right" else -1.0
    curl_table = {
        "index":  [(1, (j1 * 0.94, 0, -3 * s_dir)), (2, (j2 * 0.96, 0, 0)), (3, (j3 * 0.95, 0, 0))],
        "middle": [(1, (j1 * 1.00, 0, 0)),          (2, (j2 * 1.02, 0, 0)), (3, (j3 * 1.00, 0, 0))],
        "ring":   [(1, (j1 * 1.04, 0, 3 * s_dir)),  (2, (j2 * 1.04, 0, 0)), (3, (j3 * 1.00, 0, 0))],
        "pinky":  [(1, (j1 * 0.98, 0, 6 * s_dir)),  (2, (j2 * 0.98, 0, 0)), (3, (j3 * 0.95, 0, 0))],
        "thumb":  [(1, (14, -18 * s_dir, 34 * s_dir)),
                   (2, (-14, 0, 26 * s_dir)),
                   (3, (-18, 0, 20 * s_dir))],
    }
    # Keyframe finger grip across ALL actions (important for multi-clip GLBs!)
    all_actions = list(bpy.data.actions)
    orig_action = arm.animation_data.action if arm.animation_data else None
    if not all_actions:
        all_actions = [None]
    for act in all_actions:
        if arm.animation_data and act is not None:
            arm.animation_data.action = act
        f_start, f_end = 0, 1
        if act is not None:
            fr = act.frame_range
            f_start, f_end = int(round(fr[0])), max(int(round(fr[1])), int(round(fr[0])) + 1)
        for pbone in arm.pose.bones:
            bn = pbone.name.lower()
            if side_prefix not in bn:
                continue
            if "hand" not in bn and not any(f in bn for f in ("index", "middle", "ring", "pinky", "thumb")):
                continue
            for finger, joints in curl_table.items():
                if finger not in bn:
                    continue
                for idx, degs in joints:
                    if str(idx) in bn.split(finger, 1)[1]:
                        rx, ry, rz = (math.radians(d) for d in degs)
                        q = Euler((rx, ry, rz), "XYZ").to_quaternion()
                        pbone.rotation_mode = "QUATERNION"
                        pbone.rotation_quaternion = q
                        if act is not None:
                            pbone.keyframe_insert(data_path="rotation_quaternion", frame=f_start)
                            pbone.keyframe_insert(data_path="rotation_quaternion", frame=f_end)
                        grip_applied += 1
                        break
    if arm.animation_data and orig_action is not None:
        arm.animation_data.action = orig_action

# Evaluate posed curled-finger ring to place the weapon shaft DEAD CENTER inside the enclosed finger loop!
bpy.context.scene.frame_set(0)
bpy.context.view_layer.update()

from mathutils import Matrix
off = cfg.get("offset", [0.0, 0.0, 0.0])
rot = cfg.get("rotationDeg", [0.0, 0.0, 0.0])
grip_preset = str(cfg.get("gripPreset") or "custom").lower()
off_scale = (char_h / 1.8) / bone_world_scale
palm_base = Vector((0.0, 0.0, 0.0))
anat_rot_mat = None
if cfg.get("autoPalmCenter", True) or grip_preset != "custom":
    if side_prefix and "hand" in tb_low:
        hb = arm.data.bones[target_bone]
        hpb = arm.pose.bones[target_bone]
        hm_inv = hb.matrix_local.inverted()
        hpb_inv = hpb.matrix.inverted()
        knuckles = []
        posed_arc_pts = []
        idx_k = None
        mid_k = None
        pnk_k = None
        thumb_tip = None
        for b in arm.data.bones:
            bn = b.name.lower()
            if side_prefix not in bn:
                continue
            p_hl = hm_inv @ b.head_local
            if any(f"{fn}1" in bn for fn in ("index", "middle", "ring", "pinky")):
                knuckles.append(p_hl)
            if "index1" in bn:
                idx_k = p_hl
            elif "middle1" in bn:
                mid_k = p_hl
            elif "pinky1" in bn:
                pnk_k = p_hl
            if "thumb2" in bn or "thumb3" in bn:
                thumb_tip = p_hl
        # Collect actual POSED curled-finger arc vertices (Middle/Index/Ring phalanges 1..4) in hand-local space!
        for pb_f in arm.pose.bones:
            bn = pb_f.name.lower()
            if side_prefix not in bn:
                continue
            if any(f"{fn}{k}" in bn for fn in ("index", "middle", "ring") for k in ("1", "2", "3", "4")):
                posed_arc_pts.append(hpb_inv @ pb_f.head)
        if knuckles:
            avg_k = sum(knuckles, Vector((0.0, 0.0, 0.0))) / len(knuckles)
            if cfg.get("autoPalmCenter", True):
                if posed_arc_pts:
                    # Exact enclosed center of the curled finger loop (between knuckle base, bent PIP, and curved fingertip!)
                    ys = [p.y for p in posed_arc_pts]
                    zs = [p.z for p in posed_arc_pts]
                    # Center sits slightly inside the arc toward palm (0.44 from min->max Y, 0.50 from min->max Z)
                    cx = avg_k.x
                    cy = (min(ys) * 0.58 + max(ys) * 0.42) - hb.length
                    cz = (min(zs) * 0.42 + max(zs) * 0.58)
                    palm_base = Vector((cx, cy, cz))
                else:
                    palm_y = avg_k.y * 1.00 - hb.length
                    palm_z = (thumb_tip.z * 0.52 if thumb_tip and abs(thumb_tip.z) > 1e-4 else hb.length * 0.65)
                    palm_base = Vector((avg_k.x, palm_y, palm_z))
            # Build skeleton-agnostic anatomical hand orthonormal basis (knuckle_axis, finger_dir, palm_normal)
            if grip_preset != "custom" and idx_k is not None and pnk_k is not None:
                knuckle_ax = (idx_k - pnk_k).normalized()  # Pinky -> Index/Thumb (fist shaft hole!)
                finger_dir = (mid_k if mid_k is not None else avg_k).normalized()
                # Orthogonalize finger_dir & palm_normal
                palm_n = knuckle_ax.cross(finger_dir)
                if palm_n.length < 1e-4:
                    palm_n = Vector((0.0, 0.0, 1.0))
                else:
                    palm_n.normalize()
                if thumb_tip is not None and palm_n.dot(thumb_tip) < 0:
                    palm_n = -palm_n
                finger_dir = palm_n.cross(knuckle_ax).normalized()
                if grip_preset == "staff_vertical":
                    # Weapon +Z runs cleanly through fist from pinky -> thumb (zero forearm clipping!)
                    z_ax = knuckle_ax
                    y_ax = finger_dir
                    x_ax = y_ax.cross(z_ax).normalized()
                    y_ax = z_ax.cross(x_ax).normalized()
                elif grip_preset == "sword_blade_up":
                    # Weapon +Z tilted +15 deg forward toward fingertips for natural sword strike line
                    z_ax = (knuckle_ax * 0.96 + finger_dir * 0.28).normalized()
                    y_ax = palm_n
                    x_ax = y_ax.cross(z_ax).normalized()
                    y_ax = z_ax.cross(x_ax).normalized()
                elif grip_preset == "dagger_reverse":
                    z_ax = -knuckle_ax
                    y_ax = finger_dir
                    x_ax = y_ax.cross(z_ax).normalized()
                    y_ax = z_ax.cross(x_ax).normalized()
                elif grip_preset == "wand_point":
                    z_ax = (finger_dir * 0.92 + knuckle_ax * 0.38).normalized()
                    y_ax = knuckle_ax
                    x_ax = y_ax.cross(z_ax).normalized()
                    y_ax = z_ax.cross(x_ax).normalized()
                else:
                    z_ax, y_ax, x_ax = knuckle_ax, finger_dir, finger_dir.cross(knuckle_ax).normalized()
                anat_rot_mat = Matrix((
                    (x_ax.x, y_ax.x, z_ax.x),
                    (x_ax.y, y_ax.y, z_ax.y),
                    (x_ax.z, y_ax.z, z_ax.z),
                ))

weapon.location = palm_base + Vector((float(off[0]) * off_scale, float(off[1]) * off_scale, float(off[2]) * off_scale))
fine_rot = Euler((math.radians(rot[0]), math.radians(rot[1]), math.radians(rot[2])), "XYZ").to_matrix()
if anat_rot_mat is not None:
    weapon.rotation_euler = (anat_rot_mat @ fine_rot).to_euler("XYZ")
else:
    weapon.rotation_euler = fine_rot.to_euler("XYZ")
weapon.scale = Vector((1.0, 1.0, 1.0))

bpy.ops.export_scene.gltf(
    filepath=cfg["outPath"],
    export_format="GLB",
    export_materials="EXPORT",
    export_tangents=True,
    export_skins=True,
    export_animations=True,
    export_force_sampling=True,
)
print(json.dumps({"ok": True, "bone": target_bone, "charHeight": round(char_h, 3), "outPath": cfg["outPath"]}), flush=True)
"""


_BLENDER_AUDIT_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
out_dir = Path(cfg["outDir"])
out_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"])

scene.render.engine = "BLENDER_WORKBENCH"
res_w = int(cfg.get("frameWidth", 400))
res_h = int(cfg.get("frameHeight", 400))
scene.render.resolution_x = res_w
scene.render.resolution_y = res_h
scene.render.image_settings.file_format = "PNG"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "TEXTURE"
scene.world = bpy.data.worlds.new("AuditWorld")
scene.world.color = (0.10, 0.11, 0.14)

# Detect animation frame range
start_f, end_f = 0, 60
actions = list(bpy.data.actions)
if actions:
    fr = actions[0].frame_range
    start_f = int(round(fr[0]))
    end_f = max(start_f + 1, int(round(fr[1])))
scene.frame_set(start_f)

# Compute character body bounds (prioritize skinned character mesh so long weapons don't zoom out camera)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
body_meshes = [o for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)] or meshes
pts = []
deps = bpy.context.evaluated_depsgraph_get()
for obj in body_meshes:
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    mw = ev.matrix_world
    for v in me.vertices:
        pts.append(mw @ v.co)
    ev.to_mesh_clear()

if pts:
    min_x = min(p.x for p in pts); max_x = max(p.x for p in pts)
    min_y = min(p.y for p in pts); max_y = max(p.y for p in pts)
    min_z = min(p.z for p in pts); max_z = max(p.z for p in pts)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = min_z + 0.54 * (max_z - min_z)
    h = max(0.2, max_z - min_z)
else:
    cx, cy, cz, min_z, h = 0.0, 0.0, 0.9, 0.0, 1.8

# Add subtle reference floor plane right at min_z so any floating/sinking boots are immediately obvious!
bpy.ops.mesh.primitive_plane_add(size=h * 3.5, location=(cx, cy, min_z - 0.002))
floor = bpy.context.active_object
floor_mat = bpy.data.materials.new("AuditFloor")
floor_mat.diffuse_color = (0.18, 0.21, 0.26, 1.0)
floor.data.materials.append(floor_mat)

cam_data = bpy.data.cameras.new("AuditCam")
cam = bpy.data.objects.new("AuditCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

dist = h * 2.15
target = Vector((cx, cy, cz))

def aim_cam(loc: Vector):
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()

# 1) Render 12 evenly spaced keyframes for Front-3/4 and Side-Profile contact sheets
num_sheet = max(4, min(16, int(cfg.get("numFrames", 12))))
sheet_frames = [
    int(round(start_f + (end_f - start_f) * i / max(1, num_sheet - 1)))
    for i in range(num_sheet)
]
for i, f in enumerate(sheet_frames):
    scene.frame_set(f)
    aim_cam(Vector((cx + dist * 0.38, cy - dist * 0.92, min_z + h * 0.68)))
    scene.render.filepath = str(out_dir / f"front_{i:02d}_f{f:03d}.png")
    bpy.ops.render.render(write_still=True)

    aim_cam(Vector((cx + dist * 0.98, cy - dist * 0.14, min_z + h * 0.62)))
    scene.render.filepath = str(out_dir / f"side_{i:02d}_f{f:03d}.png")
    bpy.ops.render.render(write_still=True)

# 2) Optionally render video frames (max 90 frames for snappy ~3s audit video)
video_frames = []
if cfg.get("makeMp4", True):
    total_span = max(1, end_f - start_f)
    stride = max(1, math.ceil(total_span / 90))
    for f in range(start_f, end_f + 1, stride):
        scene.frame_set(f)
        aim_cam(Vector((cx + dist * 0.36, cy - dist * 0.93, min_z + h * 0.68)))
        pf = out_dir / f"vid_front_{f:04d}.png"
        scene.render.filepath = str(pf)
        bpy.ops.render.render(write_still=True)

        aim_cam(Vector((cx + dist * 0.98, cy - dist * 0.14, min_z + h * 0.62)))
        ps = out_dir / f"vid_side_{f:04d}.png"
        scene.render.filepath = str(ps)
        bpy.ops.render.render(write_still=True)
        video_frames.append([f, str(pf), str(ps)])

# 3) Optional 500% zoomed 4-angle hand-grip closeup tiles
hand_frames = []
if cfg.get("includeHandCloseup", True):
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if arms:
        arm = arms[0]
        hand_pb = next(
            (pb for pb in arm.pose.bones
             if ("righthand" in pb.name.lower().replace(":", "").replace("_", "") or pb.name.lower().endswith("hand_r"))
             and not any(t in pb.name.lower() for t in ("thumb", "index", "middle", "ring", "pinky"))),
            None,
        )
        if hand_pb is not None:
            cam_data.lens = 75
            span = max(1, end_f - start_f)
            f_samples = [
                (start_f, Vector((-0.28 * h, -0.34 * h, 0.05 * h)), f"F{start_f:03d} OUTER"),
                (start_f, Vector((0.24 * h, -0.32 * h, 0.06 * h)), f"F{start_f:03d} PALM"),
                (start_f + int(span * 0.14), Vector((-0.30 * h, -0.32 * h, 0.06 * h)), f"F{start_f + int(span * 0.14):03d} CAST1"),
                (start_f + int(span * 0.80), Vector((-0.30 * h, -0.32 * h, 0.05 * h)), f"F{start_f + int(span * 0.80):03d} CAST3"),
            ]
            for h_idx, (hf, hoff, hlbl) in enumerate(f_samples):
                scene.frame_set(hf)
                hc = arm.matrix_world @ ((hand_pb.head + hand_pb.tail) * 0.5)
                ht = hc + Vector((0.0, -0.02 * h, -0.02 * h))
                cam.location = ht + hoff
                cam.rotation_euler = (ht - cam.location).to_track_quat("-Z", "Y").to_euler()
                hp = out_dir / f"hand_{h_idx:02d}.png"
                scene.render.filepath = str(hp)
                bpy.ops.render.render(write_still=True)
                hand_frames.append([hlbl, str(hp)])

meta = {
    "ok": True,
    "startFrame": start_f,
    "endFrame": end_f,
    "sheetFrames": sheet_frames,
    "videoFrames": video_frames,
    "handFrames": hand_frames,
    "charHeight": round(h, 3),
}
(out_dir / "audit_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("AUDIT_RENDER_OK", flush=True)
"""


def _find_blender_exe(store: Any = None) -> str:
    from . import production

    try:
        return str(production.find_blender_executable(store))
    except Exception as exc:
        raise RuntimeError(str(exc) or tr("未检测到本地 Blender，请在顶部「运行环境」中下载或定位 blender.exe")) from exc


def _stitch_contact_sheet(frame_paths: Sequence[Path], labels: Sequence[str], out_path: Path, cols: int = 4) -> Path:
    if not frame_paths:
        raise ValueError(tr("没有可拼接的审片帧"))
    sample = Image.open(frame_paths[0]).convert("RGB")
    fw, fh = sample.size
    rows = max(1, (len(frame_paths) + cols - 1) // cols)
    sheet = Image.new("RGB", (fw * cols, fh * rows), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, (fp, lbl) in enumerate(zip(frame_paths, labels)):
        im = Image.open(fp).convert("RGB")
        x = (idx % cols) * fw
        y = (idx // cols) * fh
        sheet.paste(im, (x, y))
        draw.rectangle([x + 6, y + 6, x + 112, y + 30], fill=(12, 14, 20))
        draw.text((x + 12, y + 12), lbl, fill=(255, 225, 130))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def attach_weapon_to_rig(
    store: Store,
    character_asset_id: str,
    *,
    weapon_asset_id: str | None = None,
    weapon_preset: str = "rune_staff",
    grip_preset: str = "staff_vertical",
    bone_name: str = "RightHand",
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    scale_mode: str = "relative",
    grip_fingers: bool = True,
    auto_palm_center: bool = True,
    name: str | None = None,
) -> dict[str, Any]:
    """Attach an archived weapon GLB or procedural preset onto a rigged character's bone and archive the result."""
    from contextlib import ExitStack

    blender = _find_blender_exe()
    origins = store.combined_origin_presets(character_asset_id, weapon_asset_id)

    with ExitStack() as stack:
        char_path = stack.enter_context(store.open_asset_path(character_asset_id))
        weapon_path = stack.enter_context(store.open_asset_path(weapon_asset_id)) if weapon_asset_id else None
        tmp_str = stack.enter_context(tempfile.TemporaryDirectory(prefix="as_weapon_", dir=store.stage))
        tmp = Path(tmp_str)
        out_glb = tmp / "character_with_weapon.glb"
        script_path = tmp / "attach.py"
        cfg_path = tmp / "cfg.json"
        script_path.write_text(_BLENDER_ATTACH_SCRIPT, encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "characterPath": str(char_path),
                    "weaponPath": str(weapon_path) if weapon_path else None,
                    "weaponPreset": weapon_preset,
                    "gripPreset": grip_preset,
                    "weaponName": name or (weapon_preset if not weapon_path else weapon_path.stem),
                    "boneName": bone_name,
                    "offset": [float(offset[0]), float(offset[1]), float(offset[2])],
                    "rotationDeg": [float(rotation_deg[0]), float(rotation_deg[1]), float(rotation_deg[2])],
                    "scale": float(scale),
                    "scaleMode": str(scale_mode or "relative"),
                    "gripFingers": bool(grip_fingers),
                    "autoPalmCenter": bool(auto_palm_center),
                    "outPath": str(out_glb),
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", str(script_path), "--", str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not out_glb.is_file():
            tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(tr("武器骨骼挂装失败: {tail}", tail=tail))

        out_name = (name or f"{store.asset(character_asset_id)['name'].removesuffix('.glb')}_weapon.glb")
        if not out_name.lower().endswith(".glb"):
            out_name += ".glb"
        archived = store.import_path(
            out_glb,
            source="motion",
            parent_id=character_asset_id,
            operation={
                "kind": "attach_weapon",
                "characterId": character_asset_id,
                "weaponId": weapon_asset_id,
                "weaponPreset": weapon_preset if not weapon_asset_id else None,
                "gripPreset": grip_preset,
                "boneName": bone_name,
                "offset": list(offset),
                "rotationDeg": list(rotation_deg),
                "scale": float(scale),
            },
            name=out_name,
            origin_presets=origins or None,
        )
        return {"ok": True, "asset": archived, "boneName": bone_name, "gripPreset": grip_preset}


def resolve_audit_glb(store: Store, asset_id: str, tmp_dir: Path, *, mannequin: str = "female") -> Path:
    """Return a renderable/auditable GLB path; retarget pure-skeleton motion_clips onto the built-in humanoid mannequin."""
    if store.is_protected(asset_id):
        glb_path = tmp_dir / f"audit_src_{asset_id[:20]}.glb"
        glb_path.write_bytes(store.read_asset_bytes(asset_id, purpose="internal"))
        if os.name != "nt":
            os.chmod(glb_path, 0o600)
    else:
        glb_path = store.asset_path(asset_id)
    try:
        meta = store.asset(asset_id)
    except Exception:
        meta = {}
    is_motion_clip = str(meta.get("category") or "").lower() == "motion_clip"
    try:
        from . import motion_edit, production

        doc = motion_edit._load_glb(glb_path)
        has_meshes = bool(doc.gltf.get("meshes"))
        if is_motion_clip or not has_meshes:
            mannequin_path = production.find_mannequin_glb(mannequin)
            l_pose, r_pose = motion_edit.infer_default_hand_poses(
                str(meta.get("name") or ""), list(meta.get("tags") or []),
            )
            retargeted = motion_edit.retarget_motion(
                glb_path,
                mannequin_path,
                align_rest_pose=True,
                ground_feet=True,
                loop_blend_frames=0,
                left_hand_pose=l_pose,
                right_hand_pose=r_pose,
                anti_clip=True,
            )
            out_path = tmp_dir / "audit_mannequin.glb"
            out_path.write_bytes(retargeted)
            return out_path
    except Exception:
        pass
    return glb_path


def render_motion_audit(
    store: Store,
    asset_id: str,
    *,
    num_frames: int = 12,
    make_mp4: bool = True,
    include_hand_closeup: bool = True,
    run_linter: bool = False,
    fps: int = 30,
) -> dict[str, Any]:
    """Render close-up Front-3/4 + Side-Profile + 500% Hand-Grip sheets, MP4 video, and optional Rig Linter."""
    blender = _find_blender_exe(store)
    audit_root = store.root / "motion_audits" / f"{asset_id[:16]}-{uuid.uuid4().hex[:6]}"
    audit_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="as_audit_", dir=store.stage) as tmp_str:
        tmp = Path(tmp_str)
        glb_path = resolve_audit_glb(store, asset_id, tmp)
        script_path = tmp / "audit.py"
        cfg_path = tmp / "cfg.json"
        frames_dir = tmp / "frames"
        script_path.write_text(_BLENDER_AUDIT_SCRIPT, encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "glbPath": str(glb_path),
                    "outDir": str(frames_dir),
                    "numFrames": max(4, min(16, int(num_frames))),
                    "makeMp4": bool(make_mp4),
                    "includeHandCloseup": bool(include_hand_closeup),
                    "fps": int(fps),
                    "frameWidth": 400,
                    "frameHeight": 400,
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", str(script_path), "--", str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        meta_path = frames_dir / "audit_meta.json"
        if proc.returncode != 0 or not meta_path.is_file():
            tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(tr("动作近景审片渲染失败: {tail}", tail=tail))

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sheet_frames: list[int] = meta.get("sheetFrames", [])
        front_files = [frames_dir / f"front_{i:02d}_f{f:03d}.png" for i, f in enumerate(sheet_frames)]
        side_files = [frames_dir / f"side_{i:02d}_f{f:03d}.png" for i, f in enumerate(sheet_frames)]

        front_sheet = _stitch_contact_sheet(
            front_files, [f"FRONT F{f:03d}" for f in sheet_frames], audit_root / "front34_sheet.png"
        )
        side_sheet = _stitch_contact_sheet(
            side_files, [f"SIDE  F{f:03d}" for f in sheet_frames], audit_root / "side_sheet.png"
        )

        hand_sheet: Path | None = None
        hand_entries = meta.get("handFrames") or []
        if hand_entries:
            hand_sheet = _stitch_contact_sheet(
                [Path(p) for _, p in hand_entries],
                [str(lbl) for lbl, _ in hand_entries],
                audit_root / "hand_closeup_sheet.png",
                cols=2,
            )

        mp4_path: Path | None = None
        vid_entries = meta.get("videoFrames", [])
        if make_mp4 and vid_entries:
            try:
                import cv2
                import numpy as np

                mp4_out = audit_root / "motion_audit.mp4"
                writer = cv2.VideoWriter(
                    str(mp4_out),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(max(10, min(60, fps))),
                    (800, 400),
                )
                try:
                    for fnum, pf, ps in vid_entries:
                        im_f = Image.open(pf).convert("RGB")
                        im_s = Image.open(ps).convert("RGB")
                        combo = Image.new("RGB", (800, 400), (18, 20, 26))
                        combo.paste(im_f, (0, 0))
                        combo.paste(im_s, (400, 0))
                        draw = ImageDraw.Draw(combo)
                        draw.rectangle([8, 8, 170, 32], fill=(10, 12, 18))
                        draw.text((14, 14), f"FRONT 3/4   F{int(fnum):03d}", fill=(255, 225, 130))
                        draw.rectangle([408, 8, 570, 32], fill=(10, 12, 18))
                        draw.text((414, 14), f"SIDE VIEW   F{int(fnum):03d}", fill=(130, 220, 255))
                        bgr = cv2.cvtColor(np.asarray(combo), cv2.COLOR_RGB2BGR)
                        writer.write(bgr)
                finally:
                    writer.release()
                if mp4_out.is_file() and mp4_out.stat().st_size > 1024:
                    mp4_path = mp4_out
            except Exception:
                mp4_path = None

    linter_report = None
    if run_linter:
        from . import rig_linter
        linter_report = rig_linter.diagnose_asset(store, asset_id, fps=fps)

    return {
        "ok": True,
        "assetId": asset_id,
        "startFrame": meta.get("startFrame", 0),
        "endFrame": meta.get("endFrame", 0),
        "charHeight": meta.get("charHeight", 0),
        "frontSheetPath": str(front_sheet),
        "sideSheetPath": str(side_sheet),
        "handSheetPath": str(hand_sheet) if hand_sheet else None,
        "videoPath": str(mp4_path) if mp4_path else None,
        "frontSheetUrl": f"/production/motion/audit-file/{audit_root.name}/front34_sheet.png",
        "sideSheetUrl": f"/production/motion/audit-file/{audit_root.name}/side_sheet.png",
        "handSheetUrl": f"/production/motion/audit-file/{audit_root.name}/hand_closeup_sheet.png" if hand_sheet else None,
        "videoUrl": f"/production/motion/audit-file/{audit_root.name}/motion_audit.mp4" if mp4_path else None,
        "linter": linter_report,
    }
