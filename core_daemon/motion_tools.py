"""Production-grade 3D motion QA & weapon-socket tooling backed by headless Blender + OpenCV.

Provides:
  1. ``attach_weapon_to_rig``: Parent an explicit weapon/prop GLB onto a character's exact bone
     (or canonical slot resolved through the rig map) while keeping skins, animations, and PBR textures intact.
  2. ``render_motion_audit``: Render VFX-free close-up Front-3/4 & Side-Profile contact sheets
     plus an optional 30 FPS side-by-side MP4 preview video.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

from .i18n import tr
from .store import Problem, Store


ALLOWED_GRIP_PRESETS: tuple[str, ...] = (
    "staff_vertical",
    "sword_blade_up",
    "dagger_reverse",
    "wand_point",
    "custom",
)


def _validate_vec3(value: Sequence[float] | None, field_name: str) -> list[float]:
    if value is None:
        return [0.0, 0.0, 0.0]
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise Problem(
            422,
            tr("{field} 必须包含 3 个数值", field=field_name),
            code="INVALID_VECTOR3",
            extra={"field": field_name},
        )
    out: list[float] = []
    for item in value:
        try:
            f = float(item)
        except (TypeError, ValueError) as exc:
            raise Problem(
                422,
                tr("{field} 包含无效数值", field=field_name),
                code="INVALID_VECTOR3",
                extra={"field": field_name},
            ) from exc
        if not math.isfinite(f):
            raise Problem(
                422,
                tr("{field} 必须为有限数值", field=field_name),
                code="INVALID_VECTOR3",
                extra={"field": field_name},
            )
        out.append(f)
    return out


_BLENDER_ATTACH_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Euler, Matrix, Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["characterPath"])

armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
if not armatures:
    raise RuntimeError("Target character GLB has no Armature/skeleton to attach weapon to")
arm = armatures[0]

target_bone = str(cfg["boneName"])
if target_bone not in arm.data.bones:
    bones = [b.name for b in arm.data.bones]
    raise RuntimeError(f"Bone {target_bone!r} not found in armature; available={bones[:25]}")

existing = set(bpy.context.scene.objects)
weapon_path = cfg.get("weaponPath")
if not weapon_path:
    raise RuntimeError("weaponPath is required")
bpy.ops.import_scene.gltf(filepath=weapon_path)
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
for obj in list(bpy.context.scene.objects):
    if obj not in existing and obj != weapon:
        bpy.data.objects.remove(obj, do_unlink=True)

weapon.name = cfg.get("weaponName") or "Attached_Weapon"

# Measure skinned character body height for reference output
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
char_h = max(0.05, (max(char_zs) - min_char_z) if char_zs else 1.8)

# Optional weight cleanup using explicit vertex-group lists only
if cfg.get("cleanSkirtArmWeights", False):
    arm_vg_names = set(cfg.get("armVertexGroups") or [])
    lower_vg_names = set(cfg.get("lowerVertexGroups") or [])
    fallback_vg_name = cfg.get("fallbackVertexGroup")
    hips_z_limit = None
    hips_bone_name = cfg.get("hipsBoneName")
    if hips_bone_name and hips_bone_name in arm.data.bones:
        hips_z_limit = float((arm.matrix_world @ arm.data.bones[hips_bone_name].head_local).z)
    if arm_vg_names and lower_vg_names:
        for obj in char_meshes:
            if not obj.vertex_groups:
                continue
            arm_vgs = [vg for vg in obj.vertex_groups if vg.name in arm_vg_names]
            if not arm_vgs:
                continue
            arm_vg_idx = {vg.index for vg in arm_vgs}
            lower_vg_idx = {vg.index for vg in obj.vertex_groups if vg.name in lower_vg_names}
            if not lower_vg_idx:
                continue
            fallback_vg = obj.vertex_groups.get(fallback_vg_name) if fallback_vg_name else None
            mw = obj.matrix_world
            for v in obj.data.vertices:
                wp = mw @ v.co
                if hips_z_limit is not None and wp.z > hips_z_limit:
                    continue
                v_groups = list(v.groups)
                if not any(g.group in arm_vg_idx and g.weight > 1e-4 for g in v_groups):
                    continue
                if any(g.group in lower_vg_idx and g.weight > 0.05 for g in v_groups):
                    rem_total = sum(g.weight for g in v_groups if g.group not in arm_vg_idx)
                    for vg in arm_vgs:
                        vg.remove([v.index])
                    if rem_total > 1e-5:
                        for g in v.groups:
                            g.weight /= rem_total
                    elif fallback_vg is not None:
                        fallback_vg.add([v.index], 1.0, "REPLACE")

# Preserve the weapon asset's own size multiplied only by the caller's explicit scale factor
pb = arm.pose.bones[target_bone]
bone_world_scale = max((arm.matrix_world @ pb.matrix).to_scale().length / math.sqrt(3.0), 1e-5)
explicit_scale = float(cfg.get("scale", 1.0))
mesh_scale = explicit_scale / bone_world_scale
for v in weapon.data.vertices:
    v.co *= mesh_scale
weapon.data.update()

weapon.parent = arm
weapon.parent_type = "BONE"
weapon.parent_bone = target_bone
weapon.matrix_parent_inverse.identity()

# Curl explicit finger chains resolved from the rig map
finger_chains = cfg.get("fingerChains") or {}
hand_side = str(cfg.get("handSide") or "")
if cfg.get("gripFingers", True) and hand_side in ("left", "right") and finger_chains:
    raw_pts = [v.co for v in weapon.data.vertices]
    raw_span = max(
        max(p.x for p in raw_pts) - min(p.x for p in raw_pts),
        max(p.y for p in raw_pts) - min(p.y for p in raw_pts),
        max(p.z for p in raw_pts) - min(p.z for p in raw_pts),
        1e-4,
    )
    mid_xy = [math.hypot(v.co.x, v.co.y) for v in weapon.data.vertices if abs(v.co.z) <= 0.15 * raw_span]
    shaft_r_world = (min(max(mid_xy) if mid_xy else 0.011 * char_h, 0.025 * char_h)) * bone_world_scale
    skin_r_world = 0.0065 * char_h
    orbit_r = max(0.014 * char_h, shaft_r_world + skin_r_world)
    mid_chain = finger_chains.get("middle") or []
    m1_b = arm.data.bones.get(mid_chain[0]) if len(mid_chain) >= 1 and mid_chain[0] else None
    m2_b = arm.data.bones.get(mid_chain[1]) if len(mid_chain) >= 2 and mid_chain[1] else None
    phalanx_len = ((m2_b.head_local - m1_b.head_local).length * bone_world_scale) if (m1_b and m2_b) else (0.016 * char_h)
    base_wrap_deg = max(36.0, min(62.0, math.degrees(2.0 * math.atan2(phalanx_len, 2.0 * orbit_r))))
    j1 = base_wrap_deg * 0.96
    j2 = base_wrap_deg * 1.18
    j3 = base_wrap_deg * 0.92
    s_dir = 1.0 if hand_side == "right" else -1.0
    curl_table = {
        "index":  [(j1 * 0.94, 0, -3 * s_dir), (j2 * 0.96, 0, 0), (j3 * 0.95, 0, 0)],
        "middle": [(j1 * 1.00, 0, 0),          (j2 * 1.02, 0, 0), (j3 * 1.00, 0, 0)],
        "ring":   [(j1 * 1.04, 0, 3 * s_dir),  (j2 * 1.04, 0, 0), (j3 * 1.00, 0, 0)],
        "little": [(j1 * 0.98, 0, 6 * s_dir),  (j2 * 0.98, 0, 0), (j3 * 0.95, 0, 0)],
        "thumb":  [(14, -18 * s_dir, 34 * s_dir), (-14, 0, 26 * s_dir), (-18, 0, 20 * s_dir)],
    }
    all_actions = list(bpy.data.actions) or [None]
    orig_action = arm.animation_data.action if arm.animation_data else None
    for act in all_actions:
        if arm.animation_data and act is not None:
            arm.animation_data.action = act
        f_start, f_end = 0, 1
        if act is not None:
            fr = act.frame_range
            f_start, f_end = int(round(fr[0])), max(int(round(fr[1])), int(round(fr[0])) + 1)
        for finger, deg_list in curl_table.items():
            chain = finger_chains.get(finger) or []
            for ph_idx, bname in enumerate(chain[:3]):
                if not bname or bname not in arm.pose.bones:
                    continue
                pbone = arm.pose.bones[bname]
                rx, ry, rz = (math.radians(d) for d in deg_list[ph_idx])
                q = Euler((rx, ry, rz), "XYZ").to_quaternion()
                pbone.rotation_mode = "QUATERNION"
                pbone.rotation_quaternion = q
                if act is not None:
                    pbone.keyframe_insert(data_path="rotation_quaternion", frame=f_start)
                    pbone.keyframe_insert(data_path="rotation_quaternion", frame=f_end)
    if arm.animation_data and orig_action is not None:
        arm.animation_data.action = orig_action

bpy.context.scene.frame_set(0)
bpy.context.view_layer.update()

off = cfg["offset"]
rot = cfg["rotationDeg"]
grip_preset = str(cfg["gripPreset"]).lower()
palm_base = Vector((0.0, 0.0, 0.0))
anat_rot_mat = None
if (cfg.get("autoPalmCenter", True) or grip_preset != "custom") and finger_chains:
    hb = arm.data.bones[target_bone]
    hpb = arm.pose.bones[target_bone]
    hm_inv = hb.matrix_local.inverted()
    hpb_inv = hpb.matrix.inverted()

    def _head_local(finger, idx):
        chain = finger_chains.get(finger) or []
        if idx < len(chain) and chain[idx] and chain[idx] in arm.data.bones:
            return hm_inv @ arm.data.bones[chain[idx]].head_local
        return None

    idx_k = _head_local("index", 0)
    mid_k = _head_local("middle", 0)
    rng_k = _head_local("ring", 0)
    pnk_k = _head_local("little", 0)
    thumb_tip = _head_local("thumb", 2) or _head_local("thumb", 1)
    knuckles = [p for p in (idx_k, mid_k, rng_k, pnk_k) if p is not None]

    posed_arc_pts = []
    for fn in ("index", "middle", "ring"):
        for bname in (finger_chains.get(fn) or []):
            if bname and bname in arm.pose.bones:
                posed_arc_pts.append(hpb_inv @ arm.pose.bones[bname].head)

    if knuckles:
        avg_k = sum(knuckles, Vector((0.0, 0.0, 0.0))) / len(knuckles)
        if cfg.get("autoPalmCenter", True):
            if posed_arc_pts:
                ys = [p.y for p in posed_arc_pts]
                zs = [p.z for p in posed_arc_pts]
                cx = avg_k.x
                cy = (min(ys) * 0.58 + max(ys) * 0.42) - hb.length
                cz = (min(zs) * 0.42 + max(zs) * 0.58)
                palm_base = Vector((cx, cy, cz))
            else:
                palm_y = avg_k.y - hb.length
                palm_z = (thumb_tip.z * 0.52 if thumb_tip and abs(thumb_tip.z) > 1e-4 else hb.length * 0.65)
                palm_base = Vector((avg_k.x, palm_y, palm_z))
        if grip_preset != "custom" and idx_k is not None and pnk_k is not None:
            knuckle_ax = (idx_k - pnk_k).normalized()
            finger_dir = (mid_k if mid_k is not None else avg_k).normalized()
            palm_n = knuckle_ax.cross(finger_dir)
            if palm_n.length < 1e-4:
                palm_n = Vector((0.0, 0.0, 1.0))
            else:
                palm_n.normalize()
            if thumb_tip is not None and palm_n.dot(thumb_tip) < 0:
                palm_n = -palm_n
            finger_dir = palm_n.cross(knuckle_ax).normalized()
            if grip_preset == "staff_vertical":
                z_ax = knuckle_ax
                y_ax = finger_dir
                x_ax = y_ax.cross(z_ax).normalized()
                y_ax = z_ax.cross(x_ax).normalized()
            elif grip_preset == "sword_blade_up":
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
                raise RuntimeError(f"Unsupported gripPreset: {grip_preset!r}")
            anat_rot_mat = Matrix((
                (x_ax.x, y_ax.x, z_ax.x),
                (x_ax.y, y_ax.y, z_ax.y),
                (x_ax.z, y_ax.z, z_ax.z),
            ))

weapon.location = palm_base + Vector((float(off[0]) / bone_world_scale, float(off[1]) / bone_world_scale, float(off[2]) / bone_world_scale))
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

start_f, end_f = 0, 60
actions = list(bpy.data.actions)
if actions:
    fr = actions[0].frame_range
    start_f = int(round(fr[0]))
    end_f = max(start_f + 1, int(round(fr[1])))
scene.frame_set(start_f)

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

# Optional 4-frame evenly spaced hand close-up tiles using the explicit hand bone from rig map
hand_frames = []
hand_bone_name = cfg.get("handBoneName")
if cfg.get("includeHandCloseup", True) and hand_bone_name:
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if arms and hand_bone_name in arms[0].pose.bones:
        arm = arms[0]
        hand_pb = arm.pose.bones[hand_bone_name]
        cam_data.lens = 75
        span = max(1, end_f - start_f)
        fractions = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
        offsets = (
            Vector((-0.28 * h, -0.34 * h, 0.05 * h)),
            Vector((0.24 * h, -0.32 * h, 0.06 * h)),
            Vector((-0.30 * h, -0.32 * h, 0.06 * h)),
            Vector((-0.30 * h, -0.32 * h, 0.05 * h)),
        )
        for h_idx, (frac, hoff) in enumerate(zip(fractions, offsets)):
            hf = start_f + int(round(span * frac))
            hlbl = f"F{hf:03d} ({int(round(frac * 100))}%)"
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
        draw.rectangle([x + 6, y + 6, x + 132, y + 30], fill=(12, 14, 20))
        draw.text((x + 12, y + 12), lbl, fill=(255, 225, 130))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def _resolve_attach_rig_context(
    store: Store,
    character_asset_id: str,
    char_path: Path,
    requested_bone: str,
) -> tuple[str, str, dict[str, list[str | None]], str | None]:
    """Resolve exact bone name, hand side ('left'/'right'/''), rig-map finger chains, and hips bone."""
    from . import motion_edit

    doc = motion_edit._load_glb(char_path)
    nodes = doc.gltf.get("nodes", [])
    resolved = motion_edit.resolve_rig_map(
        doc.gltf,
        store=store,
        asset_id=character_asset_id,
        allow_empty=True,
    )
    slot_map = resolved.slot_map
    anims = doc.gltf.get("animations") or []
    primary_anim = anims[0] if anims else None
    node_idx = motion_edit._find_joint_node(
        doc.gltf,
        requested_bone,
        primary_anim,
        rig_map=slot_map,
        asset_id=character_asset_id,
    )
    exact_bone = str(nodes[node_idx].get("name") or "")
    if not exact_bone:
        raise Problem(422, tr("目标骨骼节点缺少名称"), code="BONE_NOT_FOUND")

    node_to_slot = {v: k for k, v in slot_map.items()}
    slot = node_to_slot.get(node_idx)
    hand_side = "right" if slot == "right_hand" else ("left" if slot == "left_hand" else "")

    def _bone_for_slot(s: str) -> str | None:
        idx = slot_map.get(s)
        if idx is None or not (0 <= idx < len(nodes)):
            return None
        nm = nodes[idx].get("name")
        return str(nm) if isinstance(nm, str) and nm else None

    finger_chains: dict[str, list[str | None]] = {}
    if hand_side:
        for finger in ("thumb", "index", "middle", "ring", "little"):
            chain = [_bone_for_slot(f"{hand_side}_{finger}_{i}") for i in (1, 2, 3)]
            if any(chain):
                finger_chains[finger] = chain

    hips_bone = _bone_for_slot("hips")
    return exact_bone, hand_side, finger_chains, hips_bone


def attach_weapon_to_rig(
    store: Store,
    character_asset_id: str,
    *,
    weapon_asset_id: str,
    grip_preset: str,
    bone_name: str,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    grip_fingers: bool = True,
    auto_palm_center: bool = True,
    clean_skirt_arm_weights: bool = False,
    arm_vertex_groups: Sequence[str] | None = None,
    lower_vertex_groups: Sequence[str] | None = None,
    fallback_vertex_group: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Attach an archived weapon GLB onto a rigged character's exact bone (or rig-map slot)."""
    from contextlib import ExitStack
    from . import motion_doc

    if not isinstance(weapon_asset_id, str) or not weapon_asset_id.strip():
        raise Problem(
            422,
            tr("请提供有效的武器资产 ID（weaponId）"),
            code="WEAPON_ASSET_REQUIRED",
            extra={"field": "weaponId"},
        )
    if not isinstance(bone_name, str) or not bone_name.strip():
        raise Problem(
            422,
            tr("请提供明确的目标挂载骨骼名称或骨架槽位（boneName）"),
            code="BONE_REQUIRED",
            extra={"field": "boneName"},
        )
    grip_clean = str(grip_preset or "").strip().lower()
    if grip_clean not in ALLOWED_GRIP_PRESETS:
        raise Problem(
            422,
            tr(
                "无效的握持预设 {grip}，可选值：{allowed}",
                grip=grip_preset,
                allowed=", ".join(ALLOWED_GRIP_PRESETS),
            ),
            code="INVALID_GRIP_PRESET",
            extra={"field": "gripPreset", "value": grip_preset, "allowed": list(ALLOWED_GRIP_PRESETS)},
        )
    offset_v = _validate_vec3(offset, "offset")
    rot_v = _validate_vec3(rotation_deg, "rotationDeg")
    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        raise Problem(422, tr("scale 必须为正有限数值"), code="INVALID_SCALE", extra={"field": "scale"})

    if clean_skirt_arm_weights and (not arm_vertex_groups or not lower_vertex_groups):
        raise Problem(
            422,
            tr("启用蒙皮权重清理时必须提供明确的 armVertexGroups 与 lowerVertexGroups 列表"),
            code="VERTEX_GROUPS_REQUIRED",
        )

    blender = _find_blender_exe(store)
    char_meta = store.asset(character_asset_id)
    origins = store.combined_origin_presets(character_asset_id, weapon_asset_id)

    with ExitStack() as stack:
        char_path = stack.enter_context(store.open_asset_path(character_asset_id))
        weapon_path = stack.enter_context(store.open_asset_path(weapon_asset_id))
        exact_bone, hand_side, finger_chains, hips_bone = _resolve_attach_rig_context(
            store, character_asset_id, char_path, bone_name.strip()
        )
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
                    "weaponPath": str(weapon_path),
                    "gripPreset": grip_clean,
                    "weaponName": name or weapon_path.stem,
                    "boneName": exact_bone,
                    "handSide": hand_side,
                    "fingerChains": finger_chains,
                    "hipsBoneName": hips_bone,
                    "offset": offset_v,
                    "rotationDeg": rot_v,
                    "scale": scale_f,
                    "gripFingers": bool(grip_fingers),
                    "autoPalmCenter": bool(auto_palm_center),
                    "cleanSkirtArmWeights": bool(clean_skirt_arm_weights),
                    "armVertexGroups": list(arm_vertex_groups or []),
                    "lowerVertexGroups": list(lower_vertex_groups or []),
                    "fallbackVertexGroup": fallback_vertex_group,
                    "outPath": str(out_glb),
                },
                ensure_ascii=False,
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

        out_name = name or f"{char_meta['name'].removesuffix('.glb')}_weapon.glb"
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
                "gripPreset": grip_clean,
                "boneName": exact_bone,
                "offset": offset_v,
                "rotationDeg": rot_v,
                "scale": scale_f,
            },
            name=out_name,
            origin_presets=origins or None,
            skeleton_standard=char_meta.get("skeletonStandard"),
        )
        motion_doc.copy_rig_profile(store, character_asset_id, archived["id"])
        return {"ok": True, "asset": archived, "boneName": exact_bone, "gripPreset": grip_clean}


def resolve_audit_glb_with_rig(
    store: Store,
    asset_id: str,
    tmp_dir: Path,
    *,
    mannequin: str | None = None,
) -> tuple[Path, str | None, str | None]:
    """Return `(glb_path, effective_asset_id, effective_skeleton_standard)` for auditing.

    Pure-skeleton clips require an explicit `mannequin` (`'female'` or `'male'`) and retarget
    without guessing hand poses; any retarget failure propagates as an error.
    """
    from . import motion_edit, production

    if store.is_protected(asset_id):
        glb_path = tmp_dir / f"audit_src_{asset_id[:20]}.glb"
        glb_path.write_bytes(store.read_asset_bytes(asset_id, purpose="internal"))
        if os.name != "nt":
            os.chmod(glb_path, 0o600)
    else:
        glb_path = store.asset_path(asset_id)

    meta = store.asset(asset_id)
    is_motion_clip = str(meta.get("category") or "").lower() == "motion_clip"
    doc = motion_edit._load_glb(glb_path)
    has_meshes = bool(doc.gltf.get("meshes"))
    if is_motion_clip or not has_meshes:
        if not mannequin:
            raise Problem(
                422,
                tr("该资产不含可见网格，审片需要显式指定 mannequin（female 或 male）"),
                code="MANNEQUIN_REQUIRED",
                extra={"assetId": asset_id, "allowed": ["female", "male"]},
            )
        mannequin_path = production.find_mannequin_glb(mannequin)
        retargeted = motion_edit.retarget_motion(
            glb_path,
            mannequin_path,
            align_rest_pose=True,
            ground_feet=True,
            loop_blend_frames=0,
            left_hand_pose=None,
            right_hand_pose=None,
            anti_clip=True,
            store=store,
            source_asset_id=asset_id,
            target_skeleton_standard="assetstudio_mannequin",
        )
        out_path = tmp_dir / "audit_mannequin.glb"
        out_path.write_bytes(retargeted)
        return out_path, None, "assetstudio_mannequin"
    return glb_path, asset_id, meta.get("skeletonStandard")


def resolve_audit_glb(store: Store, asset_id: str, tmp_dir: Path, *, mannequin: str | None = None) -> Path:
    glb_path, _, _ = resolve_audit_glb_with_rig(store, asset_id, tmp_dir, mannequin=mannequin)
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
    mannequin: str | None = None,
) -> dict[str, Any]:
    """Render close-up Front-3/4 + Side-Profile + optional hand-closeup sheets, MP4 video, and optional Rig Linter."""
    from . import motion_edit

    blender = _find_blender_exe(store)
    audit_root = store.root / "motion_audits" / f"{asset_id[:16]}-{uuid.uuid4().hex[:6]}"
    audit_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="as_audit_", dir=store.stage) as tmp_str:
        tmp = Path(tmp_str)
        glb_path, eff_asset_id, eff_standard = resolve_audit_glb_with_rig(
            store, asset_id, tmp, mannequin=mannequin
        )
        hand_bone_name: str | None = None
        if include_hand_closeup:
            doc = motion_edit._load_glb(glb_path)
            nodes = doc.gltf.get("nodes", [])
            resolved = motion_edit.resolve_rig_map(
                doc.gltf,
                store=store,
                asset_id=eff_asset_id,
                skeleton_standard=eff_standard,
                allow_empty=True,
            )
            h_idx = resolved.slot_map.get("right_hand")
            if h_idx is None:
                h_idx = resolved.slot_map.get("left_hand")
            if h_idx is not None and 0 <= h_idx < len(nodes):
                nm = nodes[h_idx].get("name")
                hand_bone_name = str(nm) if isinstance(nm, str) and nm else None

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
                    "handBoneName": hand_bone_name,
                    "fps": int(fps),
                    "frameWidth": 400,
                    "frameHeight": 400,
                },
                ensure_ascii=False,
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
        linter_report = rig_linter.diagnose_asset(store, asset_id, fps=fps, mannequin=mannequin)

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
