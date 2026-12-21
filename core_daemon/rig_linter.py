"""Automated Rig, Skinning & Motion Health Linter + Repair.

Uses explicit rig-map bone sets to check:
  1. Cross-region skinning weight bleed (arm/hand bones bleeding onto lower-body bones)
  2. Unskinned root meshes (reported for inspection, never deleted by name)
  3. Ground-contact errors (floating or sinking feet across animation frames)
  4. Weapon-to-torso clipping collisions across frames
  5. A-pose vs T-pose rest-arm slope from the mapped upper-arm bone
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import motion_doc, motion_edit, motion_tools
from .store import Store


_ARM_BLEED_SLOTS: tuple[str, ...] = (
    "left_lower_arm",
    "right_lower_arm",
    "left_hand",
    "right_hand",
    *(
        f"{side}_{finger}_{idx}"
        for side in ("left", "right")
        for finger in ("thumb", "index", "middle", "ring", "little")
        for idx in (1, 2, 3)
    ),
)

_LOWER_BLEED_SLOTS: tuple[str, ...] = (
    "hips",
    "left_upper_leg",
    "right_upper_leg",
    "left_lower_leg",
    "right_lower_leg",
    "left_foot",
    "right_foot",
    "left_toes",
    "right_toes",
)

_FOOT_AUDIT_SLOTS: tuple[str, ...] = (
    "left_foot",
    "right_foot",
    "left_toes",
    "right_toes",
    "left_front_paw",
    "right_front_paw",
    "left_hind_paw",
    "right_hind_paw",
)

_SPINE_AUDIT_SLOTS: tuple[str, ...] = ("spine", "chest", "upper_chest")


def _resolve_rig_sets(
    store: Store,
    asset_id: str | None,
    glb_path: Path,
    *,
    skeleton_standard: str | None = None,
) -> dict[str, Any]:
    """Resolve bone-name sets from the asset's explicit rig map (raises RIG_MAP_REQUIRED if skinned/animated without one)."""
    doc = motion_edit._load_glb(glb_path)
    nodes = doc.gltf.get("nodes", [])
    skins = doc.gltf.get("skins") or []
    anims = doc.gltf.get("animations") or []
    if not skins and not anims:
        return {
            "hasSkeleton": False,
            "isHumanoid": False,
            "skeletonKind": "none",
            "rigType": "none",
            "rightUpperArmBone": None,
            "hipsBone": None,
            "armBones": [],
            "lowerBones": [],
            "fallbackLowerBone": None,
            "footBones": [],
            "spineBones": [],
        }

    resolved = motion_edit.resolve_rig_map(
        doc.gltf,
        store=store,
        asset_id=asset_id,
        skeleton_standard=skeleton_standard,
        allow_empty=False,
    )
    slot_map = resolved.slot_map

    def _bname(slot: str) -> str | None:
        idx = slot_map.get(slot)
        if idx is None or not (0 <= idx < len(nodes)):
            return None
        nm = nodes[idx].get("name")
        return str(nm) if isinstance(nm, str) and nm else None

    is_humanoid = resolved.rig_type == "humanoid" or (
        "left_upper_arm" in slot_map and "left_upper_leg" in slot_map
    )
    skeleton_kind = resolved.skeleton_standard or ("vrm" if resolved.vrm_detected else resolved.rig_type)
    arm_bones = [bn for s in _ARM_BLEED_SLOTS if (bn := _bname(s))]
    lower_bones = [bn for s in _LOWER_BLEED_SLOTS if (bn := _bname(s))]
    fallback_lower = _bname("hips") or _bname("left_upper_leg") or _bname("right_upper_leg")
    foot_bones = [bn for s in _FOOT_AUDIT_SLOTS if (bn := _bname(s))]
    spine_bones = [bn for s in _SPINE_AUDIT_SLOTS if (bn := _bname(s))]

    return {
        "hasSkeleton": True,
        "isHumanoid": is_humanoid,
        "skeletonKind": skeleton_kind,
        "rigType": resolved.rig_type,
        "rightUpperArmBone": _bname("right_upper_arm"),
        "hipsBone": _bname("hips"),
        "armBones": arm_bones,
        "lowerBones": lower_bones,
        "fallbackLowerBone": fallback_lower,
        "footBones": foot_bones,
        "spineBones": spine_bones,
    }


_BLENDER_DIAGNOSE_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
rig_sets = cfg.get("rigSets") or {}
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"])

armatures = [o for o in scene.objects if o.type == "ARMATURE"]
meshes = [o for o in scene.objects if o.type == "MESH"]
skinned_meshes = [o for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)]
unskinned_meshes = [o for o in meshes if o not in skinned_meshes]
# Report unskinned root meshes structurally when the asset has a skinned character; never filter by name.
helper_meshes = [
    o.name for o in unskinned_meshes
    if o.parent is None and skinned_meshes
]
attached_weapons = [o for o in unskinned_meshes if o.parent is not None and o.parent_type == "BONE"]

issues = []
score = 100

if helper_meshes:
    score -= 10
    issues.append({
        "severity": "warning",
        "code": "STRAY_HELPER_MESH",
        "message": f"检测到未蒙皮的根级网格 ({', '.join(helper_meshes)})，请检查是否为多余辅助几何体",
        "autoFixable": False,
    })

bone_names = [b.name for b in armatures[0].data.bones] if armatures else []
is_humanoid_rig = bool(armatures and rig_sets.get("isHumanoid"))
if not armatures:
    skeleton_kind = "none"
    score -= 35
    issues.append({
        "severity": "error",
        "code": "NO_ARMATURE",
        "message": "模型缺少骨骼（Armature），无法驱动角色动画",
        "autoFixable": False,
    })
else:
    skeleton_kind = f"{rig_sets.get('skeletonKind') or 'unknown'} ({len(bone_names)} 骨)"

# Measure skinned character body height and ground Z at frame 0
start_f, end_f = 0, 0
if bpy.data.actions:
    fr = bpy.data.actions[0].frame_range
    start_f = int(round(fr[0]))
    end_f = max(start_f, int(round(fr[1])))
scene.frame_set(start_f)
deps = bpy.context.evaluated_depsgraph_get()

body_targets = skinned_meshes or meshes
zs = []
xs = []
for obj in body_targets:
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    mw = ev.matrix_world
    for v in me.vertices:
        wp = mw @ v.co
        zs.append(wp.z)
        xs.append(wp.x)
    ev.to_mesh_clear()

min_z = min(zs) if zs else 0.0
max_z = max(zs) if zs else 1.8
char_h = max(0.05, max_z - min_z)

if abs(min_z) > 0.05 * char_h:
    score -= 8
    issues.append({
        "severity": "warning",
        "code": "GROUND_OFFSET",
        "message": f"角色脚底未对齐地面（初始偏移 {min_z:+.3f}m），建议归零接地",
        "autoFixable": True,
    })

# 1) Detect A-Pose vs T-Pose from the rig map's right_upper_arm bone
rest_pose_type = "unknown"
right_ua_name = rig_sets.get("rightUpperArmBone")
if armatures and right_ua_name:
    arm = armatures[0]
    ua = arm.data.bones.get(right_ua_name)
    if ua is not None:
        vec = (ua.tail_local - ua.head_local).normalized()
        slope = abs(vec.z) / max(1e-4, math.hypot(vec.x, vec.y))
        rest_pose_type = "A-Pose" if slope > 0.32 else "T-Pose"

# 2) Detect cross-region skinning weight bleed using rig-map bone sets
bleed_verts = 0
bleed_bones = set()
arm_bone_set = set(rig_sets.get("armBones") or [])
lower_bone_set = set(rig_sets.get("lowerBones") or [])
hips_z_limit = None
hips_name = rig_sets.get("hipsBone")
if armatures and hips_name:
    hb = armatures[0].data.bones.get(hips_name)
    if hb is not None:
        hips_z_limit = float((armatures[0].matrix_world @ hb.head_local).z)

if armatures and arm_bone_set and lower_bone_set:
    for obj in skinned_meshes:
        if not obj.vertex_groups:
            continue
        arm_vg_idx = {vg.index: vg.name for vg in obj.vertex_groups if vg.name in arm_bone_set}
        lower_vg_idx = {vg.index for vg in obj.vertex_groups if vg.name in lower_bone_set}
        if not arm_vg_idx or not lower_vg_idx:
            continue
        mw = obj.matrix_world
        for v in obj.data.vertices:
            wp = mw @ v.co
            if hips_z_limit is not None and wp.z > hips_z_limit:
                continue
            vgs = list(v.groups)
            hit_arm = [arm_vg_idx[g.group] for g in vgs if g.group in arm_vg_idx and g.weight > 0.02]
            if not hit_arm:
                continue
            has_lower = any(g.group in lower_vg_idx and g.weight > 0.05 for g in vgs)
            if has_lower:
                bleed_verts += 1
                for bn in hit_arm:
                    bleed_bones.add(bn)

if bleed_verts > 0:
    penalty = min(30, 10 + bleed_verts // 40)
    score -= penalty
    issues.append({
        "severity": "error" if bleed_verts > 50 else "warning",
        "code": "SKIRT_ARM_WEIGHT_BLEED",
        "message": f"检测到 {bleed_verts} 个下身顶点同时绑定了手部/前臂骨骼（{', '.join(sorted(bleed_bones)[:4])}）",
        "autoFixable": True,
    })

# 3) Per-frame animation audit: foot grounding stability + weapon-torso clipping using rig-map bones
max_foot_drift = 0.0
foot_drift_frames = []
weapon_clip_frames = []
sample_frames = []
foot_name_set = set(rig_sets.get("footBones") or [])
spine_name_set = set(rig_sets.get("spineBones") or [])
if armatures and end_f > start_f:
    arm = armatures[0]
    foot_bones = [pb for pb in arm.pose.bones if pb.name in foot_name_set]
    sample_frames = list(range(start_f, end_f + 1))
    base_min_foot_z = None
    spine_bones = [pb for pb in arm.pose.bones if pb.name in spine_name_set]
    for f in sample_frames:
        scene.frame_set(f)
        if foot_bones:
            fz = min((arm.matrix_world @ pb.head).z for pb in foot_bones)
            if base_min_foot_z is None:
                base_min_foot_z = fz
            drift = abs(fz - base_min_foot_z)
            if drift > max_foot_drift:
                max_foot_drift = drift
            if drift > 0.035 * char_h:
                foot_drift_frames.append(f)
        if attached_weapons and spine_bones:
            torso_pts = [arm.matrix_world @ pb.head for pb in spine_bones]
            torso_r = 0.085 * char_h
            clipped = False
            for w in attached_weapons:
                wmw = w.matrix_world
                bb = [Vector(c) for c in w.bound_box]
                w_min = Vector((min(p.x for p in bb), min(p.y for p in bb), min(p.z for p in bb)))
                w_max = Vector((max(p.x for p in bb), max(p.y for p in bb), max(p.z for p in bb)))
                for k in range(11):
                    t = k / 10.0
                    lp = w_min.lerp(w_max, t)
                    wp = wmw @ lp
                    for tp in torso_pts:
                        if (wp - tp).length < torso_r:
                            clipped = True
                            break
                    if clipped:
                        break
            if clipped:
                weapon_clip_frames.append(f)

if foot_drift_frames:
    score -= min(18, 6 + len(foot_drift_frames) * 2)
    issues.append({
        "severity": "warning",
        "code": "FOOT_FLOAT_OR_SINK",
        "message": f"检测到 {len(foot_drift_frames)} 帧脚底浮空或穿地（最大偏移 {max_foot_drift / char_h * 100:.1f}% 身高，如 F{foot_drift_frames[0]}）",
        "autoFixable": True,
    })

weapon_local_bounds = []
for w in attached_weapons:
    bb = [Vector(c) for c in w.bound_box]
    if bb:
        w_min = Vector((min(p.x for p in bb), min(p.y for p in bb), min(p.z for p in bb)))
        w_max = Vector((max(p.x for p in bb), max(p.y for p in bb), max(p.z for p in bb)))
        ext = w_max - w_min
        r_est = max(0.015, min(ext.x, ext.y, ext.z) * 0.5)
        weapon_local_bounds.append({
            "name": w.name,
            "bone": w.parent_bone or "",
            "start": [round(float(w_min.x), 4), round(float(w_min.y), 4), round(float(w_min.z), 4)],
            "end": [round(float(w_max.x), 4), round(float(w_max.y), 4), round(float(w_max.z), 4)],
            "radius": round(float(r_est), 4),
        })

if weapon_clip_frames:
    score -= min(20, 8 + len(weapon_clip_frames) * 3)
    issues.append({
        "severity": "warning",
        "code": "WEAPON_TORSO_CLIP",
        "message": f"检测到武器杆身在 {len(weapon_clip_frames)} 帧接近/穿插躯干（如 F{weapon_clip_frames[0]}），建议调整握姿或 IK 目标",
        "autoFixable": bool(weapon_local_bounds),
    })

score = max(0, min(100, int(score)))
report = {
    "ok": True,
    "healthScore": score,
    "pass": score >= 80 and not any(i["severity"] == "error" for i in issues),
    "skeletonKind": skeleton_kind,
    "rigType": rig_sets.get("rigType") or "unknown",
    "isHumanoid": is_humanoid_rig,
    "boneCount": len(bone_names),
    "restPose": rest_pose_type,
    "charHeight": round(char_h, 3),
    "groundOffset": round(min_z, 4),
    "frameRange": [start_f, end_f],
    "checkedFrames": len(sample_frames),
    "bleedVertexCount": bleed_verts,
    "bleedBones": sorted(bleed_bones),
    "strayHelperMeshes": helper_meshes,
    "attachedWeapons": [w.name for w in attached_weapons],
    "weaponLocalBounds": weapon_local_bounds,
    "maxFootDriftRatio": round(max_foot_drift / max(char_h, 1e-4), 4),
    "footDriftFrames": foot_drift_frames[:8],
    "weaponClipFrames": weapon_clip_frames[:8],
    "issues": issues,
}
print(json.dumps(report, ensure_ascii=False), flush=True)
"""


_BLENDER_REPAIR_SCRIPT = r"""
import json, sys
from pathlib import Path
import bpy

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
rig_sets = cfg.get("rigSets") or {}
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"])

armatures = [o for o in scene.objects if o.type == "ARMATURE"]
meshes = [o for o in list(scene.objects) if o.type == "MESH"]
skinned_meshes = [o for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)]

# Never delete meshes by name tokens; only remove meshes explicitly listed by exact object name.
explicit_remove = set(cfg.get("removeMeshNames") or [])
removed_helpers = []
if explicit_remove:
    for o in meshes:
        if o not in skinned_meshes and o.parent is None and o.name in explicit_remove:
            removed_helpers.append(o.name)
            bpy.data.objects.remove(o, do_unlink=True)

deps = bpy.context.evaluated_depsgraph_get()
body = [o for o in scene.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
zs = []
for obj in body:
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    mw = ev.matrix_world
    for v in me.vertices:
        zs.append((mw @ v.co).z)
    ev.to_mesh_clear()
min_z = min(zs) if zs else 0.0
char_h = max(0.05, (max(zs) - min_z) if zs else 1.8)

# Clean cross-region arm/hand weight bleed using rig-map bone sets
cleaned_verts = 0
arm_bone_set = set(rig_sets.get("armBones") or [])
lower_bone_set = set(rig_sets.get("lowerBones") or [])
fallback_lower_name = rig_sets.get("fallbackLowerBone")
hips_z_limit = None
hips_name = rig_sets.get("hipsBone")
if armatures and hips_name:
    hb = armatures[0].data.bones.get(hips_name)
    if hb is not None:
        hips_z_limit = float((armatures[0].matrix_world @ hb.head_local).z)

if cfg.get("cleanSkinWeights", True) and arm_bone_set and lower_bone_set:
    for obj in body:
        if not obj.vertex_groups:
            continue
        arm_vgs = [vg for vg in obj.vertex_groups if vg.name in arm_bone_set]
        if not arm_vgs:
            continue
        arm_idx = {vg.index for vg in arm_vgs}
        lower_idx = {vg.index for vg in obj.vertex_groups if vg.name in lower_bone_set}
        if not lower_idx:
            continue
        fallback_vg = obj.vertex_groups.get(fallback_lower_name) if fallback_lower_name else None
        mw = obj.matrix_world
        for v in obj.data.vertices:
            wp = mw @ v.co
            if hips_z_limit is not None and wp.z > hips_z_limit:
                continue
            vgs = list(v.groups)
            if not any(g.group in arm_idx and g.weight > 1e-4 for g in vgs):
                continue
            has_lower = any(g.group in lower_idx and g.weight > 0.05 for g in vgs)
            if has_lower:
                rem = sum(g.weight for g in vgs if g.group not in arm_idx)
                for vg in arm_vgs:
                    vg.remove([v.index])
                if rem > 1e-5:
                    for g in v.groups:
                        g.weight /= rem
                elif fallback_vg is not None:
                    fallback_vg.add([v.index], 1.0, "REPLACE")
                cleaned_verts += 1

bpy.ops.export_scene.gltf(
    filepath=cfg["outPath"],
    export_format="GLB",
    export_materials="EXPORT",
    export_skins=True,
    export_animations=True,
    export_force_sampling=True,
)
print(json.dumps({
    "ok": True,
    "removedHelpers": removed_helpers,
    "cleanedVertices": cleaned_verts,
    "charHeight": round(char_h, 3),
}, ensure_ascii=False), flush=True)
"""


def _augment_with_kinematics(
    report: dict[str, Any],
    glb_path: Path,
    *,
    fps: int = 30,
    store: Store | None = None,
    asset_id: str | None = None,
    skeleton_standard: str | None = None,
) -> dict[str, Any]:
    """Supplement Blender diagnostics with pure-Python kinematic physics metrics."""
    from . import motion_quality

    kin = motion_quality.evaluate_glb_kinematics(
        glb_path,
        fps=float(fps),
        store=store,
        asset_id=asset_id,
        skeleton_standard=skeleton_standard,
    )
    report["kinematics"] = kin
    if int(kin.get("frameCount") or 0) < 2:
        return report

    issues = list(report.get("issues") or [])
    score = int(report.get("healthScore", 100))

    max_skate = float(kin.get("maxFootSkatingMps") or 0.0)
    total_slip = float(kin.get("totalFootSlipMeters") or 0.0)
    skate_frames = list(kin.get("skatingFrames") or [])
    if max_skate > 0.35 and total_slip > 0.08 and skate_frames:
        score -= min(14, 4 + len(skate_frames))
        issues.append({
            "severity": "warning",
            "code": "FOOT_SKATING",
            "message": f"检测到足部滑步（峰值 {max_skate:.2f} m/s，累计滑移 {total_slip:.2f} m，如 F{skate_frames[0]}）",
            "frames": skate_frames[:8],
            "autoFixable": True,
        })

    max_pen = float(kin.get("maxGroundPenetrationMeters") or 0.0)
    pen_frames = list(kin.get("penetrationFrames") or [])
    if max_pen > 0.035 and pen_frames:
        score -= min(14, 4 + len(pen_frames))
        issues.append({
            "severity": "warning",
            "code": "GROUND_PENETRATION",
            "message": f"检测到脚底穿地（最大深度 {max_pen * 100:.1f} cm，共 {len(pen_frames)} 帧，如 F{pen_frames[0]}）",
            "frames": pen_frames[:8],
            "autoFixable": True,
        })

    max_ang = float(kin.get("maxAngularVelocityDegPerSec") or 0.0)
    spike_frames = list(kin.get("angularSpikeFrames") or [])
    if max_ang > 900.0 and len(spike_frames) >= 2:
        score -= min(12, 4 + len(spike_frames))
        worst = kin.get("worstJoint") or "unknown"
        issues.append({
            "severity": "warning",
            "code": "ANGULAR_VELOCITY_SPIKE",
            "message": f"检测到关节角速度突跳（{worst} 峰值 {max_ang:.0f}°/s，如 F{spike_frames[0]}）",
            "frames": spike_frames[:8],
            "autoFixable": True,
        })

    report["issues"] = issues
    report["skatingFrames"] = skate_frames[:8]
    report["penetrationFrames"] = pen_frames[:8]
    report["angularSpikeFrames"] = spike_frames[:8]
    if issues != (report.get("issues") or []) or score != int(report.get("healthScore", 100)):
        report["healthScore"] = max(0, min(100, score))
        report["pass"] = report["healthScore"] >= 80 and not any(i.get("severity") == "error" for i in issues)
    return report


def diagnose_asset(
    store: Store,
    asset_id: str,
    fps: int = 30,
    *,
    mannequin: str | None = None,
) -> dict[str, Any]:
    """Run automated rig, skinning-bleed, grounding, kinematics, and weapon-clipping health check."""
    blender = motion_tools._find_blender_exe(store)
    with tempfile.TemporaryDirectory(prefix="assetstudio_lint_") as tmp:
        tmp_dir = Path(tmp)
        glb_path, eff_asset_id, eff_standard = motion_tools.resolve_audit_glb_with_rig(
            store, asset_id, tmp_dir, mannequin=mannequin
        )
        rig_sets = _resolve_rig_sets(store, eff_asset_id, glb_path, skeleton_standard=eff_standard)
        script_path = tmp_dir / "diagnose.py"
        cfg_path = tmp_dir / "cfg.json"
        script_path.write_text(_BLENDER_DIAGNOSE_SCRIPT, encoding="utf-8")
        cfg_path.write_text(
            json.dumps({"glbPath": str(glb_path), "fps": int(fps), "rigSets": rig_sets}, ensure_ascii=False),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [blender, "--factory-startup", "--background", "--python", str(script_path), "--", str(cfg_path)],
            capture_output=True, text=True, timeout=90,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"骨架体检失败: {(proc.stderr or proc.stdout)[-800:]}")
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                data = json.loads(line)
                data["assetId"] = asset_id
                if rig_sets.get("hasSkeleton"):
                    return _augment_with_kinematics(
                        data,
                        glb_path,
                        fps=fps,
                        store=store,
                        asset_id=eff_asset_id,
                        skeleton_standard=eff_standard,
                    )
                return data
        raise RuntimeError("骨架体检未返回有效报告")


def repair_asset(
    store: Store,
    asset_id: str,
    *,
    remove_mesh_names: list[str] | None = None,
    clean_skin_weights: bool = True,
    name: str | None = None,
) -> dict[str, Any]:
    """Repair explicit cross-region skinning weight bleeds (and optionally explicitly named unskinned meshes)."""
    blender = motion_tools._find_blender_exe(store)
    src_meta = store.asset(asset_id)
    with store.open_asset_path(asset_id) as glb_path, tempfile.TemporaryDirectory(prefix="assetstudio_repair_") as tmp:
        rig_sets = _resolve_rig_sets(store, asset_id, glb_path)
        tmp_dir = Path(tmp)
        script_path = tmp_dir / "repair.py"
        cfg_path = tmp_dir / "cfg.json"
        out_path = tmp_dir / "repaired.glb"
        script_path.write_text(_BLENDER_REPAIR_SCRIPT, encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "glbPath": str(glb_path),
                    "outPath": str(out_path),
                    "removeMeshNames": list(remove_mesh_names or []),
                    "cleanSkinWeights": bool(clean_skin_weights),
                    "rigSets": rig_sets,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [blender, "--factory-startup", "--background", "--python", str(script_path), "--", str(cfg_path)],
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f"蒙皮清洗修复失败: {(proc.stderr or proc.stdout)[-800:]}")
        stats = {}
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                stats = json.loads(line)
                break
        stem = Path(src_meta["name"]).stem
        out_name = name or f"{stem}_repaired.glb"
        archived = store.import_path(
            out_path,
            source=src_meta.get("source") or "motion",
            parent_id=asset_id,
            operation={"kind": "rig_repair", "cleanedVertices": stats.get("cleanedVertices", 0)},
            name=out_name,
            category=src_meta.get("category") or None,
            tags=list(set((src_meta.get("tags") or []) + ["已清洗蒙皮"])),
            skeleton_standard=src_meta.get("skeletonStandard"),
        )
        motion_doc.copy_rig_profile(store, asset_id, archived["id"])
        return {"ok": True, "asset": archived, **stats}
