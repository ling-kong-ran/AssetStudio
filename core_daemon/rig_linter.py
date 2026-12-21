"""Automated Rig, Skinning & Motion Health Linter + One-Click Auto-Repair.

Detects and auto-fixes the #1 failure modes of AI-generated 3D characters (Tripo / Meshy / Blender):
  1. Cross-region skinning weight bleed (e.g. LeftHandPinky3 / RightHand bleeding onto lower robes/hips)
  2. Stray unskinned helper meshes (e.g. Blender glTF importer 2m Icosphere bone shape polluting scale)
  3. Ground-contact errors (floating or sinking boots across animation frames)
  4. Weapon-to-torso / weapon-to-forearm clipping collisions across frames
  5. Skeleton convention detection (Mixamo 66, Humanoid, VRM, Custom) & A-pose vs T-pose classification
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import motion_tools
from .store import Store


_BLENDER_DIAGNOSE_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"])

armatures = [o for o in scene.objects if o.type == "ARMATURE"]
meshes = [o for o in scene.objects if o.type == "MESH"]
skinned_meshes = [o for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)]
unskinned_meshes = [o for o in meshes if o not in skinned_meshes]
helper_meshes = [
    o.name for o in unskinned_meshes
    if o.parent is None
    and ("bone" in o.name.lower() or "shape" in o.name.lower())
    and o.name != "Icosphere"
]
attached_weapons = [o for o in unskinned_meshes if o.parent is not None and o.parent_type == "BONE"]

issues = []
score = 100

if helper_meshes:
    score -= 10
    issues.append({
        "severity": "warning",
        "code": "STRAY_HELPER_MESH",
        "message": f"检测到未蒙皮的辅助节点 ({', '.join(helper_meshes)})，可能导致角色包络高度与缩放计算异常",
        "autoFixable": True,
    })

bone_names = [b.name for b in armatures[0].data.bones] if armatures else []
bone_lows = [b.lower().replace(":", "").replace("_", "") for b in bone_names]
mixamo_hits = sum(1 for b in bone_names if "mixamorig" in b.lower())
has_humanoid_arms = any("upperarm" in b or "rightarm" in b or "leftarm" in b for b in bone_lows)
has_humanoid_legs = any("upleg" in b or "thigh" in b or "upperleg" in b for b in bone_lows)
is_humanoid_rig = bool(armatures and (mixamo_hits >= 15 or (has_humanoid_arms and has_humanoid_legs)))
if not armatures:
    skeleton_kind = "none"
    score -= 35
    issues.append({
        "severity": "error",
        "code": "NO_ARMATURE",
        "message": "模型缺少骨骼（Armature），无法驱动角色动画",
        "autoFixable": False,
    })
elif mixamo_hits >= 15:
    skeleton_kind = f"Mixamo ({len(bone_names)} 骨)"
elif is_humanoid_rig:
    skeleton_kind = f"Humanoid ({len(bone_names)} 骨)"
else:
    skeleton_kind = f"Custom ({len(bone_names)} 骨)"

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

# 1) Detect A-Pose vs T-Pose on rest skeleton (humanoid rigs only)
rest_pose_type = "unknown"
if armatures and is_humanoid_rig:
    arm = armatures[0]
    ua = next((b for b in arm.data.bones if "rightarm" in b.name.lower().replace(":", "").replace("_", "") and "fore" not in b.name.lower()), None)
    if ua is None:
        ua = next((b for b in arm.data.bones if "rightupperarm" in b.name.lower().replace(":", "").replace("_", "")), None)
    if ua is not None:
        vec = (ua.tail_local - ua.head_local).normalized()
        slope = abs(vec.z) / max(1e-4, math.hypot(vec.x, vec.y))
        rest_pose_type = "A-Pose" if slope > 0.32 else "T-Pose"

# 2) Detect cross-region skinning weight bleed (humanoid rigs only)
bleed_verts = 0
bleed_bones = set()
hand_tokens = ("hand", "forearm", "lowerarm", "thumb", "index", "middle", "ring", "pinky", "wrist")
lower_tokens = ("hips", "upleg", "thigh", "leg", "calf", "shin", "foot", "pelvis", "skirt", "coat")
for obj in (skinned_meshes if is_humanoid_rig else []):
    if not obj.vertex_groups:
        continue
    arm_vg_idx = {vg.index: vg.name for vg in obj.vertex_groups if any(t in vg.name.lower() for t in hand_tokens)}
    lower_vg_idx = {vg.index for vg in obj.vertex_groups if any(t in vg.name.lower() for t in lower_tokens)}
    if not arm_vg_idx:
        continue
    mw = obj.matrix_world
    for v in obj.data.vertices:
        wp = mw @ v.co
        rel_h = (wp.z - min_z) / max(char_h, 1e-4)
        if rel_h >= 0.56:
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
        "message": f"检测到 {bleed_verts} 个下摆/腿部顶点被手部骨骼误绑（{', '.join(sorted(bleed_bones)[:4])}），抬手时会撕扯衣袍",
        "autoFixable": True,
    })

# 3) Per-frame animation audit: foot grounding stability + weapon-torso clipping
max_foot_drift = 0.0
foot_drift_frames = []
weapon_clip_frames = []
sample_frames = []
if armatures and end_f > start_f:
    arm = armatures[0]
    foot_bones = [
        pb for pb in arm.pose.bones
        if any(tok in pb.name.lower() for tok in ("foot", "toebase", "ankle"))
        and "end" not in pb.name.lower()
    ]
    # Every integer frame: a contact that lasts one frame lies between any coarser samples.
    sample_frames = list(range(start_f, end_f + 1))
    base_min_foot_z = None
    spine_bones = [pb for pb in arm.pose.bones if any(tok in pb.name.lower() for tok in ("spine", "chest"))]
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
                # Sample bounding box spine points along longest local axis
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
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"])

removed_helpers = []
meshes = [o for o in list(scene.objects) if o.type == "MESH"]
skinned_meshes = [o for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)]

# 1) Remove stray unskinned helper meshes (glTF importer Icosphere / custom bone shapes)
if cfg.get("stripHelpers", True):
    for o in meshes:
        if o not in skinned_meshes and o.parent is None:
            low = o.name.lower()
            if "icosphere" in low or "bone" in low or "shape" in low:
                removed_helpers.append(o.name)
                bpy.data.objects.remove(o, do_unlink=True)

# Measure exact skinned body bounds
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

# 2) Clean cross-region hand/finger weight bleed on lower robe/skirt/legs
cleaned_verts = 0
if cfg.get("cleanSkinWeights", True):
    hand_tokens = ("hand", "forearm", "lowerarm", "thumb", "index", "middle", "ring", "pinky", "wrist")
    lower_tokens = ("hips", "upleg", "thigh", "leg", "calf", "shin", "foot", "pelvis", "skirt", "coat")
    for obj in body:
        if not obj.vertex_groups:
            continue
        arm_vgs = [vg for vg in obj.vertex_groups if any(t in vg.name.lower() for t in hand_tokens)]
        if not arm_vgs:
            continue
        arm_idx = {vg.index for vg in arm_vgs}
        lower_idx = {vg.index for vg in obj.vertex_groups if any(t in vg.name.lower() for t in lower_tokens)}
        fallback_vg = next((vg for vg in obj.vertex_groups if "hips" in vg.name.lower() or "upleg" in vg.name.lower()), None)
        mw = obj.matrix_world
        for v in obj.data.vertices:
            wp = mw @ v.co
            rel_h = (wp.z - min_z) / max(char_h, 1e-4)
            if rel_h >= 0.56:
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


def _augment_with_kinematics(report: dict[str, Any], glb_path: Path, *, fps: int = 30) -> dict[str, Any]:
    """Supplement Blender diagnostics with pure-Python kinematic physics metrics."""
    from . import motion_quality

    try:
        kin = motion_quality.evaluate_glb_kinematics(glb_path, fps=float(fps))
    except Exception:
        return report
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


def diagnose_asset(store: Store, asset_id: str, fps: int = 30) -> dict[str, Any]:
    """Run automated 3-second rig, skinning-bleed, grounding, kinematics, and weapon-clipping health check."""
    blender = motion_tools._find_blender_exe(store)
    with tempfile.TemporaryDirectory(prefix="assetstudio_lint_") as tmp:
        tmp_dir = Path(tmp)
        glb_path = motion_tools.resolve_audit_glb(store, asset_id, tmp_dir)
        script_path = tmp_dir / "diagnose.py"
        cfg_path = tmp_dir / "cfg.json"
        script_path.write_text(_BLENDER_DIAGNOSE_SCRIPT, encoding="utf-8")
        cfg_path.write_text(json.dumps({"glbPath": str(glb_path), "fps": int(fps)}), encoding="utf-8")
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
                return _augment_with_kinematics(data, glb_path, fps=fps)
        raise RuntimeError("骨架体检未返回有效报告")


def repair_asset(
    store: Store,
    asset_id: str,
    *,
    strip_helpers: bool = True,
    clean_skin_weights: bool = True,
    name: str | None = None,
) -> dict[str, Any]:
    """Auto-repair stray helper meshes & cross-region skinning weight bleeds, archiving a clean revision."""
    blender = motion_tools._find_blender_exe()
    src_meta = store.asset(asset_id)
    with store.open_asset_path(asset_id) as glb_path, tempfile.TemporaryDirectory(prefix="assetstudio_repair_") as tmp:
        tmp_dir = Path(tmp)
        script_path = tmp_dir / "repair.py"
        cfg_path = tmp_dir / "cfg.json"
        out_path = tmp_dir / "repaired.glb"
        script_path.write_text(_BLENDER_REPAIR_SCRIPT, encoding="utf-8")
        cfg_path.write_text(json.dumps({
            "glbPath": str(glb_path),
            "outPath": str(out_path),
            "stripHelpers": bool(strip_helpers),
            "cleanSkinWeights": bool(clean_skin_weights),
        }), encoding="utf-8")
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
        )
        return {"ok": True, "asset": archived, **stats}
