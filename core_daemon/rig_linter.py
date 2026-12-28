"""Automated Rig, Skinning & Motion Health Linter + Repair.

Uses explicit rig-map bone sets to check:
  1. Cross-region skinning weight bleed (arm/hand bones bleeding onto lower-body bones)
  2. Unskinned root meshes (reported for inspection, never deleted by name)
  3. Feet that slide or sink, and joints that flip from one frame to the next
  4. Weapon-to-torso clipping collisions across frames
  5. A-pose vs T-pose rest-arm slope from the mapped upper-arm bone
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from . import blender, motion_doc, motion_edit, motion_tools
from .i18n import tr
from .store import Problem, Store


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

_SPINE_AUDIT_SLOTS: tuple[str, ...] = ("spine", "chest", "upper_chest")


def _resolve_rig_sets(
    store: Store,
    asset_id: str | None,
    glb_path: Path,
    folder: Path,
    *,
    skeleton_standard: str | None = None,
) -> dict[str, Any]:
    """Identify mapped file nodes before Blender imports them, including repeated or absent names."""
    doc = motion_edit._load_glb(glb_path)
    skins = doc.gltf.get("skins") or []
    anims = doc.gltf.get("animations") or []
    if not skins and not anims:
        return {
            "glbPath": str(glb_path),
            "hasSkeleton": False,
            "isHumanoid": False,
            "skeletonKind": "none",
            "rigType": "none",
        }

    resolved = motion_edit.resolve_rig_map(
        doc.gltf,
        store=store,
        asset_id=asset_id,
        skeleton_standard=skeleton_standard,
        allow_empty=False,
    )
    slot_map = resolved.slot_map

    is_humanoid = resolved.rig_type == "humanoid" or (
        "left_upper_arm" in slot_map and "left_upper_leg" in slot_map
    )
    skeleton_kind = resolved.skeleton_standard or ("vrm" if resolved.vrm_detected else resolved.rig_type)
    return {
        **motion_tools.blender_joints(doc, glb_path, folder, slot_map),
        "hasSkeleton": True,
        "isHumanoid": is_humanoid,
        "skeletonKind": skeleton_kind,
        "rigType": resolved.rig_type,
        "armSlots": _ARM_BLEED_SLOTS,
        "lowerSlots": _LOWER_BLEED_SLOTS,
        "spineSlots": _SPINE_AUDIT_SLOTS,
    }


_BONE_GROUPS = motion_tools.BLENDER_RIG + r"""
def mapped(group):
    return {by_slot[slot] for slot in cfg.get(group, ()) if slot in by_slot}
arm_bone_set = mapped("armSlots")
lower_bone_set = mapped("lowerSlots")
spine_name_set = mapped("spineSlots")
hips_name = by_slot.get("hips")
hips_z_limit = None
if hips_name:
    hb = arm.data.bones[hips_name]
    hips_z_limit = float((arm.matrix_world @ hb.head_local).z)
"""


_BLENDER_DIAGNOSE_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"], disable_bone_shape=True)

""" + _BONE_GROUPS + r"""
meshes = [o for o in scene.objects if o.type == "MESH"]
skinned_meshes = [o for o in meshes if on_character(o)]
unskinned_meshes = [o for o in meshes if not any(m.type == "ARMATURE" for m in o.modifiers)]
# Report unskinned root meshes structurally when the asset has a skinned character; never filter by name.
helper_meshes = [
    o.name for o in unskinned_meshes
    if o.parent is None and skinned_meshes
]
# What hangs on the trunk itself lies against it.
trunk = {*spine_name_set, hips_name}
attached_weapons = [o for o in unskinned_meshes if arm and o.parent == arm and o.parent_type == "BONE" and o.parent_bone not in trunk]

issues = []

if helper_meshes:
    issues.append({
        "severity": "warning",
        "code": "STRAY_HELPER_MESH",
        "message": f"检测到未蒙皮的根级网格 ({', '.join(helper_meshes)})，请检查是否为多余辅助几何体",
        "autoFixable": False,
    })

bone_names = [b.name for b in arm.data.bones] if arm else []
is_humanoid_rig = bool(arm and cfg.get("isHumanoid"))
if not arm:
    skeleton_kind = "none"
    issues.append({
        "severity": "error",
        "code": "NO_ARMATURE",
        "message": "模型缺少骨骼（Armature），无法驱动角色动画",
        "autoFixable": False,
    })
else:
    skeleton_kind = f"{cfg.get('skeletonKind') or 'unknown'} ({len(bone_names)} 骨)"

# The body's height and where it stands, as it was modelled: a motion may begin lying down or in the air.
start_f, end_f = 0, 0
action = arm.animation_data.action if arm and arm.animation_data else None
if action:
    fr = action.frame_range
    start_f = int(round(fr[0]))
    end_f = max(start_f, int(round(fr[1])))
if arm:
    arm.data.pose_position = "REST"
scene.frame_set(start_f)
deps = bpy.context.evaluated_depsgraph_get()

body_targets = skinned_meshes if arm else meshes
if arm and not skinned_meshes:
    raise ValueError("The selected armature has no skinned mesh to measure")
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

if arm:
    arm.data.pose_position = "POSE"

min_z = min(zs) if zs else 0.0
max_z = max(zs) if zs else 1.8
char_h = max(0.05, max_z - min_z)

if abs(min_z) > 0.05 * char_h:
    issues.append({
        "severity": "warning",
        "code": "GROUND_OFFSET",
        "message": f"角色脚底未对齐地面（偏移 {min_z:+.3f}m），建议归零接地",
        "autoFixable": True,
    })

# 1) Detect A-Pose vs T-Pose from the rig map's right_upper_arm bone
rest_pose_type = "unknown"
right_ua_name = by_slot.get("right_upper_arm")
if arm and right_ua_name:
    ua = arm.data.bones.get(right_ua_name)
    if ua is not None:
        vec = (ua.tail_local - ua.head_local).normalized()
        slope = abs(vec.z) / max(1e-4, math.hypot(vec.x, vec.y))
        rest_pose_type = "A-Pose" if slope > 0.32 else "T-Pose"

# 2) Detect cross-region skinning weight bleed using rig-map bone sets
bleed_verts = 0
bleed_bones = set()
if arm and arm_bone_set and lower_bone_set:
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
    issues.append({
        "severity": "error" if bleed_verts > 50 else "warning",
        "code": "SKIRT_ARM_WEIGHT_BLEED",
        "message": f"检测到 {bleed_verts} 个下身顶点同时绑定了手部/前臂骨骼（{', '.join(sorted(bleed_bones)[:4])}）",
        "autoFixable": True,
    })

# 3) Every frame: does a held object go through the trunk
weapon_clip_frames = []
sample_frames = []
if arm and end_f > start_f:
    sample_frames = list(range(start_f, end_f + 1))
    spine_bones = [pb for pb in arm.pose.bones if pb.name in spine_name_set]
    for f in sample_frames:
        scene.frame_set(f)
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
    issues.append({
        "severity": "error",
        "code": "WEAPON_TORSO_CLIP",
        "frames": weapon_clip_frames[:32],
        "message": f"检测到武器杆身在 {len(weapon_clip_frames)} 帧接近/穿插躯干（如 F{weapon_clip_frames[0]}），建议调整握姿或 IK 目标",
        "autoFixable": bool(weapon_local_bounds),
    })

report = {
    "ok": True,
    "pass": not any(i["severity"] == "error" for i in issues),
    "skeletonKind": skeleton_kind,
    "rigType": cfg.get("rigType") or "unknown",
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
    "weaponClipFrames": weapon_clip_frames[:8],
    "issues": issues,
}
print("ASTUDIO_RESULT " + json.dumps(report, ensure_ascii=False), flush=True)
"""


_BLENDER_REPAIR_SCRIPT = r"""
import json, sys
from pathlib import Path
import bpy

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"], disable_bone_shape=True)

""" + _BONE_GROUPS + r"""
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
body = [o for o in scene.objects if o.type == "MESH" and on_character(o)]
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
fallback_lower_name = hips_name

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
    export_extras=True,
    export_skins=True,
    export_animations=True,
    export_force_sampling=True,
)
print("ASTUDIO_RESULT " + json.dumps({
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

    report["issues"] = [*(report.get("issues") or []), *motion_issues(kin)]
    report["pass"] = not any(i["severity"] == "error" for i in report["issues"])
    return report


def motion_issues(kin: dict[str, Any]) -> list[dict[str, Any]]:
    """What the measurements of motion_quality say is wrong with a motion."""
    issues = []

    def add(code: str, frames: list[int], message: str) -> None:
        issues.append({"severity": "error", "code": code, "message": message, "frames": frames, "autoFixable": True})

    if frames := kin["skatingFrames"]:
        add("FOOT_SKATING", frames, tr("踩在地上的脚在滑动（最快每秒 {speed} 米，共滑 {slip} 米，从第 {frame} 帧起）", speed=f"{kin['maxFootSkatingMps']:.3g}",
                                       slip=f"{kin['totalFootSlipMeters']:.3g}", frame=frames[0]))
    if kin["sinksIntoGround"]:
        frames = kin["penetrationFrames"]
        add("GROUND_PENETRATION", frames, tr("脚低于地面（最深 {n} 厘米，共 {count} 帧，从第 {frame} 帧起）", n=f"{kin['maxGroundPenetrationMeters'] * 100:.1f}",
                                             count=kin["penetrationFrameCount"], frame=frames[0]))
    if frames := kin["angularSpikeFrames"]:
        add("ANGULAR_VELOCITY_SPIKE", frames, tr("关节在一帧里突然转动（{joint} 最快每秒 {speed}°，第 {frame} 帧）", joint=kin["worstJoint"],
                                                 speed=f"{kin['maxAngularVelocityDegPerSec']:.0f}", frame=frames[0]))
    return issues


def diagnose_asset(
    store: Store,
    asset_id: str,
    fps: int = 30,
    *,
    mannequin: str | None = None,
) -> dict[str, Any]:
    """Run automated rig, skinning-bleed, grounding, kinematics, and weapon-clipping health check."""
    blender.executable(store)  # before the retargeting, which takes long and would be for nothing
    with tempfile.TemporaryDirectory(prefix="assetstudio_lint_", ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        glb_path, eff_asset_id, eff_standard = motion_tools.resolve_audit_glb_with_rig(
            store, asset_id, tmp_dir, mannequin=mannequin
        )
        rig_sets = _resolve_rig_sets(store, eff_asset_id, glb_path, tmp_dir, skeleton_standard=eff_standard)
        data = blender.result(blender.run_source(
            _BLENDER_DIAGNOSE_SCRIPT,
            {**rig_sets, "fps": int(fps)},
            cwd=tmp_dir,
            what=tr("骨架蒙皮体检"),
            reads=[glb_path],
            store=store,
        ))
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


def _repaired_slots(path: Path, settings: dict) -> dict[str, int]:
    """A Blender export can reorder joints. Read their file-specific correspondence before archiving."""
    tag = settings.get("boneTag")
    if not tag:
        return {}
    doc = motion_edit._load_glb(path)
    slots = {}
    for index, node in enumerate(doc.gltf["nodes"]):
        extras = node.get("extras")
        if isinstance(extras, dict) and tag in extras:
            slot = extras.pop(tag)
            if slot in slots:
                raise Problem(422, tr("Blender 导出后有多个节点对应 {slot}，无法恢复骨骼映射", slot=slot))
            slots[slot] = index
            if not extras:
                del node["extras"]
    missing = set(settings["boneSlots"]) - slots.keys()
    if missing:
        raise Problem(422, tr("Blender 导出后缺少下列关节的来源标记：{slots}", slots=", ".join(sorted(missing))))
    path.write_bytes(motion_edit._dump_glb(doc))
    return slots


def repair_asset(
    store: Store,
    asset_id: str,
    *,
    remove_mesh_names: list[str] | None = None,
    clean_skin_weights: bool = True,
    name: str | None = None,
) -> dict[str, Any]:
    """Repair explicit cross-region skinning weight bleeds (and optionally explicitly named unskinned meshes)."""
    src_meta = store.asset(asset_id)
    with (store.open_asset_path(asset_id) as glb_path,
          tempfile.TemporaryDirectory(prefix="assetstudio_repair_", ignore_cleanup_errors=True) as tmp):
        rig_sets = _resolve_rig_sets(store, asset_id, glb_path, Path(tmp))
        out_path = Path(tmp) / "repaired.glb"
        stats = blender.result(blender.run_source(
            _BLENDER_REPAIR_SCRIPT,
            {
                **rig_sets,
                "outPath": str(out_path),
                "removeMeshNames": list(remove_mesh_names or []),
                "cleanSkinWeights": bool(clean_skin_weights),
            },
            cwd=Path(tmp),
            what=tr("骨架蒙皮修复"),
            writes=[out_path],
            reads=[glb_path],
            store=store,
        ))
        slots = _repaired_slots(out_path, rig_sets)
        profile = motion_doc.load_rig_profile(store, asset_id)
        selected = {}
        if slots:
            # Names that remain unique keep their existing behaviour. Preserve explicit choices and
            # any mapping information (such as VRM) the exporter did not write into the new file.
            gltf = motion_edit._load_glb(out_path).gltf
            standard = (profile or {}).get("skeletonStandard") or src_meta.get("skeletonStandard")
            automatic = motion_edit.resolve_rig_map(gltf, skeleton_standard=standard, allow_empty=True, inspection_issues={})
            refs = motion_edit._RigNodes(gltf, motion_edit._collect_skin_joints(gltf), None)
            previous = (profile or {}).get("slotMap", {})
            for slot, index in slots.items():
                if slot not in previous and automatic.slot_map.get(slot) == index:
                    continue
                label = gltf["nodes"][index].get("name")
                if not isinstance(previous.get(slot), dict) and label and refs.named.get(label) == [index]:
                    selected[slot] = label
                else:
                    selected[slot] = index
        stem = Path(src_meta["name"]).stem
        out_name = name or f"{stem}_repaired.glb"
        archived = store.import_path(
            out_path,
            source=src_meta.get("source") or "motion",
            parent_id=asset_id,
            operation={"kind": "rig_repair", "cleanedVertices": stats["cleanedVertices"]},
            name=out_name,
            category=src_meta.get("category") or None,
            tags=list(set((src_meta.get("tags") or []) + ["已清洗蒙皮"])),
            skeleton_standard=src_meta.get("skeletonStandard"),
        )
        if slots and (profile or selected):
            profile = profile or {"version": 2}
            profile["slotMap"] = {slot: {"assetId": archived["id"], "node": value} if isinstance(value, int) else value
                                  for slot, value in selected.items()}
            motion_doc.save_bone_map(store, archived["id"], profile)
        else:
            motion_doc.copy_rig_profile(store, asset_id, archived["id"])
        return {"ok": True, "asset": archived, **stats}
