"""Headless Blender bridge: convert prepared GLB motion/character to commercial FBX.

Supports:
  - Bone renaming to UE5 Manny / Unity Humanoid / Mixamo / Source standards
  - Full character (MESH + ARMATURE) or Animation-Only (ARMATURE) export
  - Automatic Armature baking for skinless node-hierarchy motion clips
  - Multi-clip Action / NLA export at 30 or 60 FPS
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

import bpy
from mathutils import Vector


def emit(payload: dict) -> None:
    print("ASTUDIO_RESULT " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)


def _rename_armature_bones(arm_obj, rename_map: dict[str, str]) -> int:
    if not rename_map:
        return 0
    bones = arm_obj.data.bones
    existing_names = {b.name for b in bones}
    pairs: list[tuple[str, str]] = []
    for old_name, new_name in rename_map.items():
        if old_name in existing_names and new_name and old_name != new_name:
            pairs.append((old_name, new_name))
    if not pairs:
        return 0

    # Two-pass rename to avoid name collisions when swapping/normalizing names.
    temp_pairs: list[tuple[str, str]] = []
    for idx, (old_name, new_name) in enumerate(pairs):
        b = bones.get(old_name)
        if b is not None:
            tmp = f"__as_tmp_{idx}_{new_name}"
            b.name = tmp
            temp_pairs.append((tmp, new_name))

    renamed = 0
    for tmp, new_name in temp_pairs:
        b = bones.get(tmp)
        if b is not None:
            b.name = new_name
            renamed += 1
    return renamed


def _detect_frame_range() -> tuple[int, int]:
    starts: list[float] = []
    ends: list[float] = []
    for act in bpy.data.actions:
        fr = getattr(act, "frame_range", None)
        if fr is not None and len(fr) >= 2:
            starts.append(float(fr[0]))
            ends.append(float(fr[1]))
    if starts and ends:
        f0 = int(round(min(starts)))
        f1 = int(round(max(ends)))
        return f0, max(f0 + 1, f1)
    sc = bpy.context.scene
    return int(sc.frame_start), max(int(sc.frame_start) + 1, int(sc.frame_end))


def _convert_node_hierarchy_to_armature(rename_map: dict[str, str], fps: int):
    """Build a genuine skeletal Armature from a skinless node-hierarchy motion GLB and bake animation."""
    scene = bpy.context.scene
    roots = [
        o for o in scene.objects
        if o.parent is None and (o.children or o.animation_data is not None)
    ]
    if not roots:
        return None, 0

    # Collect hierarchy in DFS order
    hier_objs = []

    def _walk(obj):
        hier_objs.append(obj)
        for ch in obj.children:
            _walk(ch)

    for r in roots:
        _walk(r)

    if not hier_objs:
        return None, 0

    f_start, f_end = _detect_frame_range()
    scene.frame_start = f_start
    scene.frame_end = f_end
    scene.render.fps = fps

    # Capture rest-like positions at frame_start (clearing action temporarily would snap to rest offset)
    saved_actions = {}
    for o in hier_objs:
        if o.animation_data and o.animation_data.action:
            saved_actions[o] = o.animation_data.action
            o.animation_data.action = None
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    rest_pos = {o: o.matrix_world.translation.copy() for o in hier_objs}

    # Restore animations for visual baking
    for o, act in saved_actions.items():
        if o.animation_data:
            o.animation_data.action = act
    bpy.context.view_layer.update()

    arm_data = bpy.data.armatures.new("Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    scene.collection.objects.link(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    obj_to_bone_name: dict[object, str] = {}
    used_names: set[str] = set()
    renamed_count = 0
    for o in hier_objs:
        base_name = rename_map.get(o.name, o.name)
        if base_name != o.name:
            renamed_count += 1
        bname = base_name
        suffix = 1
        while bname in used_names:
            bname = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(bname)
        obj_to_bone_name[o] = bname

        eb = arm_data.edit_bones.new(bname)
        head = rest_pos[o]
        child_positions = [rest_pos[c] for c in o.children if c in rest_pos]
        if child_positions:
            avg_child = sum(child_positions, Vector((0.0, 0.0, 0.0))) / float(len(child_positions))
            delta = avg_child - head
            if delta.length >= 0.02:
                tail = avg_child
            else:
                tail = head + Vector((0.0, 0.0, 0.12))
        else:
            tail = head + Vector((0.0, 0.0, 0.12))
        eb.head = head
        eb.tail = tail
        eb.use_connect = False

    for o in hier_objs:
        if o.parent in obj_to_bone_name:
            eb = arm_data.edit_bones.get(obj_to_bone_name[o])
            pb = arm_data.edit_bones.get(obj_to_bone_name[o.parent])
            if eb is not None and pb is not None:
                eb.parent = pb

    bpy.ops.object.mode_set(mode="POSE")
    for o in hier_objs:
        pbone = arm_obj.pose.bones.get(obj_to_bone_name[o])
        if pbone is None:
            continue
        con = pbone.constraints.new("COPY_TRANSFORMS")
        con.target = o
    bpy.ops.pose.select_all(action="SELECT")

    bpy.ops.nla.bake(
        frame_start=f_start,
        frame_end=f_end,
        only_selected=False,
        visual_keying=True,
        clear_constraints=True,
        use_current_action=False,
        bake_types={"POSE"},
    )
    bpy.ops.object.mode_set(mode="OBJECT")

    # Remove proxy node meshes so FBX contains a clean skeletal Armature
    for o in hier_objs:
        bpy.data.objects.remove(o, do_unlink=True)

    return arm_obj, renamed_count


def main() -> None:
    if "--" not in sys.argv:
        raise RuntimeError("Missing -- config path argument")
    cfg_path = Path(sys.argv[sys.argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    input_glb = str(cfg["inputGlb"])
    output_fbx = str(cfg["outputFbx"])
    fps = max(1, min(240, int(cfg.get("fps", 30))))
    only_animation = bool(cfg.get("onlyAnimation", False))
    rename_map = dict(cfg.get("boneRenameMap") or {})

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = 1.0

    bpy.ops.import_scene.gltf(filepath=input_glb)

    # Strip stray unskinned glTF helper bone-shape meshes
    for o in list(scene.objects):
        if o.type == "MESH" and o.parent is None and not any(m.type == "ARMATURE" for m in o.modifiers):
            if any(tok in o.name.lower() for tok in ("icosphere", "bone_shape")):
                bpy.data.objects.remove(o, do_unlink=True)

    armatures = [o for o in scene.objects if o.type == "ARMATURE"]
    renamed_count = 0
    if armatures:
        for arm in armatures:
            renamed_count += _rename_armature_bones(arm, rename_map)
        f_start, f_end = _detect_frame_range()
        scene.frame_start = f_start
        scene.frame_end = f_end
        obj_types = {"ARMATURE"} if only_animation else {"ARMATURE", "MESH"}
    else:
        arm_obj, renamed_count = _convert_node_hierarchy_to_armature(rename_map, fps)
        if arm_obj is not None:
            armatures = [arm_obj]
            obj_types = {"ARMATURE"}
        else:
            obj_types = {"ARMATURE", "MESH", "EMPTY"}

    out_path = Path(output_fbx)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.export_scene.fbx(
        filepath=str(out_path),
        use_selection=False,
        object_types=obj_types,
        use_mesh_modifiers=True,
        add_leaf_bones=False,
        primary_bone_axis="Y",
        secondary_bone_axis="X",
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=True,
        bake_anim_use_all_actions=True,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
        axis_forward="-Z",
        axis_up="Y",
        path_mode="COPY",
        embed_textures=not only_animation,
    )

    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError("FBX exporter did not produce a non-empty output file")

    emit(
        {
            "ok": True,
            "outputFbx": str(out_path),
            "sizeBytes": out_path.stat().st_size,
            "armatureCount": len(armatures),
            "renamedBones": renamed_count,
            "fps": fps,
            "onlyAnimation": only_animation,
        }
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        emit({"ok": False, "error": str(exc)})
        sys.exit(1)
