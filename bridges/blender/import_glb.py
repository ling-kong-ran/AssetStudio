"""Blender worker, invoked with --background --factory-startup --disable-autoexec.

    source output report asset_id [--verify-fbx] [--materials-apart]

--verify-fbx       an FBX in the axes of Unreal, which is opened again to see that nothing of it is lost
--materials-apart  the project shows the FBX with materials that are files of their own (core_daemon/materials_apart.py): no pictures go into
                   it, the colours of its points are light as in the GLB, and the report says which material of the GLB each one is"""
import json
import math
from pathlib import Path
import struct
import sys

import bpy


args = sys.argv[sys.argv.index("--") + 1:]
source, output, report, asset_id = args[:4]
verify_fbx, materials_apart = "--verify-fbx" in args[4:], "--materials-apart" in args[4:]
MARK = "assetstudio_material"  # as in core_daemon/materials_apart.py
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30
with open(source, "rb") as glb:
    glb.seek(12)
    size, _ = struct.unpack("<I4s", glb.read(8))
    manifest = json.loads(glb.read(size))
import_options = {}
if Path(output).suffix == ".fbx" and "disable_bone_shape" in bpy.ops.import_scene.gltf.get_rna_type().properties:
    import_options["disable_bone_shape"] = True
result = bpy.ops.import_scene.gltf(filepath=source, **import_options)
if "FINISHED" not in result or not bpy.context.scene.objects:
    raise RuntimeError("GLB did not produce scene objects")
if materials_apart:
    # Where surfaces with and without coloured points share a material, the importer has made two of it.
    first = {}
    for material in bpy.data.materials:
        if MARK in material:
            first.setdefault(material[MARK], material)
    for material in list(bpy.data.materials):
        if MARK in material and first[material[MARK]] != material:
            material.user_remap(first[material[MARK]])
            bpy.data.materials.remove(material)
objects = list(bpy.context.scene.objects)
for number, obj in enumerate(objects):
    obj["assetstudio_source"] = asset_id
    obj["assetstudio_part"] = number
counts = {
    "objects": len(objects),
    "meshes": sum(obj.type == "MESH" for obj in objects),
    "materials": len(bpy.data.materials),
    "actions": len(bpy.data.actions),
    "armatures": sum(obj.type == "ARMATURE" for obj in objects),
    "editorVersion": bpy.app.version_string,
}
if Path(output).suffix == ".blend":
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=output)
    bpy.ops.wm.open_mainfile(filepath=output, load_ui=False, use_scripts=False)
    if len(bpy.context.scene.objects) != counts["objects"]:
        raise RuntimeError("Reopened blend contains a different object count")
else:
    export_options = {}
    split_actions = True
    if verify_fbx:
        export_options.update(axis_forward="-Z", axis_up="Y", apply_unit_scale=True,
                              apply_scale_options="FBX_SCALE_NONE", bake_anim=bool(counts["actions"]))
        if len(manifest.get("animations", [])) == 1 and counts["actions"]:
            # All animated objects contribute to a single take, including rigid multipart characters.
            split_actions = False
            bpy.context.scene.frame_start = math.floor(min(a.frame_range[0] for a in bpy.data.actions))
            bpy.context.scene.frame_end = math.ceil(max(a.frame_range[1] for a in bpy.data.actions))
    if materials_apart:
        counts["materialNames"] = {material.name: material[MARK] for material in bpy.data.materials if material.users}
        # The materials beside it have pictures of bumps: without tangents those are lit from the wrong side.
        export_options.update(colors_type="LINEAR", use_tspace=True)
    result = bpy.ops.export_scene.fbx(
        filepath=output, path_mode="COPY", embed_textures=True, add_leaf_bones=False,
        bake_anim_use_all_actions=split_actions, bake_anim_use_nla_strips=split_actions,
        **export_options,
    )
    if "FINISHED" not in result:
        raise RuntimeError("FBX conversion failed")
    if verify_fbx:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        reopened = bpy.ops.import_scene.fbx(filepath=output, use_anim=True)
        scene_objects = bpy.context.scene.objects
        counts["fbx"] = {
            "meshes": sum(obj.type == "MESH" for obj in scene_objects),
            "armatures": sum(obj.type == "ARMATURE" for obj in scene_objects),
            "actions": len(bpy.data.actions),
        }
        if ("FINISHED" not in reopened or counts["fbx"]["meshes"] != counts["meshes"]
                or counts["fbx"]["armatures"] < counts["armatures"]
                or (counts["actions"] and not counts["fbx"]["actions"])):
            raise RuntimeError(f"Reopened FBX does not preserve the GLB mesh, rig or animation: {counts}")
if Path(output).stat().st_size < 32:
    raise RuntimeError("Native output is incomplete")
Path(report).write_text(json.dumps(counts), encoding="utf-8")
