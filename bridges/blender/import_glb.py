"""Blender worker, invoked with --background --factory-startup --disable-autoexec."""
import json
import math
from pathlib import Path
import struct
import sys

import bpy


def select_vfx_bind_frame(scene, objects, armatures):
    """Choose the FBX reference pose without shifting the animation timeline."""
    if not armatures:
        # UE builds the skeleton for a rigid-only take from F000. The mesh
        # needs the same basis or a growing ring will start at the wrong radius.
        scene.frame_set(0)
        return 0
    meshes = [obj for obj in objects if obj.type == "MESH"]
    # Several effects are almost zero-sized at F000. In a collapsed reference
    # pose UE can weld away whole rings even when the animation data is intact.
    best, score = 32, -1
    for frame in (32, 122, 18, 108, 50, 140, 69, 159, 85, 175, 179):
        scene.frame_set(frame)
        visible = sum(min(map(abs, obj.matrix_world.to_scale())) > 0.005 for obj in meshes)
        if visible > score:
            best, score = frame, visible
        if score == len(meshes):
            break
    scene.frame_set(best)
    return best


def prepare_vfx_materials(manifest):
    """FBX only follows direct texture links. Flatten glTF tint/opacity into the embedded image."""
    import numpy as np

    for spec in manifest.get("materials", []):
        pbr = spec.get("pbrMetallicRoughness", {})
        if "baseColorTexture" not in pbr:
            continue
        mat = bpy.data.materials.get(spec.get("name", ""))
        if not mat or not mat.node_tree:
            continue
        tree = mat.node_tree
        shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        images = {n.image for n in tree.nodes if n.type == "TEX_IMAGE" and n.image}
        if len(images) != 1:
            continue
        if not shader and "KHR_materials_unlit" in spec.get("extensions", {}):
            output_node = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if output_node:
                shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
                tree.links.new(shader.outputs[0], output_node.inputs["Surface"])
                if "Emission Strength" in shader.inputs:
                    shader.inputs["Emission Strength"].default_value = 1
        if not shader:
            continue
        original = images.pop()
        # Blender exposes straight-alpha PNG pixels in linear light. A source can
        # be shared by multiple layers with different opacity and colour.
        rgba = np.empty(len(original.pixels), dtype=np.float32)
        original.pixels.foreach_get(rgba)
        rgba.reshape(-1, 4)[:] *= pbr.get("baseColorFactor", [1, 1, 1, 1])
        image = bpy.data.images.new("VFX_" + mat.name, *original.size, alpha=True)
        image.pixels.foreach_set(rgba)
        image.filepath_raw = "//" + bpy.path.clean_name(image.name) + ".png"
        image.file_format = "PNG"
        image.pack()
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
        if spec.get("alphaMode") == "BLEND":
            tree.links.new(tex.outputs["Alpha"], shader.inputs["Alpha"])
        emission = shader.inputs.get("Emission Color") or shader.inputs.get("Emission")
        if emission and spec.get("emissiveTexture") == pbr["baseColorTexture"]:
            tree.links.new(tex.outputs["Color"], emission)


args = sys.argv[sys.argv.index("--") + 1:]
source, output, report, asset_id = args[:4]
verify_fbx = args[4:] == ["--verify-fbx"]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30
with open(source, "rb") as glb:
    glb.seek(12)
    size, _ = struct.unpack("<I4s", glb.read(8))
    manifest = json.loads(glb.read(size))
is_vfx = any(key in scene.get("extras", {}) for scene in manifest.get("scenes", [])
             for key in ("assetStudioVfx", "lingjiangVfx"))
import_options = {}
if Path(output).suffix == ".fbx" and "disable_bone_shape" in bpy.ops.import_scene.gltf.get_rna_type().properties:
    import_options["disable_bone_shape"] = True
result = bpy.ops.import_scene.gltf(filepath=source, **import_options)
if "FINISHED" not in result or not bpy.context.scene.objects:
    raise RuntimeError("GLB did not produce scene objects")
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
    split_actions = not is_vfx
    if verify_fbx:
        export_options.update(axis_forward="-Z", axis_up="Y", apply_unit_scale=True,
                              apply_scale_options="FBX_SCALE_NONE", bake_anim=bool(counts["actions"]))
        if len(manifest.get("animations", [])) == 1 and counts["actions"]:
            # All animated objects contribute to a single take, including rigid multipart characters.
            split_actions = False
            bpy.context.scene.frame_start = math.floor(min(a.frame_range[0] for a in bpy.data.actions))
            bpy.context.scene.frame_end = math.ceil(max(a.frame_range[1] for a in bpy.data.actions))
    if is_vfx:
        prepare_vfx_materials(manifest)
        export_options["mesh_smooth_type"] = "FACE"
        counts["isVfx"] = True
        bpy.context.scene.frame_start = 0
        bpy.context.scene.frame_end = 179
        if verify_fbx:
            counts["bindFrame"] = select_vfx_bind_frame(bpy.context.scene, objects, counts["armatures"])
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
