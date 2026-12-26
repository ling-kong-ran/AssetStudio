"""Runs in Unreal: says what the meshes of a folder wear, and then changes what probe.json asks for, as somebody at the editor would.

    probe.json  {"folder", "change": {an asset: {a property of a texture, a number of a material: its value, or a slot of a mesh: its new name}}}
                A mesh without such a slot gets one more, which shows what the slot named there does.
    said.json   {a mesh: {a slot: {"material", "base", "blend", "two_sided", "for_bones", "textures": {role: [name, width, srgb]}, "values"}}}"""
import json
import os
from pathlib import Path

import unreal

HERE = Path(os.environ["PROBE"])
MATERIALS, EDITOR = unreal.MaterialEditingLibrary, unreal.get_editor_subsystem(unreal.EditorAssetSubsystem)


def worn(material):
    base = material.get_base_material()
    said = {"material": material.get_path_name(), "base": base.get_path_name(), "blend": material.get_blend_mode().name, "for_bones": base.get_editor_property("used_with_skeletal_mesh"), "textures": {}, "values": {}}
    if not isinstance(material, unreal.MaterialInstanceConstant):
        return said
    parent = material.get_editor_property("parent")
    own = [one.get_editor_property("base_property_overrides") for one in (material, parent) if isinstance(one, unreal.MaterialInstanceConstant)]
    said["two_sided"] = next((one.get_editor_property("two_sided") for one in own if one.get_editor_property("override_two_sided")), base.get_editor_property("two_sided"))
    for name in MATERIALS.get_texture_parameter_names(material):
        texture = MATERIALS.get_material_instance_texture_parameter_value(material, name)
        if texture:
            said["textures"][str(name)] = [texture.get_name(), texture.blueprint_get_size_x(), texture.get_editor_property("srgb"), texture.get_editor_property("lod_bias")]
    for name in MATERIALS.get_scalar_parameter_names(material):
        said["values"][str(name)] = MATERIALS.get_material_instance_scalar_parameter_value(material, name)
    for name in MATERIALS.get_vector_parameter_names(material):
        color = MATERIALS.get_material_instance_vector_parameter_value(material, name)
        said["values"][str(name)] = [color.r, color.g, color.b, color.a]
    return said


def wears(mesh):
    return "static_materials" if isinstance(mesh, unreal.StaticMesh) else "materials"


def rename(mesh, old, new):
    slots = [slot.copy() for slot in mesh.get_editor_property(wears(mesh))]
    called = {str(one.material_slot_name): one for one in slots}
    if old in called:
        called[old].set_editor_property("material_slot_name", new)
    else:
        slots.append(slot := type(slots[0])())
        slot.set_editor_property("material_interface", called[new].material_interface)
        slot.set_editor_property("material_slot_name", old)
    mesh.set_editor_property(wears(mesh), slots)


job = json.loads((HERE / "probe.json").read_text(encoding="utf-8"))
said = {}
for path in EDITOR.list_assets(job["folder"], recursive=False):
    mesh = EDITOR.load_asset(path)
    if isinstance(mesh, (unreal.StaticMesh, unreal.SkeletalMesh)):
        said[mesh.get_name()] = {str(slot.material_slot_name): worn(slot.material_interface) for slot in mesh.get_editor_property(wears(mesh))}
for name, values in job["change"].items():
    asset = EDITOR.load_asset(f"{job['folder']}/{name}")
    for key, value in values.items():
        if isinstance(asset, unreal.MaterialInstanceConstant):
            MATERIALS.set_material_instance_scalar_parameter_value(asset, key, value)
        elif isinstance(asset, (unreal.StaticMesh, unreal.SkeletalMesh)):
            rename(asset, key, value)
        else:
            asset.set_editor_property(key, value)
    EDITOR.save_loaded_asset(asset, only_if_is_dirty=False)
(HERE / "said.json").write_text(json.dumps(said), encoding="utf-8")
