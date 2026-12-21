"""Reload three baked assemblies in an Unreal 5.8 Python commandlet.

Set PARTS_DEST to the LOD0 /Game folder ending in 0. Import the other
levels in sibling folders ending in 1 and 2 first. PARTS_GLB is lod0.glb.
This probe reads existing assets without changing project import settings.
"""

import json
import os
import struct
from pathlib import Path

import unreal as ue


def inspect_level(source, destination, level):
    with source.open("rb") as stream:
        header = stream.read(20)
        size = struct.unpack("<4sIII4s", header)[3]
        doc = json.loads(stream.read(size))
    editor = ue.get_editor_subsystem(ue.EditorAssetSubsystem)
    lib = ue.MaterialEditingLibrary
    actor = editor.load_asset(destination + "/BP_Assembly")
    assert actor, f"Missing Blueprint at {destination}"
    components = {}
    lookup = ue.SubobjectDataBlueprintFunctionLibrary
    subobjects = ue.get_engine_subsystem(ue.SubobjectDataSubsystem)
    for handle in subobjects.k2_gather_subobject_data_for_blueprint(actor):
        part = lookup.get_object_for_blueprint(lookup.get_data(handle), actor)
        if not isinstance(part, ue.StaticMeshComponent):
            continue
        assert part.get_editor_property("mobility") == ue.ComponentMobility.MOVABLE
        # After reopening a saved Blueprint UE can return duplicate handles
        # to the same UObject. Distinct components must still be counted.
        components[part.get_path_name()] = part.get_editor_property("static_mesh")
    meshes = list(components.values())
    assert len(set(meshes)) == len(meshes)
    assert len(meshes) == len(doc["meshes"]) > 0
    slots = 0
    checked = set()
    for mesh in meshes:
        for item in mesh.get_editor_property("static_materials"):
            mat = item.material_interface
            assert mat, f"Missing material in {mesh}"
            slots += 1
            if mat.get_path_name() in checked:
                continue
            checked.add(mat.get_path_name())
            textures = {
                str(p.parameter_info.name): p.parameter_value
                for p in mat.get_editor_property("texture_parameter_values")
            }
            scalars = {
                str(p.parameter_info.name): p.parameter_value
                for p in mat.get_editor_property("scalar_parameter_values")
            }
            fields = ["BaseColorTexture", "MetallicRoughnessTexture", "NormalTexture"]
            if level == 0:
                fields.append("OcclusionTexture")
            for field in fields:
                label = f"{mat.get_path_name()} / {field}"
                tex = textures.get(field)
                assert tex and lib.get_material_instance_static_switch_parameter_value(mat, "bHas" + field), label
                uv = int(level == 0 and field != "BaseColorTexture")
                assert scalars.get(field + "_TexCoord", 0) == uv, f"UV channel on {label}"
                assert tex.get_editor_property("srgb") == (field == "BaseColorTexture"), f"Color space on {label}"
                normal = (
                    tex.get_editor_property("compression_settings") == ue.TextureCompressionSettings.TC_NORMALMAP
                )
                assert normal == (field == "NormalTexture"), f"Codec on {label}"
    assert slots == sum(len(m["primitives"]) for m in doc["meshes"])
    assert len(checked) == len({p["material"] for m in doc["meshes"] for p in m["primitives"]})
    ue.log(f"ASSETSTUDIO_PBR level={level} movable={len(meshes)} slots={slots} materials={len(checked)} PASS")


if __name__ == "__main__":
    folder = Path(os.environ["PARTS_GLB"]).parent
    first = os.environ["PARTS_DEST"]
    if not first.startswith("/Game/") or not first.endswith("0"):
        raise ValueError("Point PARTS_DEST at an existing /Game/...0 folder")
    for index in range(3):
        inspect_level(folder / f"lod{index}.glb", first[:-1] + str(index), index)
