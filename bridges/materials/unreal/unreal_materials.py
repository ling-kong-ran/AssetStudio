"""What scenes and single models of AssetStudio have in common in Unreal: importing a file, and the materials of glTF as the importer of the
editor makes them, with what it leaves out. build_scene.py and import_to_ue5.py lie beside this file and take it from there."""
import math
from pathlib import Path

import unreal

LIBRARY = unreal.EditorAssetLibrary
MATERIALS = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()


def give(thing, **values):
    for name, value in values.items():
        thing.set_editor_property(name, value)
    return thing


def linear(values):
    return unreal.LinearColor(*values)


def package(path):
    """The path of an asset without the name of the object in it."""
    return path.partition(".")[0]


def there(folder):
    return {str(path) for path in LIBRARY.list_assets(folder, recursive=True)} if LIBRARY.does_directory_exist(folder) else set()


def loaded(path):
    asset = unreal.load_asset(path)
    if not asset:
        raise RuntimeError(f"Unreal could not load {path}. The log of the project says why.")
    return asset


def bring(file, folder, name, pipelines=()):
    """Imports a file with the importer the editor has for it: the paths of what is new below the folder. Without a `name` everything is
    called as in the file."""
    task = give(unreal.AssetImportTask(), filename=str(file), destination_path=folder, destination_name=name, automated=True, replace_existing=True, save=True)
    if pipelines:
        options = unreal.InterchangePipelineStackOverride()
        for pipeline in pipelines:
            options.add_pipeline(pipeline)
        task.set_editor_property("options", options)
    before = there(folder)
    TOOLS.import_asset_tasks([task])
    if not (fresh := there(folder) - before):  # a task does not report that it failed
        raise RuntimeError(f"Unreal could not import {Path(file).name}. The log of the project says why.")
    return fresh


def called(assets, names):
    """The assets with these names, in this order. The importer takes the middle out of a name for which the path has no room."""
    given, out = {asset.get_name(): asset for asset in assets}, []
    for name in names:
        ends = {one: (len(one) - 1) // 2 for one in given if len(one) <= len(name)}
        found = name if name in given else next((one for one, left in ends.items() if one == f"{name[:left]}_{name[left + 1 - len(one):]}"), None)
        if found is None:
            raise RuntimeError(f"Unreal has imported nothing called {name}, only {', '.join(given)}. A project in a folder with a shorter path has room for longer names.")
        out.append(given.pop(found))
    return out


def put_right(material):
    """What the importer gets wrong in a material. Without a picture of the glow it leaves out how strong that is, so its colour gets that.
    How far a picture is turned it writes down in radians, and the materials of the editor count whole turns."""
    numbers = {str(name) for name in MATERIALS.get_scalar_parameter_names(material)}
    for name in sorted(numbers & {f"{picture}_Rotation" for picture in MATERIALS.get_texture_parameter_names(material)}):
        if turn := MATERIALS.get_material_instance_scalar_parameter_value(material, name):
            MATERIALS.set_material_instance_scalar_parameter_value(material, name, turn / math.tau)
            MATERIALS.update_material_instance(material)
    strong = MATERIALS.get_material_instance_scalar_parameter_value(material, "EmissiveStrength")
    if strong > 1:
        color = MATERIALS.get_material_instance_vector_parameter_value(material, "EmissiveFactor")
        MATERIALS.set_material_instance_vector_parameter_value(material, "EmissiveFactor", linear([color.r * strong, color.g * strong, color.b * strong, 1]))
        MATERIALS.set_material_instance_scalar_parameter_value(material, "EmissiveStrength", 1)
        MATERIALS.update_material_instance(material)


def own_base(base, folder):
    """A material of the importer that also knows what it leaves out: the colours of corners, shapes that change, one mesh in many places,
    and shadows on what is seen through."""
    path = f"{folder}/{base.get_name()}"
    if LIBRARY.does_asset_exist(path):
        return loaded(path)
    own = LIBRARY.duplicate_asset(package(base.get_path_name()), path)
    if not own:
        raise RuntimeError(f"Unreal could not copy {base.get_name()}.")
    give(own, used_with_skeletal_mesh=True, used_with_morph_targets=True, used_with_instanced_static_meshes=True,
         allow_translucent_local_light_shadow=True, translucency_lighting_mode=unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    corners, kinds = MATERIALS.create_material_expression(own, unreal.MaterialExpressionVertexColor, 600, 0), unreal.MaterialProperty
    # What is not lit has its colour in what it sends out.
    colored = kinds.MP_BASE_COLOR if MATERIALS.get_material_property_input_node(own, kinds.MP_BASE_COLOR) else kinds.MP_EMISSIVE_COLOR
    for place, part, takes in ((-200, colored, ""), (200, kinds.MP_OPACITY, "A")):
        before, out = MATERIALS.get_material_property_input_node(own, part), MATERIALS.get_material_property_input_node_output_name(own, part)
        both = MATERIALS.create_material_expression(own, unreal.MaterialExpressionMultiply, 800, place)
        if not (MATERIALS.connect_material_expressions(before, out, both, "A") and MATERIALS.connect_material_expressions(corners, takes, both, "B")
                and MATERIALS.connect_material_property(both, "", part)):
            raise RuntimeError(f"Unreal could not complete the material {base.get_name()}.")
    MATERIALS.recompile_material(own)
    return own


def complete(materials, folder):
    """Puts imported materials on such a base. What they take from the material between them and it becomes theirs."""
    for material in materials:
        between, own = material.get_editor_property("parent"), own_base(material.get_base_material(), folder)
        if isinstance(between, unreal.MaterialInstanceConstant):
            was = between.get_editor_property("base_property_overrides")
            taken = {name: was.get_editor_property(name) for name in ("blend_mode", "two_sided", "opacity_mask_clip_value")}
            give(material, base_property_overrides=give(unreal.MaterialInstanceBasePropertyOverrides(), **taken, **{f"override_{name}": True for name in taken}))
        MATERIALS.set_material_instance_parent(material, own)
        MATERIALS.update_material_instance(material)


def looks(file, folder, rows):
    """The materials in a glTF file that has nothing else, brought into a folder that has none of them: {slot: material}. `rows`: [{"slot",
    "asset", "more"}], where `more` says that one needs what those of the importer have not."""
    pipeline = loaded("/Interchange/Pipelines/DefaultGLTFPipeline")
    assets = give(unreal.new_object(unreal.InterchangeGenericAssetsPipeline), asset_type_sub_folders=False, scene_name_sub_folder=False)
    made = [loaded(path) for path in sorted(bring(file, folder, "", (assets, pipeline)))]
    materials = called([asset for asset in made if isinstance(asset, unreal.MaterialInterface)], [row["asset"] for row in rows])
    for material in materials:
        put_right(material)
    complete([material for material, row in zip(materials, rows) if row["more"]], f"{folder}/Bases")
    return {row["slot"]: material for row, material in zip(rows, materials)}
