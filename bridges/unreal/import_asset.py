"""Run in the UE5 Python editor or PythonScript commandlet.

The model comes from the FBX, its materials and pictures from materials.glb. Set ASSETSTUDIO_UE_FORMAT=glb to
import the original GLB as a whole with Unreal's Interchange glTF importer.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import tempfile

import unreal


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2)
    os.replace(tmp.name, path)


def package_file(object_path, destination, content):
    package, _, obj = object_path.rpartition(".")
    if not package.startswith(destination + "/") or not obj or ".." in package or "\\" in package:
        raise RuntimeError("Unexpected Unreal object path " + object_path)
    return content / (package[len("/Game/"):] + ".uasset")


def fbx_options(animated, armatures):
    skeletal = bool(armatures or animated)
    options = unreal.FbxImportUI()
    options.set_editor_property("automated_import_should_detect_type", False)
    options.set_editor_property("import_as_skeletal", skeletal)
    options.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_SKELETAL_MESH if skeletal
                                else unreal.FBXImportType.FBXIT_STATIC_MESH)
    options.set_editor_property("import_rigid_mesh", animated and not armatures)
    options.set_editor_property("import_animations", animated)
    options.set_editor_property("import_mesh", True)
    options.set_editor_property("import_materials", False)
    options.set_editor_property("import_textures", False)
    for property_name in ("static_mesh_import_data", "skeletal_mesh_import_data", "anim_sequence_import_data"):
        settings = options.get_editor_property(property_name)
        settings.set_editor_property("convert_scene", True)
        settings.set_editor_property("convert_scene_unit", True)
    for property_name in ("static_mesh_import_data", "skeletal_mesh_import_data"):
        settings = options.get_editor_property(property_name)
        settings.set_editor_property("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)
    # Import authored MikkTSpace normals and tangents directly so normal maps match the baker without recomputation.
    for property_name in ("static_mesh_import_data", "skeletal_mesh_import_data"):
        settings = options.get_editor_property(property_name)
        settings.set_editor_property(
            "normal_import_method",
            unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS_AND_TANGENTS,
        )
        settings.set_editor_property(
            "normal_generation_method",
            unreal.FBXNormalGenerationMethod.MIKK_T_SPACE,
        )
    return options


def mesh_slots(mesh):
    """The slots of a static or skeletal mesh as (name, material), by the names of the materials in the FBX.

    A slot can be called otherwise: people rename them, and the importer of skeletal meshes does where another asset has the name.
    One that somebody added is in no FBX and has only its own name."""
    rows = []
    for slot in mesh.get_editor_property("static_materials" if isinstance(mesh, unreal.StaticMesh) else "materials"):
        names = [str(slot.get_editor_property(key)) for key in ("imported_material_slot_name", "material_slot_name")]
        rows.append((names[names[0] == "None"], slot.get_editor_property("material_interface")))
    return rows


def set_slot_materials(mesh, chosen):
    if isinstance(mesh, unreal.StaticMesh):
        for index, material in enumerate(chosen):
            mesh.set_material(index, material)
        return
    slots = []
    for current, material in zip(mesh.get_editor_property("materials"), chosen):
        slot = current.copy()  # an element read from the array is not the one in it
        slot.set_editor_property("material_interface", material)
        slots.append(slot)
    mesh.set_editor_property("materials", slots)


def slot_material(name, current, slots, delivered):
    """What a slot of an updated mesh shows: the project's own choice for the slot of that name, else what came with the model."""
    for known, material in slots:
        if known == name and material and material.get_path_name() not in delivered:
            return material
    return current


def import_clips(fbx, destination, skeleton, there):
    """Import the clips onto a skeleton that is there; with its mesh, the importer would leave them out.

    A clip that exists is updated where it is and keeps its notifies. Returns the paths of the ones the file has."""
    options = unreal.FbxImportUI()
    options.set_editor_property("automated_import_should_detect_type", False)
    options.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_ANIMATION)
    options.set_editor_property("import_mesh", False)
    options.set_editor_property("import_animations", True)
    options.set_editor_property("import_materials", False)
    options.set_editor_property("import_textures", False)
    options.set_editor_property("skeleton", skeleton)
    settings = options.get_editor_property("anim_sequence_import_data")
    settings.set_editor_property("convert_scene", True)
    settings.set_editor_property("convert_scene_unit", True)
    task = unreal.AssetImportTask()
    for name, value in (("filename", str(fbx)), ("destination_path", destination), ("automated", True), ("save", False),
                        # The name the importer gives clips that arrive with the mesh.
                        ("destination_name", "model_Anim"), ("replace_existing", True),
                        ("factory", unreal.FbxFactory()), ("options", options)):
        task.set_editor_property(name, value)
    # The importer fills every clip the file has, so one still without tracks afterwards is not in it. That one is not saved.
    library = unreal.AnimationLibrary
    for clip in there.values():
        if isinstance(clip, unreal.AnimSequence):
            library.remove_all_bone_animation(clip)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    editor = unreal.get_editor_subsystem(unreal.EditorAssetSubsystem)
    found = {str(path): editor.load_asset(str(path)) for path in editor.list_assets(destination, recursive=True)}
    return {path for path, clip in found.items()
            if isinstance(clip, unreal.AnimSequence) and library.get_animation_track_names(clip)}


def merge_geometry(delivered, incoming):
    """Give static meshes the project changed the geometry of the new version. `incoming` maps each to a copy of the new one.

    Importing over a mesh would reset its sockets, collision, light map and material choices; this leaves them alone."""
    editor = unreal.get_editor_subsystem(unreal.EditorAssetSubsystem)
    # A commandlet does not load the module that owns this subsystem.
    unreal.load_module("StaticMeshEditor")
    tools = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    for path, fresh_path in incoming.items():
        mesh, fresh = editor.load_asset(path), editor.load_asset(fresh_path)
        if not tools or not mesh or not fresh:
            raise RuntimeError("Could not load the meshes to update " + path)
        own, new = mesh_slots(mesh), dict(mesh_slots(fresh))
        build = tools.get_lod_build_settings(mesh, 0)
        # Slots are matched by material, so for the moment only the ones of the same name hold the new materials.
        set_slot_materials(mesh, [new.get(name) for name, _ in own])
        if tools.set_lod_from_static_mesh(mesh, 0, fresh, 0, True) != 0:
            raise RuntimeError("Could not replace the geometry of " + path)
        tools.set_lod_build_settings(mesh, 0, build)
        before = dict(own)
        set_slot_materials(mesh, [slot_material(name, now if name in new else before[name], own, delivered)
                                  for name, now in mesh_slots(mesh)])
        if not editor.save_loaded_asset(mesh, only_if_is_dirty=False):
            raise RuntimeError("Could not save the updated mesh: " + path)
    return {"status": "succeeded", "merged": sorted(incoming)}


def put_picture(path, file):
    """A new picture for a texture that is there and has settings of the project. Interchange would set those back."""
    package, _, name = path.rpartition(".")
    flags = ["Interchange.FeatureFlags.Import." + kind for kind in ("PNG", "JPG")]
    before = [unreal.SystemLibrary.get_console_variable_int_value(flag) for flag in flags]
    task = unreal.AssetImportTask()
    for key, value in (("filename", file), ("destination_path", package.rpartition("/")[0]), ("destination_name", name), ("automated", True),
                       ("replace_existing", True), ("replace_existing_settings", False), ("save", False), ("factory", unreal.TextureFactory())):
        task.set_editor_property(key, value)
    try:
        for flag in flags:
            unreal.SystemLibrary.execute_console_command(None, flag + " 0")
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    finally:
        for flag, value in zip(flags, before):
            unreal.SystemLibrary.execute_console_command(None, flag + " " + str(value))
    if path not in (str(p) for p in task.get_editor_property("imported_object_paths")):
        raise RuntimeError("Could not renew the picture of " + path)


def import_bundle(source_format="fbx", update=None):
    """Import the bundle into its folder, which must be empty unless this is an update. `update` then has the `assets` earlier
    versions of the model put there, by object path and class, those to `copy` for merge_geometry, materials to `renew`, and
    the new `pictures` of textures the project changed."""
    if source_format not in ("fbx", "glb"):
        raise ValueError("ASSETSTUDIO_UE_FORMAT must be fbx or glb")
    bundle = Path(os.environ.get("ASSETSTUDIO_UE_BUNDLE") or Path(__file__).resolve().parent)
    manifest = json.loads((bundle / "asset_manifest.json").read_text(encoding="utf-8"))
    ident = manifest["assetId"]
    destination = manifest["destination"]
    # An update stays in the folder of the first version delivered.
    if not re.fullmatch(r"glb-[0-9a-f]{64}", ident) or not re.fullmatch(r"/Game/AssetStudioAssets/\w+(-\w+)?", destination):
        raise ValueError("Invalid AssetStudio asset identifier or destination")
    for name in ("model.fbx", "model.glb", "materials.glb", "import_to_ue5.py", "unreal_materials.py"):
        if digest(bundle / name) != manifest["files"][name]:
            raise ValueError("Bundle checksum mismatch for " + name)
    if digest(Path(__file__)) != manifest["files"]["import_to_ue5.py"]:
        raise ValueError("The running Unreal bridge differs from the bundled importer")
    fbx_sha = manifest["files"]["model.fbx"]
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    saved = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()))
    receipt = saved / "AssetStudioAssets" / destination.rpartition("/")[2] / "import_receipt.json"
    editor = unreal.get_editor_subsystem(unreal.EditorAssetSubsystem)
    if update is not None and source_format != "fbx":
        raise ValueError("A delivered model is updated from its FBX")
    if update is None and receipt.is_file():
        prior = json.loads(receipt.read_text(encoding="utf-8"))
        if (prior["status"] != "succeeded" or prior["assetId"] != ident or prior["fbxSha256"] != fbx_sha
                or prior["sourceFormat"] != source_format):
            raise RuntimeError("Existing Unreal receipt belongs to different content")
        for item in prior["assets"]:
            obj = editor.load_asset(item["path"])
            disk = package_file(item["path"], destination, content)
            if not obj or obj.get_class().get_name() != item["class"] or digest(disk) != item["sha256"]:
                raise RuntimeError("Previously imported Unreal asset has changed: " + item["path"])
        return prior

    local_dir = content / destination[len("/Game/"):]
    delivered = update["assets"] if update is not None else {}
    there = {}
    for file in sorted(local_dir.rglob("*.uasset")) if update is not None else ():
        package = destination + "/" + file.relative_to(local_dir).with_suffix("").as_posix()
        path = package + "." + file.stem
        there[path] = editor.load_asset(path) if path in delivered else None
        if path in delivered and not there[path]:
            raise RuntimeError("Could not load the asset to update: " + path)
    rows = manifest["materials"] if source_format == "fbx" else []
    for row in rows:
        path = f"{destination}/{row['asset']}.{row['asset']}"
        if path in there and path not in delivered:  # what was delivered has made room
            raise RuntimeError("The project has an asset of its own where the model needs one: " + path)
    slots = {path: [(name, material and material.get_path_name()) for name, material in mesh_slots(obj)]
             for path, obj in there.items() if isinstance(obj, unreal.SkeletalMesh)}
    renew = set(update["renew"]) if update is not None else set()
    # A slot that somebody added can show a material that the new version has no more. That one stays, or the slot would be left without.
    left = renew & {shown for own in slots.values() for _, shown in own} - {f"{destination}/{row['asset']}.{row['asset']}" for row in rows}
    for path in sorted(renew - left):
        # A material that is there keeps its old look. What stood in each slot is noted above.
        there.pop(path)
        if not editor.delete_asset(path.rpartition(".")[0]):
            raise RuntimeError("Could not make room for the new material " + path)
    if update is None and local_dir.exists() and any(local_dir.iterdir()):
        raise RuntimeError("Target Unreal folder already contains unverified assets: " + destination)
    version = unreal.SystemLibrary.get_engine_version()
    if not version.startswith("5."):
        raise RuntimeError("This import script requires Unreal Engine 5")
    conversion = manifest["conversion"]
    animated = bool(conversion["actions"])
    skeletal = bool(conversion["armatures"] or animated)
    skeleton = next((obj for obj in there.values() if isinstance(obj, unreal.Skeleton)), None) if skeletal else None
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", str(bundle / ("model." + source_format)))
    task.set_editor_property("destination_path", destination)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", update is not None)
    task.set_editor_property("save", False)
    flag = "Interchange.FeatureFlags.Import.FBX"
    restore = None
    if source_format == "fbx":
        task.set_editor_property("factory", unreal.FbxFactory())
        options = fbx_options(animated, conversion["armatures"])
        if skeleton:
            options.set_editor_property("skeleton", skeleton)
        task.set_editor_property("options", options)
        restore = unreal.SystemLibrary.get_console_variable_int_value(flag)
    clips, before = set(), set(there)
    looks = runpy.run_path(str(bundle / "unreal_materials.py"))["looks"](bundle / "materials.glb", destination, rows) if rows else {}
    for path, file in update["pictures"].items() if update is not None else ():
        put_picture(path, file)
    try:
        if restore:
            unreal.SystemLibrary.execute_console_command(None, flag + " 0")
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        if skeleton and animated:
            clips = import_clips(bundle / "model.fbx", destination, skeleton, there)
    finally:
        if restore:
            unreal.SystemLibrary.execute_console_command(None, flag + " " + str(restore))
    imported = set(str(p) for p in task.get_editor_property("imported_object_paths"))
    if not imported:
        raise RuntimeError(source_format.upper() + " import did not return any objects")
    imported.update(clips)
    if looks:
        imported.update(str(p) for p in editor.list_assets(destination, recursive=True) if str(p) not in before)
        imported.update(update["pictures"] if update is not None else ())
    found = imported.union(str(p) for p in editor.list_assets(destination, recursive=True))
    for path in sorted(imported & set(there)):
        if path not in delivered:
            raise RuntimeError("The project has an asset of its own where the model needs one: " + path)
    materials = {"Material", "MaterialInstanceConstant"}  # the FBX importer made the first, that of glTF makes the second
    for path in sorted(found & set(delivered)):
        now = editor.load_asset(path)
        if now and now.get_class().get_name() != delivered[path] and not {now.get_class().get_name(), delivered[path]} <= materials:
            raise RuntimeError(f"{path} was a {delivered[path]} and would become a {now.get_class().get_name()}. "
                               "Deliver this version as a new asset")
    for path in sorted(imported) if looks else ():
        mesh, had = editor.load_asset(path), dict(slots.get(path, ()))
        if isinstance(mesh, (unreal.StaticMesh, unreal.SkeletalMesh)):
            names = [name for name, _ in mesh_slots(mesh)]
            if new := set(names) - looks.keys() - had.keys():
                raise RuntimeError(f"{path} has slots for which the model has no material: {', '.join(sorted(new))}")
            shown = {name: had[name] for name in names if had.get(name) and editor.does_asset_exist(had[name]) and not (name in looks and had[name] in left)}
            set_slot_materials(mesh, [editor.load_asset(shown[name]) if name in shown else looks.get(name) for name in names])
    # Parts and clips the new version does not have stay as they were: something in the project may use them.
    retired = left | {path for path, kind in delivered.items() if path in there and path not in imported
                      and kind in ("StaticMesh", "SkeletalMesh", "AnimSequence")}
    paths = sorted(path for path in found if path not in retired and (path in imported or path in delivered or path not in there))
    incoming = {}
    for path in update["copy"] if update is not None else ():
        if path in imported:
            package = path.rpartition(".")[0]
            incoming[path] = package + "_AssetStudioIncoming"
            if editor.does_asset_exist(incoming[path]) or not editor.duplicate_asset(package, incoming[path]):
                raise RuntimeError("Could not make a copy named " + incoming[path])
    objects = []
    for path in paths:
        disk = package_file(path, destination, content)
        obj = editor.load_asset(path)
        if not obj:
            raise RuntimeError("Could not load imported object: " + path)
        objects.append((obj, path, disk))
    classes = {obj.get_class().get_name() for obj, _, _ in objects}
    if ("SkeletalMesh" if skeletal else "StaticMesh") not in classes or (animated and "AnimSequence" not in classes):
        raise RuntimeError("Import did not produce the expected mesh and animation assets: " + str(sorted(classes)))
    assets = []
    for obj, path, disk in objects:
        if not editor.save_loaded_asset(obj, only_if_is_dirty=False):
            raise RuntimeError("Could not save imported object: " + path)
        if not disk.is_file() or not editor.load_asset(path):
            raise RuntimeError("Could not verify saved Unreal asset: " + path)
        item = {"path": path, "class": obj.get_class().get_name(), "sha256": digest(disk)}
        if item["class"] == "AnimSequence":
            item["durationSeconds"] = obj.get_editor_property("sequence_length")
        assets.append(item)
    mat_count = sum(1 for a in assets if a["class"] in materials)
    for path in incoming.values():
        if not editor.save_asset(path, only_if_is_dirty=False):
            raise RuntimeError("Could not save " + path)
    result = {"assetId": ident, "status": "succeeded", "destination": destination,
              "sourceFormat": source_format, "fbxSha256": fbx_sha, "editorVersion": version,
              "materialCount": mat_count, "assets": assets}
    if update is not None:
        result["incoming"] = incoming
    write_json(receipt, result)
    return result


if __name__ == "__main__":
    response = os.environ.get("ASSETSTUDIO_UE_RESPONSE")
    try:
        spec = os.environ.get("ASSETSTUDIO_UE_UPDATE")
        update = json.loads(Path(spec).read_text(encoding="utf-8")) if spec else None
        if update is not None and "incoming" in update:
            result = merge_geometry(update["assets"], update["incoming"])
        else:
            result = import_bundle(os.environ.get("ASSETSTUDIO_UE_FORMAT", "fbx").lower(), update)
    except Exception as exc:
        if response:
            write_json(Path(response), {"status": "failed", "error": str(exc)})
        raise
    if response:
        write_json(Path(response), result)
    unreal.log("AssetStudio: " + json.dumps({k: result.get(k) for k in ("status", "destination", "merged") if k in result}))
