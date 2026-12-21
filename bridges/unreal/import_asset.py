"""Run in the UE5 Python editor or PythonScript commandlet.

FBX is the default. Set ASSETSTUDIO_UE_FORMAT=glb to import the original GLB
with Unreal's Interchange glTF importer.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile

import unreal


NON_COMMERCIAL_NOTICE = (
    "AssetStudio: exported under a non-commercial licence "
    "(non-commercial use only; re-export with a Commercial plan for commercial use)."
)


def _read_glb_licence(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError(f"Incomplete GLB header: {path}")
        magic, version, _total, size, kind = struct.unpack("<4sIII4s", header)
        if magic != b"glTF" or version != 2 or kind != b"JSON" or size > 16 * 1024 * 1024:
            raise ValueError(f"Invalid GLB JSON chunk header: {path}")
        doc = json.loads(stream.read(size).decode("utf-8"))
    return (((doc.get("asset") or {}).get("extras") or {}).get("assetstudio") or {}).get("licence")


def log_licence_notice(bundle, manifest):
    mark = manifest.get("licence") or _read_glb_licence(bundle / "model.glb")
    if mark == "non-commercial":
        unreal.log(NON_COMMERCIAL_NOTICE)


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


def apply_vfx_materials(bundle, objects):
    """Restore alpha/emission after UE imports FBX textures as opaque lit surfaces."""
    with (bundle / "model.glb").open("rb") as stream:
        stream.seek(12)
        size, kind = struct.unpack("<I4s", stream.read(8))
        if kind != b"JSON" or size > 16 * 1024 * 1024:
            raise ValueError("Invalid GLB manifest")
        gltf = json.loads(stream.read(size))
    if gltf.get("asset", {}).get("generator") != "AssetStudio VFX compiler":
        return
    specs = {spec["name"]: spec for spec in gltf["materials"]}
    ops = unreal.MaterialEditingLibrary
    mp = unreal.MaterialProperty
    for mat, _, _ in objects:
        if mat.get_class().get_name() != "Material":
            continue
        spec = specs.get(mat.get_name())
        if not spec:
            raise ValueError("Unexpected VFX material " + mat.get_name())
        pbr = spec["pbrMetallicRoughness"]
        transparent = spec.get("alphaMode") == "BLEND"
        mat.set_editor_property("two_sided", spec.get("doubleSided", False))
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        if transparent:
            mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        if "baseColorTexture" in pbr:
            # The Blender bridge already multiplied tint and opacity into this PNG.
            color = ops.get_material_property_input_node(mat, mp.MP_BASE_COLOR)
            if not color:
                color = ops.get_material_property_input_node(mat, mp.MP_EMISSIVE_COLOR)
            if not color:
                raise ValueError("Missing imported texture for " + mat.get_name())
            alpha, alpha_pin = color, "A"
        else:
            r, g, b, a = pbr["baseColorFactor"]
            color = ops.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -420, 0)
            color.set_editor_property("constant", unreal.LinearColor(r, g, b, 1.0))
            if transparent:
                alpha = ops.create_material_expression(mat, unreal.MaterialExpressionConstant, -420, 200)
                alpha.set_editor_property("r", a)
                alpha_pin = ""
        if not ops.connect_material_property(color, "", mp.MP_EMISSIVE_COLOR):
            raise ValueError("Cannot bind VFX emission " + mat.get_name())
        if transparent and not ops.connect_material_property(alpha, alpha_pin, mp.MP_OPACITY):
            raise ValueError("Cannot bind VFX opacity " + mat.get_name())
        ops.recompile_material(mat)


def fbx_options(animated, armatures, is_vfx=False):
    skeletal = bool(armatures or animated)
    options = unreal.FbxImportUI()
    options.set_editor_property("automated_import_should_detect_type", False)
    options.set_editor_property("import_as_skeletal", skeletal)
    options.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_SKELETAL_MESH if skeletal
                                else unreal.FBXImportType.FBXIT_STATIC_MESH)
    options.set_editor_property("import_rigid_mesh", animated and not armatures)
    options.set_editor_property("import_animations", animated)
    options.set_editor_property("import_mesh", True)
    options.set_editor_property("import_materials", True)
    options.set_editor_property("import_textures", True)
    if is_vfx and animated:
        # Match the Blender bridge. Rigid-only takes bind at F000, while
        # skinned effects supply an explicit pose with the layers expanded.
        settings = options.get_editor_property("skeletal_mesh_import_data")
        settings.set_editor_property("use_t0_as_ref_pose", not armatures)
    for property_name in ("static_mesh_import_data", "skeletal_mesh_import_data", "anim_sequence_import_data"):
        settings = options.get_editor_property(property_name)
        settings.set_editor_property("convert_scene", True)
        settings.set_editor_property("convert_scene_unit", True)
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


def import_bundle(source_format="fbx"):
    if source_format not in ("fbx", "glb"):
        raise ValueError("ASSETSTUDIO_UE_FORMAT must be fbx or glb")
    bundle = Path(os.environ.get("ASSETSTUDIO_UE_BUNDLE") or Path(__file__).resolve().parent)
    manifest = json.loads((bundle / "asset_manifest.json").read_text(encoding="utf-8"))
    log_licence_notice(bundle, manifest)
    ident = manifest["assetId"]
    destination = "/Game/AssetStudioAssets/" + ident
    if not re.fullmatch(r"glb-[0-9a-f]{64}", ident) or manifest["destination"] != destination:
        raise ValueError("Invalid AssetStudio asset identifier or destination")
    for name in ("model.fbx", "model.glb", "import_to_ue5.py"):
        if digest(bundle / name) != manifest["files"][name]:
            raise ValueError("Bundle checksum mismatch for " + name)
    if digest(Path(__file__)) != manifest["files"]["import_to_ue5.py"]:
        raise ValueError("The running Unreal bridge differs from the bundled importer")
    fbx_sha = manifest["files"]["model.fbx"]
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    saved = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()))
    receipt = saved / "AssetStudioAssets" / ident / "import_receipt.json"
    editor = unreal.get_editor_subsystem(unreal.EditorAssetSubsystem)
    if receipt.is_file():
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
    if local_dir.exists() and any(local_dir.iterdir()):
        raise RuntimeError("Target Unreal folder already contains unverified assets: " + destination)
    version = unreal.SystemLibrary.get_engine_version()
    if not version.startswith("5."):
        raise RuntimeError("This import script requires Unreal Engine 5")
    conversion = manifest["conversion"]
    animated = bool(conversion["actions"])
    skeletal = bool(conversion["armatures"] or animated)
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", str(bundle / ("model." + source_format)))
    task.set_editor_property("destination_path", destination)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", False)
    task.set_editor_property("save", False)
    flag = "Interchange.FeatureFlags.Import.FBX"
    restore = None
    if source_format == "fbx":
        task.set_editor_property("factory", unreal.FbxFactory())
        task.set_editor_property("options", fbx_options(animated, conversion["armatures"], conversion.get("isVfx")))
        restore = unreal.SystemLibrary.get_console_variable_int_value(flag)
    try:
        if restore:
            unreal.SystemLibrary.execute_console_command(None, flag + " 0")
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    finally:
        if restore:
            unreal.SystemLibrary.execute_console_command(None, flag + " " + str(restore))
    imported = set(str(p) for p in task.get_editor_property("imported_object_paths"))
    if not imported:
        raise RuntimeError(source_format.upper() + " import did not return any objects")
    paths = sorted(imported.union(str(p) for p in editor.list_assets(destination, recursive=True)))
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
    if source_format == "fbx" and conversion.get("isVfx"):
        apply_vfx_materials(bundle, objects)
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
    mat_count = sum(1 for a in assets if a["class"] in ("Material", "MaterialInstanceConstant"))
    result = {"assetId": ident, "status": "succeeded", "destination": destination,
              "sourceFormat": source_format, "fbxSha256": fbx_sha, "editorVersion": version,
              "materialCount": mat_count, "assets": assets}
    write_json(receipt, result)
    return result


if __name__ == "__main__":
    response = os.environ.get("ASSETSTUDIO_UE_RESPONSE")
    try:
        result = import_bundle(os.environ.get("ASSETSTUDIO_UE_FORMAT", "fbx").lower())
    except Exception as exc:
        if response:
            write_json(Path(response), {"status": "failed", "error": str(exc)})
        raise
    if response:
        write_json(Path(response), result)
    unreal.log("Imported AssetStudio assets into " + result["destination"])
