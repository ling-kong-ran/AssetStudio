"""Import one AssetStudio GLB into a new UE content folder, preserving local pivots.

Requires Interchange and the Python Editor Script plugin. Supports named,
unskinned, translation-only mesh hierarchies. Run once per desired LOD.
"""

import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import unreal as ue

editor = ue.get_editor_subsystem(ue.EditorAssetSubsystem)
blueprints = ue.BlueprintEditorLibrary
subobjects = ue.get_engine_subsystem(ue.SubobjectDataSubsystem)
library = ue.SubobjectDataBlueprintFunctionLibrary
ASSET_PIPELINE = "/Interchange/Pipelines/DefaultGLTFAssetsPipeline"
GLTF_PIPELINE = "/Interchange/Pipelines/DefaultGLTFPipeline"
NON_COMMERCIAL_NOTICE = (
    "AssetStudio: exported under a non-commercial licence "
    "(non-commercial use only; re-export with a Commercial plan for commercial use)."
)


def log_licence_notice(source, doc):
    metadata = ((doc.get("asset") or {}).get("extras") or {}).get("assetstudio")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = None
    mark = metadata.get("licence") if isinstance(metadata, dict) else None
    if not mark:
        manifest_path = source.parent / "manifest.json"
        if manifest_path.is_file():
            try:
                mark = json.loads(manifest_path.read_text(encoding="utf-8")).get("licence")
            except (OSError, ValueError):
                mark = None
    if mark == "non-commercial":
        ue.log(NON_COMMERCIAL_NOTICE)


def _tree(doc):
    """Yield parents before children. Keep translations relative to their real parent."""
    nodes = doc["nodes"]
    parents = {}
    for index, node in enumerate(nodes):
        for child in node.get("children", []):
            if type(child) is not int or not 0 <= child < len(nodes) or child in parents:
                raise ValueError("Invalid or repeated child in GLB hierarchy")
            parents[child] = index
    roots = [i for i in range(len(nodes)) if i not in parents]
    if doc.get("scenes"):
        scene = doc["scenes"][doc.get("scene", 0)]
        if sorted(scene.get("nodes", [])) != roots:
            raise ValueError("Only a single complete assembly scene is supported")
    pending = list(reversed(roots))
    seen = 0
    while pending:
        index = pending.pop()
        seen += 1
        yield nodes[index], nodes[parents[index]].get("name") if index in parents else None
        pending.extend(reversed(nodes[index].get("children", [])))
    if seen != len(nodes):
        raise ValueError("Cycle in GLB hierarchy")


def _read_glb_json(source):
    with source.open("rb") as file:
        header = file.read(20)
        if len(header) != 20:
            raise ValueError("Incomplete GLB")
        magic, version, total, size, kind = struct.unpack("<4sIII4s", header)
        if (
            magic != b"glTF"
            or version != 2
            or kind != b"JSON"
            or total != source.stat().st_size
            or size > total - 20 or size % 4
        ):
            raise ValueError("Expected a glTF 2.0 binary with a JSON chunk")
        return json.loads(file.read(size)), size


def _interchange_source(source, doc, size):
    """Preserve legacy metadata for the string-only UE asset.extras reader.

    Keep a reimportable copy only when needed. Never rewrite the delivered
    file, its manifest, or binary chunks. Each import owns a new folder.
    """
    asset = doc.get("asset") or {}
    extras = asset.get("extras") or {}
    if not isinstance(extras, dict) or all(isinstance(value, str) for value in extras.values()):
        return source
    flat = {
        k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        for k, v in extras.items()
    }
    sanitized = {**doc, "asset": {**asset, "extras": flat}}
    raw = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    raw += b" " * (-len(raw) % 4)
    total = source.stat().st_size - size + len(raw)
    header = struct.pack("<4sIII4s", b"glTF", 2, total, len(raw), b"JSON")
    project = Path(ue.Paths.convert_relative_path_to_full(ue.Paths.project_dir()))
    root = project / "SourceArt" / "AssetStudio"
    root.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(dir=root, prefix="glb_")) / source.name
    with source.open("rb") as src, target.open("xb") as dst:
        dst.write(header)
        dst.write(raw)
        src.seek(20 + size)
        shutil.copyfileobj(src, dst, length=1024 * 1024)
        if dst.tell() != total:
            raise ValueError("Incomplete GLB source copy")
    ue.log(f"Preserved GLB metadata for Interchange reimport in {target}")
    return target


def translations(source, paint=None, mesh_names=None, parents=None, *, doc=None):
    """Convert glTF Y-up metres into the frame used by UE Interchange."""
    if doc is None:
        doc, _ = _read_glb_json(source)
    log_licence_notice(source, doc)
    if any("uri" in item for key in ("buffers", "images") for item in doc.get(key, [])):
        raise ValueError("Use an embedded, standalone GLB")
    parts = {}
    names = set()
    used_meshes = set()
    for node, parent in _tree(doc):
        if "mesh" not in node or any(k in node for k in ("matrix", "rotation", "scale", "skin")):
            raise ValueError("Expected translation-only static mesh nodes")
        name = node.get("name", "")
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name) or name.casefold() in names:
            raise ValueError("Expected unique ASCII node names using letters, digits and underscores")
        x, y, z = node.get("translation", [0, 0, 0])
        if not all(math.isfinite(v) for v in (x, y, z)):
            raise ValueError("Invalid node translation")
        names.add(name.casefold())
        if parents is not None and parent is not None:
            parents[name] = parent
        index = node["mesh"]
        if (
            type(index) is not int or not 0 <= index < len(doc.get("meshes", []))
            or index in used_meshes
        ):
            raise ValueError("Expected one distinct mesh per node")
        used_meshes.add(index)
        if mesh_names is not None:
            # Interchange uses the mesh data-block name, which can differ
            # from its transform node (including Blender's numbered copies).
            raw = doc["meshes"][index].get("name") or name
            mesh_names[name] = re.sub(r"[^a-zA-Z0-9_]", "_", raw)
        parts[name] = [100 * x, 100 * z, 100 * y]
    if not parts or len(parts) != len(doc.get("meshes", [])):
        raise ValueError("Expected one mesh per node")
    if paint is not None:
        for mesh in doc["meshes"]:
            for primitive in mesh["primitives"]:
                if "COLOR_0" not in primitive["attributes"] or "material" not in primitive:
                    continue
                material = doc["materials"][primitive["material"]]
                if material.get("extras", {}).get(
                    "surfaceSource"
                ) == "inferred" and "baseColorTexture" not in material.get("pbrMetallicRoughness", {}):
                    paint.add(material["name"].replace(" ", "_"))
    return parts


def match_meshes(imported, mesh_names):
    """Return assets keyed by node, without relying on Interchange's import order."""
    if len(imported) != len(mesh_names):
        raise RuntimeError("Imported mesh count does not match GLB nodes")
    if len(imported) == 1:
        return {next(iter(mesh_names)): imported[0]}
    actual = {mesh.get_name().casefold(): mesh for mesh in imported}
    if len(actual) != len(imported):
        raise RuntimeError("Duplicate imported mesh names")
    candidates = []
    for mapping in (mesh_names, {name: name for name in mesh_names}):
        lookup = {node: raw.casefold() for node, raw in mapping.items()}
        if set(lookup.values()) == actual.keys() and lookup not in candidates:
            candidates.append(lookup)
    if len(candidates) != 1:
        raise RuntimeError("Imported mesh names cannot be uniquely mapped to GLB nodes")
    return {node: actual[key] for node, key in candidates[0].items()}


def save(asset):
    if not asset or not editor.save_loaded_asset(asset, False):
        raise RuntimeError(f"Could not save asset {asset}")


def enable_vertex_paint(meshes, paint, destination):
    """UE 5.8's untextured glTF material branch skips the vertex multiplier."""
    if not paint:
        return
    library = ue.MaterialEditingLibrary
    white = ue.load_asset("/Engine/EngineResources/WhiteSquareTexture")
    if not white:
        raise RuntimeError("Missing engine white texture for glTF vertex paint")
    seen = set()
    for mesh in meshes:
        for slot in range(len(mesh.get_editor_property("static_materials"))):
            material = mesh.get_material(slot)
            if not material or material.get_name() not in paint or material.get_path_name() in seen:
                continue
            path = material.get_path_name()
            if not path.startswith(destination + "/") or not isinstance(
                material, ue.MaterialInstanceConstant
            ):
                raise RuntimeError(f"Refusing to edit a non-local material instance {path}")
            # Switch first. Interchange exposes the texture parameter only on
            # the active branch. The white map leaves the original RGB intact.
            library.set_material_instance_static_switch_parameter_value(
                material, "bHasBaseColorTexture", True
            )
            library.set_material_instance_texture_parameter_value(material, "BaseColorTexture", white)
            library.update_material_instance(material)
            active = library.get_material_instance_static_switch_parameter_value(
                material, "bHasBaseColorTexture"
            )
            texture = library.get_material_instance_texture_parameter_value(material, "BaseColorTexture")
            if not active or not texture or texture.get_path_name() != white.get_path_name():
                raise RuntimeError(f"Vertex paint material was not activated for {path}")
            save(material)
            seen.add(path)
    if {path.rsplit(".", 1)[-1] for path in seen} != paint:
        raise RuntimeError("Could not resolve the vertex paint material slots")


def import_meshes(source, destination):
    # Duplicate in the new destination. Never edit engine or project defaults.
    ue.load_asset(ASSET_PIPELINE)
    ue.load_asset(GLTF_PIPELINE)
    pipeline = editor.duplicate_asset(ASSET_PIPELINE, destination + "/LocalPivotPipeline")
    if not pipeline:
        raise RuntimeError("Could not duplicate the Interchange GLB pipeline")
    # glTF already identifies normal textures by binding. UE's extra pixel
    # heuristic misclassifies blue albedo as normals, dropping sRGB and
    # compressing away the blue channel. Only change this local pipeline.
    materials = pipeline.get_editor_property("material_pipeline")
    textures = materials.get_editor_property("texture_pipeline")
    textures.set_editor_property("detect_normal_map_texture", False)
    properties = pipeline.get_editor_property("common_meshes_properties")
    properties.set_editor_property("bake_meshes", False)
    properties.set_editor_property("bake_pivot_meshes", False)
    mesh_pipeline = pipeline.get_editor_property("mesh_pipeline")
    mesh_pipeline.set_editor_property("build_nanite", False)
    # Preserve exported MikkTSpace tangents and normals from the GLB instead of recomputing them on import.
    for prop, val in (("recompute_normals", False), ("recompute_tangents", False), ("use_mikkt_space", True)):
        try:
            mesh_pipeline.set_editor_property(prop, val)
        except Exception:
            pass
    save(pipeline)
    if properties.bake_meshes or properties.bake_pivot_meshes:
        raise RuntimeError("Could not disable mesh baking")
    params = ue.ImportAssetParameters()
    params.set_editor_property("is_automated", True)
    params.set_editor_property("replace_existing", False)
    paths = [pipeline.get_path_name(), GLTF_PIPELINE + ".DefaultGLTFPipeline"]
    try:
        params.set_editor_property("override_pipelines", paths)
    except (TypeError, ValueError, RuntimeError):
        overrides = []
        for value in paths:
            ref = ue.SoftObjectPath()
            ref.import_text(value)
            overrides.append(ref)
        params.set_editor_property("override_pipelines", overrides)
    manager = ue.InterchangeManager.get_interchange_manager_scripted()
    data = manager.create_source_data(str(source))
    meshes = []
    for item in manager.import_asset(destination + "/Meshes", data, params):
        save(item)
        if isinstance(item, ue.StaticMesh):
            meshes.append(item)
    return meshes


def assemble(path, meshes, positions, parents):
    actor = blueprints.create_blueprint_asset_with_parent(path, ue.Actor)
    handles = subobjects.k2_gather_subobject_data_for_blueprint(actor)
    root = next((h for h in handles if library.is_default_scene_root(library.get_data(h))), handles[0])
    parts = {}
    for name in positions:
        mesh = meshes[name]
        parent = parts[parents[name]] if name in parents else root
        handle, reason = subobjects.add_new_subobject(
            ue.AddNewSubobjectParams(
                parent_handle=parent, new_class=ue.StaticMeshComponent, blueprint_context=actor
            )
        )
        if str(reason):
            raise RuntimeError(str(reason))
        subobjects.rename_subobject(handle, ue.Text("Part_" + name))
        parts[name] = handle
        component = library.get_object_for_blueprint(library.get_data(handle), actor)
        component.set_editor_property("static_mesh", mesh)
        component.set_editor_property("mobility", ue.ComponentMobility.MOVABLE)
        component.set_editor_property("relative_location", ue.Vector(*positions[name]))
    if not blueprints.compile_blueprint(actor):
        raise RuntimeError(f"Blueprint compilation failed for {path}")
    save(actor)
    return actor


def validate(actor, meshes, positions, parents):
    expected = {mesh.get_path_name(): name for name, mesh in meshes.items()}
    found = {}
    for handle in subobjects.k2_gather_subobject_data_for_blueprint(actor):
        item = library.get_object_for_blueprint(library.get_data(handle), actor)
        if not item or not isinstance(item, ue.StaticMeshComponent):
            continue
        mesh = item.get_editor_property("static_mesh")
        name = expected[mesh.get_path_name()]
        if name in parents:
            parent = library.get_parent_handle(library.get_data(handle))
            owner = library.get_object_for_blueprint(library.get_data(parent), actor)
            if (not isinstance(owner, ue.StaticMeshComponent)
                    or owner.get_editor_property("static_mesh") != meshes[parents[name]]):
                raise RuntimeError(f"Incorrect attachment for {name}")
        p = item.get_editor_property("relative_location")
        if (
            max(abs(a - b) for a, b in zip((p.x, p.y, p.z), positions[name])) > 0.0001
            or item.get_editor_property("mobility") != ue.ComponentMobility.MOVABLE
        ):
            raise RuntimeError(f"Invalid pivot or mobility for {name}")
        found[item.get_path_name()] = name
    if sorted(found.values()) != sorted(positions):
        raise RuntimeError("Assembly components differ from the source nodes")


def import_glb_as_blueprint(glb, destination):
    """Import an assembly GLB into an unused /Game folder and return its Actor Blueprint."""
    source = Path(glb).resolve()
    if not source.is_file() or source.suffix.lower() != ".glb":
        raise ValueError("Choose a local GLB")
    if not re.fullmatch(r"/Game/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+", destination):
        raise ValueError("Specify a new /Game/... content directory")
    if editor.does_directory_exist(destination) or editor.does_asset_exist(destination):
        raise FileExistsError(destination)
    paint = set()
    mesh_names = {}
    parents = {}
    doc, size = _read_glb_json(source)
    positions = translations(source, paint, mesh_names, parents, doc=doc)
    imported = import_meshes(_interchange_source(source, doc, size), destination)
    meshes = match_meshes(imported, mesh_names)
    enable_vertex_paint(imported, paint, destination)
    path = destination + "/BP_Assembly"
    actor = assemble(path, meshes, positions, parents)
    validate(actor, meshes, positions, parents)
    ue.log(f"Assembled {len(meshes)} movable component(s) in {path}")
    return actor


if __name__ == "__main__":
    glb = os.environ.get("PARTS_GLB")
    target = os.environ.get("PARTS_DEST")
    if not glb or not target:
        raise ValueError("Set PARTS_GLB to one GLB file and PARTS_DEST to a new /Game folder")
    import_glb_as_blueprint(glb, target)
