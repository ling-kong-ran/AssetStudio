"""Portable Godot 4 demo and reusable asset scene for a static, multi-LOD GLB."""

import json
from collections.abc import Sequence
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from . import godot_materials
from .i18n import SOURCE_LOCALE, tr, use_locale
from .presets.licence_mark import manifest_fields, report_line
from .workflow.edits import read_glb, write_glb_bytes


def extract_material_features(gltf: dict) -> list[dict]:
    """Extract structured glTF PBR material features for aligned engine mapping."""
    rows: list[dict] = []
    for idx, mat in enumerate(gltf.get("materials") or []):
        if not isinstance(mat, dict):
            continue
        pbr = mat.get("pbrMetallicRoughness") or {}
        exts = mat.get("extensions") or {}
        alpha_mode = str(mat.get("alphaMode") or "OPAQUE").upper()
        alpha_cutoff = float(mat.get("alphaCutoff", 0.5)) if alpha_mode == "MASK" else None
        double_sided = bool(mat.get("doubleSided", False))
        tr_ext = exts.get("KHR_materials_transmission")
        transmission = (
            float(tr_ext.get("transmissionFactor") or 0.0)
            if isinstance(tr_ext, dict) and (float(tr_ext.get("transmissionFactor") or 0.0) > 0.0 or "transmissionTexture" in tr_ext)
            else None
        )
        ior_ext = exts.get("KHR_materials_ior")
        ior = float(ior_ext["ior"]) if isinstance(ior_ext, dict) and "ior" in ior_ext else None
        vol_ext = exts.get("KHR_materials_volume")
        volume = (
            {
                "thicknessFactor": float(vol_ext.get("thicknessFactor") or 0.0),
                "attenuationDistance": float(vol_ext.get("attenuationDistance") or 0.0),
                "attenuationColor": list(vol_ext.get("attenuationColor") or [1.0, 1.0, 1.0]),
            }
            if isinstance(vol_ext, dict)
            else None
        )
        cc_ext = exts.get("KHR_materials_clearcoat")
        clearcoat = (
            {
                "factor": float(cc_ext.get("clearcoatFactor") or 0.0),
                "roughness": float(cc_ext.get("clearcoatRoughnessFactor") or 0.0),
            }
            if isinstance(cc_ext, dict)
            else None
        )
        sheen_ext = exts.get("KHR_materials_sheen")
        sheen = (
            {
                "colorFactor": list(sheen_ext.get("sheenColorFactor") or [0.0, 0.0, 0.0]),
                "roughnessFactor": float(sheen_ext.get("sheenRoughnessFactor") or 0.0),
            }
            if isinstance(sheen_ext, dict)
            else None
        )
        sss_raw = (
            exts.get("KHR_materials_subsurface")
            or exts.get("EXT_materials_subsurface")
            or ((mat.get("extras") or {}).get("subsurface") if isinstance(mat.get("extras"), dict) else None)
        )
        subsurface = dict(sss_raw) if isinstance(sss_raw, dict) else None
        rows.append({
            "index": idx,
            "name": str(mat.get("name") or f"Material_{idx}"),
            "alphaMode": alpha_mode,
            "alphaCutoff": alpha_cutoff,
            "doubleSided": double_sided,
            "roughness": float(pbr.get("roughnessFactor", 1.0)),
            "metallic": float(pbr.get("metallicFactor", 1.0)),
            "transmission": transmission,
            "ior": ior,
            "volume": volume,
            "clearcoat": clearcoat,
            "sheen": sheen,
            "subsurface": subsurface,
        })
    return rows


def engine_material_mapping(glb_path: Path) -> dict[str, list[dict]]:
    """Build aligned Unity / Unreal / Godot PBR material mappings from a glTF/GLB file."""
    from .motion_edit import _load_glb

    gltf = _load_glb(Path(glb_path)).gltf
    rows = extract_material_features(gltf)
    if not rows:
        return {}
    godot: list[dict] = []
    unity: list[dict] = []
    unreal: list[dict] = []
    for row in rows:
        mode = row["alphaMode"]
        cutoff = row["alphaCutoff"]
        two_sided = bool(row["doubleSided"])
        trans = row["transmission"]
        has_trans = trans is not None and trans > 0.0
        ior = row["ior"]
        vol = row["volume"]
        coat = row["clearcoat"]
        sheen = row["sheen"]
        sss = row["subsurface"]

        godot.append({
            "name": row["name"],
            "transparency": "ALPHA_SCISSOR" if mode == "MASK" else ("ALPHA" if (mode == "BLEND" or has_trans) else "DISABLED"),
            "alphaScissorThreshold": cutoff if mode == "MASK" else None,
            "cullMode": "cull_disabled" if two_sided else "cull_back",
            "doubleSided": two_sided,
            "transmission": trans,
            "ior": ior,
            "volume": vol,
            "clearcoat": coat,
            "sheen": sheen,
            "subsurface": sss,
        })
        unity.append({
            "name": row["name"],
            "surfaceType": "Transparent" if (mode == "BLEND" or has_trans) else "Opaque",
            "alphaClip": mode == "MASK",
            "alphaCutoff": cutoff if mode == "MASK" else None,
            "cullMode": "Off" if two_sided else "Back",
            "twoSided": two_sided,
            "transmission": trans,
            "ior": ior,
            "volume": vol,
            "clearcoat": coat,
            "sheen": sheen,
            "subsurface": sss,
        })
        shading_model = (
            "ClearCoat" if coat and coat.get("factor", 0.0) > 0.0
            else "Subsurface" if sss
            else "Cloth" if sheen
            else "DefaultLit"
        )
        unreal.append({
            "name": row["name"],
            "blendMode": "BLEND_Masked" if mode == "MASK" else ("BLEND_Translucent" if (mode == "BLEND" or has_trans) else "BLEND_Opaque"),
            "opacityMaskClipValue": cutoff if mode == "MASK" else None,
            "twoSided": two_sided,
            "shadingModel": shading_model,
            "transmission": trans,
            "ior": ior,
            "volume": vol,
            "clearcoat": coat,
            "sheen": sheen,
            "subsurface": sss,
        })
    return {"godot": godot, "unity": unity, "unreal": unreal}


def _safe_material_mapping(glb_path: Path) -> dict[str, list[dict]]:
    if not glb_path.is_file():
        return {}
    return engine_material_mapping(glb_path)


def bind_render_nodes(paths, document, *, omitted_at_distance=()):
    """Record all visible geometry, independently of the physics piece budget."""
    import numpy as np

    from .delivery_audit import _instances
    from .store import inspect_glb_document

    if len(paths) != 3:
        raise ValueError("A render manifest requires all three levels")
    levels = []
    omitted = set(omitted_at_distance)
    for level, path in enumerate(paths):
        gltf = inspect_glb_document(path)
        nodes = gltf["nodes"]
        rows = {}
        for index, node, world, parent in _instances(gltf):
            name = node.get("name")
            if not name or name in rows:
                raise ValueError("Expected distinct named render nodes")
            rows[name] = {
                "nodeIndex": index, "name": name, "matrix": world.T.flatten().tolist(),
                "parent": nodes[parent].get("name") if parent is not None else None,
            }
        absent = omitted if level == 2 else set()
        if not rows or (levels and (not absent <= levels[0].keys() or rows.keys() != levels[0].keys() - absent)):
            raise ValueError("Render node inventory changes across levels")
        levels.append(rows)
    out = []
    for name, base in levels[0].items():
        indices = [base["nodeIndex"]]
        for level, peers in enumerate(levels[1:], 1):
            if level == 2 and name in omitted:
                indices.append(None)
                continue
            if (peers[name]["parent"] != base["parent"]
                    or not np.allclose(base["matrix"], peers[name]["matrix"], atol=1e-5, rtol=0)):
                raise ValueError(f"Render node hierarchy or pivot changed for {name}")
            indices.append(peers[name]["nodeIndex"])
        out.append({**base, "lodNodes": indices})
    for hull in document["colliders"]:
        name = hull.get("part") or hull["name"]
        row = levels[0].get(name)
        if (not row or hull["nodeIndex"] != row["nodeIndex"]
                or not np.allclose(hull["matrix"], row["matrix"], atol=1e-5, rtol=0)):
            raise ValueError(f"Collision owner or pivot changed for {name}")
    return {**document, "renderNodes": out}


_ATLAS_GD = '''# The native StandardMaterial uses one UV set for base and normal.
# Keep the embedded GLB intact. Capture the per-surface contract before
# material import and rebind the atlas explicitly on the generated shader.
class AtlasImport extends GLTFDocumentExtension:
    func _import_preflight(state: GLTFState, _extensions: PackedStringArray) -> Error:
        var contracts := {}
        var materials = state.get_json().get("materials", [])
        for k in materials.size():
            var mat: Dictionary = materials[k]
            var pbr: Dictionary = mat.get("pbrMetallicRoughness", {})
            var base: Dictionary = pbr.get("baseColorTexture", {})
            var normal: Dictionary = mat.get("normalTexture", {})
            var packed: Dictionary = pbr.get("metallicRoughnessTexture", {})
            var ao: Dictionary = mat.get("occlusionTexture", {})
            var ext: Dictionary = mat.get("extensions", {})
            var optical := {}
            if (mat.get("extras", {}).has("studioTile") and ext.has("KHR_materials_transmission")
                and str(mat.get("alphaMode", "OPAQUE")) == "OPAQUE"):
                # The mobile material path has no transmitted-light pass.
                # Approximate it once, on the import copy, for every LOD.
                var rgba: Array = pbr.get("baseColorFactor", [1., 1., 1., 1.])
                var through := float(ext.KHR_materials_transmission.get("transmissionFactor", 0.))
                if through > 0.:
                    var volume: Dictionary = ext.get("KHR_materials_volume", {})
                    var thickness: Dictionary = volume.get("thicknessTexture", {})
                    if (thickness.has("index") and int(thickness.get("texCoord", 0)) == 1
                        and float(volume.get("attenuationDistance", 0.)) > 0.
                        and float(volume.get("thicknessFactor", 0.)) > 0.):
                        optical = volume.duplicate(true)
                    pbr.baseColorFactor = [rgba[0], rgba[1], rgba[2], 1. - clampf(through, 0., 1.)]
                    mat.alphaMode = "BLEND"
                    ext.erase("KHR_materials_transmission")
                    ext.erase("KHR_materials_volume")
            var baked: bool = (int(base.get("texCoord", 0)) in [0,1] and int(normal.get("texCoord", 0)) == 1
                          and int(packed.get("texCoord", 0)) == 1 and int(ao.get("texCoord", 0)) == 1
                          and ao.get("index") == packed.get("index"))
            var distant: bool = (not optical.is_empty() and ao.is_empty() and int(base.get("texCoord", 0)) == 0
                            and int(normal.get("texCoord", 0)) == 0 and int(packed.get("texCoord", 0)) == 0)
            if (mat.get("extras", {}).has("studioTile") and (baked or distant) and base.has("index")
                and normal.has("index") and packed.has("index")):
                contracts[k] = mat.duplicate(true)
                contracts[k]["optical"] = optical
                base.texCoord = 0
                normal.texCoord = 0
                packed.texCoord = 0
                if baked:
                    ao.texCoord = 0
        state.set_additional_data("AssetStudioAtlas", contracts)
        return OK

var _atlas_shaders := {}

func _atlas_surface(state: GLTFState, description: Dictionary) -> ShaderMaterial:
    var pbr = description.pbrMetallicRoughness
    var tint = pbr.get("baseColorFactor", [1., 1., 1., 1.])
    var glow = description.get("emissiveFactor", [0., 0., 0.])
    var extensions = description.get("extensions", {})
    var strength = extensions.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.)
    var alpha_mode := str(description.get("alphaMode", "OPAQUE"))
    var blend := alpha_mode == "BLEND"
    var cutout := alpha_mode == "MASK"
    var double_sided := bool(description.get("doubleSided", false))
    var projected := int(pbr.baseColorTexture.get("texCoord", 0)) == 1
    var optical: Dictionary = description.optical
    var distant := int(description.normalTexture.get("texCoord", 0)) == 0
    var variant := int(blend) + 2 * int(projected) + 4 * int(distant) + 8 * int(not optical.is_empty()) + 16 * int(cutout) + 32 * int(double_sided)
    if not _atlas_shaders.has(variant):
        var source := """shader_type spatial;
uniform sampler2D base_map : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D normal_map : hint_normal, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D orm_map : filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec4 tint;
uniform vec3 glow;
uniform float normal_scale;
uniform float ao_strength;
uniform float metal;
uniform float rough;
uniform vec2 coat;
void fragment() {
    vec4 base = texture(base_map, UV) * COLOR * tint;
    vec3 orm = texture(orm_map, UV2).rgb;
    ALBEDO = base.rgb;
    ROUGHNESS = clamp(rough * orm.g, 0., 1.);
    METALLIC = clamp(metal * orm.b, 0., 1.);
    AO = mix(1., orm.r, ao_strength);
    NORMAL_MAP = texture(normal_map, UV2).rgb;
    NORMAL_MAP_DEPTH = normal_scale;
    CLEARCOAT = coat.x;
    CLEARCOAT_ROUGHNESS = coat.y;
    EMISSION = glow;
"""
        if double_sided:
            source = source.replace("shader_type spatial;", "shader_type spatial;\nrender_mode cull_disabled;")
        if projected:
            source = source.replace("texture(base_map, UV)", "texture(base_map, UV2)")
            source = source.replace("repeat_enable;", "repeat_disable;")
        if distant:
            # Only the optical path uses UV2 on a simplified mesh.
            source = source.replace("texture(orm_map, UV2)", "texture(orm_map, UV)")
            source = source.replace("texture(normal_map, UV2)", "texture(normal_map, UV)")
            source = source.replace("repeat_disable;", "repeat_enable;")
        if cutout:
            source = source.replace("void fragment() {", "uniform float alpha_cutoff;\nvoid fragment() {")
            source += "    ALPHA = base.a;\n    ALPHA_SCISSOR_THRESHOLD = alpha_cutoff;\n"
        elif not optical.is_empty():
            var filtering := "filter_linear" if distant else "filter_linear_mipmap"
            source = source.replace("void fragment() {", """
uniform sampler2D thickness_map : %s, repeat_disable;
uniform vec3 attenuation_color;
uniform float optical_depth;
void fragment() {""" % filtering)
            # Beer-Lambert absorption of the transmitted fraction. A single
            # blend channel cannot reproduce chromatic refraction.
            source += """
    float depth = texture(thickness_map, UV2).g * optical_depth;
    vec3 transmitted = pow(max(attenuation_color, vec3(0.00001)), vec3(depth));
    float through = 1.0 - base.a;
    ALPHA = 1.0 - through * dot(transmitted, vec3(0.2126, 0.7152, 0.0722));
    ALBEDO = base.rgb * mix(vec3(1.0), transmitted, through);
"""
        elif blend:
            source += "    ALPHA = base.a;"
        var shader := Shader.new()
        shader.code = source + "}"
        _atlas_shaders[variant] = shader
    var mat := ShaderMaterial.new()
    mat.shader = _atlas_shaders[variant]
    mat.resource_name = description.get("name", "")
    var slots := {"base_map":pbr.baseColorTexture, "normal_map":description.normalTexture,
                  "orm_map":pbr.metallicRoughnessTexture}
    if not optical.is_empty():
        slots["thickness_map"] = optical.thicknessTexture
        var color = optical.get("attenuationColor", [1., 1., 1.])
        mat.set_shader_parameter("attenuation_color", Vector3(color[0], color[1], color[2]))
        mat.set_shader_parameter("optical_depth", float(optical.thicknessFactor) / float(optical.attenuationDistance))
    var textures = state.get_json().textures
    for key in slots:
        var tex_index := int(slots[key].index)
        var image := state.get_images()[int(textures[tex_index].source)]
        if image == null:
            return null
        mat.set_shader_parameter(key, image)
    mat.set_shader_parameter("tint", Vector4(tint[0], tint[1], tint[2], tint[3]))
    mat.set_shader_parameter("glow", Vector3(glow[0], glow[1], glow[2]) * float(strength))
    mat.set_shader_parameter("metal", float(pbr.get("metallicFactor", 1.)))
    mat.set_shader_parameter("rough", float(pbr.get("roughnessFactor", 1.)))
    var lacquer = extensions.get("KHR_materials_clearcoat", {})
    mat.set_shader_parameter("coat", Vector2(float(lacquer.get("clearcoatFactor", 0.)),
                                              float(lacquer.get("clearcoatRoughnessFactor", 0.))))
    if cutout:
        mat.set_shader_parameter("alpha_cutoff", float(description.get("alphaCutoff", 0.5)))
    mat.set_shader_parameter("normal_scale", float(description.normalTexture.get("scale", 1.)))
    mat.set_shader_parameter("ao_strength", 0. if distant else float(description.occlusionTexture.get("strength", 1.)))
    return mat
'''


_COMPONENT = """extends Node3D
""" + _ATLAS_GD + """

@export var automatic_lod := true
@export var distance_in_lengths := Vector2(4.0, 10.0)
@export var collisions := true

var parts: Array[MeshInstance3D] = []
var levels: Array = []
var active_lod := -1
var bounds := AABB()

func _part(index: int, state: GLTFState, instances: Dictionary) -> Node3D:
    if index < 0:
        return self
    if instances.has(index):
        return instances[index]
    var entry := state.get_nodes()[index]
    var parent := _part(entry.parent, state, instances)
    var node: Node3D = MeshInstance3D.new() if entry.mesh >= 0 else Node3D.new()
    node.name = entry.resource_name
    node.transform = entry.xform
    parent.add_child(node, true)
    instances[index] = node
    return node

func _ready():
    var folder: String = get_script().resource_path.get_base_dir()
    var data = JSON.parse_string(FileAccess.get_file_as_string(folder.path_join("colliders.json")))
    if not data is Dictionary:
        push_error("Missing collider data")
        return
    # A single rigid collider can serve many independent render nodes.
    var visual_nodes: Array = data.get("renderNodes", data.colliders)
    var instances := {}
    for i in range(3):
        var path := folder.path_join("lod%d.glb" % i)
        var doc := GLTFDocument.new()
        var state := GLTFState.new()
        var atlas := AtlasImport.new()
        if data.has("renderNodes"):
            GLTFDocument.register_gltf_document_extension(atlas, true)
        # 8: with the tangents that bumps need, where the file has none. The name of this number is there in the editor only.
        var imported := doc.append_from_file(path, state, 8)
        if data.has("renderNodes"):
            GLTFDocument.unregister_gltf_document_extension(atlas)
        if imported != OK:
            push_error("Cannot load " + path)
            return
        var meshes: Array[Mesh] = []
        var contracts = state.get_additional_data("AssetStudioAtlas") if data.has("renderNodes") else {}
        if not contracts is Dictionary:
            push_error("Missing material bindings")
            return
        var materials := {}
        var seen_nodes := {}
        for item in visual_nodes:
            # A deliberate distant omission still occupies its slot in parts.
            if i == 2 and item.has("lodNodes") and item.lodNodes[i] == null:
                meshes.append(null)
                continue
            # Resolve the static scene by node index, including non-mesh parents.
            var index := int(item.lodNodes[i] if item.has("lodNodes") else item.nodeIndex)
            if seen_nodes.has(index):
                continue
            seen_nodes[index] = true
            if index < 0 or index >= state.get_nodes().size() or state.get_nodes()[index].mesh < 0:
                push_error("Unknown render node %s in LOD%s" % [index, i])
                return
            var entry := state.get_nodes()[index]
            var mesh := state.get_meshes()[entry.mesh].mesh.get_mesh()
            if mesh == null:
                push_error("Missing mesh for node %s" % index)
                return
            # GLTFState bypasses the scene importer. Apply linear COLOR_0 on
            # the surfaces that actually provide it, including distant LODs.
            for surface in mesh.get_surface_count():
                if not contracts.is_empty():
                    var prim = state.get_json().meshes[entry.mesh].primitives[surface]
                    var material_id := int(prim.get("material", -1))
                    if contracts.has(material_id):
                        var required := Mesh.ARRAY_FORMAT_TEX_UV | Mesh.ARRAY_FORMAT_TEX_UV2 | Mesh.ARRAY_FORMAT_TANGENT
                        if (mesh.surface_get_format(surface) & required) != required:
                            push_error("Missing atlas UV or tangents on %s" % item.name)
                            return
                        if not materials.has(material_id):
                            materials[material_id] = _atlas_surface(state, contracts[material_id])
                        if materials[material_id] == null:
                            push_error("Missing atlas map on %s" % item.name)
                            return
                        mesh.surface_set_material(surface, materials[material_id])
                        continue
                var material := mesh.surface_get_material(surface) as BaseMaterial3D
                if material:
                    var raw_prim = state.get_json().meshes[entry.mesh].primitives[surface]
                    var raw_mid := int(raw_prim.get("material", -1))
                    if raw_mid >= 0 and raw_mid < state.get_json().get("materials", []).size():
                        var raw_mat: Dictionary = state.get_json().materials[raw_mid]
                        if str(raw_mat.get("alphaMode", "OPAQUE")) == "MASK":
                            material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
                            material.alpha_scissor_threshold = float(raw_mat.get("alphaCutoff", 0.5))
                        if bool(raw_mat.get("doubleSided", false)):
                            material.cull_mode = BaseMaterial3D.CULL_DISABLED
                    if (mesh.surface_get_format(surface) & Mesh.ARRAY_FORMAT_COLOR) != 0:
                        material.vertex_color_use_as_albedo = true
                        material.vertex_color_is_srgb = false
                    # Pictures that Godot would lay elsewhere: the package of such a model has a script for them.
                    var said = state.get_json().materials[raw_mid].get("extras") if raw_mid >= 0 else null
                    if said is Dictionary and said.has("PLACES"):
                        if not materials.has(raw_mid):
                            var surfaces = load(folder.path_join("surface.gd"))
                            if surfaces == null:
                                push_error("Missing surface.gd beside asset.gd")
                                return
                            materials[raw_mid] = surfaces.made(material, state.get_json().materials[raw_mid])
                        mesh.surface_set_material(surface, materials[raw_mid])
            meshes.append(mesh)
            if i == 0:
                var part := _part(index, state, instances) as MeshInstance3D
                part.mesh = mesh
                var box: AABB = global_transform.affine_inverse() * part.global_transform * part.get_aabb()
                bounds = bounds.merge(box) if parts.size() > 0 else box
                parts.append(part)
        if i == 0 and collisions:
            for hull in data.colliders:
                var owner_index := int(hull.nodeIndex)
                if not instances.get(owner_index) is MeshInstance3D:
                    push_error("Unknown collision owner %s" % owner_index)
                    return
                _attach_shape(instances[owner_index], hull.points)
        levels.append(meshes)
    set_lod(0)

func _attach_shape(part: MeshInstance3D, points: Array):
    var positions := PackedVector3Array()
    for p in points:
        positions.append(Vector3(p[0], p[1], p[2]))
    var hull := ConvexPolygonShape3D.new()
    hull.points = positions
    var shape := CollisionShape3D.new()
    shape.shape = hull
    var body: StaticBody3D = null
    for child in part.get_children():
        if child is StaticBody3D:
            body = child
            break
    if body == null:
        body = StaticBody3D.new()
        part.add_child(body)
    body.add_child(shape)

func set_lod(index: int):
    if index == active_lod or index < 0 or index >= levels.size():
        return
    for i in parts.size():
        parts[i].mesh = levels[index][i]
    active_lod = index

func _process(_delta: float):
    if not automatic_lod or levels.size() != 3:
        return
    var camera := get_viewport().get_camera_3d()
    if camera:
        var size := (bounds.size * global_transform.basis.get_scale().abs()).max_axis_index()
        var length_m := bounds.size[size] * absf(global_transform.basis.get_scale()[size])
        var dist := camera.global_position.distance_to(to_global(bounds.get_center())) / maxf(0.00001, length_m)
        set_lod(int(dist > distance_in_lengths.x) + int(dist > distance_in_lengths.y))
""".replace("PLACES", godot_materials.SAID)

_DEMO = """extends Node3D

@onready var asset = $Asset
var camera := Camera3D.new()
var yaw := 0.82
var elevation := 0.53
var zoom := 1.75

func _ready():
    add_child(camera)
    camera.current = true
    camera.fov = 43
    var world := WorldEnvironment.new()
    var env := Environment.new()
    env.background_mode = Environment.BG_COLOR
    env.background_color = Color("242932")
    env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    env.ambient_light_color = Color("e2ecff")
    env.ambient_light_energy = 0.88
    env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
    env.sky = Sky.new()
    env.sky.sky_material = ProceduralSkyMaterial.new()
    world.environment = env
    add_child(world)
    for angle in [Vector3(-42, 28, 0), Vector3(-28, -140, 0)]:
        var key := DirectionalLight3D.new()
        add_child(key)
        key.rotation_degrees = angle
        key.light_energy = 1.35 if angle.y > 0 else 0.75
    _frame()

func _frame():
    var span: float = maxf(0.0001, asset.bounds.size[asset.bounds.size.max_axis_index()])
    var center: Vector3 = asset.bounds.get_center()
    camera.near = 0.005 * span
    camera.far = 100.0 * span
    camera.position = center + Vector3(sin(yaw) * cos(elevation), sin(elevation), cos(yaw) * cos(elevation)) * span * zoom
    camera.look_at(center)

func _unhandled_input(event):
    if event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_LEFT:
        yaw -= event.relative.x * 0.008
        elevation = clampf(elevation + event.relative.y * 0.008, -1.53, 1.53)
    elif event is InputEventMouseButton and event.pressed:
        if event.button_index == MOUSE_BUTTON_WHEEL_UP:
            zoom = maxf(0.68, zoom * 0.85)
        if event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
            zoom = minf(30.0, zoom / 0.85)
    else:
        return
    _frame()
"""

def _tangent_guide_note() -> str:
    return tr(
        "\n法线与切线约定：GLB 已导出三角化后的 MikkTSpace 切线与 OpenGL (+Y) 法线贴图（数据贴图为线性非色彩空间；"
        "Unreal 贴图包使用 DirectX -Y 法线）。在 Unity、Unreal、Godot 导入时请保留/导入原始法线与切线，不要重新计算切线；"
        "多套贴图模型按材质槽分别绑定对应贴图集。\n"
    )


def _readme(jointed: bool) -> str:
    """The Godot project's README, in the language of the request that builds the bundle."""
    note = _tangent_guide_note()
    if jointed:
        return tr("""Open project.godot in Godot 4 and run the main scene. Drag to orbit and scroll to change distance.
For a game, keep asset.tscn, asset.gd, colliders.json and all three GLBs together. Instance asset.tscn.
The script reads the raw .glb and .json files at runtime. Include these raw files when exporting a game.
Automatic LOD uses camera distance divided by the longest side. Override distance_in_lengths in the inspector
or disable automatic_lod and call set_lod(0), set_lod(1) or set_lod(2).
Collision shapes approximate each original mesh by one convex hull. Disable collisions for a custom body.
For other engines import lod0.glb, lod1.glb and lod2.glb separately. Collider points are node-local glTF
coordinates in metres, with world matrices in column-major order. Preserve the original pivots.
joints.json lists the moving parts in glTF world coordinates (+Y up, metres, degrees, right-hand rule).
On load asset.gd parents each part under its joint parent and keeps its world pose. Call get_joint_names(),
get_joint(name) for type, axis, origin and range, and set_joint(name, value) with degrees for hinge and spin
or metres for slide. Values are clamped to range. Spin is unbounded. reset_joints() restores the modelled pose.
LODs and collision shapes follow the parts. Jointed parts use AnimatableBody3D. set_joint overwrites the
local transform of that part. The demo shows one slider per joint. Verified headless with Godot 4.7.
""") + note
    return tr("""Open project.godot in Godot 4 and run the main scene. Drag to orbit and scroll to change distance.
For a game, keep asset.tscn, asset.gd, colliders.json and all three GLBs together. Instance asset.tscn.
The script reads the raw .glb and .json files at runtime. Include these raw files when exporting a game.
Automatic LOD uses camera distance divided by the longest side. Override distance_in_lengths in the inspector
or disable automatic_lod and call set_lod(0), set_lod(1) or set_lod(2). Local transforms stay editable.
Collision shapes approximate each original mesh by one convex hull. Disable collisions for a custom body.
For other engines import lod0.glb, lod1.glb and lod2.glb separately. Collider points are node-local glTF
coordinates in metres, with world matrices in column-major order. Preserve the original pivots.
""") + note


# The constants below hold the Chinese-source wording (the default language) for assets and tests that compare it.
# Bundles are written with _readme() and the guides' functions when they are built, in the requester's language.
with use_locale(SOURCE_LOCALE):
    _README = _readme(False)
    _README_JOINTED = _readme(True)


_FILES = {
    "project.godot": """config_version=5

[application]
config/name="AssetStudio Preview"
run/main_scene="res://main.tscn"

[rendering]
renderer/rendering_method="gl_compatibility"
renderer/rendering_method.mobile="gl_compatibility"
""",
    "asset.gd": _COMPONENT,
    "main.gd": _DEMO,
    "asset.tscn": """[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="asset.gd" id="1"]

[node name="Asset" type="Node3D"]
script = ExtResource("1")
""",
    "main.tscn": """[gd_scene load_steps=3 format=3]

[ext_resource type="Script" path="main.gd" id="1"]
[ext_resource type="PackedScene" path="asset.tscn" id="2"]

[node name="Preview" type="Node3D"]
script = ExtResource("1")

[node name="Asset" parent="." instance=ExtResource("2")]
""",
    "README.txt": _README,
}


_JOINTS = """
var joints := {}
var _poses := {}

# Listed parts move with their parent chain, so their colliders become kinematic. A pose is
# rest_local * frame^-1 * motion * frame, with frame the rest pose in asset space (glTF world).
func _load_joints(folder: String, visual_nodes: Array):
    var path := folder.path_join("joints.json")
    var data = JSON.parse_string(FileAccess.get_file_as_string(path)) if FileAccess.file_exists(path) else null
    if not data is Dictionary or not data.get("joints") is Array:
        return
    var named := {}
    var seen_idx := {}
    var pi := 0
    for item in visual_nodes:
        var idx := int(item.nodeIndex)
        if seen_idx.has(idx):
            continue
        seen_idx[idx] = true
        if pi < parts.size():
            named[str(item.get("part", item.name))] = parts[pi]
            pi += 1
    for item in data.joints:
        if not named.has(item.name) or (item.get("parent") != null and not named.has(item.parent)):
            push_error("joints.json names a part that is not in colliders.json: %s" % item.name)
            return
    var frames := {}
    for item in data.joints:
        var part: Node3D = named[item.name]
        frames[item.name] = global_transform.affine_inverse() * part.global_transform
        for child in part.get_children():
            if child is StaticBody3D and not child is AnimatableBody3D:
                var body := AnimatableBody3D.new()
                body.sync_to_physics = false
                child.replace_by(body)
                child.free()
    for item in data.joints:
        if item.get("parent") != null:
            if named[item.name].get_parent() != named[item.parent]:
                named[item.name].reparent(named[item.parent], true)
    for item in data.joints:
        var info := {"type": item.type, "parent": item.get("parent"), "verified": item.get("verified", true), "value": 0.0}
        if item.type != "fixed":
            var origin = item.get("origin")
            info.axis = Vector3(item.axis[0], item.axis[1], item.axis[2]).normalized()
            info.origin = Vector3(origin[0], origin[1], origin[2]) if origin is Array else frames[item.name].origin
        for key in ["range", "declaredRange"]:
            if item.has(key):
                info[key] = Vector2(item[key][0], item[key][1])
        var part: Node3D = named[item.name]
        joints[item.name] = info
        _poses[item.name] = [part, part.transform * frames[item.name].affine_inverse(), frames[item.name]]

func get_joint_names() -> PackedStringArray:
    return PackedStringArray(joints.keys())

func get_joint(joint: String) -> Dictionary:
    return joints.get(joint, {}).duplicate()

# Degrees for hinge and spin, metres for slide. Returns the value actually applied.
func set_joint(joint: String, value: float) -> float:
    var info: Dictionary = joints.get(joint, {})
    if info.is_empty() or info.type == "fixed":
        return 0.0
    if info.has("range"):
        value = clampf(value, info.range.x, info.range.y)
    var motion := Transform3D(Basis(), info.axis * value)
    if info.type != "slide":
        var turn := Basis(info.axis, deg_to_rad(value))
        motion = Transform3D(turn, info.origin - turn * info.origin)
    var pose: Array = _poses[joint]
    pose[0].transform = pose[1] * motion * pose[2]
    info.value = value
    return value

func reset_joints():
    for joint in joints:
        set_joint(joint, 0.0)
"""

_DEMO_JOINTS = """
var sliders := {}
var framed := AABB()

# The camera frames everything the parts sweep, so an opened lid or door stays in view. Each joint is
# sampled across its range with the others at rest, plus all joints at their low and at their high ends.
func _swept_bounds() -> AABB:
    var box: AABB = asset.bounds
    var poses := [{}, {}]
    for joint in asset.get_joint_names():
        var info: Dictionary = asset.get_joint(joint)
        if info.type == "fixed":
            continue
        var limits: Vector2 = info.get("range", Vector2(0, 360))
        poses[0][joint] = limits.x
        poses[1][joint] = limits.y
        for i in 9:
            poses.append({joint: lerpf(limits.x, limits.y, i / 8.0)})
    for pose in poses:
        asset.reset_joints()
        for joint in pose:
            asset.set_joint(joint, pose[joint])
        for part in asset.parts:
            box = box.merge(asset.global_transform.affine_inverse() * part.global_transform * part.get_aabb())
    asset.reset_joints()
    return box

func _joint_text(joint: String, value: float) -> String:
    return "%s  %.3f m" % [joint, value] if asset.get_joint(joint).type == "slide" else "%s  %.1f°" % [joint, value]

# Controls stop mouse events, so dragging a slider never reaches the orbit handler.
func _joint_sliders():
    framed = _swept_bounds()
    var list := VBoxContainer.new()
    for joint in asset.get_joint_names():
        var info: Dictionary = asset.get_joint(joint)
        if info.type == "fixed":
            continue
        var limits: Vector2 = info.get("range", Vector2(-180, 180))
        var label := Label.new()
        label.text = _joint_text(joint, 0.0)
        var slider := HSlider.new()
        slider.min_value = limits.x
        slider.max_value = limits.y
        slider.step = (limits.y - limits.x) / 1000.0
        slider.value = 0.0
        slider.custom_minimum_size.x = 240
        slider.value_changed.connect(func(value): label.text = _joint_text(joint, asset.set_joint(joint, value)))
        list.add_child(label)
        list.add_child(slider)
        sliders[joint] = slider
    if sliders.is_empty():
        return
    var panel := PanelContainer.new()
    panel.position = Vector2(12, 12)
    panel.add_child(list)
    var layer := CanvasLayer.new()
    layer.add_child(panel)
    add_child(layer)
"""


def _insert(text: str, anchor: str, extra: str) -> str:
    assert text.count(anchor) == 1, anchor
    return text.replace(anchor, extra + anchor)


def _swap(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


# Assets without joints keep the exact files above.
_JOINT_FILES = {
    **_FILES,
    "asset.gd": _insert(_COMPONENT, "    set_lod(0)\n", "    _load_joints(folder, visual_nodes)\n") + _JOINTS,
    # Sliders and the swept bounds come before the first _frame(), which then frames them. A swept volume is far
    # from cubic, so the distance follows its diagonal: at the default zoom its bounding sphere fills the 43° view.
    "main.gd": _swap(_swap(
        _insert(_DEMO, "    _frame()\n\nfunc _frame():", "    _joint_sliders()\n"),
        "asset.bounds.size[asset.bounds.size.max_axis_index()]", "framed.size.length() * 0.8"),
        "asset.bounds.get_center()", "framed.get_center()") + _DEMO_JOINTS,
    "README.txt": _README_JOINTED,
}


def _laid_out(glb: Path) -> bytes | None:
    """A level that says how its pictures lie, where Godot would lay them elsewhere. For materials of the studio's tiles asset.gd has a shader."""
    doc = read_glb(glb)
    tiles = [index for index, row in enumerate(doc.gltf.get("materials", [])) if isinstance(row.get("extras"), dict) and "studioTile" in row["extras"]]
    laid_out = godot_materials.laid_out(doc, tiles)
    return laid_out and write_glb_bytes(laid_out)


def bundle_project(folder: Path, output: Path, *, account_code: str | None = None):
    """Zip only the published files. Do not include absolute paths or input images."""
    fields = manifest_fields(account_code=account_code)
    jointed = (folder / "joints.json").is_file()
    mat_map = _safe_material_mapping(folder / "lod0.glb")
    manifest_text = json.dumps(
        {
            "schemaVersion": 1,
            "target": "godot",
            **fields,
            **({"materialMapping": mat_map["godot"]} if mat_map.get("godot") else {}),
        },
        ensure_ascii=False,
        indent=2,
    )
    levels = {name: _laid_out(folder / name) for name in ("lod0.glb", "lod1.glb", "lod2.glb")}
    makes = {file.name: file.read_text(encoding="utf-8") for file in godot_materials.files() if file.name in godot_materials.MAKES} if any(levels.values()) else {}
    more = [tr("请把 {files} 和 asset.gd 放在一起：这个模型有些贴图，Godot 自己摆不对位置，要靠它们摆好。", files="、".join(makes))] if makes else []
    readme_text = "\n\n".join([_readme(jointed).rstrip("\n"), *more, report_line()]) + "\n"
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        files = {**(_JOINT_FILES if jointed else _FILES), **makes, "README.txt": readme_text, "manifest.json": manifest_text}
        for name, content in files.items():
            (folder / name).write_text(content, encoding="utf-8")
            archive.writestr(name, content)
        for name in (*levels, "colliders.json", *("joints.json",) * jointed):
            if content := levels.get(name):
                archive.writestr(name, content)
            else:
                archive.write(folder / name, name)


def _engine_guide(jointed: bool) -> str:
    """README.txt of the engine package, translated when the package is built (not at import)."""
    note = _tangent_guide_note()
    if jointed:
        return tr("""AssetStudio · 分件模型导入

Model 目录含三档 GLB、局部凸包点和 joints.json。各节点可独立变换，未绑定骨骼。
joints.json 列出活动部件：hinge 限位转动，spin 不限圈数，slide 限位平移，fixed 随父件。
坐标为静止姿态的 glTF 世界坐标（+Y 向上，右手系，米），角度为度，绕 axis 按右手定则为正。
range 为无碰撞范围，部件随 parent 一起运动。verified 为 false 表示未完成碰撞检查。
请在编辑器里检查贴图、尺寸和碰撞。凸包可能遮住通孔。脚本不会自行运行。
Godot 工程包会读取 joints.json，已用 Godot 4.7 无界面测试核对姿态、碰撞与 LOD。

Unity 6000.3 · glTFast 6.21.0 · 已验证内置渲染管线、预制体和关节
1. 安装 com.unity.cloud.gltfast 并启用 Physics 模块。
2. 将 Unity/Assets/Editor/AssetStudioPrefab.cs 放入工程 Assets/Editor，
   将 Unity/Assets/AssetStudio/AssetStudioJoint.cs 放入 Editor 以外的目录，仅需安装一次。
3. 将整个 Model 文件夹复制到 Assets 下的新位置，可以重命名文件夹。保留内部文件名。
4. 等待导入结束，右键模型文件夹，选择 AssetStudio → Build game prefab。
   也可在 Editor 中调用 AssetStudioTools.AssetStudioPrefab.Build("Assets/Model")。
   生成的预制体含 LODGroup、分件轴心和凸碰撞。再次执行会创建新目录。
5. 部件按 parent 挂到父件下，活动部件带 AssetStudioJoint 组件。在 Inspector 拖动 Value 或在代码中设置 Value，
   编辑模式下即时更新。数值与 joints.json 一致，超出 range 会截断。组件已换算 glTFast 的 X 轴镜像。

Unreal Engine 5.8 · 静态导入已验证 5.8.3 的 Interchange 与 Python Editor Script Plugin
1. 启用上述插件。在 UE 编辑器的 Python 控制台运行下面一行，替换两个路径。
   import runpy; runpy.run_path(r"D:/Export/Unreal/import_parts.py")["import_glb_as_blueprint"](r"D:/Export/Model/lod0.glb", "/Game/NewModel")
2. 也可在运行 PythonScript 命令前设置 PARTS_GLB 和 PARTS_DEST。目标必须是未使用的 /Game 子目录。
3. 使用生成的 BP_Assembly。脚本保留局部轴心，将组件设为 Movable，关闭导入时的网格烘焙与 Nanite。
   每次导入一档。请分别导入远景档或在 UE 中配置 LOD。碰撞由引擎生成，未使用 colliders.json。
4. 脚本保留 GLB 层级和局部轴心。请按 joints.json 的轴、原点和范围在蓝图里驱动部件，将坐标换成 UE 厘米。
   旧文件含结构化元数据时，脚本会在 SourceArt/AssetStudio 中保存一份可重新导入的副本。

仅支持 AssetStudio 输出的纯平移网格层级。请先在开发工程内检查，再用于发布。
""") + note
    return tr("""AssetStudio · 静态模型导入

Model 目录含三档 GLB 和局部凸包点。各节点可独立变换，未绑定骨骼或运动约束。
请在编辑器里检查贴图、尺寸和碰撞。凸包可能遮住通孔。脚本不会自行运行。

Unity 6000.3 · 已验证官方 glTFast 6.21.0 和内置渲染管线
1. 安装 com.unity.cloud.gltfast 并启用 Physics 模块。
2. 将 Unity/Assets/Editor/AssetStudioPrefab.cs 放入工程 Assets/Editor，仅需安装一次。
3. 将整个 Model 文件夹复制到 Assets 下的新位置，可以重命名文件夹。保留内部文件名。
4. 等待导入结束，右键模型文件夹，选择 AssetStudio → Build game prefab。
   也可在 Editor 中调用 AssetStudioTools.AssetStudioPrefab.Build("Assets/Model")。
   生成的预制体含 LODGroup、分件轴心和凸碰撞。再次执行会创建新目录。

Unreal Engine 5.8 · 已验证 5.8.3 的 Interchange 与 Python Editor Script Plugin
1. 启用上述插件。在 UE 编辑器的 Python 控制台运行下面一行，替换两个路径。
   import runpy; runpy.run_path(r"D:/Export/Unreal/import_parts.py")["import_glb_as_blueprint"](r"D:/Export/Model/lod0.glb", "/Game/NewModel")
2. 也可在运行 PythonScript 命令前设置 PARTS_GLB 和 PARTS_DEST。目标必须是未使用的 /Game 子目录。
3. 使用生成的 BP_Assembly。脚本保留局部轴心，将组件设为 Movable，关闭导入时的网格烘焙与 Nanite。
   每次导入一档。请分别导入远景档或在 UE 中配置 LOD。碰撞由引擎生成，未使用 colliders.json。

适用范围为 AssetStudio 输出的独立静态节点与平移。请先在开发工程内检查，再用于发布。
""") + note


with use_locale(SOURCE_LOCALE):
    _ENGINE_GUIDE = _engine_guide(False)
    _JOINT_ENGINE_GUIDE = _engine_guide(True)


def fbx_guide(dressed: bool) -> str:
    """`dressed`: the FBX has its materials beside it."""
    return (
        "FBX/lod0.fbx is the alternative LOD0 mesh for this engine. "
        "Use Model/ for the full GLB LOD chain, colliders and joint declarations. "
    ) + (
        "Its materials lie beside it and are found by the settings of the FBX: copy the whole FBX folder into the project."
        if dressed else
        "When rebuilding materials, multiply base color by vertex color where present. "
        "FBX cannot represent every glTF material binding. Check the normal map UV set and "
        "connect occlusion separately from the GLB material."
    )


def bundle_engines(
    folder: Path, output: Path, *, account_code: str | None = None, fbx: Path | None = None,
    fbx_engine: str | None = None, fbx_sha256: str | None = None, fbx_beside: Sequence[Path] = (),
) -> bool:
    """Create a portable package without copying any user machine paths. `fbx_beside`: files below the folder of the FBX that belong to it."""
    from .publish import bridge_scripts

    fields = manifest_fields(account_code=account_code)
    root = bridge_scripts()
    jointed = (folder / "joints.json").is_file()
    scripts = {
        "Unity/Assets/Editor/AssetStudioPrefab.cs": root / "unity/AssetStudioPrefab.cs",
        "Unreal/import_parts.py": root / "unreal/import_parts.py",
    }
    if jointed:
        scripts["Unity/Assets/AssetStudio/AssetStudioJoint.cs"] = root / "unity/AssetStudioJoint.cs"
    if not all(file.is_file() for file in scripts.values()):
        return False
    if fbx is not None:
        if fbx_engine not in ("unity", "unreal") or not fbx_sha256:
            raise ValueError("FBX requires a verified engine and checksum")
        fields["fbx"] = {"path": "FBX/lod0.fbx", "engine": fbx_engine, "sha256": fbx_sha256}
    mat_map = _safe_material_mapping(folder / "lod0.glb")
    manifest_text = json.dumps(
        {
            "schemaVersion": 1,
            "target": "engines",
            **fields,
            **({"materialMapping": mat_map} if mat_map else {}),
        },
        ensure_ascii=False,
        indent=2,
    )
    readme_text = _engine_guide(jointed).rstrip("\n") + "\n\n" + report_line() + "\n"
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        if fbx is not None:
            from hashlib import sha256
            from zipfile import ZIP_STORED, ZipInfo
            digest = sha256()
            item = ZipInfo("FBX/lod0.fbx")
            item.compress_type = ZIP_STORED
            with fbx.open("rb") as src, archive.open(item, "w") as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    digest.update(chunk)
                    dst.write(chunk)
            if digest.hexdigest() != fbx_sha256:
                raise ValueError("FBX changed during packaging")
            readme_text += f"\n{fbx_engine.upper()} · {fbx_guide(bool(fbx_beside))}\n"
            for file in fbx_beside:
                archive.write(file, f"FBX/{file.relative_to(fbx.parent).as_posix()}")
        archive.writestr("README.txt", readme_text)
        archive.writestr("manifest.json", manifest_text)
        archive.writestr("Model/manifest.json", manifest_text)
        for name, file in scripts.items():
            archive.write(file, name)
        for name in ("lod0.glb", "lod1.glb", "lod2.glb", "colliders.json", *("joints.json",) * jointed):
            archive.write(folder / name, f"Model/{name}")
    return True
