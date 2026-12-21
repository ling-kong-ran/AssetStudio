"""UE 5.8 Editor import for material-atlas surface effects. Builds StaticMeshes,
master materials deduplicated by blend/cull state, MaterialInstanceConstants,
DA_SurfaceClip and BP_Effect (AAssetStudioSurfaceEffect)."""

import json
import math
import struct
from pathlib import Path

import unreal as u

root = Path(__file__).resolve().parent
data = json.loads((root / "motion.json").read_text("utf8"))
if data.get("licence") == "non-commercial":
    u.log("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).")
ed = u.get_editor_subsystem(u.EditorAssetSubsystem)
sm_ed = u.get_editor_subsystem(u.StaticMeshEditorSubsystem)
tools = u.AssetToolsHelpers.get_asset_tools()
lib = u.MaterialEditingLibrary

VECTOR_LAYER_FIELDS = (
    ("LeadAccent", "leadAccent"),
    ("EchoAccent", "echoAccent"),
    ("AccentColor", "accentColor"),
    ("Gesture", "gesture"),
    ("Glaze", "glaze"),
    ("StageLight", "stageLight"),
    ("BodyProfile", "bodyProfile"),
    ("ElasticPose", "elasticPose"),
    ("PulseCurve", "pulseCurve"),
    ("PulseTarget", "pulseTarget"),
    ("PulseAction", "pulseAction"),
    ("ImpulseA", "impulseA"),
    ("ImpulseB", "impulseB"),
    ("ClockA", "clockA"),
    ("ClockB", "clockB"),
)


def save(asset):
    if not ed.save_loaded_asset(asset, False):
        raise RuntimeError("Cannot save " + asset.get_path_name())


def _state(mode):
    return (
        "add" if mode in {2, 4, 7, 8} else "mix",
        "back" if mode in {3, 10} else "disabled",
    )


def import_texture(path, filename, *, linear=False, exr=False, nearest=False, no_mips=False):
    task = u.AssetImportTask()
    task.filename = str(root / filename)
    task.destination_path = path
    task.automated = True
    task.save = True
    tools.import_asset_tasks([task])
    asset_name = Path(filename).stem
    tex = ed.load_asset(path + "/" + asset_name)
    if not tex:
        raise RuntimeError("Missing texture " + filename)
    tex.set_editor_property("address_x", u.TextureAddress.TA_CLAMP)
    tex.set_editor_property("address_y", u.TextureAddress.TA_CLAMP)
    if exr:
        tex.set_editor_property("compression_settings", u.TextureCompressionSettings.TC_HDR)
        tex.set_editor_property("compression_none", True)
        tex.set_editor_property("srgb", False)
        tex.set_editor_property("mip_gen_settings", u.TextureMipGenSettings.TMGS_NO_MIPMAPS)
        tex.set_editor_property("filter", u.TextureFilter.TF_NEAREST)
        tex.set_editor_property("never_stream", True)
    elif linear:
        tex.set_editor_property("compression_settings", u.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP)
        tex.set_editor_property("srgb", False)
        if no_mips:
            tex.set_editor_property("mip_gen_settings", u.TextureMipGenSettings.TMGS_NO_MIPMAPS)
        tex.set_editor_property("filter", u.TextureFilter.TF_NEAREST if nearest else u.TextureFilter.TF_BILINEAR)
        tex.set_editor_property("never_stream", True)
    else:
        tex.set_editor_property("srgb", True)
        tex.set_editor_property("compression_none", True)
    save(tex)
    return tex


def build_mesh(path, layer):
    raw = (root / (layer["id"] + ".bytes")).read_bytes()
    n = int(layer["vertices"])
    idx_count = int(layer["indices"])
    w = int(layer["w"])
    uv_end = n * 8
    idx_end = uv_end + idx_count * 4
    uvs = struct.unpack_from("<" + "f" * (n * 2), raw, 0)
    indices = struct.unpack_from("<" + "I" * idx_count, raw, uv_end)
    pos0_bytes = raw[idx_end : idx_end + n * 8]
    pos0 = struct.unpack("<" + "e" * (n * 4), pos0_bytes)
    scale_cm = max(0.01, float(data.get("radius", 1.0))) * 100.0

    desc = u.StaticMesh.create_static_mesh_description()
    pg = desc.create_polygon_group()
    desc.set_polygon_group_material_slot_name(pg, "Surface")
    verts = []
    vis = []
    for i in range(n):
        vid = desc.create_vertex()
        px, py, pz = pos0[4 * i], pos0[4 * i + 1], pos0[4 * i + 2]
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
            px = py = pz = 0.0
        # Studio (x, y, z) -> UE (-z, x, y) * cm. Tiny deterministic jitter keeps rest triangles non-degenerate.
        jx = ((i % 7) - 3) * 0.002
        jy = (((i // 7) % 7) - 3) * 0.002
        jz = (((i // 49) % 7) - 3) * 0.002
        desc.set_vertex_position(vid, u.Vector(-pz * scale_cm + jx, px * scale_cm + jy, py * scale_cm + jz))
        vi = desc.create_vertex_instance(vid)
        desc.set_vertex_instance_uv(vi, u.Vector2D(uvs[2 * i], uvs[2 * i + 1]), 0)
        verts.append(vid)
        vis.append(vi)

    for j in range(0, idx_count, 3):
        i0, i1, i2 = indices[j], indices[j + 1], indices[j + 2]
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        # Reverse winding (i0, i2, i1) to match the Studio->UE handedness reflection.
        desc.create_triangle(pg, [vis[i0], vis[i2], vis[i1]])

    mesh = ed.duplicate_asset("/Engine/BasicShapes/Plane", path + "/SM_" + layer["id"])
    if not mesh:
        raise RuntimeError("Cannot duplicate base static mesh for " + layer["id"])
    settings = sm_ed.get_lod_build_settings(mesh, 0)
    settings.set_editor_property("remove_degenerates", False)
    settings.set_editor_property("use_full_precision_u_vs", True)
    settings.set_editor_property("recompute_normals", False)
    settings.set_editor_property("recompute_tangents", False)
    sm_ed.set_lod_build_settings(mesh, 0, settings)
    mesh.build_from_static_mesh_descriptions([desc], build_simple_collision=False, fast_build=True)
    while sm_ed.get_num_uv_channels(mesh, 0) < 2:
        sm_ed.add_uv_channel(mesh, 0)
    desc2 = mesh.get_static_mesh_description(0)
    for i in range(n):
        desc2.set_vertex_instance_uv(vis[i], u.Vector2D(float(i % w), float(i // w)), 1)
    mesh.build_from_static_mesh_descriptions([desc2], build_simple_collision=False, fast_build=True)
    mesh.set_editor_property("positive_bounds_extension", u.Vector(2400.0, 2400.0, 2400.0))
    mesh.set_editor_property("negative_bounds_extension", u.Vector(2400.0, 2400.0, 2400.0))
    save(mesh)
    return mesh


def build_master_material(path, name, blend, cull, atlas_tex, thickness_tex, sample_pos_tex, sample_state_tex, vs_code, ps_code):
    mat = tools.create_asset(name, path, u.Material, u.MaterialFactoryNew())
    mat.set_editor_property(
        "blend_mode",
        u.BlendMode.BLEND_ADDITIVE if blend == "add" else u.BlendMode.BLEND_TRANSLUCENT,
    )
    mat.set_editor_property("shading_model", u.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property("two_sided", cull != "back")
    mat.set_editor_property("num_customized_uvs", 3)
    lib.set_base_material_usage(mat, u.MaterialUsage.MATUSAGE_NIAGARA_MESH_PARTICLES, True)

    def node(cls, x, y, **props):
        n = lib.create_material_expression(mat, cls, x, y)
        for k, v in props.items():
            n.set_editor_property(k, v)
        return n

    def link(a, pin, b, slot):
        if not lib.connect_material_expressions(a, pin, b, slot):
            raise RuntimeError("Material input missing " + slot)

    # Shared material parameters
    params_vec = {}
    vec_defaults = {
        "Anim": (0.0, 1.0, 0.0, 0.0),
        "State": (0.0, 0.0, 1.0, 0.0),
        "Field": (1.0, 0.0, 0.0, 0.0),
        "Config": (1.0, 1.0, 0.0, 0.0),
        "Timing": (1.0, 0.0, 0.0, -1.0),
        "Ember": (1.0, 1.0, 1.0, 0.0),
        "Hue": (1.0, 1.0, 1.0, 0.0),
        "Tint": (1.0, 1.0, 1.0, 1.0),
        "LeadAccent": (0.5, 0.5, 0.1, 0.1),
        "EchoAccent": (0.5, 0.5, 0.1, 0.1),
        "AccentColor": (1.0, 1.0, 1.0, 0.0),
        "Gesture": (0.86, 1.0, 0.65, 0.65),
        "Glaze": (0.0, 0.0, 0.0, 0.0),
        "StageLight": (0.0, 0.0, 0.0, 0.0),
        "BodyProfile": (0.0, 0.0, 0.0, 0.0),
        "ElasticPose": (0.0, 0.0, 0.0, 0.0),
        "PulseCurve": (0.0, 0.0, 0.0, 0.0),
        "PulseTarget": (0.0, 0.0, 0.0, 0.0),
        "PulseAction": (0.0, 1.0, 0.0, 0.0),
        "ImpulseA": (0.0, 0.0, 0.0, 0.0),
        "ImpulseB": (0.0, 0.0, 0.0, 0.0),
        "ClockA": (0.0, 0.0, 0.0, 0.0),
        "ClockB": (0.0, 0.0, 0.0, 0.0),
    }
    y = -1200
    for pname, rgba in vec_defaults.items():
        params_vec[pname] = node(
            u.MaterialExpressionVectorParameter,
            -1600,
            y,
            parameter_name=pname,
            default_value=u.LinearColor(*rgba),
        )
        y += 90

    params_scalar = {}
    scalar_defaults = {
        "TexH": 1.0,
        "Radius": 1.0,
        "HasThickness": 0.0,
        "MarchSteps": 40.0,
        "UseNiagaraClock": 0.0,
        "LocalSeconds": 0.0,
    }
    for pname, val in scalar_defaults.items():
        params_scalar[pname] = node(
            u.MaterialExpressionScalarParameter,
            -1600,
            y,
            parameter_name=pname,
            default_value=val,
        )
        y += 70

    tex_positions = node(u.MaterialExpressionTextureObjectParameter, -1600, y, parameter_name="Positions", texture=sample_pos_tex)
    tex_states = node(u.MaterialExpressionTextureObjectParameter, -1600, y + 90, parameter_name="States", texture=sample_state_tex)
    tex_atlas = node(u.MaterialExpressionTextureObjectParameter, -1600, y + 180, parameter_name="Atlas", texture=atlas_tex)
    tex_thick = node(u.MaterialExpressionTextureObjectParameter, -1600, y + 270, parameter_name="ThicknessMap", texture=thickness_tex or atlas_tex)

    # Vertex Shader Custom node (WPO + CustomizedUV1/2)
    vs_names = [
        "VidXY", "RestLocalPos", "Positions", "States", "Anim", "State",
        "Config", "Timing", "TexH", "Radius", "UseNiagaraClock", "LocalSeconds",
    ]
    vs = node(u.MaterialExpressionCustom, -600, -900)
    vs.set_editor_property("description", "VS_Surface")
    vs_inputs = [u.CustomInput() for _ in vs_names]
    for arg, key in zip(vs_inputs, vs_names):
        arg.set_editor_property("input_name", key)
    vs.set_editor_property("inputs", vs_inputs)
    vs.set_editor_property("output_type", u.CustomMaterialOutputType.CMOT_FLOAT3)
    out_xy = u.CustomOutput()
    out_xy.set_editor_property("output_name", "AttrXY")
    out_xy.set_editor_property("output_type", u.CustomMaterialOutputType.CMOT_FLOAT2)
    out_zw = u.CustomOutput()
    out_zw.set_editor_property("output_name", "AttrZW")
    out_zw.set_editor_property("output_type", u.CustomMaterialOutputType.CMOT_FLOAT2)
    vs.set_editor_property("additional_outputs", [out_xy, out_zw])
    vs.set_editor_property("code", vs_code)

    uv0 = node(u.MaterialExpressionTextureCoordinate, -1100, -1100, coordinate_index=0)
    uv1 = node(u.MaterialExpressionTextureCoordinate, -1100, -1020, coordinate_index=1)
    uv2 = node(u.MaterialExpressionTextureCoordinate, -1100, -940, coordinate_index=2)

    rest_world = node(
        u.MaterialExpressionWorldPosition,
        -1250,
        -840,
        world_position_shader_offset=u.WorldPositionIncludedOffsets.WPT_EXCLUDE_ALL_SHADER_OFFSETS,
    )
    rest_local = node(
        u.MaterialExpressionTransformPosition,
        -1000,
        -840,
        transform_source_type=u.MaterialPositionTransformSource.TRANSFORMPOSSOURCE_WORLD,
        transform_type=u.MaterialPositionTransformSource.TRANSFORMPOSSOURCE_LOCAL,
    )
    link(rest_world, "", rest_local, "")
    link(uv1, "", vs, "VidXY")
    link(rest_local, "", vs, "RestLocalPos")
    link(tex_positions, "", vs, "Positions")
    link(tex_states, "", vs, "States")
    for key in ("Anim", "State", "Config", "Timing"):
        link(params_vec[key], "RGBA", vs, key)
    for key in ("TexH", "Radius", "UseNiagaraClock", "LocalSeconds"):
        link(params_scalar[key], "", vs, key)

    wpo_world = node(
        u.MaterialExpressionTransform,
        -250,
        -900,
        transform_source_type=u.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
        transform_type=u.MaterialVectorCoordTransform.TRANSFORM_WORLD,
    )
    link(vs, "", wpo_world, "")

    # Pixel Shader Custom node (Surface.hlsl)
    ps_names = [
        "Atlas", "ThicknessMap", "ST", "AttrXY", "AttrZW", "WorldPos", "CameraPos", "LocalView",
        "Anim", "State", "Field", "Config", "Timing", "Ember", "Hue", "Tint",
        "LeadAccent", "EchoAccent", "AccentColor", "Gesture", "Glaze", "StageLight",
        "BodyProfile", "ElasticPose", "PulseCurve", "PulseTarget", "PulseAction",
        "ImpulseA", "ImpulseB", "ClockA", "ClockB",
        "HasThickness", "MarchSteps", "UseNiagaraClock", "LocalSeconds",
    ]
    ps = node(u.MaterialExpressionCustom, -500, 100)
    ps.set_editor_property("description", "PS_Surface")
    ps_inputs = [u.CustomInput() for _ in ps_names]
    for arg, key in zip(ps_inputs, ps_names):
        arg.set_editor_property("input_name", key)
    ps.set_editor_property("inputs", ps_inputs)
    ps.set_editor_property("output_type", u.CustomMaterialOutputType.CMOT_FLOAT4)
    ps.set_editor_property("code", ps_code)

    world_pos = node(u.MaterialExpressionWorldPosition, -1100, -200)
    cam_pos = node(u.MaterialExpressionCameraPositionWS, -1100, -120)
    cam_vec = node(u.MaterialExpressionCameraVectorWS, -1350, -40)
    neg_view = node(u.MaterialExpressionMultiply, -1150, -40)
    link(cam_vec, "", neg_view, "A")
    neg_view.set_editor_property("const_b", -1.0)
    local_view = node(
        u.MaterialExpressionTransform,
        -950,
        -40,
        transform_source_type=u.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD,
        transform_type=u.MaterialVectorCoordTransform.TRANSFORM_LOCAL,
    )
    link(neg_view, "", local_view, "")

    link(tex_atlas, "", ps, "Atlas")
    link(tex_thick, "", ps, "ThicknessMap")
    link(uv0, "", ps, "ST")
    link(uv1, "", ps, "AttrXY")
    link(uv2, "", ps, "AttrZW")
    link(world_pos, "", ps, "WorldPos")
    link(cam_pos, "", ps, "CameraPos")
    link(local_view, "", ps, "LocalView")
    for key in vec_defaults:
        link(params_vec[key], "RGBA", ps, key)
    for key in ("HasThickness", "MarchSteps", "UseNiagaraClock", "LocalSeconds"):
        link(params_scalar[key], "", ps, key)

    rgb = node(u.MaterialExpressionComponentMask, -150, 40, r=True, g=True, b=True, a=False)
    alpha = node(u.MaterialExpressionComponentMask, -150, 180, r=False, g=False, b=False, a=True)
    link(ps, "", rgb, "")
    link(ps, "", alpha, "")

    ok = (
        lib.connect_material_property(rgb, "", u.MaterialProperty.MP_EMISSIVE_COLOR)
        and lib.connect_material_property(alpha, "", u.MaterialProperty.MP_OPACITY)
        and lib.connect_material_property(wpo_world, "", u.MaterialProperty.MP_WORLD_POSITION_OFFSET)
        and lib.connect_material_property(uv0, "", u.MaterialProperty.MP_CUSTOMIZED_UVS0)
        and lib.connect_material_property(vs, "AttrXY", u.MaterialProperty.MP_CUSTOMIZED_UVS1)
        and lib.connect_material_property(vs, "AttrZW", u.MaterialProperty.MP_CUSTOMIZED_UVS2)
    )
    if not ok:
        raise RuntimeError("Incomplete surface material " + name)
    lib.recompile_material(mat)
    save(mat)
    return mat


def configure_instance(mic, master, layer, atlas_tex, thickness_tex, pos_tex, state_tex, *, use_niagara_clock=False):
    lib.set_material_instance_parent(mic, master)
    lib.set_material_instance_texture_parameter_value(mic, "Atlas", atlas_tex)
    if thickness_tex is not None:
        lib.set_material_instance_texture_parameter_value(mic, "ThicknessMap", thickness_tex)
    lib.set_material_instance_texture_parameter_value(mic, "Positions", pos_tex)
    lib.set_material_instance_texture_parameter_value(mic, "States", state_tex)

    angle = float(data.get("angle", 0.0))
    lib.set_material_instance_vector_parameter_value(
        mic, "Field", u.LinearColor(math.cos(angle), math.sin(angle), float(data.get("elongation", 0.0)), float(layer["shaped"]))
    )
    lib.set_material_instance_vector_parameter_value(
        mic, "Config", u.LinearColor(float(layer["rows"]), float(layer["w"]), float(layer["mode"]), float(layer["drawIn"]))
    )
    lib.set_material_instance_vector_parameter_value(
        mic, "Timing", u.LinearColor(float(data["frames"]), float(layer["start"]), float(layer["end"]), float(data.get("event", -1)))
    )
    lib.set_material_instance_vector_parameter_value(
        mic, "Anim", u.LinearColor(0.0, float(data.get("intensity", 1.0)), 0.0, 0.0)
    )
    lib.set_material_instance_vector_parameter_value(
        mic, "State", u.LinearColor(0.0, float(data["looped"]), float(layer["luminous"]), float(layer["rig"]))
    )
    lib.set_material_instance_vector_parameter_value(mic, "Hue", u.LinearColor(*layer["hue"], 0.0))
    lib.set_material_instance_vector_parameter_value(mic, "Ember", u.LinearColor(*data["ember"], 0.0))
    lib.set_material_instance_vector_parameter_value(mic, "Tint", u.LinearColor(1.0, 1.0, 1.0, 1.0))
    for param, key in VECTOR_LAYER_FIELDS:
        v = layer[key]
        lib.set_material_instance_vector_parameter_value(mic, param, u.LinearColor(v[0], v[1], v[2], v[3]))

    lib.set_material_instance_scalar_parameter_value(mic, "TexH", float(layer["h"]))
    lib.set_material_instance_scalar_parameter_value(mic, "Radius", float(data.get("radius", 1.0)))
    lib.set_material_instance_scalar_parameter_value(mic, "HasThickness", 1.0 if thickness_tex is not None else 0.0)
    lib.set_material_instance_scalar_parameter_value(mic, "MarchSteps", 40.0)
    lib.set_material_instance_scalar_parameter_value(mic, "UseNiagaraClock", 1.0 if use_niagara_clock else 0.0)
    lib.set_material_instance_scalar_parameter_value(mic, "LocalSeconds", 0.0)
    lib.update_material_instance(mic)
    save(mic)
    return mic


def build():
    if not hasattr(u, "AssetStudioSurfaceEffect"):
        raise RuntimeError("Install and compile the AssetStudioVFX plugin first. See README.txt.")
    base = "/Game/AssetStudio/" + root.name
    path = base
    edition = 1
    while ed.does_directory_exist(path):
        edition += 1
        path = base + "_" + str(edition)

    atlas_tex = import_texture(path, "atlas.png", linear=False)
    thickness_tex = import_texture(path, "thickness.png", linear=True, no_mips=True) if (root / "thickness.png").is_file() else None
    vs_code = (root / "VS_Surface.hlsl").read_text("utf8")
    ps_code = (root / "Surface.hlsl").read_text("utf8")

    masters = {}
    entries = []
    for layer in data["layers"]:
        lid = layer["id"]
        pos_tex = import_texture(path, f"{lid}_pos.exr", exr=True)
        state_tex = import_texture(path, f"{lid}_state.exr", exr=True)
        mesh = build_mesh(path, layer)
        key = _state(int(layer["mode"]))
        if key not in masters:
            mname = f"M_Surface_{key[0]}_{key[1]}"
            masters[key] = build_master_material(
                path, mname, key[0], key[1], atlas_tex, thickness_tex, pos_tex, state_tex, vs_code, ps_code
            )
        mic = tools.create_asset("M_" + lid, path, u.MaterialInstanceConstant, u.MaterialInstanceConstantFactoryNew())
        configure_instance(mic, masters[key], layer, atlas_tex, thickness_tex, pos_tex, state_tex, use_niagara_clock=False)
        mesh.set_material(0, mic)
        save(mesh)

        entry = u.AssetStudioSurfaceLayer()
        entry.set_editor_property("id", lid)
        entry.set_editor_property("static_mesh", mesh)
        entry.set_editor_property("material", mic)
        entry.set_editor_property("start_frame", int(layer["start"]))
        entry.set_editor_property("end_frame", int(layer["end"]))
        entry.set_editor_property("order", int(layer["order"]))
        entry.set_editor_property("mode", int(layer["mode"]))
        entry.set_editor_property("lod_tier", int(layer.get("lodTier", 0)))
        entry.set_editor_property("rig", int(layer["rig"]))
        entry.set_editor_property("luminous", float(layer["luminous"]))
        entries.append(entry)

    factory = u.DataAssetFactory()
    factory.set_editor_property("data_asset_class", u.AssetStudioSurfaceClip)
    clip = tools.create_asset("DA_SurfaceClip", path, u.AssetStudioSurfaceClip, factory)
    clip.set_editor_property("frames", int(data["frames"]))
    clip.set_editor_property("loop", bool(data["looped"]))
    clip.set_editor_property("event_frame", int(data.get("event", -1)))
    clip.set_editor_property("radius", float(data["radius"]))
    clip.set_editor_property("intensity", float(data["intensity"]))
    clip.set_editor_property("layers", entries)
    save(clip)

    actor_factory = u.BlueprintFactory()
    actor_factory.set_editor_property("parent_class", u.AssetStudioSurfaceEffect)
    blueprint = tools.create_asset("BP_Effect", path, u.Blueprint, actor_factory)
    defaults = u.get_default_object(blueprint.generated_class())
    defaults.set_editor_property("clip", clip)
    defaults.set_editor_property("radius", float(data["radius"]))
    defaults.set_editor_property("intensity", float(data["intensity"]))
    save(blueprint)
    u.log("AssetStudio surface effect saved " + blueprint.get_path_name())
    return blueprint


effect = build()
