"""UE 5.8 Editor import. The generated Blueprint only needs the runtime plugin."""

import json
from pathlib import Path

import unreal as u

root = Path(__file__).resolve().parent
data = json.loads((root / "motion.json").read_text("utf8"))
if data.get("licence") == "non-commercial":
    u.log("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).")
ed = u.get_editor_subsystem(u.EditorAssetSubsystem)
tools = u.AssetToolsHelpers.get_asset_tools()
lib = u.MaterialEditingLibrary


def save(asset):
    if not ed.save_loaded_asset(asset, False):
        raise RuntimeError("Cannot save " + asset.get_path_name())


def material(path, layer, sprite=None, name=None, kind="quad", color=None):
    """kind: quad (instanced, per-instance shell fade and end-on disc), glow, ribbon."""
    sprite = sprite or layer["sprite"]
    task = u.AssetImportTask()
    task.filename = str(root / (sprite + ".png"))
    task.destination_path = path
    task.automated = True
    task.save = True
    tools.import_asset_tasks([task])
    tex = ed.load_asset(path + "/" + sprite)
    if not tex:
        raise RuntimeError("Missing sprite " + sprite)
    cells = kind == "quad" and layer.get("cells")
    if cells:
        tex.set_editor_property("mip_gen_settings", u.TextureMipGenSettings.TMGS_NO_MIPMAPS)
        save(tex)
    mat = tools.create_asset(
        name or "M_" + layer["id"], path, u.Material, u.MaterialFactoryNew()
    )
    # Embers, sparks and flash add their light, as in the workshop.
    mat.set_editor_property(
        "blend_mode", u.BlendMode.BLEND_ADDITIVE if layer.get("additive") else u.BlendMode.BLEND_TRANSLUCENT
    )
    mat.set_editor_property("shading_model", u.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property("two_sided", True)
    lib.set_base_material_usage(mat, u.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)

    def node(cls, x, y):
        return lib.create_material_expression(mat, cls, x, y)

    def link(a, pin, b, slot):
        if not lib.connect_material_expressions(a, pin, b, slot):
            raise RuntimeError("Material input missing " + slot)

    sample = node(u.MaterialExpressionTextureSample, -780, 100)
    sample.set_editor_property("texture", tex)
    if cells:
        uv = node(u.MaterialExpressionTextureCoordinate, -1300, 40)
        cell = node(u.MaterialExpressionScalarParameter, -1300, 260)
        cell.set_editor_property("parameter_name", "Cell")
        coords = node(u.MaterialExpressionCustom, -1040, 120)
        args = [u.CustomInput(), u.CustomInput()]
        for arg, key in zip(args, ["UV", "FrameIndex"]):
            arg.set_editor_property("input_name", key)
        coords.set_editor_property("inputs", args)
        coords.set_editor_property("output_type", u.CustomMaterialOutputType.CMOT_FLOAT2)
        coords.set_editor_property(
            "code",
            "return (UV+float2(fmod(FrameIndex,4.0),floor(FrameIndex/4.0)))*0.25;",
        )
        link(uv, "", coords, "UV")
        link(cell, "", coords, "FrameIndex")
        link(coords, "", sample, "UVs")

    color = node(u.MaterialExpressionConstant3Vector, -780, -140)
    color.set_editor_property("constant", u.LinearColor(*(color or layer["color"]), 1.0))
    base = node(u.MaterialExpressionMultiply, -535, -100)
    link(sample, "RGB", base, "A")
    link(color, "", base, "B")
    tint = node(u.MaterialExpressionVectorParameter, -540, -320)
    tint.set_editor_property("parameter_name", "Tint")
    tint.set_editor_property("default_value", u.LinearColor(1, 1, 1, 1))
    rgb = node(u.MaterialExpressionMultiply, -270, -160)
    link(base, "", rgb, "A")
    link(tint, "", rgb, "B")
    opacity = node(u.MaterialExpressionScalarParameter, -550, 335)
    opacity.set_editor_property("parameter_name", "Opacity")
    opacity.set_editor_property("default_value", 1.0)
    alpha = node(u.MaterialExpressionMultiply, -270, 150)
    link(sample, "A", alpha, "A")
    link(opacity, "", alpha, "B")
    if kind != "glow":
        # Layer forms (src/vfxFlow.ts, src/vfxForms.ts). Quads: per-instance shell fade
        # (custom data 0) and the round section of an axial quad seen end-on (data 1).
        # Ribbons: the white-hot core of the strip.
        hue = node(u.MaterialExpressionConstant3Vector, -540, -480)
        hue.set_editor_property("constant", u.LinearColor(*layer.get("tint", layer["color"]), 1.0))
        hue_tint = node(u.MaterialExpressionMultiply, -300, -460)
        link(hue, "", hue_tint, "A")
        link(tint, "", hue_tint, "B")
        form = node(u.MaterialExpressionCustom, -60, 0)
        names = ["RGB", "A", "UV", "Fade", "EndOn", "Hue", "Opacity", "White"]
        args = [u.CustomInput() for _ in names]
        for arg, key in zip(args, names):
            arg.set_editor_property("input_name", key)
        form.set_editor_property("inputs", args)
        form.set_editor_property("output_type", u.CustomMaterialOutputType.CMOT_FLOAT4)
        form.set_editor_property(
            "code",
            "float2 q = UV * 2 - 1; float disc = exp(-3.5 * dot(q, q));"
            "float3 rgb = lerp(RGB, lerp(Hue, 1, 0.55 * disc * disc), EndOn);"
            "float a = lerp(A, Opacity * disc, EndOn) * Fade;"
            "rgb = lerp(rgb, 1, White * smoothstep(0.55, 1, a));"
            "return float4(rgb, a);",
        )
        link(rgb, "", form, "RGB")
        link(alpha, "", form, "A")
        link(node(u.MaterialExpressionTextureCoordinate, -300, 520), "", form, "UV")
        if kind == "quad":
            fade = node(u.MaterialExpressionPerInstanceCustomData, -300, 600)
            fade.set_editor_property("data_index", 0)
            fade.set_editor_property("default_value", 1.0)
            end_on = node(u.MaterialExpressionPerInstanceCustomData, -300, 700)
            end_on.set_editor_property("data_index", 1)
            end_on.set_editor_property("default_value", 0.0)
        else:
            fade = node(u.MaterialExpressionConstant, -300, 600)
            fade.set_editor_property("r", 1.0)
            end_on = node(u.MaterialExpressionConstant, -300, 700)
            end_on.set_editor_property("r", 0.0)
        white = node(u.MaterialExpressionConstant, -300, 800)
        white.set_editor_property(
            "r", (0.8 if layer.get("path") == "bolt" else 0.5) if kind == "ribbon" else 0.0
        )
        link(fade, "", form, "Fade")
        link(end_on, "", form, "EndOn")
        link(hue_tint, "", form, "Hue")
        link(opacity, "", form, "Opacity")
        link(white, "", form, "White")
        rgb = node(u.MaterialExpressionComponentMask, 180, -60)
        rgb.set_editor_property("r", True)
        rgb.set_editor_property("g", True)
        rgb.set_editor_property("b", True)
        link(form, "", rgb, "")
        alpha = node(u.MaterialExpressionComponentMask, 180, 80)
        alpha.set_editor_property("a", True)
        link(form, "", alpha, "")
    if not lib.connect_material_property(
        alpha, "", u.MaterialProperty.MP_OPACITY
    ) or not lib.connect_material_property(rgb, "", u.MaterialProperty.MP_EMISSIVE_COLOR):
        raise RuntimeError("Incomplete instance material")
    lib.recompile_material(mat)
    save(mat)
    return mat


def art_material(path, layer):
    """Art passes: the effect material baked into vertex colour (RGB) and coverage (A)."""
    mat = tools.create_asset("M_" + layer["id"] + "_Art", path, u.Material, u.MaterialFactoryNew())
    mat.set_editor_property("blend_mode", u.BlendMode.BLEND_TRANSLUCENT)
    mat.set_editor_property("shading_model", u.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property("two_sided", True)

    def node(cls, x, y):
        return lib.create_material_expression(mat, cls, x, y)

    def link(a, pin, b, slot):
        if not lib.connect_material_expressions(a, pin, b, slot):
            raise RuntimeError("Material input missing " + slot)

    colour = node(u.MaterialExpressionVertexColor, -700, 0)
    tint = node(u.MaterialExpressionVectorParameter, -700, -220)
    tint.set_editor_property("parameter_name", "Tint")
    tint.set_editor_property("default_value", u.LinearColor(1, 1, 1, 1))
    mask = node(u.MaterialExpressionComponentMask, -480, -60)
    for channel in ("r", "g", "b"):
        mask.set_editor_property(channel, True)
    link(colour, "", mask, "")
    rgb = node(u.MaterialExpressionMultiply, -260, -120)
    link(mask, "", rgb, "A")
    link(tint, "", rgb, "B")
    opacity = node(u.MaterialExpressionScalarParameter, -700, 260)
    opacity.set_editor_property("parameter_name", "Opacity")
    opacity.set_editor_property("default_value", 1.0)
    alpha = node(u.MaterialExpressionMultiply, -260, 160)
    link(colour, "A", alpha, "A")
    link(opacity, "", alpha, "B")
    if not lib.connect_material_property(alpha, "", u.MaterialProperty.MP_OPACITY) or not lib.connect_material_property(
        rgb, "", u.MaterialProperty.MP_EMISSIVE_COLOR
    ):
        raise RuntimeError("Incomplete art material")
    lib.recompile_material(mat)
    save(mat)
    return mat


def build():
    if not hasattr(u, "AssetStudioEffect"):
        raise RuntimeError(
            "Install and compile the AssetStudioVFX plugin first. See README.txt."
        )
    base = "/Game/AssetStudio/" + root.name
    path = base
    edition = 1
    while ed.does_directory_exist(path):
        edition += 1
        path = base + "_" + str(edition)

    tracks = []
    for source in data["layers"]:
        track = u.AssetStudioLayer()
        track.set_editor_property("id", source["id"])
        track.set_editor_property("secondary", bool(source.get("artOf")))
        if source.get("impactResponse"):
            track.set_editor_property("impact_response", source["impactResponse"])
        if source.get("followStream"):
            track.set_editor_property("follow_stream", source["followStream"])
        track.set_editor_property("material", material(path, source))
        track.set_editor_property("facing", source.get("facing", 0))
        track.set_editor_property("face", source.get("face", False))
        track.set_editor_property("sprite", source.get("kind") == "sprite")
        if source.get("shells"):
            track.set_editor_property("shells", True)
            track.set_editor_property(
                "glow_material",
                material(path, source, data["glow"], "M_" + source["id"] + "_Glow", "glow",
                         source.get("tint", source["color"])),
            )
        if source.get("path"):
            track.set_editor_property("path", source["path"])
            track.set_editor_property(
                "ribbon_material",
                material(path, source, source["stripSprite"], "M_" + source["id"] + "_Ribbon", "ribbon",
                         source.get("tint", source["color"])),
            )
            track.set_editor_property("lines", source.get("lines", []))
            track.set_editor_property("runs", source.get("runs", []))
            track.set_editor_property("frame_runs", source.get("frameRuns", []))
        track.set_editor_property("quads", source.get("quads", True))
        if source.get("place"):
            # Layer placement: design quaternion (x, y, z, w) -> UE axes (z, -x, -y, w).
            x, y, z, w, lift = source["place"]
            track.set_editor_property("place_rotation", u.Quat(z, -x, -y, w))
            track.set_editor_property("place_lift", lift)
        track.set_editor_property("particle_fades", source.get("fades", []))
        if source.get("art"):
            track.set_editor_property("art_material", art_material(path, source))
            passes = []
            for entry in source["art"]:
                art = u.AssetStudioArtPass()
                for key in ("name", "pieces", "order", "vertices", "colors", "transforms"):
                    art.set_editor_property(key, entry[key])
                passes.append(art)
            track.set_editor_property("art", passes)
        track.set_editor_property("count", source["count"])
        track.set_editor_property("vertical", source.get("vertical", False))
        track.set_editor_property("samples", source["samples"])
        track.set_editor_property("azimuth", source.get("azimuth", []))
        alpha = source.get("alpha", [source["opacity"]] * (data["frames"] + 1))
        track.set_editor_property("alpha", alpha)
        track.set_editor_property("cells", source.get("cells", []))
        splash = source.get("motion") == "splash"
        rain = source.get("motion") == "fall" and source.get("form") in ("drop", "wave")
        if (
            data.get("spatial")
            and data.get("surface") == "flow"
            and source.get("landing")
            and (rain or splash)
        ):
            track.set_editor_property("landing", source["landing"])
            track.set_editor_property("lift", source["lift"])
            track.set_editor_property("splash", splash)
        tracks.append(track)
    factory = u.DataAssetFactory()
    factory.set_editor_property("data_asset_class", u.AssetStudioClip)
    clip = tools.create_asset("DA_Clip", path, u.AssetStudioClip, factory)
    clip.set_editor_property("quad", ed.load_asset("/Engine/BasicShapes/Plane"))
    clip.set_editor_property("frames", data["frames"])
    clip.set_editor_property("loop", data["loop"])
    clip.set_editor_property("event_frame", int(data.get("event", -1)))
    clip.set_editor_property("layers", tracks)
    for key, field in (("shellOffsets", "shell_offsets"), ("shellFades", "shell_fades"),
                       ("shellStep", "shell_step"), ("glowScale", "glow_scale"),
                       ("glowOpacity", "glow_opacity"), ("trailFrames", "trail_frames"),
                       ("trailGap", "trail_gap")):
        if key in data:
            clip.set_editor_property(field, data[key])
    save(clip)

    actor_factory = u.BlueprintFactory()
    actor_factory.set_editor_property("parent_class", u.AssetStudioEffect)
    blueprint = tools.create_asset("BP_Effect", path, u.Blueprint, actor_factory)
    defaults = u.get_default_object(blueprint.generated_class())
    defaults.set_editor_property("clip", clip)
    defaults.set_editor_property("radius", data["radius"])
    save(blueprint)
    u.log("AssetStudio 3D effect saved " + blueprint.get_path_name())
    return blueprint


effect = build()
