"""Run with Unreal 5.8 Editor. Only mutate assets in the new package directory."""

import json
from pathlib import Path

import unreal as u

root = Path(__file__).resolve().parent
data = json.loads((root / "layers.json").read_text("utf8"))
if data.get("licence") == "non-commercial":
    u.log("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).")
ed = u.get_editor_subsystem(u.EditorAssetSubsystem)
tools = u.AssetToolsHelpers.get_asset_tools()
lib = u.MaterialEditingLibrary
prop = u.MaterialProperty


def material(path, layer):
    name = layer["id"]
    task = u.AssetImportTask()
    task.filename = str(root / (name + ".png"))
    task.destination_path = path
    task.automated = True
    task.save = True
    tools.import_asset_tasks([task])
    tex = ed.load_asset(path + "/" + name)
    if not tex:
        raise RuntimeError("Missing flipbook " + name)
    mat = tools.create_asset("M_" + name, path, u.Material, u.MaterialFactoryNew())
    mat.set_editor_property("blend_mode", u.BlendMode.BLEND_TRANSLUCENT)
    mat.set_editor_property("shading_model", u.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property("two_sided", True)
    lib.set_material_usage(mat, u.MaterialUsage.MATUSAGE_NIAGARA_MESH_PARTICLES)

    def node(cls, x, y):
        return lib.create_material_expression(mat, cls, x, y)

    def link(a, pin, b, slot):
        if not lib.connect_material_expressions(a, pin, b, slot):
            raise RuntimeError("Material input missing " + slot)

    uv = node(u.MaterialExpressionTextureCoordinate, -1100, 100)
    age = node(u.MaterialExpressionScalarParameter, -1100, 270)
    age.set_editor_property("parameter_name", "LocalSeconds")
    age.set_editor_property("default_value", 0.0)
    coords = node(u.MaterialExpressionCustom, -860, 150)
    clock = node(u.MaterialExpressionTime, -1100, 400)
    particle = node(u.MaterialExpressionParticleRelativeTime, -1100, 510)
    start = node(u.MaterialExpressionScalarParameter, -1100, 640)
    start.set_editor_property("parameter_name", "TriggerTime")
    start.set_editor_property("bUseCustomPrimitiveData", True)
    start.set_editor_property("PrimitiveDataIndex", 0)
    args = [u.CustomInput() for _ in range(5)]
    for arg, key in zip(args, ["UV", "Age", "Clock", "Relative", "Trigger"]):
        arg.set_editor_property("input_name", key)
    coords.set_editor_property("inputs", args)
    coords.set_editor_property("output_type", u.CustomMaterialOutputType.CMOT_FLOAT2)
    frames, side = int(data["frames"]), int(data["side"])
    phase = (
        f"frac(Age*30.0/{frames}.0)"
        if data["loop"]
        else f"saturate(Age*30.0/{frames}.0)"
    )
    trigger_phase = phase.replace("Age", "(Clock-Trigger)")
    coords.set_editor_property(
        "code",
        f"float t=Trigger>0 ? {trigger_phase} : (Age>0 ? {phase} : (Relative>0 ? Relative : frac(Clock*30.0/{frames}.0))); float k=min({frames - 1}.0,floor(t*{frames}.0)); return (UV+float2(fmod(k,{side}.0),floor(k/{side}.0)))/{side}.0;",
    )
    link(uv, "", coords, "UV")
    link(age, "", coords, "Age")
    link(clock, "", coords, "Clock")
    link(particle, "", coords, "Relative")
    link(start, "", coords, "Trigger")
    sample = node(u.MaterialExpressionTextureSample, -560, 140)
    sample.set_editor_property("texture", tex)
    link(coords, "", sample, "UVs")
    color = node(u.MaterialExpressionVectorParameter, -380, -230)
    color.set_editor_property("parameter_name", "Tint")
    color.set_editor_property("default_value", u.LinearColor(*layer["color"], 1))
    if layer.get("tintedAtlas"):
        rgb = node(u.MaterialExpressionMultiply, -170, -200)
        link(sample, "RGB", rgb, "A")
        link(color, "", rgb, "B")
        color = rgb
    if layer.get("columns"):
        brightness = node(u.MaterialExpressionScalarParameter, -170, -380)
        brightness.set_editor_property("parameter_name", "SpatialEmission")
        brightness.set_editor_property("default_value", 2.0)
        gain = node(u.MaterialExpressionMultiply, 45, -155)
        link(color, "", gain, "A")
        link(brightness, "", gain, "B")
        color = gain
    amount = node(u.MaterialExpressionScalarParameter, -430, 420)
    amount.set_editor_property("parameter_name", "Opacity")
    amount.set_editor_property("default_value", layer["opacity"])
    alpha = node(u.MaterialExpressionMultiply, -220, 200)
    link(sample, "A", alpha, "A")
    link(amount, "", alpha, "B")
    if not lib.connect_material_property(
        alpha, "", prop.MP_OPACITY
    ) or not lib.connect_material_property(color, "", prop.MP_EMISSIVE_COLOR):
        raise RuntimeError("Incomplete Niagara material")
    lib.recompile_material(mat)
    ed.save_loaded_asset(mat, False)
    return mat


def build():
    path = "/Game/AssetStudio/" + root.name
    edition = 1
    while ed.does_directory_exist(path):
        edition += 1
        path = "/Game/AssetStudio/" + root.name + "_" + str(edition)
    system = ed.duplicate_asset(
        "/Niagara/DefaultAssets/Templates/Systems/MinimalLightweight",
        path + "/NS_Effect",
    )
    if not system:
        raise RuntimeError("MinimalLightweight requires the UE 5.8 Niagara content")
    emitter = next(
        obj
        for obj in u.ObjectIterator()
        if u.SystemLibrary.get_path_name(obj).startswith(system.get_path_name() + ":")
        and obj.get_class().get_name() == "NiagaraStatelessEmitter"
    )
    seconds = data["frames"] / 30
    duration = f"(Min={seconds},Max={seconds},Mode=UniformConstant,ChannelConstantsAndRanges=({seconds}))"
    state = emitter.get_editor_property("EmitterState")
    mode = "Infinite" if data["loop"] else "Once"
    state.import_text(f"(LoopBehavior={mode},LoopDuration={duration})")
    emitter.set_editor_property("EmitterState", state)
    init = next(
        m
        for m in emitter.get_editor_property("Modules")
        if m.get_class().get_name() == "NiagaraStatelessModule_InitializeParticle"
    )
    lifetime = init.get_editor_property("LifetimeDistribution")
    lifetime.import_text(duration)
    init.set_editor_property("LifetimeDistribution", lifetime)
    renderers = []
    radius = float(data["radius"])
    for i, layer in enumerate(data["layers"]):
        mat = material(path, layer)
        plane = ed.duplicate_asset(
            "/Engine/BasicShapes/Plane", path + "/Plane_" + layer["id"]
        )
        plane.set_material(0, mat)
        ed.save_loaded_asset(plane, False)
        renderer = u.new_object(
            u.load_class(None, "/Script/Niagara.NiagaraMeshRendererProperties"),
            outer=emitter,
        )
        mesh = u.NiagaraMeshRendererMeshProperties()
        mesh.mesh = plane
        size = layer["width"] * radius
        mesh.scale = u.Vector(size, size, 1)
        if layer.get("vertical"):
            mesh.rotation = u.Rotator(roll=90, pitch=0, yaw=0)
        mesh.pivot_offset = u.Vector(0, 0, layer["height"] * radius * 100)
        renderer.set_editor_property("Meshes", [mesh])
        # Reuse the engine's float type handle, including on builds whose type registry differs.
        import re

        binding = renderer.get_editor_property("NormalizedAgeBinding").export_text()
        float_id = int(re.search(r"RegisteredTypeIndex=(\d+)", binding)[1])
        params = renderer.get_editor_property("MaterialParameters")
        params.import_text(
            f'(AttributeBindings=((MaterialParameterName="LocalSeconds",NiagaraVariable=(Name="Engine.System.Age",TypeDefHandle=(RegisteredTypeIndex={float_id})))))'
        )
        renderer.set_editor_property("MaterialParameters", params)
        renderer.set_editor_property("bCastShadows", False)
        # Standing sprite and ribbon layers (core_daemon/vfx_forms.py) are camera-facing in
        # the 3D playback. This path only has their fixed-direction flipbook, so the card
        # turns toward the camera instead of going edge-on (no per-point ribbon width here).
        if layer.get("vertical") and layer.get("kind") in ("sprite", "ribbon"):
            renderer.set_editor_property("FacingMode", u.NiagaraMeshFacingMode.CAMERA_POSITION)
        renderer.set_editor_property("SortOrderHint", i)
        renderers.append(renderer)
    emitter.set_editor_property("bForceOutputAllAttributes", True)
    emitter.set_editor_property("RendererProperties", renderers)
    bounds = max(300, radius * 400)
    box = emitter.get_editor_property("FixedBounds")
    box.import_text(
        f"(Min=(X=-{bounds},Y=-{bounds},Z=-{bounds}),Max=(X={bounds},Y={bounds},Z={bounds}),IsValid=1)"
    )
    emitter.set_editor_property("FixedBounds", box)
    if not ed.save_loaded_asset(system, False):
        raise RuntimeError("Niagara save failed")
    u.log("VFX saved " + system.get_path_name() + " layers=" + str(len(renderers)))
    return system


effect = build()
