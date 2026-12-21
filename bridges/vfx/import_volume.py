

# Volume layers. Appended to import_effect.py for effects with fire or smoke volumes.
# Needs the AssetStudioVolume plugin next to AssetStudioVFX. See README.txt.


def volume_texture(path, png, name, tile_x, tile_y, address):
    task = u.AssetImportTask()
    task.filename = str(png)
    task.destination_path = path
    task.automated = True
    task.save = True
    tools.import_asset_tasks([task])
    source = ed.load_asset(path + "/" + png.stem)
    if not source:
        raise RuntimeError("Missing volume source " + png.name)
    # Lossless 8-bit channels, no sRGB curve and no mips: the gas is data, not colour.
    source.set_editor_property("compression_settings", u.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP)
    source.set_editor_property("srgb", False)
    source.set_editor_property("mip_gen_settings", u.TextureMipGenSettings.TMGS_NO_MIPMAPS)
    source.set_editor_property("never_stream", True)
    save(source)
    vol = tools.create_asset(name, path, u.VolumeTexture, u.VolumeTextureFactory())
    vol.set_editor_property("compression_settings", u.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP)
    vol.set_editor_property("srgb", False)
    vol.set_editor_property("mip_gen_settings", u.TextureMipGenSettings.TMGS_NO_MIPMAPS)
    vol.set_editor_property("filter", u.TextureFilter.TF_BILINEAR)
    vol.set_editor_property("address_mode", address)
    # Tiles left to right, top to bottom become the third axis.
    vol.set_editor_property("source2d_tile_size_x", tile_x)
    vol.set_editor_property("source2d_tile_size_y", tile_y)
    vol.set_editor_property("source2d_texture", source)
    if not vol.get_editor_property("source2d_texture"):
        raise RuntimeError("Volume texture %s has no source" % name)
    save(vol)
    return vol


def volume_material(path, first, noise, code):
    mat = tools.create_asset("M_Volume", path, u.Material, u.MaterialFactoryNew())
    mat.set_editor_property("blend_mode", u.BlendMode.BLEND_TRANSLUCENT)
    mat.set_editor_property("shading_model", u.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property("two_sided", False)

    def node(cls, x, y, **props):
        n = lib.create_material_expression(mat, cls, x, y)
        for k, v in props.items():
            n.set_editor_property(k, v)
        return n

    def link(a, pin, b, slot):
        if not lib.connect_material_expressions(a, pin, b, slot):
            raise RuntimeError("Material input missing " + slot)

    custom = node(u.MaterialExpressionCustom, -400, 0)
    names = ["LocalPosition", "LocalView", "LocalKey", "ViewDir", "CameraForward", "SceneZ", "PixelZ",
             "First", "Second", "Noise", "Tint", "KeyColor", "SmokeShade", "Fraction", "GasTime", "Strength", "Steps",
             "Ignition", "SmokeCover", "Amount", "Variation", "Fire", "Burst", "FogBank", "Band", "DepthClip"]
    inputs = [u.CustomInput() for _ in names]
    for arg, key in zip(inputs, names):
        arg.set_editor_property("input_name", key)
    custom.set_editor_property("inputs", inputs)
    custom.set_editor_property("output_type", u.CustomMaterialOutputType.CMOT_FLOAT4)
    custom.set_editor_property("code", code)

    world = node(u.MaterialExpressionWorldPosition, -1700, -600)
    local = node(u.MaterialExpressionTransformPosition, -1450, -600,
                 transform_source_type=u.MaterialPositionTransformSource.TRANSFORMPOSSOURCE_WORLD,
                 transform_type=u.MaterialPositionTransformSource.TRANSFORMPOSSOURCE_LOCAL)
    link(world, "", local, "")
    link(local, "", custom, "LocalPosition")
    camera = node(u.MaterialExpressionCameraVectorWS, -1950, -450)
    view = node(u.MaterialExpressionMultiply, -1700, -450)
    link(camera, "", view, "A")
    view.set_editor_property("const_b", -1.0)
    link(view, "", custom, "ViewDir")
    view_local = node(u.MaterialExpressionTransform, -1450, -450,
                      transform_source_type=u.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD,
                      transform_type=u.MaterialVectorCoordTransform.TRANSFORM_LOCAL)
    link(view, "", view_local, "")
    link(view_local, "", custom, "LocalView")
    key = node(u.MaterialExpressionVectorParameter, -1700, -300, parameter_name="KeyDirection",
               default_value=u.LinearColor(-0.68, -0.54, 1.0, 0.0))
    key_local = node(u.MaterialExpressionTransform, -1450, -300,
                     transform_source_type=u.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD,
                     transform_type=u.MaterialVectorCoordTransform.TRANSFORM_LOCAL)
    link(key, "", key_local, "")
    link(key_local, "", custom, "LocalKey")
    ahead = node(u.MaterialExpressionConstant3Vector, -1700, -150, constant=u.LinearColor(0, 0, 1, 0))
    forward = node(u.MaterialExpressionTransform, -1450, -150,
                   transform_source_type=u.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_VIEW,
                   transform_type=u.MaterialVectorCoordTransform.TRANSFORM_WORLD)
    link(ahead, "", forward, "")
    link(forward, "", custom, "CameraForward")
    link(node(u.MaterialExpressionSceneDepth, -1450, 0), "", custom, "SceneZ")
    link(node(u.MaterialExpressionPixelDepth, -1450, 80), "", custom, "PixelZ")
    y = 160
    for name, tex in (("First", first), ("Second", first), ("Noise", noise)):
        link(node(u.MaterialExpressionTextureObjectParameter, -1450, y, parameter_name=name, texture=tex), "", custom, name)
        y += 90
    for name, value in (("Tint", u.LinearColor(1, 1, 1, 1)), ("KeyColor", u.LinearColor(1, 1, 1, 1)),
                        ("SmokeShade", u.LinearColor(1, 1, 1, 0))):
        param = node(u.MaterialExpressionVectorParameter, -1700, y, parameter_name=name, default_value=value)
        rgb = node(u.MaterialExpressionComponentMask, -1450, y, r=True, g=True, b=True, a=False)
        link(param, "", rgb, "")
        link(rgb, "", custom, name)
        y += 90
    for name in names[13:]:
        default = 1.0 if name in ("Strength", "Amount") else 48.0 if name == "Steps" else 0.0
        link(node(u.MaterialExpressionScalarParameter, -1450, y, parameter_name=name, default_value=default), "", custom, name)
        y += 60

    tint = node(u.MaterialExpressionVectorParameter, -400, 300, parameter_name="OutputTint",
                default_value=u.LinearColor(1, 1, 1, 1))
    tint_rgb = node(u.MaterialExpressionComponentMask, -200, 300, r=True, g=True, b=True, a=False)
    tint_a = node(u.MaterialExpressionComponentMask, -200, 400, r=False, g=False, b=False, a=True)
    link(tint, "", tint_rgb, "")
    link(tint, "", tint_a, "")
    color = node(u.MaterialExpressionComponentMask, -200, -100, r=True, g=True, b=True, a=False)
    alpha = node(u.MaterialExpressionComponentMask, -200, 100, r=False, g=False, b=False, a=True)
    link(custom, "", color, "")
    link(custom, "", alpha, "")
    emissive = node(u.MaterialExpressionMultiply, 0, -100)
    link(color, "", emissive, "A")
    link(tint_rgb, "", emissive, "B")
    opacity = node(u.MaterialExpressionMultiply, 0, 100)
    link(alpha, "", opacity, "A")
    link(tint_a, "", opacity, "B")
    clamp = node(u.MaterialExpressionSaturate, 150, 100)
    link(opacity, "", clamp, "")
    if not lib.connect_material_property(emissive, "", u.MaterialProperty.MP_EMISSIVE_COLOR) or not lib.connect_material_property(
        clamp, "", u.MaterialProperty.MP_OPACITY
    ):
        raise RuntimeError("Incomplete volume material")
    lib.recompile_material(mat)
    save(mat)
    return mat


def build_volumes(blueprint):
    if not hasattr(u, "AssetStudioVolumeEffect"):
        raise RuntimeError("Install and compile the AssetStudioVolume plugin first. See README.txt.")
    tracks_data = json.loads((root / "volume.json").read_text("utf8"))
    path = blueprint.get_path_name().rsplit("/", 1)[0]
    noise = volume_texture(path, root / "Volume" / "noise.png", "VT_Noise", 32, 32, u.TextureAddress.TA_WRAP)
    frames = {}
    for t in tracks_data["layers"]:
        gas = t["gas"]
        if gas in frames:
            continue
        # Each strip holds Z tiles of X x Y.
        frames[gas] = [
            volume_texture(path, root / "Volume" / ("%s_%02d.png" % (gas, f)), "VT_%s_%02d" % (gas, f),
                           t["grid"][0], t["grid"][1], u.TextureAddress.TA_CLAMP)
            for f in range(t["gasFrames"])
        ]
    # Box space in the Custom node: the cube's local X, Y, Z (cm) are design -Z, X, Y.
    prelude = (
        "float3 entry = float3(LocalPosition.y, LocalPosition.z, -LocalPosition.x) * 0.01 + 0.5;\n"
        "float3 ray = float3(LocalView.y, LocalView.z, -LocalView.x);\n"
        "float3 key = normalize(float3(LocalKey.y, LocalKey.z, -LocalKey.x));\n"
        "float limit = 1e5;\n"
        "if (DepthClip > 0.5) limit = (SceneZ - PixelZ) / max(1e-4, dot(ViewDir, CameraForward)) * length(LocalView) * 0.01;\n"
        "float2 pixel = Parameters.SvPosition.xy;\n"
        "#define ASV_GAS_A(x) First.SampleLevel(FirstSampler, clamp((x), 0.0, 1.0), 0).rgb\n"
        "#define ASV_GAS_B(x) Second.SampleLevel(SecondSampler, clamp((x), 0.0, 1.0), 0).rgb\n"
        "#define ASV_NOISE(x) Noise.SampleLevel(NoiseSampler, (x), 0)\n"
    )
    march = (root / "VolumeMarch.hlsl").read_text("utf8")
    first = next(iter(frames.values()))[0]
    material = volume_material(path, first, noise, prelude + march)
    tracks = []
    for t in tracks_data["layers"]:
        track = u.AssetStudioVolumeTrack()
        track.set_editor_property("material", material)
        track.set_editor_property("frames", frames[t["gas"]])
        track.set_editor_property("tint", u.LinearColor(*t["tint"], 1.0))
        track.set_editor_property("smoke_shade", u.LinearColor(*t["smoke"], 0.0))
        track.set_editor_property("fire", t["fire"])
        if t.get("place"):
            # Layer placement: design quaternion (x, y, z, w) -> UE axes (z, -x, -y, w).
            x, y, z, w, lift = t["place"]
            track.set_editor_property("place_rotation", u.Quat(z, -x, -y, w))
            track.set_editor_property("place_lift", lift)
        track.set_editor_property("burst", t["burst"])
        track.set_editor_property("fog_bank", t["fogBank"])
        track.set_editor_property("band", t["band"])
        track.set_editor_property("order", t["order"])
        track.set_editor_property("groups", t["groups"])
        track.set_editor_property("boxes", t["boxes"])
        track.set_editor_property("samples", t["samples"])
        tracks.append(track)
    factory = u.DataAssetFactory()
    factory.set_editor_property("data_asset_class", u.AssetStudioVolumeClip)
    clip = tools.create_asset("DA_Volume", path, u.AssetStudioVolumeClip, factory)
    clip.set_editor_property("cube", ed.load_asset("/Engine/BasicShapes/Cube"))
    clip.set_editor_property("frames", tracks_data["frames"])
    clip.set_editor_property("cards", tracks_data["cards"])
    clip.set_editor_property("tracks", tracks)
    save(clip)
    # build() above already made BP_Effect a child of AssetStudioVolumeEffect.
    defaults = u.get_default_object(blueprint.generated_class())
    defaults.set_editor_property("volume_clip", clip)
    save(blueprint)
    u.log("AssetStudio volume layers saved " + clip.get_path_name())


build_volumes(effect)
