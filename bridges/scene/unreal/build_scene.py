"""Builds a scene of AssetStudio in Unreal: a level with its models, effects, cameras and interfaces, a level with its sky, lamps and
ground, which the first one shows as well, and the Level Sequence that moves them.

In a project this folder was unpacked into, enable the plugins "Python Editor Script Plugin" and "Sequencer Scripting", then choose this
file with Tools > Execute Python Script. What it makes is below /Game/AssetStudioAssets, in a folder called like this one. Run it again
after a newer version was unpacked over it: it makes everything anew, unless something of it was changed in the project since then.

build.json beside it says what there is to make, core_daemon/scene_design/engines/unreal.py what is in there. That module also runs this
file for a delivery: ASSETSTUDIO_JOB names a file with {"destination", "before": [object path]}, and the answer goes to the file named in
ASSETSTUDIO_ANSWER: {"assets": [{"path", "class"}]} or {"error": text}.
"""
import hashlib
import json
import os
import traceback
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent
RECORD = HERE / "built.json"  # what it made when it was run by hand
LIBRARY = unreal.EditorAssetLibrary
MATERIALS = unreal.MaterialEditingLibrary
LEVELS = unreal.EditorLoadingAndSavingUtils
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
AT_FRAME = unreal.MovieSceneTimeUnit.DISPLAY_RATE
TICK = unreal.MovieSceneTimeUnit.TICK_RESOLUTION
EVEN = unreal.MovieSceneKeyInterpolation.LINEAR


# ----------------------------------------------------------------------------------------------------------------- small things
def give(thing, **values):
    for name, value in values.items():
        thing.set_editor_property(name, value)
    return thing


def vector(values):
    return unreal.Vector(*values)


def turned(values):
    return unreal.Rotator(roll=values[0], pitch=values[1], yaw=values[2])


def linear(values):
    return unreal.LinearColor(*values)


def package(path):
    """The path of an asset without the name of the object in it."""
    return path.partition(".")[0]


def digest(path):
    """What the file of an asset has in it. None when there is no such file."""
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    files = [content / (package(path).removeprefix("/Game/") + end) for end in (".uasset", ".umap")]
    return next((hashlib.sha256(file.read_bytes()).hexdigest() for file in files if file.is_file()), None)


def there(folder):
    return {str(path) for path in LIBRARY.list_assets(folder, recursive=True)} if LIBRARY.does_directory_exist(folder) else set()


def loaded(path):
    asset = unreal.load_asset(path)
    if not asset:
        raise RuntimeError(f"Unreal could not load {path}. The log of the project says why.")
    return asset


# --------------------------------------------------------------------------------------------------------------------- the files
def bring(file, folder, name, pipelines=()):
    """Imports a file with the importer the editor has for it: the paths of what is new below the folder. Without a `name` everything is
    called as in the file."""
    task = give(unreal.AssetImportTask(), filename=str(HERE / file), destination_path=folder, destination_name=name, automated=True, replace_existing=True, save=True)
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


def model_file(file, folder, *, skeleton, rate=30, whole=True):
    """The assets of a glTF file, by their class. `whole`: all its surfaces as one mesh."""
    looks = loaded("/Interchange/Pipelines/DefaultGLTFPipeline")
    # One of our own: that of the editor goes on importing what people drag into it.
    assets, kinds = unreal.new_object(unreal.InterchangeGenericAssetsPipeline), unreal.InterchangeForceMeshType
    give(assets, asset_type_sub_folders=False, scene_name_sub_folder=False, use_source_name_for_asset=whole)
    give(assets.get_editor_property("common_meshes_properties"), force_all_mesh_as_type=kinds.IFMT_SKELETAL_MESH if skeleton else kinds.IFMT_STATIC_MESH,
         recompute_normals=False, recompute_tangents=not skeleton)
    combine = unreal.InterchangeCombineStaticMeshesBehavior
    give(assets.get_editor_property("mesh_pipeline"), combine_static_meshes_behavior=combine.ALL if whole else combine.DO_NOT_COMBINE, build_nanite=False, collision=False)
    give(assets.get_editor_property("animation_pipeline"), import_animations=skeleton, use30_hz_to_bake_bone_animation=False, custom_bone_animation_sample_rate=rate)
    fresh = bring(file, folder, Path(file).stem if whole else "", (assets, looks))
    out = {}
    for path in sorted(fresh):
        asset = loaded(path)
        out.setdefault(asset.get_class().get_name(), []).append(asset)
    for material in out.get("MaterialInstanceConstant", []):
        glow(material)
    for mesh in out.get("StaticMesh", []):  # people walk on what is seen
        give(mesh.get_editor_property("body_setup"), collision_trace_flag=unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    return out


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


def glow(material):
    """Without a picture of the glow the material of the importer leaves out how strong it is, so its colour gets that."""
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


class Model:
    def __init__(self, about, root):
        name, made = about["name"], model_file(about["file"], f"{root}/Models/{about['name']}", skeleton=about["skeleton"], rate=about["rate"])
        meshes, clips = made.get("SkeletalMesh" if about["skeleton"] else "StaticMesh", []), made.get("AnimSequence", [])
        if len(meshes) != 1 or len(clips) != len(about["clips"]):
            raise RuntimeError(f"Unreal made {len(meshes)} meshes and {len(clips)} motions of {name}, which has 1 and {len(about['clips'])}.")
        self.mesh = meshes[0]
        if about["complete"]:
            complete(made.get("MaterialInstanceConstant", []), f"{root}/Models")
        # The only clip of a file is not called by its name.
        self.clips = clips if len(clips) == 1 else called(clips, [name + clip for clip in about["clips"]])


# --------------------------------------------------------------------------------------------------------------------- the levels
def put(kind, name, folder, at=(0, 0, 0), turn=(0, 0, 0), scale=(1, 1, 1)):
    """A new actor in the level that is being filled."""
    actor = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).spawn_actor_from_class(kind, vector(at), turned(turn))
    if not actor:
        raise RuntimeError(f"Unreal could not put {name} into the level.")
    actor.set_actor_label(name)
    actor.set_folder_path(folder)
    actor.set_actor_scale3d(vector(scale))
    actor.set_editor_property("tags", [name])
    return actor


def cast(about, models):
    out = {}
    for row in about["cast"]:
        mesh = models[row["model"]].mesh
        moves = isinstance(mesh, unreal.SkeletalMesh)
        actor = put(unreal.SkeletalMeshActor if moves else unreal.StaticMeshActor, row["name"], "Cast", row["at"], row["turn"], [row["scale"]] * 3)
        body = actor.get_editor_property("skeletal_mesh_component" if moves else "static_mesh_component")
        if moves:
            body.set_skinned_asset_and_update(mesh)
            # What it holds goes along while it is not in the picture.
            give(body, visibility_based_anim_tick_option=unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        else:
            give(body, static_mesh=mesh, mobility=unreal.ComponentMobility.MOVABLE)
        give(body, visible=row["seen"])
        out[row["name"]] = (actor, body, row["scale"])
    return out


def follow(actor, thing, socket=""):
    """Its place goes along with something, and its turn and size stay those of the world."""
    root = actor.get_editor_property("root_component")
    root.set_absolute(False, True, True)  # before it is attached, or the turn it keeps is that beside the bone
    actor.attach_to_component(thing, socket, unreal.AttachmentRule.SNAP_TO_TARGET, unreal.AttachmentRule.KEEP_WORLD, unreal.AttachmentRule.KEEP_WORLD, False)
    return root


def holds(about, actors):
    """Markers that go along with a bone."""
    out, grips = {}, {}
    for row in about["holds"]:
        _, body, scale = actors[row["actor"]]
        place = vector(row["pivot"]) + vector(row["offset"]) / vector([scale] * 3)
        if row["bone"]:
            if not body.does_socket_exist(row["bone"]):
                raise RuntimeError(f"{row['actor']} has no bone {row['bone']} in Unreal.")
            if row["grip"] not in grips:
                # Turns with the bone but not its size, by which the way to what hangs on it would grow.
                grip = put(unreal.TargetPoint, row["grip"], "Cast/Holds")
                grips[row["grip"]] = grip.get_editor_property("root_component")
                grips[row["grip"]].set_absolute(False, False, True)
                grip.attach_to_component(body, row["bone"], unreal.AttachmentRule.SNAP_TO_TARGET, unreal.AttachmentRule.SNAP_TO_TARGET, unreal.AttachmentRule.KEEP_WORLD, False)
            body, place = grips[row["grip"]], vector(row["offset"])
        marker = put(unreal.TargetPoint, row["name"], "Cast/Holds")
        follow(marker, body).set_relative_location(place, False, False)
        out[row["name"]] = marker
    return out


def effects(about, root, held):
    if not about["effects"]:
        return []
    quality, out = {"low": unreal.StudioEffectQuality.LOW, "medium": unreal.StudioEffectQuality.MEDIUM, "high": unreal.StudioEffectQuality.HIGH}, []
    for file, name in {row["file"]: row["design"] for row in about["effects"]}.items():
        bring(file, f"{root}/Effects", name)
    for row in about["effects"]:
        actor = put(unreal.StudioEffect, row["name"], "Effects", row["at"], row["turn"], [row["scale"]] * 3)
        part = actor.get_component_by_class(unreal.StudioEffectComponent)
        part.set_effect(loaded(f"{root}/Effects/{row['design']}"))
        give(part, auto_play=False, preview_frame=-1, intensity=row["intensity"], quality=quality[row["quality"]], around=linear([*row["around"], 1]), shakes_camera=row["shakes"],
             point_actors={point: held[name] for point, name in row["points"].items()})
        if row["hold"]:
            follow(actor, held[row["hold"]].get_editor_property("root_component"))
        out.append(actor)
    return out


def screens(about, root):
    out = []
    for file, name in {row["file"]: row["document"] for row in about["screens"]}.items():
        problem, _ = unreal.StudioInterface.build(str(HERE / file), f"{root}/Interfaces/{name}")
        if problem:
            raise RuntimeError(problem)
    for row in about["screens"]:
        actor = put(unreal.StudioShownScreen, row["name"], "Interfaces")
        out.append(give(actor, screen=LIBRARY.load_blueprint_class(f"{root}/Interfaces/{row['document']}/{row['screen']}"), order=row["order"]))
    return out


def cameras(about):
    out = []
    for row in about["shots"]:
        actor = put(unreal.CineCameraActor, row["name"], "Cameras", row["moves"][0][:3], row["moves"][0][3:])
        lens, stop = actor.get_cine_camera_component(), row["fStop"] or 22
        film, glass, focus = (lens.get_editor_property(name) for name in ("filmback", "lens_settings", "focus_settings"))
        give(film, sensor_width=row["sensor"][0], sensor_height=row["sensor"][1])
        give(glass, min_focal_length=min(row["focal"]), max_focal_length=max(row["focal"]), min_f_stop=stop, max_f_stop=stop, squeeze_factor=1)
        give(focus, focus_method=unreal.CameraFocusMethod.MANUAL if row["fStop"] else unreal.CameraFocusMethod.DISABLE, manual_focus_distance=row["focus"][0])
        give(lens, filmback=film, lens_settings=glass, focus_settings=focus, current_focal_length=row["focal"][0], current_aperture=stop, constrain_aspect_ratio=True,
             override_custom_near_clipping_plane=True, custom_near_clipping_plane=row["near"])
        out.append(actor)
    return out


# ------------------------------------------------------------------------------------------------------------------------ the set
def copies(mesh, row):
    """The component of a new actor that draws a mesh in many places."""
    actor, system = put(unreal.Actor, row["name"], "Set"), unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    parent = system.k2_gather_subobject_data_for_instance(actor)[0]
    _, problem = system.add_new_subobject(unreal.AddNewSubobjectParams(parent_handle=parent, new_class=unreal.InstancedStaticMeshComponent))
    part = actor.get_component_by_class(unreal.InstancedStaticMeshComponent)
    if not part:
        raise RuntimeError(f"Unreal could not put {row['name']} into the level: {problem}")
    give(part, static_mesh=mesh, mobility=unreal.ComponentMobility.STATIC)
    part.add_instances([unreal.Transform(vector(one[:3]), turned(one[3:6]), vector(one[6:])) for one in row["stands"]], False, True)
    return part


def sky_material(folder, picture, strength):
    """What is seen behind everything: the picture in the direction of the look, in cd/m2."""
    material = TOOLS.create_asset("M_Sky", folder, unreal.Material, unreal.MaterialFactoryNew())
    give(material, shading_model=unreal.MaterialShadingModel.MSM_UNLIT, two_sided=True, is_sky=True)

    def make(kind, x, y, **values):
        return give(MATERIALS.create_material_expression(material, kind, x, y), **values)

    eye, ahead = make(unreal.MaterialExpressionCameraVectorWS, -900, 0), make(unreal.MaterialExpressionMultiply, -700, 0, const_b=-1.0)
    seen = make(unreal.MaterialExpressionTextureSampleParameterCube, -500, 0, texture=picture, parameter_name="Sky", sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    light, both = make(unreal.MaterialExpressionScalarParameter, -500, 250, parameter_name="Strength", default_value=strength), make(unreal.MaterialExpressionMultiply, -200, 0)
    for a, out, b, into in ((eye, "", ahead, "A"), (ahead, "", seen, "UVs"), (seen, "RGB", both, "A"), (light, "", both, "B")):
        if not MATERIALS.connect_material_expressions(a, out, b, into):
            raise RuntimeError(f"Unreal has no {into} on {b.get_name()}, only {MATERIALS.get_material_expression_input_names(b)}.")
    MATERIALS.connect_material_property(both, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    MATERIALS.recompile_material(material)
    return material


def surroundings(about, root):
    folder, set_, movable = f"{root}/Set", about["set"], unreal.ComponentMobility.MOVABLE
    made = model_file("set/set.glb", folder, skeleton=False, whole=False)
    complete(made.get("MaterialInstanceConstant", []), folder)
    for row, mesh in zip(set_["parts"], called(made["StaticMesh"], [row["name"] for row in set_["parts"]])):
        if len(row["stands"]) == 1:
            stand = row["stands"][0]
            part = give(put(unreal.StaticMeshActor, row["name"], "Set", stand[:3], stand[3:6], stand[6:]).static_mesh_component, static_mesh=mesh)
        else:
            part = copies(mesh, row)
        give(part, cast_shadow=row["shadow"])
    small = unreal.TextureCompressionSettings.TC_HDR
    pictures, cubes = {"Sky": ("sky", 1024, unreal.TextureCompressionSettings.TC_HDR_COMPRESSED), "Around": ("around", 256, small), "Haze": ("haze", 32, small)}, {}
    for name, (file, size, compression) in pictures.items():
        if name != "Haze" or (set_["haze"] and set_["haze"]["sky"]):
            bring(f"set/{file}.hdr", folder, f"T_{name}")
            cubes[name] = give(loaded(f"{folder}/T_{name}"), max_texture_size=size, mip_gen_settings=unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS, compression_settings=compression)
    dome = put(unreal.StaticMeshActor, "Sky", "Set", scale=[8000] * 3).static_mesh_component  # 4 km in every direction
    give(dome, static_mesh=loaded("/Engine/BasicShapes/Sphere"), mobility=movable, cast_shadow=False)
    dome.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    dome.set_material(0, sky_material(folder, cubes["Sky"], set_["sky"]))
    give(put(unreal.SkyLight, "Around", "Lights").light_component, mobility=movable, source_type=unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP, cubemap=cubes["Around"], cubemap_resolution=256,
         intensity=set_["around"], cast_shadows=False, lower_hemisphere_is_black=False)
    if set_["haze"]:
        haze(set_["haze"], cubes.get("Haze"))


def haze(about, sky):
    fog = give(put(unreal.ExponentialHeightFog, "Haze", "Set").component, fog_density=about["density"], fog_height_falloff=about["falloff"], fog_max_opacity=1.0, start_distance=0.0,
               fog_cutoff_distance=about["until"], fog_inscattering_luminance=linear([*about["light"], 1]), directional_inscattering_luminance=linear([0, 0, 0, 1]))
    if sky:
        give(fog, inscattering_color_cubemap=sky, inscattering_texture_tint=linear([about["strength"]] * 3 + [1]), fully_directional_inscattering_color_distance=0.0,
             non_directional_inscattering_color_distance=0.0)


def lamps(about):
    kinds = {"sun": unreal.DirectionalLight, "point": unreal.PointLight, "spot": unreal.SpotLight, "area": unreal.RectLight}
    for row in about["lamps"]:
        lamp = give(put(kinds[row["type"]], row["name"], "Lights", row["at"], row["turn"]).light_component, mobility=unreal.ComponentMobility.MOVABLE, cast_shadows=row["shadow"])
        lamp.set_light_color(linear([*row["color"], 1]), True)
        if row["type"] == "sun":
            give(lamp, intensity=row["strength"], light_source_angle=row["covers"], atmosphere_sun_light=False, dynamic_shadow_distance_movable_light=row["shadows"])
            continue
        give(lamp, intensity_units=unreal.LightUnits.CANDELAS, intensity=row["strength"], attenuation_radius=row["reach"])
        if row["type"] == "area":
            give(lamp, source_width=row["size"], source_height=row["size"], barn_door_length=0.0)
        else:
            give(lamp, source_radius=row["size"] / 2)
        if row["type"] == "spot":
            give(lamp, outer_cone_angle=row["outer"], inner_cone_angle=row["inner"])


def finish(about):
    """The exposure, the curve, the bloom and the corners of the picture. The light that goes around is in the pictures of the set."""
    volume = put(unreal.PostProcessVolume, "Finish", "Set")
    settings = volume.get_editor_property("settings")
    chosen = {"auto_exposure_method": unreal.AutoExposureMethod.AEM_MANUAL, "dynamic_global_illumination_method": unreal.DynamicGlobalIlluminationMethod.NONE,
              "reflection_method": unreal.ReflectionMethod.NONE, "bloom_method": unreal.BloomMethod.BM_SOG}
    for name, value in {**chosen, **about["picture"]}.items():
        if isinstance(value, list):
            value = unreal.Vector4(*value) if name == "color_gain" else linear(value)
        give(settings, **{f"override_{name}": True, name: value})
    give(volume, settings=settings, unbound=True)


# ----------------------------------------------------------------------------------------------------------------- the time line
class Timeline:
    def __init__(self, about, folder, name):
        self.about, self.folders = about, {}
        self.sequence = made = TOOLS.create_asset(name, folder, unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
        made.set_tick_resolution_directly(unreal.FrameRate(about["ticks"], 1))
        made.set_display_rate(unreal.FrameRate(about["fps"], 1))
        made.set_playback_start(0)
        made.set_playback_end(about["frames"])
        for part in ("view", "work"):
            getattr(made, f"set_{part}_range_start")(0.0)
            getattr(made, f"set_{part}_range_end")(about["frames"] / about["fps"])

    def folder(self, name):
        if name not in self.folders:
            self.folders[name] = self.sequence.add_root_folder_to_sequence(name)
        return self.folders[name]

    def bound(self, thing, folder=None):
        binding = self.sequence.add_possessable(thing)
        if folder:
            self.folder(folder).add_child_object_binding(binding)
        return binding

    def between(self, section, start, end):
        """Gives a section its ends, which may lie between two frames."""
        section.set_range(int(start), max(int(start) + 1, int(end)))
        if start != int(start) or end != int(end):
            section.set_start_frame_seconds(start / self.about["fps"])
            section.set_end_frame_seconds(end / self.about["fps"])
        return section

    def section(self, track, start, end):
        return self.between(track.add_section(), start, end)

    def only_inside(self, section):
        """Outside of it everything is as if there were no track."""
        options = section.get_editor_property("eval_options")
        give(section, eval_options=give(options, completion_mode=unreal.MovieSceneCompletionMode.RESTORE_STATE))

    @staticmethod
    def keys(channel, start, values):
        for i, value in enumerate(values):
            channel.add_key(unreal.FrameNumber(start + i), value, 0.0, AT_FRAME, EVEN)

    def property(self, binding, kind, path):
        track = binding.add_track(kind)
        track.set_property_name_and_path(path.rpartition(".")[2], path)
        return track

    def motions(self, body, plays, clips, binding):
        track = binding.add_track(unreal.MovieSceneSkeletalAnimationTrack)
        for row in plays:
            section, clip = track.add_section(), clips[row["clip"]]
            offset = max(0.0, min(row["offset"], clip.get_play_length() - 1e-4))  # at its very end it would begin again
            give(section, params=give(section.get_editor_property("params"), animation=clip, start_frame_offset=unreal.FrameNumber(round(offset * self.about["ticks"])),
                                      play_rate=unreal.MovieSceneTimeWarpExtensions.conv_play_rate_to_time_warp_variant(row["rate"])))
            self.between(section, row["from"], row["to"])  # a new rate has moved its end

    def effect(self, actor, row):
        section = self.section(self.property(self.bound(actor, "Effects"), unreal.MovieSceneFloatTrack, "Moment"), row["from"], row["to"])
        self.only_inside(section)
        begins, ticks = round(row["from"] * self.about["ticks"] / self.about["fps"]), round(row["seconds"] * self.about["ticks"])
        for tick, value in ((begins, 0.0), (begins + ticks, row["seconds"])):
            section.get_all_channels()[0].add_key(unreal.FrameNumber(tick), value, 0.0, TICK, EVEN)

    def screen(self, actor, row):
        section = self.section(self.property(self.bound(actor, "Interfaces"), unreal.MovieSceneBoolTrack, "bShown"), row["from"], row["to"])
        self.only_inside(section)
        section.get_all_channels()[0].add_key(unreal.FrameNumber(row["from"]), True, 0.0, AT_FRAME)

    def camera(self, actor, row):
        binding = self.bound(actor, "Cameras")
        section = self.section(binding.add_track(unreal.MovieScene3DTransformTrack), 0, self.about["frames"])
        give(section, use_quaternion_interpolation=True)
        for channel, values in zip(section.get_all_channels()[:6], zip(*row["moves"])):
            self.keys(channel, row["from"], values)
        lens = self.bound(actor.get_cine_camera_component())
        for path, values in (("CurrentFocalLength", row["focal"]), *([("FocusSettings.ManualFocusDistance", row["focus"])] if row["fStop"] else [])):
            if len(values) > 1:
                self.keys(self.section(self.property(lens, unreal.MovieSceneFloatTrack, path), 0, self.about["frames"]).get_all_channels()[0], row["from"], values)
        return self.sequence.get_binding_id(binding)

    def cuts(self, cameras):
        track = self.sequence.add_track(unreal.MovieSceneCameraCutTrack)
        for row, camera in zip(self.about["shots"], cameras):
            self.section(track, row["from"], row["to"]).set_camera_binding_id(camera)

    def voice(self, row, waves):
        track, ends = self.sequence.add_track(unreal.MovieSceneAudioTrack), []  # of the last sound in each line of the track
        track.set_display_name(row["name"])
        self.folder("Sounds").add_child_track(track)
        for clip in row["clips"]:
            line = next((i for i, end in enumerate(ends) if end <= clip["from"]), len(ends))
            ends[line:line + 1] = [clip["to"]]
            section = self.section(track, clip["from"], clip["to"])
            section.set_sound(waves[clip["take"]])
            section.set_row_index(line)
            section.set_is_active(not clip["muted"])
            section.get_all_channels()[0].set_default(clip["volume"])


def player(sequence):
    """The actor that plays the time line when the game begins."""
    actor = put(unreal.LevelSequenceActor, sequence.get_name(), "")
    actor.set_sequence(sequence)
    give(actor, playback_settings=give(actor.get_editor_property("playback_settings"), auto_play=True, pause_at_end=True, hide_player=True))


def sounds(about, root):
    out = {}
    for take in about["takes"]:
        bring(take["file"], f"{root}/Sounds", take["name"])
        out[take["name"]] = give(loaded(f"{root}/Sounds/{take['name']}"), looping=take["loop"])
    return out


# ---------------------------------------------------------------------------------------------------------------------- all of it
def build(about, root):
    """Makes everything below the folder `root`. The level is called like that folder."""
    name = root.rpartition("/")[2]
    models, waves = [Model(row, root) for row in about["models"]], sounds(about, root)
    if not LEVELS.save_map(LEVELS.new_blank_map(False), f"{root}/{name}"):
        raise RuntimeError(f"Unreal could not save the level {name}.")
    line, actors = Timeline(about, root, f"{name}_Sequence"), cast(about, models)
    held = holds(about, actors)
    for row in about["cast"]:
        actor, body, _ = actors[row["name"]]
        if row["plays"]:
            line.motions(body, row["plays"], models[row["model"]].clips, line.bound(actor, "Cast"))
    for actor, row in zip(effects(about, root, held), about["effects"]):
        line.effect(actor, row)
    for actor, row in zip(screens(about, root), about["screens"]):
        line.screen(actor, row)
    line.cuts([line.camera(actor, row) for actor, row in zip(cameras(about), about["shots"])])
    for row in about["voices"]:
        line.voice(row, waves)
    player(line.sequence)
    around = unreal.EditorLevelUtils.create_new_streaming_level(unreal.LevelStreamingAlwaysLoaded, f"{root}/{name}_Set", False)
    if not around:
        raise RuntimeError(f"Unreal could not make the level {name}_Set.")
    unreal.EditorLevelUtils.make_level_current(around)
    surroundings(about, root)
    lamps(about)
    finish(about)
    # Only these: people may have more open, and it is theirs to save.
    ours = [one for one in (*LEVELS.get_dirty_content_packages(), *LEVELS.get_dirty_map_packages()) if one.get_name().startswith(root + "/")]
    if not LEVELS.save_packages(ours, True):
        raise RuntimeError("Unreal could not save what was made. The log of the project says why.")


def made_anew(root, before):
    """Builds in the place of the assets `before`: all that is of this scene afterwards, as (object path, class)."""
    others = {path: digest(path) for path in there(root) - {*before}}
    # The time line goes first, for it names all the others. The plugin that builds interfaces keeps what people put into their fonts.
    for path in sorted(there(root) & {*before}, key=lambda path: (not path.endswith("_Sequence"), path)):
        if not path.startswith(f"{root}/Interfaces/") and not LIBRARY.delete_asset(package(path)):
            raise RuntimeError(f"Unreal could not replace {path}.")
    build(json.loads((HERE / "build.json").read_text(encoding="utf-8")), root)
    if lost := [path for path, was in others.items() if digest(path) != was]:
        raise RuntimeError("These assets are not of the scene, and it needs their names: " + ", ".join(sorted(lost)))
    return [(path, str(LIBRARY.find_asset_data(path).asset_class_path.asset_name)) for path in sorted(there(root) - {*others})]


def for_a_delivery():
    with open(os.environ["ASSETSTUDIO_JOB"], encoding="utf-8") as stream:
        job = json.load(stream)
    try:
        answer = {"assets": [{"path": path, "class": kind} for path, kind in made_anew(job["destination"], job["before"])]}
    except Exception as exc:
        unreal.log_error(traceback.format_exc())
        answer = {"error": str(exc)}
    with open(os.environ["ASSETSTUDIO_ANSWER"], "w", encoding="utf-8") as stream:
        json.dump(answer, stream)


def by_hand():
    root = f"/Game/AssetStudioAssets/{HERE.name}"
    before = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.is_file() else {}
    if changed := [path for path, was in before.items() if digest(path) not in (None, was)]:
        raise RuntimeError("These assets were changed in the project. Move them elsewhere or delete them, then run this again: " + ", ".join(changed))
    if unsaved := [one.get_name() for one in LEVELS.get_dirty_map_packages()]:
        raise RuntimeError("Save the open level first: " + ", ".join(unsaved))
    others = there(root) - {*before}
    try:
        made_anew(root, before)
    finally:  # what is half made is made anew the next time
        RECORD.write_text(json.dumps({path: digest(path) for path in sorted(there(root) - others)}, indent=1), encoding="utf-8")
    LEVELS.load_map(f"{root}/{HERE.name}")
    unreal.log(f"AssetStudio: {root} is ready.")


if __name__ == "__main__":
    if "ASSETSTUDIO_JOB" in os.environ:
        for_a_delivery()
    else:
        try:
            by_hand()
        except Exception as exc:
            unreal.EditorDialog.show_message("AssetStudio", str(exc), unreal.AppMsgType.OK)
            raise
