"""Unreal Engine 5.8: builds a level from an AssetStudio scene bundle: characters with their clip, effects at their bones,
sounds, camera and basic light, all on the clock of one Studio Scene actor. Press Play to watch it.

1. Close the editor and put `Plugins/AssetStudioVfx` of this bundle into the project. Open the project again; the README of
   the plugin's effects says whether the plugin has to be compiled.
2. Run this file: Tools, Execute Python Script. The level is /Game/AssetStudioScenes/<scene>/<scene>.

Run again, it replaces what it made before and leaves everything else in the level alone.
"""
import hashlib
import json
import math
from pathlib import Path

import unreal

ROOT = Path(__file__).resolve().parent
MADE = "AssetStudioScene"  # the tag of every actor this script puts into the level
# How the engine's glTF importer writes the name of a bone.
BONE_NAMES = str.maketrans({" ": "-", **dict.fromkeys("!\"#$%&'()+,./:;=@[]^`{|}~", "_")})


def world(x, y, z):
    """Metres of the scene file (y up, z ahead) to Unreal's centimetres (z up, x ahead)."""
    return unreal.Vector(z * 100, -x * 100, y * 100)


def level_actors():
    return unreal.get_editor_subsystem(unreal.EditorActorSubsystem)


def spawn(kind, name, at=(0, 0, 0)):
    actor = level_actors().spawn_actor_from_class(kind, world(*at))
    actor.set_actor_label(name)
    actor.set_folder_path("AssetStudio")
    actor.tags = [MADE]
    actor.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    return actor


def bring(file, folder, pipelines=()):
    """The assets that the engine makes of a file. The folder is named after the content, so nothing of another file is in it."""
    folder += "_" + hashlib.sha256(file.read_bytes()).hexdigest()[:12]
    task = unreal.AssetImportTask()
    task.filename, task.destination_path = str(file), folder
    task.automated = task.replace_existing = task.save = True
    if pipelines:
        task.options = unreal.InterchangePipelineStackOverride()
        for one in pipelines:
            task.options.add_pipeline(one)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    # The task does not name what was there before and stayed as it is.
    made = [unreal.load_asset(path) for path in unreal.EditorAssetLibrary.list_assets(folder)]
    if not made:
        raise RuntimeError(f"Unreal could not import {file}. The output log says why.")
    return made


def moving():
    """The engine's pipelines for glTF, with every mesh as a skeletal one: what hangs at a bone or turns at a hinge would
    otherwise stay where it was in the first moment."""
    pipeline = unreal.InterchangeGenericAssetsPipeline()
    pipeline.get_editor_property("common_meshes_properties").set_editor_property("force_all_mesh_as_type", unreal.InterchangeForceMeshType.IFMT_SKELETAL_MESH)
    return pipeline, unreal.load_asset("/Interchange/Pipelines/DefaultGLTFPipeline")


def at(row):
    return row.get("x", 0), row.get("y", 0), row.get("z", 0)


def place(actor, row):
    actor.set_actor_rotation(unreal.Rotator(roll=0, pitch=0, yaw=-row.get("rotation", 0)), False)
    actor.set_actor_scale3d(unreal.Vector(1, 1, 1) * row.get("scale", 1))


def body(kind, asset, holder, row):
    """A mesh of a model. The importer lets a model look along y, the scene along x."""
    actor = spawn(kind, f"{row['id']}_{asset.get_name()}")
    keep = unreal.AttachmentRule.KEEP_RELATIVE
    actor.attach_to_actor(holder, "", keep, keep, keep, False)
    actor.set_actor_relative_location(unreal.Vector(), False, False)
    actor.set_actor_relative_rotation(unreal.Rotator(roll=0, pitch=0, yaw=-90), False, False)
    actor.set_actor_relative_scale3d(unreal.Vector(1, 1, 1))
    if not row.get("visible", True):
        actor.set_actor_hidden_in_game(True)
        actor.set_is_temporarily_hidden_in_editor(True)
    return actor


def model(row, folder, fps):
    """The actor that stands for the model, the actors with its skeletal meshes, and their motions."""
    made = bring(ROOT / row["bundlePath"], folder, moving() if row["clipName"] else ())
    kinds = {kind: [a for a in made if isinstance(a, kind)] for kind in (unreal.SkeletalMesh, unreal.StaticMesh, unreal.AnimSequence)}
    holder = spawn(unreal.TargetPoint, row["id"], at(row))
    place(holder, row)
    for mesh in kinds[unreal.StaticMesh]:
        body(unreal.StaticMeshActor, mesh, holder, row).static_mesh_component.set_static_mesh(mesh)
    bodies, motions = [], []
    for mesh in kinds[unreal.SkeletalMesh]:
        actor = body(unreal.SkeletalMeshActor, mesh, holder, row)
        part = actor.skeletal_mesh_component
        part.set_skeletal_mesh_asset(mesh)
        part.set_editor_property("visibility_based_anim_tick_option", unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        bodies.append(part)
        clips = [c for c in kinds[unreal.AnimSequence] if c.get_editor_property("skeleton") == mesh.get_editor_property("skeleton")]
        if len(clips) > 1:
            raise RuntimeError(f"{row['id']}: Unreal made {len(clips)} clips for {mesh.get_name()}, one was expected")
        for clip in clips:
            motions.append(unreal.StudioSceneMotion(body=actor, clip=clip, start=row["startFrame"] / fps, speed=row["speed"], loop=row.get("loop", True)))
    if row["clipName"] and not motions:
        raise RuntimeError(f"{row['id']}: Unreal imported no clip of {row['bundlePath']}. The output log says why.")
    return holder, bodies, motions


def seat(binding, wanted_by, models):
    """The place that a binding names."""
    if binding["actorId"] not in models:
        raise RuntimeError(f"Missing actor {binding['actorId']} for {wanted_by}")
    holder, bodies = models[binding["actorId"]]
    x, y, z = binding.get("offset", (0, 0, 0))
    # "Root" is the actor itself.
    if binding["boneName"] == "Root":
        return unreal.StudioScenePlace(actor=holder, offset=world(x, y, z))
    bone = binding["boneName"].translate(BONE_NAMES)
    if not any(part.does_socket_exist(bone) for part in bodies):
        raise RuntimeError(f"Actor {binding['actorId']} has no bone {binding['boneName']} for {wanted_by}")
    # The axes of a bone keep the order of the model's.
    return unreal.StudioScenePlace(actor=holder, bone=bone, offset=unreal.Vector(x * 100, z * 100, y * 100))


def effect(row, data, models, fps):
    actor = spawn(unreal.StudioEffect, row["id"], at(row))
    place(actor, row)
    player = actor.get_editor_property("player")
    player.set_editor_property("auto_play", False)
    player.set_editor_property("intensity", row.get("intensity", 1))
    player.set_editor_property("quality", {"low": unreal.StudioEffectQuality.LOW, "medium": unreal.StudioEffectQuality.MEDIUM, "high": unreal.StudioEffectQuality.HIGH}[row["quality"]])
    player.set_editor_property("effect", data)
    track = unreal.StudioSceneEffect(effect=actor, start=row["startFrame"] / fps, visible=row.get("visible", True))
    held = row.get("socketBinding")
    if held:
        track.holder = seat(held, row["id"], models)
        track.detach_at_start = held["mode"] == "detach_at_start"
    bound = row.get("pointBindings") or []
    unknown = {p["point"] for p in bound} - {str(name) for name in player.get_points()}
    if unknown:
        raise RuntimeError(f"Effect {row['id']} has no outside point {', '.join(sorted(unknown))}")
    track.points = {p["point"]: seat(p, f"{row['id']}, {p['point']}", models) for p in bound}
    return track


def backdrop(folder):
    """A dark dome around the scene. A level has no colour of its own where nothing stands."""
    lib, path = unreal.MaterialEditingLibrary, f"{folder}/M_Backdrop"
    paint = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if not paint:
        paint = unreal.AssetToolsHelpers.get_asset_tools().create_asset("M_Backdrop", folder, unreal.Material, unreal.MaterialFactoryNew())
        paint.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        paint.set_editor_property("two_sided", True)
        colour = lib.create_material_expression(paint, unreal.MaterialExpressionConstant3Vector, -300, 0)
        colour.set_editor_property("constant", unreal.LinearColor(0.0044, 0.0057, 0.0083, 1))
        lib.connect_material_property(colour, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        lib.recompile_material(paint)
        unreal.EditorAssetLibrary.save_loaded_asset(paint)
    dome = spawn(unreal.StaticMeshActor, "Backdrop").static_mesh_component
    dome.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Sphere"))
    dome.set_material(0, paint)
    dome.set_world_scale3d(unreal.Vector(1000, 1000, 1000))
    # Only a picture: it must not keep the ambient light from what stands inside.
    dome.set_cast_shadow(False)
    for name in ("affect_dynamic_indirect_lighting", "affect_distance_field_lighting", "visible_in_ray_tracing"):
        dome.set_editor_property(name, False)
    dome.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)


def look(view):
    """Basic light and the camera of the scene. Its exposure is fixed, so that a bright effect does not darken the rest."""
    sun = spawn(unreal.DirectionalLight, "Key Light")
    sun.set_actor_rotation(unreal.MathLibrary.make_rot_from_x(world(0.33, -0.79, -0.52)), False)
    sun.light_component.set_intensity(3)
    sky = spawn(unreal.SkyLight, "Ambient Light").light_component
    sky.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
    sky.set_editor_property("lower_hemisphere_is_black", False)
    sky.set_cubemap(unreal.load_asset("/Engine/EngineResources/GrayLightTextureCube"))
    sky.set_intensity(0.5)
    camera = spawn(unreal.CameraActor, "Camera", view["position"])
    camera.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(world(*view["position"]), world(*view["target"])), False)
    camera.set_editor_property("auto_activate_for_player", unreal.AutoReceiveInput.PLAYER0)
    lens = camera.camera_component
    # The scene names the angle from top to bottom, Unreal the one from side to side.
    lens.set_editor_property("constrain_aspect_ratio", False)
    lens.set_editor_property("aspect_ratio", 16 / 9)
    lens.set_editor_property("field_of_view", math.degrees(2 * math.atan(math.tan(math.radians(view["fov"] / 2)) * 16 / 9)))
    lens.set_editor_property("override_aspect_ratio_axis_constraint", True)
    lens.set_editor_property("aspect_ratio_axis_constraint", unreal.AspectRatioAxisConstraint.ASPECT_RATIO_MAINTAIN_YFOV)
    fixed = unreal.PostProcessSettings()
    for key, value in dict(auto_exposure_method=unreal.AutoExposureMethod.AEM_MANUAL, auto_exposure_apply_physical_camera_exposure=False, auto_exposure_bias=0.0).items():
        fixed.set_editor_property("override_" + key, True)
        fixed.set_editor_property(key, value)
    lens.set_editor_property("post_process_settings", fixed)
    return camera


def open_level(path):
    """The level of the scene, without what an earlier run put there."""
    unsaved = [name for name in (str(package.get_name()) for package in unreal.EditorLoadingAndSavingUtils.get_dirty_map_packages()) if name != path]
    if unsaved:
        raise RuntimeError(f"Save the level you are working on first: {', '.join(unsaved)}")
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world().get_path_name().split(".")[0] != path:
        known = unreal.EditorAssetLibrary.does_asset_exist(path)
        if not (levels.load_level(path) if known else levels.new_level(path)):
            raise RuntimeError("Unreal could not open " + path)
    for actor in level_actors().get_all_level_actors():
        if MADE in [str(tag) for tag in actor.tags]:
            level_actors().destroy_actor(actor)
    return levels


def main():
    data = json.loads((ROOT / "scene_timeline.json").read_text(encoding="utf-8"))
    if data["targetEngine"] != "unreal":
        raise RuntimeError(f"This bundle was exported for {data['targetEngine']}, not for unreal")
    if not hasattr(unreal, "StudioScene"):
        raise RuntimeError("Close the editor, put Plugins/AssetStudioVfx of this bundle into the project, open it again and run this script once more.")
    if data["licence"] == "non-commercial":
        unreal.log("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).")
    name, fps = data["sceneName"], data["fps"]
    folder = f"/Game/AssetStudioScenes/{name}"
    path = f"{folder}/{name}"
    levels = open_level(path)
    models, motions = {}, []
    for index, row in enumerate(data["actors"], 1):
        holder, bodies, moves = model(row, f"{folder}/Actors/actor_{index}", fps)
        models[row["id"]] = holder, bodies
        motions += moves
    tracks = []
    for index, row in enumerate(data["vfxItems"], 1):
        (asset,) = bring(ROOT / row["scene"], f"{folder}/Effects/effect_{index}")
        tracks.append(effect(row, asset, models, fps))
    sounds = []
    for index, row in enumerate(data["audioClips"], 1):
        (wave,) = bring(ROOT / row["bundlePath"], f"{folder}/Audio/cue_{index}")
        sounds.append(unreal.StudioSceneSound(sound=wave, start=row["startFrame"] / fps, volume=row.get("volume", 1), muted=bool(row.get("muted"))))
    backdrop(folder)
    scene = spawn(unreal.StudioScene, name)
    for key, value in dict(duration=data["durationFrames"] / fps, view=look(data["camera"]), motions=motions, effects=tracks, sounds=sounds).items():
        scene.set_editor_property(key, value)
    scene.evaluate_at(0)
    if scene.get_problem():
        raise RuntimeError(scene.get_problem())
    if not levels.save_current_level():
        raise RuntimeError("Unreal could not save " + path)
    unreal.log(f"AssetStudio: assembled {path}. Press Play to watch it.")
    return scene


if __name__ == "__main__":
    main()
