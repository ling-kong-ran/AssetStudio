"""Runtime source shipped with scene bundles. Kept in Python for frozen desktop builds."""

GODOT_PROJECT = """config_version=5

[application]
config/name="AssetStudio Scene"
run/main_scene="res://main.tscn"

[display]
window/size/viewport_width=1280
window/size/viewport_height=720

[rendering]
renderer/rendering_method="gl_compatibility"
environment/defaults/default_clear_color=Color(0.055, 0.068, 0.088, 1)
"""

GODOT_MAIN = """[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://timeline.gd" id="1_script"]

[node name="AssetStudio" type="Node3D"]
script = ExtResource("1_script")
"""

GODOT_SCRIPT = r'''extends Node3D

var timeline: Dictionary
var actors: Dictionary = {}
var tracks: Array = []
var effects: Array = []
var cues: Array = []
var bindings: Array = []
var elapsed := 0.0
var fps := 30.0
var duration := 6.0
var camera: Camera3D
var view: Transform3D
var failures: Array[String] = []

func report(message: String) -> void:
    failures.append(message)
    push_error(message)

# Godot's importer replaces the characters it does not allow in a bone name; bindings carry the name from the model file.
func imported_bone_name(file_name: String) -> String:
    return file_name.replace(":", "_").replace("/", "_")

func xyz(v: Array) -> Vector3:
    return Vector3(v[0], v[1], v[2])

func _ready() -> void:
    timeline = JSON.parse_string(FileAccess.get_file_as_string("res://scene_timeline.json"))
    if str(timeline.get("licence", "")) == "non-commercial":
        print("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).")
    fps = float(timeline.fps)
    duration = float(timeline.durationFrames) / fps
    var key := DirectionalLight3D.new()
    key.rotation_degrees = Vector3(-52, -32, 0)
    key.light_energy = 1.65
    add_child(key)
    var world := WorldEnvironment.new()
    world.environment = Environment.new()
    world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    world.environment.ambient_light_color = Color(0.8, 0.85, 1.0)
    world.environment.ambient_light_energy = 0.6
    add_child(world)
    camera = Camera3D.new()
    camera.fov = float(timeline.camera.fov)
    camera.position = xyz(timeline.camera.position)
    add_child(camera)
    camera.look_at(xyz(timeline.camera.target))
    camera.current = true
    view = camera.transform
    for actor in timeline.actors:
        load_model(actor)
    for effect in timeline.vfxItems:
        load_effect(effect)
    for cue in timeline.audioClips:
        var audio := AudioStreamPlayer.new()
        audio.name = str(cue.id)
        audio.stream = load("res://" + cue.bundlePath) as AudioStream
        if audio.stream == null:
            report("Cannot open " + str(cue.bundlePath))
            audio.free()
            continue
        audio.volume_db = linear_to_db(maxf(0.00001, float(cue.get("volume", 1.0))))
        add_child(audio)
        cues.append({"audio": audio, "start": float(cue.get("startFrame", 0)) / fps,
            "muted": cue.get("muted", false) or float(cue.get("volume", 1.0)) <= 0, "fired": false})
    play_at(0.0)

func place(row: Dictionary, instance: Node) -> Node3D:
    var pivot := Node3D.new()
    pivot.name = str(row.id)
    pivot.position = Vector3(row.get("x", 0), row.get("y", 0), row.get("z", 0))
    pivot.rotation_degrees.y = float(row.get("rotation", 0))
    pivot.scale = Vector3.ONE * float(row.get("scale", 1))
    pivot.add_child(instance)
    add_child(pivot)
    return pivot

func bind(pivot: Node3D, row: Dictionary) -> void:
    var binding: Dictionary = row.get("socketBinding", {})
    if binding.is_empty():
        return
    var seat := socket(binding, str(row.id))
    if not seat.is_empty():
        seat.merge({"pivot": pivot, "detach": binding.mode == "detach_at_start", "start": float(row.startFrame) / fps, "frozen": false})
        bindings.append(seat)

# The actor and the bone a binding names, or nothing.
func socket(binding: Dictionary, wanted_by: String) -> Dictionary:
    var actor: Node3D = actors.get(binding.actorId)
    if actor == null:
        report("Missing actor " + str(binding.actorId) + " for " + wanted_by)
        return {}
    var skeleton: Skeleton3D
    var bone := -1
    if str(binding.boneName) != "Root":
        var wanted := imported_bone_name(str(binding.boneName))
        for found in actor.find_children("*", "Skeleton3D", true, false):
            skeleton = found
            bone = skeleton.find_bone(wanted)
            if bone >= 0:
                break
        if bone < 0:
            report("Missing socket bone " + wanted + " on actor " + str(binding.actorId))
            return {}
    return {"actor": actor, "skeleton": skeleton, "bone": bone}

func where(link: Dictionary) -> Transform3D:
    return link.actor.global_transform if link.bone < 0 else link.skeleton.global_transform * link.skeleton.get_bone_global_pose(link.bone)

func load_effect(row: Dictionary) -> void:
    var packed := load("res://" + str(row.scene)) as PackedScene
    if packed == null:
        report("Cannot open " + str(row.scene))
        return
    # Not typed: a scene without effects does not bring their player.
    var effect = packed.instantiate()
    effect.auto_play = false
    effect.quality = ["low", "medium", "high"].find(row.quality)
    effect.intensity = float(row.get("intensity", 1.0))
    var pivot := place(row, effect)
    if effect.problem != "":
        report(str(row.id) + ": " + effect.problem)
    bind(pivot, row)
    var points: Array[Dictionary] = []
    for binding in row.get("pointBindings", []):
        var seat := socket(binding, str(row.id) + ", " + str(binding.point))
        if not seat.is_empty():
            seat.merge({"point": str(binding.point), "offset": xyz(binding.get("offset", [0, 0, 0]))})
            points.append(seat)
    effects.append({"id": str(row.id), "pivot": pivot, "effect": effect, "points": points, "start": float(row.startFrame) / fps,
        "visible": row.get("visible", true)})

func load_model(row: Dictionary) -> void:
    var packed := load("res://" + row.bundlePath) as PackedScene
    if not packed:
        report("Cannot open " + str(row.bundlePath))
        return
    var instance := packed.instantiate()
    var pivot := place(row, instance)
    actors[row.id] = pivot
    pivot.visible = row.get("visible", true)
    var players := instance.find_children("*", "AnimationPlayer", true, false)
    var clip: String = str(row.get("clipName", ""))
    if players.is_empty():
        if not clip.is_empty():
            report("No animation player for " + str(row.id))
        return
    var player: AnimationPlayer = players[0]
    if not clip.is_empty() and not player.has_animation(clip):
        push_error("Missing clip " + clip + " for " + str(row.id))
        report("Missing clip " + clip + " for " + str(row.id))
        return
    if clip.is_empty():
        return
    player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
    player.play(clip)
    tracks.append({"node": pivot, "player": player, "length": player.get_animation(clip).length,
        "start": float(row.get("startFrame", 0)) / fps,
        "speed": float(row.get("speed", 1.0)), "loop": row.get("loop", true)})

func play_at(seconds: float) -> void:
    for track in tracks:
        var t := maxf(0, seconds - track.start) * float(track.speed)
        if track.loop and track.length > 0.0:
            t = fmod(t, track.length)
        track.player.seek(minf(t, track.length), true)
    for link in bindings:
        if seconds < link.start:
            link.frozen = false
        if not link.frozen:
            link.pivot.global_position = where(link).origin
            link.frozen = link.detach and seconds >= link.start
    for row in effects:
        row.pivot.visible = row.visible and seconds >= row.start
        if row.pivot.visible:
            for link in row.points:
                # The offset is in metres, however large the bone is drawn.
                var at := where(link)
                row.effect.set_point(link.point, at.origin + at.basis.get_rotation_quaternion() * link.offset)
            # Effects are drawn at 30 frames a second whatever the rate of the scene.
            row.effect.seek((seconds - row.start) * 30.0)
    camera.transform = view
    var shake := Vector4.ZERO
    for row in effects:
        if row.pivot.visible:
            shake += row.effect.camera_shake(view.origin)
    camera.translate_object_local(Vector3(shake.x, shake.y, shake.z))
    camera.rotate_object_local(Vector3.BACK, deg_to_rad(shake.w))
    for cue in cues:
        if seconds < cue.start:
            cue.fired = false
            cue.audio.stop()
        elif not cue.muted and not cue.fired:
            cue.fired = true
            if seconds - cue.start < cue.audio.stream.get_length():
                cue.audio.play(seconds - cue.start)

func _process(delta: float) -> void:
    elapsed += delta
    if elapsed >= duration:
        elapsed = fmod(elapsed, duration)
        for cue in cues:
            cue.fired = false
            cue.audio.stop()
        for link in bindings:
            link.frozen = false
    play_at(elapsed)
'''

CHECK_BUNDLE = '''"""Run with Python 3 to check the files before manually importing them into the editor."""
from pathlib import Path
import json

base = Path(__file__).resolve().parent
manifest = json.loads((base / "scene_timeline.json").read_text(encoding="utf-8"))
if manifest.get("licence") == "non-commercial":
    print("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).")
for role in ("actors", "audioClips"):
    for row in manifest[role]:
        path = base / row["bundlePath"]
        with path.open("rb") as handle:
            if handle.read(4) != (b"RIFF" if role == "audioClips" else b"glTF"):
                raise ValueError("Invalid file: " + str(path))
    print(role, len(manifest[role]))
print("Files verified. Import GLB and WAV in the editor and apply scene_timeline.json manually.")
'''

BLENDER_SCRIPT = r'''"""Run in a new Blender scene. No existing objects are deleted."""
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector

root = Path(__file__).resolve().parent
data = json.loads((root / "scene_timeline.json").read_text(encoding="utf-8"))
if data.get("licence") == "non-commercial":
    print("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).")
scene = bpy.context.scene
scene.render.fps = data["fps"]
scene.render.fps_base = 1
scene.frame_start = 0
scene.frame_end = data["durationFrames"] - 1

def blender_xyz(xyz):
    return Vector((xyz[0], -xyz[2], xyz[1]))

def import_actor(row):
    old = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(root / row["bundlePath"]))
    imported = set(scene.objects) - old
    if not imported:
        raise RuntimeError("Cannot load " + row["bundlePath"])
    pivot = bpy.data.objects.new(row["id"], None)
    scene.collection.objects.link(pivot)
    pivot.location = blender_xyz([row["x"], row["y"], row["z"]])
    pivot.rotation_euler[2] = math.radians(row["rotation"])
    pivot.scale = (row["scale"],) * 3
    for obj in imported:
        if obj.parent not in imported:
            obj.parent = pivot
        if not row.get("visible", True):
            obj.hide_render = obj.hide_viewport = True
        animation = obj.animation_data
        if not animation or not row["clipName"]:
            continue
        if not animation.nla_tracks and animation.action:
            action = animation.action
            track = animation.nla_tracks.new()
            track.strips.new(action.name, 0, action)
        strips = [(t, s) for t in animation.nla_tracks for s in t.strips if s.action]
        if not strips:
            continue
        selected = next(((t, s) for t, s in strips if s.action.name == row["clipName"]
                         or s.action.name.startswith(row["clipName"] + ".")), None)
        if selected is None and len(strips) != 1:
            raise RuntimeError("Missing animation " + row["clipName"])
        track, strip = selected or strips[0]
        animation.action = None
        animation.use_nla = True
        for other in animation.nla_tracks:
            other.mute = other != track
        strip.frame_start = row["startFrame"]
        strip.scale = 1 / row["speed"]
        strip.extrapolation = "HOLD"
        if row.get("loop", True):
            period = max(1, strip.frame_end - strip.frame_start)
            strip.repeat = max(1, math.ceil((scene.frame_end - strip.frame_start) / period))
    scene.timeline_markers.new(row["id"], frame=row["startFrame"])

for actor in data["actors"]:
    import_actor(actor)
if data["audioClips"]:
    editor = scene.sequence_editor_create()
    strips = editor.strips if hasattr(editor, "strips") else editor.sequences
    for channel, cue in enumerate(data["audioClips"], 1):
        audio = strips.new_sound(cue["id"], str(root / cue["bundlePath"]), channel, cue["startFrame"])
        audio.volume = float(cue.get("volume", 1))
        audio.mute = bool(cue.get("muted", False))
camera = data["camera"]
cam = bpy.data.objects.new("Director Camera", bpy.data.cameras.new("Director"))
scene.collection.objects.link(cam)
cam.location = blender_xyz(camera["position"])
cam.rotation_euler = (blender_xyz(camera["target"]) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.sensor_fit = "VERTICAL"
cam.data.angle_y = math.radians(camera["fov"])
scene.camera = cam
scene.frame_set(0)
print("AssetStudio scene ready:", data["sceneName"])
'''

UNREAL_SCENE_SCRIPT = r'''"""Unreal Engine 5.8: imports the characters (SkeletalMesh and AnimSequence) and effects of an AssetStudio scene bundle.

Where and when they stand is in `scene_timeline.json`. Effects need the plugin of this bundle: close the editor,
put `Plugins/AssetStudioVfx` into the project and open it again before running this script. The README of each effect says
whether the plugin has to be compiled.
"""
import json
from pathlib import Path

import unreal

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "scene_timeline.json").read_text(encoding="utf-8"))
DEST_ROOT = f"/Game/AssetStudioScenes/{MANIFEST.get('sceneName', 'Scene')}"


def _import(file: Path, dest_path: str) -> list:
    task = unreal.AssetImportTask()
    task.filename = str(file)
    task.destination_path = dest_path
    task.automated = True
    task.save = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = list(task.get_editor_property("imported_object_paths") or [])
    if not paths:
        raise RuntimeError(f"Unreal could not import {file}. The output log says why.")
    return paths


def main() -> dict:
    if MANIFEST.get("licence") == "non-commercial":
        unreal.log("AssetStudio: exported under a non-commercial licence.")
    effects = MANIFEST["vfxItems"]
    if effects and not hasattr(unreal, "StudioEffectData"):
        raise RuntimeError("Close the editor, put Plugins/AssetStudioVfx of this bundle into the project, open it again and run this script once more.")
    imported_actors = {}
    for actor in MANIFEST.get("actors", []):
        glb = ROOT / actor["bundlePath"]
        imported_actors[actor["id"]] = _import(glb, f"{DEST_ROOT}/Actors/{actor['id']}")
    imported_effects = {item["id"]: _import(ROOT / item["scene"], f"{DEST_ROOT}/Effects/{item['id']}") for item in effects}

    unreal.log(f"AssetStudio scene assembled: {MANIFEST.get('sceneName')} (actors={len(imported_actors)}, effects={len(imported_effects)})")
    return {"actors": imported_actors, "effects": imported_effects, "combatSync": MANIFEST["combatSync"]}


if __name__ == "__main__":
    main()
'''

