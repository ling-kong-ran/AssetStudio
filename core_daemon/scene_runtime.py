"""Runtime source shipped with scene bundles. Kept in Python for frozen desktop builds."""

# The picture has the size of the scene; the window it is shown in fits on a screen.
GODOT_PROJECT = """config_version=5

[application]
config/name="AssetStudio Scene"
run/main_scene="res://main.tscn"

[display]
window/size/viewport_width={width}
window/size/viewport_height={height}
window/size/window_width_override={window_width}
window/size/window_height_override={window_height}
window/stretch/mode="canvas_items"
window/stretch/aspect="keep"

[rendering]
renderer/rendering_method="forward_plus"
environment/defaults/default_clear_color=Color(0.055, 0.068, 0.088, 1)
"""

# Beside every model: Godot cuts "loop" and "cycle" off the names of clips unless it is told not to, and the timeline asks for them by name.
GODOT_MODEL_IMPORT = """[remap]

importer="scene"
type="PackedScene"

[params]

nodes/use_name_suffixes=false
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
    fps = float(timeline.fps)
    duration = float(timeline.frames) / fps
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
    add_child(camera)
    camera.current = true
    for actor in timeline.actors:
        load_model(actor)
    for effect in timeline.vfxItems:
        load_effect(effect)
    for cue in timeline.audioClips:
        var audio := AudioStreamPlayer.new()
        audio.name = str(cue.id)
        audio.stream = load("res://" + cue.bundlePath) as AudioStreamWAV
        if audio.stream == null:
            report("Cannot open " + str(cue.bundlePath))
            audio.free()
            continue
        if audio.stream.loop_mode != AudioStreamWAV.LOOP_DISABLED:  # a cue is heard once
            audio.stream = audio.stream.duplicate()
            audio.stream.loop_mode = AudioStreamWAV.LOOP_DISABLED
        audio.volume_db = linear_to_db(maxf(0.00001, float(cue.get("volume", 1.0))))
        add_child(audio)
        cues.append({"audio": audio, "start": float(cue.get("startFrame", 0)) / fps,
            "muted": cue.get("muted", false) or float(cue.get("volume", 1.0)) <= 0, "fired": false})
    play_at(0.0)

# The camera of every frame is written down; between two frames it goes over evenly, except where the picture cuts.
func look(seconds: float) -> void:
    var track: Dictionary = timeline.camera
    var last := int(timeline.frames) - 1
    var at := clampf(seconds * fps + 0.0001, 0.0, last)
    var frame := int(at)
    var next := mini(frame + 1, last)
    var share := at - frame if not track.cuts.has(float(next)) else 0.0
    var p: Array = track.position
    var q: Array = track.rotation
    camera.position = Vector3(p[3 * frame], p[3 * frame + 1], p[3 * frame + 2]).lerp(Vector3(p[3 * next], p[3 * next + 1], p[3 * next + 2]), share)
    camera.quaternion = Quaternion(q[4 * frame], q[4 * frame + 1], q[4 * frame + 2], q[4 * frame + 3]).normalized().slerp(
        Quaternion(q[4 * next], q[4 * next + 1], q[4 * next + 2], q[4 * next + 3]).normalized(), share)
    camera.fov = lerpf(track.fov[frame], track.fov[next], share)

func place(row: Dictionary, instance: Node) -> Node3D:
    var pivot := Node3D.new()
    pivot.name = str(row.id)
    pivot.position = Vector3(row.get("x", 0), row.get("y", 0), row.get("z", 0))
    pivot.rotation_degrees.y = float(row.get("rotation", 0))
    pivot.scale = Vector3.ONE * float(row.get("scale", 1))
    if row.has("pivot"):
        # The point of the model that stands at the place of the actor.
        var middle := Node3D.new()
        middle.position = -xyz(row.pivot)
        middle.add_child(instance)
        instance = middle
    pivot.add_child(instance)
    add_child(pivot)
    return pivot

func bind(pivot: Node3D, row: Dictionary) -> void:
    var binding: Dictionary = row.get("socketBinding", {})
    if binding.is_empty():
        return
    var seat := socket(binding, str(row.id))
    if not seat.is_empty():
        seat.merge({"pivot": pivot, "offset": pivot.position, "detach": binding.mode == "detach_at_start", "start": float(row.startFrame) / fps, "frozen": false})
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

# The offset is in metres along the axes of the bone, however large the bone is drawn.
func beside(link: Dictionary) -> Vector3:
    var at := where(link)
    return at.origin + at.basis.get_rotation_quaternion() * link.offset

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
            link.pivot.global_position = beside(link)
            link.frozen = link.detach and seconds >= link.start
    for row in effects:
        row.pivot.visible = row.visible and seconds >= row.start
        if row.pivot.visible:
            for link in row.points:
                row.effect.set_point(link.point, beside(link))
            # Effects are drawn at 30 frames a second whatever the rate of the scene.
            row.effect.seek((seconds - row.start) * 30.0)
    look(seconds)
    var shake := Vector4.ZERO
    for row in effects:
        if row.pivot.visible:
            shake += row.effect.camera_shake(camera.position)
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
from mathutils import Matrix, Quaternion, Vector

root = Path(__file__).resolve().parent
data = json.loads((root / "scene_timeline.json").read_text(encoding="utf-8"))
scene = bpy.context.scene
scene.render.fps = data["fps"]
scene.render.fps_base = 1
scene.frame_start = 0
scene.frame_end = data["frames"] - 1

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
    middle = bpy.data.objects.new(row["id"] + " Pivot", None)
    scene.collection.objects.link(middle)
    middle.parent = pivot
    middle.location = -blender_xyz(row["pivot"])
    for obj in imported:
        if obj.parent not in imported:
            obj.parent = middle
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
    ends = []  # where the last sound of every channel ends: there are only 128 of them
    for cue in sorted(data["audioClips"], key=lambda cue: cue["startFrame"]):
        channel = next((n for n, end in enumerate(ends) if end <= cue["startFrame"]), len(ends))
        audio = strips.new_sound(cue["id"], str(root / cue["bundlePath"]), channel + 1, cue["startFrame"])
        audio.volume = float(cue.get("volume", 1))
        audio.mute = bool(cue.get("muted", False))
        ends[channel:channel + 1] = [audio.frame_final_end]
camera = data["camera"]
cam = bpy.data.objects.new("Director Camera", bpy.data.cameras.new("Director"))
scene.collection.objects.link(cam)
cam.rotation_mode = "QUATERNION"
cam.data.sensor_fit = "VERTICAL"
scene.render.resolution_x, scene.render.resolution_y = camera["width"], camera["height"]
upright = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0))).to_quaternion()
known = None
for frame in range(data["frames"]):
    p, q = camera["position"][3 * frame:3 * frame + 3], camera["rotation"][4 * frame:4 * frame + 4]
    now = p, q, camera["fov"][frame]
    ahead = frame + 1 < data["frames"] and (camera["position"][3 * frame + 3:3 * frame + 6], camera["rotation"][4 * frame + 4:4 * frame + 8], camera["fov"][frame + 1])
    if now == known and (not ahead or ahead == now):
        continue
    known = now
    cam.location = blender_xyz(p)
    cam.rotation_quaternion = upright @ Quaternion((q[3], q[0], q[1], q[2]))
    cam.data.angle_y = math.radians(camera["fov"][frame])
    for owner, path in ((cam, "location"), (cam, "rotation_quaternion"), (cam.data, "lens")):
        owner.keyframe_insert(path, frame=frame)
# Every frame has its camera, so nothing is rounded off between two keys; into a cut the last one holds.
def curves(owner):
    action = owner.animation_data.action
    if hasattr(action, "fcurves"):
        return action.fcurves
    return [curve for layer in action.layers for strip in layer.strips for bag in strip.channelbags for curve in bag.fcurves]
for owner in (cam, cam.data):
    for curve in curves(owner):
        for key in curve.keyframe_points:
            key.interpolation = "CONSTANT" if round(key.co[0]) + 1 in camera["cuts"] else "LINEAR"
scene.camera = cam
scene.frame_set(0)
print("AssetStudio scene ready:", data["sceneName"])
'''
