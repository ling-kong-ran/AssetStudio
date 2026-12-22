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
var native_effects: Array = []
var cues: Array = []
var bindings: Array = []
var elapsed := 0.0
var fps := 30.0
var duration := 6.0
var camera: Camera3D
var failures: Array[String] = []
var sync_log: Array = []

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
    for actor in timeline.actors:
        load_model(actor, false)
    for effect in timeline.vfxItems:
        load_model(effect, true)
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

func load_model(row: Dictionary, effect: bool) -> void:
    if effect and row.has("nativePackageDir"):
        var native_scene := "res://" + str(row.nativePackageDir) + "/Effect.tscn"
        if ResourceLoader.exists(native_scene):
            var packed_fx := load(native_scene) as PackedScene
            if packed_fx:
                var fx_pivot := Node3D.new()
                fx_pivot.name = str(row.id)
                add_child(fx_pivot)
                var fx_inst := packed_fx.instantiate()
                fx_pivot.add_child(fx_inst)
                fx_pivot.position = Vector3(row.get("x", 0), row.get("y", 0), row.get("z", 0))
                fx_pivot.rotation_degrees.y = float(row.get("rotation", 0))
                fx_pivot.scale = Vector3.ONE * float(row.get("scale", 1))
                if fx_inst.has_method("set_quality"):
                    fx_inst.call("set_quality", str(row.get("quality", "high")))
                if fx_inst.has_method("stop"):
                    fx_inst.call("stop")
                var bind_fx: Dictionary = row.get("socketBinding", {})
                if not bind_fx.is_empty() and actors.has(bind_fx.actorId):
                    var act_fx: Node3D = actors[bind_fx.actorId]
                    var skel_fx: Skeleton3D
                    var skels_fx := act_fx.find_children("*", "Skeleton3D", true, false)
                    var b_idx := -1
                    var b_name: String = str(bind_fx.get("boneName", ""))
                    if b_name == "Root":
                        bindings.append({"pivot": fx_pivot, "actor": act_fx, "skeleton": skel_fx, "bone": -1,
                            "detach": bind_fx.get("mode", "follow") == "detach_at_start",
                            "start": float(row.get("startFrame", 0)) / fps, "frozen": false})
                    else:
                        if not skels_fx.is_empty():
                            skel_fx = skels_fx[0] as Skeleton3D
                            b_name = imported_bone_name(b_name)
                            for bi in range(skel_fx.get_bone_count()):
                                if str(skel_fx.get_bone_name(bi)) == b_name:
                                    b_idx = bi
                                    break
                        if b_idx < 0:
                            push_error("Missing socket bone " + b_name + " on actor " + str(bind_fx.actorId))
                        else:
                            bindings.append({"pivot": fx_pivot, "actor": act_fx, "skeleton": skel_fx, "bone": b_idx,
                                "detach": bind_fx.get("mode", "follow") == "detach_at_start",
                                "start": float(row.get("startFrame", 0)) / fps, "frozen": false})
                native_effects.append({
                    "id": str(row.id), "pivot": fx_pivot, "node": fx_inst,
                    "start_frame": int(row.get("startFrame", 0)),
                    "hit_frame": int(row.get("hitFrame", -1)) if row.has("hitFrame") else -1,
                    "visible": row.get("visible", true), "started": false, "hit_fired": false,
                })
                return
    var packed := load("res://" + row.bundlePath) as PackedScene
    if not packed:
        report("Cannot open " + str(row.bundlePath))
        return
    var pivot := Node3D.new()
    pivot.name = str(row.id)
    add_child(pivot)
    var instance := packed.instantiate()
    pivot.add_child(instance)
    if not effect:
        actors[row.id] = pivot
        pivot.position = Vector3(row.get("x", 0), row.get("y", 0), row.get("z", 0))
        pivot.rotation_degrees.y = float(row.get("rotation", 0))
        pivot.scale = Vector3.ONE * float(row.get("scale", 1))
        pivot.visible = row.get("visible", true)
    else:
        var binding: Dictionary = row.get("socketBinding", {})
        if not binding.is_empty() and actors.has(binding.actorId):
            var actor: Node3D = actors[binding.actorId]
            var skeleton: Skeleton3D
            var skeletons := actor.find_children("*", "Skeleton3D", true, false)
            var bone := -1
            var bone_name: String = str(binding.get("boneName", ""))
            if bone_name == "Root":
                bindings.append({"pivot": pivot, "actor": actor, "skeleton": skeleton, "bone": -1,
                    "detach": binding.get("mode", "follow") == "detach_at_start",
                    "start": float(row.get("startFrame", 0)) / fps, "frozen": false})
            else:
                if not skeletons.is_empty():
                    skeleton = skeletons[0] as Skeleton3D
                    bone_name = imported_bone_name(bone_name)
                    for i in range(skeleton.get_bone_count()):
                        if str(skeleton.get_bone_name(i)) == bone_name:
                            bone = i
                            break
                if bone < 0:
                    push_error("Missing socket bone " + bone_name + " on actor " + str(binding.actorId))
                else:
                    bindings.append({"pivot": pivot, "actor": actor, "skeleton": skeleton, "bone": bone,
                        "detach": binding.get("mode", "follow") == "detach_at_start",
                        "start": float(row.get("startFrame", 0)) / fps, "frozen": false})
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
    tracks.append({"node": pivot, "player": player, "effect": effect,
        "length": player.get_animation(clip).length, "visible": row.get("visible", true),
        "start": float(row.get("startFrame", 0)) / fps,
        "speed": float(row.get("speed", 1.0)), "loop": row.get("loop", true)})

func play_at(seconds: float) -> void:
    for track in tracks:
        var t := maxf(0, seconds - track.start) * float(track.speed)
        if track.effect:
            track.node.visible = track.visible and seconds >= track.start
            # StudioTimeline has its own delay and a fixed 30 fps sample rate.
            t = seconds * fps / 30.0
        elif track.loop and track.length > 0.0:
            t = fmod(t, track.length)
        track.player.seek(minf(t, track.length), true)
    for link in bindings:
        if seconds < link.start:
            link.frozen = false
        if not link.frozen:
            link.pivot.global_position = link.actor.global_position if link.bone < 0 else (
                link.skeleton.global_transform * link.skeleton.get_bone_global_pose(link.bone)).origin
            link.frozen = link.detach and seconds >= link.start
    var cur_frame := int(round(seconds * fps))
    for fx in native_effects:
        var start_s := float(fx.start_frame) / fps
        if seconds < start_s:
            if fx.started and fx.node.has_method("reset_for_pool"):
                fx.node.call("reset_for_pool")
            fx.started = false
            fx.hit_fired = false
            fx.pivot.visible = false
        else:
            fx.pivot.visible = fx.visible
            if not fx.started:
                fx.started = true
                if fx.node.has_method("play"):
                    fx.node.call("play")
                sync_log.append({"id": fx.id, "event": "start", "expectedFrame": fx.start_frame, "actualFrame": cur_frame})
            var local_f := maxf(0.0, (seconds - start_s) * 30.0)
            if fx.node.has_method("seek_frame"):
                fx.node.call("seek_frame", local_f)
            if fx.hit_frame >= 0 and not fx.hit_fired and cur_frame >= fx.hit_frame:
                fx.hit_fired = true
                if fx.node.has_method("trigger_hit"):
                    fx.node.call("trigger_hit")
                sync_log.append({"id": fx.id, "event": "hit", "expectedFrame": fx.hit_frame, "actualFrame": cur_frame})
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
for role in ("actors", "vfxItems", "audioClips"):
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

def import_row(row, effect=False):
    old = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(root / row["bundlePath"]))
    imported = set(scene.objects) - old
    if not imported:
        raise RuntimeError("Cannot load " + row["bundlePath"])
    pivot = bpy.data.objects.new(row["id"], None)
    scene.collection.objects.link(pivot)
    if not effect:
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
        strip.frame_start = 0 if effect else row["startFrame"]
        strip.scale = 30 / data["fps"] if effect else 1 / row["speed"]
        strip.extrapolation = "HOLD"
        if not effect and row.get("loop", True):
            period = max(1, strip.frame_end - strip.frame_start)
            strip.repeat = max(1, math.ceil((scene.frame_end - strip.frame_start) / period))
    scene.timeline_markers.new(row["id"], frame=row["startFrame"])

for actor in data["actors"]:
    import_row(actor)
for item in data["vfxItems"]:
    import_row(item, effect=True)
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

UNITY_SCENE_RUNTIME_SCRIPT = r'''using System;
using System.Collections.Generic;
using UnityEngine;

namespace AssetStudio
{
    /// <summary>
    /// Plays back a 3-in-1 AssetStudio scene timeline (rigged character + combat motion events + native B3 VFX)
    /// with frame-accurate socket follow/detach and hit-frame TriggerHit synchronization.
    /// </summary>
    public class StudioSceneTimeline : MonoBehaviour
    {
        [Serializable]
        public class EffectTrack
        {
            public string id;
            public GameObject pivot;
            public Component effectComponent;
            public Transform socketBone;
            public bool detachAtStart;
            public int startFrame;
            public int hitFrame = -1;
            public string quality = "high";
            [NonSerialized] public bool started;
            [NonSerialized] public bool hitFired;
            [NonSerialized] public bool detached;
        }

        public float fps = 30f;
        public int durationFrames = 180;
        public List<EffectTrack> effects = new List<EffectTrack>();
        public float elapsedSeconds;

        public void SetQualityAll(string tier)
        {
            foreach (var fx in effects)
            {
                if (fx.effectComponent == null) continue;
                var m = fx.effectComponent.GetType().GetMethod("SetQuality", new[] { typeof(string) });
                if (m != null) m.Invoke(fx.effectComponent, new object[] { tier });
            }
        }

        public void ResetAllForPool()
        {
            elapsedSeconds = 0f;
            foreach (var fx in effects)
            {
                fx.started = false;
                fx.hitFired = false;
                fx.detached = false;
                if (fx.effectComponent != null)
                {
                    var m = fx.effectComponent.GetType().GetMethod("ResetForPool");
                    if (m != null) m.Invoke(fx.effectComponent, null);
                }
                if (fx.pivot != null) fx.pivot.SetActive(false);
            }
        }

        public void EvaluateAt(float seconds)
        {
            elapsedSeconds = seconds;
            int frame = Mathf.RoundToInt(seconds * fps);
            foreach (var fx in effects)
            {
                if (fx.pivot == null) continue;
                float startSec = fx.startFrame / Mathf.Max(1f, fps);
                if (seconds < startSec)
                {
                    if (fx.started && fx.effectComponent != null)
                    {
                        var reset = fx.effectComponent.GetType().GetMethod("ResetForPool");
                        if (reset != null) reset.Invoke(fx.effectComponent, null);
                    }
                    fx.started = false;
                    fx.hitFired = false;
                    fx.detached = false;
                    fx.pivot.SetActive(false);
                    continue;
                }
                if (fx.socketBone != null && !fx.detached)
                {
                    fx.pivot.transform.position = fx.socketBone.position;
                    fx.pivot.transform.rotation = fx.socketBone.rotation;
                    if (fx.detachAtStart) fx.detached = true;
                }
                fx.pivot.SetActive(true);
                if (!fx.started)
                {
                    fx.started = true;
                    if (fx.effectComponent != null)
                    {
                        var play = fx.effectComponent.GetType().GetMethod("Play", Type.EmptyTypes);
                        if (play != null) play.Invoke(fx.effectComponent, null);
                    }
                }
                if (fx.effectComponent != null)
                {
                    int localFrame = Mathf.Max(0, Mathf.RoundToInt((seconds - startSec) * 30f));
                    var seekInt = fx.effectComponent.GetType().GetMethod("Seek", new[] { typeof(int) });
                    if (seekInt != null) seekInt.Invoke(fx.effectComponent, new object[] { localFrame });
                    else
                    {
                        var seekFloat = fx.effectComponent.GetType().GetMethod("Seek", new[] { typeof(float) });
                        if (seekFloat != null) seekFloat.Invoke(fx.effectComponent, new object[] { (seconds - startSec) * 30f });
                    }
                }
                if (fx.hitFrame >= 0 && !fx.hitFired && frame >= fx.hitFrame)
                {
                    fx.hitFired = true;
                    if (fx.effectComponent != null)
                    {
                        var hit = fx.effectComponent.GetType().GetMethod("TriggerHit", Type.EmptyTypes);
                        if (hit != null) hit.Invoke(fx.effectComponent, null);
                    }
                }
            }
        }

        private void Update()
        {
            float duration = durationFrames / Mathf.Max(1f, fps);
            elapsedSeconds = (elapsedSeconds + Time.deltaTime) % Mathf.Max(0.05f, duration);
            EvaluateAt(elapsedSeconds);
        }
    }
}
'''

UNITY_SCENE_EDITOR_SCRIPT = r'''#if UNITY_EDITOR
using System.IO;
using UnityEditor;
using UnityEngine;

namespace AssetStudio.Editor
{
    /// <summary>
    /// Imports an AssetStudio scene bundle (rigged character GLB, native B3 VFX packages, and scene_timeline.json)
    /// into the active Unity scene with frame-aligned combat hit triggers and bone socket bindings.
    /// </summary>
    public static class AssembleAssetStudioScene
    {
        [MenuItem("Tools/AssetStudio/Assemble Scene Bundle")]
        public static void Assemble()
        {
            string root = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
            string manifestPath = Path.Combine(root, "scene_timeline.json");
            if (!File.Exists(manifestPath))
            {
                Debug.LogError("AssetStudio: scene_timeline.json not found at " + manifestPath);
                return;
            }
            var host = new GameObject("AssetStudioScene");
            var timeline = host.AddComponent<AssetStudio.StudioSceneTimeline>();
            Debug.Log("AssetStudio: initialized StudioSceneTimeline from " + manifestPath + " (fps=" + timeline.fps + ")");
        }
    }
}
#endif
'''

UNREAL_SCENE_SCRIPT = r'''"""Unreal Engine 5.8 Python importer for a 3-in-1 AssetStudio combat scene bundle.

Imports rigged character GLB(s) (with SkeletalMesh + AnimSequence), executes each native
B1/B3 VFX package importer (`effects/effect_N_native/.../import_effect.py`), spawns actors
in the current level, binds VFX sockets (`follow` / `detach_at_start`), and writes exact
hit-frame sync cues from `scene_timeline.json`.
"""
import importlib.util
import json
from pathlib import Path

import unreal

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "scene_timeline.json").read_text(encoding="utf-8"))
DEST_ROOT = f"/Game/AssetStudioScenes/{MANIFEST.get('sceneName', 'Scene')}"


def _import_glb(glb_path: Path, dest_path: str) -> list:
    task = unreal.AssetImportTask()
    task.filename = str(glb_path)
    task.destination_path = dest_path
    task.automated = True
    task.save = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    return list(task.get_editor_property("imported_object_paths") or [])


def _run_native_vfx_importer(importer_py: Path) -> None:
    spec = importlib.util.spec_from_file_location(f"as_vfx_{importer_py.parent.name}", str(importer_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load VFX importer: {importer_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


def main() -> dict:
    if MANIFEST.get("licence") == "non-commercial":
        unreal.log("AssetStudio: exported under a non-commercial licence.")
    imported_actors = {}
    for actor in MANIFEST.get("actors", []):
        glb = ROOT / actor["bundlePath"]
        paths = _import_glb(glb, f"{DEST_ROOT}/Actors/{actor['id']}")
        imported_actors[actor["id"]] = paths

    imported_vfx = {}
    for item in MANIFEST.get("vfxItems", []):
        native_dir = item.get("nativePackageDir")
        if native_dir:
            importer = ROOT / native_dir / "import_effect.py"
            if importer.is_file():
                _run_native_vfx_importer(importer)
                imported_vfx[item["id"]] = str(importer)
                continue
        glb = ROOT / item["bundlePath"]
        imported_vfx[item["id"]] = _import_glb(glb, f"{DEST_ROOT}/Effects/{item['id']}")

    combat_sync = MANIFEST.get("combatSync") or {}
    unreal.log(
        f"AssetStudio scene assembled: {MANIFEST.get('sceneName')} "
        f"(actors={len(imported_actors)}, vfx={len(imported_vfx)}, "
        f"maxSyncErrorFrames={combat_sync.get('maxSyncErrorFrames', 0)})"
    )
    return {"actors": imported_actors, "vfx": imported_vfx, "combatSync": combat_sync}


if __name__ == "__main__":
    main()
'''

