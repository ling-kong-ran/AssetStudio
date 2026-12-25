"""Runs in a game of Unreal that opened a scene, and says in said.json of the project where its things are at each of the frames of
probe.json (`fps`, `frames`, and `pictures`: a folder for one picture a frame, or null), as godot_scene_probe.gd does: once with the time
line put there, once put back and once playing, and after what a game does with it. Places are metres in the axes of the app.
"""
import json
import math
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
SETTLE = 3  # ticks until everything has had its turn
DRAWN = 30  # ticks until shadows and textures are there


def every(kind):
    return [one for one in unreal.ObjectIterator(kind) if not one.get_name().startswith("Default__") and one.get_world()]


def label(actor):
    return str(actor.tags[0]) if actor.tags else None


def back(way):
    """A direction of Unreal in the axes of the app."""
    return [-way.y, way.z, way.x]


def place(at, *axes):
    return [value / 100 for value in back(at)] + [value for axis in axes for value in back(axis)]


# What x, y and z are in Unreal: of a model file, and of the scene.
FILE, WORLD = ((1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, -1, 0), (0, 0, 1), (1, 0, 0))


def laid(transform, axes=FILE):
    here = transform.translation
    return place(here, *((transform.transform_location(unreal.Vector(*axis)) - here).normal() for axis in axes))


class Scene:
    def __init__(self):
        self.actors = {label(actor): actor for actor in every(unreal.Actor) if label(actor)}
        self.player = next(iter(every(unreal.PlayerController)))
        self.line = next(iter(every(unreal.LevelSequenceActor))).get_editor_property("sequence_player")

    def kind(self, kind):
        return {name: actor for name, actor in self.actors.items() if isinstance(actor, kind)}

    def go(self, frame):
        whole = int(frame)
        self.line.set_playback_position(unreal.MovieSceneSequencePlaybackParams(
            frame=unreal.FrameTime(unreal.FrameNumber(whole), frame - whole), position_type=unreal.MovieScenePositionType.FRAME, update_method=unreal.UpdatePositionMethod.JUMP))

    def at(self):
        now = self.line.get_current_time().time
        return now.frame_number.value + now.sub_frame

    def state(self):
        eyes, target = self.player.player_camera_manager, self.player.get_view_target()
        turn = eyes.get_camera_rotation()
        lens = target.get_component_by_class(unreal.CineCameraComponent)
        fov = 2 * math.atan(math.tan(math.radians(eyes.get_fov_angle()) / 2) / lens.get_editor_property("aspect_ratio")) if lens else 0
        out = {"camera": label(target), "eye": place(eyes.get_camera_location(), turn.get_right_vector(), turn.get_up_vector(), turn.get_forward_vector() * -1), "fov": math.degrees(fov),
               "bones": {}, "things": {}, "seen": {}, "effects": {}, "sounds": []}
        for actor in every(unreal.SkeletalMeshActor):
            body = actor.get_component_by_class(unreal.SkeletalMeshComponent)
            out["things"][label(actor)] = [laid(actor.get_actor_transform()), body.is_visible()]
            for i in range(body.get_num_bones()):
                bone = body.get_bone_name(i)
                out["bones"][f"{label(actor)}/{bone}"] = laid(body.get_socket_transform(bone))
        for actor in every(unreal.StaticMeshActor):
            if str(actor.root_component.mobility) == str(unreal.ComponentMobility.MOVABLE):
                out["things"][label(actor)] = [laid(actor.get_actor_transform()), actor.static_mesh_component.is_visible()]
        for name, actor in self.kind(getattr(unreal, "StudioEffect", type(None))).items():
            out["effects"][name] = [actor.get_editor_property("moment"), laid(actor.get_actor_transform(), WORLD)]
        for name, actor in self.kind(getattr(unreal, "StudioShownScreen", type(None))).items():
            out["seen"][name] = bool(actor.get_widget())
        out["sounds"] = sorted({part.sound.get_name() for part in every(unreal.AudioComponent) if part.is_playing()})
        return out


def run(job, said):
    scene = Scene()
    said["nodes"] = {name: actor.get_class().get_name() for name, actor in scene.actors.items()}
    said["problems"] = {name: actor.get_component_by_class(unreal.StudioEffectComponent).get_problem() for name, actor in scene.kind(getattr(unreal, "StudioEffect", type(None))).items()}
    scene.line.pause()
    for frame in job["frames"] if job["pictures"] else ():  # what is first seen only here gets its shaders and textures
        scene.go(frame)
        yield 4
        unreal.AutomationLibrary.finish_loading_before_screenshot()
    for part, frames in (("dragged", job["frames"]), ("back", job["frames"][::-1])):
        for frame in frames:
            scene.go(frame)
            yield DRAWN if job["pictures"] else SETTLE
            said[part][str(frame)] = scene.state()
            if job["pictures"]:
                unreal.SystemLibrary.execute_console_command(scene.player, f'Shot showui -nosuffix filename="{job["pictures"]}/{frame}.png"')
                yield 4
        if job["pictures"]:
            return
    scene.go(0)
    scene.line.play()
    while scene.line.is_playing() and len(said["played"]) < 3000:
        yield 0
        if scene.line.is_playing():
            said["played"].append([scene.at(), scene.state()])
    half = scene.line.get_frame_duration() / 2

    def begin():
        scene.go(half)
        scene.line.play()

    for name, act in (("ended", None), ("begun", begin), ("paused", scene.line.pause), ("gone on", scene.line.play), ("jumped", lambda: scene.go(half / 2))):
        if act:
            act()
        yield 10
        said["handled"][name] = [scene.at(), scene.state()]


def main():
    for line in ("Editor.AsyncTextureCompilation 0", "r.PSOPrecaching 0", "DisableAllScreenMessages"):  # nothing is left out of a picture
        unreal.SystemLibrary.execute_console_command(None, line)
    said = {"dragged": {}, "back": {}, "played": [], "handled": {}}
    waits = {"ticks": 20, "steps": run(json.loads((ROOT / "probe.json").read_text(encoding="utf-8")), said)}

    def tick(_):
        if waits["ticks"]:
            waits["ticks"] -= 1
            return
        try:
            waits["ticks"] = next(waits["steps"])
            return
        except StopIteration:
            pass
        except Exception:
            said["error"] = traceback.format_exc()
        unreal.unregister_slate_post_tick_callback(handle)
        (ROOT / "said.json").write_text(json.dumps(said), encoding="utf-8")
        player = every(unreal.PlayerController)[0]
        unreal.SystemLibrary.quit_game(player, player, unreal.QuitPreference.QUIT, True)

    handle = unreal.register_slate_post_tick_callback(tick)


main()
