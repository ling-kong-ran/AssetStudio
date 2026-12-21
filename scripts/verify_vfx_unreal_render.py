"""Offscreen editor captures for the temporary verify_vfx_unreal.py project."""

from pathlib import Path
import math
import time

import unreal as u

root = Path(__file__).parent
fx = (root / "fx.txt").read_text().strip()
assets = u.get_editor_subsystem(u.EditorAssetSubsystem)
actors = u.get_editor_subsystem(u.EditorActorSubsystem)
cls = assets.load_blueprint_class("/Game/AssetStudio/" + fx + "/BP_Effect")
actor = actors.spawn_actor_from_class(cls, u.Vector(0, 0, 0), transient=True)
actor.trigger()
actor.seek_frame(20.0)
camera = actors.spawn_actor_from_class(
    u.SceneCapture2D,
    u.Vector(-430, 0, 175),
    u.Rotator(roll=0, pitch=-10, yaw=0),
    transient=True,
)
capture = camera.get_component_by_class(u.SceneCaptureComponent2D)
target = u.RenderingLibrary.create_render_target2d(
    actor, 512, 512, u.TextureRenderTargetFormat.RTF_RGBA8
)
capture.set_editor_property("texture_target", target)
capture.set_editor_property("capture_every_frame", False)
capture.set_editor_property("capture_on_movement", False)
capture.set_editor_property("capture_source", u.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
capture.set_editor_property("fov_angle", 57.0)
for command in (
    "r.EyeAdaptationQuality 0",
    "r.DefaultFeature.AutoExposure 0",
    "r.MotionBlurQuality 0",
    "r.TonemapperGamma 2.2",
    "r.Streaming.FullyLoadUsedTextures 1",
    "t.MaxFPS 30",
):
    u.SystemLibrary.execute_console_command(actor, command)

start = time.monotonic()
shot = 0
names = ("front-f20", "oblique-f20", "oblique-f37", "tint-f37")
# The fire wall's flames are ray-marched volumes. Look at them level, at 45 and at 75 degrees.
views = {"volume-eye-f20": 6, "volume-high-f20": 45, "volume-top-f20": 75}
names += tuple(views)
surface_actor = None
surface_file = root / "surface.txt"
if surface_file.is_file():
    sname = surface_file.read_text().strip()
    scls = assets.load_blueprint_class("/Game/AssetStudio/" + sname + "/BP_Effect")
    if scls:
        surface_actor = actors.spawn_actor_from_class(scls, u.Vector(0, 0, 0), transient=True)
        surface_actor.stop()
        names += ("surface-f0", "surface-hit", "surface-low")


def look(elevation):
    e = math.radians(elevation)
    camera.set_actor_location_and_rotation(
        u.Vector(-650 * math.cos(e), 0, 120 + 650 * math.sin(e)),
        u.Rotator(roll=0, pitch=-elevation, yaw=0),
        False,
        True,
    )


def tick(delta):
    global shot
    if time.monotonic() - start < 19 + shot * 3:
        return
    try:
        capture.capture_scene()
        u.RenderingLibrary.export_render_target(actor, target, str(root), names[shot] + ".png")
        shot += 1
        if shot == 1:
            camera.set_actor_location_and_rotation(
                u.Vector(-330, -300, 175),
                u.Rotator(roll=0, pitch=-10, yaw=42),
                False,
                True,
            )
        elif shot == 2:
            actor.seek_frame(37.0)
        elif shot == 3:
            actor.tint = u.LinearColor(0.05, 1.0, 0.8, 1.0)
            actor.seek_frame(37.0)
        elif shot < len(names):
            tag = names[shot]
            if tag in views:
                actor.tint = u.LinearColor(1, 1, 1, 1)
                actor.seek_frame(20.0)
                look(views[tag])
            elif surface_actor is not None:
                actor.stop()
                camera.set_actor_location_and_rotation(
                    u.Vector(-430, 0, 175),
                    u.Rotator(roll=0, pitch=-10, yaw=0),
                    False,
                    True,
                )
                if tag == "surface-f0":
                    surface_actor.set_quality(u.AssetStudioQuality.HIGH)
                    surface_actor.play()
                    surface_actor.seek_frame(0.0)
                elif tag == "surface-hit":
                    surface_actor.trigger_hit(False, u.Vector(0, 0, 0), u.Vector(0, 0, 1))
                elif tag == "surface-low":
                    surface_actor.set_quality(u.AssetStudioQuality.LOW)
                    surface_actor.seek_frame(10.0)
        if shot < len(names):
            return
    except Exception as exc:
        u.log_error(str(exc))
    u.unregister_slate_post_tick_callback(handle)
    u.EditorPythonScripting.set_keep_python_script_alive(False)


u.EditorPythonScripting.set_keep_python_script_alive(True)
handle = u.register_slate_post_tick_callback(tick)
