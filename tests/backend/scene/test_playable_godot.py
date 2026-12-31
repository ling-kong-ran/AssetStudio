"""Editor round trip for the playable entry point, independent of the cinematic Timeline."""
import copy
import os
import subprocess
from pathlib import Path

import pytest
from scene_fixtures import checked, courtyard, exported

from core_daemon.scene_design import schema
from core_daemon.scene_design.engines import godot, manifest
from core_daemon.store import Problem, Store

GODOT = os.environ.get("ASSET_STUDIO_GODOT")


@pytest.fixture(scope="module")
def playable(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("playable"))
    made = courtyard(store)
    made["ui"].append({**made["ui"][0], "id": "overlay", "order": 1})
    action = dict(key="MouseLeft", clipIndex=0, actionFrom=12, actionTo=90, actionSpeed=1.5,
                  itemIds=["glow", "burst"], interfaceIds=["talk"], audioIds=["bell"])
    other = dict(key="Digit7", actionFrom=60, actionTo=90, actionSpeed=1, itemIds=["burst"], interfaceIds=[], audioIds=[])
    made["controls"] = dict(
        actorId="guard", hudIds=["overlay"], keys=dict(forward="KeyI", backward="KeyK", left="KeyJ", right="KeyL"),
        players=[
            dict(actorId="guard", idleClip=1, moveClip=0, metresPerSecond=3.0, cameraPosition=[0, 2, -4], cameraTarget=[0, 1, 0], actions=[action]),
            dict(actorId="guest", metresPerSecond=1.0, cameraPosition=[0, 3, 4], cameraTarget=[0, 1, 0], actions=[other]),
        ])
    return made, exported(store, checked(made), ident="scene-play")


def test_hidden_missing_duplicate_and_conflicting_control_bindings(playable):
    made = copy.deepcopy(playable[0])
    made["actors"][0]["visible"] = False
    made["items"][0]["visible"] = False
    controls = made["controls"]
    controls["actorId"] = "chest"
    player = controls["players"][0]
    player["cameraTarget"] = player["cameraPosition"]
    action = player["actions"][0]
    action.update(key="KeyI", audioIds=["missing"], itemIds=["glow", "burst", "burst"], interfaceIds=["overlay"], actionTo=121)
    paths = {p.path for p in schema.problems(made)}
    prefix = "scene.controls.players[0]"
    assert {"scene.controls.actorId", prefix + ".actorId", prefix + ".cameraTarget"} <= paths
    for field in ("key", "itemIds[0]", "itemIds[2]", "interfaceIds", "audioIds[0]", "actionTo"):
        assert prefix + ".actions[0]." + field in paths


def test_export_checks_the_resolved_links_slots_and_time_windows(playable):
    about = playable[1]["said"]
    controls = copy.deepcopy(about["controls"])
    player = controls["players"][0]
    for actor in ({"idleClip": 2}, {"moveClip": 2}):
        with pytest.raises(Problem):
            manifest._check_controls({**controls, "players": [{**player, **actor}]}, about)
    for section in ("effects", "interfaces", "sounds", "actors"):
        with pytest.raises(Problem):
            manifest._check_controls(controls, {**about, section: []})
    player["actions"][0]["actionTo"] = 60  # The first frame of burst is excluded.
    with pytest.raises(Problem):
        manifest._check_controls(controls, about)


def test_controls_choose_the_project_entry_and_keep_the_director_scene(playable):
    made, done = playable
    game, scene = Path(done["path"]), Path(done["manifestPath"]).parent
    assert done["said"]["controls"] == made["controls"]
    assert godot.PLAYABLE in (game / "main.tscn").read_text(encoding="utf-8")
    assert f"../{scene.name}.tscn" in (scene / godot.PLAYABLE).read_text(encoding="utf-8")
    stage = (scene / f"{scene.name}.tscn").read_text(encoding="utf-8")
    assert "assetstudio_bindings" in stage and "assetstudio_controls" in stage
    assert "KeyI" in stage and "Digit7" in stage and "MouseLeft" in stage
    assert "timeline.tres" in stage and "studio_playable.gd" not in stage


@pytest.mark.skipif(not GODOT, reason="needs ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor")
def test_godot_routes_input_camera_motion_effects_sounds_and_interfaces(playable):
    _, done = playable
    game = Path(done["path"])
    (game / "probe.gd").write_text(PROBE, encoding="utf-8")

    def run(*args):
        result = subprocess.run([GODOT, "--headless", "--audio-driver", "Dummy", "--path", str(game), *args],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        output = result.stdout + result.stderr
        assert result.returncode == 0 and "ERROR" not in output and "WARNING" not in output, output
        return output

    run("--editor", "--import")
    assert "PLAYABLE PASS" in run("--max-fps", "60", "--quit-after", "90", "-s", "res://probe.gd")


PROBE = """extends SceneTree

func _initialize() -> void:
	run.call_deferred()

func key(code: Key, down := true) -> void:
	var event := InputEventKey.new()
	event.physical_keycode = code
	event.pressed = down
	Input.parse_input_event(event)
	Input.flush_buffered_events()

func click(down := true) -> void:
	var event := InputEventMouseButton.new()
	event.button_index = MOUSE_BUTTON_LEFT
	event.pressed = down
	Input.parse_input_event(event)
	Input.flush_buffered_events()

func run() -> void:
	var main = load("res://main.tscn").instantiate()
	root.add_child(main)
	await process_frame
	var game = main.get_node("Scene")
	game.set_process(false)
	var stage = game.stage
	var links = game.bindings
	var actor = stage.get_node(links.actors.guard.path)
	var other = stage.get_node(links.actors.guest.path)
	var prop = stage.get_node("Cast/Guest_2")
	var actor_begin = actor.transform
	var other_begin = other.transform
	var prop_begin = prop.transform
	var player = stage.get_node(links.actors.guard.player)
	var burst = stage.get_node(links.effects.burst.path)
	var start = burst.transform
	var glow = stage.get_node(links.effects.glow.path)
	var excluded = stage.get_node(links.effects.line.path)
	var hud = stage.get_node(links.screens.overlay.path)
	var talk = stage.get_node(links.screens.talk.path)
	assert(game.actor_id == "guard")
	assert(stage.current_camera() == game.follow and not stage.timeline.is_playing())
	assert(hud.visible and not talk.visible and not glow.visible)
	assert(player.assigned_animation == links.actors.guard.clips[1])
	key(KEY_W)
	game._process(0.1)
	assert(actor.transform == actor_begin)
	key(KEY_I)
	game._process(0.25)
	key(KEY_I, false)
	assert(actor.position.is_equal_approx(actor_begin.origin + Vector3(0, 0, 0.75)))
	assert(game.follow.position.is_equal_approx(actor.position + Vector3(0, 2, -4)))
	assert(player.assigned_animation == links.actors.guard.clips[0])
	assert(player.current_animation_position > 0.0)
	click()
	click(false)
	await create_timer(0.06).timeout
	assert(game.action_frame == 12)
	assert(game._voices.bell.playing and is_equal_approx(game._voices.bell.pitch_scale, 1.5))
	assert(not glow.visible and not talk.visible)
	game._process(0.2)
	assert(is_equal_approx(game.action_frame, 21.0))
	assert(is_equal_approx(player.current_animation_position, 0.375))
	assert(glow.visible and not burst.visible and not talk.visible)
	game._process(0.9)
	await process_frame
	assert(is_equal_approx(game.action_frame, 61.5))
	assert(is_equal_approx(burst.moment, 0.05))
	assert(burst.visible and not excluded.visible and talk.visible and hud.visible)
	assert(burst.transform.is_equal_approx(actor.transform * actor_begin.affine_inverse() * start))
	assert(other.transform == other_begin and prop.transform == prop_begin)
	assert(game._voices.is_empty())
	game._process(1.0)
	assert(game.action.is_empty() and hud.visible and not talk.visible and not burst.visible)
	assert(player.assigned_animation == links.actors.guard.clips[1])
	click()
	click(false)
	await create_timer(0.06).timeout
	assert(not game.action.is_empty())
	key(KEY_TAB)
	key(KEY_TAB, false)
	assert(game.action.is_empty() and game._voices.is_empty() and game.actor_id == "guest")
	key(KEY_I)
	game._process(0.25)
	key(KEY_I, false)
	assert(other.position.is_equal_approx(other_begin.origin + Vector3(0, 0, -0.25)))
	key(KEY_7)
	assert(game.action_frame == 60 and burst.visible)
	game._process(1.0)
	assert(game.action.is_empty() and not burst.visible)
	assert(stage.current_camera() == game.follow and not stage.timeline.is_playing())
	assert(game.select_player("guard"))
	main.queue_free()
	# Dummy audio is threaded. Wait for its mix buffer to drain after freeing the scene.
	await create_timer(0.15).timeout
	print("PLAYABLE PASS")
	quit(0)
"""
