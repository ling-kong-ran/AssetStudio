"""What bodies, ribbons and fluids seem to be made of, drawn by the Godot player. Needs ASSET_STUDIO_GODOT, the path of a Godot 4 editor, and a
screen; on Linux without one, Xvfb."""

import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon.vfx import native, schema

GODOT = os.environ.get("ASSET_STUDIO_GODOT")
SCREEN = ["xvfb-run", "-a"] if shutil.which("xvfb-run") else []
pytestmark = [pytest.mark.skipif(not GODOT, reason="ASSET_STUDIO_GODOT is not set"),
              pytest.mark.skipif(sys.platform == "linux" and not SCREEN and not os.environ.get("DISPLAY"), reason="pictures need a screen or Xvfb")]

SIZE = 240
# From the front, with a lamp above on the left and a wall three metres behind. One picture for every effect and frame that it is given.
LOOK = """extends SceneTree
func _initialize():
	_run.call_deferred()
func _run():
	var world := WorldEnvironment.new()
	world.environment = Environment.new()
	world.environment.background_mode = Environment.BG_COLOR
	world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	world.environment.ambient_light_color = Color(0.3, 0.3, 0.3)
	root.add_child(world)
	var wall := MeshInstance3D.new()
	wall.mesh = QuadMesh.new()
	wall.mesh.size = Vector2(12, 12)
	wall.position.z = -3
	root.add_child(wall)
	var sun := DirectionalLight3D.new()
	sun.shadow_enabled = true
	sun.light_energy = 0.6
	root.add_child(sun)
	sun.look_at_from_position(Vector3(-1.2, 0.6, 2), Vector3.ZERO)
	var camera := Camera3D.new()
	camera.fov = 40
	camera.position = Vector3(0, 0, 4)
	root.add_child(camera)
	var told: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://told.json"))
	for name in told:
		var effect: Node3D = load("res://addons/assetstudio_vfx/studio_effect.gd").new()
		effect.auto_play = false
		effect.data = load(told[name].path)
		root.add_child(effect)
		for frame in told[name].frames:
			effect.seek(frame)
			for i in 3:
				await RenderingServer.frame_post_draw
			root.get_texture().get_image().save_png("res://%s_%d.png" % [name, frame])
		effect.free()
	quit()
"""

LIT = dict(blend="lit", color=[[0, "#c8c8c8"]], colorBy="life", glow=0, opacity=1, mask=dict(type="full"), roughness=0.5, metallic=0)
RELIEF = dict(noise=dict(type="cells", scale=[4, 4], flow=[0, 0], amount=0.8, warp=0))
WAKE = dict(path=dict(type="wake", seconds=1), facing="flat")


def layer(name, kind, at, **fields):
    return dict(id=name, name=name, kind=kind, phase="on", marker=None, start=0, length=60, position=at, **fields)


def body(name="one", at=(0, 0, 0), stretch=(1, 1, 1), **look):
    return layer(name, "mesh", list(at), scale=0.8, shape=dict(type="chunk", detail=3, rough=0, stretch=list(stretch), taper=0), look={**LIT, **look})


def ribbon(at, **fields):
    return layer("line", "ribbon", at, look=LIT, **fields)


def fluid(density=6, detail=0, **scattering):
    return layer("fluid", "volume", [0, 0, 0], size=[2, 2, 2], field=dict(type="ellipsoid", hollow=0), detail=detail, detailScale=4, drift=[0, 0, 0],
                 scattering=dict(color=[[0, "#c8c8c8"]], density=density, **scattering))


BEHIND = [body("left", (-0.6, 0, -2), color=[[0, "#ff2010"]], glow=1), body("right", (0.6, 0, -2), color=[[0, "#1030ff"]], glow=1)]
BAR = {at: body("bar", (at, 0, -2), (0.1, 8, 0.1), color=[[0, "#ff2010"]], glow=1) for at in (0.42, 0.82)}
RISING = [[0, [0, -1.5, 0]], [1, [0, 1.5, 0]]]
PLACES = {name: dict(phase="on", start=0, length=60, position=[[0, [x, -1.5, 0]], [1, [x, 1.5, 0]]]) for name, x in (("near", -0.4), ("far", 0.4))}
SHOWN = dict(
    nothing=[], alone=[body()], solid=[*BEHIND, body()], glass=[*BEHIND, body(clear=1, roughness=0.05)],
    green=[*BEHIND, body(clear=1, roughness=0.05, color=[[0, "#20ff20"]])],
    bent=[BAR[0.42], body(clear=1, roughness=0.05)], bent_by_liquid=[BAR[0.82], fluid(0.5, roughness=0.05)],
    even=[body(**RELIEF)], high=[body(**RELIEF, bump=0.05)], deep=[body(**RELIEF, bump=-0.05)],
    mapped=[body(mapping=dict(tiles=[1, 1], offset=[[0.5, [0, 0]], [31 / 60, [2, 0]]], rotation=90, wrap="clip"))],
    round=[ribbon([0, 0, 0], width=0.8, facing="camera", path=dict(type="points", points=[[0, -1, 0], [0, 0, 0], [0, 1, 0]], smooth=True))],
    risen=[ribbon(RISING, width=0.8, **WAKE)], swept=[ribbon([0, 0, 0], heldBy=["near", "far"], **WAKE)],
    smoke=[*BEHIND, fluid()], torn=[fluid(detail=0.8)], liquid=[*BEHIND, fluid(0.5, roughness=0.05)], dull=[*BEHIND, fluid(0.5, roughness=0.9)])


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    """`drawn(name, frame)`: the picture of SHOWN[name], in steps of what the screen shows."""
    game, told = tmp_path_factory.mktemp("godot"), {}
    for name, layers in SHOWN.items():
        graph = {"version": schema.VERSION, "layers": layers or [body(opacity=0)], "design": dict(
            radius=2, color="#ffffff", seed=1, markers={}, phases=[dict(id="on", frames=60, loop=False, repeats=1, fade=0, travel=[0, 0, 0])],
            **({"points": PLACES} if name == "swept" else {}))}
        assert schema.problems(graph) == [], name
        with zipfile.ZipFile(io.BytesIO(native.package(dict(name=name, color=None, graph=graph), "godot"))) as pack:
            pack.extractall(game)
            told[name] = dict(path="res://" + next(n for n in pack.namelist() if n.endswith("effect.tres")), frames=[30, 31])
    (game / "told.json").write_text(json.dumps(told), encoding="utf-8")
    (game / "look.gd").write_text(LOOK, encoding="utf-8")
    (game / "project.godot").write_text('config_version=5\n[application]\nconfig/name="look"\n', encoding="utf-8")
    run = [GODOT, "--audio-driver", "Dummy", "--path", str(game)]
    subprocess.run([*run, "--headless", "--import"], capture_output=True, timeout=120, check=True)
    out = subprocess.run([*SCREEN, *run, "--rendering-method", "gl_compatibility", "--resolution", f"{SIZE}x{SIZE}", "-s", "look.gd"],
                         capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert "ERROR" not in out.stdout + out.stderr and out.returncode == 0, out.stdout + out.stderr
    return lambda name, frame=30: np.asarray(Image.open(Path(game, f"{name}_{frame}.png")).convert("RGB"), float)


LEFT, RIGHT = (slice(110, 130), slice(98, 108)), (slice(110, 130), slice(132, 142))
MIDDLE = slice(105, 135), slice(105, 135)


def red(picture, at):
    return (picture[at][..., 0] - picture[at][..., 2]).mean()


def test_a_mapped_pattern_leaves_its_rectangle_in_the_game(drawn):
    assert np.abs(drawn("mapped") - drawn("alone")).mean() < 1
    assert np.abs(drawn("mapped", 31) - drawn("nothing", 31)).mean() < 1


def test_what_is_behind_a_clear_body_comes_through_in_its_colour(drawn):
    assert np.abs(drawn("solid") - drawn("alone"))[100:140, 100:140].max() < 3, "nothing comes through a solid one"
    assert red(drawn("glass"), LEFT) > 60 and red(drawn("glass"), RIGHT) < -60
    assert red(drawn("green"), LEFT) < 0.5 * red(drawn("glass"), LEFT), "red light does not come through a green body"


@pytest.mark.parametrize("name", ["bent", "bent_by_liquid"])
def test_what_comes_through_is_moved_away_from_the_middle(drawn, name):
    """The body shows on its side what lies nearer to its middle."""
    picture = drawn(name)
    share = np.clip(picture[..., 0] - picture[..., 2] - 40, 0, None)
    place = lambda rows: (share[rows].sum(0) * np.arange(SIZE)).sum() / share[rows].sum()
    assert 1.5 < place(slice(118, 122)) - place(slice(20, 40)) < 8


def test_a_clear_body_throws_some_of_its_shadow(drawn):
    wall, solid, glass = drawn("nothing"), drawn("solid"), drawn("glass")
    dark = (wall - solid).mean(2) > 25
    dark[60:180, 40:200] = False  # the bodies themselves
    assert dark.sum() > 500
    assert 3 < (wall - glass)[dark].mean() < 0.6 * (wall - solid)[dark].mean()


def test_a_relief_changes_the_light_on_a_body_and_not_its_outline(drawn):
    even, high, deep = drawn("even"), drawn("high"), drawn("deep")
    grain = lambda one: np.abs(np.diff(one[90:150, 90:150].mean(2), axis=1)).mean()
    assert min(grain(high), grain(deep)) > 1.5 * grain(even)
    assert np.abs(high - deep)[90:150, 90:150].mean() > 5, "what stands out is lit from the other side than what lies deep"
    beside = np.ones((SIZE, SIZE), bool)
    beside[50:190, 50:190] = False
    assert np.abs(high - even)[beside].max() < 3


def test_a_ribbon_that_faces_the_viewer_is_lit_like_something_round(drawn):
    across = drawn("round")[110:130].mean((0, 2))
    lit = np.flatnonzero(np.abs(across - drawn("nothing")[110:130].mean((0, 2))) > 4)
    first, last = lit[lit < 120].min() + 3, 240 - lit[lit < 120].min() - 3  # its shadow lies on the right
    assert across[first:120].max() > across[last] + 40, "the lamp stands on the left"
    assert across[first:120].argmax() > 3, "and no side of it is the brightest place"


@pytest.mark.parametrize("name", ["risen", "swept"])
def test_the_way_of_a_ribbon_is_lit_from_the_side_of_the_lamp(drawn, name):
    """Lit from its back it would only have the light from around."""
    place = slice(130, 160), slice(105, 135)  # half of its way lies behind it
    assert drawn(name)[place].mean() > drawn("nothing")[place].mean() - 30


def test_a_fluid_with_a_skin_mirrors_and_shows_what_is_behind_it(drawn):
    smoke, liquid, dull = drawn("smoke"), drawn("liquid"), drawn("dull")
    assert red(liquid, LEFT) > 40 and red(liquid, RIGHT) < -40
    brightest = lambda one: one[60:180, 60:180].min(2).max()  # of what is white
    assert brightest(liquid) > 190 > 165 > brightest(dull), "only a smooth skin mirrors the lamp as a point"
    assert np.abs(liquid - smoke)[MIDDLE].mean() > 10


def test_the_steps_through_gas_begin_elsewhere_in_every_frame(drawn):
    one, after = drawn("torn"), drawn("torn", 31)
    assert 2 < np.abs(one - after).max() and abs(one.mean() - after.mean()) < 0.2
    assert np.array_equal(drawn("even"), drawn("even", 31)), "a body that stands still stays as it is"
