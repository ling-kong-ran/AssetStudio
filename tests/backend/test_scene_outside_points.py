"""Outside points of an effect that actors of a scene move: the contract, the exported scene and the pictures.
The pictures need ASSET_STUDIO_BROWSER, the path of a Chromium; the exported scene needs Godot 4."""

import asyncio
import copy
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from glb_fixture import sample_glb
from PIL import Image
from vfx_designs import synthetic

from core_daemon import motion_library, scene_compose, scene_director, scenes
from core_daemon.editors import discover_editor
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.vfx import stage
from core_daemon.vfx.compile import compile_design
from core_daemon.workflow.scene_steps import steps

FIXTURES = Path(__file__).parent.parent / "fixtures/vfx"
MANNEQUIN = Path("bridges/mannequins/male_mannequin.glb").resolve()


def lines():
    return json.loads((FIXTURES / "held_lines.json").read_text(encoding="utf-8"))["graph"]


def item(**more):
    return dict({"id": "link", "assetId": "designed.link", "name": "Link", "category": "战斗特效", "color": "#8a7f70", "startFrame": 0, "vfx": lines()}, **more)


def bind(point, actor="one", bone="Root", **more):
    return dict(point=point, actorId=actor, boneName=bone, **more)


@pytest.fixture
def library(tmp_path):
    store = Store(tmp_path / "library")
    body = store.import_path(MANNEQUIN, skeleton_standard="assetstudio_mannequin")
    walk = store.import_path(MANNEQUIN.with_name("demo_walk_cycle.glb"), skeleton_standard="assetstudio_mannequin")
    return store, motion_library.pack_clips_into_glb(store, body["id"], [{"name": "Walk", "assetId": walk["id"]}])["asset"]


@pytest.mark.parametrize("rows, said", [
    ({"a": "one"}, "pointBindings"),
    ([{"point": "a", "actorId": "one"}], "boneName"),
    ([bind("a", bone=" ")], "boneName"),
    ([bind("a", mode="follow")], "mode"),
    ([bind("a"), bind("a", bone="Head")], "a"),
    ([bind("a", offset=[0, 1])], "offset"),
    ([bind("a", offset=[0, 1, True])], "offset"),
    ([bind("a", offset=[0, 1, 1000])], "offset"),
    ([bind("tip")], "a, b"),
    ([bind("a", "two")], "a"),
])
def test_a_binding_names_a_point_and_an_actor(rows, said):
    with pytest.raises(Problem, match=said) as err:
        scene_director.check_point_bindings(item(pointBindings=rows), lines(), {"one"})
    assert err.value.status == 422


def test_points_that_nothing_moves_are_told():
    check = lambda rows, graph=None: scene_director.check_point_bindings(item(pointBindings=rows), graph or lines(), {"one"})
    assert check(None) == check([]) == ["a", "b"]
    assert check([bind("b")]) == ["a"] and check([bind("b"), bind("a", offset=[0, 1, 0.5])]) == []
    # The order of the actors and of the bindings does not matter, and an effect without outside points needs none.
    assert scene_director.check_point_bindings(item(), synthetic("shield")["graph"], set()) == []


def test_a_scene_that_saves_also_opens(tmp_path):
    store = Store(tmp_path)
    scene = {"items": [item(pointBindings=[bind("a", offset=[0, 1, 0])])], "actors": []}
    saved = scenes.save_scene(store, name="Links", scene=scene)
    assert scenes.get_scene(store, saved["id"])["scene"]["items"][0]["pointBindings"] == [bind("a", offset=[0, 1, 0])]
    scene["items"][0]["pointBindings"][0].pop("boneName")
    with pytest.raises(Problem, match=r"items\[0\]\.pointBindings\[0\]"):
        scenes.save_scene(store, name="Links", scene=scene)


def test_compose_keeps_the_bindings_and_tells_what_is_loose(tmp_path):
    store = Store(tmp_path / "library")
    (tmp_path / "sign.glb").write_bytes(sample_glb())
    model = store.import_path(tmp_path / "sign.glb")
    params = {"actors": [{"id": "one", "assetId": model["id"]}], "items": [{k: v for k, v in item(pointBindings=[bind("a")]).items() if k != "id"}]}
    made = scene_compose.compose_scene(store, params, name="Links")
    assert scenes.get_scene(store, made["sceneId"])["scene"]["items"][0]["pointBindings"] == [bind("a")]
    assert [n["code"] for n in made["effects"]] == ["VFX_POINTS"]
    exported = scene_compose.compose_scene(store, {**params, "target": "godot"}, name="Links")
    assert [sum(n["message"] == w for w in out["warnings"]) for out in (made, exported) for n in out["effects"]] == [1, 1]
    params["items"][0]["pointBindings"] = [bind("a", "nobody")]
    with pytest.raises(Problem, match="a"):
        scene_compose.compose_scene(store, params, name="Links")


def test_the_agent_tool_checks_before_it_asks_the_app(tmp_path):
    server = create_compact_mcp(Store(tmp_path))

    def call(params):
        reply = asyncio.run(server.call_tool("scene", {"action": "bind_vfx_points", "item_id": "link", "params": params}))
        return reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)
    for params, said in (({}, "pointBindings"), ({"pointBindings": [{"point": "a"}]}, "actorId"), ({"points": []}, "points")):
        out = call(params)
        assert out["ok"] is False and said in json.dumps(out["error"], ensure_ascii=False)


def test_the_check_pictures_get_the_same_bindings(monkeypatch):
    seen = {}

    class Opened:
        def __init__(self, **given):
            seen.update(given)

        def __enter__(self):
            return lambda *_: b"png"

        def __exit__(self, *_):
            return False
    monkeypatch.setattr(steps.stage, "stage", Opened)
    row = dict(item(pointBindings=[bind("b", "two", "Head", offset=[0, 0.2, 0]), bind("a", "one")]))
    actors = [({"id": "one", "startFrame": 0}, b""), ({"id": "two", "startFrame": 0}, b"")]
    ctx = type("Ctx", (), {"check_cancelled": staticmethod(lambda: None)})()
    steps._render_keyframes(ctx, {"fps": 30, "camera": {"position": [4, 3, 5], "target": [0, 1, 0]}}, [0], actors, [(row, b"")])
    assert seen["effects"][0].points == [{"point": "b", "actor": 1, "bone": "Head", "offset": [0, 0.2, 0]}, {"point": "a", "actor": 0, "bone": "", "offset": [0, 0, 0]}]


def test_godot_scene_moves_the_points(library):
    editor = discover_editor("godot", probe_version=False)
    if not editor["available"]:
        pytest.skip("Godot 4 is not installed")
    store, rig = library
    scene = {"fps": 30, "durationFrames": 90, "camera": {"position": [4, 3, 5]},
             "actors": [{"id": "one", "assetId": rig["id"], "role": "character", "x": 2, "z": 1, "rotation": 90, "startFrame": 3},
                        {"id": "two", "assetId": rig["id"], "role": "character", "x": -1, "scale": 0.5}],
             "items": [item(startFrame=10, x=5, rotation=30, scale=2, pointBindings=[bind("b", "one", "RightHand", offset=[0, 0.8, 0.1]), bind("a", "two", offset=[0, 1, 2])]),
                       item(id="loose", pointBindings=[bind("a", "one", "Head")])]}
    made = scene_director.export_scene_bundle(store, {**scene, "name": "Links", "target": "godot"})
    assert sum("Link" in w and " b " in w for w in made["warnings"]) == 1, made["warnings"]
    base = Path(made["bundleDir"])
    (base / "verify.gd").write_text('''extends SceneTree
func _initialize():
    call_deferred("check")

func at(v: Vector3) -> Array:
    return [v.x, v.y, v.z]

func check():
    var stage = load("res://main.tscn").instantiate()
    root.add_child(stage)
    stage.set_process(false)
    for f in [9, 10, 11, 12, 60]:
        stage.play_at(f / 30.0)
        var effect = stage.effects[0].effect
        var row := {"frame": f, "failures": stage.failures, "shown": stage.effects[0].pivot.visible, "loose": effect.problem}
        if row.shown:
            for i in effect._ways.size():
                row[effect._header.points[i].name] = at(effect._ways[i].past[0][1])
            var hand: Dictionary = stage.effects[0].points[0]
            var turn: Quaternion = (hand.skeleton.global_transform * hand.skeleton.get_bone_global_pose(hand.bone)).basis.get_rotation_quaternion()
            row.hand = at((hand.skeleton.global_transform * hand.skeleton.get_bone_global_pose(hand.bone)).origin)
            row.away = at(turn.inverse() * (effect._ways[1].past[0][1] - Vector3(row.hand[0], row.hand[1], row.hand[2])))
            row.steps = effect._ways[1].past.size()
        print("CHECK=" + JSON.stringify(row))
    stage.queue_free()
    await create_timer(0.35).timeout
    quit()
''', encoding="utf-8")
    for args in (["--import"], ["--script", "res://verify.gd"]):
        run = subprocess.run([editor["path"], "--headless", "--path", str(base), *args], timeout=90,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        assert run.returncode == 0 and "ERROR:" not in run.stdout, run.stdout
    rows = {r["frame"]: r for r in (json.loads(s[6:]) for s in run.stdout.splitlines() if s.startswith("CHECK="))}
    assert all(r["failures"] == [] and r["loose"] == "" for r in rows.values()) and not rows[9]["shown"]
    for frame in (10, 11, 12, 60):
        # Neither the place nor the size of the effect or of the actor changes where the point is.
        assert rows[frame]["a"] == pytest.approx([-1, 1, 2], abs=1e-4)
        assert rows[frame]["away"] == pytest.approx([0, 0.8, 0.1], abs=1e-4)
    assert rows[12]["b"] != rows[10]["b"] and np.linalg.norm(np.subtract(rows[10]["hand"], [2, 1, 1])) < 1.2
    assert rows[12]["steps"] > rows[10]["steps"] >= rows[60]["steps"], "frame after frame it leaves a way behind, a jump starts anew"


@pytest.mark.skipif(not os.environ.get("ASSET_STUDIO_BROWSER"), reason="ASSET_STUDIO_BROWSER is not set")
def test_actors_move_the_points_in_the_picture(library):
    store, rig = library
    body = store.asset_path(rig["id"]).read_bytes()
    still = lambda place: dict(phase="on", start=0, length=1, position=place)
    drawn = lines()
    drawn["design"]["points"] = dict(a=still([2, 1, -1]), b=still([-1.5, 2, 0.5]))
    # The first actor looks along x, so what is ahead of it by 1 m lies 1 m along x.
    actors = [stage.Actor(body, (1, 0, -1), 90, 2.0, visible=False), stage.Actor(body, (-1.5, 0, 0.5), 0, 1.0, visible=False)]
    held = [dict(point="b", actor=1, bone="", offset=[0, 2, 0]), dict(point="a", actor=0, bone="", offset=[0, 1, 1])]
    hand = [dict(point="a", actor=1, bone="RightHand", offset=[0, 0, 0]), dict(point="b", actor=1, bone="RightHand", offset=[0, 1, 0])]
    sweep = json.loads((FIXTURES / "swept_surface.json").read_text(encoding="utf-8"))["graph"]
    sweep = copy.deepcopy(sweep)
    near, far = sweep["layers"][0]["heldBy"]
    hand = [dict(h, point=p) for h, p in zip(hand, (near, far), strict=True)]
    view = dict(eye=(0, 2, 7), target=(0, 1.2, 0))
    walker = [actors[0], stage.Actor(body, (0, 0, 0), 0, 1.0, visible=False)]

    def shots(effects, actors, frames):
        with stage.stage(effects=effects, actors=actors, **view) as shot:
            return [np.asarray(Image.open(io.BytesIO(shot(f, 480, 270))).convert("L"), float) for f in frames]
    empty, = shots([], actors, [12])
    told, = shots([stage.Effect(compile_design(drawn).pack())], actors, [12])
    # Its own place, turn and size do not matter once actors move all its points.
    bound, = shots([stage.Effect(compile_design(lines()).pack(), (0, 0, 0), 0, 1, points=held)], actors, [12])
    assert np.abs(told - empty).max() > 60 and np.abs(told - bound).mean() < 0.1
    packed = compile_design(sweep).pack()
    jumped, = shots([stage.Effect(packed, points=hand)], walker, [14])
    *_, played = shots([stage.Effect(packed, points=hand)], walker, range(15))
    blank, = shots([], walker, [14])
    assert (np.abs(played - blank) > 30).sum() > 60, "the hand sweeps a surface"
    assert np.abs(jumped - played).max() < 3, "a jump shows the same as playing up to there"


@pytest.mark.skipif(not os.environ.get("ASSET_STUDIO_BROWSER"), reason="ASSET_STUDIO_BROWSER is not set")
def test_an_actor_is_there_before_its_clip_begins_and_stays_as_the_clip_ends():
    """The picture shows what the director and the engines show: the first pose before, the last one after."""
    def shots(actor, frames):
        with stage.stage(actors=[actor], effects=[], eye=(0, 1, 3), target=(0, 0.5, 0), daylight=1) as shot:
            return [np.asarray(Image.open(io.BytesIO(shot(f, 320, 180))).convert("L"), float) for f in frames]

    body = sample_glb()  # moves 0.25 m along x within a second
    early, first, last = shots(stage.Actor(body, startFrame=20, loop=False), [0, 20, 90])
    moved, = shots(stage.Actor(body, (0.25, 0, 0), startFrame=20), [0])
    halfway, = shots(stage.Actor(body, startFrame=20), [65])
    assert np.abs(early - first).max() == 0 and np.abs(first - moved).max() > 30
    assert np.abs(last - moved).max() < 3 and np.abs(halfway - moved).max() > 30
