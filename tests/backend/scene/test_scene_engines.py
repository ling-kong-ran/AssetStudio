"""Whole scenes in game engines: what the manifest says, that everything a delivery names is in it, what keeps its name, and what is
refused. The last test needs ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor."""
from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from glb_fixture import assert_glb_matches_except_licence, rotation, sample_glb
from places import HELPERS
from scene_fixtures import FIGURE, PLAIN, actor, box, courtyard, effect, exported, moving, scene, shot, studio
from worn_model import placed_glb

from core_daemon import engine_place, engine_projects, godot_materials, motion_library, run_program, scenes
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.scene_design import bounds, camera, engines, sets
from core_daemon.scene_design.engines import godot, godot_motions
from core_daemon.scene_design.engines.manifest import Names
from core_daemon.scene_design.engines.places import around, axes
from core_daemon.scene_design.glb import with_normals
from core_daemon.store import Problem, Store
from core_daemon.workflow import shape
from core_daemon.workflow.edits import read_glb_bytes

GODOT = os.environ.get("ASSET_STUDIO_GODOT")
PROBE = HELPERS / "godot_scene_probe.gd"


@pytest.fixture(scope="module")
def yard(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("yard"))
    made = courtyard(store)
    return store, made, exported(store, made, ident="scene-yard", title="Night / 夜")


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("room"))
    made = studio(store)
    return store, made, exported(store, made, ident="scene-room")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


# ------------------------------------------------------------------------------------------------------------ the manifest
def test_the_manifest_says_the_scene_with_every_number_once(yard):
    store, made, done = yard
    said, track = done["said"], camera.bake(store, made)
    assert (said["schema"], said["id"], said["name"], said["target"], said["licence"]) == ("assetstudio.scene.v2", "scene-yard", "Night / 夜", "godot", "commercial")
    assert (said["fps"], said["frames"], said["width"], said["height"]) == (30, 120, 960, 540)
    # Two figures are one model, and two things that people call the same are two things.
    assert [row["model"] for row in said["actors"]] == [row["assetId"] for row in made["actors"]] and len(said["models"]) == 2
    assert [row["node"] for row in said["actors"]] == ["Guard", "Guest", "Guest_2"]
    guard, guest, chest = said["actors"]
    assert guard["motion"] == {"clip": 0, "speed": 1.25, "loop": True, "seconds": pytest.approx(bounds.model(store, guard["model"]).clips[0]["length"])}
    assert (guard["start"], guest["motion"]["speed"], chest["motion"], chest["pivot"]) == (12, .75, None, [.1, 0, 0])
    # What is held has its place at its own start, and goes along with one bone from then on.
    glow, line, burst = said["effects"]
    assert glow["position"] == pytest.approx(bounds.Cast(store, made).bone("guard", "RightHand", [20], (0, .1, 0))[0], abs=1e-5)
    assert glow["hold"] == {"actor": "guard", "bone": "RightHand", "offset": [0, .1, 0]} and glow["end"] is None and burst["hold"] is None
    assert [(one["point"], one["actor"], one["bone"], one["offset"]) for one in line["points"]] == [("a", "guard", "LeftHand", [0, 0, 0]), ("b", "chest", None, [0, .8, 0])]
    assert burst["end"] > burst["start"] == 60 and (burst["intensity"], burst["turn"]) == (.8, 40)
    # The steps of the guard are one voice, the bell another.
    steps = [row for row in said["sounds"] if row["of"]]
    assert len(steps) > 2 and {row["node"] for row in steps} == {"Guard_Steps"} and [row["node"] for row in said["sounds"] if not row["of"]] == ["Bell"]
    assert [(row["from"], row["to"], row["cut"]) for row in said["shots"]] == [(0, 50, False), (50, 80, True), (80, 120, True)]
    assert all(said["camera"][key] == track[key] for key in ("position", "rotation", "fov", "focus")) and len(said["camera"]["fov"]) == 120
    assert said["set"]["haze"] and said["light"] == pytest.approx(1 / (1.2 * 2 ** 13)) and said["leftOut"] == {}
    assert done["counts"] == {"models": 3, "vfx": 3, "audio": len(made["audioClips"]), "interfaces": 1, "shots": 3}


NAMED = re.compile(r'\[node name="([^"]+)"(?: type="\w+")?(?: parent="([^"]+)")?')


def nodes_of(text: str) -> set[str]:
    return {name if parent in ("", ".") else f"{parent}/{name}" for name, parent in NAMED.findall(text)}


def test_everything_that_a_delivery_names_is_in_it(yard, room):
    for store, _, done in (yard, room):
        root, folder = Path(done["path"]), Path(done["manifestPath"]).parent
        texts = {file: file.read_text(encoding="utf-8") for file in root.rglob("*") if file.suffix in (".tscn", ".tres", ".godot")}
        assert len(texts) > 5 and not [file for file in root.rglob("*") if len(str(file.relative_to(root))) > 150]
        for file, text in texts.items():
            for named in re.findall(r'"(res://[^"]+)"', text) + [f"res://{(file.parent / one).relative_to(root).as_posix()}" for one in re.findall(r'ext_resource [^\n]*path="(?!res://)([^"]+)"', text)]:
                there = root / named.removeprefix("res://")
                if there.suffix == ".translation":  # Godot makes one for every language of the table
                    there = there.with_name(there.name.split(".")[0] + ".csv")
                assert there.is_file(), (file.name, named)
        # Every track moves a node of the scene, and each clip that it plays is there.
        (main,) = folder.glob("*.tscn")
        said = (folder / "README.md").read_text(encoding="utf-8")
        assert f"`{main.name}`" in said and "{" not in said
        here, timeline = nodes_of(texts[main]), texts[folder / "timeline.tres"]
        moved = re.findall(r'tracks/\d+/path = NodePath\("([^":]+)', timeline)
        assert len(moved) > 8 and set(moved) <= here
        assert {f"Cast/{row['node']}" for row in done["said"]["actors"]} | {f"Cameras/{row['node']}" for row in done["said"]["shots"]} <= here
        for row in done["said"]["models"]:
            raw = godot_motions.one_name_each(with_normals(store.asset_path(row["id"]).read_bytes()))
            assert_glb_matches_except_licence((folder / f"models/{row['node']}.glb").read_bytes(), raw, "commercial", "perpetual")
            if row["clips"]:
                clips = lambda file: [clip["name"] for clip in read_glb_bytes((folder / f"motions/{file}.glb").read_bytes()).gltf["animations"]]
                plays = {*clips(row["node"]), *(f"in_scene/{one}" for one in clips(f"in_scene/{row['node']}"))}
                named = [json.loads(f"[{one}]") for one in re.findall(r'PackedStringArray\(((?:"[^"]*"(?:, )?)+)\)', timeline)]
                assert any(set(one) <= plays for one in named)


def test_a_package_is_the_same_scene_without_a_project(yard):
    store, made, done = yard
    package = exported(store, made, kind="package", ident="scene-yard", title="Night / 夜")
    listed = lambda one: {file.relative_to(one["path"]).as_posix() for file in Path(one["path"]).rglob("*") if file.is_file()}
    assert listed(done) - listed(package) == {"project.godot", "main.tscn"} and not listed(package) - listed(done)
    assert package["said"] == done["said"]


def test_pictures_that_godot_would_lay_elsewhere_are_laid_by_a_script(store):
    """Of models of the scene and of those that are dealt out over its ground."""
    crate, panes = store.import_bytes(box((1, 1, 1), grey=.5), "crate")["id"], store.import_bytes(placed_glb(worked_in=False), "panes")["id"]
    spread = [{"asset": panes, "count": 3, "area": [2, 9], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1}]
    done = exported(store, scene([actor("a", crate), actor("b", panes), actor("c", panes)], **{"set": {**PLAIN, "spread": spread}}))
    root, folder = Path(done["path"]), Path(done["manifestPath"]).parent
    scripts = {}
    for file in [*folder.glob("models/**/*.glb"), folder / "set/set.glb"]:
        says = any(godot_materials.SAID in row.get("extras", {}) for row in read_glb_bytes(file.read_bytes()).gltf["materials"])
        named = re.findall(r'^import_script/path="res://(.*)"$', file.with_name(file.name + ".import").read_text(encoding="utf-8"), re.M)
        assert all((root / one).is_file() for one in named)
        scripts[file.stem] = (says, [one.rpartition("/")[2] for one in named])
    assert sorted(scripts.values()) == [(False, []), (True, ["import_set.gd"]), (True, ["surfaces.gd"])]
    # Each of them finds what it builds on beside it.
    for file, needs in (("import_set.gd", 'extends "surfaces.gd"'), ("surfaces.gd", 'preload("surface.gd")'), ("surface.gd", 'preload("surface.gdshaderinc")')):
        assert needs in (root / godot.ADDON / file).read_text(encoding="utf-8") and (root / godot.ADDON / re.findall('"(.*)"', needs)[0]).is_file()


# ------------------------------------------------------------------------------------------------------------------- names
def test_a_name_stays_with_its_thing_whatever_it_is_called_later():
    names = Names({})
    assert [names.of("actor", key, title) for key, title in (("a", "Guard"), ("b", "guard"), ("c", "夜 / 1"), ("d", "??"), ("e", "con"))] == ["Guard", "guard_2", "夜_1", "actor", "con_2"]
    later = Names(names.all)
    assert later.of("actor", "a", "Captain") == "Guard" and later.of("actor", "f", "Guard") == "Guard_3" and later.of("shot", "a", "Guard") == "Guard"


@pytest.fixture
def game(tmp_path):
    project = tmp_path / "game"
    project.mkdir()
    (project / "project.godot").write_text('config_version=5\n\n[application]\n\nconfig/name="Game"\n', encoding="utf-8")
    return project


def test_a_second_delivery_updates_in_place_and_never_what_people_changed(store, game):
    engine_projects.approve(store, game)
    crate, lamp = store.import_bytes(box((1, 1, 1), grey=.5), "crate")["id"], store.import_bytes(box((.2, 1.8, .2), grey=.5), "lamp")["id"]
    made = scene([actor("a", crate, name="Crate"), actor("b", lamp, name="Lamp", x=2)], items=[effect("glow", x=1)])
    send = lambda made, **more: engines.send(store, made, "godot", str(game), title="Yard", ident="scene-1", **more)
    first = send(made)
    folder = Path(first["path"])
    said = lambda: json.loads((folder / "scene.json").read_text(encoding="utf-8"))
    assert folder.parent == game / "AssetStudioAssets" and first["counts"]["models"] == 2 and [row["node"] for row in said()["actors"]] == ["Crate", "Lamp"]
    assert send(made)["reused"] and (game / "addons/assetstudio_scene/studio_scene.gd").is_file() and (game / "addons/assetstudio_vfx").is_dir()
    # Renamed, turned around, one gone, one new: what is still there keeps its name, and nobody gets the name of what is gone.
    changed = copy.deepcopy(made)
    changed["actors"] = [{**made["actors"][1], "name": "Lantern", "x": 3}, actor("c", crate, name="Crate", z=2)]
    second = send(changed)
    assert second["path"] == first["path"] and second["updated"] and [row["node"] for row in said()["actors"]] == ["Lamp", "Crate_2"]
    # A motion that goes round now is in a file of its own, for Godot looks at the settings of one that it knows never again.
    figure = moving(store, "walk_cycle")
    used = {}
    for speed, loop in ((1.5, False), (1.5, True), (2, True), (1.5, False)):
        send(scene([actor("a", figure, name="Walker", speed=speed, loop=loop)]))
        (file,) = re.findall(r"motions/in_scene/(\w+)\.glb", next(folder.glob("*.tscn")).read_text(encoding="utf-8"))
        assert (folder / f"motions/in_scene/{file}.glb.import").read_text(encoding="utf-8").count('"settings/loop_mode": 1') == loop
        assert used.setdefault((speed, loop), file) == file
    assert len(set(used.values())) == 3
    send(changed)
    # A changed scene of the user is not written over, and nothing else is either.
    (main,) = folder.glob("*.tscn")
    main.write_text(main.read_text(encoding="utf-8") + "\n; mine\n", encoding="utf-8")
    before = {file: file.read_bytes() for file in game.rglob("*") if file.is_file()}
    with pytest.raises(Problem) as refused:
        send(made)
    assert refused.value.code == "FILES_CHANGED" and [Path(file).name for file in refused.value.extra["files"]] == [main.name]
    assert {file: file.read_bytes() for file in game.rglob("*") if file.is_file()} == before


def test_a_request_that_is_stopped_leaves_everything_as_it_was(store, game, monkeypatch):
    """Whoever sent a request to export or to send a scene can end it: the programs it waits for end, and nothing half done stays."""
    engine_projects.approve(store, game)
    made = scene([actor("a", store.import_bytes(box((1, 1, 1), grey=.5), "crate")["id"], name="Crate")])
    engines.send(store, made, "godot", str(game), title="Yard", ident="scene-1")
    everything = lambda: {file.relative_to(root): file.read_bytes() for root in (game, store.root / "exports", store.stage) for file in root.rglob("*") if file.is_file()}
    before, busy, build = everything(), threading.Event(), godot.build

    def waits(*args):
        files = build(*args)
        busy.set()
        run_program.run([sys.executable, "-c", "import time; time.sleep(120)"], cwd=game)
        return files

    monkeypatch.setattr(godot, "build", waits)
    made["actors"][0]["x"] = 3
    saved = scenes.save_scene(store, name="Yard", scene=made)["id"]
    with TestClient(create_app(store, "tok"), headers={"Authorization": "Bearer tok"}) as client, ThreadPoolExecutor(1) as pool:
        for call, route, body in (("one", "/production/scene/send/godot", {"sceneId": saved, "projectPath": str(game), "replaces": "scene-1"}),
                                  ("two", "/production/scene/export", {"sceneId": saved, "target": "godot", "format": "project"})):
            busy.clear()
            answer = pool.submit(client.post, route, params={"call": call}, json=body)
            assert busy.wait(60)
            assert client.post(f"/requests/{call}/stop").status_code == 200
            assert (refused := answer.result(30)).status_code == 409 and refused.json()["code"] == "TURN_CANCELLED"
            assert everything() == before
        # A stop that overtakes its request counts too.
        client.post("/requests/three/stop")
        assert client.post("/production/scene/export", params={"call": "three"}, json={"sceneId": saved, "target": "godot", "format": "project"}).status_code == 409
        assert everything() == before


# --------------------------------------------------------------------------------------------------------------- refusals
def test_what_cannot_be_sent_is_refused_before_anything_is_written(store, game):
    clip = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]["id"]
    figure = store.import_bytes(sample_glb(), "thing")["id"]
    whole = lambda *rows, **more: scene([actor("a", figure), *rows], **more)
    for made, status, code in (
        (scene([actor("a", clip)]), 422, "CHARACTER_BINDING_REQUIRED"),  # bones without a body
        (whole(actor("b", figure, clipIndex=9)), 422, None),
        (whole(actor("b", "glb-" + "f" * 64)), 404, None),
        (whole(items=[{**effect("e"), "previewOnly": True}]), 402, "NOT_ENTITLED"),
    ):
        with pytest.raises(Problem) as refused:
            exported(store, made)
        assert (refused.value.status, refused.value.code if code else None) == (status, code), refused.value
    with pytest.raises(Problem) as refused:
        engines.send(store, whole(), "godot", str(game), title="A", ident="scene-1")
    assert refused.value.status == 422 and not (game / "addons").exists()  # nobody has chosen this project
    # Where no scene can be sent at all, nobody is asked first what could stay behind.
    with pytest.raises(Problem) as refused:
        engines.send(store, whole(items=[effect("e")]), "blender", str(game), title="A", ident="scene-1")
    assert refused.value.status == 422 and refused.value.code != "SCENE_INCOMPLETE" and "godot" in str(refused.value)
    # An engine that nobody has heard of, and a form in which there is no scene for this one.
    for target, kind, status in (("quake", "project", 400), ("blender", "package", 422)):
        with pytest.raises(Problem) as refused:
            exported(store, whole(), target, kind)
        assert refused.value.status == status
    assert not list((store.root / "exports/scenes").glob("*"))


def test_nothing_is_written_that_lies_too_deep_to_be_opened(store, game, monkeypatch):
    """Windows moves a folder to where the paths of its files are too long, and then no program opens them."""
    engine_projects.approve(store, game)
    made = scene([actor("a", store.import_bytes(box((1, 1, 1), grey=.5), "crate")["id"])])
    held = lambda folder: {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}
    path = Path(exported(store, made)["path"])
    longest = max(len(str(file)) for file in held(path))
    monkeypatch.setattr(engine_place, "longest_path", lambda: longest + engine_place.STAGED)
    assert Path(exported(store, made)["path"]).is_dir()
    monkeypatch.setattr(engine_place, "longest_path", lambda: longest - 1)
    before = held(store.root / "exports"), held(game)
    with pytest.raises(Problem) as refused:
        exported(store, made)
    assert refused.value.code == "PATH_TOO_LONG" and str(longest) in str(refused.value)
    monkeypatch.setattr(engine_place, "longest_path", lambda: len(str(game)) + 20)
    with pytest.raises(Problem) as refused:
        engines.send(store, made, "godot", str(game), title="A", ident="scene-1")
    assert refused.value.code == "PATH_TOO_LONG" and (held(store.root / "exports"), held(game)) == before


@pytest.mark.parametrize("features, renderer, code", [('"4.3", "Forward Plus"', "", "GODOT_VERSION"), ('"C#", "4.9", "Mobile"', 'renderer/rendering_method="mobile"', None), ('"4.8"', "", None)])
def test_a_project_says_which_godot_it_is_for(store, game, features, renderer, code):
    engine_projects.approve(store, game)
    file = game / "project.godot"
    file.write_text(f"config_version=5\n\n[application]\n\nconfig/features=PackedStringArray({features})\n\n[rendering]\n\n{renderer}\n", encoding="utf-8")
    before, made = set(game.rglob("*")), scene([actor("a", store.import_bytes(box((1, 1, 1)), "crate")["id"])])
    if code:
        with pytest.raises(Problem) as refused:
            engines.send(store, made, "godot", str(game), title="A", ident="scene-1")
        assert (refused.value.status, refused.value.code) == (422, code) and set(game.rglob("*")) == before
    else:
        said = engines.send(store, made, "godot", str(game), title="A", ident="scene-1")["notes"]
        assert any("`mobile`" in note for note in said) == bool(renderer)


def test_an_agent_exports_a_saved_scene(store):
    ident = scenes.save_scene(store, name="Harbour", scene=scene([actor("a", store.import_bytes(sample_glb(), "thing")["id"])], [shot()]))["id"]
    answer = asyncio.run(create_compact_mcp(store).call_tool("scene", {"action": "export", "scene_id": ident, "params": {"target": "godot", "format": "package"}}))
    answer = answer[1] if isinstance(answer, tuple) else json.loads(answer[0].text)
    assert answer["ok"], answer
    said = json.loads(Path(answer["data"]["manifestPath"]).read_text(encoding="utf-8"))
    assert (said["id"], said["name"], answer["data"]["format"]) == (ident, "Harbour", "package") and Path(answer["data"]["open"]).is_dir()


# --------------------------------------------------------------------------------------------------------------- motions
def test_every_speed_of_a_motion_is_a_clip_of_its_own(store):
    ident = moving(store, "walk_cycle", "jump_start")
    raw = store.asset_path(ident).read_bytes()
    whole, ways = godot_motions.clip_names([{"name": "Walk/1"}, {"name": "Walk 1"}], [(0, (1.5, True)), (0, (1, False)), (1, godot_motions.STANDING), (1, (.5, False))])
    assert whole == ["Walk 1", "Walk 1 2"] and set(ways.values()) == {"Walk 1", "Walk 1 x1_5 loop", "Walk 1 2 (standing)", "Walk 1 2 x0_5"}
    made = read_glb_bytes(godot_motions.library(raw, {**{name: (i, (1, False)) for i, name in enumerate(whole)}, **{name: use for use, name in ways.items()}})).gltf
    lasts = {clip["name"]: max(made["accessors"][one["input"]]["max"][0] for one in clip["samplers"]) for clip in made["animations"]}
    assert set(lasts) == {*whole, *ways.values()}
    assert lasts["Walk 1 x1_5 loop"] == pytest.approx(lasts["Walk 1"] / 1.5) and lasts["Walk 1 2 x0_5"] == pytest.approx(lasts["Walk 1 2"] * 2) and lasts["Walk 1 2 (standing)"] == 0


def test_surfaces_without_normals_are_as_flat_as_the_app_draws_them():
    made = read_glb_bytes(with_normals(box((1, 2, 3))))
    (part,) = made.gltf["meshes"][0]["primitives"]
    points, normals = (shape._read_accessor(made, part["attributes"][name]) for name in ("POSITION", "NORMAL"))
    # Each of the twelve triangles looks straight out of its side.
    assert len(points) == 36 and all(sum(abs(n)) == 1 and n @ (p - (0, 1, 0)) > 0 for n, p in zip(normals, points))
    assert with_normals(FIGURE.read_bytes()) == FIGURE.read_bytes()


def test_nodes_of_one_name_get_names_of_their_own():
    from glb_fixture import GlbBuilder

    raw = GlbBuilder().pack([{"name": "arm:l", "children": [1, 2]}, {"name": "arm_l"}, {"name": "hand", "children": [3]}, {"name": "hand"}], [])
    named = [node["name"] for node in read_glb_bytes(godot_motions.one_name_each(raw)).gltf["nodes"]]
    assert named == ["arm:l", "arm_l_2", "hand", "hand_2"] and godot_motions.one_name_each(box((1, 1, 1))) == box((1, 1, 1))


# ----------------------------------------------------------------------------------------------------------------- Godot
def turned(a, b) -> float:
    """Degrees between two sets of axes."""
    a, b = (np.asarray(one) / np.linalg.norm(one, axis=0) for one in (a, b))
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(a.T @ b) - 1) / 2))))


def between(track, frame, focal=False):
    """The camera at a moment between two frames: evenly from one to the next, but not across a cut. `focal`: the engine keeps the
    focal length, so that goes evenly and not the angle."""
    low = int(frame)
    here, there = camera.at(track, low), camera.at(track, low if low + 1 in track["cuts"] or low == frame else low + 1)
    out = {key: np.asarray(here[key]) * (1 - frame + low) + np.asarray(there[key]) * (frame - low) for key in ("position", "rotation", "fov")}
    if focal:
        lengths = [1 / math.tan(math.radians(one["fov"]) / 2) for one in (here, there)]
        out["fov"] = 2 * math.degrees(math.atan(1 / (lengths[0] * (1 - frame + low) + lengths[1] * (frame - low))))
    return out


def check_bones(store, made, said, frame, state, *, near=.01, written=godot_motions.bone_name):
    """Every bone is where the app has it at a frame, and as it is turned there. `written`: how the engine writes the name of a bone."""
    cast, at = bounds.Cast(store, made), f"frame {frame:.2f}"
    for row in said["actors"]:
        mine = {name: state["bones"][key] for name in bounds.model(store, row["model"]).names if (key := f"{row['node']}/{written(name)}") in state["bones"]}
        assert mine or not next(one["bones"] for one in said["models"] if one["id"] == row["model"]), (at, row["node"])  # some engines give bones to loose parts too
        for name, place in mine.items():
            stands, *ends = (cast.bone(row["id"], name, [frame], offset)[0] for offset in ((0, 0, 0), *np.eye(3)))
            assert np.linalg.norm(stands - place[:3]) < near, (at, row["node"], name)
            assert turned(np.reshape(place[3:], (3, 3)).T, np.stack([end - stands for end in ends], 1)) < 50 * near, (at, row["node"], name)
        assert state["things"][row["node"]][1] == row["visible"]


def check_state(store, made, said, frame, state, *, near=.01, lens=.1, focal=False, written=godot_motions.bone_name):
    """The scene in the engine at a frame is that of the app: every bone, the camera, the effects, what is seen."""
    frame = round(frame) if abs(frame - round(frame)) < .005 else frame  # moments are rounded in an engine
    cast, track, at = bounds.Cast(store, made), camera.bake(store, made), f"frame {frame:.2f}"
    check_bones(store, made, said, frame, state, near=near, written=written)
    here = between(track, frame, focal)
    assert state["camera"] == next(row["node"] for row in reversed(said["shots"]) if row["from"] <= frame), at
    assert np.linalg.norm(np.subtract(state["eye"][:3], here["position"])) < near, at
    assert turned(np.reshape(state["eye"][3:], (3, 3)).T, rotation(here["rotation"] / np.linalg.norm(here["rotation"]))) < .5 and state["fov"] == pytest.approx(here["fov"], abs=lens), at
    for row in said["effects"]:
        moment, place = state["effects"][row["node"]]
        assert turned(np.reshape(place[3:], (3, 3)).T, around(row["turn"])) < .5, (at, row["node"])  # whatever it is held by
        seconds, whole = (frame - row["start"]) / said["fps"], None if row["end"] is None else (row["end"] - row["start"] + 1) / said["fps"]
        assert moment < 0 if seconds < -1e-3 else moment == pytest.approx(seconds if whole is None else min(seconds, whole), abs=.02), (at, row["node"])
        if row["hold"] and seconds >= 0:
            assert np.linalg.norm(cast.bone(row["hold"]["actor"], row["hold"]["bone"], [frame], row["hold"]["offset"])[0] - place[:3]) < near, (at, row["node"])
        elif not row["hold"]:
            assert np.linalg.norm(np.subtract(row["position"], place[:3])) < 1e-3, (at, row["node"])
    assert state["seen"] == {row["node"]: row["from"] <= frame < row["to"] for row in said["interfaces"]}, at


def test_matt_surfaces_in_godot_get_the_light_from_all_around(tmp_path):
    """Godot leaves less of the differences in a picture than a matt surface has (KEEPS, measured on a white ball in Godot 4.8): against
    the light that comes from every part of it, in a room with a window, in a dark one where everything comes from there, under a sky."""
    rows, columns = 64, 128
    up, side = (.5 - (np.arange(rows) + .5) / rows) * np.pi, ((np.arange(columns) + .5) / columns - .5) * 2 * np.pi
    way = np.stack([np.cos(up)[:, None] * np.cos(side), np.broadcast_to(np.sin(up)[:, None], (rows, columns)), np.cos(up)[:, None] * np.sin(side)], -1)
    ball = np.broadcast_to(np.cos(up)[:, None], (rows, columns)) * (np.pi / rows) * (2 * np.pi / columns)
    window = (way @ [.8, .36, .48])[..., None]
    room, cave, sky = .4 + .1 * way[..., 1:2] + (window > .7) * [3., 2.5, 2.], .02 + (window > .96) * [36., 30., 24.], np.repeat(1 + .3 * way[..., 1:2], 3, -1)

    def caught(picture, weigh):
        return np.stack([(picture * (weigh(way @ n) * ball)[..., None]).sum((0, 1)) for n in axes([[0, 0, 0, 1], [.5, .5, .5, .5], [.3, -.1, .2, .927]]).reshape(-1, 3)])

    def off(picture, shown):
        waves = (lambda near: 1, lambda near: 3 * near, lambda near: 5 * (3 * near ** 2 - 1) / 2)
        blurred = caught(shown, lambda near: sum(keeps * wave(near) for keeps, wave in zip(godot.KEEPS, waves)) / 4 / np.pi)
        right = caught(picture, lambda near: np.maximum(near, 0) / np.pi)
        return np.abs(blurred - right).max() / right.mean()

    file = tmp_path / "around.hdr"

    def lit(picture):
        file.write_bytes(sets.radiance(picture))
        file.write_bytes(godot.lit_by(file))
        return sets.pixels(file)

    assert off(room, lit(room)) < .06 < .1 < off(room, room)
    assert off(cave, lit(cave)) < off(cave, cave) * 1.01  # it cannot be mended there, and is not made worse
    assert off(sky, lit(sky)) < .01 and np.abs(lit(sky) - sky).max() < .1  # hardly another picture


@pytest.mark.skipif(not GODOT, reason="needs ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor")
def test_godot_shows_what_the_app_shows(yard, room, tmp_path):
    """One scene is a project of its own, the other is sent into it."""
    game = tmp_path / "game"
    shutil.copytree(yard[2]["path"], game)
    store, made, _ = room
    engine_projects.approve(store, game)
    sent = engines.send(store, made, "godot", str(game), title=made["name"], ident="scene-room")
    (game / "probe.gd").write_bytes(PROBE.read_bytes())

    def run(*args):
        done = subprocess.run([GODOT, "--headless", "--audio-driver", "Dummy", "--fixed-fps", "60", "--path", str(game), *args], capture_output=True, text=True, encoding="utf-8", timeout=600)
        wrong = [line for line in (done.stdout + done.stderr).splitlines() if re.search("ERROR|WARNING", line) and "at exit" not in line]
        assert done.returncode == 0 and not wrong, "\n".join(wrong) or done.stdout[-2000:]

    run("--editor", "--import")
    for (store, made, _), folder in ((yard, Path(yard[2]["manifestPath"]).parent.relative_to(yard[2]["path"])), (room, Path(sent["path"]).relative_to(game))):
        said = json.loads((game / folder / "scene.json").read_text(encoding="utf-8"))
        (main,) = (game / folder).glob("*.tscn")
        cuts = [row["from"] for row in said["shots"][1:]]
        frames = sorted({0, *cuts, *(cut - 1 for cut in cuts), *(row["start"] for row in said["effects"]), said["frames"] - 1})
        (game / "probe.json").write_text(json.dumps({"scene": f"res://{main.relative_to(game).as_posix()}", "fps": said["fps"], "frames": frames, "pictures": None, "settle": 0}), encoding="utf-8")
        run("-s", "res://probe.gd")
        found = json.loads((game / "said.json").read_text(encoding="utf-8"))
        # Everything of the manifest is a node, and nothing else is in these places.
        for place, rows in (("Cast", "actors"), ("Effects", "effects"), ("Cameras", "shots"), ("Interfaces", "interfaces"), ("Sounds", "sounds")):
            assert {path.split("/")[1] for path in found["nodes"] if path.startswith(place + "/")} == {row["node"] for row in said[rows]}, place
        lamps = {"sun": "DirectionalLight3D", "point": "OmniLight3D", "spot": "SpotLight3D", "area": "AreaLight3D"}
        assert {path: kind for path, kind in found["nodes"].items() if re.fullmatch(r"Set/\w+", path) and "Light" in kind} == {f"Set/{row['node']}": lamps[row["type"]] for row in said["set"]["lights"]}
        for frame, state in [*found["dragged"].items(), *found["back"].items()]:
            check_state(store, made, said, int(frame), state)
        # Playing, everything is where the time line is, and each sound is heard.
        assert len(found["played"]) > said["frames"] / said["fps"] * 50
        for frame, state in [row for row in found["played"] if row[0] < said["frames"] - 1][5::23]:
            check_state(store, made, said, frame, state)
        # Begun in the middle, paused, going on and after a jump, too, and the last picture stays.
        ended = found["handled"].pop("ended")[1]
        check_bones(store, made, said, said["frames"], ended)
        assert ended["camera"] == said["shots"][-1]["node"]
        assert found["handled"]["begun"][0] == found["handled"]["paused"][0] < found["handled"]["gone on"][0]
        for frame, state in found["handled"].values():
            check_state(store, made, said, frame, state)
        assert {name for _, state in found["played"] for name in state["sounds"]} == {row["node"] for row in said["sounds"] if not row["muted"]}
