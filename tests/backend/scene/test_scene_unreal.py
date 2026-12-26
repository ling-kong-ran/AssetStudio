"""Whole scenes in Unreal: what the editor is given to make, that a model on one skeleton is the same model, that a second delivery makes
its levels anew and never what people changed. The last test needs ASSET_STUDIO_UNREAL, the path of UnrealEditor-Cmd of Unreal 5.8."""
from __future__ import annotations

import copy
import io
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from glb_fixture import GlbBuilder, quaternion, rotation
from PIL import Image
from scene_fixtures import CORNERS, PLAIN, SIDES, actor, box, courtyard, effect, exported, scene, shot, studio
from test_scene_engines import check_bones, check_state
from worn_model import placed_glb

import ui_documents
from core_daemon import engine_place, engine_projects, ui_vector
from core_daemon.materials_apart import lies
from core_daemon.scene_design import bounds, engines
from core_daemon.scene_design.engines import unreal, unreal_models
from core_daemon.scene_design.engines.one_skeleton import one_skeleton
from core_daemon.scene_design.glb import SHINES, with_normals
from core_daemon.store import Problem, Store
from core_daemon.workflow import shape
from core_daemon.workflow.edits import _read_image_bytes, read_glb_bytes, write_glb_bytes
from places import HELPERS

UNREAL = os.environ.get("ASSET_STUDIO_UNREAL")
PROBE = HELPERS / "unreal_scene_probe.py"


@pytest.fixture(scope="module")
def yard(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("yard"))
    made = courtyard(store)
    return store, made, exported(store, made, "unreal", ident="scene-yard", title="Night / 夜")


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("room"))
    made = studio(store)
    return store, made, exported(store, made, "unreal", ident="scene-room")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


# --------------------------------------------------------------------------------------------------- what the editor makes it from
def test_the_plan_has_everything_of_the_scene_and_every_file_it_names(yard, room):
    for store, made, done in (yard, room):
        folder, said = Path(done["manifestPath"]).parent, done["said"]
        plan = json.loads((folder / "build.json").read_text(encoding="utf-8"))
        for rows, about in (("cast", "actors"), ("effects", "effects"), ("shots", "shots"), ("screens", "interfaces"), ("models", "models")):
            assert [row["name"] for row in plan[rows]] == [row["node"] for row in said[about]], rows
        assert {row["name"] for row in plan["voices"]} == {row["node"] for row in said["sounds"]} and [row["name"] for row in plan["lamps"]] == [row["node"] for row in said["set"]["lights"]]
        assert {row["name"] for row in plan["set"]["parts"]} == {row["name"] for row in said["set"]["nodes"]}
        files = [row["file"] for rows in ("models", "effects", "takes", "screens") for row in plan[rows]] + ["set/set.glb", "set/sky.hdr", "set/around.hdr"]
        assert not [file for file in files if not (folder / file).is_file()]
        markers = {row["name"] for row in plan["holds"]}
        assert {name for row in plan["effects"] for name in ([row["hold"]] if row["hold"] else []) + [*row["points"].values()]} == markers
        assert len({row["grip"] for row in plan["holds"] if row["bone"]}) == len({(row["actor"], row["bone"]) for row in plan["holds"] if row["bone"]})
        # Unreal has twice the candelas of an area lamp in its light.
        assert [row["strength"] * (2 if row["type"] == "area" else 1) for row in plan["lamps"]] == pytest.approx([row["strength"] * max(unreal._color(row["color"])[1], 0) for row in said["set"]["lights"]])
        # The exposure of the app, 1 / (1.2 * 2 ^ EV), and nothing that adapts.
        assert 2 ** plan["picture"]["auto_exposure_bias"] == pytest.approx(1 / (1.2 * 2 ** made["set"]["finish"]["exposure"]))
        # Centimetres, forward right up.
        first, camera = plan["shots"][0]["moves"][0], said["camera"]["position"][:3]
        assert first[:3] == pytest.approx([100 * camera[2], -100 * camera[0], 100 * camera[1]], abs=1e-3)
        readme = (folder / "README.md").read_text(encoding="utf-8")
        assert f"`{folder.name}`" in readme and "{" not in readme
        root = Path(done["path"])
        assert json.loads((root / "Scene.uproject").read_text(encoding="utf-8"))["EngineAssociation"] == "5.8"
        assert f"AssetStudioAssets/{folder.name}/build_scene.py" in (root / "Content/Python/init_unreal.py").read_text(encoding="utf-8")
        assert not [file for file in root.rglob("*") if len(str(file.relative_to(root))) > 150]


@pytest.mark.parametrize(("speed", "start", "loop"), [(1, 0, True), (3.5, 7, True), (.4, 10, True), (2, 5, False), (.3, 0, False)])
def test_at_every_moment_an_actor_is_where_it_is_in_its_clip(store, speed, start, loop):
    asset = store.import_bytes(odd_model(), "odd")["id"]
    made = scene([actor("a", asset, clipIndex=0, speed=speed, startFrame=start, loop=loop)], frames=90)
    done = exported(store, made, "unreal")
    plan, motion = json.loads((Path(done["manifestPath"]).parent / "build.json").read_text(encoding="utf-8")), done["said"]["actors"][0]["motion"]
    whole = np.array([max(shape._read_accessor(read_glb_bytes(raw), one["input"], "SCALAR").max() for one in read_glb_bytes(raw).gltf["animations"][0]["samplers"])
                      for raw in [next(Path(done["manifestPath"]).parent.glob("models/*.glb")).read_bytes()]])[0]
    plays = plan["cast"][0]["plays"]
    assert [row["to"] for row in plays[:-1]] == [row["from"] for row in plays[1:]] and plays[0]["from"] == 0 and plays[-1]["to"] == made["frames"]
    for row in plays:
        long = (row["to"] - row["from"]) / plan["fps"]
        for frame in np.linspace(row["from"], row["to"], 9)[:-1]:
            at, wanted = row["offset"] + (frame - row["from"]) / plan["fps"] * row["rate"], max(0, frame - start) / plan["fps"] * speed
            # Unreal begins a clip again only in a section that is longer than the clip, whatever the rate.
            assert at <= whole + 1e-6 or long > whole
            at, wanted = at / whole, wanted / motion["seconds"]
            assert (abs((at - wanted + .5) % 1 - .5) if loop else abs(at - min(wanted, 1))) < 1e-3


# ---------------------------------------------------------------------------------------------------------------- models
def odd_model() -> bytes:
    """Two skins on the same bones, the second bound in another pose; a mirrored part that changes its shape, on a bone, with one that
    turns on it; and a loose part."""
    glb, corners = GlbBuilder(), lambda size, at: {"pos": (CORNERS - .5) * size + at, "faces": [t for a, b, c, d in SIDES for t in ([a, b, c], [a, c, d])]}
    bones, turns = [{"name": "Arm", "rotation": quaternion((1, 0, 0), 30), "scale": [.5] * 3, "children": [1]}, {"name": "左手.L", "translation": [0, .2, 0], "children": [2]}], (20, 70)
    hand = {"name": "b c", "translation": [0, 1, 0], "rotation": quaternion((0, 0, 1), turns[0]), "children": [3]}
    nodes = [*bones, hand, {"name": "Blade", "translation": [0, .8, 0], "scale": [1, 2, -1], "mesh": 2, "weights": [.25], "children": [7]}, {"name": "Skin", "mesh": 0, "skin": 0}, {"name": "Coat", "mesh": 1, "skin": 1},
             {"name": "Ball", "translation": [2, 0, 0], "mesh": 3}, {"name": "Tip", "translation": [.1, .5, .3], "rotation": quaternion((0, 1, 0), 40), "mesh": 3}]
    parts, skins = [], []

    def stands(at, turn=(0., 0, 0, 1), size=1.):
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = rotation(turn) * size, at
        return out

    for turn in turns:
        root, up = stands((0, 0, 0), quaternion((1, 0, 0), 30), .5), stands((0, .2, 0))
        tip = up @ stands((0, 1, 0), quaternion((0, 0, 1), turn))
        parts.append(glb.primitive(corners([.3, 2, .3], [0, 1, 0]), material=0))
        parts[-1]["attributes"] |= {"JOINTS_0": glb.accessor(np.tile([0, 1, 0, 0], (8, 1))), "WEIGHTS_0": glb.accessor(np.where(CORNERS[:, [1]] > 0, [[.2, .8, 0, 0]], [[1., 0, 0, 0]]))}
        skins.append({"joints": [1, 2], "inverseBindMatrices": glb.accessor(np.stack([np.linalg.inv(root @ bone).T.reshape(16) for bone in (up, tip)]))})
    blade, wide = corners([.1, 1, .3], [0, .5, 0]), np.zeros((8, 3))
    wide[:, 0] = blade["pos"][:, 0]
    parts += [{**glb.primitive(blade, material=1), "targets": [{"POSITION": glb.accessor(wide)}]}, glb.primitive(corners([.4, .4, .4], [0, 0, 0]), material=0)]
    clock = glb.accessor(np.array([0, .4, .777]), min=[0], max=[.777])
    moves = [(2, "rotation", [quaternion((0, 0, 1), angle) for angle in (20, 90, -30)]), (6, "translation", [[2, 0, 0], [2, 1, 0], [3, 0, 0]]), (3, "weights", [0., 1, .5]),
             (7, "rotation", [quaternion((0, 1, 0), angle) for angle in (40, 0, 80)]), (7, "translation", [[.1, .5, .3], [.1, .5, .6], [.2, .5, 0]])]
    clip = {"channels": [{"sampler": i, "target": {"node": node, "path": path}} for i, (node, path, _) in enumerate(moves)], "samplers": [{"input": clock, "output": glb.accessor(np.array(rows, float))} for *_, rows in moves]}
    return glb.pack(nodes, parts, skins=skins, animations=[{"name": "Go/1", **clip}, {"name": "Go 1", **clip}],
                    materials=[{"emissiveFactor": [1, .5, 0]}, {"alphaMode": "BLEND", "extensions": {SHINES: {"emissiveStrength": 4}}, "emissiveFactor": [1, 1, 1]}])


def test_a_model_on_one_skeleton_is_the_same_model():
    raw = odd_model()
    (whole, mirrored), was = one_skeleton(raw), bounds.Model(raw)
    now = bounds.Model(whole)
    gltf = now.doc.gltf
    worn = [node for node in gltf["nodes"] if "mesh" in node]
    assert {name: signs.tolist() for name, signs in mirrored.items()} == {"Blade": [1, 1, -1], "Tip": [1, 1, -1]}
    assert len(gltf["skins"]) == 1 and len(worn) == 5 and all(node["skin"] == 0 for node in worn)
    times = np.array([0., .2, .5, .777])
    for clip in (None, 0):
        assert np.abs(was.placed(clip, times) - now.placed(clip, times)).max() < 1e-5, clip
        stood, stands = was.pose(clip, times)[0], now.pose(clip, times)[0]
        for name in ("Arm", "左手.L", "b c", "Blade", "Ball", "Tip"):
            axes = np.append(mirrored.get(name, np.ones(3)), 1)
            assert np.abs(stood[:, was.names[name]] * axes - stands[:, now.names[name]]).max() < 1e-6, (clip, name)
            assert (np.linalg.det(stands[:, now.names[name], :3, :3]) > 0).all()  # Unreal cannot take a mirrored bone apart
    # One without a clip stands still in one.
    (still,) = read_glb_bytes(one_skeleton(box((1, 1, 1)))[0]).gltf["animations"]
    assert still["name"] == "still"


def test_every_corner_that_can_change_has_a_direction_along_its_surface():
    # Two pictures on a square that looks at +z, its right half without any extent of its picture; the second is mirrored.
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [3, 1, 0], [2, 1, 0]], float)
    faces, seen = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], np.array([[0, 1], [1, 1], [1, 0], [0, 0], *[[.5, .5]] * 4])

    def directions(changes, mapped=True):
        glb, nodes, parts = GlbBuilder(), [], []
        for way in (1, -1):
            parts.append(glb.primitive({"pos": square, "faces": faces}, material=0))
            parts[-1]["attributes"] |= {"NORMAL": glb.accessor(np.tile([0., 0, 1], (8, 1)))} | ({"TEXCOORD_0": glb.accessor(seen * [way, 1])} if mapped else {})
            if changes:
                parts[-1]["targets"] = [{"POSITION": glb.accessor(square)}]
            nodes.append({"name": f"part {way}", "mesh": len(nodes)})
        doc = read_glb_bytes(one_skeleton(glb.pack(nodes, parts, materials=[{}]))[0])
        rows = [part["attributes"].get("TANGENT") for node in doc.gltf["nodes"] if "mesh" in node for part in doc.gltf["meshes"][node["mesh"]]["primitives"]]
        return [None if row is None else shape._read_accessor(doc, row, "VEC4") for row in rows]

    assert directions(changes=False) == [None, None]  # then Unreal finds its own
    plain, mirrored = directions(changes=True)
    assert np.allclose(plain[:4], [1, 0, 0, 1]) and np.allclose(mirrored[:4], [-1, 0, 0, -1])
    for rows in (plain, mirrored, *directions(changes=True, mapped=False)):
        assert np.allclose(np.linalg.norm(rows[:, :3], axis=1), 1) and np.allclose(rows[:, 2], 0) and (np.abs(rows[:, 3]) == 1).all()


def test_materials_of_a_scene_are_as_the_importer_reads_them(store):
    """It reads PNG and JPEG and nothing else, and lights bumps rightly on the first UV set only."""
    raw = placed_glb(worked_in=False)
    model, webp = read_glb_bytes(raw), io.BytesIO()
    color = Image.open(io.BytesIO(bytes(_read_image_bytes(model, 0)))).convert("RGB")
    color.save(webp, "WEBP", lossless=True)
    model.gltf["images"].append({"bufferView": shape._append_buffer_view(model, webp.getvalue()), "mimeType": "image/webp"})
    model.gltf["textures"][0] = {"extensions": {"EXT_texture_webp": {"source": len(model.gltf["images"]) - 1}}}
    model.gltf["extensionsRequired"] = ["EXT_texture_webp"]
    model.gltf["extensionsUsed"] += ["EXT_texture_webp", "KHR_materials_iridescence"]
    model.gltf["materials"][0]["extensions"] = {"KHR_materials_iridescence": {"iridescenceFactor": 1}}
    panes, plain = store.import_bytes(write_glb_bytes(model), "panes")["id"], store.import_bytes(raw, "plain")["id"]
    spread = [{"asset": plain, "count": 3, "area": [2, 9], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1}]
    done = exported(store, scene([actor("a", panes)], **{"set": {**PLAIN, "spread": spread}}), "unreal")
    folder = Path(done["manifestPath"]).parent
    (body,), dealt = (read_glb_bytes(file.read_bytes()) for file in folder.glob("models/*.glb")), read_glb_bytes((folder / "set/set.glb").read_bytes())
    for doc, count in ((body, 4), (dealt, 4)):
        assert [lies(row["normalTexture"])[0] for row in doc.gltf["materials"] if "normalTexture" in row] == [0] * count
    assert "EXT_texture_webp" not in json.dumps(body.gltf)
    assert np.array_equal(Image.open(io.BytesIO(bytes(_read_image_bytes(body, body.gltf["textures"][0]["source"])))), color)
    assert [("Pane 0" in note, "KHR_materials_iridescence" in note) for note in done["notes"] if "Pane" in note] == [(True, True)]
    model.gltf["textures"][0] = {"extensions": {"MSFT_texture_dds": {"source": 0}}}
    with pytest.raises(Problem, match="PNG 或 JPEG"):
        exported(store, scene([actor("a", store.import_bytes(write_glb_bytes(model), "dds")["id"])]), "unreal")


def leaning(moves: bool) -> bytes:
    """A slab turned inside of a post that is stretched, which leaves it askew."""
    glb = GlbBuilder()
    faces, turn = [t for a, b, c, d in SIDES for t in ([a, b, c], [a, c, d])], quaternion((0, 0, 1), 35)
    parts = [glb.primitive({"pos": (CORNERS - .5) * size, "faces": faces}, material=0) for size in ((.3, .3, .3), (.8, .1, .3))]
    nodes = [{"name": "Post", "scale": [1, 3, 1], "translation": [.5, 0, 0], "mesh": 0, "children": [1]}, {"name": "Slab", "translation": [0, .3, 0], "rotation": turn, "mesh": 1}]
    clock = glb.accessor(np.array([0, 1.]), min=[0], max=[1.])
    clip = {"name": "nod", "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}], "samplers": [{"input": clock, "output": glb.accessor(np.array([[0, 0, 0, 1.], quaternion((0, 1, 0), 30)]))}]}
    return glb.pack(nodes, parts, **({"animations": [clip]} if moves else {}))


def in_unreal(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """The corners of a model on one skeleton while nothing moves it, and what stands upright on it there. Unreal takes the turns of the
    bones and their sizes together one by one, and turns what stands upright like a corner."""
    doc, bones, corners, upright = read_glb_bytes(raw), {}, [], []
    gltf, todo = doc.gltf, [(node, np.zeros(3), np.eye(3), np.ones(3)) for node in doc.gltf["scenes"][0]["nodes"]]
    while todo:
        node, at, turn, size = todo.pop()
        about = gltf["nodes"][node]
        at, turn, size = at + turn @ (size * about.get("translation", 0)), turn @ rotation(about.get("rotation", (0, 0, 0, 1))), size * about.get("scale", 1)
        bones[node] = np.vstack([np.column_stack([turn * size, at]), [0, 0, 0, 1]])
        todo += [(child, at, turn, size) for child in about.get("children", [])]
    (skin,) = gltf["skins"]
    ways = np.stack([bones[node] for node in skin["joints"]]) @ shape._read_accessor(doc, skin["inverseBindMatrices"], "MAT4").reshape(-1, 4, 4).swapaxes(1, 2)
    for node in gltf["nodes"]:
        for part in gltf["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            rows = part["attributes"]
            way = ways[np.asarray(shape._read_accessor(doc, rows["JOINTS_0"], "VEC4")).astype(int)[:, 0]]  # each of its corners has one bone
            corners.append(np.einsum("cij,cj->ci", way[:, :3, :3], shape._read_accessor(doc, rows["POSITION"], "VEC3")) + way[:, :3, 3])
            turned = np.einsum("cij,cj->ci", way[:, :3, :3], shape._read_accessor(doc, rows["NORMAL"], "VEC3"))
            upright.append(turned / np.linalg.norm(turned, axis=1, keepdims=True))
    return np.concatenate(corners), np.concatenate(upright)


def test_what_is_askew_has_its_shape_although_unreal_has_no_such_thing():
    still, moves, light = with_normals(leaning(False)), with_normals(leaning(True)), 1 / 512
    model = lambda raw, clips: unreal_models.model(raw, bool(clips), clips, light)
    there = bounds.Model(still).placed(None, np.zeros(1))
    # A still one has its corners there. One that moves begins like that, and it is said that it does not go on so.
    flat, posed = model(still, []), model(moves, [{"name": "nod", "seconds": 1.0}])
    assert np.abs(bounds.Model(flat.raw).placed(None, np.zeros(1)) - there).max() < 1e-6 and not flat.leans and posed.leans
    corners, upright = in_unreal(posed.raw)
    assert np.abs(corners - there[0]).max() < 1e-6
    own = np.concatenate([shape._read_accessor(read_glb_bytes(flat.raw), part["attributes"]["NORMAL"], "VEC3") for mesh in read_glb_bytes(flat.raw).gltf["meshes"][-2:] for part in mesh["primitives"]])
    assert np.abs(upright - own).max() < 1e-5
    assert not model(with_normals(box((1, 1, 1))), [{"name": "nod", "seconds": 1.0}]).leans


def test_a_clip_ends_with_a_pose_and_has_a_name_that_unreal_takes():
    raw, light = odd_model(), 1 / 512
    clips = [{"name": name, "seconds": clip["length"]} for name, clip in zip(("Go/1", "Go 1"), bounds.Model(raw).clips, strict=True)]
    made = unreal_models.model(raw, True, clips, light)
    doc = read_glb_bytes(made.raw)
    assert made.clips == ["_Go_1", "_Go_1_2"] == [clip["name"] for clip in doc.gltf["animations"]] and made.complete
    for clip, by, before in zip(doc.gltf["animations"], made.stretch, clips):
        last = max(shape._read_accessor(doc, one["input"], "SCALAR").max() for one in clip["samplers"])
        assert last == pytest.approx(before["seconds"] * by) and last * made.rate == pytest.approx(round(last * made.rate), abs=1e-3) and abs(by - 1) < .5 / made.rate / before["seconds"] + 1e-6
    # The bones have the names that the importer writes, and what glows is as bright as without a scene.
    assert {unreal_models.bone_name(name) for name in ("左手.L", "b c")} == {"左手_L", "b-c"}
    assert [material["extensions"][SHINES]["emissiveStrength"] for material in doc.gltf["materials"]] == [512, 2048]
    assert unreal_models.model(box((1, 1, 1), grey=.5), False, [], light).complete is False


def test_what_stays_until_its_next_key_does_so_in_unreal():
    """The importer goes to the nearest key of what is held, and of a curve with several shapes it takes one number after another."""
    glb, times = GlbBuilder(), [0., .8, 1.]
    clock = glb.accessor(np.array(times))
    held = {"translation": [[0, 0, 0], [0, 1, 0], [0, 3, 0]], "rotation": [quaternion((0, 1, 0), angle) for angle in (0, 90, 30)], "scale": [[1, 1, 1], [2, 2, 2], [1, 1, 1]]}
    shapes = np.array([[[0, 0], [.1, .9], [1, 0]], [[0, 1], [.6, .4], [0, 0]], [[0, 0], [1, .2], [0, 0]]])  # keys, (in, value, out), two shapes
    body = {**glb.primitive({"pos": CORNERS, "faces": [t for a, b, c, d in SIDES for t in ([a, b, c], [a, c, d])]}, material=0), "targets": [{"POSITION": glb.accessor(CORNERS * size)} for size in (1., -.5)]}
    samplers = [*({"input": clock, "output": glb.accessor(np.array(rows, float)), "interpolation": "STEP"} for rows in held.values()), {"input": clock, "output": glb.accessor(shapes.ravel()), "interpolation": "CUBICSPLINE"}]
    clip = {"name": "shut", "samplers": samplers, "channels": [{"sampler": i, "target": {"node": 0, "path": path}} for i, path in enumerate([*held, "weights"])]}
    raw = glb.pack([{"name": "door", "mesh": 0}], [body], materials=[{}], animations=[clip])
    made = unreal_models.model(raw, True, [{"name": "shut", "seconds": 1.0}], 1 / 512)
    assert made.rate == 120  # what jumps glides from one pose to the next, and a scene may play it slowly
    still = [{**sampler, "output": glb.accessor(np.array(rows[:1] * 3, float))} for sampler, rows in zip(samplers, held.values())]
    calm = glb.pack([{"name": "door", "mesh": 0}], [body], materials=[{}], animations=[{**clip, "samplers": [*still, samplers[-1]]}])
    assert unreal_models.model(calm, True, [{"name": "shut", "seconds": 1.0}], 1 / 512).rate == 30
    doc, poses = read_glb_bytes(made.raw), np.arange(made.rate + 1) / made.rate
    (clip,), read = doc.gltf["animations"], {}
    for channel in clip["channels"]:  # as InterchangeGltfAnimation.cpp does it
        sampler, path = clip["samplers"][channel["sampler"]], channel["target"]["path"]
        at, rows = np.ravel(shape._read_accessor(doc, sampler["input"], "SCALAR")), shape._read_accessor(doc, sampler["output"])
        assert sampler["interpolation"] == "LINEAR", path
        rows = rows.reshape(len(at), -1)
        read[path] = np.stack([np.interp(poses, at, column) for column in rows.T], 1)
    app = [np.searchsorted(times, pose + 1e-6, side="right") - 1 for pose in poses]
    for path, rows in held.items():
        assert np.abs(read[path] - np.array(rows)[app]).max() < 1e-5, path
    _, weights = bounds.Model(raw).pose(0, poses)
    assert np.abs(read["weights"] - weights[0]).max() < 1e-5


def test_motions_are_found_when_the_path_has_no_room_for_their_names(monkeypatch):
    def shortened(name, room):  # GetAssetNameWBudget in the engine's InterchangeHelper.cpp
        left = (room - 2) // 2
        return name if len(name) <= room else name[:left + 1] + "_" + name[len(name) - (room - 2 - left + 1):]

    monkeypatch.setitem(sys.modules, "unreal", MagicMock())
    called = runpy.run_path(str(engine_place.bridge_scripts() / "materials/unreal/unreal_materials.py"))["called"]
    clips = [{"name": f"Armature|{way} forward with a lamp|Base layer"} for way in ("Walk", "Run", "Creep")]
    names = ["a_figure_with_a_long_name" + name for name in unreal_models._names(clips)]
    for room in range(33, max(map(len, names)) + 1):
        assets = [MagicMock(**{"get_name.return_value": shortened(name, room)}) for name in names]
        assert len({asset.get_name() for asset in assets}) == 3 and called(assets[::-1], names) == assets, room
    with pytest.raises(RuntimeError, match="shorter path"):
        called(assets, ["a_figure_that_is_not_there_walks"])


# ------------------------------------------------------------------------------------------------------------ deliveries
class Editor:
    """What build_scene.py answers, without an editor: the assets that a plan asks for, each with the number of its run in it."""

    def __init__(self, project, monkeypatch):
        self.project, self.jobs, self.gives_up = project, [], False
        monkeypatch.setattr(engine_place, "editor_path", lambda kind, store=None: kind)
        monkeypatch.setattr(engine_place.run_in_unreal, "__kwdefaults__", {"run": self.run})

    def run(self, args, *, env=None, reads=()):
        assert any(file.name == "build.json" for file in reads)  # big files get more time
        assert "SequencerScripting" in next(arg for arg in args if arg.startswith("-EnablePlugins="))
        job, script = json.loads(Path(env["ASSETSTUDIO_JOB"]).read_text(encoding="utf-8")), Path(env["ASSETSTUDIO_UE_SCRIPT"])
        self.jobs.append(job)
        plan, name = json.loads((script.parent / "build.json").read_text(encoding="utf-8")), job["destination"].rpartition("/")[2]
        rows = [(name, "World"), (f"{name}_Set", "World"), (f"{name}_Sequence", "LevelSequence"), *((f"Models/{row['name']}/{row['name']}", "StaticMesh") for row in plan["models"])]
        made = [{"path": f"{job['destination']}/{path}.{path.rpartition('/')[2]}", "class": kind} for path, kind in rows]
        for row in made:
            file = engine_place.unreal_file(self.project, row["path"], row["class"])
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f"{row['path']} {len(self.jobs)}", encoding="utf-8")
        Path(env["ASSETSTUDIO_ANSWER"]).write_text(json.dumps({"error": "no room"} if self.gives_up else {"assets": made}), encoding="utf-8")


def test_a_second_delivery_makes_the_levels_anew_and_never_what_people_changed(store, tmp_path, monkeypatch):
    game = tmp_path / "game"
    game.mkdir()
    (game / "Game.uproject").write_text('{"EngineAssociation": "5.8"}', encoding="utf-8")
    engine_projects.approve(store, game)
    editor = Editor(game, monkeypatch)
    crate, lamp = store.import_bytes(box((1, 1, 1), grey=.5), "crate")["id"], store.import_bytes(box((.2, 1.8, .2), grey=.5), "lamp")["id"]
    made = scene([actor("a", crate, name="Crate"), actor("b", lamp, name="Lamp", x=2)])
    send = lambda made: engines.send(store, made, "unreal", str(game), title="Yard", ident="scene-1")
    everything = lambda: {file.relative_to(game): file.read_bytes() for file in game.rglob("*") if file.is_file()}
    first = send(made)
    names = {row["path"].rpartition(".")[2]: row["class"] for row in first["assets"]}
    name = Path(first["path"]).name
    assert names == {name: "World", f"{name}_Set": "World", f"{name}_Sequence": "LevelSequence", "crate": "StaticMesh", "lamp": "StaticMesh"} and editor.jobs[0]["before"] == []
    level = game / f"Content/AssetStudioAssets/{name}/{name}.umap"
    assert level.is_file() and not (game / "Plugins/AssetStudioVfx").exists()  # nothing here needs the plugin
    # The editor is told what it made before, and what is no longer of the scene goes.
    second = send({**copy.deepcopy(made), "actors": [{**made["actors"][0], "x": 1}]})
    assert second["updated"] and second["path"] == first["path"] and {*editor.jobs[1]["before"]} == {row["path"] for row in first["assets"]}
    assert level.read_text(encoding="utf-8").endswith(" 2") and not (level.parent / "Models/lamp/lamp.uasset").exists() and (level.parent / "Models/crate/crate.uasset").is_file()
    # When the editor cannot make it, the last version is there again.
    before, editor.gives_up = everything(), True
    with pytest.raises(Problem, match="no room"):
        send(made)
    assert everything() == before
    # A level that people changed stays as it is.
    editor.gives_up = False
    level.write_text("mine", encoding="utf-8")
    before, runs = everything(), len(editor.jobs)
    with pytest.raises(Problem) as refused:
        send(made)
    assert refused.value.code == "FILES_CHANGED" and [Path(file).name for file in refused.value.extra["files"]] == [level.name]
    assert everything() == before and len(editor.jobs) == runs


def test_fonts_that_people_complete_do_not_stop_an_update(store):
    talk = ui_vector.save_document(store, ui_documents.dialogue())["projectId"]
    made = scene([actor("a", store.import_bytes(box((1, 1, 1)), "crate")["id"])], items=[effect("glow")], ui=[{"id": "talk", "projectId": talk, "artboardId": "dialogue", "from": 0, "to": 10, "order": 0}])
    seen = {}
    monkey = lambda script, job: seen.update(job) or {"assets": [{"path": path, "class": "Font"} for path in ("/Game/X/Interfaces/Elsewhere/F.F", *fonts)]}
    gathered = engines.gathered(store, made, "unreal", ident="scene-1", title="A", names=engines.Names({}), left_out={})
    (part,), (row,) = gathered.documents.values(), gathered.about["documents"]
    fonts = [f"/Game/X/Interfaces/{row['node']}/{path}.{path.rpartition('/')[2]}" for path in unreal.interfaces.for_the_game(part)]
    rows = unreal.import_with(gathered)(monkey, "/Game/X", {"path": "X", "assets": []})
    assert [one["path"] for one in rows if one.get("filled")] == fonts and "filled" not in rows[0]


# --------------------------------------------------------------------------------------------------------------- Unreal
@pytest.mark.skipif(not UNREAL, reason="needs ASSET_STUDIO_UNREAL, the path of UnrealEditor-Cmd of Unreal Engine 5.8")
def test_unreal_shows_what_the_app_shows(yard, room, monkeypatch):
    """One scene is a project of its own, the other is sent into it, twice."""
    store, made, done = room
    game, descriptor = Path(yard[2]["path"]), Path(yard[2]["path"]) / "Scene.uproject"
    home = Path(yard[2]["manifestPath"]).parent
    try:
        engine_place.run_in_unreal(UNREAL, descriptor, home / "build_scene.py", {})
    except Problem as exc:  # the importer logs an error for every note in a model file, and the editor counts them
        assert (home / "built.json").is_file(), exc
    engine_projects.approve(store, game)
    monkeypatch.setattr(engine_place, "editor_path", lambda kind, store=None: UNREAL)
    engines.send(store, {**made, "actors": made["actors"][:1]}, "unreal", str(game), title=made["name"], ident="scene-room")
    sent = engines.send(store, made, "unreal", str(game), title=made["name"], ident="scene-room")
    assert sent["updated"]

    for (store, made, _), folder in ((yard, home), (room, Path(sent["path"]))):
        said = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
        cuts = [row["from"] for row in said["shots"][1:]]
        frames = sorted({0, *cuts, *(cut - 1 for cut in cuts), *(row["start"] for row in said["effects"]), said["frames"] - 1})
        (game / "probe.json").write_text(json.dumps({"fps": said["fps"], "frames": frames, "pictures": None}), encoding="utf-8")
        # A step that does not fit the frames of the scene: what is between two frames is looked at, too.
        ran = subprocess.run([UNREAL, str(descriptor), f"/Game/AssetStudioAssets/{folder.name}/{folder.name}", "-game", "-ForceEnablePython", "-nullrhi", "-UseFixedTimeStep", "-FPS=47",
                              f"-ExecCmds=py {PROBE.as_posix()}", "-unattended", "-nop4", "-nosplash", "-stdout"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        assert (game / "said.json").is_file(), ran.stdout[-4000:]
        found = json.loads((game / "said.json").read_text(encoding="utf-8"))
        (game / "said.json").unlink()
        assert "error" not in found and not any(found["problems"].values()), found.get("error") or found["problems"]
        kinds = {"StudioEffect": "effects", "CineCameraActor": "shots", "StudioShownScreen": "interfaces"}
        for kind, rows in kinds.items():
            assert {name for name, of in found["nodes"].items() if of == kind} == {row["node"] for row in said[rows]}, kind
        assert {row["node"] for row in said["actors"]} <= {*found["nodes"]}
        lamps = {"sun": "DirectionalLight", "point": "PointLight", "spot": "SpotLight", "area": "RectLight"}
        assert {name: kind for name, kind in found["nodes"].items() if kind in lamps.values()} == {row["node"]: lamps[row["type"]] for row in said["set"]["lights"]}
        check = {"written": unreal_models.bone_name, "focal": True, "lens": .01}
        for frame, state in [*found["dragged"].items(), *found["back"].items()]:
            check_state(store, made, said, int(frame), state, **check)
        # Playing, everything is where the time line is, and each sound is heard.
        assert len(found["played"]) > said["frames"] / said["fps"] * 40
        for frame, state in [row for row in found["played"] if row[0] < said["frames"] - 1][5::23]:
            check_state(store, made, said, frame, state, **check)
        ended = found["handled"].pop("ended")[1]
        check_bones(store, made, said, said["frames"], ended, written=unreal_models.bone_name)
        assert ended["camera"] == said["shots"][-1]["node"]
        assert found["handled"]["begun"][0] == pytest.approx(found["handled"]["paused"][0], abs=1.5) and found["handled"]["paused"][0] < found["handled"]["gone on"][0]
        for frame, state in found["handled"].values():
            check_state(store, made, said, frame, state, **check)
        takes = {row["id"]: row["node"] for row in said["takes"]}
        assert {name for _, state in found["played"] for name in state["sounds"]} == {takes[row["take"]] for row in said["sounds"] if not row["muted"]}
