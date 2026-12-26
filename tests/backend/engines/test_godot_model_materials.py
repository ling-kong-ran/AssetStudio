"""One model in a project of Godot: every picture of its materials lies where the model says, also where the importer of Godot has no place
for that. The last test needs ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor, and a screen: it looks at the models there."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
from places import HELPERS
from test_engine_updates import FakeGodot, _files
from worn_model import pane, placed, placed_glb, worn_glb

from core_daemon import engine_projects, game_bundle, godot_materials, materials_apart, publish
from core_daemon.store import Store
from core_daemon.workflow.edits import read_glb, read_glb_bytes, write_glb_bytes

GODOT = os.environ.get("ASSET_STUDIO_GODOT")
OURS = '="res://AssetStudioAssets/{}/surfaces.gd"'


def plain_glb() -> bytes:
    """A model that Godot shows rightly by itself."""
    model = read_glb_bytes(worn_glb())
    del model.gltf["materials"][8]["occlusionTexture"]["strength"]
    return write_glb_bytes(model)


def test_the_glb_says_where_each_picture_lies_that_godot_would_lay_elsewhere():
    model = read_glb_bytes(placed_glb(worked_in=False))
    for row in model.gltf["materials"]:
        row["name"] = "Same"  # surfaces.gd finds them by their names
    model.gltf["textures"][0]["sampler"], model.gltf["samplers"] = 0, [{"wrapS": 33648}]
    made = godot_materials.laid_out(model).gltf
    names = [row["name"] for row in made["materials"]]
    assert len({*names}) == len(names) and names[-1] == "Same", "the wall needs no other name"
    corners = pane()["uvs"]
    for before, after in zip(model.gltf["materials"], made["materials"]):
        says = after.get("extras", {}).get(godot_materials.SAID, {})
        assert says.keys() == godot_materials.pictures(before).keys()  # but for the wall, all of them have one that Godot would lay wrongly
        for role, use in godot_materials.pictures(before).items():
            uv_set, scale, offset, rotation = materials_apart.lies(use)
            *way, at, goes_on = says[role]
            assert goes_on == (role != "color")
            assert np.c_[corners, np.ones(len(corners))] @ np.reshape(way, (2, 3)).T == pytest.approx(placed(corners, scale=scale, offset=offset, rotation=rotation)) and at == uv_set
            # Where Godot reads another set for the color, it changes the sets of the mesh round.
            assert materials_apart.lies(godot_materials.pictures(after)[role]) == (0, scale, offset, rotation)
    webp, avif = ({"extensions": {f"EXT_texture_{kind}": {"source": 4}}} for kind in ("webp", "avif"))
    for glow, counts in ((webp, 0), ({**avif, "source": 4}, 0), (avif, 1)):
        model.gltf["textures"][4] = glow
        told, = materials_apart.differences(model.gltf, "Panes", "Godot", godot_materials.KNOWN, godot_materials.not_shown(model.gltf))
        assert told.count("EXT_texture") == counts, "it reads WebP, and what stands in for AVIF"
        assert told.count("wrapS, wrapT") == sum("baseColorTexture" in row["pbrMetallicRoughness"] for row in model.gltf["materials"]), "it does not mirror a picture"

    assert godot_materials.apart(read_glb_bytes(worn_glb()).gltf).keys() == {8}, "only the shade that is half as strong"
    assert godot_materials.laid_out(read_glb_bytes(plain_glb())) is None


@pytest.fixture()
def godot(tmp_path, monkeypatch):
    game = FakeGodot(tmp_path, monkeypatch)
    (game.project / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    game.plain, game.laid = game.add("panes.glb", plain_glb()), None
    game.laid = game.add("panes 2.glb", placed_glb(worked_in=False), game.plain)
    return game


def test_the_import_settings_name_the_script_that_puts_pictures_right(godot):
    for godot.fails_at in (1, 2, 3):  # what an attempt leaves is not in the way of the next
        godot.refused(502, godot.laid)
    godot.fails_at = 0
    scene = Path(godot.put(godot.laid)["path"])
    settings, files = scene.with_name("model.glb.import"), {file.name: file.read_bytes() for file in godot_materials.files()}
    assert OURS.format(scene.parent.name) in settings.read_text(encoding="utf-8") and files.items() <= _files(scene.parent).items()
    assert godot.put(godot.laid)["reused"]
    scene.with_name("surfaces.gd").unlink()
    assert godot.put(godot.laid)["updated"] and scene.with_name("surfaces.gd").is_file()


@pytest.mark.parametrize("theirs", ["", "res://mine.gd"])
def test_a_new_version_gets_the_script_where_the_project_has_no_other(godot, theirs):
    scene = Path(godot.put(godot.plain)["path"])
    settings = scene.with_name("model.glb.import")
    assert not scene.with_name("surfaces.gd").exists() and 'path=""' in settings.read_text(encoding="utf-8")
    settings.write_text(settings.read_text(encoding="utf-8").replace('path=""', f'path="{theirs}"') + "theirs=1\n", encoding="utf-8")
    before, godot.fails_at = _files(scene.parent), 3
    godot.refused(502, godot.laid, replaces=godot.plain)
    assert _files(scene.parent) == before
    godot.fails_at = 0

    done = godot.put(godot.laid, replaces=godot.plain)
    text = settings.read_text(encoding="utf-8")
    assert "theirs=1" in text and (theirs or OURS.format(scene.parent.name)) in text
    assert [theirs in note for note in done["notes"]] == ([True] if theirs else [])
    assert _says(scene) != bool(theirs), "the importer lays more of the original rightly by itself"


def test_a_project_with_an_import_script_for_all_models_gets_the_original(godot):
    godot.names = "res://mine.gd"
    done = godot.put(godot.laid)
    assert ["res://mine.gd" in note for note in done["notes"]] == [True] and not _says(Path(done["path"]))


def _says(scene: Path) -> bool:
    """Whether the model beside the scene is the one that needs the script."""
    return any(godot_materials.SAID in row.get("extras", {}) for row in read_glb(scene.with_name("model.glb")).gltf["materials"])


def test_a_model_sent_before_there_was_the_script_gets_it_from_the_same_version(godot, monkeypatch):
    with monkeypatch.context() as before:
        before.setattr(godot_materials, "laid_out", lambda *_: None)
        folder = Path(godot.put(godot.laid)["path"]).parent
        godot.put(godot.plain)
    with godot.store.write() as db:
        for key, receipt in publish._receipts(db, godot.store, godot.project, "godot").values():
            db.execute("UPDATE publications SET receipt = ? WHERE asset_id = ?", (json.dumps({name: value for name, value in receipt.items() if name not in ("materialsFor", "notes")}), key))
    assert godot.put(godot.plain)["reused"], "Godot shows this one rightly without it"
    assert godot.put(godot.laid)["updated"] and (folder / "surfaces.gd").is_file()
    (folder / "surfaces.gd").write_text("mine", encoding="utf-8")
    again = godot.add("panes 3.glb", placed_glb(worked_in=True), godot.laid)
    assert godot.put(again, replaces=godot.laid)["keptAssets"] == ["surfaces.gd"] and (folder / "surfaces.gd").read_text(encoding="utf-8") == "mine"


def panes(*, worked_in: bool) -> bytes:
    """Panes before a wall that has no material, so the last of the materials is one that says places. The last pane shows its back, of which
    Godot draws no shadow, whatever the material: it changes places with the first one, where none falls on it, and stands so near to the wall
    that nobody would see its own."""
    model = read_glb_bytes(placed_glb(worked_in=worked_in))
    first, last = (model.gltf["nodes"][index] for index in (0, 8))
    first["translation"], last["translation"] = last["translation"], [*first["translation"][:2], -.49]
    del model.gltf["meshes"][-1]["primitives"][0]["material"], model.gltf["materials"][-1]
    return write_glb_bytes(model)


def packed(model: bytes, folder: Path) -> ZipFile:
    """The game package of a model for Godot, whose levels are all the same."""
    folder.mkdir()
    levels = [folder / f"lod{level}.glb" for level in range(3)]
    for file in levels:
        file.write_bytes(model)
    (folder / "colliders.json").write_text(json.dumps(game_bundle.bind_render_nodes(levels, {"colliders": []})), encoding="utf-8")
    game_bundle.bundle_project(folder, folder.with_suffix(".zip"))
    return ZipFile(folder.with_suffix(".zip"))


def test_a_game_package_has_what_lays_the_pictures(tmp_path):
    with packed(plain_glb(), tmp_path / "plain") as package:
        assert not {*godot_materials.FILES} & {*package.namelist()} and package.read("lod2.glb") == plain_glb()
    model = read_glb_bytes(placed_glb(worked_in=False))
    model.gltf["materials"][6]["extras"] = {"studioTile": {}}  # asset.gd has a shader for these
    with packed(write_glb_bytes(model), tmp_path / "panes") as package:
        assert {*godot_materials.MAKES} <= {*package.namelist()} and all(name in package.read("README.txt").decode() for name in godot_materials.MAKES)
        for level in range(3):
            rows = read_glb_bytes(package.read(f"lod{level}.glb")).gltf["materials"]
            assert [index for index, row in enumerate(rows) if godot_materials.SAID in row.get("extras", {})] == [0, 1, 2, 3, 4, 5, 7, 8]
            assert rows[6] == model.gltf["materials"][6]


@pytest.mark.skipif(not GODOT, reason="needs ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor, and a screen")
def test_godot_draws_every_picture_where_the_model_says(tmp_path, monkeypatch):
    """The same panes with places of their own for the pictures, delivered and as a game package, and with those worked into the UV sets."""
    store, game = Store(tmp_path / "library"), tmp_path / "game"
    game.mkdir()
    (game / "project.godot").write_text('config_version=5\n[rendering]\nrenderer/rendering_method="gl_compatibility"\n', encoding="utf-8")
    monkeypatch.setattr(publish, "editor_path", lambda kind, store=None: GODOT)
    engine_projects.approve(store, game)

    def put(data: bytes, name: str, **more) -> dict:
        return publish.publish(store, store.import_bytes(data, name, parent_id=more.get("replaces"))["id"], "godot", game, **more)

    before = put(plain_glb(), "worn.glb")
    after = put(panes(worked_in=False), "panes.glb", replaces=before["assetId"])
    assert after["updated"] and after["notes"] == [] and "materialsFor" in before
    scenes = ["res://" + Path(done["path"]).relative_to(game).as_posix() for done in (after, put(panes(worked_in=True), "worked in.glb"))]
    for name, worked_in in (("package", False), ("package 2", True)):
        with packed(panes(worked_in=worked_in), tmp_path / name) as package:
            package.extractall(game / name, [file for file in package.namelist() if file not in ("project.godot", "main.gd", "main.tscn")])
        scenes.append(f"res://{name}/asset.tscn")
    ran = subprocess.run([GODOT, "--audio-driver", "Dummy", "--path", str(game), *(["--rendering-driver", "opengl3_angle"] if sys.platform == "win32" else []),
                          "--script", str(HELPERS / "godot_model_probe.gd"), "--", str(tmp_path), *scenes], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert "ERROR" not in ran.stderr, ran.stderr[-3000:]
    delivered, wanted, package, wanted_package = (np.asarray(Image.open(tmp_path / f"{index}.png").convert("RGB")).astype(int) for index in range(4))
    for name, shown, wanted in (("delivered", delivered, wanted), ("package", package, wanted_package)):
        assert wanted.std() > 30
        different = np.abs(shown - wanted)
        assert different.mean() < .5 and (different > 24).mean() < .002, name
