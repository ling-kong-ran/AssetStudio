"""One model in a project of Unity wears the materials of its GLB: which files that are, what the FBX is told of them, and what an update
leaves alone. The last test needs Blender and ASSET_STUDIO_UNITY, the path of a Unity 6000.3 editor."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from blender_env import has_blender
from PIL import Image
from places import HELPERS
from test_scene_unity import numbers, objects
from test_unity_delivery import unity  # noqa: F401
from worn_model import NAMES, placed, placed_glb, with_ktx2, worn_glb

from core_daemon import engine_projects, materials_apart, publish
from core_daemon.game_bundle import bundle_engines
from core_daemon.scene_design.engines import unity_project
from core_daemon.store import Problem, Store
from core_daemon.unity import files as unity_files
from core_daemon.unity import model as unity_model
from core_daemon.unity.materials import OWN, STANDARD, URP_LIT, VERSIONED
from core_daemon.workflow.edits import read_glb, read_glb_bytes, write_glb_bytes

UNITY = os.environ.get("ASSET_STUDIO_UNITY")
PROBE = HELPERS / "unity_model_probe.cs"


def _all(folder: Path) -> dict[str, bytes]:
    return {file.relative_to(folder).as_posix(): file.read_bytes() for file in folder.rglob("*") if file.is_file()}


def _renamed(names: dict[int, str]) -> bytes:
    doc = read_glb_bytes(worn_glb())
    for index, name in names.items():
        doc.gltf["materials"][index]["name"] = name
    return write_glb_bytes(doc)


@pytest.fixture
def worn(unity):  # noqa: F811
    unity.v1 = unity.store.import_bytes(worn_glb(), "worn.glb")["id"]
    unity.v2 = unity.store.import_bytes(worn_glb(tint=(1, .5, .5), without=(4,)), "worn 2.glb", parent_id=unity.v1)["id"]
    unity.put = lambda ident, **more: publish.publish(unity.store, ident, "unity", unity.project, **more)
    unity.folder = lambda done: Path(done["path"]).parent / "Materials"
    return unity


def _look(worn) -> dict[str, tuple[Path, str]]:
    """{a material of the FBX: (the file it is shown with, what is in it)}, as the receiver was told."""
    return {row["name"]: (file := worn.project / row["material"], next(body for kind, body, _ in objects(file).values() if kind == "Material")) for row in worn.jobs[-1]["materials"]}


def _color(body: str) -> list[float]:
    return numbers(body, "- _Color")[:4]


def test_every_material_of_the_model_is_a_file_that_the_fbx_is_shown_with(worn):
    done = worn.put(worn.v1)
    look, by_guid = _look(worn), {found[1]: meta.with_suffix("") for meta in (worn.project / "Assets").rglob("*.meta") if (found := re.search(r"^guid: (\w{32})$", meta.read_text(encoding="utf-8"), re.M))}
    # Those of one name have each their own, and so have the one without a name and the part without a material.
    assert list(look) == ["Painted", "Glass", "Leaf", "Twin", "Twin.001", "Material_5", "_Velvet__ 1_2_", "Dyed", "Packed", "Material_9"] and len({file for file, _ in look.values()}) == 10
    assert _color(look["Twin"][1])[0] > .8 > .3 > _color(look["Twin.001"][1])[0]
    painted = look["Painted"][1]
    pictures = {key: by_guid[guid] for key, guid in re.findall(r"- (\w+):\n +m_Texture: \{fileID: 2800000, guid: (\w{32})", painted)}
    assert set(pictures) == {"_MainTex", "_MetallicGlossMap", "_BumpMap", "_OcclusionMap", "_EmissionMap"} and all(file.parent == worn.folder(done) for file in pictures.values())
    assert pictures["_MainTex"].read_bytes() in worn_glb()
    assert f"guid: {STANDARD.guid}" in painted and f"guid: {OWN.guid}" in look["Leaf"][1] and by_guid[OWN.guid].is_file()  # its shader has come along
    assert "_Cull: 0" in look["Leaf"][1] and "_Cutoff: 0.4" in look["Leaf"][1] and 'RenderType: "Transparent"' in look["Glass"][1]
    assert "_Metallic: 1" in look["Material_5"][1] and "_Glossiness: 0.8" in look["Material_5"][1]
    assert done["materialsFor"] == "built-in" and f"{NAMES[6]} (KHR_materials_sheen)" in done["notes"][0] and "keptAssets" not in done
    assert str(look["Painted"][0]) in done["files"]


def test_a_picture_that_is_there_as_ktx2_and_as_png_arrives_as_the_png(worn):
    done = worn.put(worn.store.import_bytes(with_ktx2(worn_glb()), "both.glb")["id"])
    assert (worn.folder(done) / "Painted_color.png").read_bytes() in worn_glb()


@pytest.mark.parametrize("kind", ["built-in", "urp"])
def test_every_picture_lies_as_the_model_says(worn, monkeypatch, kind):
    """The numbers in the files, read as the shaders of Unity do, against the text of KHR_texture_transform. The shaders of Unity itself
    lay every picture as the first one, on the first UV set."""
    monkeypatch.setattr(unity_model, "written_for", lambda _project: (kind, []))
    done = worn.put(worn.store.import_bytes(raw := placed_glb(worked_in=False), "placed.glb")["id"])
    model, look, points = read_glb_bytes(raw).gltf, _look(worn), np.random.default_rng(7).random((5, 4, 2))  # five points with four UV sets each
    said = {"_BaseMap": ("pbrMetallicRoughness", "baseColorTexture"), "_MetallicGlossMap": ("pbrMetallicRoughness", "metallicRoughnessTexture"), "_BumpMap": (None, "normalTexture"),
            "_OcclusionMap": (None, "occlusionTexture"), "_EmissionMap": (None, "emissiveTexture")}
    shaders, checked = set(), 0
    for about in model["materials"]:
        body = look[about["name"]][1]
        laid = {key: [float(one) for one in more] for key, *more in re.findall(r"- (\w+):\n.*\n +m_Scale: \{x: (.*?), y: (.*?)\}\n +m_Offset: \{x: (.*?), y: (.*?)\}", body)}
        shaders.add(shader := next(one.guid for one in (OWN, URP_LIT, STANDARD) if f"guid: {one.guid}" in body))
        for key, (group, name) in said.items():
            if (picture := (about.get(group, {}) if group else about).get(name)) is None:
                continue
            place = picture["extensions"]["KHR_texture_transform"]
            wanted = placed(points[:, picture["texCoord"]], **place) * [1, -1] + [0, 1]
            turn = numbers(body, f"- {key}_Turn") if shader == OWN.guid else [0, 0, 0]
            x, y, right, up = laid[key if shader == OWN.guid else "_MainTex" if shader == STANDARD.guid else "_BaseMap"]
            at = points[:, int(turn[2])] * [1, -1] + [0, 1]
            assert at * [x, y] + at[:, ::-1] * turn[:2] + [right, up] == pytest.approx(wanted, abs=1e-5), (about["name"], key)
            checked += 1
    assert checked == 13 and shaders == {OWN.guid, STANDARD.guid if kind == "built-in" else URP_LIT.guid} and not done["notes"]


def test_a_new_version_keeps_the_files_and_what_people_did_to_them(worn):
    folder = worn.folder(first := worn.put(worn.v1))
    before = _all(folder)
    mine = b"%YAML 1.1\nchanged by somebody"
    (folder / "Glass.mat").write_bytes(mine)
    done = worn.put(worn.v2, replaces=worn.v1)
    after = _all(folder)
    assert done["path"] == first["path"] and done["updated"]
    assert after["Glass.mat"] == mine and [name.rpartition("/")[2] for name in done["keptAssets"]] == ["Glass.mat"]
    changed = {name for name in before if after.get(name) != before[name]}
    assert changed == {"Painted.mat", "Glass.mat", unity_model.RECORD}, "the pictures and everything's identity stay"
    assert before.keys() <= after.keys()
    # Still theirs the next time, and what it was given up for stays named as such.
    assert worn.put(worn.v1, replaces=worn.v2)["keptAssets"] == done["keptAssets"] and (folder / "Glass.mat").read_bytes() == mine


def test_what_a_new_version_no_longer_has_stays_and_is_named(worn):
    small = read_glb_bytes(worn_glb())
    small.gltf["materials"][2]["pbrMetallicRoughness"].pop("baseColorTexture")
    small.gltf["materials"][1]["name"] = "Ice"
    v3 = worn.store.import_bytes(write_glb_bytes(small), "worn 3.glb", parent_id=worn.v1)["id"]
    folder = worn.folder(worn.put(worn.v1))
    done = worn.put(v3, replaces=worn.v1)
    assert {Path(name).name for name in done["retiredFiles"]} == {"Leaf_color.png", "Glass.mat"}
    assert all((folder / name).is_file() for name in ("Leaf_color.png", "Glass.mat", "Ice.mat"))


def test_a_failed_update_puts_materials_back_too(worn):
    worn.put(worn.v1)
    before = _all(worn.project / "Assets")
    worn.dies = True
    with pytest.raises(Problem, match="took too long"):
        worn.put(worn.v2, replaces=worn.v1)
    assert _all(worn.project / "Assets") == before
    worn.dies, worn.dresses = False, False
    with pytest.raises(Problem, match="旧的接收脚本"):
        worn.put(worn.v2, replaces=worn.v1)
    assert _all(worn.project / "Assets") == before


@pytest.mark.parametrize("was, now, shader", [(None, "built-in", STANDARD), ("built-in", "urp", URP_LIT)], ids=["sent-before-there-were-files", "another-pipeline"])
def test_the_next_delivery_of_the_same_version_brings_it_up_to_date(worn, monkeypatch, was, now, shader):
    monkeypatch.setattr(unity_model, "written_for", lambda _project: (was, []))
    first = worn.put(worn.v1)
    assert first["materialsFor"] == was and worn.folder(first).exists() == bool(was)
    Path(first["path"]).write_text("a light was added", encoding="utf-8")
    theirs = lambda: {name: content for name, content in _all(worn.folder(first).parent).items() if name.endswith((".prefab", ".prefab.meta", ".fbx.meta"))}
    kept = theirs()
    monkeypatch.setattr(unity_model, "written_for", lambda _project: (now, []))
    done = worn.put(worn.v1)
    assert done["path"] == first["path"] and not done["reused"] and done["materialsFor"] == now
    assert f"guid: {shader.guid}" in _look(worn)["Painted"][1]
    assert len(kept) == 3 and theirs() == kept
    assert worn.put(worn.v1)["reused"]


def test_a_model_sent_before_there_were_materials_is_sent_again_to_say_why_there_are_none(worn, monkeypatch):
    monkeypatch.setattr(unity_model, "written_for", lambda _project: (None, ["not for this pipeline"]))
    worn.put(worn.v1)
    with worn.store.write() as db:  # as the version before noted it
        ((key, receipt),) = publish._receipts(db, worn.store, worn.project, "unity").values()
        db.execute("UPDATE publications SET receipt = ? WHERE asset_id = ?", (json.dumps({name: value for name, value in receipt.items() if name not in ("materialsFor", "notes")}), key))
    told = worn.put(worn.v1)
    assert not told["reused"] and told["notes"] == ["not for this pipeline"] and worn.put(worn.v1)["reused"]


def test_the_model_for_the_fbx_asks_for_nothing_that_only_its_pictures_needed(tmp_path):
    """Blender refuses a file that needs an extension it does not know. Such a picture is refused later, by name; the shape is fine."""
    model = read_glb_bytes(worn_glb())
    model.gltf["textures"][0] = {"extensions": {"KHR_texture_basisu": {"source": 0}}}
    model.gltf["materials"][0]["extras"] = "a text, which glTF allows"
    model.gltf["extensionsUsed"] = model.gltf["extensionsRequired"] = ["KHR_texture_basisu", "KHR_mesh_quantization"]
    (tmp_path / "odd.glb").write_bytes(write_glb_bytes(model))
    doc = materials_apart.opened(tmp_path / "odd.glb")
    plain, marked = (read_glb(make(doc, tmp_path / "made.glb")).gltf for make in (materials_apart.plain, materials_apart.marked))
    assert plain["extensionsRequired"] == plain["extensionsUsed"] == ["KHR_mesh_quantization"] and marked["extensionsRequired"] == model.gltf["extensionsRequired"]
    assert [row["extras"] for row in marked["materials"]] == [{materials_apart.MARK: index} for index in range(len(marked["materials"]))]


def test_a_grey_picture_with_16_bits_keeps_its_shades():
    Image.fromarray(np.array([[0, 0x4000], [0x8000, 0xFFFF]], "u2")).save(deep := io.BytesIO(), "PNG")
    assert materials_apart.light(deep.getvalue(), "deep")[..., 1] == pytest.approx(np.array([[0, 63.75], [127.5, 255]]), abs=.01)


def test_names_that_unity_changes_still_find_their_material(worn):
    """The names on the right are those that the importer of Unity 6000.3 gave materials with the names on the left."""
    names = {0: ("Lamp / 🏮", "Lamp _ 🏮"), 1: ("a:b", "a_b"), 2: ("CON", "No Name"), 3: ("..", "__"), 4: (" x ", "x_"), 5: ("木\\漆.001", "木_漆.001"), 6: ("a_b", "a_b.001"), 7: (".a.", "_a_"), 8: ("x" * 90, "x" * 90)}
    folder = worn.folder(worn.put(worn.store.import_bytes(_renamed({index: name for index, (name, _) in names.items()}), "odd / 🛒.glb")["id"]))
    look = _look(worn)
    assert all(file.parent == folder and re.fullmatch(r"\w+", file.stem) for file, _ in look.values()) and look["__"][0].stem == "Material_3", "a name without a letter took the title"
    assert {name for _, name in names.values()} <= look.keys() and len({file for file, _ in look.values()}) == len(look)
    assert _color(look["a_b"][1])[3] == pytest.approx(.35) and _color(look["__"][1])[0] > _color(look["x_"][1])[0]


def test_an_fbx_of_the_delivery_step_wears_the_materials_that_step_said(worn, monkeypatch, tmp_path):
    fbx = worn.store.root / "deliverables" / "one_unity.fbx"
    fbx.parent.mkdir(parents=True)
    fbx.write_bytes(b"made by the delivery step")

    def sent(row: dict, tint: float) -> dict:
        ident = worn.store.import_bytes(worn_glb(tint=(1, 1, tint)), "worn.glb", operation={"kind": "deliver", "files": [{"engine": "unity", "format": "fbx", "path": str(fbx), **row}]})["id"]
        done = worn.put(ident)
        assert Path(done["path"]).with_suffix(".fbx").read_bytes() == b"made by the delivery step"
        return done

    done = sent({"materials": {"One_unity_Set0_Mat": "Glass", "One_unity_Set1_Mat": "Painted"}}, .9)
    look = _look(worn)
    assert _color(look["One_unity_Set0_Mat"][1])[3] == pytest.approx(.35) and "_BumpMap" in look["One_unity_Set1_Mat"][1] and len(look) == 2
    older = sent({}, .8)  # a record that does not say it, and a model that leaves the question open
    assert "materials" not in worn.jobs[-1] and "没有记下" in older["notes"][-1]


def test_an_fbx_in_a_package_has_its_materials_beside_it(tmp_path):
    """The settings of the FBX lead to files of the folder, those to the pictures and the shader in it: nothing has to be done by hand."""
    (tmp_path / "worn.glb").write_bytes(worn_glb())
    fbx = tmp_path / "model" / "unity" / "lod0.fbx"
    fbx.parent.mkdir(parents=True)
    fbx.write_bytes(b"shape")
    names = {"Body: one": 0, "Glass": 1, "Leaf": 2, "Twin": 3, "Twin.001": 4}
    made, notes = unity_model.package(materials_apart.opened(tmp_path / "worn.glb"), names, fbx, "one model", title="Worn")
    there = _all(fbx.parent)
    assert {file.relative_to(fbx.parent).as_posix() for file in made} | {fbx.name} == there.keys() and "unity/" in notes[-1]
    by_guid = {re.search(rb"^guid: (\w{32})$", content, re.M)[1].decode(): name.removesuffix(".meta") for name, content in there.items() if name.endswith(".meta")}
    shown = {json.loads(name): by_guid[guid] for name, guid in re.findall(r'name: (".*")\n +second: \{fileID: 2100000, guid: (\w{32}), type: 2\}', there["lod0.fbx.meta"].decode())}
    assert shown.keys() == names.keys() and len({*shown.values()}) == len(names)
    for name in shown.values():
        asked = set(re.findall(r"guid: (\w{32})", there[name].decode())) - {URP_LIT.guid, VERSIONED}
        assert asked <= by_guid.keys(), f"{name} needs something that is not in the package"
    assert OWN.guid in there[shown["Leaf"]].decode() and by_guid[OWN.guid] == "AssetStudioMaterials/Surface.shader"

    (game := tmp_path / "game").mkdir()
    for level in range(3):
        (game / f"lod{level}.glb").write_bytes(worn_glb())
    (game / "colliders.json").write_text("{}", encoding="utf-8")
    assert bundle_engines(game, tmp_path / "unity.zip", fbx=fbx, fbx_engine="unity", fbx_sha256=hashlib.sha256(b"shape").hexdigest(), fbx_beside=made)
    with zipfile.ZipFile(tmp_path / "unity.zip") as packed:
        assert {name.removeprefix("FBX/"): packed.read(name) for name in packed.namelist() if name.startswith("FBX/")} == there
        assert "copy the whole FBX folder" in packed.read("README.txt").decode()


needs_unity = pytest.mark.skipif(not UNITY or not has_blender(), reason="needs Blender and ASSET_STUDIO_UNITY, the path of a Unity 6000.3 editor")


@pytest.fixture
def game(tmp_path):
    """A project for the real editor. `game.look(done, ...)`: what its parts wear there, for each delivery."""
    game, store = tmp_path / "g", Store(tmp_path / "library")

    def begin(kind: str) -> None:
        about = {"ProjectSettings/ProjectVersion.txt": f"m_EditorVersion: {Path(UNITY).parents[1].name}\n",
                 "ProjectSettings/ProjectSettings.asset": unity_files.alone("PlayerSettings", 1, {"serializedVersion": 28, "m_ActiveColorSpace": 1}).decode(),
                 "Packages/manifest.json": json.dumps({"dependencies": unity_project.PACKAGES if kind == "urp" else {f"com.unity.modules.{name}": "1.0.0" for name in ("animation", "physics", "imgui", "jsonserialize")}})}
        if kind == "urp":  # as the project that the app makes for a scene
            scene = SimpleNamespace(ident="look", title="Look", store=store, about={"width": 64, "height": 64, "set": {"bounds": [[-3, -3, -3], [3, 3, 3]]}})
            about |= {name: content for name, content in unity_project.files(scene).items() if name.startswith(("ProjectSettings/Graphics", unity_project.SETTINGS))}
        for name, text in about.items():
            (game / name).parent.mkdir(parents=True, exist_ok=True)
            (game / name).write_text(text, encoding="utf-8")
        engine_projects.approve(store, game)

    def look(*sent: dict, picture: str = "") -> list[dict[str, list[dict]]]:
        (game / "Assets/Editor/ModelProbe.cs").write_bytes(PROBE.read_bytes())
        prefabs = [Path(done["path"]).relative_to(game).as_posix() for done in sent]
        (game / "probe.json").write_text(json.dumps({"prefabs": prefabs, "picture": picture, "touch": True}), encoding="utf-8")
        subprocess.run([UNITY, "-batchmode", "-projectPath", str(game), "-executeMethod", "ModelProbe.Run", "-logFile", str(tmp_path / "log.txt")], timeout=1500)
        said = json.loads((game / "said.json").read_text(encoding="utf-8"))
        assert not said["wrong"] and not said["flat"] and said["space"] == "Linear"
        return [said["models"][prefab] for prefab in prefabs]

    return SimpleNamespace(folder=game, store=store, begin=begin, look=look)


@needs_unity
@pytest.mark.parametrize("kind", ["built-in", "urp"])
def test_unity_draws_every_picture_where_the_model_says(game, tmp_path, kind):
    """A model whose materials lay their pictures looks the same as one whose mesh has the places worked in, also where it is bent, seen
    from behind and in its shadow. The second needs our shader for nothing but the one pane with several pictures."""
    game.begin(kind)
    sent = [publish.publish(game.store, game.store.import_bytes(placed_glb(worked_in=worked_in), "placed.glb")["id"], "unity", game.folder) for worked_in in (False, True)]
    assert all(done["materialsFor"] == kind for done in sent)
    laid, plain = game.look(*sent, picture=tmp_path.as_posix())
    assert sum(rows[0]["shader"] == "AssetStudio/Surface" for rows in laid.values()) > 5 > 3 > sum(rows[0]["shader"] == "AssetStudio/Surface" for rows in plain.values())
    first, second = (np.asarray(Image.open(tmp_path / f"{Path(done['path']).parent.name}.png")).astype(float) for done in sent)
    apart = np.abs(first - second).max(axis=2)
    assert second.std() > 30 and apart.mean() < .5 and (apart > 24).mean() < .002


@needs_unity
def test_unity_shows_the_model_in_them(game):
    """Sent, looked at, changed by somebody, and updated, in a project of the built-in pipeline."""
    game.begin("built-in")
    store = game.store

    v1 = store.import_bytes(worn_glb(), "worn.glb")["id"]
    v2 = store.import_bytes(worn_glb(tint=(1, .5, .5)), "worn 2.glb", parent_id=v1)["id"]
    done = publish.publish(store, v1, "unity", game.folder)
    (parts,), folder = game.look(done), Path(done["path"]).parent.relative_to(game.folder).as_posix() + "/Materials/"
    worn = {name: rows[0] for name, rows in parts.items()}
    assert len(parts) == 9 and all(one["file"].startswith(folder) for rows in parts.values() for one in rows)
    assert set(worn["Painted Ball"]["pictures"]) == {"_MainTex", "_MetallicGlossMap", "_BumpMap", "_OcclusionMap", "_EmissionMap"}
    assert worn["Leaf Pane"]["values"]["_Cull"] == 0 and worn["Glass Ball"]["queue"] == 3000 and worn["Dyed Ball"]["shader"] == "AssetStudio/Surface"
    assert worn["Nameless"]["values"]["_Metallic"] == 1 and worn["Nameless"]["values"]["_Glossiness"] == pytest.approx(.8)
    (red, blue), bare = parts["Twins"], worn["Bare Ball"]
    assert red["values"]["_Color"][0] > .8 > .3 > red["values"]["_Color"][2] and blue["values"]["_Color"][2] > .8 and bare["values"]["_Metallic"] == 1

    glass = game.folder / folder / "Glass.mat"
    glass.write_text(re.sub(r"(- _Glossiness): .*", r"\1: 0.25", glass.read_text(encoding="utf-8")), encoding="utf-8")
    again = publish.publish(store, v2, "unity", game.folder, replaces=v1)
    assert again["path"] == done["path"] and [Path(name).name for name in again["keptAssets"]] == ["Glass.mat"], "looking at a material is no change, this is one"
    now = {name: rows[0] for name, rows in game.look(again)[0].items()}
    assert now["Painted Ball"]["file"] == worn["Painted Ball"]["file"] and now["Painted Ball"]["values"]["_Color"][1] < .8 < worn["Painted Ball"]["values"]["_Color"][1]
    assert now["Glass Ball"]["values"]["_Glossiness"] == .25
