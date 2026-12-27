"""One model in a project of Unreal wears the materials of its GLB: the file that its importer reads, and what an update leaves alone.
The last test needs Blender and ASSET_STUDIO_UNREAL, the path of UnrealEditor-Cmd of Unreal 5.8."""
from __future__ import annotations

import io
import json
import math
import os

import numpy as np
import pytest
from blender_env import has_blender
from PIL import Image
from places import HELPERS
from worn_model import COLORS, placed, placed_glb, with_ktx2, worn_glb

from core_daemon import engine_place, engine_projects, materials_apart, publish, unreal_materials
from core_daemon.store import Store
from core_daemon.workflow import shape
from core_daemon.workflow.edits import _read_image_bytes, read_glb, read_glb_bytes, write_glb_bytes

UNREAL = os.environ.get("ASSET_STUDIO_UNREAL")
NUMBERED = "Hero_skin01"  # its importers read a number into this end, and take it off


def test_the_file_with_the_materials_has_all_of_them_and_nothing_else(tmp_path):
    model = read_glb_bytes(worn_glb())
    rows = model.gltf["materials"]
    rows[2]["name"] = "None"  # what Unreal calls that which has no name
    rows[3]["name"], rows[6]["name"] = "Glass Ball", "a/b.c"  # what a mesh is called, too, and what the slots of an FBX cannot say
    rows[4]["name"] = NUMBERED
    (tmp_path / "model.glb").write_bytes(write_glb_bytes(model))
    doc = materials_apart.opened(tmp_path / "model.glb")
    names = {name: index for index, name in enumerate(unreal_materials.slots(doc))}
    assert list(names) == ["Painted", "Glass", "None_", "Glass Ball", NUMBERED, "Material_5", "a_b_c", "Dyed", "Packed", "Material_9"]
    model.gltf["skins"] = [{"joints": [0]}]
    (tmp_path / "bones.glb").write_bytes(write_glb_bytes(model))
    assert unreal_materials.slots(materials_apart.opened(tmp_path / "bones.glb"))[3:5] == ["Glass_Ball", f"{NUMBERED}_"], "as Unreal calls the slots of a mesh with bones"

    said = unreal_materials.write(doc, dict(reversed(names.items())), tmp_path / "materials.glb", title="Worn", bones=False)
    made = read_glb(tmp_path / "materials.glb")
    assert [row["slot"] for row in said] == list(names) and [row["asset"] for row in said] == [row["name"] for row in made.gltf["materials"]]
    assert said[4]["asset"] == f"{NUMBERED}_"
    assert {row["slot"] for row in said if row["more"]} == {"Glass", "Dyed"}, "seen through, and with colours of its points"
    assert not {"nodes", "meshes", "accessors", "scenes"} & made.gltf.keys()
    for before, after in zip(doc.gltf["materials"], made.gltf["materials"]):
        ours, theirs = dict(materials_apart.shown(before)), dict(materials_apart.shown(after))
        assert ours.keys() == theirs.keys() and before.get("alphaMode") == after.get("alphaMode") and before.get("extensions") == after.get("extensions")
        for role, one in ours.items():
            shown = [Image.open(io.BytesIO(bytes(_read_image_bytes(file, materials_apart.image_of(file.gltf["textures"][use["index"]]))))) for file, use in ((doc, one), (made, theirs[role]))]
            assert np.array_equal(*map(np.asarray, shown)), (before["name"], role)
    pictures = [image["name"] for image in made.gltf["images"]]
    assert pictures[0] == "Painted_baseColor" and len({*pictures, *(row["asset"] for row in said)}) == len(pictures) + len(said)
    assert "Packed_baseColor" not in pictures, "the picture that two of them show is there once"
    taken = unreal_materials.pictures(tmp_path / "materials.glb", ["Painted_baseColor"], tmp_path)
    assert taken["Painted_baseColor"].read_bytes() in worn_glb()


def test_a_picture_that_is_there_as_ktx2_and_as_png_arrives_as_the_png(tmp_path):
    (tmp_path / "both.glb").write_bytes(with_ktx2(worn_glb()))
    doc = materials_apart.opened(tmp_path / "both.glb")
    unreal_materials.write(doc, {name: index for index, name in enumerate(unreal_materials.slots(doc))}, tmp_path / "materials.glb", title="Worn", bones=False)
    alone, scene = read_glb(tmp_path / "materials.glb"), unreal_materials.readable(doc, "Worn")
    for made in (alone, scene):
        use = made.gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]
        picture = bytes(_read_image_bytes(made, made.gltf["textures"][use["index"]]["source"]))
        assert picture.startswith(b"\x89PNG") and picture in worn_glb()
        assert "KHR_texture_basisu" not in made.gltf.get("extensionsUsed", [])


def test_every_picture_lies_where_it_did_said_so_that_unreal_reads_it_right(tmp_path):
    """Bumps straight on the first UV set, the only one along which it knows the surface, and no turn below zero."""
    (tmp_path / "model.glb").write_bytes(placed_glb(worked_in=False))
    before = materials_apart.opened(tmp_path / "model.glb")
    before.gltf["materials"][5]["normalTexture"] = {"index": 2, "extensions": {"KHR_texture_transform": {"texCoord": 1}}}  # another way to say it
    before.gltf["materials"][4]["normalTexture"] = {"index": 2, "extensions": {"KHR_texture_transform": {"scale": [1, -2]}}}  # all sets are taken
    before.gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"]["rotation"] = -2.1
    after = unreal_materials.laid_out(before)

    def corners(doc) -> list[dict]:
        """For each surface, by role: the number of the UV set, and where on the picture its corners are."""
        rows = []
        for part in materials_apart.surfaces(doc.gltf):
            says = {role: materials_apart.lies(use) for role, use in materials_apart.shown(doc.gltf["materials"][part["material"]])}
            rows.append({role: (at, placed(shape._read_accessor(doc, part["attributes"][f"TEXCOORD_{at}"]), scale=scale, offset=offset, rotation=turn)) for role, (at, scale, offset, turn) in says.items()})
        return rows

    was, now = corners(before), corners(after)
    assert [row.keys() for row in now] == [row.keys() for row in was]
    for index, (one, other) in enumerate(zip(was, now)):
        assert all(np.allclose(one[role][1], other[role][1], atol=1e-6) for role in one), index
    assert {row["normalTexture"][0] for row in was if "normalTexture" in row} == {0, 1} and {row["normalTexture"][0] for row in now if "normalTexture" in row} == {0}
    assert [index for index, (one, other) in enumerate(zip(was, now)) if [at for at, _ in one.values()] != [at for at, _ in other.values()]] == [2, 4, 5, 6], "where the bumps were on the first set, nothing moved"
    assert now[6]["occlusionTexture"][0] == 0, "it lies as the bumps do"
    turns = [materials_apart.lies(use)[3] for row in after.gltf["materials"] for _, use in materials_apart.shown(row)]
    assert min(turns) == 0 and max(turns) == pytest.approx(2 * math.pi - 2.1)
    lies = {index: materials_apart.lies(row["normalTexture"]) for index, row in enumerate(after.gltf["materials"]) if "normalTexture" in row}
    assert lies.keys() == {1, 2, 4, 5, 6, 8} and all(turn == 0 and min(scale) > 0 for _, scale, _, turn in lies.values()) and lies[1][1] == (2, 3)


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_a_material_of_surfaces_with_and_without_coloured_points_is_one_slot(tmp_path):
    """The importer of Blender makes two of it, and Unreal would call the second one something that nobody has a material for."""
    model = read_glb_bytes(worn_glb())
    model.gltf["meshes"][0]["primitives"][0]["material"] = 7
    (tmp_path / "model.glb").write_bytes(write_glb_bytes(model))
    doc = materials_apart.opened(tmp_path / "model.glb")
    names = unreal_materials.slots(doc)
    shape = materials_apart.plain(doc, tmp_path / "plain.glb", names)
    made = publish.blender_worker(shape, tmp_path / "model.fbx", tmp_path / "fbx.json", "a" * 64, store=Store(tmp_path / "library"), verify_fbx=True, materials_apart=True)
    assert made["materialNames"] == {name: index for index, name in enumerate(names) if index}, "the first of them is on no surface now"


@pytest.mark.skipif(not UNREAL or not has_blender(), reason="needs Blender and ASSET_STUDIO_UNREAL, the path of UnrealEditor-Cmd of Unreal Engine 5.8")
def test_unreal_shows_the_model_in_them(tmp_path, monkeypatch):
    """Sent, looked at, changed by somebody, and updated; and a model with a skeleton."""
    game, store, folder = tmp_path / "g", Store(tmp_path / "library"), {}
    (game / "Config").mkdir(parents=True)
    (game / "Game.uproject").write_text('{"FileVersion": 3, "EngineAssociation": "5.8"}', encoding="utf-8")
    monkeypatch.setattr(publish, "editor_path", lambda kind, store=None, find=publish.editor_path: UNREAL if kind == "unreal" else find(kind, store))
    engine_projects.approve(store, game)

    def put(data: bytes, name: str, **more) -> dict:
        ident = store.import_bytes(data, name, parent_id=more.get("replaces"))["id"]
        done = publish.publish(store, ident, "unreal", game, **more)
        folder["at"] = next(row["path"] for row in done["assets"] if row["class"] in ("StaticMesh", "SkeletalMesh")).rpartition("/")[0]
        return done

    def model(**more) -> bytes:
        doc = read_glb_bytes(worn_glb(**more))
        doc.gltf["materials"][4]["name"] = NUMBERED
        doc.gltf["materials"][2]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] = {"KHR_texture_transform": {"rotation": -.7}}
        return write_glb_bytes(doc)

    def seen(**change) -> dict[str, dict]:
        (game / "probe.json").write_text(json.dumps({"folder": folder["at"], "change": change}), encoding="utf-8")
        engine_place.run_in_unreal(UNREAL, game / "Game.uproject", HELPERS / "unreal_model_probe.py", {"PROBE": str(game)})
        return json.loads((game / "said.json").read_text(encoding="utf-8"))

    (tmp_path / "worn.glb").write_bytes(model())
    first = put(model(), "worn.glb")
    parts = seen(Glass={"RoughnessFactor": .7}, Packed={"RoughnessFactor": .8}, Painted_baseColor={"lod_bias": 1})
    worn = {slot: said for slots in parts.values() for slot, said in slots.items()}
    assert len(parts) == 9 and worn.keys() == {*unreal_materials.slots(materials_apart.opened(tmp_path / "worn.glb"))} and all(said["material"].startswith(folder["at"]) for said in worn.values())
    painted = worn["Painted"]["textures"]
    assert {name for name, *_ in painted.values()} >= {f"Painted_{role}" for role in ("baseColor", "metallicRoughness", "normal", "occlusion", "emissive")}
    assert {name: srgb for name, _, srgb, _ in painted.values()}["Painted_baseColor"] is True and {name: srgb for name, _, srgb, _ in painted.values()}["Painted_metallicRoughness"] is False
    assert worn["Glass"]["blend"] == "BLEND_TRANSLUCENT" and worn["Glass"]["values"]["BaseColorFactor"] == pytest.approx([.2, .6, 1, .35], abs=1e-5)
    assert worn["Leaf"]["values"]["BaseColorTexture_Rotation"] == pytest.approx(1 - .7 / math.tau), "its materials count whole turns, and for less than none its importer turns the other way"
    assert worn["Leaf"]["blend"] == "BLEND_MASKED" and worn["Leaf"]["two_sided"] and worn["Material_5"]["values"]["MetallicFactor"] == 1
    assert "KHR" not in "".join(first["notes"]) and first["materialsFor"] == "unreal"

    old = first["assetId"]
    again = put(model(paint=np.concatenate([COLORS, COLORS[::-1]], 1)), "worn 2.glb", replaces=old)
    now = {slot: said for slots in seen().values() for slot, said in slots.items()}
    assert again["updated"] and again["keptAssets"] == ["Glass", "Packed"], "what somebody did to a material stays, and is named"
    for name, rough in (("Glass", .7), ("Packed", .8)):
        assert now[name]["values"] == {**worn[name]["values"], "RoughnessFactor": pytest.approx(rough)}, "and nothing else of it is another"
        assert [{role: row[0] for role, row in said[name]["textures"].items()} for said in (now, worn)] == [{role: row[0] for role, row in worn[name]["textures"].items()}] * 2
        assert {**now[name], "values": 0, "textures": 0} == {**worn[name], "values": 0, "textures": 0}
    (name, width, srgb, bias), = (row for row in now["Painted"]["textures"].values() if row[0] == "Painted_baseColor")
    assert (width, srgb, bias) == (128 // 2, True, 1), "the new picture is twice as wide, and the setting somebody gave the old one halves it"

    hung, names = put(model(bone=True), "hung.glb")["assetId"], {"Painted": "Paint", "Spare": "Packed"}
    for tint, painted, count in (((1, 1, 1), "Painted", 10), ((1, .5, .5), "Paint", 11)):
        if tint != (1, 1, 1):
            assert "Packed" in put(model(bone=True, tint=tint, without=(7,)), "hung 2.glb", replaces=hung)["retiredFiles"]
        (slots,) = seen(**({"model": names} if painted == "Painted" else {})).values()
        assert len(slots) == count and all(said["for_bones"] and said["material"].startswith(folder["at"]) for said in slots.values()), "a slot that somebody named or added stays"
        assert slots[painted]["textures"].keys() == worn["Painted"]["textures"].keys() and slots["Glass"]["blend"] == "BLEND_TRANSLUCENT"
        assert slots[painted]["values"]["BaseColorFactor"] == pytest.approx([*tint, 1], abs=1e-5)
