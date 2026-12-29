"""A user-picked surface stays bound to exactly the selected content, node and primitive."""
from __future__ import annotations

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import struct

import pytest
from PIL import Image

from core_daemon import blender, component_assembly, glb_file, material_binding as binding, material_snapshot, solid_surfaces
from core_daemon.input_checks import InputError
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow.edits import _read_image_bytes, read_glb, write_glb
from core_daemon.workflow.model3d import master_source, material_source, module_lods
from glb_fixture import sample_glb


def _picture(fmt="PNG", color=(40, 80, 180)):
    stream = BytesIO()
    Image.new("RGB", (4, 4), color).save(stream, format=fmt)
    return stream.getvalue()


def _source(tmp_path):
    """Two identically named copies, two materials with identical values, plus an unassigned primitive."""
    gltf, data, _ = glb_file.read(sample_glb())
    doc = glb_file.Document(gltf, data, True, [(b"TST0", b"same")])
    positions = gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    raw = struct.pack("<6f", 0, 0, 0, 1, 1, 0)
    gltf["bufferViews"].append({"buffer": 0, "byteLength": len(raw), "byteOffset": doc.append(raw)})
    gltf["accessors"].append({"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"})
    attrs = {"POSITION": positions, "TEXCOORD_0": 3, "TEXCOORD_1": 3}
    gltf["meshes"][0].update(extras={"external": 1}, primitives=[
        {"material": 0, "attributes": attrs}, {"material": 1, "attributes": attrs}, {"attributes": attrs},
    ])
    gltf["meshes"].append({"primitives": [{"material": 0, "attributes": attrs}]})
    gltf["nodes"] += [{"mesh": 0, "name": "Signal"}, {"mesh": 1}, {}]
    gltf["scenes"][0]["nodes"].extend([1, 2, 3])
    gltf["nodes"][0]["skin"] = 0
    gltf["skins"] = [{"joints": [3]}]
    raw = _picture()
    gltf["bufferViews"].append({"buffer": 0, "byteLength": len(raw), "byteOffset": doc.append(raw)})
    gltf.update(images=[{"bufferView": 4, "mimeType": "image/png"}], samplers=[{"wrapS": 33071}],
                textures=[{"source": 0, "sampler": 0, "extras": {"creator": 42}}],
                extensionsUsed=["KHR_texture_transform", "KHR_materials_clearcoat"])
    mat = gltf["materials"][0]
    mat["pbrMetallicRoughness"].update(
        baseColorTexture={"index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1, "rotation": .2}}},
        metallicRoughnessTexture={"index": 0},
    )
    mat.update(normalTexture={"index": 0, "scale": .7}, occlusionTexture={"index": 0, "strength": .6},
               extras={"external": {"creator": "test"}, "studioTile": {}, "studioBake": {"texCoord": 1}},
               extensions={"KHR_materials_clearcoat": {"clearcoatFactor": .7}})
    gltf["materials"].append(deepcopy(mat))
    return write_glb(doc, tmp_path / "input.glb")


def _edit(src, dst, **kwargs):
    options = {"expected_sha256": file_digest(src), "node": 0, "primitive": 0, "scope": "instance",
               "patch": {"roughnessFactor": .22}, "textures": {}}
    return binding.apply(src, dst, **{**options, **kwargs})


def test_instance_preserves_other_uses_geometry_animation_uv_and_baked_maps(tmp_path):
    src, dst = _source(tmp_path), tmp_path / "result.glb"
    before = binding.inventory(src)
    assert len(before["surfaces"]) == 7 and before["surfaces"][2]["material"] is None
    assert before["surfaces"][0]["factors"]["metallicFactor"] == 1
    pic = _picture("JPEG", (240, 0, 0))
    out = _edit(src, dst, textures={"baseColorTexture": pic})
    assert out["sha256"] == file_digest(dst) != before["sha256"] == file_digest(src)
    assert out["affected"] == [{"node": 0, "mesh": 2, "primitive": 0, "material": 2}]
    assert out["invalidated"] == ["studioTile"]
    old, new = read_glb(src), read_glb(dst)
    a, b = old.gltf, new.gltf
    assert b["meshes"][:2] == a["meshes"] and b["nodes"][1:] == a["nodes"][1:]
    assert b["nodes"][0] == {**a["nodes"][0], "mesh": 2}
    assert b["meshes"][2]["primitives"][1:] == a["meshes"][0]["primitives"][1:]
    assert b["materials"][:2] == a["materials"] and b["textures"][0] == a["textures"][0]
    assert b["skins"] == a["skins"] and b["animations"] == a["animations"] and b["accessors"] == a["accessors"]
    assert old.extra_chunks == new.extra_chunks and new.bin_data[:len(old.bin_data)] == old.bin_data
    mat = b["materials"][2]
    pbr = mat["pbrMetallicRoughness"]
    original = a["materials"][0]
    assert mat["extras"] == {"external": {"creator": "test"}, "studioBake": {"texCoord": 1}}
    assert mat["normalTexture"] == original["normalTexture"] and mat["occlusionTexture"] == original["occlusionTexture"]
    assert mat["extensions"] == original["extensions"] and pbr["roughnessFactor"] == .22
    assert pbr["baseColorTexture"] == {**original["pbrMetallicRoughness"]["baseColorTexture"], "index": 1}
    assert b["textures"][1] == {**a["textures"][0], "source": 1}
    assert b["images"][1]["mimeType"] == "image/jpeg" and _read_image_bytes(new, 1) == pic


def test_shared_matches_index_not_labels_or_recipe_and_preserves_controls(tmp_path):
    src, dst = _source(tmp_path), tmp_path / "result.glb"
    patch = {"baseColorFactor": [.1, .2, .3, .5], "alphaMode": "BLEND", "alphaCutoff": 1.2, "doubleSided": True,
             "metallicFactor": .7, "emissiveFactor": [.3, .2, .1]}
    textures = {slot: _picture(color=(25, i, 255)) for i, slot in enumerate(binding.SLOTS)}
    out = _edit(src, dst, scope="shared", patch=patch, textures=textures)
    assert [(r["node"], r["primitive"]) for r in out["affected"]] == [(0, 0), (1, 0), (2, 0)]
    assert out["invalidated"] == ["studioTile", "studioBake"]
    doc = read_glb(dst)
    old = read_glb(src)
    assert doc.gltf["meshes"] == old.gltf["meshes"] and doc.gltf["nodes"] == old.gltf["nodes"]
    assert doc.gltf["materials"][1] == old.gltf["materials"][1]
    mat = doc.gltf["materials"][0]
    assert mat["normalTexture"]["scale"] == .7 and mat["occlusionTexture"]["strength"] == .6
    for slot, data in textures.items():
        entry = (mat if slot in mat else mat["pbrMetallicRoughness"])[slot]
        assert _read_image_bytes(doc, doc.gltf["textures"][entry["index"]]["source"]) == data
    assert all(binding.inventory(dst)["surfaces"][0]["factors"][key] == value for key, value in patch.items())


def test_unbound_primitive_must_not_change_other_unassigned_surfaces(tmp_path):
    src, dst = _source(tmp_path), tmp_path / "result.glb"
    with pytest.raises(InputError):
        _edit(src, dst, primitive=2, scope="shared")
    _edit(src, dst, primitive=2)
    rows = binding.inventory(dst)["surfaces"]
    assert rows[2]["material"] == 2 and rows[5]["material"] is None


@pytest.mark.parametrize("bad", [
    {"expected_sha256": "0" * 64}, {"primitive": -1}, {"node": True}, {"node": 3}, {"primitive": 0.0},
    {"scope": "all"}, {"patch": {}}, {"patch": {"doubleSided": "false"}}, {"patch": {"roughnessFactor": -1}},
    {"patch": {"baseColorFactor": [1, 1, 1]}}, {"patch": {"alphaMode": "blend"}},
    {"patch": {"metallicFactor": float("nan")}}, {"patch": {"baseColor": [0, 0, 0, 1]}},
    {"patch": {"emissiveFactor": [0, True, .1]}}, {"textures": {"baseColorTexture": b"not an image"}},
    {"textures": {"baseColorTexture": _picture()[:40]}}, {"textures": {"color": _picture()}},
])
def test_rejects_unverified_or_invalid_edits_without_writing(tmp_path, bad):
    src, dst = _source(tmp_path), tmp_path / "result.glb"
    digest = file_digest(src)
    with pytest.raises(InputError):
        _edit(src, dst, **bad)
    assert not dst.exists() and file_digest(src) == digest


def test_wrong_uv_in_one_other_shared_primitive_blocks_only_shared_edit(tmp_path):
    src, dst = _source(tmp_path), tmp_path / "result.glb"
    doc = read_glb(src)
    del doc.gltf["meshes"][1]["primitives"][0]["attributes"]["TEXCOORD_1"]
    write_glb(doc, src)
    with pytest.raises(InputError, match="TEXCOORD_1"):
        _edit(src, dst, scope="shared", textures={"baseColorTexture": _picture()})
    _edit(src, dst, textures={"baseColorTexture": _picture()})


def test_no_source_overwrite_no_stale_output_on_race(tmp_path, monkeypatch):
    src, dst = _source(tmp_path), tmp_path / "result.glb"
    digest = file_digest(src)
    with pytest.raises(InputError):
        _edit(src, src)
    assert file_digest(src) == digest

    def while_writing(doc, path):
        write_glb(doc, path)
        src.write_bytes(sample_glb())

    monkeypatch.setattr(binding, "write_glb", while_writing)
    with pytest.raises(InputError):
        _edit(src, dst)
    assert list(tmp_path.iterdir()) == [src]


def test_glb_replacement_uses_new_picture_over_optional_decoder_and_keeps_unknown_fields(tmp_path):
    src, dst = _source(tmp_path), tmp_path / "result.glb"
    doc = read_glb(src)
    extension = {"EXT_texture_webp": {"source": 0}, "VENDOR_descriptor": {"key": [1, 3]}}
    doc.gltf["textures"][0]["extensions"] = extension
    write_glb(doc, src)
    _edit(src, dst, textures={"metallicRoughnessTexture": _picture()})
    a, b = read_glb(dst).gltf["textures"]
    assert a["extensions"] == extension
    assert b["extensions"] == {"VENDOR_descriptor": {"key": [1, 3]}} and b["source"] == 1


def test_snapshot_without_a_verified_map_never_invokes_blender(tmp_path, monkeypatch):
    src, dst = _source(tmp_path), tmp_path / "result.blend"
    monkeypatch.setattr(blender, "run", lambda *args, **kw: pytest.fail("opened unbound native scene"))
    for master in ({}, {"recipePath": "other", "engineeringPath": "other", "sha256": "0" * 64}):
        with pytest.raises(InputError):
            material_snapshot.sync(None, src, dst, master=master, expected_sha256=file_digest(src),
                                   node=0, primitive=0, scope="instance", patch={"doubleSided": True}, textures={})
    assert not dst.exists()


def _linked_master(store, folder, monkeypatch, *, emission=0):
    """Two copies of one procedural prototype, sharing a single editable Blender mesh."""
    recipe = {
        "size": [.25] * 3, "density": 1024, "tileSize": 128, "purpose": "highpoly",
        "palette": solid_surfaces.validate_palette({"finish": ["4579ab", .3, .2, {}, emission]}),
        "solids": [["box", "finish", 0, 0, 0, 100, 100, 100, {"bevel": 2}]],
    }
    proto, spec, assembly = folder / "part.glb", folder / "part.json", folder / "assembly.glb"
    proto.write_bytes(solid_surfaces.export_glb(module_lods.detail_shells(recipe), recipe["palette"], tile_size=128))
    spec.write_text(json.dumps(recipe), encoding="utf8")
    placements = [{"id": ident, "centerYUp": [i, 0, 0], "sizeYUp": recipe["size"]}
                  for i, ident in enumerate(("second", "first"))]
    component_assembly.assemble_components([{**p, "path": str(proto)} for p in placements], assembly)
    state = {
        "order": ["piece"], "modulePlan": {"titles": {"m": "Module"}}, "targetLength": 1.25,
        "components": {"piece": {"id": "piece", "placements": placements, "assembly": "m"}},
        "built": {"piece": {"glbPath": str(proto), "sha256": file_digest(proto),
                             "constructionPath": str(spec), "constructionSha256": file_digest(spec)}},
        "assembly": {"procedural": True, "glbPath": str(assembly)},
    }
    key = material_source.material_key(recipe["palette"]["finish"])
    monkeypatch.setattr(material_source, "authoring_plan", lambda *args: {"texturePages": {key: 512}})
    record = store.import_path(assembly, source="local", operation={"kind": "highpoly_master"})
    master_source.archive(state, store, assembly, file_digest(assembly))
    return material_snapshot.master_for(store, record["id"])


@pytest.mark.blender
def test_native_copy_uses_object_slot_and_preserves_linked_mesh_and_original(tmp_path_factory, monkeypatch):
    folder = tmp_path_factory.mktemp("mat")
    store = Store(folder / "lib")
    master = _linked_master(store, folder, monkeypatch)
    dst = folder / "updated.blend"
    args = dict(master=master, expected_sha256=master["exchangeSha256"], node=0, primitive=0, scope="instance",
                patch={"baseColorFactor": [.2, .5, .8, .6], "alphaMode": "MASK", "roughnessFactor": .4,
                       "emissiveFactor": [.2, .3, .4], "metallicFactor": .1, "doubleSided": True},
                textures={slot: _picture("JPEG" if i == 0 else "PNG", (33, 120, i)) for i, slot in enumerate(binding.SLOTS)})
    result = material_snapshot.sync(store, Path(master["exchangePath"]), dst, **args)
    assert result["sha256"] == file_digest(dst) != master["engineeringSha256"]
    assert [entry["node"] for entry in result["affected"]] == [0] and result["warnings"]
    report = blender.result(blender.run_source("""
import bpy, json, sys
bpy.ops.wm.open_mainfile(filepath=json.load(open(sys.argv[-1], encoding="utf8")), use_scripts=False)
a, b = [{o["assetstudio_instance"]: o for o in bpy.context.scene.objects}[ident] for ident in ("second", "first")]
nodes = a.material_slots[0].material.node_tree.nodes
print("ASTUDIO_RESULT " + json.dumps({
    "links": [a.material_slots[0].link, b.material_slots[0].link], "shared": a.data == b.data,
    "original": a.data.materials[0] == b.material_slots[0].material, "uv": len(a.data.uv_layers),
    "factors": [n.inputs[1].default_value for n in nodes if n.label == "roughnessFactor"],
    "normal": any(n.type == "NORMAL_MAP" and n.inputs["Color"].is_linked for n in nodes),
    "packed": all(n.image.packed_file for n in nodes if n.type == "TEX_IMAGE"),
    "controls": bool(a.modifiers[0].node_group),
}))
""", str(dst), cwd=folder, what="material probe"))
    assert report["links"] == ["OBJECT", "DATA"] and report["shared"] and report["original"]
    assert report["uv"] and report["normal"] and report["packed"] and report["controls"]
    assert report["factors"] == pytest.approx([.4])
    master_source.check_master(master)
    Path(master["engineeringPath"]).write_bytes(b"tampered")
    monkeypatch.setattr(blender, "run", lambda *a, **kw: pytest.fail("opened tampered master"))
    with pytest.raises(Problem) as damaged:
        material_snapshot.sync(store, Path(master["exchangePath"]), folder / "stale.blend", **args)
    assert damaged.value.code == "MASTER_INTEGRITY" and not (folder / "stale.blend").exists()


def test_shared_updates_an_explicit_variant_and_instance_keeps_it_bound(tmp_path):
    src, dst = _source(tmp_path), tmp_path / "shared.glb"
    doc = read_glb(src)
    doc.gltf["meshes"][1]["primitives"][0].update(
        material=1, extensions={"KHR_materials_variants": {"mappings": [{"material": 0, "variants": [0]}]}},
    )
    doc.gltf["extensions"] = {"KHR_materials_variants": {"variants": [{"name": "Use A"}]}}
    doc.gltf["extensionsUsed"].append("KHR_materials_variants")
    write_glb(doc, src)
    assert binding.inventory(src)["surfaces"][-1]["variantMaterials"] == [0]
    out = _edit(src, dst, scope="shared")
    assert out["affected"][-1] == {"node": 2, "mesh": 1, "primitive": 0, "material": 1, "variantMaterial": 0}
    assert read_glb(dst).gltf["materials"][1] == doc.gltf["materials"][1]
    instance = tmp_path / "instance.glb"
    _edit(src, instance)
    assert read_glb(instance).gltf["meshes"][1] == doc.gltf["meshes"][1]


def test_animated_material_channels_follow_the_copy_without_retargeting_the_original(tmp_path):
    src, dst = _source(tmp_path), tmp_path / "out.glb"
    doc = read_glb(src)
    pointer = "/materials/0/emissiveFactor"
    doc.gltf["extensionsUsed"].append("KHR_animation_pointer")
    doc.gltf["materials"][0]["emissiveFactor"] = [0, 0, 0]
    doc.gltf["animations"][0]["channels"].append({
        "sampler": 0, "target": {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": pointer}}},
    })
    write_glb(doc, src)
    _edit(src, dst)
    result = read_glb(dst).gltf["animations"][0]
    assert result["channels"][:-1] == doc.gltf["animations"][0]["channels"]
    assert result["channels"][-1]["target"]["extensions"]["KHR_animation_pointer"]["pointer"] == "/materials/2/emissiveFactor"
    assert result["samplers"] == doc.gltf["animations"][0]["samplers"]


def test_reordered_duplicate_names_do_not_rebind_by_name(tmp_path):
    src, dst = _source(tmp_path), tmp_path / "result.glb"
    before = binding.inventory(src)
    doc = read_glb(src)
    doc.gltf["scenes"][0]["nodes"] = [2, 3]
    doc.gltf["nodes"][1]["name"] = ""
    write_glb(doc, src)
    with pytest.raises(InputError):
        _edit(src, dst, expected_sha256=before["sha256"])
    after = _edit(src, dst, node=1)
    assert after["affected"][0]["node"] == 1
    assert read_glb(dst).gltf["scenes"] == doc.gltf["scenes"]
    assert read_glb(dst).gltf["nodes"][0] == doc.gltf["nodes"][0]


@pytest.mark.blender
def test_continue_from_saved_linked_edits_replaces_factors_and_rejects_wrong_history(tmp_path_factory, monkeypatch):
    folder = tmp_path_factory.mktemp("again")
    store = Store(folder / "lib")
    master = _linked_master(store, folder, monkeypatch, emission=2.5)
    original = source = Path(master["previewPath"])
    history = []
    for i, (node, scope, roughness) in enumerate(((0, "shared", .3), (0, "instance", .7), (1, "shared", .4))):
        target, project = folder / f"{i}.glb", folder / f"{i}.blend"
        args = {"node": node, "primitive": 0, "scope": scope, "expected_sha256": file_digest(source),
                "patch": {"roughnessFactor": roughness}, "textures": {"baseColorTexture": _picture()} if i == 0 else {}}
        if i == 2:
            args["patch"]["emissiveFactor"] = [.1, .2, .7]
        out = binding.apply(source, target, **args)
        native = material_snapshot.continue_edit(store, source, project, original=original, master=master, edits=history, **args)
        assert native["projectSha256"] == (history[-1]["snapshot"]["sha256"] if i else master["engineeringSha256"])
        assert native["masterProjectSha256"] == master["engineeringSha256"]
        assert len(native["affected"]) == (2 if not i else 1)
        history.append({
            **out, "id": str(i), "snapshot": native, "blendPath": str(project), "slots": list(args["textures"]),
            "surface": {"node": node, "primitive": 0, "assetId": "glb-" + file_digest(source), "sha256": file_digest(source)},
            "scope": scope, "patch": args["patch"],
        })
        source = target
    report = blender.result(blender.run_source("""
import bpy, json, sys, hashlib
bpy.ops.wm.open_mainfile(filepath=json.load(open(sys.argv[-1], encoding="utf8")), use_scripts=False)
entries = {}
for obj in bpy.context.scene.objects:
    nodes = obj.material_slots[0].material.node_tree.nodes
    values = [n.inputs[1].default_value for n in nodes if n.label == "roughnessFactor"]
    copies = [hashlib.sha256(n.image.packed_file.data).hexdigest() for n in nodes
              if n.type == "TEX_IMAGE" and n.image.get("assetstudio_material_revision") == "baseColorTexture"]
    shader, = [n for n in nodes if n.type == "BSDF_PRINCIPLED"]
    emission = shader.inputs["Emission Color"]
    entries[obj["assetstudio_instance"]] = {
        "factors": values, "maps": copies, "linked": emission.is_linked,
        "color": list(emission.default_value)[:3], "strength": shader.inputs["Emission Strength"].default_value,
    }
print("ASTUDIO_RESULT " + json.dumps(entries))
""", history[-1]["blendPath"], cwd=folder, what="revision probe"))
    assert report["second"]["factors"] == pytest.approx([.7])
    assert report["first"]["factors"] == pytest.approx([.4])
    assert report["second"]["linked"] and not report["first"]["linked"]
    assert report["first"]["color"] == pytest.approx([.1, .2, .7])
    for row in report.values():
        assert row["strength"] == pytest.approx(2.5)
        assert row["maps"] == [history[0]["snapshot"]["textureSha256s"]["baseColorTexture"]]
    master_source.check_master(master)
    monkeypatch.setattr(blender, "run", lambda *a, **kw: pytest.fail("opened mismatched source"))
    wrong = deepcopy(history)
    wrong[1]["patch"]["roughnessFactor"] = .2
    missing = deepcopy(history)
    missing[0]["snapshot"] = None
    stale = deepcopy(history)
    stale[-1]["blendPath"] = history[0]["blendPath"]
    bad_target = folder / "unexpected.blend"
    for altered in (wrong, missing, stale, list(reversed(history))):
        with pytest.raises(InputError):
            material_snapshot.continue_edit(store, source, bad_target, master=master, original=original, edits=altered,
                                            **{**args, "expected_sha256": file_digest(source)})
    # Merely changing the recorded final SHA cannot make a GLB with other slot values match the snapshot.
    glb = read_glb(source)
    glb.gltf["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = .01
    write_glb(glb, source)
    history[-1]["sha256"] = file_digest(source)
    with pytest.raises(InputError):
        material_snapshot.continue_edit(store, source, bad_target, master=master, original=original, edits=history,
                                        **{**args, "expected_sha256": file_digest(source)})
    assert not bad_target.exists()
