"""Surface regressions independent of the workflow harness and provider accounts."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from PIL import Image, ImageDraw
from places import ROOT
from stage_quality_helpers import box_part, write_glb_parts

from core_daemon import blender, deliver
from core_daemon.delivery_diagnostics import _UVGroups, _rasterize_uv_triangles
from core_daemon.fidelity import score_concept_view
from core_daemon.motion_edit import _load_glb
from core_daemon.scripts import studio_materials, studio_uv
from core_daemon.store import Problem
from core_daemon.workflow.model3d import deliver_steps as ds
from core_daemon.workflow.model3d import surface


@pytest.mark.parametrize("reverse", [False, True])
def test_multi_mesh_crop_measures_all_surfaces_regardless_of_recipe_order(tmp_path, monkeypatch, reverse):
    domains = ["plate", "front:Set_Set42", "front:outer", "occluded"]
    recipe = {key: {"layers": []} for key in (reversed(domains) if reverse else domains)}
    monkeypatch.setattr(surface, "_material_domains", lambda _: {
        "parts": domains, "domains": {name: {"optical": False} for name in domains}})
    crop = tmp_path / "reference.png"
    rgb = np.zeros((40, 120, 4), np.uint8)
    rgb[:, :] = [64, 128, 192, 255]
    Image.fromarray(rgb).save(crop)

    def render(path, folder, options, **kwargs):
        assert options["mode"] == "concept_domains"
        (folder / "light_check.json").write_text(json.dumps({"domains": domains, "strength": {
            key: i for i, key in enumerate(domains)
        }}))
        np.savez(folder / "domains.npz", ids=np.indices((40, 120))[1] // 40 + 1, rgb=rgb)

    strengths = {}
    compare = surface.material_process.check_part_against_crop

    def check(key, *args, **kwargs):
        strengths[key] = kwargs["emissive_strength"]
        return compare(key, *args, **kwargs)

    monkeypatch.setattr(surface.material_process, "render_lights", render)
    monkeypatch.setattr(surface.material_process, "check_part_against_crop", check)
    state = {"component": {"cropPath": str(crop)}, "contract": {"conceptCameraDir": [1, 0, 0]}}
    result = surface._concept_check(state, tmp_path / "checked.glb", recipe, tmp_path)
    assert result["unmeasured"] == {"occluded": "hidden or too small"} and not result["passed"]
    assert set(result["parts"]) == set(domains[:3])
    assert strengths == dict(zip(domains[:3], range(3)))


def test_calibration_cannot_guess_a_slot_or_skip_missing_duplicate_or_unknown_surfaces(tmp_path):
    ids = np.ones((20, 20), dtype=int)
    frames = {"ids": ids, "rgb": np.zeros((20, 20, 4), np.uint8)}
    for keys in (["node:slot_Set9"], ["node:slot", "other"], ["node:slot", "node:slot"], []):
        with pytest.raises(Problem):
            surface._domain_metrics(frames, {"domains": keys}, {"node:slot": {}}, tmp_path / "ref.png")
    with pytest.raises(Problem):
        surface._domain_metrics({**frames, "ids": 2 * ids}, {"domains": ["one"]}, {"one": {}}, tmp_path / "ref.png")


def test_source_slot_is_an_explicit_id_not_a_generated_name_pattern(monkeypatch, tmp_path):
    slot = SimpleNamespace(name="stripe_Set27", get={}.get)
    assert studio_materials.source_slot(slot) == "stripe_Set27"
    clone = SimpleNamespace(name="anything", get={"studio_source_slot": slot.name}.get)
    assert studio_materials.source_slot(clone) == slot.name
    model = SimpleNamespace(gltf={"nodes": [{"name": "surface", "mesh": 0}],
                                  "meshes": [{"primitives": [{"material": 0}, {"material": 1}]}],
                                  "materials": [{"name": "base"}, {"name": "anything",
                                                  "extras": {"studio_source_slot": slot.name}}]})
    monkeypatch.setattr(surface, "_load_glb", lambda _: model)
    assert surface._material_domains(tmp_path / "out.glb")["parts"] == ["surface:base", "surface:stripe_Set27"]
    model.gltf["materials"][1]["extras"]["studio_source_slot"] = "base"
    with pytest.raises(Problem):
        surface._material_domains(tmp_path / "out.glb")


def test_material_coordinates_use_parent_transforms_and_all_slots_of_an_object(tmp_path):
    mesh = write_glb_parts(tmp_path / "unwrapped.glb", [
        box_part("left", (1, 2, 3), children=[1], translation=[1, 2, 3]),
        box_part("rotated", (4, 2, .5), translation=[5, 7, 11]),
    ])
    doc = _load_glb(mesh)
    domains = surface._material_domains(mesh, measure=True)
    frame = domains["objectFrames"]["rotated"]
    np.testing.assert_allclose(frame["principalAxes"], [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    np.testing.assert_allclose(frame["worldMinM"], [4, -14.25, 8])
    np.testing.assert_allclose(frame["worldMaxM"], [8, -13.75, 10])
    np.testing.assert_allclose(frame["localOriginM"], [4, -13.75, 8])
    np.testing.assert_allclose(frame["localSpanM"], [4, 2, .5])

    # Both slots share a single frame even if they cover different spans.
    prim = doc.gltf["meshes"][1]["primitives"][0]
    other = doc.gltf["meshes"][0]["primitives"][0]
    doc.gltf["materials"].append({"name": "other"})
    doc.gltf["meshes"][1]["primitives"].append({**other, "material": 1})
    owners = {"rotated:a": {"node": "rotated"}, "rotated:b": {"node": "rotated"}, "left": {"node": "left"}}
    frames = surface._object_frames(doc, owners)
    assert set(frames) == {"left", "rotated"}
    np.testing.assert_allclose(frames["rotated"]["worldMinM"], [4, -15.5, 8])
    np.testing.assert_allclose(frames["rotated"]["worldMaxM"], [8, -12.5, 10])
    doc.gltf["meshes"][1]["primitives"].reverse()
    doc.gltf["nodes"][1]["name"] = "different"
    with pytest.raises(Problem, match="material objects"):
        surface._object_frames(doc, owners)
    moved = {k: {"node": "different"} if v["node"] == "rotated" else v for k, v in owners.items()}
    assert surface._object_frames(doc, moved)["different"] == frames["rotated"]
    prim["mode"] = 1
    with pytest.raises(Problem, match="triangle surface"):
        surface._object_frames(doc, moved)


def test_old_crop_and_hidden_surfaces_need_individual_visual_evidence():
    parts = {f"section{i}": {} for i in range(10)}
    state = {"component": {"id": "part"}, "best": {
        "checks": {"concept": {"passed": True, "parts": {"section0": {}}}}, "materials": parts}}
    items = surface._checklist(state)[1:]
    assert len(items) == 9 and {item["id"] for item in items} == {f"surface_{i}" for i in range(1, 10)}
    assert all(f"'section{i}'" in items[i - 1]["text"] for i in range(1, 10))
    state["best"]["checks"]["concept"] = {"registration": "extent_only", "parts": parts,
        "failedParts": [{"part": "section2"}, {"part": "section7"}], "unmeasured": {"section4": "hidden"}}
    assert len(surface._checklist(state)) == 4


def test_uv_prototypes_share_only_identical_corresponding_triangles():
    groups = _UVGroups()
    prim = {"extras": {"studioUVPrototype": "12:0:1"}}
    uv = np.array([[[0.0, 0], [0.9, 0], [0, 0.9]]])
    mirror = uv[:, ::-1]
    shared = np.concatenate([groups.ids(prim, None, t) for t in [uv, mirror]])
    result = _rasterize_uv_triangles(np.concatenate([uv, mirror]), 32, group_ids=shared)
    assert result["overlap_shared"].any() and not result["overlap_accidental"].any()
    duplicate = np.repeat(uv, 2, axis=0)
    ids = groups.ids(prim, None, duplicate)
    assert _rasterize_uv_triangles(duplicate, 32, group_ids=ids)["overlap_accidental"].any()
    assert groups.ids(prim, None, uv * 0.9)[0] != shared[0]
    assert groups.ids({}, "other", uv)[0] != shared[0]


def test_repeated_uv_overlap_matches_separate_triangles():
    uv = np.array([[[0.0, 0.0], [0.9, 0.0], [0.1, 0.8]], [[0.2, 0.4], [0.4, 1.1], [1.0, 0.8]]])
    many = np.tile(uv, (100, 1, 1))
    for group in (-1, 0):
        actual = _rasterize_uv_triangles(many, 64, group_ids=np.full(len(many), group))
        expected = _rasterize_uv_triangles(np.tile(uv, (2, 1, 1)), 64, group_ids=np.full(4, group))
        assert all(np.array_equal(actual[key], value) for key, value in expected.items())
    mixed = _rasterize_uv_triangles(many, 64, group_ids=np.arange(len(many)) // 4,
                                    values=np.arange(len(many)), flat_mask=np.ones(len(many), dtype=bool))
    assert mixed["overlap_shared"].any() and mixed["overlap_accidental"].any()
    assert mixed["scalar_map"].max() == len(many) - 1


def test_effect_coverage_requires_explicit_failure_across_matching_atlases():
    part = "panel:light"
    row = {"texels": 32, "usesEmission": False, "usesTransmission": False}
    state = {"materials": {part: {"layers": [
        {"type": "emission", "strength": 0.7}, {"type": "transmission", "transmission": 0.6}]}},
        "textured": {"meta": {"textureSets": [{"partMeta": {part: row}}]}}}
    assert surface._inactive_effects(state) == {part: ["emission", "transmission"]}
    other = {"texels": 3, "usesEmission": True}
    state["textured"]["meta"]["textureSets"].append({"partMeta": {part: other}})
    assert not surface._inactive_effects(state)  # unknown transmission, positive emission
    other["texels"] = 0
    assert surface._inactive_effects(state) == {part: ["emission", "transmission"]}
    row["texels"] = 0
    assert not surface._inactive_effects(state)


def test_concept_score_uses_registered_rgb_and_never_scores_an_empty_frame():
    image = Image.new("RGBA", (192, 192))
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 150, 165), fill="#739bbb")
    draw.rectangle((90, 10, 130, 80), fill="#215580")
    changed = image.copy()
    ImageDraw.Draw(changed).rectangle((40, 40, 150, 165), fill="#ad2311")
    identical = score_concept_view(image, image)
    coloured = score_concept_view(image, changed)
    assert identical["score"] >= 90 and coloured["score"] < identical["score"]
    assert identical["geometry"] == coloured["geometry"]
    assert score_concept_view(image, Image.new("RGBA", image.size))["score"] is None
    JsonPlusSerializer().dumps_typed(identical)


def test_world_area_scales_by_orientation_and_handles_reflection():
    faces = [SimpleNamespace(normal=n, calc_area=lambda: 1) for n in [(0, 0, 1), (1, 0, 0)]]
    np.testing.assert_allclose(studio_uv._world_face_areas(faces, np.diag([-4, 1, 1])), [4, 1])
    np.testing.assert_allclose(studio_uv._world_face_areas(faces, np.diag([0, 1, 1])), [0, 1])


def test_final_bake_limits_follow_component_owners_and_exclude_stale_parts(tmp_path):
    manifest = tmp_path / "contracts.json"
    manifest.write_text(json.dumps({"components": [
        {"id": "small", "budget": {"textureBudgetPx": 512}},
        {"id": "large", "budget": {"textureBudgetPx": 2048}},
        {"id": "old", "budget": {"textureBudgetPx": 1024}},
    ]}))
    state = {"assembly": {"owners": {"a": "small", "b": "small", "c": "large"}}, "manifestPath": str(manifest)}
    assert ds._placement_texture_limits(state) == {"a": 512, "b": 512, "c": 2048}
    compile(ds._HIGH_TO_LOW_BAKE_SCRIPT, "driver.py", "exec")


def test_baking_respects_existing_atlas_layout():
    state = {"contract": {"budget": {"textureBudgetPx": 512}}}
    for unwrap in ({"flatIslands": 0, "curvedIslands": 12}, {"repacked": True}):
        state["unwrapped"] = {"report": {"atlasSize": 512, "unwrap": unwrap}}
        assert surface._bake_budget(state)["atlasSize"] == 512
    for report in ({"atlasSize": 512, "unwrap": {"preserved": True}},
                   {"atlasSize": 2048, "unwrap": {"flatIslands": 1}}, {}):
        state["unwrapped"] = {"report": report}
        assert "atlasSize" not in surface._bake_budget(state)


def test_uv_rework_keeps_shape_and_authored_recipe():
    state = {"materials": {"wall": {}}, "checks": {"next": "uv"}, "start": "mat"}
    assert surface._targets([surface.fault("uv", "overlap", "uv")], state) == ["uv"]
    updated = surface.prepare_rework(state, "uv", "overlap", "checks")
    assert {"shape", "materials"}.isdisjoint(updated)
    assert surface.route_partcheck({**state, **updated}) == "uv"
    assert surface.route_uv({**state, **updated}) == "maps"
    assert surface.route_uv({"unwrapped": {"error": "broken"}}) == "partcheck"
    assert surface._budget({"platform": "mobile", "contract": {"budget": {"textureBudgetPx": 1024}}})["texelDensity"] == 512


def test_engine_albedo_keeps_cutout_and_factor(tmp_path):
    path = tmp_path / "cutout.png"
    Image.new("RGBA", (8, 8), (10, 20, 30, 120)).save(path)
    info = {"files": {"albedo": str(path)}, "scalars": {"alpha": 0.5}}
    packed = deliver.pack_engine_textures(info, 8, tmp_path, ["generic", "unity", "unreal", "godot"])
    for files in packed.values():
        with Image.open(files["albedo"]) as tex:
            assert tex.getpixel((1, 1)) == (10, 20, 30, 60)


def test_domain_reference_masks_own_pixels_and_records_occlusion(tmp_path):
    rgb = np.zeros((48, 80, 4), np.uint8)
    rgb[:, :40] = [80, 110, 196, 255]
    rgb[:, 40:] = [195, 55, 95, 255]
    ids = np.where(np.indices((48, 80))[1] < 40, 1, 2)
    crop = tmp_path / "reference.png"
    Image.fromarray(rgb).save(crop)
    domains = ["wall:steel", "wall:stripe", "back"]
    calibration = surface._domain_metrics({"rgb": rgb, "ids": ids}, {"domains": domains},
                                          {k: {"layers": []} for k in domains}, crop)
    assert calibration["coverage"] == 1
    assert calibration["unmeasured"] == {"back": "hidden or too small"}
    assert not calibration["passed"]
    assert all(row["metrics"]["deltaE"] < 0.01 for row in calibration["parts"].values())
    assert len(calibration["parts"]) == 2
    translucent = surface._domain_metrics({"rgb": rgb, "ids": ids}, {"domains": domains, "optical": {domains[1]}},
                                          {k: {"layers": []} for k in domains}, crop)
    assert set(translucent["parts"]) == {domains[0]} and not translucent["passed"]
    assert set(translucent["unmeasured"]) == {domains[1], domains[2]}
    assert translucent["coverage"] == .5


@pytest.mark.blender
def test_baked_proximity_uses_only_explicit_surfaces_and_preserves_literal_source_names(tmp_path):
    script = tmp_path / "targets.py"
    script.write_text("""
import bpy, sys, json
sys.path.insert(0, sys.argv[-2])
import studio_bakes, studio_materials

bpy.ops.wm.read_factory_settings(use_empty=True)
items = []
for index, name in enumerate(["Plate", "plate", "Plate.001"]):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(index * 1.1, 0, 0))
    ob = bpy.context.object
    ob.name = name
    items.append(ob)
for label in ("face", "face_Set9"):
    items[0].data.materials.append(bpy.data.materials.new(label))
for face in items[0].data.polygons:
    if face.normal.x > .9:
        face.material_index = 1
targets = studio_bakes.proximity_sources(items, {"Plate:face_Set9": {"Plate"}}, {"plate", "Plate.001"})
assert targets[("part", "plate")] == [(items[1], None)]
assert targets[("part", "Plate.001")] == [(items[2], None)]
assert targets[("tag", "Plate")] == [(items[0], 1)]
def layer(color, mask):
    return {"type": "base", "mask": mask, "opacity": 1, "blend": "normal", "color": color,
            "roughness": .5, "metallic": 0, "height_strength": 0}

surfaces = studio_materials.surface_domains(items)
materials = {key: {"layers": [layer("#102030", {"source": "all"})]} for key in surfaces}
materials["Plate:face_Set9"]["tags"] = ["Plate"]
for key in ("plate", "Plate.001"):
    materials[key]["layers"].append(layer("#ffffff", {
        "source": "near_material", "tag": "Plate", "low": .1, "high": .9}))
    materials[key]["layers"].append(layer("#ff0000", {
        "source": "near_part", "parts": ["plate"], "low": .1, "high": .9}))
report = studio_materials.apply_material_process(items, materials=materials, budget={"atlasSize": 128},
                                                 ao_samples=1, thickness_samples=1, bevel_samples=1)
with open(sys.argv[-1], "w", encoding="utf-8") as f:
    json.dump(report["textureSets"], f)
""", encoding="utf-8")
    dest = tmp_path / "measurements.json"
    blender.run(script, [ROOT / "core_daemon" / "scripts", dest], cwd=tmp_path, what="measure", writes=[dest])
    sets = json.loads(dest.read_text(encoding="utf-8"))
    measured = {k: v for atlas in sets for k, v in atlas["partMeta"].items()}
    assert set(measured) == {"Plate:face_Set9", "Plate:face", "plate", "Plate.001"}
    assert all(atlas["proximityFalloffM"] == pytest.approx(.22 * 3.2) for atlas in sets)
    near, far = measured["plate"]["layerCoverage"], measured["Plate.001"]["layerCoverage"]
    assert near[1]["activeTexels"] > 0 and far[1]["activeTexels"] == 0
    assert near[2]["meanWeight"] > far[2]["meanWeight"]


@pytest.mark.blender
def test_real_bake_retains_ice_and_metal_domains(tmp_path):
    script = tmp_path / "bake.py"
    bridge = ROOT / "bridges"
    script.write_text(f"import sys\nsys.path.insert(0, {str(bridge)!r})\n" + """
import bpy, json, os
import blender_refine as br
br._reset_scene()
bpy.ops.mesh.primitive_cube_add(size=1)
high = bpy.context.object
for name, transmission in (("wall", 0), ("ice", .75)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = br._find_principled_bsdf(mat)
    shader.inputs["Transmission Weight"].default_value = transmission
    shader.inputs["Alpha"].default_value = 1 - transmission / 2
    if transmission:
        image = bpy.data.images.new("IceColor", width=8, height=8)
        image.generated_color = (.1, .45, .9, 1.0)
        image.pack()
        texture = mat.node_tree.nodes.new("ShaderNodeTexImage")
        texture.image = image
        mat.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    high.data.materials.append(mat)
high.data.polygons[0].material_index = 1
high.data.uv_layers.new(name="Lightmap")
low = high.copy()
low.data = high.data.copy()
bpy.context.collection.objects.link(low)
bpy.context.view_layer.update()
br._smart_quad_uv(low, resolution=128)
with br._cycles_rest_pose():
    channels, quality = br._bake_quad_material(low, high, 128)
bpy.data.objects.remove(high, do_unlink=True)
br._export_and_verify_glb(os.path.abspath("baked.glb"), 1, {})
with open("quality.json", "w") as f:
    json.dump(quality, f)
""", encoding="utf-8")
    blender.run(script, [], cwd=tmp_path, what="bake", timeout=180)
    quality = json.loads((tmp_path / "quality.json").read_text())
    assert quality["retainedMaterialDomains"]
    assert quality["activeUVPixels"] > 10 and quality["projectionHitRatio"] >= 0.998
    assert quality["errorPixelRatio"] <= 0.002
    gltf = _load_glb(tmp_path / "baked.glb").gltf
    assert len(gltf["materials"]) == 2
    assert all("occlusionTexture" in m and "normalTexture" in m for m in gltf["materials"])
    ice = next(m for m in gltf["materials"] if "KHR_materials_transmission" in m.get("extensions", {}))
    assert ice["extensions"]["KHR_materials_transmission"]["transmissionFactor"] == pytest.approx(0.75)
    assert ice["pbrMetallicRoughness"]["baseColorFactor"][3] == pytest.approx(0.625)
    assert ice["pbrMetallicRoughness"]["baseColorTexture"].get("texCoord", 0) != ice["normalTexture"].get("texCoord", 0)
    crop = tmp_path / "reference.png"
    Image.new("RGB", (100, 100), (150, 150, 150)).save(crop)
    domains = surface._material_domains(tmp_path / "baked.glb")["parts"]
    assert len(domains) == 2
    state = {"contract": {"conceptCameraDir": [-1, -1, .5]}, "component": {"cropPath": str(crop)}}
    metrics = surface._concept_check(state, tmp_path / "baked.glb", {k: {"layers": []} for k in domains}, tmp_path)
    assert metrics.get("coverage", 0) > 0, metrics
    assert set(metrics["parts"]) | set(metrics["unmeasured"]) == set(domains)
