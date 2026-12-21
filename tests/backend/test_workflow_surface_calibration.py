"""Surface regressions independent of the workflow harness and provider accounts."""
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core_daemon import deliver
from core_daemon.motion_edit import _load_glb
from core_daemon.production import ProductionError, find_blender_executable
from core_daemon.scripts import studio_uv
from core_daemon.workflow.model3d import surface


def test_uv_prototypes_share_only_identical_corresponding_triangles():
    from core_daemon.delivery_diagnostics import _UVGroups, _rasterize_uv_triangles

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
    from PIL import Image, ImageDraw
    from core_daemon.fidelity import score_concept_view
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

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


def test_target_requires_same_delivered_bytes_and_all_checks():
    from core_daemon.workflow.graphs.model_3d import quality_target

    state = {"qa": {"passed": True, "visual": {"score": 92, "modelSha256": "x"}},
             "package": {"sha256": "x"}, "verdict": {"accept": True, "score": 9.1},
             "interfaces": {"ok": True}, "passed": True, "order": ["part"],
             "built": {"part": {"checks": {"ok": True}, "review": {"accept": True}}}}
    assert quality_target(state)["qualityMet"]
    for change in ({"package": {"sha256": "y"}}, {"interfaces": {}}, {"built": {}},
                   {"verdict": {"accept": True, "score": 8.8}}, {"assembly": {"missing": ["part"]}}):
        assert not quality_target({**state, **change})["qualityMet"]


def test_world_area_scales_by_orientation_and_handles_reflection():
    faces = [SimpleNamespace(normal=n, calc_area=lambda: 1) for n in [(0, 0, 1), (1, 0, 0)]]
    np.testing.assert_allclose(studio_uv._world_face_areas(faces, np.diag([-4, 1, 1])), [4, 1])
    np.testing.assert_allclose(studio_uv._world_face_areas(faces, np.diag([0, 1, 1])), [0, 1])


def test_final_bake_limits_follow_component_owners_and_exclude_stale_parts(tmp_path):
    from core_daemon.workflow.model3d import deliver_steps as ds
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


@pytest.mark.blender
def test_real_bake_retains_ice_and_metal_domains(tmp_path):
    try:
        blender = find_blender_executable()
    except ProductionError:
        pytest.skip("Blender not installed")
    script = tmp_path / "bake.py"
    bridge = Path(__file__).resolve().parents[2] / "bridges"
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
    proc = subprocess.run([str(blender), "-b", "-t", "2", "--factory-startup", "--python-exit-code", "1",
                           "--python", str(script)], cwd=tmp_path, capture_output=True, timeout=180)
    assert proc.returncode == 0, (proc.stdout + proc.stderr).decode(errors="replace")[-2500:]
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
