"""Refining models: the accepted settings, the jobs and their history, and a build that is refined and exported in a
real Blender."""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from cloud_fixture import offline_licence
from fastapi import HTTPException
from fastapi.testclient import TestClient
from glb_fixture import sample_glb
from pydantic import ValidationError

from core_daemon import blender, motion_edit, motion_library
from core_daemon.api import create_app
from core_daemon.presets import licence_mark
from core_daemon.production import RefineRequest, _build_refine_args
from core_daemon.store import Store

TOKEN = "test-token-for-asset-studio-0123456789"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}

PEDESTAL = """
import bpy

material = bpy.data.materials.new("Stone")
material.use_nodes = True
z = 0
for name, radius, height in [
    ("Base", .6, .12), ("Foot", .48, .1), ("Column", .3, .85),
    ("Collar", .4, .1), ("Platform", .55, .12),
]:
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=radius, depth=height, location=(0, 0, z + height / 2))
    bpy.context.object.name = name
    bpy.context.object.data.materials.append(material)
    z += height
"""


def _wait_job(client: TestClient, response, timeout: float = 120.0) -> dict:
    assert response.status_code == 200, response.text
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/production/jobs/{response.json()['jobId']}").json()
        if job["status"] in ("succeeded", "failed"):
            assert job["status"] == "succeeded", job
            return job
        time.sleep(0.1)
    raise AssertionError(f"Job {response.json()['jobId']} timed out")


@pytest.mark.blender
def test_a_model_is_built_refined_and_exported_on_the_free_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    store = Store(tmp_path)
    app = create_app(store, TOKEN)
    client = TestClient(app, headers=HEADERS)
    editors = client.get("/production/status").json()["editors"]
    assert editors["blender"]["available"] is True

    def call_mcp(tool, action, **params):
        result = asyncio.run(app.state.mcp.call_tool(tool, {"action": action, "params": params}))
        response = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        assert response["ok"], response
        return response["data"]

    build = call_mcp("model_3d", "blender_build", name="Pedestal", script=PEDESTAL, category="scene_prop",
                     preserve_parts=True, bake_ao=False, bake_pbr=False, render_4view=False)
    assert build["preserveParts"] is True
    assert sorted(build["partNames"]) == ["Base", "Collar", "Column", "Foot", "Platform"]
    built = build["asset"]["id"]
    report = client.post(f"/production/inspect/{built}").json()["report"]
    assert report["mesh_count"] == build["meshCount"] == 5
    assert report["total_triangles"] == build["triangles"] > 50

    lighter = _wait_job(client, client.post(f"/production/refine/{built}", json={"operation": "decimate", "ratio": 0.6}))["asset"]["id"]
    coloured = _wait_job(client, client.post(f"/production/refine/{lighter}",
                                             json={"operation": "material_color", "color": "#4cc9f0"}))["asset"]["id"]
    revisions = client.get(f"/assets/{coloured}/history").json()["revisions"]
    assert [(r["asset"], r["operation"]["kind"]) for r in revisions] == [
        (coloured, "refine"), (lighter, "refine"), (built, "blender_build")]

    exported = client.post(f"/assets/{coloured}/publish/blender", json={})
    assert exported.status_code == 200, exported.text
    assert Path(exported.json()["path"]).is_file()

    # Without a plan, a scene leaves as a project too, and may be used commercially.
    bundle = call_mcp("scene", "compose", assetIds=[coloured], target="godot")
    assert Path(bundle["projectPath"]).is_file()
    manifest = json.loads(Path(bundle["manifestPath"]).read_text(encoding="utf-8"))
    assert (manifest["licence"], manifest["licenceUntil"]) == ("commercial", "perpetual")
    [actor] = manifest["actors"]
    assert actor["assetId"] == coloured
    assert licence_mark.read_glb_licence_until(Path(bundle["bundleDir"], actor["bundlePath"]).read_bytes()) == "perpetual"

    if editors["godot"]["available"]:
        free = client.post(f"/assets/{coloured}/publish/godot", json={})
        assert free.status_code == 200 and free.json()["licence"] == "commercial", free.text
        # A subscription changes nothing about it.
        offline_licence(store, "commercial")
        paid = client.post(f"/assets/{coloured}/publish/godot", json={})
        assert paid.status_code == 200 and paid.json()["licence"] == "commercial", paid.text
        assert paid.json()["reused"] is True and Path(paid.json()["path"]).is_file()


@pytest.mark.parametrize("operation, settings", [
    ("decimate", {"targetTriangles": 15000, "preserveUv": True}),
    ("decimate", {"bakeMaps": False, "bakeResolution": 512, "ratio": 0.5}),
    ("decimate", {"bakeMaps": True, "bakeResolution": 4096, "cageExtrusion": 0, "maxRayDistance": 1000,
                  "useAutoCage": False, "sharpAngle": 180, "ratio": 1}),
    ("smooth", {"mode": "geometry", "levels": 4}),
    ("shade_smooth", {"sharpAngle": 0}),
    ("smart_uv", {"averageScale": False, "seamsFromSharp": True, "angle": 40, "margin": 0.01}),
    ("material_color", {"color": "#aabbcc", "metallic": 1, "roughness": 0.2, "part": "Lid"}),
    ("quad_retopo", {"targetFaces": 15000, "faceRetopo": True, "symmetry": False, "transferWeights": True,
                     "preserveSharp": False}),
])
def test_accepted_settings_reach_the_script_unchanged(operation, settings):
    assert _build_refine_args(RefineRequest(operation=operation, **settings)) == {"op": operation, **settings}


@pytest.mark.parametrize("operation, settings", [
    ("lod", {"targetTriangles": 15000}),
    ("remesh", {"targetFaces": 15000}),
    ("decimate", {}),
    ("decimate", {"value": 8000}),
    ("decimate", {"targetTriangles": 10}),
    ("decimate", {"bakeResolution": 511}),
    ("decimate", {"bakeResolution": 4097}),
    ("decimate", {"bakeResolution": 512.5}),
    ("decimate", {"cageExtrusion": -0.01}),
    ("decimate", {"cageExtrusion": float("nan")}),
    ("decimate", {"cageExtrusion": True}),
    ("decimate", {"maxRayDistance": 1001}),
    ("decimate", {"maxRayDistance": "1"}),
    ("decimate", {"sharpAngle": 181}),
    ("decimate", {"mode": "other"}),
    # A setting the operation would ignore.
    ("shade_smooth", {"mode": "geometry"}),
    ("material_color", {"color": "#AABBCC", "height": 2}),
    ("normalize", {"height": 2, "part": "Lid"}),
    ("quad_retopo", {"targetFaces": 499}),
    ("quad_retopo", {"targetFaces": 150001}),
    ("quad_retopo", {"targetFaces": True}),
    *(("decimate", {switch: "false"}) for switch in ("bakeMaps", "useAutoCage", "averageScale", "seamsFromSharp")),
    *(("quad_retopo", {switch: 1}) for switch in ("symmetry", "transferWeights", "faceRetopo")),
], ids=lambda value: value if isinstance(value, str) else str(value))
def test_settings_that_cannot_be_used_are_refused(operation, settings):
    with pytest.raises((HTTPException, ValidationError)) as refused:
        _build_refine_args(RefineRequest(operation=operation, **settings))
    assert getattr(refused.value, "status_code", 400) in (400, 422)


def test_bake_quality_survives_job_and_history(tmp_path, monkeypatch):
    store = Store(tmp_path)
    parent = store.import_bytes(sample_glb(), "source.glb")
    quality = dict(errorPixelRatio=0.01, lowBlueRatio=0.02, extrusionUsed=0.1, retried=True,
                   usedCage=True, marginPx=8, floatBuffer=True, part="Signal")
    report = {"details": {"bakeQuality": quality}, "limitations": ["Signal: inspect projection misses"]}

    def bake(script, args, **_):
        assert script.name == "blender_refine.py"
        assert json.loads(args[2])["useAutoCage"]
        shutil.copyfile(args[0], args[1])
        return "ASTUDIO_RESULT " + json.dumps(report)

    monkeypatch.setattr(blender, "run", bake)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        response = client.post(f"/production/refine/{parent['id']}", json={
            "operation": "decimate", "ratio": 0.5, "bakeMaps": True, "useAutoCage": True})
        job = _wait_job(client, response)
        revisions = client.get(f"/assets/{job['asset']['id']}/history").json()["revisions"]
        child = next(rev for rev in revisions if rev["id"] == job["asset"]["revisionId"])
        assert child["parent"] == parent["revisionId"]
        assert child["operation"]["bakeQuality"] == quality
        assert child["operation"]["limitations"] == report["limitations"]


@pytest.mark.blender
def test_blender_bake_and_smoothing(tmp_path):
    blender.run(Path(__file__).with_name("blender_bake_checks.py"), [tmp_path], cwd=tmp_path, what="checks", timeout=150)
    document = motion_edit._load_glb(tmp_path / "lod.glb")
    gltf = document.gltf
    texture = gltf["materials"][0]["normalTexture"]["index"]
    image = gltf["images"][gltf["textures"][texture]["source"]]
    offset = gltf["bufferViews"][image["bufferView"]].get("byteOffset", 0)
    assert document.bin_data[offset:offset + 8] == b"\x89PNG\r\n\x1a\n"
    assert document.bin_data[offset + 24] == 16  # PNG IHDR bit depth


def test_mirror_motion_roundtrip():
    # The sword is in the right hand: that arm swings much further than the left one.
    slash = motion_library.load_preset_glb_bytes("sword_slash")
    mirrored = motion_edit.mirror_motion(slash, skeleton_standard="assetstudio_engine")
    restored = motion_edit.mirror_motion(mirrored, skeleton_standard="assetstudio_engine")

    def turns(glb, bone):
        doc = motion_edit._load_glb(glb)
        node = next(i for i, n in enumerate(doc.gltf["nodes"]) if n.get("name") == bone)
        clip = doc.gltf["animations"][0]
        channel = next(c for c in clip["channels"] if c["target"] == {"node": node, "path": "rotation"})
        return motion_edit._read_accessor(doc, clip["samplers"][channel["sampler"]]["output"], expected_type="VEC4")

    def reach(glb, bone):
        track = turns(glb, bone)
        return float(np.max(2.0 * np.arccos(np.clip(np.abs(track @ track[0]), 0.0, 1.0))))

    assert motion_edit._load_glb(mirrored).gltf["animations"][0]["name"].endswith("_mirrored")
    assert reach(slash, "RightUpperArm") > reach(slash, "LeftUpperArm") + 0.5
    assert reach(mirrored, "LeftUpperArm") > reach(mirrored, "RightUpperArm") + 0.5
    for bone in ("Hips", "Spine", "RightUpperArm", "LeftUpperArm", "RightLowerArm", "LeftLowerArm"):
        same = np.abs(np.sum(turns(slash, bone) * turns(restored, bone), axis=1))
        assert float(same.min()) > 0.9999, bone
