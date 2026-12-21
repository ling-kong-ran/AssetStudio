"""End-to-end backend verification for production APIs, revision lineage, and real Blender/Motion/VFX/Publish pipelines."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import pytest
from fastapi.testclient import TestClient

from core_daemon import motion_edit, planner
from vfx_designs import synthetic
from cloud_fixture import offline_licence
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store

TOKEN = "test-token-for-asset-studio-0123456789"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}

PEDESTAL_SCRIPT = """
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

POE2_DEFAULTS = {
    "meteor": {"emitter": {"count": 150}, "ribbon": {"spin": -0.25},
              "core": {"height": 1.15, "size": 1}, "shaft": {"height": 2.4}},
    "frost": {"emitter": {"count": 130}, "core": {"height": 0.85, "size": 1}},
    "flame": {"emitter": {"count": 140}, "ribbon": {"spin": 0.08}, "shaft": {"height": 2.1}},
}


def _wait_job(client: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/production/jobs/{job_id}", headers=HEADERS)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        if data["status"] in ("succeeded", "failed"):
            return data
        time.sleep(0.25)
    raise AssertionError(f"Job {job_id} timed out")


def test_bake_new_vfx_kinds(tmp_path):
    # The family label cannot supply missing authoring data.
    store = Store(tmp_path)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        for kind in ("fissure", "lightning", "slash", "beam", "shield", "vortex", *POE2_DEFAULTS):
            assert client.post("/production/vfx/bake", json={"name": kind, "items": [{"kind": kind}]}).status_code == 400
            item = {**synthetic("strike"), "kind": kind}
            response = client.post("/production/vfx/bake", json={"name": kind, "items": [item]})
            assert response.status_code == 200, response.text
            job = _wait_job(client, response.json()["jobId"])
            assert job["status"] == "succeeded", job
            gltf = motion_edit._load_glb(store.asset_path(job["asset"]["id"])).gltf
            extras = gltf["scenes"][gltf["scene"]]["extras"]["assetStudioVfx"]
            assert extras["items"][0]["kind"] == kind
            assert extras["items"][0]["graph"]["design"], kind
            assert gltf["animations"][0]["channels"] and gltf["meshes"], kind


@pytest.mark.parametrize(("kind", "keywords"), [
    ("meteor", ("陨石", "陨星", "彗星", "meteor", "comet", "烈焰陨石")),
    ("frost", ("冰爆", "冰棱", "冰锥", "冰霜炸弹", "frost bomb", "ice spike")),
    ("flame", ("烈焰", "火墙", "火海", "焚城", "flame wall", "firestorm", "inferno")),
])
def test_words_do_not_replace_a_missing_plan(monkeypatch, kind, keywords):
    monkeypatch.setattr(planner, "_should_use_agy", lambda: False)
    for keyword in keywords:
        with pytest.raises(planner.PlannerUnavailableError):
            planner.plan_vfx(keyword, kind, "auto")


@pytest.mark.blender
def test_full_production_pipeline(preset_login):
    with tempfile.TemporaryDirectory(prefix="assetstudio-backend-e2e-") as base, pytest.MonkeyPatch.context() as env:
        env.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
        store = Store(Path(base))
        app = create_app(store, TOKEN)
        client = TestClient(app)

        def call_mcp(tool, action, **params):
            result = asyncio.run(app.state.mcp.call_tool(tool, {"action": action, "params": params}))
            response = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
            assert response["ok"], response
            return response["data"]

        # 1. Production status
        st = client.get("/production/status", headers=HEADERS)
        assert st.status_code == 200, st.text
        status_data = st.json()
        print("STATUS:", status_data)
        assert status_data["editors"]["blender"]["available"] is True

        # 2. Offline modeling uses the public Blender MCP tool. /production/model requires Meshy.
        build = call_mcp("model_3d", "blender_build", name="Pedestal", script=PEDESTAL_SCRIPT,
                         category="scene_prop",
                         preserve_parts=True, bake_ao=False, bake_pbr=False, render_4view=False)
        assert build["preserveParts"] is True
        assert sorted(build["partNames"]) == ["Base", "Collar", "Column", "Foot", "Platform"]
        model_asset = build["asset"]
        model_id = model_asset["id"]
        print("MODEL GENERATED:", model_id, model_asset["name"], model_asset["size"])

        # 3. Model inspect (real Blender)
        insp = client.post(f"/production/inspect/{model_id}", headers=HEADERS)
        assert insp.status_code == 200, insp.text
        report = insp.json()["report"]
        assert report["mesh_count"] == build["meshCount"] == 5
        assert report["total_triangles"] == build["triangles"] > 50
        print("MODEL INSPECTED:", report["mesh_count"], "parts,", report["total_triangles"], "tris")

        # 4. Model refine (material_color + decimate) & verify traceable revision lineage
        r_ref = client.post(
            f"/production/refine/{model_id}",
            json={"operation": "decimate", "ratio": 0.6},
            headers=HEADERS,
        )
        assert r_ref.status_code == 200, r_ref.text
        ref_job = _wait_job(client, r_ref.json()["jobId"])
        assert ref_job["status"] == "succeeded", ref_job
        refined_id = ref_job["asset"]["id"]

        r_col = client.post(
            f"/production/refine/{refined_id}",
            json={"operation": "material_color", "color": "#4cc9f0"},
            headers=HEADERS,
        )
        assert r_col.status_code == 200, r_col.text
        col_job = _wait_job(client, r_col.json()["jobId"])
        assert col_job["status"] == "succeeded", col_job
        colored_id = col_job["asset"]["id"]

        hist = client.get(f"/assets/{colored_id}/history", headers=HEADERS)
        assert hist.status_code == 200, hist.text
        revs = hist.json()["revisions"]
        assert len(revs) == 3, f"Expected 3-step lineage, got {len(revs)}: {revs}"
        assert isinstance(revs[0]["operation"], dict)
        assert [rev["operation"]["kind"] for rev in revs] == ["refine", "refine", "blender_build"]
        assert [rev["asset"] for rev in revs] == [colored_id, refined_id, model_id]
        print("LINEAGE VERIFIED:", len(revs), "revisions")

        # 5. Explicit Preset Motion + Motion Edit (joint keyframe + speed)
        r_mot = client.post("/production/motion/preset", json={"presetId": "sword_slash"}, headers=HEADERS)
        assert r_mot.status_code == 200, r_mot.text
        mot_job = _wait_job(client, r_mot.json()["jobId"])
        assert mot_job["status"] == "succeeded", mot_job
        mot_id = mot_job["asset"]["id"]

        r_medit = client.post(
            f"/production/motion/edit/{mot_id}",
            json={"joint": "RightUpperArm", "frame": 15, "rotation": [10, 20, -75], "speed": 1.25},
            headers=HEADERS,
        )
        assert r_medit.status_code == 200, r_medit.text
        medit_job = _wait_job(client, r_medit.json()["jobId"])
        assert medit_job["status"] == "succeeded", medit_job
        medit_id = medit_job["asset"]["id"]
        mot_hist = client.get(f"/assets/{medit_id}/history", headers=HEADERS).json()["revisions"]
        assert len(mot_hist) == 2
        print("MOTION + EDIT VERIFIED:", mot_id, "->", medit_id)

        # 6. Bake an explicit, offline-authored layer graph to playable GLB.
        vfx_plan = synthetic("strike")
        r_bake = client.post(
            "/production/vfx/bake",
            json={
                "name": vfx_plan["name"],
                "items": [{
                    "name": vfx_plan["name"],
                    "kind": vfx_plan["kind"],
                    "color": vfx_plan["color"],
                    "x": 0.5, "y": 0.2, "z": -0.5,
                    "scale": 1.2, "rotation": 30, "intensity": 1.4,
                    "startFrame": 6, "visible": True,
                    "graph": vfx_plan["graph"],
                }],
            },
            headers=HEADERS,
        )
        assert r_bake.status_code == 200, r_bake.text
        bake_job = _wait_job(client, r_bake.json()["jobId"])
        assert bake_job["status"] == "succeeded", bake_job
        vfx_glb_id = bake_job["asset"]["id"]
        print("VFX PLAN + BAKE VERIFIED:", vfx_glb_id)

        # 7. Real Blender export of refined model & baked VFX
        pub_b = client.post(f"/assets/{colored_id}/publish/blender", json={}, headers=HEADERS)
        assert pub_b.status_code == 200, pub_b.text
        assert Path(pub_b.json()["path"]).is_file()
        print("PUBLISH BLENDER VERIFIED:", pub_b.json()["path"])

        # Standalone scene export works on free plan and stamps non-commercial mark.
        from core_daemon import licence_mark

        bundle = call_mcp("scene", "compose", assetIds=[colored_id, vfx_glb_id], target="godot")
        assert Path(bundle["projectPath"]).is_file()
        manifest = json.loads(Path(bundle["manifestPath"]).read_text(encoding="utf-8"))
        assert manifest["licence"] == "non-commercial"
        assert [actor["assetId"] for actor in manifest["actors"]] == [colored_id, vfx_glb_id]
        for actor in manifest["actors"]:
            exported = Path(bundle["bundleDir"], actor["bundlePath"])
            assert licence_mark.read_glb_licence(exported.read_bytes()) == "non-commercial"
        print("GODOT SCENE VERIFIED:", bundle["projectPath"])

        # Direct engine publishing also works on free plan (and with commercial plan writes commercial mark).
        if status_data["editors"]["godot"]["available"]:
            published_free = client.post(f"/assets/{vfx_glb_id}/publish/godot", json={}, headers=HEADERS)
            assert published_free.status_code == 200, published_free.text
            assert published_free.json()["licence"] == "non-commercial"
            offline_licence(store, "commercial")
            published = client.post(f"/assets/{vfx_glb_id}/publish/godot", json={}, headers=HEADERS)
            assert published.status_code == 200, published.text
            assert published.json()["licence"] == "commercial"
            assert Path(published.json()["path"]).is_file()

        # 8. MCP server creation check
        domain_tools = {"studio_info", "assets", "model_3d", "motion", "character_assembly", "vfx", "sfx",
                        "ui", "scene", "frame_notes", "provider_browser"}
        assert domain_tools.issubset({t.name for t in asyncio.run(create_compact_mcp(store).list_tools())})
        print("ALL E2E BACKEND CHECKS PASSED!")


def test_refine_decimate_param_validation():
    from fastapi import HTTPException
    from core_daemon.production import RefineRequest, _build_refine_args

    dec_args = _build_refine_args(
        RefineRequest(operation="decimate", targetTriangles=15000, preserveUv=True)
    )
    assert dec_args["op"] == "decimate"
    assert dec_args["targetTriangles"] == 15000
    assert dec_args["preserveUv"] is True

    # Legacy alias "lod" is rejected
    with pytest.raises(HTTPException) as alias_err:
        _build_refine_args(RefineRequest(operation="lod", targetTriangles=15000))
    assert alias_err.value.status_code == 400

    # Ambiguous value on decimate is rejected; callers must pass ratio or targetTriangles explicitly
    with pytest.raises(HTTPException) as val_err:
        _build_refine_args(RefineRequest(operation="decimate", value=8000))
    assert val_err.value.status_code == 400

    # Invalid out-of-range targetTriangles rejected
    try:
        _build_refine_args(RefineRequest(operation="decimate", targetTriangles=10))
        raise AssertionError("Expected HTTPException for targetTriangles=10")
    except HTTPException as exc:
        assert exc.status_code == 400


@pytest.mark.parametrize("resolution,enabled", [(512, False), (4096, True)])
def test_refine_bake_parameters(resolution, enabled):
    from core_daemon.production import RefineRequest, _build_refine_args

    dec = dict(bakeMaps=enabled, bakeResolution=resolution, ratio=0.5)
    assert _build_refine_args(RefineRequest(operation="decimate", **dec)) == {"op": "decimate", **dec}


@pytest.mark.parametrize("field,value", [
    ("bakeResolution", 511), ("bakeResolution", 4097), ("bakeResolution", 512.5),
    ("bakeMaps", "false"),
    ("cageExtrusion", -0.01), ("cageExtrusion", float("nan")), ("cageExtrusion", True),
    ("maxRayDistance", float("inf")), ("maxRayDistance", 1001), ("maxRayDistance", "1"),
    ("useAutoCage", 1), ("sharpAngle", 181), ("autoSmoothAngle", -1), ("mode", "other"),
    ("averageScale", "false"), ("seamsFromSharp", 0),
])
def test_invalid_refine_bake_parameter(field, value):
    from fastapi import HTTPException
    from pydantic import ValidationError
    from core_daemon.production import RefineRequest, _build_refine_args

    with pytest.raises((HTTPException, ValidationError)):
        _build_refine_args(RefineRequest(operation="decimate", **{field: value}))


def test_projection_and_smoothing_args():
    from fastapi import HTTPException
    from core_daemon.production import RefineRequest, _build_refine_args

    def args(op, **params):
        return _build_refine_args(RefineRequest(operation=op, **params))

    projection = dict(cageExtrusion=0, maxRayDistance=1000, useAutoCage=False, sharpAngle=180)
    assert args("decimate", **projection) == {"op": "decimate", **projection}
    assert args("shade_smooth", autoSmoothAngle=0) == {
        "op": "shade_smooth", "mode": "shading", "sharpAngle": 0,
    }
    assert args("smooth", mode="geometry", levels=4)["levels"] == 4
    with pytest.raises(HTTPException):
        args("shade_smooth", mode="geometry")
    assert args("smart_uv", averageScale=False, seamsFromSharp=True) == {
        "op": "smart_uv", "averageScale": False, "seamsFromSharp": True,
    }
    with pytest.raises(HTTPException):
        args("smooth", sharpAngle=20, autoSmoothAngle=30)


def test_bake_quality_survives_job_and_history(tmp_path, monkeypatch):
    from core_daemon import production
    from glb_fixture import sample_glb

    store = Store(tmp_path)
    model = tmp_path / "source.glb"
    model.write_bytes(sample_glb())
    parent = store.import_path(model)
    quality = dict(errorPixelRatio=0.01, lowBlueRatio=0.02, extrusionUsed=0.1, retried=True,
                   usedCage=True, marginPx=8, floatBuffer=True, part="Signal")
    report = {"details": {"bakeQuality": quality}, "limitations": ["Signal: inspect projection misses"]}

    def bake(script_name, args, **_):
        assert script_name == "blender_refine.py"
        assert json.loads(args[2])["useAutoCage"]
        shutil.copyfile(args[0], args[1])
        return "ASTUDIO_RESULT " + json.dumps(report)

    monkeypatch.setattr(production, "_run_blender_script", bake)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        response = client.post(f"/production/refine/{parent['id']}", json={
            "operation": "decimate", "ratio": 0.5, "bakeMaps": True, "useAutoCage": True})
        job = _wait_job(client, response.json()["jobId"])
        assert job["status"] == "succeeded", job
        revisions = client.get(f"/assets/{job['asset']['id']}/history").json()["revisions"]
        child = next(rev for rev in revisions if rev["id"] == job["asset"]["revisionId"])
        assert child["parent"] == parent["revisionId"]
        assert child["operation"]["bakeQuality"] == quality
        assert child["operation"]["limitations"] == report["limitations"]


def test_blender_bake_and_smoothing(tmp_path):
    from core_daemon.production import ProductionError, find_blender_executable
    try:
        blender = find_blender_executable()
    except ProductionError as exc:
        pytest.skip(str(exc))
    script = Path(__file__).with_name("blender_bake_checks.py")
    result = subprocess.run([str(blender), "-b", "-t", "4", "--factory-startup", "--python-exit-code", "1",
                             "--python", str(script.resolve()), "--", str(tmp_path)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=150)
    assert result.returncode == 0, result.stdout + result.stderr
    document = motion_edit._load_glb(tmp_path / "lod.glb")
    gltf = document.gltf
    texture = gltf["materials"][0]["normalTexture"]["index"]
    image = gltf["images"][gltf["textures"][texture]["source"]]
    offset = gltf["bufferViews"][image["bufferView"]].get("byteOffset", 0)
    assert document.bin_data[offset:offset + 8] == b"\x89PNG\r\n\x1a\n"
    assert document.bin_data[offset + 24] == 16  # PNG IHDR bit depth


@pytest.mark.parametrize("operation", ["enhance_pbr", "pbr", "pbr_enhance"])
def test_removed_material_enhancement_is_rejected(operation):
    from fastapi import HTTPException
    from core_daemon.production import RefineRequest, _build_refine_args

    with pytest.raises(HTTPException) as error:
        _build_refine_args(RefineRequest(operation=operation))
    assert error.value.status_code == 400


def test_new_general_ik_presets_and_text_routing(preset_login):
    from core_daemon import ik_solver, motion_library
    from tests.backend._legacy_ik_fixtures import legacy_ik_plan

    expected_new = {
        "casual_idle_breath",
        "walk_cycle",
        "run_cycle",
        "beach_catwalk_idle",
        "wave_greet",
        "jump_land",
    }
    preset_ids = {p["id"] for p in motion_library.list_motion_presets()}
    assert expected_new <= preset_ids

    for pid in sorted(expected_new):
        glb = ik_solver.compile_ik_motion_glb(legacy_ik_plan(pid, 1.6, wave=pid == "wave_greet"))
        assert glb[:4] == b"glTF" and len(glb) > 4000


def test_mirror_motion_roundtrip(tmp_path):
    import numpy as np
    from core_daemon import ik_solver
    from tests.backend._legacy_ik_fixtures import legacy_ik_plan

    src_bytes = ik_solver.compile_ik_motion_glb(legacy_ik_plan("Idle_Talking_Loop", 2.933, wave=True))
    src_path = tmp_path / "wave.glb"
    src_path.write_bytes(src_bytes)

    mirrored_bytes = motion_edit.mirror_motion(src_path, skeleton_standard="assetstudio_engine")
    mirrored_path = tmp_path / "wave_mirrored.glb"
    mirrored_path.write_bytes(mirrored_bytes)

    doc_src = motion_edit._load_glb(src_path)
    doc_mir = motion_edit._load_glb(mirrored_path)
    assert doc_mir.gltf["animations"][0]["name"].endswith("_mirrored")

    # Right arm actively swings during wave_greet while left arm stays relaxed.
    def _track_quats(doc, node_name):
        nodes = doc.gltf["nodes"]
        idx = next(i for i, n in enumerate(nodes) if n.get("name") == node_name)
        anim = doc.gltf["animations"][0]
        ch = next(c for c in anim["channels"] if c["target"]["node"] == idx and c["target"]["path"] == "rotation")
        smp = anim["samplers"][ch["sampler"]]
        return motion_edit._read_accessor(doc, smp["output"], expected_type="VEC4")

    def _motion_range(doc, node_name):
        qs = _track_quats(doc, node_name)
        dots = np.clip(np.abs(qs @ qs[0]), 0.0, 1.0)
        return float(np.max(2.0 * np.arccos(dots)))

    assert _motion_range(doc_src, "RightUpperArm") > _motion_range(doc_src, "LeftUpperArm") + 0.5
    assert _motion_range(doc_mir, "LeftUpperArm") > _motion_range(doc_mir, "RightUpperArm") + 0.5

    # Mirroring twice is an exact involution (restores original tracks).
    double_bytes = motion_edit.mirror_motion(mirrored_path, skeleton_standard="assetstudio_engine")
    double_path = tmp_path / "wave_double.glb"
    double_path.write_bytes(double_bytes)
    doc_dbl = motion_edit._load_glb(double_path)
    assert _motion_range(doc_dbl, "RightUpperArm") > _motion_range(doc_dbl, "LeftUpperArm") + 0.5
    for bone in ("Hips", "Spine", "RightUpperArm", "LeftUpperArm", "RightLowerArm", "LeftLowerArm"):
        q_src = _track_quats(doc_src, bone)
        q_dbl = _track_quats(doc_dbl, bone)
        dots = np.abs(np.sum(q_src * q_dbl, axis=1))
        assert float(np.min(dots)) > 0.9999, f"{bone} double-mirror drifted: min dot={np.min(dots)}"


def test_rigify_palm_metacarpal_does_not_hijack_hand():
    """Explicit skeleton standards match exact bone names; rigs without profile/VRM/standard require a rig map."""
    from core_daemon.store import Problem

    assert not hasattr(motion_edit, "_build_canonical_rig_map")
    assert not hasattr(motion_edit, "_canonical_joint_name")
    gltf = {
        "nodes": [
            {"name": "palm.01.L"},
            {"name": "palm.02.L"},
            {"name": "LeftHand"},
            {"name": "palm.01.R"},
            {"name": "RightHand"},
        ]
    }
    with pytest.raises(Problem) as err:
        motion_edit.resolve_rig_map(gltf, candidate_nodes=[0, 1, 2, 3, 4])
    assert err.value.code == "RIG_MAP_REQUIRED"

    resolved = motion_edit.resolve_rig_map(
        gltf,
        candidate_nodes=[0, 1, 2, 3, 4],
        skeleton_standard="assetstudio_mannequin",
    )
    assert resolved.slot_map["left_hand"] == 2
    assert resolved.slot_map["right_hand"] == 4


if __name__ == "__main__":
    test_refine_lod_param_validation()
    test_full_production_pipeline()
