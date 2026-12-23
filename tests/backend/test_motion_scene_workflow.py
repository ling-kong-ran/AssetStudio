"""Regression checks on delivered animation data, targeted edits and runnable scene packages."""
import asyncio
import base64
import io
import json
from pathlib import Path
import subprocess
import time
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_daemon import motion_edit, motion_library, scene_director, scenes, sfx_engine
from core_daemon.api import create_app
from core_daemon.editors import discover_editor
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store, inspect_glb_meta
from core_daemon.vfx import native
from core_daemon.workflow.edits import read_glb_bytes, write_glb_bytes
from glb_fixture import assert_glb_matches_except_licence
from vfx_designs import synthetic

# Motion presets come from the seeded cloud catalogue (tests/backend/cloud_fixture.py).
pytestmark = pytest.mark.usefixtures("preset_login")


def mcp(server, tool, action, **params):
    response = asyncio.run(server.call_tool(tool, {"action": action, **params}))
    return response[1] if isinstance(response, tuple) else json.loads(response[0].text)


def test_explicit_preset_and_sequence_tracks_without_keyword_splicing(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    store = Store(tmp_path)
    server = create_compact_mcp(store)
    token = "motion-scene-workflow-test-token"
    with TestClient(create_app(store, token), headers={"Authorization": "Bearer " + token}) as api:
        # Preview without an explicit modelId or mannequin returns 422; with explicit mannequin it renders cleanly.
        assert api.get("/production/motion/preview/sample-walk-cycle").status_code == 422
        demo = api.get("/production/motion/preview/sample-walk-cycle?mannequin=female")
        assert demo.status_code == 200 and demo.content[:4] == b"glTF"
        assert not store.list_assets()
        # Keyword /plan endpoint is removed and offline /text fails loudly instead of splicing presets.
        assert api.post("/production/motion/plan", json={"prompt": "自然行走循环"}).status_code == 404
        offline_job = api.post("/production/motion/text", json={"prompt": "自然行走循环"})
        assert offline_job.status_code == 200
        for _ in range(100):
            job = api.get("/production/jobs/" + offline_job.json()["jobId"]).json()
            if job["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.05)
        assert job["status"] == "failed"
        assert not store.list_assets()

        # Explicit preset IDs and explicit sequence chaining produce identical 52-bone tracks.
        generated_ids: dict[str, str] = {}
        for preset_id, frames, height in [
            ("walk_cycle", 41, 0.17),
            ("run_cycle", 29, 0.37),
            ("jump_start", 41, 0.47),
            ("wave_greet", 89, 0.0),
        ]:
            result = mcp(server, "motion", "generate_preset", preset_id=preset_id)
            assert result["ok"], result
            aid = result["data"]["asset"]["id"]
            generated_ids[preset_id] = aid
            analysis = motion_edit.analyze_motion_clip(store.asset_path(aid), store=store, asset_id=aid)
            assert analysis["frameCount"] == frames
            assert len([j for j in analysis["joints"] if j["canonical"]]) >= 52
            if height > 0:
                assert np.ptp(np.asarray(analysis["trajectories"]["left_foot"])[:, 1]) >= height

        seq = mcp(
            server,
            "motion",
            "sequence",
            name="WalkThenWave",
            items=[
                {"assetId": generated_ids["walk_cycle"], "blendFrames": 8},
                {"assetId": generated_ids["wave_greet"], "blendFrames": 8},
            ],
        )
        assert seq["ok"], seq
        seq_id = seq["data"]["asset"]["id"]
        seq_analysis = motion_edit.analyze_motion_clip(store.asset_path(seq_id), store=store, asset_id=seq_id)
        assert seq_analysis["frameCount"] == 41 + 89 - 8
        assert len([j for j in seq_analysis["joints"] if j["canonical"]]) >= 52


def test_director_changes_only_identified_objects(tmp_path, monkeypatch):
    from core_daemon import planner

    store = Store(tmp_path)
    scene = {
        "durationFrames": 180,
        "actors": [{"id": "A", "name": "小林", "speed": 1.6}, {"id": "B", "name": "小明", "speed": 1}],
        "items": [{"id": "glow1", "name": "蓝光", "startFrame": 10},
                  {"id": "glow2", "name": "星环", "startFrame": 24, "scale": 2.5, "intensity": 0.8}],
        "audioClips": [{"id": "bell", "startFrame": 30, "volume": 1.1}],
    }

    # Direct structured patch application (set, scale, shift)
    res = scene_director.apply_scene_frame_patches(scene, 36, [
        {"targetId": "glow2", "field": "intensity", "op": "scale", "value": 2.0},
        {"targetId": "glow2", "field": "startFrame", "op": "shift", "value": -4},
    ], store=store)
    assert res["vfxPatches"] == [{"id": "glow2", "intensity": 1.6, "startFrame": 20}]
    assert not res["actorPatches"] and not res["audioPatches"]

    res2 = scene_director.apply_scene_frame_patches(scene, 36, [
        {"targetId": "glow2", "field": "scale", "op": "set", "value": 1.4},
        {"targetId": "glow2", "field": "color", "op": "set", "value": "#ffab31"},
        {"targetId": "A", "field": "speed", "op": "scale", "value": 1.25},
        {"targetId": "B", "field": "speed", "op": "set", "value": 1.2},
        {"targetId": "bell", "field": "volume", "op": "scale", "value": 0.8},
    ], store=store)
    assert res2["vfxPatches"] == [{"id": "glow2", "scale": 1.4, "color": "#ffab31"}]
    assert res2["actorPatches"] == [{"id": "A", "speed": 2.0}, {"id": "B", "speed": 1.2}]
    assert res2["audioPatches"] == [{"id": "bell", "volume": 0.88}]

    # Unknown target id, field, op, out-of-range values, bad color, or missing durationFrames -> error.
    for bad_patches in (
        [{"targetId": "missing", "field": "scale", "op": "set", "value": 1.2}],
        [{"targetId": "glow2", "field": "speed", "op": "set", "value": 1.2}],
        [{"targetId": "glow2", "field": "color", "op": "scale", "value": 2.0}],
        [{"targetId": "glow2", "field": "color", "op": "set", "value": "红"}],
        [{"targetId": "glow2", "field": "startFrame", "op": "shift", "value": -50}],
        [{"targetId": "A", "field": "speed", "op": "explode", "value": 2.0}],
        [],
    ):
        with pytest.raises(Problem):
            scene_director.apply_scene_frame_patches(scene, 36, bad_patches, store=store)

    # Missing durationFrames is an error (no 180-frame default).
    with pytest.raises(Problem) as bad_dur:
        scene_director.apply_scene_frame_patches({**scene, "durationFrames": None}, 36, [
            {"targetId": "glow2", "field": "scale", "op": "set", "value": 1.2},
        ], store=store)
    assert bad_dur.value.code == "SCENE_BAD_DURATION"

    # Natural-language entry calls planner.plan_scene_edit; planner unavailable raises without fallback.
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    with pytest.raises(planner.PlannerUnavailableError):
        scene_director.ai_edit_scene_frame(store, {**scene, "frame": 36, "instruction": "make glow2 brighter"})

    # Counterexample: with a fixed planner return, renaming a row or rewording the instruction gives the exact same patch result.
    fixed_patches = [{"targetId": "glow2", "field": "scale", "op": "set", "value": 1.5}]
    monkeypatch.setattr(planner, "plan_scene_edit", lambda *a, **kw: list(fixed_patches))
    out_a = scene_director.ai_edit_scene_frame(store, {**scene, "frame": 36, "instruction": "make it bigger"})
    renamed_scene = {**scene, "items": [scene["items"][0], {**scene["items"][1], "name": "UnrelatedLabel"}]}
    out_b = scene_director.ai_edit_scene_frame(store, {**renamed_scene, "frame": 36, "instruction": "do not touch anything"})
    assert out_a["vfxPatches"] == out_b["vfxPatches"] == [{"id": "glow2", "scale": 1.5}]

    # A different planner return changes the patch result.
    monkeypatch.setattr(
        planner,
        "plan_scene_edit",
        lambda *a, **kw: [{"targetId": "glow1", "field": "intensity", "op": "set", "value": 0.4}],
    )
    out_c = scene_director.ai_edit_scene_frame(store, {**scene, "frame": 36, "instruction": "make it bigger"})
    assert out_c["vfxPatches"] == [{"id": "glow1", "intensity": 0.4}]

    # MCP direct structured apply_patches action works without invoking the planner.
    server = create_compact_mcp(store)
    mcp_res = mcp(server, "scene", "apply_patches", frame=36, params={
        **scene,
        "patches": [{"targetId": "bell", "field": "muted", "op": "set", "value": True}],
    })
    assert mcp_res["ok"] and mcp_res["data"]["audioPatches"] == [{"id": "bell", "muted": True}]
    assert not sfx_engine.list_audio(store)


@pytest.fixture
def sample(tmp_path):
    store = Store(tmp_path / "library")
    model = store.import_path(
        Path("bridges/mannequins/male_mannequin.glb").resolve(),
        skeleton_standard="assetstudio_mannequin",
    )
    rig = motion_library.pack_clips_into_glb(store, model["id"], [
        {"name": "Walk", "presetId": "walk_cycle"}, {"name": "Run", "presetId": "run_cycle"},
    ])["asset"]
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setframerate(44100)
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.writeframes((np.sin(np.arange(22050) * 440 * 2 * np.pi / 44100) * 1000).astype("<i2").tobytes())
    tone = sfx_engine.import_audio(store, wav_base64=base64.b64encode(audio.getvalue()).decode())
    return store, {
        "actors": [{"id": "walker", "assetId": rig["id"], "role": "character", "x": 3, "y": 1, "z": 2,
                    "startFrame": 12, "speed": 0.8, "clipIndex": 1}],
        "items": [{"id": "glow", "assetId": "designed.glow", "name": "Glow", "category": "战斗特效", "color": "#ffaa22", "startFrame": 29, "vfx": synthetic("lightning")["graph"],
                   "socketBinding": {"actorId": "walker", "boneName": "RightHand", "mode": "follow"}}],
        "audioClips": [{"id": "cue", "audioId": tone["id"], "url": tone["url"], "category": "sfx", "startFrame": 35}],
        "durationFrames": 140, "fps": 30, "camera": {"position": [4, 3, 5], "fov": 35},
    }


def test_export_by_scene_id_and_validation(sample):
    store, scene = sample
    server = create_compact_mcp(store)
    sid = scenes.save_scene(store, name="Walk", scene=scene)["id"]
    for target in ("godot", "unity", "unreal", "blender"):
        plays = target in native.TARGETS
        result = mcp(server, "scene", "export_bundle", scene_id=sid, params={"target": target})
        if not plays:
            # An engine without a player for effects gets none, and only when the request says so.
            assert not result["ok"] and result["error"]["details"]["code"] == "SCENE_INCOMPLETE"
            assert [e["id"] for e in result["error"]["details"]["effects"]] == ["glow"]
            result = mcp(server, "scene", "export_bundle", scene_id=sid, params={"target": target, "leaveOut": ["effects"]})
        assert result["ok"], result
        data = result["data"]
        assert data["counts"] == {"models": 1, "vfx": int(plays), "audio": 1}
        base = Path(data["bundleDir"])
        doc = json.loads(Path(data["manifestPath"]).read_text(encoding="utf-8"))
        assert doc["actors"][0]["clipName"] == "Run" and doc["camera"]["fov"] == 35
        assert doc["licence"] == data["licence"] == "commercial"
        assert doc["licenceUntil"] == data["licenceUntil"] == "perpetual"
        source = store.asset_path(scene["actors"][0]["assetId"]).read_bytes()
        if target == "unreal":
            # Unreal names clips its own way, so only the one that plays comes along.
            whole = read_glb_bytes(source)
            assert [a["name"] for a in whole.gltf["animations"]] == ["Walk", "Run"]
            whole.gltf["animations"] = whole.gltf["animations"][1:]
            assert doc["actors"][0]["clipIndex"] == 0
            source = write_glb_bytes(whole)
        assert_glb_matches_except_licence((base / doc["actors"][0]["bundlePath"]).read_bytes(), source, "commercial", "perpetual")
        assert doc["durationFrames"] == 140 and doc["audioClips"][0]["startFrame"] == 35
        for key in ("actors", "audioClips"):
            assert (base / doc[key][0]["bundlePath"]).is_file()
        assert [e["id"] for e in doc["vfxItems"]] == (["glow"] if plays else [])
        assert [e["id"] for e in doc["leftOut"].get("effects", [])] == ([] if plays else ["glow"])
        assert plays or any("Glow" in w for w in data["warnings"])
        if target == "godot":
            assert doc["delivery"] == "godot_project"
            assert Path(data["projectPath"]).is_file() and (base / "main.tscn").is_file()
        elif target == "unity":
            assert doc["delivery"] == "unity_scene_package"
            assert (base / "Assets" / "Editor" / "AssembleAssetStudioScene.cs").is_file()
            assert (base / "Assets" / "AssetStudio" / "StudioSceneTimeline.cs").is_file()
            # Unity imports only what lies in Assets, and the timeline plays the effect it names.
            for path in (doc["actors"][0]["bundlePath"], doc["audioClips"][0]["bundlePath"], doc["vfxItems"][0]["scene"]):
                assert path.startswith("Assets/") and (base / path).is_file()
            assert all((base / path).is_file() for path, _ in native.player("unity"))
        elif target == "unreal":
            assert doc["delivery"] == "unreal_scene_package"
            assert (base / "assemble_in_unreal.py").is_file() and (base / doc["vfxItems"][0]["scene"]).is_file()
            assert all((base / path).is_file() for path, _ in native.player("unreal"))
            assert any("assemble_in_unreal.py" in w and "Plugins/AssetStudioVfx" in w for w in data["warnings"])
            # Whoever cannot use the compiled player reads it here, not only when the editor asks to compile.
            assert all(note in data["warnings"] for note in native.compile_notes())
        elif target == "blender":
            assert doc["delivery"] == "blender_script"
            assert (base / "assemble_in_blender.py").is_file()
    for params in ({}, {"actors": [{"assetId": "glb-" + "f" * 64}]}, {"audioClips": [{"audioId": "missing"}]},
                   {"actors": scene["actors"], "items": [{"previewOnly": True}]}):
        result = mcp(server, "scene", "export_bundle", params=params)
        assert not result["ok"], result
    assert len(list((store.root / "exports/scenes").iterdir())) == 4


def test_a_scene_without_effects_brings_the_player_that_holds_its_clock(sample):
    store, scene = sample
    for target in ("unity", "unreal"):
        data = scene_director.export_scene_bundle(store, {**scene, "items": [], "name": "Quiet", "target": target})
        assert data["counts"]["vfx"] == 0
        assert all((Path(data["bundleDir"]) / path).is_file() for path, _ in native.player(target))


def test_animation_only_export_requires_concrete_character_binding(tmp_path):
    store = Store(tmp_path)
    clip = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]
    with pytest.raises(Problem) as err:
        scene_director.export_scene_bundle(
            store,
            {"name": "Walk", "target": "godot", "actors": [{"id": "walker", "assetId": clip["id"]}]},
        )
    assert err.value.status == 422
    assert err.value.code == "CHARACTER_BINDING_REQUIRED"
    assert len(store.list_assets()) == 1


def test_godot_4_scene_readback(sample):
    editor = discover_editor("godot", probe_version=False)
    if not editor["available"]:
        pytest.skip("Godot 4 is not installed")
    store, scene = sample
    package = scene_director.export_scene_bundle(store, {**scene, "name": "Walk", "target": "godot"})
    base = Path(package["bundleDir"])
    (base / "verify.gd").write_text('''extends SceneTree
func _initialize():
    call_deferred("check")

func check():
    var stage = load("res://main.tscn").instantiate()
    root.add_child(stage)
    stage.set_process(false)
    if stage.tracks.size() < 1 or stage.effects.size() < 1 or stage.bindings.size() < 1 or stage.cues.size() < 1:
        push_error("Unexpected stage counts: tracks=%d effects=%d bindings=%d cues=%d" % [
            stage.tracks.size(), stage.effects.size(), stage.bindings.size(), stage.cues.size()])
        quit(2)
        return
    for f in [12, 28, 29, 34, 35]:
        stage.play_at(f / 30.0)
        var row := {"frame": f, "animation": stage.tracks[0].player.current_animation,
            "time": stage.tracks[0].player.current_animation_position,
            "position": stage.actors.walker.position == Vector3(3, 1, 2),
            "camera": stage.camera.fov, "socket": stage.bindings[0].bone,
            "vfx": stage.effects[0].pivot.visible, "sound": stage.cues[0].audio.playing,
            "failures": stage.failures}
        print("CHECK=" + JSON.stringify(row))
    stage.cues[0].audio.stop()
    stage.queue_free()
    await create_timer(0.35).timeout
    quit()
''', encoding="utf-8")
    for args in (["--import"], ["--script", "res://verify.gd"]):
        run = subprocess.run(
            [editor["path"], "--headless", "--path", str(base), *args], timeout=90,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
        )
        assert run.returncode == 0 and "ERROR:" not in run.stdout, run.stdout
    rows = [json.loads(s[6:]) for s in run.stdout.splitlines() if s.startswith("CHECK=")]
    assert [r["frame"] for r in rows] == [12, 28, 29, 34, 35]
    for r in rows:
        assert r["failures"] == []
        assert r["animation"] == "Run" and r["position"] and r["camera"] == 35 and r["socket"] >= 0
        assert r["time"] == pytest.approx((r["frame"] - 12) / 30 * 0.8)
        assert r["vfx"] == (r["frame"] >= 29)
        assert r["sound"] == (r["frame"] >= 35)
