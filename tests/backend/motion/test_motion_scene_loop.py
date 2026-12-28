"""A clip's own playback mark at insertion into a scene and delivery to an engine."""
import asyncio
import json

import numpy as np
import pytest
from engine_clips import STANDARD, engine_clip, engine_character
from fastapi.testclient import TestClient
from motion_fixtures import asset_of
from places import ROOT

from core_daemon import mcp_compact, motion_doc, motion_edit, motion_export, motion_library, production, publish, scene_compose, scenes
from core_daemon.api import create_app
from core_daemon.store import Problem, Store, inspect_glb_document

TOKEN = "motion-scene-settings-token-0123456789"


@pytest.fixture
def studio(tmp_path):
    store = Store(tmp_path / "studio")
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as api:
        yield store, api


def inserted(store, actors):
    saved = scene_compose.compose_scene(store, {"actors": actors})
    return scenes.get_scene(store, saved["sceneId"])["scene"]["actors"]


def test_trimming_and_binding_use_the_same_marks_in_the_editor_and_tool(tmp_path):
    store = Store(tmp_path / "studio")
    doc = motion_edit._load_glb(engine_clip("original", times=[0, 1], hips=[[0, 0, 0], [0, 0, 2]]))
    first = doc.gltf["animations"][0]
    first["extras"] = {"loop": False, "custom": "keep"}
    doc.gltf["animations"].append({**first, "name": "second", "extras": {"loop": True, "custom": "other"}})
    source = store.import_bytes(motion_edit._dump_glb(doc), "src.glb", skeleton_standard=STANDARD)["id"]
    target = store.import_bytes(engine_character(), "model.glb", skeleton_standard=STANDARD)["id"]
    server = mcp_compact.create_compact_mcp(store)

    def call(action, params, **kw):
        reply = asyncio.run(server.call_tool("motion", {"action": action, "asset_id": source, "params": params, **kw}))
        return reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)

    def marks(ident):
        result = motion_edit._load_glb(store.asset_path(ident))
        return [(motion_doc.asset_loop(store, ident, i), clip.get("extras", {}).get("custom"))
                for i, clip in enumerate(result.gltf["animations"])]

    assert not call("trim_loop", {"endFrame": 8})["ok"]
    assert not call("trim_loop", {"clipIndex": 1, "loopBlendFrames": -1})["ok"]
    assert not call("trim_loop", {"clipIndex": 1, "endFrame": 8, "loopBlendFrames": 9})["ok"]
    assert not call("trim_loop", {"clipIndex": 1, "endFrame": 8, "replaceSource": True})["ok"]
    assert not call("retarget", {"loopBlendFrames": 1.5}, target_model_id=target)["ok"]
    assert not call("sequence", {}, items=[{"assetId": source}])["ok"]
    for frames in (0, 9):
        params = {"clipIndex": 1, "startFrame": 3, "endFrame": 13}
        if frames:
            params.update(loopBlendFrames=frames, preserveRootMotion=True)
        ident = call("trim_loop", params)["data"]["asset"]["id"]
        assert marks(ident) == [(False, "keep"), (bool(frames), "other")]
        assert store.operation(ident)["loopBlendFrames"] == frames
        direct = production.trim_motion_asset(store, source, production.MotionTrimRequest(**params))
        assert ident == direct["id"]
        clip = motion_edit._SampledClip(motion_edit._load_glb(store.asset_path(ident)), 1, 30, skeleton_standard=STANDARD)
        z = clip.track(clip.rig["hips"], "translation")[:, 2]
        np.testing.assert_allclose(z, np.arange(3, 14) / 15, atol=1e-6)
        bound = call("retarget", {"loopBlendFrames": frames}, target_model_id=target)["data"]["asset"]["id"]
        assert marks(bound) == [(bool(frames), None)]
        assert store.operation(bound)["loop"] is bool(frames)
        # Pick a clip whose old mark disagrees with the new sequence.
        piece = [{"assetId": source, "clipIndex": 0 if frames else 1}]
        seq = call("sequence", {"loopBlendFrames": frames}, items=piece)["data"]["asset"]["id"]
        assert marks(seq) == [(bool(frames), "keep" if frames else "other")]
    assert marks(source) == [(False, "keep"), (True, "other")]


def test_packing_a_marked_short_motion_does_not_request_an_unwanted_crossfade(tmp_path):
    store = Store(tmp_path / "studio")
    data = engine_clip(times=[0, .1], turns={"LeftUpperArm": [(0, 0, 0), (0, 45, 0)]})
    src = motion_edit._load_glb(data)
    src.gltf["animations"][0]["extras"] = {"loop": True}
    marked = motion_edit._dump_glb(src)
    source = store.import_bytes(marked, "short.glb", skeleton_standard=STANDARD)["id"]
    body = store.import_bytes(engine_character(), "model.glb", skeleton_standard=STANDARD)["id"]
    pack = motion_library.pack_clips_into_glb(store, body, [{"assetId": source, "name": "a"}])["asset"]["id"]
    assert motion_doc.asset_loop(store, pack) is True
    doc = motion_edit._load_glb(store.asset_path(pack))
    assert doc.gltf["animations"][0]["extras"]["loop"] is True
    clip = motion_edit._SampledClip(doc, 0, 30, skeleton_standard=STANDARD)
    q = clip.track(clip.rig["left_upper_arm"], "rotation")
    assert abs(q[0] @ q[-1]) < .99


@pytest.mark.parametrize("bind", [False, True])
def test_standalone_glbs_keep_single_and_packed_playback_marks_without_the_library(tmp_path, bind):
    store = Store(tmp_path / "studio")
    ids = []
    for name, operation, mark in [("Loop", {"loop": False}, None), ("Once", {}, True), ("Unknown", {}, None)]:
        doc = motion_edit._load_glb(engine_clip(name, times=[0, .5], hips=[[0, 0, 0], [.1, 0, .4]]))
        if mark is not None:
            doc.gltf["animations"][0]["extras"] = {"loop": mark}
        entry = store.import_bytes(motion_edit._dump_glb(doc), f"{name}.glb", operation=operation, skeleton_standard=STANDARD)
        ids.append(entry["id"])
    target = store.import_bytes(engine_character(), "model.glb", skeleton_standard=STANDARD)["id"] if bind else None
    for count in (1, 3):
        package = motion_export.export_motion_package(store, motion_ids=ids[:count], fmt="glb", model_id=target,
                                                      fps=30, root_motion_mode="root_motion")
        delivered = motion_export.resolve_export_file(store, package["token"], package["filename"])
        clips = inspect_glb_document(delivered)["animations"]
        assert [motion_doc.clip_loop(clip, None) for clip in clips] == [False, True, None][:count]
        for index in range(count):
            clip = motion_edit._SampledClip(motion_edit._load_glb(delivered), index, 30, skeleton_standard=STANDARD)
            path = clip.world()[clip.rig["hips"]][:, :3, 3]
            np.testing.assert_allclose((path[-1] - path[0])[[0, 2]], [.1, .4], atol=1e-6)


def test_binding_a_one_shot_keeps_its_final_pose_and_scene_setting(studio):
    store, client = studio
    motion = motion_library.generate_preset_motion(store, "arc_bound")["asset"]["id"]
    body = store.import_path(ROOT / "bridges" / "mannequins" / "female_mannequin.glb",
                             category="rigged_char", skeleton_standard="assetstudio_mannequin")["id"]
    preview = client.get(f"/production/motion/preview/{motion}", params={"modelId": body})
    assert preview.status_code == 200
    saved = asset_of(client, client.post(f"/production/motion/retarget/{motion}", json={
        "modelId": body, "alignRestPose": True, "groundFeet": True, "loopBlendFrames": 0, "antiClip": True}))["id"]
    assert store.operation(saved)["loop"] is False
    poses = []
    for data in (preview.content, store.read_asset_bytes(saved)):
        clip = motion_edit._SampledClip(motion_edit._load_glb(data), 0, 30, skeleton_standard="assetstudio_mannequin")
        poses.append(clip.world()[clip.rig["hips"]][:, :3, 3])
    assert np.linalg.norm(poses[1][-1] - poses[1][0]) > 1
    np.testing.assert_allclose(*poses, atol=1e-6)
    for ident in (motion, saved):
        assert client.get(f"/production/motion/playback/{ident}").json() == {"loop": False, "hasMesh": ident == saved}
    rows = inserted(store, [{"assetId": saved}, {"assetId": saved, "loop": True}])
    assert [actor["loop"] for actor in rows] == [False, True]


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0)])
def test_packed_marks_and_unmarked_clips_follow_their_explicit_sources(studio, order):
    store, client = studio
    doc = motion_edit._load_glb(motion_edit.retarget_motion(
        engine_clip(), engine_character(), source_skeleton_standard=STANDARD, target_skeleton_standard=STANDARD))
    base = doc.gltf["animations"][0]
    # Distracting names do not select a playback mode. Only the pack's exact identifiers can refer to its settings.
    clips = [{"name": "Idle_Loop", "extras": {"loop": False}}, {"name": "once"},
             {"name": "A", "extras": {"loop": True}}, {"name": "a", "extras": {"loop": True}}]
    doc.gltf["animations"] = [{**base, **clips[i]} for i in order]
    op = {"kind": "pack_multiclip", "clipLoops": {"A": False}}
    ident = store.import_bytes(motion_edit._dump_glb(doc), "Repeat.glb", operation=op)["id"]
    marked = publish._collect_clip_loop_metadata(store.asset_path(ident), op)
    assert marked == {"Idle_Loop": {"loop": False}, "A": {"loop": False}, "a": {"loop": True}}
    expected = [[False, True, False, True][i] for i in order]
    url = f"/production/motion/playback/{ident}"
    assert [client.get(url, params={"clipIndex": i}).json()["loop"] for i in range(4)] == expected
    assert client.get(url, params={"clipIndex": 4}).status_code == 422
    added = inserted(store, [{"assetId": ident, "clipIndex": i} for i in range(4)])
    assert [actor["loop"] for actor in added] == expected


def test_the_scene_tool_keeps_an_explicit_choice_and_rejects_invalid_types(tmp_path, monkeypatch):
    store = Store(tmp_path / "studio")

    def actor(name, loop):
        data = motion_edit.retarget_motion(engine_clip(name), engine_character(),
                                           source_skeleton_standard=STANDARD, target_skeleton_standard=STANDARD)
        return store.import_bytes(data, f"{name}.glb", operation={"loop": loop})["id"]

    one, every = actor("run_loop", False), actor("stop", True)
    bare = store.import_bytes(engine_clip("run_loop"), "loop.glb", operation={"loop": False})["id"]
    assert scene_compose.initial_playback(store, bare, 0) == {"loop": False, "hasMesh": False}
    with pytest.raises(Problem) as exc:
        inserted(store, [{"assetId": bare, "loop": True}])
    assert exc.value.code == "CHARACTER_BINDING_REQUIRED"
    calls = []

    async def placed(store, command, **options):
        calls.append(command)
        return {"status": "done", "result": {"ok": True}}

    monkeypatch.setattr(mcp_compact, "run_command", placed)
    server = mcp_compact.create_compact_mcp(store)

    def add(ident, **params):
        response = asyncio.run(server.call_tool("scene", {"action": "add_actor", "asset_id": ident,
                                                          "params": {"role": "character", **params}}))
        return (response[1] if isinstance(response, tuple) else json.loads(response[0].text))["ok"]

    assert add(one) and add(every) and add(one, loop=True) and add(every, loop=False)
    assert not add(one, loop="false") and not add(one, clipIndex=2) and not add(one, clipIndex=.5)
    assert not add(one, clipIndex=1, loop=True) and not add(bare) and not add(bare, loop=False)
    assert [call["actor"]["loop"] for call in calls] == [False, True, True, False]
