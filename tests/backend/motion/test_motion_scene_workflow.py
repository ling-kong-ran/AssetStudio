"""Regression checks on delivered animation data and targeted edits."""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from core_daemon import motion_edit, scene_director
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from scene_fixtures import shown


def mcp(server, tool, action, **params):
    response = asyncio.run(server.call_tool(tool, {"action": action, **params}))
    return response[1] if isinstance(response, tuple) else json.loads(response[0].text)


def test_an_agent_takes_two_presets_and_puts_them_one_after_another(tmp_path):
    store = Store(tmp_path)
    server = create_compact_mcp(store)

    def analysis(result):
        assert result["ok"], result
        ident = result["data"]["asset"]["id"]
        return ident, motion_edit.analyze_motion_clip(store.asset_path(ident), store=store, asset_id=ident)

    walk, first = analysis(mcp(server, "motion", "generate_preset", preset_id="walk_cycle"))
    punch, second = analysis(mcp(server, "motion", "generate_preset", preset_id="punch_jab"))
    _, both = analysis(mcp(server, "motion", "sequence", name="WalkThenPunch",
                           items=[{"assetId": walk, "blendFrames": 8}, {"assetId": punch, "blendFrames": 8}]))
    assert [one["frameCount"] for one in (first, second, both)] == [41, 27, 41 + 27 - 8]
    assert all(sum(bool(joint["canonical"]) for joint in one["joints"]) == 52 for one in (first, second, both))


def test_the_demo_walk_is_shown_on_the_body_the_caller_names(tmp_path):
    store = Store(tmp_path)
    with TestClient(create_app(store, "t" * 32), headers={"Authorization": "Bearer " + "t" * 32}) as api:
        route = "/production/motion/preview/sample-walk-cycle"
        assert api.get(route).status_code == 422
        shown = api.get(route + "?mannequin=female")
    assert shown.status_code == 200 and shown.content[:4] == b"glTF" and not store.list_assets()


def test_director_changes_only_identified_objects(tmp_path, monkeypatch):
    store = Store(tmp_path)
    scene = {
        "frames": 180,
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

    # Unknown target id, field, op, out-of-range values, bad color, or a missing length -> error.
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

    # A missing length is an error (no 180-frame default).
    with pytest.raises(Problem) as bad_dur:
        scene_director.apply_scene_frame_patches({**scene, "frames": None}, 36, [
            {"targetId": "glow2", "field": "scale", "op": "set", "value": 1.2},
        ], store=store)
    assert bad_dur.value.code == "SCENE_BAD_DURATION"

    # A request in words needs a model; without one it is an error, nothing is guessed from the words.
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    with pytest.raises(Problem, match="需要已连接的模型"):
        scene_director.ai_edit_scene_frame(store, {**scene, "at": 36, "instruction": "make glow2 brighter", "pictures": shown(36)})

    # A model that would only read the rows cannot know what a remark about a picture means.
    for pictures in ({}, {"pictures": []}, {"pictures": [{"frame": 36}]}, {"pictures": shown(36)[0]}):
        with pytest.raises(Problem) as blind:
            scene_director.ai_edit_scene_frame(store, {**scene, "at": 36, "instruction": "make glow2 brighter", **pictures})
        assert blind.value.code == "SCENE_EDIT_PICTURES"

    # Counterexample: with a fixed answer of the model, renaming a row or rewording the instruction gives the exact same patch result.
    fixed_patches = [{"targetId": "glow2", "field": "scale", "op": "set", "value": 1.5}]
    monkeypatch.setattr(scene_director, "plan_scene_edit", lambda *a, **kw: list(fixed_patches))
    out_a = scene_director.ai_edit_scene_frame(store, {**scene, "frame": 36, "instruction": "make it bigger", "pictures": shown(36)})
    renamed_scene = {**scene, "items": [scene["items"][0], {**scene["items"][1], "name": "UnrelatedLabel"}]}
    out_b = scene_director.ai_edit_scene_frame(store, {**renamed_scene, "frame": 36, "instruction": "do not touch anything", "pictures": shown(36)})
    assert out_a["vfxPatches"] == out_b["vfxPatches"] == [{"id": "glow2", "scale": 1.5}]

    # A different answer changes the patch result.
    monkeypatch.setattr(
        scene_director,
        "plan_scene_edit",
        lambda *a, **kw: [{"targetId": "glow1", "field": "intensity", "op": "set", "value": 0.4}],
    )
    out_c = scene_director.ai_edit_scene_frame(store, {**scene, "frame": 36, "instruction": "make it bigger", "pictures": shown(36)})
    assert out_c["vfxPatches"] == [{"id": "glow1", "intensity": 0.4}]

    # MCP direct structured apply_patches action works without asking a model.
    server = create_compact_mcp(store)
    mcp_res = mcp(server, "scene", "apply_patches", frame=36, params={
        **scene,
        "patches": [{"targetId": "bell", "field": "muted", "op": "set", "value": True}],
    })
    assert mcp_res["ok"] and mcp_res["data"]["audioPatches"] == [{"id": "bell", "muted": True}]
