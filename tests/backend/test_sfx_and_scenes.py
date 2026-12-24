import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from core_daemon import planner, sfx_engine, sfx_judge, sfx_layering, sfx_master
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow.graphs import sfx as sfx_graph


TOKEN = "t" * 32
HEADERS = {"Authorization": "Bearer " + TOKEN}


def _tool_actions(mcp) -> dict[str, set]:
    """Domain tool name -> the literals its `action` parameter accepts, as an MCP client would read them."""
    def literals(prop):
        found = set(prop.get("enum", [])) | ({prop["const"]} if "const" in prop else set())
        for branch in prop.get("anyOf", []):
            found |= literals(branch)
        return found

    return {t.name: literals(t.inputSchema["properties"]["action"]) for t in asyncio.run(mcp.list_tools())}


def test_audio_generate_explicit_and_planner_backed(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_SFX_SOURCES", "recipe")
    store = Store(tmp_path)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        for spec, cat in [
            ({"soundClass": "cast", "material": "arcane", "weight": "medium", "prompt": "spell"}, "sfx"),
            ({"soundClass": "shatter", "material": "glass", "weight": "medium", "prompt": "glass"}, "sfx"),
            ({"soundClass": "footstep", "material": "stone", "weight": "heavy", "prompt": "step"}, "sfx"),
            ({"soundClass": "ambience", "material": "wind", "weight": "medium", "prompt": "wind"}, "ambient"),
        ]:
            res = client.post("/audio/generate", json={**spec, "category": cat, "durationSec": 3.0})
            assert res.status_code == 200, res.text
            clip = res.json()["audio"]
            assert clip["soundClass"] == spec["soundClass"] and clip["archetype"] == spec["soundClass"]
            assert len(clip["waveform"]) == 96 and clip["sampleRate"] == 48000
            wav_res = client.get(f"/audio/{clip['id']}/file")
            assert wav_res.status_code == 200 and wav_res.headers["content-type"] == "audio/wav"
            x, sr = sfx_master.read_wav(wav_res.content)
            assert sr == 48000 and len(x) > 1000
            if spec["soundClass"] == "ambience":
                assert clip["loop"] and abs(clip["durationSec"] - 3.0) < 0.01

        # Missing material or weight with explicit soundClass fails 422.
        missing_mat = client.post("/audio/generate", json={"soundClass": "footstep", "weight": "heavy"})
        assert missing_mat.status_code == 422 and missing_mat.json()["code"] == "SFX_UNKNOWN_MATERIAL"

        # Free-text without soundClass calls planner.plan_sound; unavailable planner returns 503.
        monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
        unavail = client.post("/audio/generate", json={"prompt": "some sound", "category": "sfx"})
        assert unavail.status_code == 503

        # With planner mocked, free-text produces the planner's structured sound spec regardless of prompt wording.
        monkeypatch.setattr(
            planner,
            "plan_sound",
            lambda prompt, **kw: {"soundClass": "pickup", "material": "coin", "weight": "light"},
        )
        planned = client.post("/audio/generate", json={"prompt": "anything at all", "category": "sfx"})
        assert planned.status_code == 200 and planned.json()["audio"]["soundClass"] == "pickup"
        assert len(client.get("/audio").json()["audio"]) == 5


@pytest.mark.parametrize("source, env, code, says", [
    ("library", {}, "SFX_NO_SOURCE", sfx_layering.LIBRARY_ENV),
    (None, {sfx_engine.SOURCES_ENV: ""}, "SFX_NO_SOURCE", "WAV"),
    (None, {sfx_engine.SOURCES_ENV: "recipe, recipes"}, "SFX_SOURCES_CONFIG", "recipes"),
    (None, {sfx_judge.MODE_ENV: "model"}, "SFX_JUDGE_FAILED", "Gemini"),
])
def test_a_sound_is_planned_only_when_it_can_be_made_and_heard_here(tmp_path, monkeypatch, source, env, code, says):
    """Everything that would stop the sound after the plan is found before the model is asked for one."""
    for name in (sfx_engine.SOURCES_ENV, sfx_judge.MODE_ENV, sfx_layering.LIBRARY_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sfx_judge.vfx_model, "active", lambda _store: {"protocol": "openai"})
    monkeypatch.setattr(planner, "plan_sound", lambda *a, **k: pytest.fail("planned"))
    store = Store(tmp_path)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        for route in ("/production/sfx/synthesize", *(() if source else ("/audio/generate",))):
            res = client.post(route, json={"prompt": "a step", **({"source": source} if source else {})})
            assert res.status_code == 503 and res.json()["code"] == code and says in res.json()["detail"], (route, res.text)
    said = asyncio.run(create_compact_mcp(store).call_tool("sfx", {"action": "synthesize", "prompt": "a step", **({"source": source} if source else {})}))
    error = json.loads((said[0] if isinstance(said, tuple) else said)[0].text)["error"]
    assert error["details"]["code"] == code and says in error["message"]
    with pytest.raises(Problem) as refused:
        sfx_graph.prepare(store, {"prompt": "a step", "source": source})
    assert refused.value.code == code and says in str(refused.value)


def test_an_unknown_name_in_the_list_of_sources_is_said_where_they_are_listed(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx_engine.SOURCES_ENV, "recipe,procedural")
    with TestClient(create_app(Store(tmp_path), TOKEN), headers=HEADERS) as client:  # the daemon starts all the same
        for route in ("/production/sfx/classes", "/production/sfx/status"):
            res = client.get(route)
            assert res.status_code == 503 and res.json()["code"] == "SFX_SOURCES_CONFIG"
            assert all(name in res.json()["detail"] for name in (sfx_engine.SOURCES_ENV, "procedural", "recipe, layered"))
        assert client.get("/production/sfx/library").status_code == 200
        monkeypatch.setenv(sfx_engine.SOURCES_ENV, "")
        assert client.get("/production/sfx/status").json()["sources"] == []


@pytest.mark.parametrize("name, value, says", [(sfx_judge.MODE_ENV, "model", "Gemini"), (sfx_engine.SOURCES_ENV, "recipes", "recipes")])
def test_a_scene_edit_is_not_planned_while_its_sounds_could_not_be_made(tmp_path, monkeypatch, name, value, says):
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(sfx_judge.vfx_model, "active", lambda _store: {"protocol": "openai"})
    monkeypatch.setattr(planner, "plan_scene_edit", lambda *a, **k: pytest.fail("planned"))
    with TestClient(create_app(Store(tmp_path), TOKEN), headers=HEADERS) as client:
        res = client.post("/production/scene/ai-frame-edit", json={"instruction": "a blade passes", "frame": 3, "durationFrames": 60, "items": []})
        assert res.status_code == 503 and says in res.json()["detail"]


@pytest.mark.parametrize("cause", [Problem(503, "the judge gave no answer", code="SFX_JUDGE_FAILED"), OSError("disk full")])
def test_a_planned_scene_edit_comes_back_when_its_sound_fails(tmp_path, monkeypatch, cause):
    """Sent again with the plan, the edit is not planned once more: that could give another one."""
    planned = []
    monkeypatch.delenv(sfx_judge.MODE_ENV, raising=False)
    monkeypatch.setattr(planner, "plan_scene_edit", lambda *a, **k: planned.append(1) or [
        {"targetId": "hero", "field": "speed", "op": "set", "value": 2},
        {"addSound": {"soundClass": "swing", "material": "blade", "weight": "light", "name": "Whoosh", "frame": 3}}])
    synthesize = sfx_engine.synthesize
    broken = lambda *a, **k: (_ for _ in ()).throw(cause)  # noqa: E731
    scene = {"instruction": "faster, and a blade passes", "frame": 3, "durationFrames": 60, "actors": [{"id": "hero", "assetId": "m", "role": "prop"}]}
    store = Store(tmp_path)

    def right(edit):
        return edit["actorPatches"] == [{"id": "hero", "speed": 2.0}] and [row["name"] for row in edit["audioToAdd"]] == ["Whoosh"]

    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        monkeypatch.setattr(sfx_engine, "synthesize", broken)
        refused = client.post("/production/scene/ai-frame-edit", json=scene)
        assert refused.status_code == (503 if isinstance(cause, Problem) else 500) and str(cause) in refused.json()["detail"]
        assert refused.json().get("code") == getattr(cause, "code", None)
        again = client.post("/production/scene/ai-frame-edit", json={**scene, "patches": refused.json()["patches"]})
        assert again.json()["patches"] == refused.json()["patches"]  # it failed once more
        monkeypatch.setattr(sfx_engine, "synthesize", synthesize)
        done = client.post("/production/scene/ai-frame-edit", json={**scene, "patches": again.json()["patches"]})
        assert done.status_code == 200 and right(done.json()) and len(planned) == 1

    server = create_compact_mcp(store)

    def call(action, params):
        answer = asyncio.run(server.call_tool("scene", {"action": action, "params": params}))
        return answer[1] if isinstance(answer, tuple) else json.loads(answer[0].text)

    monkeypatch.setattr(sfx_engine, "synthesize", broken)
    refused = call("ai_frame_edit", scene)
    monkeypatch.setattr(sfx_engine, "synthesize", synthesize)
    done = call("apply_patches", {**scene, "patches": refused["error"]["details"]["patches"]})
    assert right(done["data"]) and len(planned) == 2


def test_unified_scene_save_load_delete_and_mcp_tools(tmp_path):
    store = Store(tmp_path)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        scene_payload = {
            "name": "暗黑召唤师祭坛",
            "actors": [
                {
                    "id": "actor-summoner",
                    "assetId": "asset-1",
                    "name": "暗黑召唤师",
                    "role": "character",
                    "x": 0, "y": 0, "z": 0,
                    "rotation": 0, "scale": 1, "visible": True,
                    "clipIndex": 0, "startFrame": 0, "speed": 1, "loop": True,
                }
            ],
            "items": [
                {
                    "id": "vfx-1",
                    "assetId": "vortex",
                    "name": "枯萎旋涡",
                    "color": "#7b35d9",
                    "socketBinding": {
                        "actorId": "actor-summoner",
                        "boneName": "RightHand",
                        "mode": "follow",
                    },
                    "x": 0, "y": 0, "z": 0,
                    "scale": 1, "intensity": 1.2, "startFrame": 24,
                    "visible": True, "rotation": 0,
                }
            ],
            "audioClips": [
                {
                    "id": "sfx-1",
                    "audioId": "abcd1234abcd1234",
                    "name": "深渊召唤咏唱",
                    "url": "/__studio/api/audio/abcd1234abcd1234/file",
                    "startFrame": 12, "durationSec": 2.4, "volume": 0.85,
                    "muted": False, "category": "sfx", "waveform": [0.2, 0.8, 0.5],
                }
            ],
            "audioCues": [
                {
                    "id": "cue-1",
                    "startFrame": 36,
                    "soundClass": "land",
                    "material": "stone",
                    "weight": "heavy",
                    "name": "暗黑召唤师·落地",
                    "reason": "显式声音配置",
                    "unfilledReason": "no_source",
                }
            ],
        }
        saved = client.post(
            "/scenes",
            json={"name": "暗黑召唤师祭坛", "description": "地编+召唤师+技能+音效", "scene": scene_payload},
        )
        assert saved.status_code == 200, saved.text
        sc = saved.json()["scene"]
        assert sc["actorCount"] == 1
        assert sc["vfxCount"] == 1
        assert sc["audioCount"] == 1

        listed = client.get("/scenes")
        assert listed.status_code == 200
        assert any(row["id"] == sc["id"] for row in listed.json()["scenes"])

        fetched = client.get(f"/scenes/{sc['id']}")
        assert fetched.status_code == 200
        loaded_scene = fetched.json()["scene"]["scene"]
        assert loaded_scene["items"][0]["socketBinding"]["boneName"] == "RightHand"
        assert loaded_scene["audioCues"][0]["id"] == "cue-1"
        assert loaded_scene["audioCues"][0]["startFrame"] == 36
        assert loaded_scene["audioCues"][0]["soundClass"] == "land"

        # The compact MCP surface offers the unified-scene (including direct apply_patches) and SFX actions.
        actions = _tool_actions(create_compact_mcp(store))
        for tool, expected in (
            ("sfx", {"synthesize", "list_library"}),
            ("scene", {"add_actor", "add_audio", "bind_vfx_socket", "save", "list_saved", "load", "apply_patches"}),
            ("motion", {"retarget"}),
        ):
            assert expected.issubset(actions.get(tool, set())), f"{tool} is missing {expected - actions.get(tool, set())}"

        deleted = client.post(f"/scenes/{sc['id']}/delete")
        assert deleted.status_code == 200
        assert deleted.json()["ok"] is True


def test_mcp_sfx_and_scene_reject_silent_fallback_inputs(tmp_path):
    import asyncio
    import base64
    import io
    import wave

    store = Store(tmp_path / "data")
    server = create_compact_mcp(store)

    async def _call(tool: str, args: dict):
        res = await server.call_tool(tool, args)
        return res[1] if isinstance(res, tuple) else json.loads(res[0].text)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\0\x01\0\xff" * 4000)
    wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Invalid category on sfx import_audio must fail instead of silently defaulting to "sfx".
    bad_cat = asyncio.run(_call("sfx", {"action": "import_audio", "category": "music", "params": {"wavBase64": wav_b64}}))
    assert bad_cat["ok"] is False

    # scene add_actor must reject missing/invalid role instead of defaulting to "character".
    bad_role = asyncio.run(_call("scene", {"action": "add_actor", "asset_id": "missing-id", "params": {}}))
    assert bad_role["ok"] is False and "role" in bad_role["error"]["message"]

    # scene bind_vfx_socket must require explicit boneName and valid mode instead of defaulting to "RightHand".
    bad_bone = asyncio.run(_call("scene", {"action": "bind_vfx_socket", "item_id": "v1", "params": {"actorId": "a1"}}))
    assert bad_bone["ok"] is False and "boneName" in bad_bone["error"]["message"]
    bad_mode = asyncio.run(_call("scene", {"action": "bind_vfx_socket", "item_id": "v1", "params": {"actorId": "a1", "boneName": "Spine", "mode": "snap"}}))
    assert bad_mode["ok"] is False and "mode" in bad_mode["error"]["message"]

    # scene set_environment and set_camera must reject unknown presets/aliases instead of defaulting.
    bad_env = asyncio.run(_call("scene", {"action": "set_environment", "params": {"environment": "dusk"}}))
    assert bad_env["ok"] is False
    bad_cam = asyncio.run(_call("scene", {"action": "set_camera", "params": {"preset": "hero"}}))
    assert bad_cam["ok"] is False
