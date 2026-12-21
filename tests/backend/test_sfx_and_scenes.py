import asyncio
from fastapi.testclient import TestClient

from core_daemon import sfx_master
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store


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


def test_audio_generate_maps_descriptions_to_sound_classes(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_SFX_SOURCES", "recipe")
    store = Store(tmp_path)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        for prompt, cat, expected in [
            ("暗黑深渊召唤法阵咏唱", "sfx", "cast"),
            ("窗户玻璃碎裂", "sfx", "shatter"),
            ("骑士沉重的脚步", "sfx", "footstep"),
            ("暗黑地牢低沉风声", "ambient", "ambience"),
        ]:
            res = client.post("/audio/generate", json={"prompt": prompt, "category": cat, "durationSec": 3.0})
            assert res.status_code == 200, res.text
            clip = res.json()["audio"]
            assert clip["soundClass"] == expected and clip["archetype"] == expected
            assert len(clip["waveform"]) == 96 and clip["sampleRate"] == 48000
            wav_res = client.get(f"/audio/{clip['id']}/file")
            assert wav_res.status_code == 200 and wav_res.headers["content-type"] == "audio/wav"
            x, sr = sfx_master.read_wav(wav_res.content)
            assert sr == 48000 and len(x) > 1000
            if expected == "ambience":
                assert clip["loop"] and abs(clip["durationSec"] - 3.0) < 0.01

        unknown = client.post("/audio/generate", json={"prompt": "宇宙遐思", "category": "sfx"})
        assert unknown.status_code == 422 and unknown.json()["code"] == "SFX_UNKNOWN_TEXT"
        assert len(client.get("/audio").json()["audio"]) == 4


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
                    "kind": "vortex",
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
                    "reason": "匹配动作发力时刻",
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

        # The compact MCP surface offers the unified-scene and SFX operations as domain-tool actions.
        actions = _tool_actions(create_compact_mcp(store))
        for tool, expected in (
            ("sfx", {"synthesize", "list_library"}),
            ("scene", {"add_actor", "add_audio", "bind_vfx_socket", "save", "list_saved", "load"}),
            ("motion", {"retarget"}),
        ):
            assert expected.issubset(actions.get(tool, set())), f"{tool} is missing {expected - actions.get(tool, set())}"

        deleted = client.post(f"/scenes/{sc['id']}/delete")
        assert deleted.status_code == 200
        assert deleted.json()["ok"] is True
