"""Local, headless scene composition from IDs and detailed editor rows."""
import asyncio
import base64
import io
import json
from pathlib import Path
import wave

import pytest
from glb_fixture import sample_glb
from vfx_designs import planned, ramp, synthetic, textured

from core_daemon import media, scene_director, scenes, sfx_engine
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.scene_compose import compose_scene
from core_daemon.store import Problem, Store


@pytest.fixture
def library(tmp_path):
    store = Store(tmp_path / "studio")
    path = tmp_path / "signal.glb"
    path.write_bytes(sample_glb())
    model = store.import_path(path)
    data = io.BytesIO()
    with wave.open(data, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(44100)
        f.writeframes(b"\0\x01\0\xff" * 11025)
    audio = sfx_engine.import_audio(store, name="Tone", wav_base64=base64.b64encode(data.getvalue()).decode())
    return store, model, audio


def test_compose_offline_fresh_editable_scene(library):
    store, model, audio = library
    params = {"assetIds": [model["id"]] * 2, "vfxIds": ["forest_fireflies"], "audioIds": [audio["id"]]}
    result = compose_scene(store, params, name="萤火")
    scene = scenes.get_scene(store, result["sceneId"])["scene"]
    assert result["counts"] == {"models": 2, "vfx": 1, "audio": 1}
    assert json.loads(Path(result["scenePath"]).read_text(encoding="utf-8")) == scene
    left, right = scene["actors"]
    assert left["role"] == "prop" and left["name"] == model["name"]
    assert left["id"] != right["id"] and left["x"] < 0 < right["x"]
    # Signed out, a preset named by id cannot be opened: the item keeps the reference with the reason and nothing is
    # put in its place; the response says so.
    item = scene["items"][0]
    assert item["assetId"] == "forest_fireflies" and item["originPreset"] == "vfx.forest_fireflies" and item["vfx"] is None
    assert item["unavailable"]["code"] == "AUTH_REQUIRED"
    (note,) = result["effects"]
    assert (note["assetId"], note["status"], note["code"]) == ("forest_fireflies", "unavailable", "AUTH_REQUIRED")
    assert note["message"] in result["warnings"]
    cue = scene["audioClips"][0]
    assert cue["url"] == audio["url"] and cue["durationSec"] == audio["durationSec"] and cue["waveform"]
    with pytest.raises(Problem) as refused:   # compose always makes a new scene: an id to write to is refused, not dropped
        compose_scene(store, {"sceneId": result["sceneId"]}, asset_id=model["id"])
    assert refused.value.code == "UNKNOWN_FIELD" and refused.value.extra["fields"] == ["sceneId"]
    new = compose_scene(store, {}, asset_id=model["id"], audio_id=audio["id"])
    assert new["sceneId"] != result["sceneId"] and scenes.get_scene(store, result["sceneId"])["scene"] == scene


def test_compose_godot_with_timed_rows(library):
    store, model, audio = library
    result = compose_scene(store, {
        "target": "godot", "actors": [{"id": "marker", "assetId": model["id"], "x": 1.2}],
        "items": [{"id": "light", "assetId": "rune", "name": "light", "category": "战斗特效", "color": "#2ee6c5",
                   "vfx": synthetic("shield")["graph"], "startFrame": 20, "socketBinding": {"actorId": "marker", "boneName": "Root", "mode": "follow"}}],
        "audioClips": [{"audioId": audio["id"], "startFrame": 15, "volume": .55, "url": "invalid"}],
    })
    manifest = json.loads(Path(result["manifestPath"]).read_text(encoding="utf-8"))
    assert Path(result["projectPath"]).is_file() and Path(result["scriptPath"]).is_file()
    assert Path(result["bundleDir"], "main.tscn").is_file()
    assert manifest["actors"][0]["x"] == 1.2 and manifest["vfxItems"][0]["socketBinding"]["actorId"] == "marker"
    assert manifest["audioClips"][0]["url"] == audio["url"] and manifest["audioClips"][0]["startFrame"] == 15
    assert result["counts"] == {"models": 1, "vfx": 1, "audio": 1}
    assert result["effects"] == []
    for key, field in (("actors", "bundlePath"), ("vfxItems", "scene"), ("audioClips", "bundlePath")):
        assert Path(result["bundleDir"], manifest[key][0][field]).is_file()


def test_compose_rejects_bad_references_before_save(library):
    store, model, _ = library
    for params in ({}, {"assetIds": ["unknown"]}, {"audioIds": ["missing"], "assetIds": [model["id"]]},
                   {"vfxIds": "rune"}, {"assetIds": [model["id"]], "target": "bad"},
                   {"items": [{"assetId": "rune", "socketBinding": {"actorId": "missing"}}]},
                   {"actors": [{"assetId": model["id"], "clipIndex": 22}]},
                   {"assetIds": [model["id"]], "camera": {"preset": "drone_unknown"}},
                   {"audioClips": [{"audioId": _["id"], "category": "music"}]}):
        with pytest.raises(Problem):
            compose_scene(store, params)
    assert not scenes.list_scenes(store) and not list((store.root / "exports/scenes").glob("*"))


def test_mcp_compose_and_read_back_without_ui(library, monkeypatch):
    from core_daemon.vfx import api as effects

    # A fixed design-model answer: the composer's own effect comes from the model, never from the prompt text.
    monkeypatch.setattr(effects, "planned", lambda *a, **k: planned("lightning"))
    store, model, audio = library
    server = create_compact_mcp(store)

    def call(action, **kwargs):
        response = asyncio.run(server.call_tool("scene", {"action": action, **kwargs}))
        return response[1] if isinstance(response, tuple) else json.loads(response[0].text)

    result = call("compose", name="萤火", asset_id=model["id"], audio_id=audio["id"],
                  params={"vfxIds": ["forest_fireflies"], "target": "godot"})
    assert result["ok"], result
    data = result["data"]
    assert data["counts"] == {"models": 1, "vfx": 0, "audio": 1}  # the bundle: the unavailable effect stays in the scene
    assert Path(data["projectPath"]).is_file() and Path(data["manifestPath"]).is_file()
    saved = call("get_saved", scene_id=data["sceneId"])["data"]["scene"]
    assert saved["scene"] == json.loads(Path(data["scenePath"]).read_text(encoding="utf-8"))
    assert saved["name"] == "萤火" and saved["scene"]["items"][0]["assetId"] == "forest_fireflies"
    assert not call("compose", scene_id=data["sceneId"], asset_id=model["id"])["ok"]
    assert data["effects"][0]["status"] == "unavailable" and data["effects"][0]["code"] == "AUTH_REQUIRED"
    assert saved["scene"]["items"][0]["unavailable"]["code"] == "AUTH_REQUIRED"
    # A paid preset signed out is not an error either: the reference stays and is marked.
    paid = call("compose", params={"vfxIds": ["abyssal_ocean_bubbles"], "target": "godot"})
    assert paid["ok"] and paid["data"]["effects"][0]["status"] == "unavailable"
    # An effect described in words is designed by the design model: the scene holds that model's graph.
    chosen = call("compose", params={"items": [{"prompt": "一圈法阵"}], "target": "godot"})
    assert chosen["ok"] and chosen["data"]["counts"]["vfx"] == 1
    (item,) = json.loads(Path(chosen["data"]["scenePath"]).read_text(encoding="utf-8"))["items"]
    assert item["assetId"].startswith("designed.") and item["vfx"] == synthetic("lightning")["graph"]
    assert len(scenes.list_scenes(store)) == 3


def test_an_effect_in_words_gets_its_textures_or_the_design_comes_back(library, monkeypatch):
    from core_daemon.vfx import api as effects

    store, *_ = library
    plan = planned("lightning")
    plan["graph"] = textured("lightning")["graph"]
    layer = next(x for x in plan["graph"]["layers"] if (x.get("look") or {}).get("mask", {}).get("type") == "image")
    plan["graph"]["layers"].append({**layer, "id": "second", "look": {**layer["look"], "mask": {**layer["look"]["mask"], "texture": "star"}}})
    plan["graph"]["textures"] = {"ramp": {"prompt": "a grey ramp"}, "star": {"prompt": "a star"}}
    planning, asked, refused = [], [], ["a star"]
    monkeypatch.setattr(effects, "planned", lambda *a, **k: (planning.append(1), plan)[1])

    def draw(store, prompt, refs=(), **_):
        shows = next(text for text in ("a grey ramp", "a star") if text in prompt)
        asked.append(shows)
        if shows in refused:
            raise Problem(422, "no channel", code="IMAGE_GEN_NOT_CONFIGURED")
        return {"imageBytes": base64.b64decode(ramp().split(",")[1]), "source": "fixture"}

    monkeypatch.setattr(media, "configured_image", draw)
    with pytest.raises(Problem) as stopped:
        compose_scene(store, {"items": [{"prompt": "x"}]})
    assert stopped.value.code == "IMAGE_GEN_NOT_CONFIGURED" and stopped.value.extra["texture"] == "star" and not scenes.list_scenes(store)
    row = stopped.value.extra["row"]
    assert "textureId" in row["vfx"]["textures"]["ramp"] and row["vfx"]["textures"]["star"] == {"prompt": "a star"} and "base64" not in json.dumps(row)

    refused.clear()
    made = compose_scene(store, {"items": [{"prompt": "x"}]})
    (item,) = scenes.get_scene(store, made["sceneId"], reveal=True)["scene"]["items"]
    assert all(entry["url"].startswith("data:image/png") for entry in item["vfx"]["textures"].values())
    # The row of the error, completed, is placed without asking the model or drawing the first picture again.
    planning.clear(), asked.clear()
    row["vfx"]["textures"]["star"] = {key: item["vfx"]["textures"]["star"][key] for key in ("textureId", "prompt")}
    again = compose_scene(store, {"items": [row]})
    assert scenes.get_scene(store, again["sceneId"], reveal=True)["scene"]["items"][0]["vfx"] == item["vfx"] and not planning and not asked


def test_compose_and_export_reject_unknown_environment_and_quality(library):
    store, model, audio = library
    with pytest.raises(Problem) as exc_env:
        compose_scene(store, {"actors": [{"id": "a1", "assetId": model["id"]}], "environment": "dusk"})
    assert exc_env.value.status == 422 and exc_env.value.code == "SCENE_UNKNOWN_ENVIRONMENT"

    with pytest.raises(Problem) as exc_exp_env:
        scene_director.export_scene_bundle(store, {
            "target": "unity",
            "name": "Harbour",
            "environment": "cyber",
            "actors": [{"id": "a1", "assetId": model["id"]}],
        })
    assert exc_exp_env.value.status == 422 and exc_exp_env.value.code == "SCENE_UNKNOWN_ENVIRONMENT"

    with pytest.raises(Problem) as exc_q:
        scene_director.export_scene_bundle(store, {
            "target": "unity",
            "name": "Harbour",
            "actors": [{"id": "a1", "assetId": model["id"]}],
            "items": [{"id": "v1", "name": "Strike", "startFrame": 5,
                       "quality": "ultra", "vfx": synthetic("lightning")["graph"]}],
        })
    assert exc_q.value.status == 422
