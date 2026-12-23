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


def _drawn_design(*names, gas=None):
    """A planned design with that many textures that are only described, and a gas simulated from numbers."""
    plan = planned("lightning")
    graph = textured("lightning")["graph"]
    layer = next(x for x in graph["layers"] if (x.get("look") or {}).get("mask", {}).get("type") == "image")
    layer["look"]["mask"]["texture"] = names[0]
    graph["layers"] += [{**layer, "id": f"extra_{name}", "look": {**layer["look"], "mask": {**layer["look"]["mask"], "texture": name}}}
                        for name in names[1:]]
    graph["textures"] = {name: {"prompt": f"picture of {name}"} for name in names}
    if gas:
        phase = graph["design"]["phases"][0]
        graph["layers"].append(dict(id="steam", name="steam", kind="volume", phase=phase["id"], marker=None, start=0, length=min(30, phase["frames"]),
                                    position=[0, 1.5, 0], size=[2, 3, 2], field=gas, detail=0, detailScale=1, drift=[0, 0, 0],
                                    scattering=dict(color=[[0, "#dfe8ee"]], density=2)))
    return {**plan, "graph": graph}


def bound(point, actor="hero"):
    return {"point": point, "actorId": actor, "boneName": "Root"}


@pytest.fixture
def studio(library, monkeypatch):
    """A design model and an image provider that note what they were asked; `refused` prompts are not drawn."""
    from types import SimpleNamespace

    from core_daemon import ai_keys
    from core_daemon.vfx import api as effects

    seen = SimpleNamespace(store=library[0], designs={}, planned=[], names=[], drawn=[], refused={}, said={}, channel={"protocol": "openai"})

    def plan(store, *, prompt, category, color, points, markers):
        seen.planned.append(prompt)
        seen.names.append((points, markers))
        return {**seen.designs[prompt], **({"category": category} if category else {}), **({"color": color} if color else {})}

    def draw(store, prompt, refs=(), **_):
        shows = prompt.split("picture of ")[1].split()[0].strip('".,;}')
        seen.drawn.append(shows)
        if shows in seen.refused:
            raise seen.refused[shows]
        return {"imageBytes": base64.b64decode(ramp().split(",")[1]), "source": "fixture", **seen.said}

    monkeypatch.setattr(effects, "planned", plan)
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: seen.channel)
    monkeypatch.setattr(media, "configured_image", draw)
    return seen


@pytest.mark.parametrize("cause", [Problem(422, "refused", code="REFUSED"), TimeoutError("cut off")])
def test_an_effect_in_words_gets_its_textures_or_everything_made_so_far_comes_back(studio, cause):
    studio.designs = {"first": _drawn_design("ring"), "second": _drawn_design("star", "dust")}
    studio.refused["dust"] = cause
    asked = [{"prompt": "first", "x": 2, "startFrame": 7}, {"id": "mine", "prompt": "second", "color": "#112233", "quality": "low"}]
    with pytest.raises(Problem) as stopped:
        compose_scene(studio.store, {"items": asked, "vfxIds": ["forest_fireflies"]})
    assert stopped.value.extra["texture"] == "dust" and str(cause) in str(stopped.value) and not scenes.list_scenes(studio.store)
    assert asked[0] == {"prompt": "first", "x": 2, "startFrame": 7}, "the request itself is left alone"
    back = json.loads(json.dumps(stopped.value.extra["items"]))
    assert [row["name"] for row in back] == [studio.designs[k]["name"] for k in ("first", "second")] and "base64" not in json.dumps(back)
    assert (back[0]["x"], back[0]["startFrame"], back[1]["id"], back[1]["color"], back[1]["quality"]) == (2, 7, "mine", "#112233", "low")
    assert "textureId" in back[0]["vfx"]["textures"]["ring"] and back[1]["vfx"]["textures"]["dust"] == {"prompt": "picture of dust"}

    # Sent again as it came back, only what is missing is made.
    studio.refused.clear(), studio.planned.clear(), studio.drawn.clear()
    made = compose_scene(studio.store, {"items": back, "vfxIds": ["forest_fireflies"]})
    items = scenes.get_scene(studio.store, made["sceneId"], reveal=True)["scene"]["items"]
    assert not studio.planned and studio.drawn == ["dust"] and len(items) == 3
    assert all(entry["url"].startswith("data:image/png") for item in items[:2] for entry in item["vfx"]["textures"].values())
    assert (items[0]["x"], items[0]["startFrame"], items[1]["color"], items[1]["quality"]) == (2, 7, "#112233", "low")


def test_a_texture_drawn_smaller_than_asked_for_is_used_and_said(studio):
    studio.designs, studio.said = {"x": _drawn_design("ring")}, {"warning": "came out smaller"}
    assert "came out smaller" in compose_scene(studio.store, {"items": [{"prompt": "x"}]})["warnings"]


def test_without_an_image_channel_no_picture_is_replaced_and_the_message_says_where_to_set_one_up(studio):
    studio.designs, studio.channel = {"x": _drawn_design("ring")}, None
    with pytest.raises(Problem) as stopped:
        compose_scene(studio.store, {"items": [{"prompt": "x"}]})
    assert stopped.value.code == "IMAGE_GEN_NOT_CONFIGURED" and "AI 渠道" in str(stopped.value) and not studio.drawn
    assert stopped.value.extra["items"][0]["vfx"]["textures"] == {"ring": {"prompt": "picture of ring"}}


@pytest.mark.parametrize("target", [None, "godot"])
def test_without_a_graphics_card_a_simulated_gas_stops_the_scene_before_a_picture_is_paid_for(studio, monkeypatch, tmp_path, target):
    from test_vfx_gas import STEAM

    from core_daemon.vfx import gas

    monkeypatch.setattr(gas, "_folder", [])
    gas.attach(tmp_path)
    monkeypatch.setattr(gas, "obstacle", lambda again=False: Problem(503, "no adapter", code="VFX_GAS_NO_CARD"))
    studio.designs = {"x": _drawn_design("ring", gas=STEAM)}
    with pytest.raises(Problem) as stopped:
        compose_scene(studio.store, {"items": [{"prompt": "x"}], **({"target": target} if target else {})})
    assert stopped.value.code == "VFX_GAS_NO_CARD" and studio.planned == ["x"] and not studio.drawn
    assert any(layer["kind"] == "volume" for layer in stopped.value.extra["items"][0]["vfx"]["layers"])


def test_what_is_wrong_with_a_request_stops_it_before_a_design_is_paid_for(studio, library):
    _, model, audio = library
    row = {"prompt": "x"}
    hero = {"id": "hero", "assetId": model["id"], "events": [{"name": "hit", "frame": 3}]}
    mine = {"id": "mine", "assetId": "mine", "name": "Mine", "category": "战斗特效", "color": "#2ee6c5", "vfx": synthetic("shield")["graph"]}
    two_layouts, unused = _drawn_design("ring")["graph"], {**synthetic("shield")["graph"], "textures": {"ring": {"prompt": "picture of ring"}}}
    layer = next(x for x in two_layouts["layers"] if (x.get("look") or {}).get("mask", {}).get("type") == "image")
    two_layouts["layers"].append({**layer, "id": "other", "look": {**layer["look"], "mask": {**layer["look"]["mask"], "grid": [2, 2]}}})
    too_long = json.loads((Path(__file__).parents[1] / "fixtures/vfx/lasting_aura.json").read_text(encoding="utf-8"))["graph"]
    too_long["layers"][0]["length"] += 5  # has the right format, but does not compile: its phase repeats
    for wrong in ({"items": [{**row, "quality": "ultra"}]}, {"items": [{**row, "socketBinding": {"actorId": "nobody"}}]},
                  {"items": [{**row, "triggerEvent": {"actorId": "hero", "eventName": "jump"}}], "actors": [hero]},
                  {"items": [row, {**mine, "triggerEvent": {"actorId": "hero", "eventName": "hit", "marker": "unheard"}}], "actors": [hero]},
                  {"items": [row, {**mine, "vfx": {"version": 1}}]}, {"items": [row, {"scale": 2}]},
                  {"items": [row], "audioIds": ["missing"]}, {"items": [row], "camera": {"preset": "drone_unknown"}},
                  {"items": [row], "environment": "dusk"}, {"items": [row], "target": "bad"},
                  {"items": [{**row, "color": "red"}]}, {"items": [{**row, "color": ""}]}, {"items": [{**row, "color": "#38b8ff "}]}, {"items": [{**row, "category": "fancy"}]},
                  {"items": [{"prompt": "\u0007"}]}, {"items": [{"prompt": "x" * 100_000}]}, {"items": [{**row, "pointBindings": [{"point": "a"}]}]},
                  {"items": [{**row, "pointBindings": [bound("a", "nobody")]}]}, {"items": [{**row, "pointBindings": [bound("The Tip")]}], "actors": [hero]},
                  {"items": [{**row, "pointBindings": [bound(f"p{i}") for i in range(9)]}], "actors": [hero]},
                  {"items": [{**row, "triggerEvent": {"actorId": "hero", "eventName": "hit", "marker": "Hit!"}}], "actors": [hero]},
                  {"items": [row, {**mine, "color": "red"}]}, {"items": [row, {**mine, "category": "fancy"}]},
                  {"items": [row, {**mine, "pointBindings": [bound("unheard")]}], "actors": [hero]},
                  {"items": [row, {**mine, "vfx": two_layouts}]}, {"items": [row, {**mine, "vfx": unused}]},
                  {"items": [row, {**mine, "vfx": too_long}]}, {"items": [{**mine, "vfx": too_long}]}):
        with pytest.raises(Problem) as refused:
            compose_scene(studio.store, wrong)
        assert not studio.planned and "items" not in refused.value.extra, wrong


def test_nothing_is_designed_while_a_design_that_is_there_already_cannot_be_finished(studio, monkeypatch, tmp_path):
    from test_vfx_gas import STEAM

    from core_daemon.vfx import gas

    def mine(*args, **options):
        plan = _drawn_design(*args, **options)
        return {"assetId": "mine", **{key: plan[key] for key in ("name", "category", "color")}, "vfx": plan["graph"]}

    monkeypatch.setattr(gas, "_folder", [])
    gas.attach(tmp_path)
    monkeypatch.setattr(gas, "obstacle", lambda again=False: Problem(503, "no adapter", code="VFX_GAS_NO_CARD"))
    steam = mine("ring", gas=STEAM)
    del steam["vfx"]["textures"]
    steam["vfx"]["layers"] = [layer for layer in steam["vfx"]["layers"] if (layer.get("look") or {}).get("mask", {}).get("type") != "image"]
    studio.designs = {"x": _drawn_design("star")}
    for own, target, channel, code in ((mine("ring"), None, None, "IMAGE_GEN_NOT_CONFIGURED"), (mine("ring", gas=STEAM), None, {}, "VFX_GAS_NO_CARD"),
                                       (steam, "godot", {}, "VFX_GAS_NO_CARD")):
        studio.channel = channel if channel is None else {"protocol": "openai"}
        with pytest.raises(Problem) as stopped:
            compose_scene(studio.store, {"items": [{"prompt": "x"}, own], **({"target": target} if target else {})})
        assert stopped.value.code == code and not studio.planned and not studio.drawn

    # Without a picture to pay for and without a bundle the scene is made, and says what this computer cannot show.
    for items in ([steam], [{**steam, "id": "again"}, {"prompt": "x"}]):
        made = compose_scene(studio.store, {"items": items})
        assert [(note["status"], note["code"]) for note in made["effects"]] == [("unsimulated", "VFX_GAS_NO_CARD")]
        assert any(steam["name"] in text and "no adapter" in text for text in made["warnings"])


def test_a_design_from_words_gets_the_names_the_scene_uses_and_a_name_of_its_own(studio, library):
    hero = {"id": "hero", "assetId": library[1]["id"], "events": [{"name": "hit", "frame": 40}]}
    held = json.loads((Path(__file__).parents[1] / "fixtures/vfx/held_lines.json").read_text(encoding="utf-8"))
    held["graph"]["design"]["markers"]["impact"] = {"phase": "on", "frame": 12}
    studio.designs = {"x": held}
    made = compose_scene(studio.store, {"actors": [hero], "items": [{
        "prompt": "x", "name": "", "pointBindings": [bound("a"), bound("b")], "triggerEvent": {"actorId": "hero", "eventName": "hit", "marker": "impact"}}]})
    (item,) = scenes.get_scene(studio.store, made["sceneId"], reveal=True)["scene"]["items"]
    assert studio.names == [(["a", "b"], ["impact"])]
    assert item["name"] == held["name"] and item["startFrame"] == 28 and len(item["pointBindings"]) == 2


@pytest.mark.parametrize("target, cause", [(None, Problem(502, "HTTP 500")), ("godot", OSError("disk full"))])
def test_an_agent_gets_the_paid_effects_back_whatever_went_wrong(studio, monkeypatch, target, cause):
    """Most errors of a provider have no code of their own."""
    studio.designs = {"x": _drawn_design("ring")}
    if target:
        monkeypatch.setattr(scene_director, "export_scene_bundle", lambda *a: (_ for _ in ()).throw(cause))
    else:
        studio.refused["ring"] = cause
    server = create_compact_mcp(studio.store)
    answer = asyncio.run(server.call_tool("scene", {"action": "compose", "params": {"items": [{"prompt": "x"}], **({"target": target} if target else {})}}))
    answer = answer[1] if isinstance(answer, tuple) else json.loads(answer[0].text)
    (row,) = answer["error"]["details"]["items"]
    assert not answer["ok"] and row["vfx"]["layers"] and ("textureId" in row["vfx"]["textures"]["ring"]) is bool(target)


def test_a_failed_export_hands_the_paid_design_back(studio, monkeypatch):
    studio.designs = {"x": _drawn_design("ring")}
    monkeypatch.setattr(scene_director, "export_scene_bundle", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(Problem) as stopped:
        compose_scene(studio.store, {"items": [{"prompt": "x"}], "target": "godot"})
    assert "disk full" in str(stopped.value) and "textureId" in stopped.value.extra["items"][0]["vfx"]["textures"]["ring"]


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
