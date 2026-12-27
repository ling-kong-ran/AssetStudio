"""Local, headless scene composition from IDs and detailed editor rows."""
import asyncio
import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
import wave

import pytest
import short_film
import ui_documents
from glb_fixture import sample_glb
from image_channel import MINE, artist
from PIL import Image
from places import TESTS
from scene_fixtures import FIGURE, actor, bare_engine, effect, exported, scene as whole
from vfx_designs import planned, ramp, synthetic, textured

from core_daemon import designing, scenes, ui_vector
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.scene_compose import compose_scene
from core_daemon.scene_design import bounds, engines
from core_daemon.sound_design import deal, library as sounds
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
    audio = sounds.add_file(store, data=data.getvalue(), name="Tone", category="sfx")
    return store, model, audio


def test_compose_offline_fresh_editable_scene(library):
    store, model, audio = library
    params = {"assetIds": [model["id"]] * 2, "vfxIds": ["forest_fireflies"], "audioIds": [audio["id"]]}
    result = compose_scene(store, params, name="萤火")
    scene = scenes.get_scene(store, result["sceneId"])["scene"]
    assert result["counts"] == {"models": 2, "vfx": 1, "audio": 1}
    assert json.loads(Path(result["scenePath"]).read_text(encoding="utf-8")) == scene
    left, right = scene["actors"]
    assert left["name"] == model["name"]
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
    with pytest.raises(Problem) as refused:
        compose_scene(store, {"audioClips": [{"audioId": audio["id"], "warnings": ["quiet"]}]})
    assert refused.value.code == "UNKNOWN_FIELD" and refused.value.extra["fields"] == ["warnings"]
    with pytest.raises(Problem, match="warnings") as refused:
        scenes.save_scene(store, name="Clips", scene={**scene, "audioClips": [{**cue, "warnings": ["quiet"]}]})
    assert refused.value.code == "INVALID_SCENE"
    new = compose_scene(store, {}, asset_id=model["id"], audio_id=audio["id"])
    assert new["sceneId"] != result["sceneId"] and scenes.get_scene(store, result["sceneId"])["scene"] == scene


@pytest.mark.parametrize("category", ["rigged_char", "scene_prop"])
def test_what_an_actor_is_to_the_camera_is_said_and_never_guessed(library, category):
    """Neither the bones of a model, nor its motion, nor the shelf it lies on say it: who asks for the scene does, or nobody."""
    store, *_ = library
    ident = store.import_bytes(FIGURE.read_bytes(), "hall", category=category)["id"]
    rows = [{"id": "a", "assetId": ident}, {"id": "b", "assetId": ident, "role": "environment"}]
    scene = scenes.get_scene(store, compose_scene(store, {"actors": rows})["sceneId"])["scene"]
    assert [actor.get("role") for actor in scene["actors"]] == [None, "environment"]
    assert bounds.Cast(store, scene).everything() == ["a"]
    with pytest.raises(Problem, match="role"):
        compose_scene(store, {"actors": [{"assetId": ident, "role": "villain"}]})


def test_compose_godot_with_timed_rows(library):
    store, model, audio = library
    result = compose_scene(store, {
        "target": "godot", "actors": [{"id": "marker", "assetId": model["id"], "x": 1.2}],
        "items": [{"id": "light", "assetId": "rune", "name": "light", "category": "战斗特效", "color": "#2ee6c5",
                   "vfx": synthetic("shield")["graph"], "startFrame": 20, "socketBinding": {"actorId": "marker", "boneName": "Root", "mode": "follow"}}],
        "audioClips": [{"audioId": audio["id"], "startFrame": 15, "volume": .55, "url": "invalid"}],
    })
    manifest = json.loads(Path(result["manifestPath"]).read_text(encoding="utf-8"))
    assert Path(result["open"]).is_file() and Path(result["path"], "main.tscn").is_file()
    assert manifest["actors"][0]["position"] == [1.2, 0, 0] and manifest["effects"][0]["hold"]["actor"] == "marker"
    assert scenes.get_scene(store, result["sceneId"])["scene"]["audioClips"][0]["url"] == audio["url"]
    assert manifest["sounds"][0]["take"] == audio["id"] and manifest["sounds"][0]["start"] == 15 and manifest["id"] == result["sceneId"]
    assert {key: result["counts"][key] for key in ("models", "vfx", "audio")} == {"models": 1, "vfx": 1, "audio": 1}
    assert result["effects"] == []


def test_compose_rejects_bad_references_before_save(library):
    store, model, _ = library
    horn = {"id": "horn", "audioIds": ["missing"], "when": {"type": "start"}, "volume": 1, "spread": 0, "seed": 1}
    for params in ({}, {"assetIds": ["unknown"]}, {"audioIds": ["missing"], "assetIds": [model["id"]]}, {"actors": [{"assetId": model["id"], "sounds": [horn]}]},
                   {"vfxIds": "rune"}, {"assetIds": [model["id"]], "target": "bad"},
                   {"items": [{"assetId": "rune", "socketBinding": {"actorId": "missing"}}]},
                   {"actors": [{"assetId": model["id"], "clipIndex": 22}]},
                   {"assetIds": [model["id"]], "shots": [{"id": "s", "name": "s", "from": 0, "lens": {"preset": "drone"}}]},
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

    result = call("compose", name="萤火", asset_id=model["id"], audio_id=audio["id"], params={"vfxIds": ["forest_fireflies"]})
    assert result["ok"], result
    data = result["data"]
    assert data["counts"] == {"models": 1, "vfx": 1, "audio": 1} and "manifestPath" not in data
    saved = call("get_saved", scene_id=data["sceneId"])["data"]["scene"]
    assert saved["scene"] == json.loads(Path(data["scenePath"]).read_text(encoding="utf-8"))
    assert saved["name"] == "萤火" and saved["scene"]["items"][0]["assetId"] == "forest_fireflies"
    assert not call("compose", scene_id=data["sceneId"], asset_id=model["id"])["ok"]
    assert data["effects"][0]["status"] == "unavailable" and data["effects"][0]["code"] == "AUTH_REQUIRED"
    assert saved["scene"]["items"][0]["unavailable"]["code"] == "AUTH_REQUIRED"
    # A package without the effect is not made. The scene is there, and the error names it and the effect.
    paid = call("compose", asset_id=model["id"], params={"vfxIds": ["abyssal_ocean_bubbles"], "target": "godot"})
    assert not paid["ok"] and paid["error"]["details"]["code"] == "AUTH_REQUIRED" and "abyssal_ocean_bubbles" in paid["error"]["message"]
    kept = call("get_saved", scene_id=paid["error"]["details"]["sceneId"])["data"]["scene"]
    assert kept["scene"]["items"][0]["originPreset"] == "vfx.abyssal_ocean_bubbles"
    assert not [p for p in (store.root / "exports/scenes").iterdir() if p.is_dir()]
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
    from core_daemon.vfx import api as effects

    seen = SimpleNamespace(store=library[0], designs={}, planned=[], names=[], shown=[], drawn=[], refused={})

    def plan(store, *, prompt, category, color, points, bodies, markers, pictures):
        seen.planned.append(prompt)
        seen.shown.append([(picture.label, Image.open(io.BytesIO(picture.png)).size) for picture in pictures])
        seen.names.append((points, bodies, markers))
        return {**seen.designs[prompt], **({"category": category} if category else {}), **({"color": color} if color else {})}

    def draw(prompt, task):
        shows = prompt.split("picture of ")[1].split()[0].strip('".,;}')
        seen.drawn.append(shows)
        if shows in seen.refused:
            raise seen.refused[shows]
        return base64.b64decode(ramp().split(",")[1])

    monkeypatch.setattr(effects, "planned", plan)
    seen.images = artist(monkeypatch, draw)
    return seen


@pytest.fixture
def opened(monkeypatch):
    """The preset store: the designs of `free` are there for everybody, those of `paid` for a subscriber, and nothing
    else can be opened while `signed_in` is off."""
    from core_daemon import vfx_library
    from core_daemon.presets import store as presets

    state = SimpleNamespace(signed_in=True, asked=[])

    def design(slug):
        state.asked.append(slug)
        if not state.signed_in:
            raise presets._auth_required()
        look = synthetic("shield")
        return {"graph": look["graph"], "preset": {"assetId": "vfx." + slug, "tier": "free", **{key: look[key] for key in ("name", "category", "color")}}}

    monkeypatch.setattr(vfx_library, "design", design)
    return state


def test_an_effect_of_a_scene_is_designed_after_its_pictures(studio, tmp_path):
    """Two effects of one scene, each after its own pictures; one without any gets none."""
    studio.designs = {"a wave": _drawn_design("ring", "dust"), "sparks": _drawn_design("star"), "plain": planned("lightning")}
    Image.new("RGB", (31, 20), "#304050").save(tmp_path / "wave.png")
    film = short_film.write(tmp_path / "sparks.mp4")
    items = [{"prompt": "a wave", "pictures": [str(tmp_path / "wave.png")]}, {"prompt": "sparks", "pictures": [str(film)]}, {"prompt": "plain"}]
    studio.refused["dust"] = Problem(504, "cut off")
    with pytest.raises(Problem) as stopped:
        compose_scene(studio.store, {"items": items})
    wave, sparks, plain = studio.shown
    # Whoever paints their textures sees the same: one picture, the moments of a video, nothing.
    counts = [len(given) for _, given in studio.images.shown]
    assert studio.drawn == ["ring", "dust"] and counts == [1, 1]
    assert wave == [("REFERENCE 1", (31, 20))] and plain == [] and len(sparks) > 3
    assert sparks[0] == ("REFERENCE at 0 s", (64, 48)) and all(label.startswith("REFERENCE at ") for label, _ in sparks)
    # What is still to be made keeps its pictures for the next try, and the scene holds none of them.
    back = stopped.value.extra["items"]
    assert back[0]["pictures"] == items[0]["pictures"] and back[1]["pictures"] == items[1]["pictures"] and "pictures" not in back[2]
    studio.refused.clear()
    made = compose_scene(studio.store, {"items": back})
    assert [len(given) for _, given in studio.images.shown[2:]] == [1, -(-len(sparks) // designing.ON_SHEET)]
    assert len(studio.shown) == 3 and all("pictures" not in item for item in scenes.get_scene(studio.store, made["sceneId"], reveal=True)["scene"]["items"])

    (tmp_path / "notes.txt").write_text("a wave")
    design = planned("lightning")
    ready = {"id": "own", "assetId": "own", "name": "Own", "category": design["category"], "color": design["color"], "vfx": design["graph"]}
    for wrong in ({"prompt": "a wave", "pictures": str(tmp_path / "wave.png")}, {"prompt": "a wave", "pictures": [str(tmp_path / "notes.txt")]},
                  {"prompt": "a wave", "pictures": [str(tmp_path / "gone.png")]}, {**ready, "pictures": [str(tmp_path / "wave.png")]}):
        with pytest.raises(Problem) as refused:
            compose_scene(studio.store, {"items": [wrong]})
        assert refused.value.status == 422 and len(studio.shown) == 3


@pytest.mark.parametrize("cause", [Problem(422, "refused", code="REFUSED"), Problem(504, "cut off")])
def test_an_effect_in_words_gets_its_textures_or_everything_made_so_far_comes_back(studio, opened, cause):
    studio.designs = {"first": _drawn_design("ring"), "second": _drawn_design("star", "dust")}
    studio.refused["dust"] = cause
    asked = [{"prompt": "first", "x": 2, "startFrame": 7}, {"id": "mine", "prompt": "second", "color": "#112233", "quality": "low"}]
    with pytest.raises(Problem) as stopped:
        compose_scene(studio.store, {"items": asked, "vfxIds": ["forest_fireflies"]})
    assert str(stopped.value) == f"贴图 dust 没有画成：{cause}" and stopped.value.extra["texture"] == "dust"
    assert (stopped.value.status, stopped.value.code) == (cause.status, cause.code) and not scenes.list_scenes(studio.store)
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


def test_a_place_of_a_reference_the_scene_does_not_have_is_refused_before_anything_is_drawn(studio):
    item = _drawn_design("ring")
    row = {"id": "own", "assetId": "own", **{key: item[key] for key in ("name", "category", "color")}, "vfx": item["graph"]}
    item["graph"]["textures"]["ring"]["reference"] = {"picture": 1, "across": [-0.2, 0.2], "up": [-0.2, 0.2], "flat": False}
    with pytest.raises(Problem, match="textures.ring.reference"):
        compose_scene(studio.store, {"items": [row]})
    assert not studio.drawn
    del item["graph"]["textures"]["ring"]["reference"]
    compose_scene(studio.store, {"items": [row]})
    assert studio.drawn == ["ring"]


def test_a_texture_drawn_smaller_than_asked_for_is_used_and_said(studio):
    studio.designs, studio.images.warning = {"x": _drawn_design("ring")}, "came out smaller"
    assert "came out smaller" in compose_scene(studio.store, {"items": [{"prompt": "x"}]})["warnings"]


def test_an_effect_that_cannot_be_opened_stops_the_scene_before_another_one_is_paid_for(studio, opened, library):
    opened.signed_in = False
    studio.designs = {"x": _drawn_design("ring")}
    mine = _drawn_design("star")
    own = {"id": "own", "assetId": "own", **{key: mine[key] for key in ("name", "category", "color")}, "vfx": mine["graph"]}
    named = {"assetId": "forest_fireflies", "name": "Fireflies"}
    for items in ([{"prompt": "x"}, named], [own, named]):  # a design to make, a picture to draw
        with pytest.raises(Problem) as stopped:
            compose_scene(studio.store, {"items": items})
        assert stopped.value.code == "AUTH_REQUIRED" and stopped.value.status == 401 and "Fireflies" in str(stopped.value)
        assert [row["name"] for row in stopped.value.extra["effects"]] == ["Fireflies"]
        assert not studio.planned and not studio.drawn and not scenes.list_scenes(studio.store)
    opened.signed_in = True
    assert compose_scene(studio.store, {"items": [{"prompt": "x"}, named]})["counts"]["vfx"] == 2 and studio.planned == ["x"]


def test_after_signing_in_the_saved_scene_is_exported_with_the_effect(opened, library):
    store, model, _ = library
    opened.signed_in = False
    with pytest.raises(Problem) as stopped:
        compose_scene(store, {"assetIds": [model["id"]], "vfxIds": ["forest_fireflies"], "target": "godot"})
    assert stopped.value.code == "AUTH_REQUIRED" and "forest_fireflies" in str(stopped.value)
    (saved,) = scenes.list_scenes(store)
    assert saved["id"] == stopped.value.extra["sceneId"] and saved["vfxCount"] == 1
    with pytest.raises(Problem) as again:
        _export_saved(store, saved["id"])
    assert again.value.code == "AUTH_REQUIRED" and not [p for p in (store.root / "exports/scenes").iterdir() if p.is_dir()]
    opened.signed_in = True
    done = _export_saved(store, saved["id"])
    assert _packed_graph(done) == synthetic("shield")["graph"]


def test_a_sealed_effect_is_opened_from_the_scene(opened, monkeypatch):
    """The scene's own copy of a paid design may have been changed: it is never replaced by the design of the shop."""
    from core_daemon.presets import store as presets

    online, own = [], {**synthetic("lightning")["graph"], "note": "changed"}

    def open_derivative(origins, versions, blob, context):
        if not online:
            raise presets._online_required("vfx.rain")
        assert (origins, context) == (["vfx.rain"], "scene-vfx:rain")
        return json.dumps(own).encode()

    monkeypatch.setattr(presets, "open_derivative", open_derivative)
    item = {"id": "rain", "name": "Rain", "originPreset": "vfx.rain", "vfx": None, "unavailable": {"code": "ONLINE_REQUIRED"},
            "vfxProtected": {"blob": "AAAA", "originPreset": "vfx.rain", "originVersions": {"vfx.rain": 1}}}
    with pytest.raises(Problem) as stopped:
        scenes.open_effects([item])
    assert stopped.value.code == "ONLINE_REQUIRED" and "Rain" in str(stopped.value) and item["vfx"] is None
    online.append(True)
    scenes.open_effects([item])
    assert item["vfx"] == own and not opened.asked and not {"unavailable", "vfxProtected"} & item.keys()


@pytest.fixture
def authorized(monkeypatch):
    """The effects of every export that was authorized, which is when a paid one counts and may cost credits."""
    from core_daemon.presets import paid_export

    seen, free = [], paid_export.authorize_export(None, target="scene")
    monkeypatch.setattr(paid_export, "authorize_export", lambda *a, vfx_items=(), **k: (seen.append(vfx_items), free)[1])
    return seen


def _export_saved(store, ident):
    return exported(store, engines.given(store, scene_id=ident)[0], ident=ident)


def _packed_graph(done):
    (source,) = Path(done["manifestPath"]).parent.glob("effects/*/source.json")
    return json.loads(source.read_text(encoding="utf-8"))["graph"]


@pytest.fixture
def sealing(monkeypatch):
    """Stored copies of paid designs, without the cloud that keeps their keys."""
    from core_daemon.presets import store as presets

    monkeypatch.setattr(presets, "seal_derivative", lambda origins, plain, ident: (ident.encode() + plain[::-1], {origins[0]: "1"}))
    monkeypatch.setattr(presets, "open_derivative", lambda origins, versions, blob, ident: blob.removeprefix(ident.encode())[::-1])


def test_an_effect_placed_as_a_preview_is_exported_once_the_account_may_open_it(opened, library, authorized, monkeypatch):
    from core_daemon import vfx_library
    from core_daemon.presets import paid_export, store as presets

    store, rain = library[0], effect("rain", "lightning", name="Rain", assetId="rain", originPreset="vfx.rain", previewOnly=True)
    opened.signed_in = False
    with pytest.raises(Problem) as stopped:
        exported(store, whole(items=[rain]))
    assert stopped.value.code == "AUTH_REQUIRED" and "Rain" in str(stopped.value) and not authorized
    opened.signed_in = True
    done = exported(store, whole(items=[rain]))
    assert _packed_graph(done) == synthetic("shield")["graph"]  # the design of the store, not the preview in the scene
    assert any("Rain" in text for text in done["notes"])  # which looks different here, and that is said
    same = exported(store, whole(items=[{**rain, "vfx": synthetic("shield")["graph"]}]))
    assert not any("Rain" in text for text in same["notes"])
    # The export gate is asked about the design of the store too, and takes along what is paid of it.
    unopened = {**{key: rain[key] for key in rain if key != "previewOnly"}, "vfx": None, "unavailable": {"code": "AUTH_REQUIRED"}}
    fetch = vfx_library.design
    for paid in (True, False):
        monkeypatch.setattr(presets, "is_paid_preset", lambda ident: paid and ident == "vfx.rain")
        monkeypatch.setattr(vfx_library, "design", lambda slug: (
            lambda found: {**found, "preset": {**found["preset"], "tier": "paid" if paid else "free"}})(fetch(slug)))
        for row in (rain, unopened, {**rain, "assetId": "vfx.rain"}):
            authorized.clear()
            assert _packed_graph(exported(store, whole(items=[row]))) == synthetic("shield")["graph"]
            (sent,) = authorized
            assert [ref["assetId"] for ref in paid_export.collect_paid_presets(None, vfx_items=sent)] == (["vfx.rain"] if paid else [])
    asked = len(authorized)
    # A preview that nobody can fetch the design of stays a preview.
    with pytest.raises(Problem) as stopped:
        exported(store, whole(items=[{key: rain[key] for key in rain if key != "originPreset"}]))
    assert (stopped.value.status, stopped.value.code) == (402, "NOT_ENTITLED") and "Rain" in str(stopped.value) and len(authorized) == asked


@pytest.mark.parametrize("tier", ["free", "paid"])
@pytest.mark.parametrize("shown", ["shield", "lightning", None])
def test_a_scene_is_composed_from_effects_that_were_placed_as_a_preview(opened, library, authorized, sealing, monkeypatch, tier, shown):
    """`shown`: the design of the preview in the row, changed or not; an agent is not shown it."""
    from core_daemon import vfx_library
    from core_daemon.presets import store as presets

    fetch = vfx_library.design
    monkeypatch.setattr(presets, "is_paid_preset", lambda ident: ident == "vfx.rain" and tier != "free")
    monkeypatch.setattr(vfx_library, "design", lambda slug: (lambda found: {**found, "preset": {**found["preset"], "tier": tier}})(fetch(slug)))
    store, look = library[0], synthetic("shield")
    row = {"id": "rain", "name": "Rain", "assetId": "vfx.rain", "originPreset": "vfx.rain", "previewOnly": True, "x": 2,
           **{key: look[key] for key in ("category", "color")}, **({"vfx": synthetic(shown)["graph"]} if shown else {"vfxWithheld": True})}
    for sent in (row, {**row, "previewOnly": False, "previewWatermarked": True}):
        done = compose_scene(store, {"items": [sent], "target": "godot"})
        (item,) = scenes.get_scene(store, done["sceneId"], reveal=True)["scene"]["items"]
        assert item["vfx"] == _packed_graph(done) == look["graph"] and item["x"] == 2
        assert not {"previewOnly", "previewWatermarked", "vfxWithheld", "unavailable"} & item.keys()
        assert item.get("originPreset") == (None if tier == "free" else "vfx.rain")
        # What was changed on the preview is not in it, and that is said.
        assert [note["status"] for note in done["effects"]] == ([] if shown == "shield" else ["replaced"])
        assert any("Rain" in text for text in done["warnings"]) is (shown != "shield")
    # Named by its id alone, the mark of a preview says nothing about it.
    assert compose_scene(store, {"items": [{"assetId": "vfx.rain", "previewOnly": True}], "target": "godot"})["counts"]["vfx"] == 1
    # As long as the account may not open it, the preview does not take its place.
    opened.signed_in = False
    kept = compose_scene(store, {"items": [row]})
    (item,) = scenes.get_scene(store, kept["sceneId"], reveal=True)["scene"]["items"]
    assert item["vfx"] is None and item["unavailable"]["code"] == "AUTH_REQUIRED" and kept["effects"][0]["status"] == "unavailable"
    opened.signed_in = True
    assert _packed_graph(_export_saved(store, kept["sceneId"])) == look["graph"]
    # A design in the row that is a preview of nothing the store has is not taken for a finished one.
    with pytest.raises(Problem) as refused:
        compose_scene(store, {"items": [{**row, "vfx": look["graph"], "originPreset": None}]})
    assert refused.value.code == "NOT_ENTITLED"


def test_an_agent_changes_a_scene_without_losing_the_design_it_was_not_shown(opened, library, authorized, sealing):
    from core_daemon.mcp_compact import MCP_CLIENT_INFO

    store, model, _ = library
    own = synthetic("lightning")["graph"]
    own["layers"][0]["name"] = "changed by the user"
    rain = effect("rain", "lightning", name="Rain", assetId="rain", originPreset="vfx.rain", vfx=own)
    saved = scenes.save_scene(store, name="Yard", scene=whole([actor("a", model["id"])], items=[rain]))["id"]
    server = create_compact_mcp(store)

    def call(action, **kwargs):
        response = asyncio.run(server.call_tool("scene", {"action": action, **kwargs}))
        return response[1] if isinstance(response, tuple) else json.loads(response[0].text)

    def design(ident):
        return scenes.get_scene(store, ident, reveal=True)["scene"]["items"][0].get("vfx")

    token = MCP_CLIENT_INFO.set({"mcp": True})
    try:
        scene = call("get_saved", scene_id=saved)["data"]["scene"]["scene"]
        assert scene["items"][0]["vfxWithheld"] is True and "changed by the user" not in json.dumps(scene)
        scene["items"][0]["x"] = scene["actors"][0]["x"] = 2
        assert call("save", scene_id=saved, name="Yard", params={"scene": scene, "revision": 1})["ok"]
        assert design(saved) == own and scenes.get_scene(store, saved)["scene"]["items"][0]["x"] == 2
        # Neither the mark of a paid design nor the design can be lost by leaving a field out.
        (item,) = scene["items"]
        bare = {**scene, "items": [{key: item[key] for key in item if key != "originPreset"}]}
        assert call("save", scene_id=saved, name="Yard", params={"scene": bare, "revision": 2})["ok"]
        assert design(saved) == own and scenes.get_scene(store, saved)["scene"]["items"][0]["originPreset"] == "vfx.rain"
        done = call("export", scene_id=saved, params={"target": "godot"})
        assert done["ok"], done
        assert _packed_graph(done["data"]) == own
        # Elsewhere, and under another id, the design is not known: refused before anything is saved or counted, with what to
        # do. The preset's own design does not take its place.
        authorized.clear()
        opened.asked.clear()
        before, count = scenes.get_scene(store, saved, reveal=True), len(scenes.list_scenes(store))
        copied = {**scene, "items": [*scene["items"], {**item, "id": "rain-2", "x": 3}]}
        for action, request, ident in (
            ("save", {"name": "Copy", "params": {"scene": scene}}, "rain"),
            ("save", {"scene_id": saved, "name": "Yard", "params": {"scene": copied, "revision": 3}}, "rain-2"),
            ("export", {"name": "Yard", "params": {"scene": scene, "target": "godot"}}, "rain"),
            ("export", {"params": {"scene": copied, "target": "godot"}}, "rain-2"),
            ("compose", {"name": "Night", "params": {"items": scene["items"], "target": "godot"}}, "rain"),
            ("compose", {"name": "Night", "params": {"items": scene["items"]}}, "rain"),
        ):
            refused = call(action, **request)
            assert not refused["ok"] and refused["error"]["details"]["code"] == "VFX_WITHHELD", action
            assert all(word in refused["error"]["message"] for word in ("Rain", f" {ident} ", "scene_id")) and not authorized
        assert scenes.get_scene(store, saved, reveal=True) == before and len(scenes.list_scenes(store)) == count and not opened.asked
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_what_is_wrong_with_a_scene_is_found_before_its_export_is_authorized(library, authorized, monkeypatch, tmp_path):
    from test_vfx_gas import STEAM

    from core_daemon import motion_library
    from core_daemon.vfx import gas

    monkeypatch.setattr(gas, "_library", [SimpleNamespace(root=tmp_path)])
    monkeypatch.setattr(gas, "simulate", lambda run: (_ for _ in ()).throw(Problem(503, "no adapter", code="VFX_GAS_NO_CARD")))
    store, model, audio = library
    walk = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]["id"]
    four = io.BytesIO()
    with wave.open(four, "wb") as f:
        f.setnchannels(4), f.setsampwidth(2), f.setframerate(44100)
        f.writeframes(b"\0\x01" * 4410)
    surround = sounds.add_file(store, data=four.getvalue(), name="Surround", category="sfx")
    steam = _drawn_design("ring", gas=STEAM)["graph"]
    steam["layers"] = steam["layers"][-1:]
    del steam["textures"]
    hero = actor("hero", model["id"], events=[{"name": "hit", "frame": 3}])
    glow = effect("glow")
    sound = deal.clip(audio, "tone", 0, .85)
    scene = whole([hero], items=[glow], audioClips=[sound])
    trigger = {"actorId": "hero", "eventName": "hit"}
    for wrong, says in (
        ({"actors": [{**hero, "assetId": walk}]}, "hero"), ({"actors": [{**hero, "clipIndex": 7}]}, "7"), ({"actors": [{**hero, "speed": 0}]}, "speed"),
        ({"items": [{**glow, "socketBinding": {"actorId": "nobody", "boneName": "Root", "mode": "follow"}}]}, "nobody"),
        ({"items": [{**glow, "pointBindings": [bound("unheard")]}]}, "unheard"), ({"items": [{**glow, "vfx": {"version": 1}}]}, ""),
        ({"items": [{**glow, "quality": "ultra"}]}, "low"), ({"items": [{**glow, "triggerEvent": {**trigger, "eventName": "jump"}}]}, "jump"),
        ({"items": [{**glow, "triggerEvent": {**trigger, "marker": "unheard"}}]}, "unheard"), ({"items": [{**glow, "vfx": steam}]}, "no adapter"),
        ({"audioClips": [{**sound, "audioId": "0" * 16}]}, "Tone"), ({"audioClips": [deal.clip(surround, "tone", 0, 1)]}, "Surround"),
        ({"shots": [{**scene["shots"][0], "lens": {"mm": 1}}]}, "mm"), ({"set": {**scene["set"], "sky": "dusk"}}, "sky"),
        ({"actors": [{"id": "stand-in"}], "items": [], "audioClips": []}, "assetId"),
    ):
        with pytest.raises(Problem) as refused:
            exported(store, engines.given(store, scene={**scene, **wrong})[0])
        assert says in str(refused.value) and not authorized, wrong
    counts = exported(store, scene)["counts"]
    assert (counts["models"], counts["vfx"], counts["audio"]) == (1, 1, 1) and len(authorized) == 1


def test_a_composed_scene_keeps_what_was_sent_with_it(library):
    store, model, audio = library
    late = {"id": "c1", "name": "Late", "startFrame": 40, "request": "a blade"}
    look = synthetic("shield")
    asset = {"id": "mine", "name": "Mine", "description": "", **{key: look[key] for key in ("category", "color")}, "vfx": look["graph"]}
    given = {"audioCues": [late], "customAssets": [asset], "frame": {"width": 1080, "height": 1350}}
    horn = {"id": "horn", "name": "Horn", "audioIds": [], "request": "a ship's horn", "when": {"type": "marker", "name": "hit"}, "volume": 1, "spread": 0, "seed": 1}
    acts = {"pivot": [0, .5, 0], "events": [{"name": "hit", "frame": 3}], "sounds": [horn]}
    params = {**given, "actors": [{"id": "hero", "assetId": model["id"], **acts}],
              "items": [{**asset, "id": "ring", "assetId": "mine"}, {**asset, "id": "glow", "assetId": "mine", "tags": ["blue"], "anchor": "preview"}],
              "audioClips": [{"id": "tone", "audioId": audio["id"], "muted": True, "url": "invalid"}]}
    with pytest.raises(Problem) as refused:
        compose_scene(store, {**params, "target": "godot"})
    assert refused.value.code == "SCENE_INCOMPLETE" and "F040 Late" in str(refused.value) and not scenes.list_scenes(store)
    for asked in ({}, {"target": "godot", "leaveOut": ["sounds"]}):
        made = compose_scene(store, {**params, **asked})
        scene = scenes.get_scene(store, made["sceneId"])["scene"]
        assert {key: scene[key] for key in given} == given
        assert {key: scene["actors"][0][key] for key in acts} == acts
        assert scene["items"][1]["tags"] == ["blue"] and scene["items"][1]["anchor"] == "preview"
        assert scene["audioClips"][0]["muted"] is True and scene["audioClips"][0]["url"] == audio["url"]
        assert sum("Late" in text for text in made["warnings"]) == 1
    manifest = json.loads(Path(made["manifestPath"]).read_text(encoding="utf-8"))
    assert [row["name"] for row in manifest["leftOut"]["sounds"]] == ["Horn", "Late"]
    # The scene that was saved asks again.
    with pytest.raises(Problem) as refused:
        _export_saved(store, made["sceneId"])
    assert refused.value.code == "SCENE_INCOMPLETE"


def test_an_effect_that_has_to_meet_an_event_is_not_placed_by_guess(opened, library):
    store, model, _ = library
    opened.signed_in = False
    hero = {"id": "hero", "assetId": model["id"], "events": [{"name": "hit", "frame": 60}]}
    row = {"assetId": "forest_fireflies", "triggerEvent": {"actorId": "hero", "eventName": "hit"}}
    with pytest.raises(Problem) as stopped:
        compose_scene(store, {"actors": [hero], "items": [{**row, "triggerEvent": {**row["triggerEvent"], "marker": "impact"}}]})
    assert stopped.value.code == "AUTH_REQUIRED" and "forest_fireflies" in str(stopped.value) and not scenes.list_scenes(store)
    # Without a moment of its own the effect starts with the event, whatever its design is.
    made = compose_scene(store, {"actors": [hero], "items": [row]})
    assert scenes.get_scene(store, made["sceneId"])["scene"]["items"][0]["startFrame"] == 60


def test_a_package_goes_without_something_only_when_the_request_names_it(studio, library, monkeypatch):
    from core_daemon.presets import paid_export

    store, model, _ = library
    paid = []
    authorize = paid_export.authorize_export
    monkeypatch.setattr(paid_export, "authorize_export", lambda *a, **k: (paid.append(k["vfx_items"]), authorize(*a, **k))[1])
    bare_engine(monkeypatch)
    scene = whole([actor("a", model["id"])], items=[effect("glow", name="Glow")], audioCues=[
        {"id": "c1", "name": "Late", "startFrame": 40, "request": "a blade"}, {"id": "c2", "name": "Early", "startFrame": 12, "request": "a step"}])
    for target, agreed, asked in (("blender", None, ["effects", "sounds"]), ("blender", ["effects"], ["sounds"]), ("blender", ["sounds"], ["effects"]),
                                  ("godot", None, ["sounds"]), ("godot", ["effects"], ["sounds"])):
        with pytest.raises(Problem) as refused:
            exported(store, scene, target, allowed=agreed)
        error = refused.value
        assert error.status == 422 and error.code == "SCENE_INCOMPLETE" and not paid
        assert [kind for kind in ("effects", "sounds") if kind in error.extra] == asked
        assert ("Glow" in str(error)) == ("effects" in asked) and ("F012 Early、F040 Late" in str(error)) == ("sounds" in asked)
        done = exported(store, scene, target, allowed=error.extra["leaveOut"])
        assert list(done["said"]["leftOut"]) == (["effects", "sounds"] if target == "blender" else ["sounds"]) and len(done["said"]["sounds"]) == 0
        assert len(done["said"]["effects"]) == len(paid.pop()) == (0 if target == "blender" else 1)
        assert any("Late" in text for text in done["notes"])
    for wrong in (["everything"], "effects", [["effects"]]):
        for ask in (lambda: exported(store, scene, "blender", allowed=wrong), lambda: compose_scene(store, {"assetIds": [model["id"]], "leaveOut": wrong})):
            with pytest.raises(Problem) as refused:
                ask()
            assert refused.value.status == 422 and "sounds" in str(refused.value) and not paid
    # So is an interface that lies over the picture.
    talk = ui_vector.save_document(store, ui_documents.dialogue())
    over = whole([actor("a", model["id"])], ui=[{"id": "u", "projectId": talk["projectId"], "artboardId": "dialogue", "from": 0, "to": 30, "order": 0}])
    title = next(board["name"] for board in talk["artboards"] if board["id"] == "dialogue")
    with pytest.raises(Problem) as refused:
        exported(store, over, "blender", allowed=["sounds", "effects"])
    assert refused.value.extra["leaveOut"] == ["interfaces"] and refused.value.extra["interfaces"] == [{"id": "u", "name": title}] and title in str(refused.value) and not paid
    assert any(title in text for text in exported(store, over, "blender", allowed=["interfaces"])["notes"]) and paid.pop() == []

    # Composing asks before an effect is designed that the engine cannot play.
    studio.designs = {"x": _drawn_design("ring")}
    with pytest.raises(Problem) as refused:
        compose_scene(store, {"items": [{"prompt": "x"}], "assetIds": [model["id"]], "target": "blender"})
    assert refused.value.code == "SCENE_INCOMPLETE" and not studio.planned and not scenes.list_scenes(store)
    made = compose_scene(store, {"items": [{"prompt": "x"}], "assetIds": [model["id"]], "target": "blender", "leaveOut": ["effects"]})
    assert made["counts"]["vfx"] == 0 and scenes.get_scene(store, made["sceneId"])["vfxCount"] == 1


def test_without_an_image_channel_no_picture_is_replaced_and_the_message_says_where_to_set_one_up(studio):
    studio.designs, studio.images.chosen = {"x": _drawn_design("ring")}, None
    with pytest.raises(Problem) as stopped:
        compose_scene(studio.store, {"items": [{"prompt": "x"}]})
    assert stopped.value.code == "IMAGE_GEN_NOT_CONFIGURED" and "AI 渠道" in str(stopped.value) and not studio.drawn
    assert stopped.value.extra["items"][0]["vfx"]["textures"] == {"ring": {"prompt": "picture of ring"}}


@pytest.mark.parametrize("target", [None, "godot"])
def test_without_a_graphics_card_a_simulated_gas_stops_the_scene_before_a_picture_is_paid_for(studio, monkeypatch, tmp_path, target):
    from test_vfx_gas import STEAM

    from core_daemon.vfx import gas

    monkeypatch.setattr(gas, "_library", [SimpleNamespace(root=tmp_path)])
    monkeypatch.setattr(gas, "obstacle", lambda names, again=False: Problem(503, "no adapter", code="VFX_GAS_NO_CARD"))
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
    too_long = json.loads((TESTS / "fixtures/vfx/lasting_aura.json").read_text(encoding="utf-8"))["graph"]
    too_long["layers"][0]["length"] += 5  # has the right format, but does not compile: its phase repeats
    for wrong in ({"items": [{**row, "quality": "ultra"}]}, {"items": [{**row, "socketBinding": {"actorId": "nobody"}}]},
                  {"items": [{**row, "triggerEvent": {"actorId": "hero", "eventName": "jump"}}], "actors": [hero]},
                  {"items": [row, {**mine, "triggerEvent": {"actorId": "hero", "eventName": "hit", "marker": "unheard"}}], "actors": [hero]},
                  {"items": [row, {**mine, "vfx": {"version": 1}}]}, {"items": [row, {"scale": 2}]},
                  {"items": [row], "audioIds": ["missing"]}, {"items": [row], "shots": [{"id": "s", "name": "s", "from": 0, "lens": {"preset": "drone"}}]},
                  {"items": [row], "set": {"sky": "dusk"}}, {"items": [row], "target": "bad"},
                  {"items": [{**row, "color": "red"}]}, {"items": [{**row, "color": ""}]}, {"items": [{**row, "color": "#38b8ff "}]}, {"items": [{**row, "category": "fancy"}]},
                  {"items": [{"prompt": "\u0007"}]}, {"items": [{**row, "pointBindings": [{"point": "a"}]}]},
                  {"items": [{**row, "pointBindings": [bound("a", "nobody")]}]}, {"items": [{**row, "pointBindings": [bound("The Tip")]}], "actors": [hero]},
                  {"items": [{**row, "bodyBindings": [{"body": "a", "actorId": "nobody"}]}]}, {"items": [{**row, "bodyBindings": [{"body": "The Hero", "actorId": "hero"}]}], "actors": [hero]},
                  {"items": [row, {**mine, "bodyBindings": [{"body": "unheard", "actorId": "hero"}]}], "actors": [hero]},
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

    monkeypatch.setattr(gas, "_library", [SimpleNamespace(root=tmp_path)])
    monkeypatch.setattr(gas, "obstacle", lambda names, again=False: Problem(503, "no adapter", code="VFX_GAS_NO_CARD"))
    steam = mine("ring", gas=STEAM)
    del steam["vfx"]["textures"]
    steam["vfx"]["layers"] = [layer for layer in steam["vfx"]["layers"] if (layer.get("look") or {}).get("mask", {}).get("type") != "image"]
    studio.designs = {"x": _drawn_design("star")}
    for own, target, channel, code in ((mine("ring"), None, None, "IMAGE_GEN_NOT_CONFIGURED"), (mine("ring", gas=STEAM), None, MINE, "VFX_GAS_NO_CARD"),
                                       (steam, "godot", MINE, "VFX_GAS_NO_CARD")):
        studio.images.chosen = channel
        with pytest.raises(Problem) as stopped:
            compose_scene(studio.store, {"items": [{"prompt": "x"}, own], **({"target": target} if target else {})})
        assert stopped.value.code == code and not studio.planned and not studio.drawn

    # Without a picture to draw and without a bundle the scene is made, and says what this computer cannot show.
    for items in ([steam], [{**steam, "id": "again"}, {"prompt": "x"}]):
        made = compose_scene(studio.store, {"items": items})
        assert [(note["status"], note["code"]) for note in made["effects"]] == [("unsimulated", "VFX_GAS_NO_CARD")]
        assert any(steam["name"] in text and "no adapter" in text for text in made["warnings"])


def test_a_design_from_words_gets_the_names_the_scene_uses_and_a_name_of_its_own(studio, library):
    hero = {"id": "hero", "assetId": library[1]["id"], "events": [{"name": "hit", "frame": 40}]}
    held = json.loads((TESTS / "fixtures/vfx/held_lines.json").read_text(encoding="utf-8"))
    held["graph"]["design"]["markers"]["impact"] = {"phase": "on", "frame": 12}
    covering = synthetic("on_a_body")["graph"]
    held["graph"]["design"]["bodies"], held["graph"]["layers"] = covering["design"]["bodies"], [*held["graph"]["layers"], *covering["layers"]]
    studio.designs = {"x": held}
    made = compose_scene(studio.store, {"actors": [hero], "items": [{
        "prompt": "x", "name": "", "pointBindings": [bound("a"), bound("b")], "bodyBindings": [{"body": "b", "actorId": "hero"}, {"body": "a", "actorId": "hero"}],
        "triggerEvent": {"actorId": "hero", "eventName": "hit", "marker": "impact"}}]})
    (item,) = scenes.get_scene(studio.store, made["sceneId"], reveal=True)["scene"]["items"]
    assert studio.names == [(["a", "b"], ["b", "a"], ["impact"])]
    assert item["name"] == held["name"] and item["startFrame"] == 28 and len(item["pointBindings"]) == len(item["bodyBindings"]) == 2


@pytest.mark.parametrize("target, cause", [(None, Problem(502, "HTTP 500")), ("godot", OSError("disk full"))])
def test_an_agent_gets_the_paid_effects_back_whatever_went_wrong(studio, monkeypatch, target, cause):
    """Most errors of a provider have no code of their own."""
    studio.designs = {"x": _drawn_design("ring")}
    if target:
        monkeypatch.setattr(engines, "export", lambda *a, **k: (_ for _ in ()).throw(cause))
    else:
        studio.refused["ring"] = cause
    server = create_compact_mcp(studio.store)
    answer = asyncio.run(server.call_tool("scene", {"action": "compose", "params": {"items": [{"prompt": "x"}], **({"target": target} if target else {})}}))
    answer = answer[1] if isinstance(answer, tuple) else json.loads(answer[0].text)
    (row,) = answer["error"]["details"]["items"]
    assert not answer["ok"] and row["vfx"]["layers"] and ("textureId" in row["vfx"]["textures"]["ring"]) is bool(target)


def test_a_failed_export_hands_the_paid_design_back(studio, monkeypatch):
    studio.designs = {"x": _drawn_design("ring")}
    monkeypatch.setattr(engines, "export", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(Problem) as stopped:
        compose_scene(studio.store, {"items": [{"prompt": "x"}], "target": "godot"})
    assert "disk full" in str(stopped.value) and "textureId" in stopped.value.extra["items"][0]["vfx"]["textures"]["ring"]
