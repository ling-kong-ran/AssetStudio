"""What was made from a paid preset stays tied to it when it is handed on: to a workflow, to the library a second time, or
to the open workspace. A real HTTP cloud on loopback, no model and no browser."""
from __future__ import annotations

import asyncio
import io
import json
import time
import wave
from pathlib import Path

import pytest

from ai_stand_ins import png
from cloud_fixture import make_synthetic_model_glb, seed_presets
from core_daemon import designing, model_library, motion_library, scene_director, scenes, studio_agent, vfx_library
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.motion_design.rig import STANDARD
from core_daemon.scene_design import camera
from core_daemon.sound_design import library as sounds
from core_daemon.store import Problem
from core_daemon.workflow import registry
from core_daemon.workflow.graphs import model_3d, scene
from core_daemon.workflow.model3d import deliver_steps
from core_daemon.workflow.scene_steps import steps as scene_steps
from glb_fixture import sample_glb
from motion_designs import from_clip
from scene_fixtures import actor, effect, scene as whole_scene, shot
import test_workflow_motion_design as designs
import test_workflow_motion_graph as motions
from places import ROOT
from test_workflow_motion_graph import blender  # noqa: F401  (fixture)
from test_workflow_vfx_graph import CATEGORY, drive, runtime, world  # noqa: F401  (fixtures)
from test_workflow_vfx_paid import FREE, OWN, PAID, kept, lapse, marked, shop as effects_shop, store, web  # noqa: F401  (fixtures)


@pytest.fixture(scope="module")
def shop(effects_shop):
    seed_presets(effects_shop, slugs={"paid_model_prop", "paid_motion_combo"})
    return effects_shop


@pytest.fixture
def paid_model(shop, store):
    return model_library.generate_builtin_model(store, "paid_model_prop")["asset"]


def tone() -> bytes:
    data = io.BytesIO()
    with wave.open(data, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(44100)
        f.writeframes(b"\0\x01\0\xff" * 11025)
    return data.getvalue()


def clear_copies(store, data: bytes) -> list[str]:
    return [path.relative_to(store.root).as_posix() for path in store.root.rglob("*") if path.is_file() and data in path.read_bytes()]


# ---------------------------------------------------------------- models


def test_the_modelling_workflow_does_not_take_a_paid_model_apart_in_clear(store, runtime, paid_model, tmp_path):
    registry.register(model_3d.DEFINITION)
    data = store.read_asset_bytes(paid_model["id"], purpose="internal")
    for given in ({}, {"parts": ["body"], "prompt": "wider"}, {"deriveFromMaster": True}):
        with pytest.raises(Problem) as err:
            runtime.start("model_3d.standard", {"sourceAssetId": paid_model["id"], "assetType": "rigid_assembly", **given})
        assert (err.value.status, err.value.code) == (409, "PROTECTED_ASSET")
        assert paid_model["name"] in str(err.value)
    # A workflow that comes as data brings its own input check, so the step itself refuses too.
    with pytest.raises(Problem) as err:
        deliver_steps._resolve_arc_source({"sourceAssetId": paid_model["id"]}, store, tmp_path)
    assert err.value.code == "PROTECTED_ASSET" and not list(tmp_path.rglob("source_input.glb"))
    assert clear_copies(store, data) == [] and runtime.records.runs() == []


def test_the_modelling_workflow_still_takes_ones_own_model(store, tmp_path):
    own = store.import_bytes(sample_glb(), "own.glb")
    data = model_3d.DEFINITION.prepare(store, {"sourceAssetId": own["id"], "assetType": "rigid_assembly"})
    assert data["inputKind"] == "model"
    path, parent, _ = deliver_steps._resolve_arc_source(data, store, tmp_path)
    assert path.read_bytes() == sample_glb() and parent == own["id"]


@pytest.mark.parametrize("what", ["the preset itself", "made from it"])
@pytest.mark.parametrize("how", ["bytes", "file"])
def test_the_same_paid_model_saved_again_stays_sealed(store, paid_model, tmp_path, how, what):
    """As a file that has no parent and names no preset, for instance after a tool that changed nothing."""
    first = paid_model if what == "the preset itself" else store.import_bytes(
        make_synthetic_model_glb(77), "made.glb", parent_id=paid_model["id"])
    data = store.read_asset_bytes(first["id"], purpose="internal")
    if how == "bytes":
        again = store.import_bytes(data, "again.glb")
    else:
        file = tmp_path / "outside" / "again.glb"
        file.parent.mkdir()
        file.write_bytes(data)
        again = store.import_path(file)
    assert again["id"] == first["id"]
    assert again["protected"] and again["originPresets"] == ["model.paid_model_prop"]
    assert clear_copies(store, data) == [] and store.read_asset_bytes(again["id"], purpose="internal") == data


# ---------------------------------------------------------------- motions


def test_the_motion_workflow_keeps_no_clear_copy_of_a_paid_motion(store, runtime, blender):
    registry.register(motions.DEFN)
    clip = store.import_bytes(motions.cast_clip(), "combo.glb", source="motion", skeleton_standard="assetstudio_engine",
                              origin_presets=["motion.paid_motion_combo"])
    hero = store.import_bytes(motions.engine_character(a_pose=True), "hero.glb", skeleton_standard="assetstudio_engine")
    given = {path for path in store.root.rglob("*") if path.is_file() and path.read_bytes()[:4] == b"glTF"}
    fix = {"edit": {"joint": "RightUpperArm", "frame": 12, "rotation": [10.0, 0.0, 0.0]}, "clean": True}

    def answer(nth):
        return {"action": "revise", "note": "arm goes through the body", "formValues": {"fix": fix}} if nth == 1 else {"action": "approve"}

    run, _ = motions.drive(store, {"motionId": clip["id"], "modelId": hero["id"], "clean": True}, {"mode": "key"}, answer)
    assert run["status"] == "completed", run["error"]
    assert all(motions.operations(store, kind) for kind in ("motion_clean", "motion_edit", "motion_retarget", "pack_multiclip"))
    result = store.asset(run["output"]["digest"]["assetId"])
    assert result["protected"] and result["originPresets"] == ["motion.paid_motion_combo"]
    # The character is the person's own and lies there as it did; every other model on the disk is sealed.
    clear = {path for path in store.root.rglob("*") if path.is_file() and path.read_bytes()[:4] == b"glTF"}
    assert len(given) == 1 and sorted(path.name for path in clear - given) == []


def designed_motion(store, runtime, monkeypatch, workflow, context, answer):
    """One run of the box of the motion workshop; the model that designs is a fake, everything else is real."""
    model = designs.Model()
    model.answers = [answer]
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(designing, "ask_once", model)
    registry.load_builtin()
    run, _ = designs.drive(runtime, workflow, {"prompt": "bend over", "context": context})
    return designs.delivered(store, run)


def bending(clip: str, seconds: float = 0.6) -> dict:
    return from_clip(clip, seconds, chest=[{"t": 0, "turn": [5, 0, 0]}, {"t": seconds, "turn": [5, 0, 0]}])


def clear_models(store) -> list[str]:
    return sorted(path.relative_to(store.root).as_posix() for path in store.root.rglob("*") if path.is_file() and b"glTF" in path.read_bytes())


@pytest.mark.parametrize("origin", ["motion.paid_motion_combo", None])
def test_a_motion_designed_on_a_recorded_one_comes_from_where_that_came_from(store, runtime, monkeypatch, origin):
    data = motion_library.load_preset_glb_bytes("punch_jab")
    clip = store.import_bytes(data, "jab.glb", source="motion", skeleton_standard=STANDARD, motion_category="combat",
                              **({"origin_presets": [origin]} if origin else {}))
    given = clear_models(store)
    assert len(given) == (0 if origin else 1)
    first = designed_motion(store, runtime, monkeypatch, "motion.edit", {"assetId": clip["id"]}, bending("current"))
    # A later change starts from the design and still plays the recorded motion below it.
    second = designed_motion(store, runtime, monkeypatch, "motion.edit", {"assetId": first["id"]}, bending("current", 0.5))
    for record in (first, second):
        assert bool(record["protected"]) == bool(origin) and (record.get("originPresets") or []) == ([origin] if origin else [])
    assert len(clear_models(store)) == (0 if origin else 3)


def test_a_motion_put_on_a_paid_character_comes_from_that_character(shop, store, runtime, monkeypatch):
    body = (ROOT / "bridges/mannequins/female_mannequin.glb").read_bytes()
    hero = store.import_bytes(body, "hero.glb", skeleton_standard="assetstudio_mannequin", origin_presets=["model.paid_model_prop"])
    record = designed_motion(store, runtime, monkeypatch, "motion.make", {"targetModelId": hero["id"]}, bending("casual_idle_breath"))
    assert record["category"] == "character_anim" and record["protected"] and record["originPresets"] == ["model.paid_model_prop"]
    assert clear_models(store) == []


def test_without_the_right_to_use_it_a_paid_motion_is_not_changed(shop, store, runtime, monkeypatch):
    clip = store.import_bytes(motion_library.load_preset_glb_bytes("punch_jab"), "jab.glb", source="motion", skeleton_standard=STANDARD,
                              origin_presets=["motion.paid_motion_combo"])
    lapse(shop, store)
    registry.load_builtin()
    with pytest.raises(Problem) as err:
        runtime.start("motion.edit", {"prompt": "bend over", "context": {"assetId": clip["id"]}})
    assert err.value.code == "NOT_ENTITLED" and runtime.records.runs() == []


# ---------------------------------------------------------------- scenes


def scene_with(graph, origin=None) -> dict:
    return whole_scene(frames=60, items=[effect("dome", vfx=graph, **({"assetId": origin, "originPreset": origin} if origin else {}))])


@pytest.fixture
def stage(monkeypatch):
    """The pictures of a scene are not what this is about: they are drawn in a browser."""
    registry.register(scene.DEFINITION)
    monkeypatch.setattr(scene_steps.look, "stills", lambda store, scene, track, data, frames, **_: dict.fromkeys(frames, png()))


def paid_dome(**design) -> dict:
    graph = vfx_library.design("paid_dome")["graph"]
    graph["layers"][0]["name"] = "shell"  # the compiler may name a layer; the marker stays with the picture
    graph["design"].update(design)
    return graph


def packed(run) -> None:
    """Takes away what was given out with the account's leave, so that only what this computer keeps is left."""
    for path in Path(run["output"]["digest"]["manifestPath"]).parent.resolve().rglob("*"):
        if path.is_file():
            path.unlink()


def test_a_scene_workflow_keeps_no_clear_copy_of_a_paid_effect(store, runtime, stage):
    graph = paid_dome()
    run_id = runtime.start("scene.standard", {"target": "godot", "sampleFrames": [0, 20],
                                              "scene": scene_with(graph, "vfx.paid_dome")}, policy={"mode": "every"})["run_id"]
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run["error"]
    assert '"accountCode"' in Path(run["output"]["digest"]["manifestPath"]).read_text(encoding="utf-8")
    packed(run)
    text = kept(store, runtime, run_id)
    assert PAID not in text and graph["textures"]["ramp"]["url"] not in text


def test_effects_made_on_the_way_are_kept_without_a_clear_copy_of_the_paid_one_beside_them(store, runtime, world, stage, monkeypatch):
    graph, save, asked = paid_dome(), scene_steps.scene_compose.scenes.save_scene, []

    def breaks(*args, **kwargs):
        asked.append(1)
        if len(asked) == 1:
            raise Problem(503, "the disk was away for a moment")
        return save(*args, **kwargs)

    monkeypatch.setattr(scene_steps.scene_compose.scenes, "save_scene", breaks)
    dome = {"id": "dome", "assetId": "vfx.paid_dome", "originPreset": "vfx.paid_dome", "name": "Dome", "category": CATEGORY, "color": "#3366ff", "vfx": graph}
    run_id = runtime.start("scene.standard", {"target": "godot", "sampleFrames": [0], "items": [dome, {"id": "words", "prompt": "a small flash"}]},
                           policy={"mode": "auto"})["run_id"]
    assert drive(runtime, run_id)[0]["status"] == "failed" and len(world.questions) == 1
    assert PAID not in kept(store, runtime, run_id)
    # What was made is there for the next try, the paid one with it.
    runtime.recover(run_id)
    end = time.monotonic() + 40
    while runtime.records.run(run_id)["status"] != "completed" and time.monotonic() < end:
        time.sleep(0.05)
    run = runtime.records.run(run_id)
    assert run["status"] == "completed", run["error"]
    assert len(world.questions) == 1
    items = scenes.get_scene(store, run["output"]["digest"]["sceneId"], reveal=True)["scene"]["items"]
    assert [item.get("originPreset") for item in items] == ["vfx.paid_dome", None] and items[0]["vfx"] == graph
    packed(run)
    assert PAID not in kept(store, runtime, run_id)


def test_a_shot_of_a_paid_effect_is_measured_even_where_the_package_goes_without_it(store, runtime, stage):
    made = scene_with(paid_dome(), "vfx.paid_dome")
    made["shots"] = [shot(subjects=["dome"])]
    own = store.import_bytes(sample_glb(), "own.glb")
    made["actors"] = [actor("own", own["id"])]
    found = {}
    for origin in ("vfx.paid_dome", None):
        if origin is None:
            made["items"][0] = {key: value for key, value in made["items"][0].items() if key != "originPreset"} | {"assetId": "designed.dome"}
        run_id = runtime.start("scene.standard", {"target": "blender", "leaveOut": ["effects"], "sampleFrames": [0], "scene": made}, policy={"mode": "every"})["run_id"]
        run, asked = drive(runtime, run_id)
        found[origin] = [row["data"]["frameChecks"]["warnings"] for row in asked if "frameChecks" in row["data"]]
    assert found["vfx.paid_dome"] and found["vfx.paid_dome"] == found[None]


def test_an_agent_that_checks_the_shots_of_a_saved_scene_gets_the_size_of_a_paid_effect_and_not_its_design(store, stage):
    made = scene_with(paid_dome(), "vfx.paid_dome")
    made["shots"] = [shot(subjects=["dome"])]
    saved = scenes.save_scene(store, name="Dome", scene=made)
    as_agent = MCP_CLIENT_INFO.set({"mcp": True})
    try:
        result = asyncio.run(create_compact_mcp(store).call_tool("scene", {"action": "check_shots", "scene_id": saved["id"]}))
    finally:
        MCP_CLIENT_INFO.reset(as_agent)
    text = (result[0] if isinstance(result, tuple) else result)[0].text
    answer = json.loads(text)
    assert answer["ok"], answer
    assert answer["data"]["boxes"]["dome"]["min"][1] < answer["data"]["boxes"]["dome"]["max"][1]
    assert answer["data"]["findings"] == camera.bake(store, made)["findings"] and PAID not in text


def test_a_note_on_a_frame_still_finds_the_moments_of_a_paid_effect(store, runtime, stage, monkeypatch):
    sound = sounds.add_file(store, data=tone(), name="Tone", category="sfx")
    made = scene_with(paid_dome(markers={"burst": {"phase": "hold", "frame": 12}}), "vfx.paid_dome")
    made["items"][0]["sounds"] = [{"id": "boom", "audioIds": [sound["id"]], "when": {"type": "marker", "name": "burst"}, "volume": 1, "spread": 0, "seed": 0}]
    monkeypatch.setattr(scene_director, "plan_scene_edit", lambda *a, **k: [{"targetId": "dome", "field": "startFrame", "op": "set", "value": 10}])
    answers = iter([{"action": "revise", "note": "later"}, {"action": "approve"}])
    run_id = runtime.start("scene.standard", {"target": "godot", "sampleFrames": [0], "scene": made}, policy={"mode": "key"})["run_id"]
    run, asked = drive(runtime, run_id, lambda request: next(answers))
    assert run["status"] == "completed", run["error"]
    (edit,) = asked[1]["data"]["editResults"]
    assert edit["ok"] and edit["warnings"] == []
    placed = scenes.get_scene(store, run["output"]["digest"]["sceneId"], reveal=True)["scene"]
    assert [clip["startFrame"] for clip in placed["audioClips"]] == [22]
    packed(run)
    assert PAID not in kept(store, runtime, run_id)


def test_a_scene_run_started_again_takes_the_sealed_effect_of_the_first(shop, store, runtime, world, stage):
    graph = paid_dome()
    dome = {"id": "dome", "assetId": "vfx.paid_dome", "originPreset": "vfx.paid_dome", "name": "Dome", "category": CATEGORY, "color": "#3366ff", "vfx": graph}
    for given in ({"scene": scene_with(graph, "vfx.paid_dome")}, {"items": [dome]}):
        first = runtime.start("scene.standard", {"target": "godot", "sampleFrames": [0], **given}, policy={"mode": "auto"})["run_id"]
        assert drive(runtime, first)[0]["status"] == "completed"
        run, _ = drive(runtime, runtime.start_again(first)["run_id"])
        assert run["status"] == "completed", run["error"]
        (item,) = scenes.get_scene(store, run["output"]["digest"]["sceneId"], reveal=True)["scene"]["items"]
        assert item["originPreset"] == "vfx.paid_dome" and item["vfx"] == graph
        for ident in (first, run["run_id"]):
            packed(runtime.records.run(ident))
        assert all(PAID not in kept(store, runtime, ident) for ident in (first, run["run_id"]))
    lapse(shop, store)
    run, _ = drive(runtime, runtime.start_again(first)["run_id"])
    assert run["status"] == "failed" and not list(store.root.rglob("source.json"))


# ---------------------------------------------------------------- a game project


@pytest.mark.parametrize("origin", ["vfx.paid_dome", "vfx.free_dome", None])
def test_an_effect_sent_into_a_game_project_passes_the_gate_once(shop, store, web, tmp_path, origin):
    paid = origin == "vfx.paid_dome"
    graph = vfx_library.design(origin.removeprefix("vfx."))["graph"] if origin else marked(OWN)
    game = tmp_path / "game"
    game.mkdir()
    (game / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    item = {"id": "e1", "name": "Dome", "category": CATEGORY, "color": "#3366ff", "graph": graph, **({"originPreset": origin} if paid else {})}
    sent = web.post("/production/vfx/send/godot", json={"item": item, "projectPath": str(game)})
    assert sent.status_code == 200, sent.text
    exports = shop.client.get(f"/ops/assets/exports?account={store.account_id}", headers=shop.ops).json()["exports"]
    assert [(row["assetId"], row["target"]) for row in exports] == ([("vfx.paid_dome", "vfx_godot")] if paid else [])
    folder = Path(sent.json()["path"])
    manifest, source = (json.loads((folder / name).read_text(encoding="utf-8")) for name in ("manifest.json", "source.json"))
    assert ("accountCode" in manifest) == paid and manifest["licenceUntil"] == "perpetual"
    assert source["graph"] == graph and source.get("originPreset") == (origin if paid else None)
    # What the project got was given out; beside it nothing of the design is left on this computer.
    marker = PAID if paid else FREE if origin else OWN
    assert [path for path in store.root.rglob("*") if path.is_file() and marker.encode() in path.read_bytes()] == []
    assert {path.parent for path in game.rglob("*") if path.is_file() and marker.encode() in path.read_bytes()} == {folder}


def test_an_effect_the_account_may_not_use_any_more_is_not_sent(shop, store, web, tmp_path):
    graph = vfx_library.design("paid_dome")["graph"]
    (tmp_path / "game").mkdir()
    (tmp_path / "game/project.godot").write_text("config_version=5\n", encoding="utf-8")
    lapse(shop, store)
    item = {"id": "e1", "name": "Dome", "category": CATEGORY, "color": "#3366ff", "graph": graph, "originPreset": "vfx.paid_dome"}
    refused = web.post("/production/vfx/send/godot", json={"item": item, "projectPath": str(tmp_path / "game")})
    assert (refused.status_code, refused.json()["code"]) == (403, "NOT_ENTITLED")
    assert [path.name for path in (tmp_path / "game").rglob("*")] == ["project.godot"]


# ---------------------------------------------------------------- the open workspace


@pytest.mark.parametrize("patch", [
    {"originPreset": None}, {"originPreset": "vfx.free_dome"}, {"previewOnly": False, "name": "mine"}, {"previewWatermarked": None},
    {"vfxProtected": None}, {"vfxWithheld": False},
])
def test_a_command_cannot_say_where_an_effect_came_from(store, patch):
    with pytest.raises(Problem) as err:
        store.submit("c1", {"type": "item.update", "id": "dome", "patch": patch})
    assert (err.value.status, err.value.code) == (422, "VFX_ORIGIN")
    assert next(key for key in patch if key != "name") in str(err.value)
    assert store.submit("c1", {"type": "item.update", "id": "dome", "patch": {"name": "mine", "vfx": marked(OWN)}})["status"] == "queued"


def test_the_assistant_cannot_say_it_either(store):
    commands, log = [], []

    def told(args):
        return studio_agent._exec_tool(store, "update_vfx_item", args, {}, commands, log)

    refused = told({"id": "dome", "originPreset": "vfx.free_dome", "name": "mine"})
    assert refused["ok"] is False and "originPreset" in refused["error"] and commands == []
    assert told({"id": "dome", "name": "mine"})["ok"] and commands == [{"type": "item.update", "id": "dome", "patch": {"name": "mine"}}]
