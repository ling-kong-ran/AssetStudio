"""What was made from a paid preset stays tied to it when it is handed on: to a workflow, to the library a second time, or
to the open workspace. A real HTTP cloud on loopback, no model and no browser."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cloud_fixture import make_synthetic_model_glb, seed_presets
from core_daemon import model_library, studio_agent, vfx_library
from core_daemon.store import Problem
from core_daemon.workflow import registry
from core_daemon.workflow.graphs import model_3d, scene
from core_daemon.workflow.model3d import deliver_steps
from core_daemon.workflow.scene_steps import steps as scene_steps
from glb_fixture import sample_glb
import test_workflow_motion_graph as motions
from test_workflow_motion_graph import blender  # noqa: F401  (fixture)
from test_workflow_vfx_graph import CATEGORY, drive, runtime, world  # noqa: F401  (fixtures)
from test_workflow_vfx_paid import OWN, PAID, kept, marked, shop as effects_shop, store  # noqa: F401  (fixtures)


@pytest.fixture(scope="module")
def shop(effects_shop):
    seed_presets(effects_shop, slugs={"plan_model_prop", "plan_motion_combo"})
    return effects_shop


@pytest.fixture
def paid_model(shop, store):
    return model_library.generate_builtin_model(store, "plan_model_prop")["asset"]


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
    assert again["protected"] and again["originPresets"] == ["model.plan_model_prop"]
    assert clear_copies(store, data) == [] and store.read_asset_bytes(again["id"], purpose="internal") == data


# ---------------------------------------------------------------- motions


def test_the_motion_workflow_keeps_no_clear_copy_of_a_paid_motion(store, runtime, blender, tmp_path):
    registry.register(motions.DEFN)
    clip = store.import_bytes(motions._motion_bytes(), "combo.glb", source="motion", skeleton_standard="assetstudio_engine",
                              origin_presets=["motion.plan_motion_combo"])
    hero = store.import_bytes(motions._model_bytes(tmp_path), "hero.glb", skeleton_standard="assetstudio_engine")
    given = {path for path in store.root.rglob("*") if path.is_file() and path.read_bytes()[:4] == b"glTF"}
    fix = {"edit": {"joint": "RightUpperArm", "frame": 12, "rotation": [10.0, 0.0, 0.0]}, "clean": True}

    def answer(item, nth):
        return {"action": "revise", "note": "arm goes through the body", "formValues": {"fix": fix}} if nth == 1 else {"action": "approve"}

    run, _, _ = motions.drive(store, {"motionId": clip["id"], "modelId": hero["id"], "clean": True}, {"mode": "key"}, answer)
    assert run["status"] == "completed", run["error"]
    kinds = [row.get("kind") for row in motions.operations(store)]
    assert {"motion_clean", "motion_edit", "motion_retarget", "pack_multiclip"} <= set(kinds)
    result = store.asset(run["output"]["digest"]["assetId"])
    assert result["protected"] and result["originPresets"] == ["motion.plan_motion_combo"]
    # The character is the person's own and lies there as it did; every other model on the disk is sealed.
    clear = {path for path in store.root.rglob("*") if path.is_file() and path.read_bytes()[:4] == b"glTF"}
    assert len(given) == 1 and sorted(path.name for path in clear - given) == []


# ---------------------------------------------------------------- scenes


def scene_with(graph, origin=None) -> dict:
    return {
        "name": "Gate", "fps": 30, "durationFrames": 60, "actors": [], "audioClips": [],
        "items": [{"id": "dome", "assetId": origin or "own-dome", "name": "Dome", "category": CATEGORY, "color": "#3366ff",
                   "vfx": graph, "startFrame": 0, "scale": 1.0, "intensity": 1.0, **({"originPreset": origin} if origin else {})}],
    }


def test_a_scene_workflow_keeps_no_clear_copy_of_a_paid_effect(store, runtime, monkeypatch):
    registry.register(scene.DEFINITION)
    # The pictures are not what this is about: they are drawn in a browser.
    monkeypatch.setattr(scene_steps, "_render_keyframes", lambda ctx, scene, frames, actors, effects: dict.fromkeys(frames, b"png"))
    graph = vfx_library.design("paid_dome")["graph"]
    # What the compiler has to say about a design may name one of its layers, so the marker stays with the picture only.
    graph["layers"][0]["name"] = "shell"
    run_id = runtime.start("scene.standard", {"name": "Gate", "target": "godot", "sampleFrames": [0, 20],
                                              "scene": scene_with(graph, "vfx.paid_dome")}, policy={"mode": "every"})["run_id"]
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run["error"]
    manifest = Path(run["output"]["digest"]["manifestPath"])
    assert '"accountCode"' in manifest.read_text(encoding="utf-8")
    bundle = manifest.parent.resolve()
    # The package was given out, with the account's leave; everything else on this computer is sealed.
    for path in list(bundle.rglob("*")):
        if path.is_file():
            path.unlink()
    text = kept(store, runtime, run_id)
    assert PAID not in text and graph["textures"]["ramp"]["url"] not in text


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
        return json.loads(studio_agent._called(store, "update_vfx_item", args, {}, commands, log))

    refused = told({"id": "dome", "originPreset": "vfx.free_dome", "name": "mine"})
    assert refused["ok"] is False and "originPreset" in refused["error"] and commands == []
    assert told({"id": "dome", "name": "mine"})["ok"] and commands == [{"type": "item.update", "id": "dome", "patch": {"name": "mine"}}]
