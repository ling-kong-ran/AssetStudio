"""What names a bone, a pose, a mask or a kind of asset: the map the user saved or the standard they chose. A word nobody
knows, or a store that fails, is an error over HTTP and MCP too."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from engine_clips import STANDARD, engine_character, engine_clip
from fastapi.testclient import TestClient
from motion_designs import design
from motion_fixtures import job_of, track
from PIL import Image

from core_daemon import (
    assemblies, blender, model_library, motion_doc, motion_edit, motion_engine, motion_library, motion_tools, production, scenes,
)
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store

TOKEN = "motion-library-token-0123456789abcdef"
LIFT = {"RightUpperArm": [(0, 0, 0), (-45, 0, 20)], "Spine": [(0, 0, 0), (10, 0, 0)]}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "store")


@pytest.fixture
def client(store):
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as api:
        yield api


def lift(name="Punch_Cross_Sword_Wave") -> bytes:
    """The right arm goes up; the name says something else."""
    return engine_clip(name, times=(0, 0.5), hips=[(0, 0, 0), (0, 0, 0.1)], turns=LIFT)


def kept(store, data, name="clip.glb", standard=STANDARD) -> str:
    return store.import_bytes(data, name, source="motion", skeleton_standard=standard)["id"]


def motion(store, action, **given) -> dict:
    answer = asyncio.run(create_compact_mcp(store).call_tool("motion", {"action": action, **given}))
    return answer[1] if isinstance(answer, tuple) else json.loads(answer[0].text)


def failing(message):
    def fail(*_args, **_kwargs):
        raise RuntimeError(message)
    return fail


# ------------------------------------------------------------------------------------------------------ which bone is which
def test_bone_names_mean_nothing_until_a_standard_is_chosen():
    gltf = {"nodes": [{"name": f"mixamorig:{bone}"} for bone in ("Hips", "Spine", "LeftArm", "RightArm")]}
    with pytest.raises(Problem) as refused:
        motion_edit.resolve_rig_map(gltf, candidate_nodes=[0, 1, 2, 3])
    assert (refused.value.status, refused.value.code) == (422, "RIG_MAP_REQUIRED")
    slots = motion_edit.resolve_rig_map(gltf, candidate_nodes=[0, 1, 2, 3], skeleton_standard="mixamo").slot_map
    assert (slots["hips"], slots["left_upper_arm"], slots["right_upper_arm"]) == (0, 2, 3)


def test_a_character_with_other_bone_names_moves_the_same_by_its_map(tmp_path):
    names = {joint: f"OpaqueBone_{i:02d}" for i, joint in enumerate(motion_engine.JOINT_ORDER)}
    source, plain, opaque = tmp_path / "clip.glb", tmp_path / "plain.glb", tmp_path / "opaque.glb"
    source.write_bytes(lift())
    plain.write_bytes(engine_character())
    opaque.write_bytes(engine_character(names=names))
    slots = {slot: names[bone] for slot, bone in motion_edit.SKELETON_STANDARD_MAPS[STANDARD].items()}

    def moved(target, **rig):
        return motion_edit._load_glb(motion_edit.retarget_motion(
            source, target, source_skeleton_standard=STANDARD, align_rest_pose=False, ground_feet=False, anti_clip=False, **rig))

    first = moved(plain, target_skeleton_standard=STANDARD)
    second = moved(opaque, bone_map={"version": 2, "rigType": "humanoid", "slotMap": slots})
    for joint, name in names.items():
        np.testing.assert_allclose(track(first, joint, "rotation"), track(second, name, "rotation"), atol=1e-6)


def test_a_saved_map_that_cannot_be_read_is_reported(store):
    model = kept(store, lift())
    motion_doc.save_bone_map(store, model, {"version": 2, "rigType": "humanoid", "slotMap": {"hips": "Hips"}})
    with motion_doc._connect(store) as connection:
        connection.execute("UPDATE bone_maps SET payload = '{bad json' WHERE model_id = ?", (model,))
        connection.commit()
    with pytest.raises(Problem) as refused:
        motion_doc.load_rig_profile(store, model)
    assert (refused.value.status, refused.value.code) == (422, "INVALID_RIG_PROFILE")


def test_a_library_that_fails_is_not_taken_for_a_missing_map(store, monkeypatch):
    def locked(_asset_id):
        raise Problem(500, "db locked", code="DB_ERROR")

    monkeypatch.setattr(store, "asset", locked)
    with pytest.raises(Problem) as failed:
        motion_edit.resolve_rig_map(motion_edit._load_glb(lift()).gltf, store=store, asset_id="a1", skeleton_standard=STANDARD)
    assert failed.value.code == "DB_ERROR"


def test_a_clip_is_not_mirrored_while_one_side_is_unknown(tmp_path):
    source = tmp_path / "partial.glb"
    source.write_bytes(lift())
    half = {"version": 2, "rigType": "humanoid", "slotMap": {"hips": "Hips", "left_upper_arm": "LeftUpperArm"}}
    with pytest.raises(Problem) as refused:
        motion_edit.mirror_motion(source, bone_map=half)
    assert (refused.value.status, refused.value.code) == (422, "RIG_MAP_REQUIRED")


def test_a_map_is_saved_over_mcp_and_http(store, client):
    model = kept(store, engine_character(), standard=None)
    assert not motion(store, "update_rig_map", asset_id=model, params={"skeletonStandard": "nonexistent_rig"})["ok"]
    assert store.asset(model).get("skeletonStandard") is None
    assert motion(store, "update_rig_map", asset_id=model, params={"skeletonStandard": STANDARD})["ok"]
    assert store.asset(model)["skeletonStandard"] == STANDARD
    saved = client.post(f"/production/motion/rig-map/{model}", json={"skeletonStandard": STANDARD, "boneMap": {}})
    assert saved.status_code == 200, saved.text
    assert saved.json()["skeletonStandard"] == STANDARD and saved.json()["coverage"]["matched"] == 17


# ------------------------------------------------------------------------------------------------------ words nobody knows
def test_unknown_words_are_refused(store, tmp_path):
    clip = tmp_path / "clip.glb"
    clip.write_bytes(lift("Punch_Jab"))
    for pose in ("auto", "magic_grip"):
        with pytest.raises(Problem) as refused:
            motion_edit.validate_hand_pose(pose, "leftHandPose")
        assert refused.value.code == "INVALID_HAND_POSE"
    with pytest.raises(Problem) as refused:
        motion_edit.apply_hand_pose_to_glb(clip, skeleton_standard=STANDARD)
    assert refused.value.code == "INVALID_HAND_POSE"
    assert not motion(store, "apply_hand_pose", asset_id=kept(store, lift()))["ok"]
    with pytest.raises(ValueError, match="root_motion_mode"):
        motion_edit.clean_motion_clip(clip, root_motion_mode="bogus", skeleton_standard=STANDARD)
    with pytest.raises(Problem) as refused:
        production.find_mannequin_glb("robot")
    assert refused.value.code == "INVALID_MANNEQUIN"


@pytest.mark.parametrize("wrong", [{"targetTris": "not_a_number"}, {"scale": "bad"}, {"scale": float("nan")}])
def test_a_model_variant_needs_real_numbers(wrong):
    with pytest.raises(Problem) as refused:
        model_library.resolve_pbr_variant_params(wrong)
    assert refused.value.code == "INVALID_VARIANT_PARAM"


def test_a_layer_covers_the_bones_of_its_mask(store):
    base, over = kept(store, engine_clip("base", frames=16)), kept(store, lift("over"))
    with pytest.raises(Problem) as refused:
        motion_library.blend_motion_layers(store, base, over, mask="magic_wings")
    assert refused.value.code == "INVALID_BLEND_MASK"
    for mask, bones, spine_moves in ((["right_upper_arm", "right_lower_arm"], 2, False), ("chain:right_upper_arm", 3, False),
                                     ("upper_body", 10, True)):
        made = motion_library.blend_motion_layers(store, base, over, mask=mask, weight=0.8)
        assert made["ok"] and made["blendedBones"] == bones, mask
        doc = motion_edit._load_glb(store.asset_path(made["asset"]["id"]))
        assert np.ptp(track(doc, "RightUpperArm", "rotation"), axis=0).max() > 0.1
        assert (np.ptp(track(doc, "Spine", "rotation"), axis=0).max() > 0.01) == spine_moves


# ------------------------------------------------------------------------------------------------------ failures arrive
def test_an_audit_says_what_it_could_not_draw_or_film(store, monkeypatch):
    engines = []

    def draw(_script, config, **_kwargs):
        engines.append(config["engine"])
        if config["engine"] == "BLENDER_WORKBENCH":
            raise blender.BlenderError("no graphics driver")
        folder = Path(config["outDir"])
        folder.mkdir(parents=True, exist_ok=True)
        views = [str(folder / f"{side}_00_f000.png") for side in ("front", "side")]
        for path in views:
            Image.new("RGB", (64, 64)).save(path)
        (folder / "audit_meta.json").write_text(json.dumps(
            {"startFrame": 0, "endFrame": 1, "charHeight": 1.7, "sheetFrames": [0], "videoFrames": [[0, *views]]}), encoding="utf-8")

    monkeypatch.setattr(blender, "executable", lambda _store=None: Path("blender"))
    monkeypatch.setattr(blender, "run_source", draw)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoWriter_fourcc=lambda *_: 0, VideoWriter=failing("codec unavailable")))
    audit = motion_tools.render_motion_audit(store, kept(store, lift()), make_mp4=True, mannequin="female")
    assert audit["ok"] and engines == ["BLENDER_WORKBENCH", "CYCLES"] and len(audit["warnings"]) == 2
    assert audit["videoPath"] is None and "codec unavailable" in audit["videoError"] and "codec unavailable" in audit["warnings"][1]
    sheet = Path(audit["frontSheetPath"])
    assert sheet.is_file() and store.exports / "motion_audits" in sheet.parents


def test_a_history_that_cannot_be_read_fails_the_curve_document(store, monkeypatch):
    clip = kept(store, lift())
    monkeypatch.setattr(store, "operation", failing("history db error"))
    answer = motion(store, "get_doc", asset_id=clip)
    assert not answer["ok"] and "history db error" in str(answer)


def test_a_clip_is_only_replaced_once_its_document_has_moved(store, client, monkeypatch):
    clip, save, saves = kept(store, lift()), motion_doc.save_doc, []

    def second_fails(target, doc):
        saves.append(doc)
        if len(saves) > 1:
            raise RuntimeError("doc migration failed")
        return save(target, doc)

    monkeypatch.setattr(motion_doc, "save_doc", second_fails)
    doc = client.get(f"/production/motion/doc/{clip}").json()
    doc.update(replaceSource=True, overrides=[{"frame": 0, "bone": "RightUpperArm", "rotation": [0.1305, 0, 0, 0.9914]}])
    job = job_of(client, client.post(f"/production/motion/doc/{clip}/commit", json=doc))
    assert job["status"] == "failed" and len(saves) == 2 and store.asset(clip)["id"] == clip


def test_a_result_whose_record_cannot_be_written_is_a_failure(store, client, monkeypatch):
    clip, model = kept(store, lift()), kept(store, engine_character(), "body.glb")
    monkeypatch.setattr(store, "update_asset_meta", failing("meta write failed"))
    job = job_of(client, client.post(f"/production/motion/retarget/{clip}", json={"modelId": model}))
    assert job["status"] == "failed" and "RuntimeError" in job["error"]


# ------------------------------------------------------------------------------------------------------ the library
def test_an_agent_reads_the_format_measures_a_design_and_saves_it(store):
    contract = motion(store, "contract")["data"]
    assert contract["format"] and "walk_cycle" in contract["clips"]
    given = design("walk")
    looked = motion(store, "check", params={"design": given})
    assert looked["ok"] and Path(looked["data"]["sheetPath"]).is_file() and not store.list_assets()
    for wrong in ({"design": given}, {"design": {**given, "style": "heavy"}, "category": "locomotion"}):
        assert not motion(store, "design", name="Stroll", params=wrong)["ok"]
    assert not store.list_assets()
    made = motion(store, "design", name="Stroll", params={"design": given, "category": "locomotion"})
    asset = made["data"]["asset"]
    assert asset["motionCategory"] == "locomotion"
    assert motion(store, "get_doc", asset_id=asset["id"])["data"]["design"] == given


def test_an_assembly_is_saved_listed_and_deleted_and_its_old_bake_goes_only_when_unused(store, client, monkeypatch):
    model, baked = kept(store, engine_character(), "body.glb"), kept(store, lift("old bake"), "old.glb")
    saved = client.post("/production/assemblies", json={
        "name": "Hero", "rigAssetId": model, "clips": [{"name": "Idle", "presetId": "casual_idle_breath"}], "tags": ["own"]})
    assert saved.status_code == 200, saved.text
    ident = saved.json()["assembly"]["id"]
    assert [row["id"] for row in client.get("/production/assemblies").json()["assemblies"]] == [ident]
    assert client.post(f"/production/assemblies/{ident}/delete", json={}).status_code == 200
    assert client.get("/production/assemblies").json()["assemblies"] == []

    hero = assemblies.save_assembly(store, name="Hero", rig_asset_id=model, clips=[], baked_asset_id=baked)
    monkeypatch.setattr(scenes, "models_in_use", failing("scene index unavailable"))
    with pytest.raises(RuntimeError, match="scene index unavailable"):
        assemblies.bake_assembly(store, hero["id"])
    assert store.asset(baked)  # whether a scene uses it is not known, so it stays


def test_the_kind_of_an_asset_is_what_the_caller_says_and_no_guess_from_its_file_name(store):
    for name, data in (("neon_sword.glb", engine_character(names={"Hips": "NeonSwordRoot"})), ("hero_idle.glb", engine_clip("Idle"))):
        assert store.import_bytes(data, name, source="tripo")["category"] == "uncategorized"
    named = store.import_bytes(engine_character(0.5), "neon_sword.glb", source="tripo", category="rigged_char")
    assert named["category"] == "rigged_char"


def test_assets_are_renamed_tagged_filtered_and_deleted_with_their_files(store, client):
    first, second, third = (kept(store, engine_clip(turns={"Head": [(0, 0, 5 * i)] * 30}), f"{i}.glb") for i in (1, 2, 3))
    changed = client.post(f"/assets/{first}/meta", json={"name": "施法.glb", "category": "character_anim", "tags": ["已验收", "Mixamo", "已验收"]})
    assert changed.status_code == 200, changed.text
    assert [changed.json()[key] for key in ("name", "category", "tags")] == ["施法.glb", "character_anim", ["已验收", "Mixamo"]]
    assert [a["id"] for a in client.get("/assets?category=character_anim&tag=Mixamo").json()["assets"]] == [first]
    file = store.objects / f"{store.asset(second)['sha256']}.glb"
    assert file.is_file()
    gone = client.post(f"/assets/{second}/delete", json={}).json()
    assert gone["deleted"] == [second] and gone["freedBytes"] > 0 and not file.exists()
    gone = client.post("/assets/batch-delete", json={"ids": [third, "glb-nonexistent"]}).json()
    assert gone["deleted"] == [third] and gone["skipped"] == ["glb-nonexistent"]
    assert [a["id"] for a in client.get("/assets").json()["assets"]] == [first]
