"""What names a bone, a pose, a mask or a kind of asset: the map the user saved or the standard they chose. A word nobody
knows, or a store that fails, is an error over HTTP and MCP too."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from engine_clips import STANDARD, engine_character, engine_clip
from fastapi.testclient import TestClient
from motion_designs import design, plain_pictures
from motion_fixtures import job_of, track
from PIL import Image
from places import ROOT
from test_motion_levels import BODY, standing

from core_daemon import (
    assemblies, blender, model_library, motion_doc, motion_edit, motion_engine, motion_library, motion_tools, production, scenes,
)
from core_daemon.api import create_app
from core_daemon.editors import discover_editor
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.motion_design import clips, make, rig, skin
from core_daemon.store import Problem, Store
from core_daemon.workflow.graphs import motion as graph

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
    with motion_doc._open(store) as connection, connection:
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


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_duplicate_names_are_not_decided_by_skin_order_or_the_clip_that_plays(order):
    name = motion_edit.SKELETON_STANDARD_MAPS[BODY]["hips"]
    gltf = {"nodes": [{"name": name}, {"name": name}], "skins": [{"joints": [i]} for i in order],
            "animations": [{"channels": [{"target": {"path": "rotation", "node": order[0]}}]}]}

    def resolved(**kwargs):
        return motion_edit.resolve_rig_map(gltf, asset_id="here", skeleton_standard=BODY, **kwargs).slot_map

    for params in ({}, {"bone_map": {"hips": name}}, {"bone_map": {"hips": "missing"}},
                   *({"bone_map": {"hips": {"assetId": asset, "node": i}}}
                     for asset, i in [("here", False), ("here", -1), ("here", 2), ("other", 0)])):
        with pytest.raises(Problem, match="hips") as refused:
            resolved(**params)
        assert refused.value.code == "RIG_MAP_REQUIRED"
    for i in order:
        assert resolved(bone_map={"hips": {"assetId": "here", "node": i}}) == {"hips": i}
    with pytest.raises(Problem):
        motion_edit._find_joint_node(gltf, name)
    with pytest.raises(Problem):
        motion_edit._socket_node(gltf["nodes"], {}, name)
    assert motion_edit._find_joint_node(gltf, name, rig_map={"hips": order[1]}) == order[1]
    assert motion_edit._socket_node(gltf["nodes"], {"hips": order[1]}, name) == order[1]
    gltf["extensions"] = {"VRMC_vrm": {"humanoid": {"humanBones": {"hips": {"node": 1}}}}}
    assert resolved() == {"hips": 1}
    assert resolved(bone_map={"hips": name}) == {"hips": 1}
    assert resolved(bone_map={"hips": {"assetId": "here", "node": 0}}) == {"hips": 0}


def two_skins(store, *, joint_name=None):
    """An extra rig appends a second hips node but its skin and scene root occur first."""
    body = motion_edit._load_glb(ROOT / "bridges/mannequins/female_mannequin.glb")
    gltf, nodes = body.gltf, body.gltf["nodes"]
    hips = motion_edit.resolve_rig_map(gltf, skeleton_standard=BODY).slot_map["hips"]
    other = len(nodes)
    nodes.append({"name": joint_name or nodes[hips]["name"]})
    gltf["scenes"][gltf["scene"]]["nodes"].insert(0, other)
    gltf["skins"].insert(0, {"joints": [other]})
    for node in nodes:
        if "skin" in node:
            node["skin"] += 1
    asset = kept(store, motion_edit._dump_glb(body), "body.glb", BODY)
    return asset, hips, other


def test_the_inspector_can_repair_a_saved_ambiguous_name_and_rejects_stale_requests(store, client):
    asset, hips, other = two_skins(store)
    route = f"/production/motion/rig-map/{asset}"
    motion_doc.save_bone_map(store, asset, {"hips": "Hips", "head": "Head"})
    info = client.get(route).json()
    assert info["needsRigMap"] and set(info["mappingIssues"]) == {"hips"}
    assert "hips" not in info["effectiveMap"] and "hips" not in info["spatialProposal"]
    assert info["effectiveMap"]["head"] == "Head"
    choices = {row["node"]: row["reference"] for row in info["hierarchy"] if row["name"] == "Hips"}
    assert choices == {i: {"assetId": asset, "node": i} for i in (hips, other)}
    assert motion(store, "get_rig_map", asset_id=asset)["data"]["mappingIssues"] == info["mappingIssues"]
    request = {"prompt": "move", "context": {"targetModelId": asset}}
    with pytest.raises(Problem, match="hips"):
        graph.prepare(store, request)
    with pytest.raises(Problem, match="hips"):
        graph.prepare(store, {"prompt": "revise", "context": {"assetId": kept(store, lift()), "targetModelId": asset}})
    fixed = {"hips": choices[hips], "head": "Head"}
    saved = client.post(route, json={"boneMap": fixed})
    assert saved.status_code == 200, saved.text
    assert saved.json()["effectiveNodes"]["hips"] == hips and not saved.json()["mappingIssues"]
    assert graph.prepare(store, request)["modelId"] == asset
    change = motion(store, "update_rig_map", asset_id=asset, params={"boneMap": fixed})
    assert change["ok"] and change["data"]["savedMap"] == fixed
    newer, *_ = two_skins(store, joint_name="different")
    for bad in ("Hips", "missing", {"assetId": newer, "node": hips}, {"assetId": asset, "node": True}):
        assert client.post(route, json={"boneMap": {"hips": bad}, "skeletonStandard": ""}).status_code == 422
        assert not motion(store, "update_rig_map", asset_id=asset, params={"boneMap": {"hips": bad}})["ok"]
        assert motion_doc.load_rig_profile(store, asset)["slotMap"] == fixed
        assert store.asset(asset)["skeletonStandard"] == BODY
    with pytest.raises(Problem):
        motion_doc.copy_rig_profile(store, asset, newer)
    assert motion_doc.load_rig_profile(store, newer) is None
    assert client.post(f"/production/motion/rig-map/{newer}", json={"boneMap": fixed}).status_code == 422
    trial = client.get(route, params={"skeletonStandard": ""}).json()
    assert trial["skeletonStandard"] is None and trial["savedMap"] == fixed
    assert store.asset(asset)["skeletonStandard"] == BODY
    assert client.post(route, json={"skeletonStandard": BODY}).json()["savedMap"] == fixed


def test_target_review_resumed_design_local_edit_and_export_use_the_chosen_node(store, client):
    asset, hips, other = two_skins(store)
    motion_edit.save_target_rig(store, asset, {"hips": {"assetId": asset, "node": hips}})
    design = standing(.13, 0)
    solved, _ = make.checked(design, {}, store)
    build = dict(solved=solved, model_id=asset, name="two rigs")
    candidate = make.build(store, design, {}, **build)
    views = skin.Views(candidate.data, store=store, asset_id=asset)
    assert views.clip.rig["hips"] == hips
    assert sum(row.part in ("leftFoot", "rightFoot") for row in views.contacts(design, solved)) == 2
    result = make.save(store, design, {}, category="locomotion", reviewed=candidate.sha256, **build)["id"]
    assert motion_doc.load_rig_profile(store, result)["slotMap"]["hips"] == {"assetId": result, "node": hips}
    assert clips.opened(store, {"assetId": result})["motion"].hips.shape == solved.motion.hips.shape
    context = {"assetId": result, "joints": ["hips"]}
    resumed = graph.prepare(store, {"prompt": "move", "context": context})
    assert resumed["modelId"] == result
    changed = standing(.07, .12)
    changed["rightHand"] = [{"t": 0, "in": "world", "at": [-.42, 1.18, .28]}]
    changed_solved, _ = make.checked(changed, {}, store)

    def revised(mark):
        edit = make.build(store, changed, {}, solved=changed_solved, name="edit", model_id=result, parent_id=result, mark=mark)
        return motion_edit._SampledClip(motion_edit._load_glb(edit.data), 0, rig.FPS, store=store, asset_id=result)

    clip, expected = revised(resumed["mark"]), revised(None)
    assert (hips, "translation") in clip.channels and not any(i == other for i, _ in clip.channels)
    assert np.linalg.norm(expected.track(hips, "translation") - views.clip.track(hips, "translation")) > .01
    np.testing.assert_allclose(clip.track(hips, "translation"), expected.track(hips, "translation"), atol=1e-6)
    np.testing.assert_allclose(clip.track(hips, "rotation"), expected.track(hips, "rotation"), atol=1e-6)
    foot = clip.rig["left_foot"]
    np.testing.assert_allclose(clip.track(foot, "rotation"), expected.track(foot, "rotation"), atol=1e-6)
    arm = clip.rig["right_upper_arm"]
    assert np.linalg.norm(expected.track(arm, "rotation") - views.clip.track(arm, "rotation")) > .01
    np.testing.assert_allclose(clip.track(arm, "rotation"), views.clip.track(arm, "rotation"), atol=1e-6)
    for fmt in ("glb", "bvh"):
        response = client.post("/production/motion/export", json={"motionIds": [result], "format": fmt, "skeletonStandard": "ue5"})
        assert response.status_code == 200, response.text
        data = client.get(response.json()["downloadUrl"]).content
        if fmt == "glb":
            nodes = motion_edit._load_glb(data).gltf["nodes"]
            assert (nodes[hips]["name"], nodes[other]["name"]) == ("pelvis", "Hips")
        else:
            assert b"ROOT pelvis" in data


def test_request_only_retarget_choice_is_kept_by_the_result_and_leaves_the_original_untouched(store):
    asset, hips, _ = two_skins(store)
    solved, _ = make.checked(standing(.06, 0), {}, store)
    clip = kept(store, rig.write_clip(solved.motion, "stepping"), standard=rig.STANDARD)
    request = production.MotionRetargetRequest(modelId=asset, boneMap={"hips": {"assetId": asset, "node": hips}})
    result = production.retarget_motion_asset(store, clip, request)["id"]
    assert motion_doc.load_rig_profile(store, asset) is None
    assert motion_doc.load_rig_profile(store, result)["slotMap"]["hips"] == {"assetId": result, "node": hips}
    make.check_target(store, result)


@pytest.mark.blender
def test_blender_tracks_the_mapped_character_through_import_review_and_reordered_export(store, tmp_path):
    from core_daemon import rig_linter

    if not discover_editor("blender", probe_version=False).get("available"):
        pytest.skip("Blender is not installed")
    asset, hips, _ = two_skins(store)
    motion_edit.save_target_rig(store, asset, {"hips": {"assetId": asset, "node": hips}})
    design = standing(.13, 0)
    solved, _ = make.checked(design, {}, store)
    result = make.save(store, design, {}, solved=solved, name="review", model_id=asset, category="locomotion")["id"]
    report = rig_linter.diagnose_asset(store, result)
    assert report["boneCount"] > 1 and report["charHeight"] > 1 and report["checkedFrames"] == len(solved.motion.hips)
    path = store.asset_path(result)
    original = path.read_bytes()
    doc = motion_edit._load_glb(path)
    slots = motion_edit.resolve_rig_map(doc.gltf, store=store, asset_id=result).slot_map
    config = motion_tools.blender_joints(doc, path, tmp_path, slots)
    config.update(outDir=str(tmp_path), numFrames=4, makeMp4=False, includeHandCloseup=True,
                  fps=30, frameWidth=96, frameHeight=96, engine="CYCLES")
    meta = tmp_path / "audit_meta.json"
    blender.run_source(motion_tools._BLENDER_AUDIT_SCRIPT, config, cwd=tmp_path, what="review", writes=[meta],
                       reads=[Path(config["glbPath"])], store=store)
    frames = json.loads(meta.read_text("utf8"))["handFrames"]
    assert len(frames) == 4 and all(Path(image).is_file() for _, image in frames)
    repaired = rig_linter.repair_asset(store, result)["asset"]["id"]
    info = motion_edit.inspect_target_rig(store.asset_path(repaired), store=store, asset_id=repaired)
    assert not info["mappingIssues"]
    index = info["effectiveNodes"]["hips"]
    assert info["savedMap"]["hips"] == {"assetId": repaired, "node": index}
    cleaned = motion_edit._load_glb(store.asset_path(repaired))
    assert len(cleaned.gltf["nodes"][index]["children"]) > 1
    assert "as_joint_" not in json.dumps(cleaned.gltf)
    assert store.asset_path(result).read_bytes() == original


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


def test_a_clip_is_only_replaced_once_its_document_is_kept(store, client, monkeypatch):
    clip = kept(store, lift())
    monkeypatch.setattr(motion_doc, "save_doc", failing("the document cannot be written"))
    doc = client.get(f"/production/motion/doc/{clip}").json()
    doc.update(replaceSource=True, overrides=[{"frame": 0, "bone": "RightUpperArm", "rotation": [0.1305, 0, 0, 0.9914]}])
    job = job_of(client, client.post(f"/production/motion/doc/{clip}/commit", json=doc))
    assert job["status"] == "failed" and [row["id"] for row in store.list_assets()] == [clip]


def test_a_result_whose_record_cannot_be_written_is_a_failure(store, client, monkeypatch):
    clip, model = kept(store, lift()), kept(store, engine_character(), "body.glb")
    monkeypatch.setattr(store, "update_asset_meta", failing("meta write failed"))
    job = job_of(client, client.post(f"/production/motion/retarget/{clip}", json={"modelId": model}))
    assert job["status"] == "failed" and "RuntimeError" in job["error"]


# ------------------------------------------------------------------------------------------------------ the library
def test_an_agent_reads_the_format_measures_a_design_and_saves_it(store, monkeypatch):
    plain_pictures(monkeypatch)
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


def test_a_motion_script_is_checked_and_computes_only_an_editable_design(store, monkeypatch):
    plain_pictures(monkeypatch)
    assert "design" in motion(store, "contract")["data"]["script"]
    before, after, calls = design("walk"), design("walk"), []
    after["beats"][0]["name"] = "revised"

    def run(_source, job, *, writes, **kwargs):
        calls.append(job)
        assert set(job) == {"script", "variable", "before", "out"} and job["variable"] == "design"
        writes[0].write_text(json.dumps(after if job["before"] else before), encoding="utf-8")

    monkeypatch.setattr(blender, "run_source", run)
    for wrong in ({"script": None}, {"script": 1}, {"script": ""}, {"script": "import os"}, {"script": "pass", "design": before}):
        assert not motion(store, "check", params=wrong)["ok"]
    assert not calls and not store.list_assets()
    checked = motion(store, "check", name="Walk", params={"script": f"design = {before!r}"})["data"]
    assert checked["design"] == before and calls[0]["before"] is None and not store.list_assets()
    saved = motion(store, "design", name="Walk", params={"design": checked["design"], "category": "locomotion", "reviewed": checked["sha256"]})
    parent = saved["data"]["asset"]["id"]
    assert len(calls) == 1
    changed = motion(store, "design", name="Again", asset_id=parent,
                     params={"script": "design['beats'][0]['name'] = 'revised'", "category": "locomotion"})
    assert calls[1]["before"] == before
    assert motion(store, "get_doc", asset_id=changed["data"]["asset"]["id"])["data"]["design"] == after
    assert motion(store, "get_doc", asset_id=parent)["data"]["design"] == before


def test_a_targeted_check_and_delivery_share_the_exact_skinned_motion(store, tmp_path, monkeypatch):
    from core_daemon import agent_files

    target = store.import_bytes((ROOT / "bridges/mannequins/male_mannequin.glb").read_bytes(), "actor.glb",
                                source="local", skeleton_standard="assetstudio_mannequin")["id"]
    monkeypatch.setattr(agent_files, "preview_folder", lambda _: tmp_path / "session")
    given = {"seconds": .1, "loop": False, "beats": [{"t": 0, "name": "start", "shows": "turn"}],
             "chest": [{"t": 0, "turn": [0, 0, 0]}, {"t": .1, "turn": [0, 10, 0]}]}
    args = {"target_model_id": target, "name": "Turn"}
    result = motion(store, "check", params={"design": given}, **args)
    assert result["ok"], result
    checked = result["data"]
    assert checked["frames"] == 4 and Path(checked["videoPath"]).is_file()
    assert Path(checked["sheetPath"]).is_relative_to(tmp_path / "session") and not list((tmp_path / "session").rglob("*.glb"))
    assert len(store.list_assets()) == 1
    params = {"design": given, "category": "combat", "reviewed": checked["sha256"]}
    edited = {**given, "chest": [{"t": 0, "turn": [0, 0, 0]}, {"t": .1, "turn": [0, -10, 0]}]}
    changed = motion(store, "design", params={**params, "design": edited}, **args)
    assert not changed["ok"] and "MOTION_REVIEW_CHANGED" in str(changed) and len(store.list_assets()) == 1
    result = motion(store, "design", params=params, **args)
    assert result["ok"], result
    saved = result["data"]["asset"]
    assert saved["category"] == "character_anim"
    assert hashlib.sha256(store.read_asset_bytes(saved["id"])).hexdigest() == checked["sha256"]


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
