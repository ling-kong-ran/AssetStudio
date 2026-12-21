"""Contract & counterexample tests for the motion / rig / bone explicitness cleanup."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_daemon import (
    ik_solver,
    model_library,
    motion_doc,
    motion_edit,
    motion_engine,
    motion_library,
    motion_tools,
    production,
    scene_runtime,
)
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store


def _engine_clip(name: str = "Punch_Cross_Sword_Wave") -> bytes:
    return motion_engine.text_motion_glb(
        {
            "name": name,
            "fps": 30,
            "duration": 0.5,
            "poses": [
                {"time": 0.0, "root": [0, 0, 0], "rotations": {"RightUpperArm": [0, 0, 0], "Spine": [0, 0, 0]}},
                {"time": 0.5, "root": [0, 0, 0.1], "rotations": {"RightUpperArm": [-45, 0, 20], "Spine": [10, 0, 0]}},
            ],
        }
    )


def _skinned_engine_rig(tmp_path: Path, rename: dict[str, str] | None = None) -> Path:
    raw = _engine_clip("base")
    doc = motion_edit._load_glb(raw)
    del doc.gltf["animations"]
    nodes = doc.gltf["nodes"]
    doc.gltf["skins"] = [{"joints": list(range(len(nodes)))}]
    if rename:
        for nd in nodes:
            if nd.get("name") in rename:
                nd["name"] = rename[nd["name"]]
    out = tmp_path / ("renamed_rig.glb" if rename else "std_rig.glb")
    out.write_bytes(motion_edit._dump_glb(doc))
    return out


def test_mixamo_named_rig_without_profile_or_standard_raises_rig_map_required():
    gltf = {
        "nodes": [
            {"name": "mixamorig:Hips"},
            {"name": "mixamorig:Spine"},
            {"name": "mixamorig:LeftArm"},
            {"name": "mixamorig:RightArm"},
        ]
    }
    with pytest.raises(Problem) as err:
        motion_edit.resolve_rig_map(gltf, candidate_nodes=[0, 1, 2, 3])
    assert err.value.status == 422
    assert err.value.code == "RIG_MAP_REQUIRED"

    # Providing the explicit skeletonStandard resolves exact Mixamo names cleanly.
    resolved = motion_edit.resolve_rig_map(gltf, candidate_nodes=[0, 1, 2, 3], skeleton_standard="mixamo")
    assert resolved.slot_map["hips"] == 0
    assert resolved.slot_map["left_upper_arm"] == 2
    assert resolved.slot_map["right_upper_arm"] == 3


def test_renaming_all_bones_with_explicit_profile_yields_identical_retarget(tmp_path: Path):
    src = tmp_path / "src.glb"
    src.write_bytes(_engine_clip("counterexample_name"))

    std_rig = _skinned_engine_rig(tmp_path)
    rename_map = {joint: f"OpaqueBone_{i:02d}" for i, joint in enumerate(motion_engine.JOINT_ORDER)}
    opaque_rig = _skinned_engine_rig(tmp_path, rename=rename_map)

    explicit_slots = {
        slot: rename_map[bone]
        for slot, bone in motion_edit.SKELETON_STANDARD_MAPS["assetstudio_engine"].items()
    }
    ret_std = motion_edit.retarget_motion(
        src,
        std_rig,
        source_skeleton_standard="assetstudio_engine",
        target_skeleton_standard="assetstudio_engine",
        align_rest_pose=False,
        ground_feet=False,
        anti_clip=False,
    )
    ret_opaque = motion_edit.retarget_motion(
        src,
        opaque_rig,
        source_skeleton_standard="assetstudio_engine",
        bone_map={"version": 2, "rigType": "humanoid", "slotMap": explicit_slots},
        align_rest_pose=False,
        ground_feet=False,
        anti_clip=False,
    )
    doc_std = motion_edit._load_glb(ret_std)
    doc_opq = motion_edit._load_glb(ret_opaque)
    anim_std = doc_std.gltf["animations"][0]
    anim_opq = doc_opq.gltf["animations"][0]
    assert len(anim_std["channels"]) == len(anim_opq["channels"])
    for ch_s, ch_o in zip(anim_std["channels"], anim_opq["channels"]):
        assert ch_s["target"] == ch_o["target"]
        vs = motion_edit._read_accessor(doc_std, anim_std["samplers"][ch_s["sampler"]]["output"])
        vo = motion_edit._read_accessor(doc_opq, anim_opq["samplers"][ch_o["sampler"]]["output"])
        np.testing.assert_allclose(vs, vo, atol=1e-6)


def test_invalid_hand_pose_and_auto_rejected(tmp_path: Path):
    src = tmp_path / "clip.glb"
    src.write_bytes(_engine_clip("Punch_Jab"))
    for bad in ("auto", "magic_grip"):
        with pytest.raises(Problem) as err:
            motion_edit.validate_hand_pose(bad, "leftHandPose")
        assert err.value.code == "INVALID_HAND_POSE"
    with pytest.raises(Problem) as err:
        motion_edit.apply_hand_pose_to_glb(src, left_pose=None, right_pose=None, skeleton_standard="assetstudio_engine")
    assert err.value.code == "INVALID_HAND_POSE"


def test_corrupt_rig_profile_raises_instead_of_returning_none(tmp_path: Path):
    store = Store(tmp_path / "store")
    rec = store.import_bytes(_engine_clip(), "m.glb", source="motion", skeleton_standard="assetstudio_engine")
    motion_doc.save_bone_map(store, rec["id"], {"version": 2, "rigType": "humanoid", "slotMap": {"hips": "Hips"}})
    # Corrupt stored JSON directly in SQLite
    with motion_doc._connect(store) as conn:
        conn.execute("UPDATE bone_maps SET payload = '{bad json' WHERE model_id = ?", (rec["id"],))
        conn.commit()
    with pytest.raises(Problem) as err:
        motion_doc.load_rig_profile(store, rec["id"])
    assert err.value.status == 422
    assert err.value.code == "INVALID_RIG_PROFILE"


def test_mirror_motion_missing_opposite_pair_raises_rig_map_required(tmp_path: Path):
    src = tmp_path / "partial.glb"
    src.write_bytes(_engine_clip())
    with pytest.raises(Problem) as err:
        motion_edit.mirror_motion(
            src,
            bone_map={"version": 2, "rigType": "humanoid", "slotMap": {"hips": "Hips", "left_upper_arm": "LeftUpperArm"}},
        )
    assert err.value.status == 422
    assert err.value.code == "RIG_MAP_REQUIRED"


def test_invalid_ease_raises_value_error():
    with pytest.raises(ValueError, match="ease"):
        motion_engine.text_motion_glb(
            {
                "name": "bad_ease",
                "fps": 30,
                "duration": 0.5,
                "poses": [
                    {"time": 0.0, "root": [0, 0, 0], "rotations": {}, "ease": "teleport"},
                    {"time": 0.5, "root": [0, 0, 0], "rotations": {}},
                ],
            }
        )
    with pytest.raises(ValueError, match="ease"):
        ik_solver._ease_weight(0.5, "teleport")


def test_ik_solver_empty_spec_preserves_rest_pose():
    rp, lq = ik_solver.solve_semantic_ik_pose({})
    np.testing.assert_allclose(rp, ik_solver._REST_OFFSETS["Hips"], atol=1e-6)
    for bone in ("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm", "LeftUpperLeg", "RightUpperLeg"):
        np.testing.assert_allclose(lq[bone], [0.0, 0.0, 0.0, 1.0], atol=1e-5)


def test_blend_mask_explicit_slots_chain_and_invalid_error(tmp_path: Path):
    store = Store(tmp_path / "store")
    base = store.import_bytes(_engine_clip("base"), "base.glb", source="motion", skeleton_standard="assetstudio_engine")
    over = store.import_bytes(_engine_clip("over"), "over.glb", source="motion", skeleton_standard="assetstudio_engine")

    with pytest.raises(Problem) as err:
        motion_library.blend_motion_layers(store, base["id"], over["id"], mask="magic_wings")
    assert err.value.code == "INVALID_BLEND_MASK"

    r_slots = motion_library.blend_motion_layers(
        store, base["id"], over["id"], mask=["right_upper_arm", "right_lower_arm"]
    )
    assert r_slots["ok"] and r_slots["blendedBones"] == 2

    r_chain = motion_library.blend_motion_layers(store, base["id"], over["id"], mask="chain:right_upper_arm")
    assert r_chain["ok"] and r_chain["blendedBones"] >= 2


def test_attach_weapon_requires_explicit_arguments_and_valid_mannequin(tmp_path: Path):
    store = Store(tmp_path / "store")
    rig = store.import_path(_skinned_engine_rig(tmp_path), source="local", skeleton_standard="assetstudio_engine")
    weapon = store.import_path(_skinned_engine_rig(tmp_path), source="local", name="sword.glb")

    with pytest.raises(Problem) as err:
        motion_tools.attach_weapon_to_rig(store, rig["id"], weapon_asset_id="", grip_preset="sword_blade_up", bone_name="RightHand")
    assert err.value.code == "WEAPON_ASSET_REQUIRED"

    with pytest.raises(Problem) as err:
        motion_tools.attach_weapon_to_rig(store, rig["id"], weapon_asset_id=weapon["id"], grip_preset="", bone_name="RightHand")
    assert err.value.code == "INVALID_GRIP_PRESET"

    with pytest.raises(Problem) as err:
        motion_tools.attach_weapon_to_rig(store, rig["id"], weapon_asset_id=weapon["id"], grip_preset="sword_blade_up", bone_name="")
    assert err.value.code == "BONE_REQUIRED"

    with pytest.raises(Problem) as err:
        motion_tools.attach_weapon_to_rig(
            store, rig["id"], weapon_asset_id=weapon["id"], grip_preset="sword_blade_up", bone_name="RightHand", offset=[0.0, 0.0]
        )
    assert err.value.code == "INVALID_VECTOR3"

    with pytest.raises(Problem) as err:
        motion_tools.attach_weapon_to_rig(
            store,
            rig["id"],
            weapon_asset_id=weapon["id"],
            grip_preset="sword_blade_up",
            bone_name="RightHand",
            clean_skirt_arm_weights=True,
        )
    assert err.value.code == "VERTEX_GROUPS_REQUIRED"

    with pytest.raises(Problem) as err:
        production.find_mannequin_glb("robot")
    assert err.value.code == "INVALID_MANNEQUIN"


def test_mcp_motion_explicit_contracts_and_rest_api_rig_standard(tmp_path: Path):
    store = Store(tmp_path / "store")
    server = create_compact_mcp(store)

    def call(action: str, **kw):
        res = asyncio.run(server.call_tool("motion", {"action": action, **kw}))
        return res[1] if isinstance(res, tuple) else json.loads(res[0].text)

    # keyframe_build requires explicit clip name
    r = call("keyframe_build", keyframes=[{"time": 0, "root": [0, 0, 0], "rotations": {}}])
    assert not r["ok"]

    # apply_hand_pose requires explicit pose
    clip = store.import_bytes(_engine_clip(), "clip.glb", source="motion", skeleton_standard="assetstudio_engine")
    r_hand = call("apply_hand_pose", asset_id=clip["id"])
    assert not r_hand["ok"]

    # attach_weapon requires weapon_id, grip_preset, bone_name
    rig = store.import_path(_skinned_engine_rig(tmp_path), source="local")
    r_wpn = call("attach_weapon", asset_id=rig["id"])
    assert not r_wpn["ok"]

    # update_rig_map supports skeletonStandard and rejects unknown standards
    r_bad_std = call("update_rig_map", asset_id=rig["id"], params={"skeletonStandard": "nonexistent_rig"})
    assert not r_bad_std["ok"]
    r_ok_std = call("update_rig_map", asset_id=rig["id"], params={"skeletonStandard": "assetstudio_engine"})
    assert r_ok_std["ok"]
    assert store.asset(rig["id"])["skeletonStandard"] == "assetstudio_engine"

    # REST POST /production/motion/rig-map/{id} persists skeletonStandard cleanly
    token = "contracts-test-token-0123456789abcdef"
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as client:
        resp = client.post(
            f"/production/motion/rig-map/{rig['id']}",
            json={"skeletonStandard": "assetstudio_engine", "boneMap": {}},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["skeletonStandard"] == "assetstudio_engine"
        assert resp.json()["coverage"]["matched"] == 17


def test_godot_script_has_exact_bone_binding_and_no_silent_fallbacks():
    script = scene_runtime.GODOT_SCRIPT
    assert "str(skel_fx.get_bone_name(bi)) == b_name" in script
    assert "push_error(" in script
    assert "Vector3(0, 1.0, 0)" not in script
    assert "names.size() == 1" not in script


def test_builtin_model_manifest_is_data_driven():
    samples = {item["id"]: item for item in model_library._load_bundled_samples()}
    assert {"large_castle_door", "treasure_chest", "cannon_01"} <= set(samples)
    for slug in ("large_castle_door", "treasure_chest", "cannon_01"):
        assert samples[slug]["joints"], f"{slug} missing joints in manifest.json"


def test_sequence_motions_reports_lossless_mode(tmp_path: Path):
    p1 = tmp_path / "a.glb"
    p2 = tmp_path / "b.glb"
    p1.write_bytes(_engine_clip("clip_a"))
    p2.write_bytes(_engine_clip("clip_b"))
    seq = motion_edit.sequence_motions(
        [(p1, 0, 1.0, 4), (p2, 0, 1.0, 4)],
        name="A_Then_B",
        rig_specs=[
            {"skeleton_standard": "assetstudio_engine"},
            {"skeleton_standard": "assetstudio_engine"},
        ],
    )
    assert isinstance(seq, motion_edit.SequencedMotionBytes)
    assert seq.mode == "lossless"
    assert seq.fingers_dropped is False
