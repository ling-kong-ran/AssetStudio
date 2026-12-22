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


def test_weapon_attach_removed_and_valid_mannequin_enforced(tmp_path: Path):
    assert not hasattr(motion_tools, "attach_weapon_to_rig")
    assert not hasattr(motion_tools, "_BLENDER_ATTACH_SCRIPT")

    store = Store(tmp_path / "store")
    rig = store.import_path(_skinned_engine_rig(tmp_path), source="local", skeleton_standard="assetstudio_engine")
    token = "weapon-removed-token-0123456789abcdef"
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as client:
        resp = client.post(
            f"/production/motion/attach-weapon/{rig['id']}",
            json={"weaponId": rig["id"], "gripPreset": "sword_blade_up", "boneName": "RightHand"},
        )
        assert resp.status_code == 404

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

    # attach_weapon action is removed from MCP motion tool
    rig = store.import_path(_skinned_engine_rig(tmp_path), source="local")
    with pytest.raises(Exception):
        call("attach_weapon", asset_id=rig["id"])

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
    # `find_bone` compares whole names; a bone that is not there is reported, never replaced by another.
    assert "bone = skeleton.find_bone(wanted)" in script
    assert 'report("Missing socket bone " + wanted' in script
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


def test_assemblies_gc_propagates_scene_read_failure_and_has_no_weapons(tmp_path: Path, monkeypatch):
    from core_daemon import assemblies, scenes

    store = Store(tmp_path / "store")
    rig = store.import_path(_skinned_engine_rig(tmp_path), source="local", skeleton_standard="assetstudio_engine")
    saved = assemblies.save_assembly(store, name="HeroCard", rig_asset_id=rig["id"], clips=[])
    assert "weapons" not in saved

    def _boom(_store):
        raise RuntimeError("scene index unavailable")

    monkeypatch.setattr(scenes, "list_scenes", _boom)
    with pytest.raises(RuntimeError, match="scene index unavailable"):
        assemblies.bake_assembly(store, saved["id"])


def test_model_library_variant_params_rejects_invalid_values():
    with pytest.raises(Problem) as err_int:
        model_library.resolve_pbr_variant_params({"targetTris": "not_a_number"})
    assert err_int.value.code == "INVALID_VARIANT_PARAM"

    with pytest.raises(Problem) as err_flt:
        model_library.resolve_pbr_variant_params({"scale": "bad"})
    assert err_flt.value.code == "INVALID_VARIANT_PARAM"

    with pytest.raises(Problem) as err_nan:
        model_library.resolve_pbr_variant_params({"scale": float("nan")})
    assert err_nan.value.code == "INVALID_VARIANT_PARAM"

    valid = model_library.resolve_pbr_variant_params({"scale": 1.25, "targetTris": 6000})
    assert valid["scale"] == 1.25 and valid["targetTris"] == 6000


def test_motion_engine_text_motion_rejects_malformed_vectors_and_unknown_joints():
    with pytest.raises(ValueError):
        motion_engine.text_motion_glb({"name": "bad", "poses": [{"time": 0.0, "rotations": "not_a_dict"}]})
    with pytest.raises(ValueError):
        motion_engine.text_motion_glb(
            {"name": "bad", "poses": [{"time": 0.0, "rotations": {"UnknownBone": [0, 0, 0]}}]}
        )
    with pytest.raises(ValueError):
        motion_engine.text_motion_glb(
            {"name": "bad", "poses": [{"time": 0.0, "rotations": {"Hips": [1, 2]}}]}
        )
    with pytest.raises(ValueError):
        motion_engine.text_motion_glb(
            {"name": "bad", "poses": [{"time": 0.0, "rotations": {"Hips": [float("nan"), 0, 0]}}]}
        )
    with pytest.raises(ValueError):
        motion_engine.text_motion_glb({"name": "bad", "poses": [{"time": 0.0, "root": ["x", 0, 0], "rotations": {}}]})


def test_motion_mocap_rejects_unknown_smpl_rot_format_and_up_axis():
    from core_daemon import motion_mocap

    times = [0.0, 0.033]
    g = np.zeros((2, 3), dtype=np.float64)
    bp = np.zeros((2, 21, 3), dtype=np.float64)

    with pytest.raises(motion_mocap.MocapBackendError):
        motion_mocap.smpl_to_canonical_frames(times, g, bp, rot_format="euler_xyz")  # type: ignore[arg-type]

    with pytest.raises(motion_mocap.MocapBackendError):
        motion_mocap.smpl_to_canonical_frames(times, g, bp, up_axis="x")  # type: ignore[arg-type]


def test_motion_edit_and_export_and_quality_propagate_errors(tmp_path: Path, monkeypatch):
    import struct
    from core_daemon import motion_export, motion_quality

    # 1) resolve_rig_map re-raises non-404 Problem from store.asset()
    store = Store(tmp_path / "store")
    monkeypatch.setattr(
        store,
        "asset",
        lambda _aid: (_ for _ in ()).throw(Problem(500, "db locked", code="DB_ERROR")),
    )

    doc = motion_edit._load_glb(_engine_clip())
    with pytest.raises(Problem) as err:
        motion_edit.resolve_rig_map(
            doc.gltf,
            store=store,
            asset_id="a1",
            skeleton_standard="assetstudio_engine",
        )
    assert err.value.status == 500 and err.value.code == "DB_ERROR"

    # 2) clean_motion_clip rejects unknown root_motion_mode
    clip_path = tmp_path / "clip.glb"
    clip_path.write_bytes(_engine_clip())
    with pytest.raises(ValueError, match="root_motion_mode"):
        motion_edit.clean_motion_clip(
            clip_path,
            root_motion_mode="bogus",
            skeleton_standard="assetstudio_engine",
        )

    # 3) _compute_bone_rename_map rejects unknown skeleton_standard
    with pytest.raises(ValueError, match="Unsupported skeleton_standard"):
        motion_export._compute_bone_rename_map(
            doc, "bogus_standard", source_skeleton_standard="assetstudio_engine"
        )

    # 4) video_quality raises on corrupt JSON chunk instead of silently returning None
    bad_json = b"{not valid json"
    pad = (-len(bad_json)) & 3
    bad_json += b" " * pad
    bad_glb = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(bad_json), len(bad_json), b"JSON") + bad_json
    with pytest.raises(ValueError):
        motion_quality.video_quality(bad_glb)
    # Valid GLB without sourceQuality still returns None cleanly
    assert motion_quality.video_quality(_engine_clip()) is None


def test_motion_tools_audit_records_mp4_warning_instead_of_silent_none(tmp_path: Path, monkeypatch):
    from PIL import Image

    store = Store(tmp_path / "store")
    clip = store.import_bytes(_engine_clip(), "clip.glb", source="motion", skeleton_standard="assetstudio_engine")

    def _fake_blender(_store=None):
        return "blender-fake"

    def _fake_run(cmd, **_kwargs):
        cfg_path = Path(cmd[-1])
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        out_dir = Path(cfg["outDir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (64, 64), (30, 30, 30))
        f_front = out_dir / "front_00_f000.png"
        f_side = out_dir / "side_00_f000.png"
        img.save(f_front)
        img.save(f_side)
        (out_dir / "audit_meta.json").write_text(
            json.dumps(
                {
                    "startFrame": 0,
                    "endFrame": 1,
                    "charHeight": 1.7,
                    "sheetFrames": [0],
                    "frontFiles": [str(f_front)],
                    "sideFiles": [str(f_side)],
                    "handFrames": [],
                    "videoFrames": [[0, str(f_front), str(f_side)]],
                }
            ),
            encoding="utf-8",
        )

        class _Proc:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Proc()

    import subprocess as _sub

    monkeypatch.setattr(motion_tools, "_find_blender_exe", _fake_blender)
    monkeypatch.setattr(_sub, "run", _fake_run)

    # Inject a failing cv2.VideoWriter to prove MP4 failure is recorded in warnings & videoError
    import types, sys

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.VideoWriter_fourcc = lambda *_a: 0
    fake_cv2.VideoWriter = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("codec unavailable"))
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    res = motion_tools.render_motion_audit(
        store, clip["id"], make_mp4=True, run_linter=False, mannequin="female"
    )
    assert res["ok"] is True
    assert res["videoPath"] is None
    assert "codec unavailable" in res.get("videoError", "")
    assert res.get("warnings")


def test_mcp_motion_keyframe_build_and_get_doc_propagate_failures(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "store")
    server = create_compact_mcp(store)

    def call(action: str, **kw):
        res = asyncio.run(server.call_tool("motion", {"action": action, **kw}))
        return res[1] if isinstance(res, tuple) else json.loads(res[0].text)

    # Invalid FK pose time raises error instead of being silently swallowed
    bad_fk = call(
        "keyframe_build",
        name="BadFK",
        params={"poses": [{"time": "not_a_number", "rotations": {"Hips": [0, 0, 0]}}]},
    )
    assert not bad_fk["ok"]

    # get_doc propagates store.history failure instead of swallowing Exception
    clip = store.import_bytes(_engine_clip(), "clip.glb", source="motion", skeleton_standard="assetstudio_engine")
    monkeypatch.setattr(store, "history", lambda _aid: (_ for _ in ()).throw(RuntimeError("history db error")))
    res_doc = call("get_doc", asset_id=clip["id"])
    assert not res_doc["ok"]
    assert "history db error" in str(res_doc)


def test_production_retarget_and_commit_doc_propagate_metadata_errors(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "store")
    clip = store.import_bytes(_engine_clip(), "clip.glb", source="motion", skeleton_standard="assetstudio_engine")
    rig = store.import_path(_skinned_engine_rig(tmp_path), source="local", skeleton_standard="assetstudio_engine")

    token = "prod-err-token-0123456789abcdef01234"
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as client:
        # 1) commit_doc with replaceSource=True aborts before replacing source if save_doc fails during migration
        orig_save = motion_doc.save_doc
        calls = {"n": 0}

        def _fail_second(st, doc):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise RuntimeError("doc migration failed")
            return orig_save(st, doc)

        monkeypatch.setattr(motion_doc, "save_doc", _fail_second)
        doc_payload = client.get(f"/production/motion/doc/{clip['id']}").json()
        doc_payload["replaceSource"] = True
        doc_payload["overrides"] = [
            {"frame": 0, "bone": "RightUpperArm", "rotation": [0.1305, 0.0, 0.0, 0.9914]}
        ]
        job_resp = client.post(f"/production/motion/doc/{clip['id']}/commit", json=doc_payload)
        assert job_resp.status_code == 200, job_resp.text
        jid = job_resp.json()["jobId"]
        # Poll job until terminal state
        for _ in range(60):
            st = client.get(f"/production/jobs/{jid}").json()
            if st["status"] in ("succeeded", "done", "error", "failed"):
                break
            import time
            time.sleep(0.05)
        assert st["status"] in ("error", "failed"), st
        # Source clip must NOT have been deleted since migration failed
        assert store.asset(clip["id"])["id"] == clip["id"]

        # 2) retarget propagates update_asset_meta failure instead of swallowing
        monkeypatch.setattr(
            store,
            "update_asset_meta",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("meta write failed")),
        )
        rjob = client.post(
            f"/production/motion/retarget/{clip['id']}",
            json={"modelId": rig["id"], "alignRestPose": True, "groundFeet": True},
        )
        assert rjob.status_code == 200
        rjid = rjob.json()["jobId"]
        for _ in range(60):
            rst = client.get(f"/production/jobs/{rjid}").json()
            if rst["status"] in ("succeeded", "done", "error", "failed"):
                break
            import time
            time.sleep(0.05)
        assert rst["status"] in ("error", "failed"), rst
