"""Comprehensive tests for Commercial Motion Studio Phase 2 & Phase 3 backend upgrades."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_daemon import (
    commercial,
    motion_ai,
    motion_edit,
    motion_engine,
    motion_export,
    motion_library,
)
from core_daemon.api import create_app
from core_daemon.editors import discover_editor
from core_daemon.store import Store, inspect_glb
from cloud_fixture import offline_licence

# Motion presets come from the seeded cloud catalogue (tests/backend/cloud_fixture.py).
pytestmark = pytest.mark.usefixtures("preset_login")

TOKEN = "motion-commercial-token-0123456789abcdef"


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


def _wait_job(client: TestClient, resp) -> dict:
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["jobId"]
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        job = client.get(f"/production/jobs/{job_id}", headers=_headers()).json()
        if job["status"] in ("succeeded", "failed"):
            assert job["status"] == "succeeded", job
            return job["asset"]
        time.sleep(0.05)
    pytest.fail(f"Job {job_id} timed out")


def _track_values(glb_path: Path, node_name: str, path: str, clip_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    doc = motion_edit._load_glb(glb_path)
    anim = doc.gltf["animations"][clip_index]
    node_idx = next(i for i, n in enumerate(doc.gltf["nodes"]) if n.get("name") == node_name)
    ch = next(
        c for c in anim["channels"]
        if c["target"].get("node") == node_idx and c["target"].get("path") == path
    )
    smp = anim["samplers"][ch["sampler"]]
    ts = motion_edit._read_accessor(doc, int(smp["input"]), "SCALAR")
    vals = motion_edit._read_accessor(doc, int(smp["output"]))
    return ts, vals


def test_sequence_motions_stitches_walk_and_wave(tmp_path: Path):
    store = Store(tmp_path / "store")
    walk = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]
    wave = motion_library.generate_preset_motion(store, "wave_greet")["asset"]
    walk_p = store.asset_path(walk["id"])
    wave_p = store.asset_path(wave["id"])

    out_bytes = motion_edit.sequence_motions(
        [(walk_p, 0, 1.0, 6), (wave_p, 0, 1.0, 6)],
        loop_blend_frames=4,
        name="Walk_Then_Wave",
        rig_specs=[{"store": store, "asset_id": walk["id"]}, {"store": store, "asset_id": wave["id"]}],
    )
    out_path = tmp_path / "walk_then_wave.glb"
    out_path.write_bytes(out_bytes)
    inspect_glb(out_path)

    analysis = motion_edit.analyze_motion_clip(out_path, skeleton_standard="quaternius_ual")
    # walk (1.2s) + wave (2.2s) - 6-frame blend (~0.2s) ~= 3.2s
    assert analysis["duration"] >= 2.9, f"Expected stitched duration >= 2.9s, got {analysis['duration']}"
    assert analysis["clipNames"] == ["Walk_Then_Wave"]

    # Seamless loop blend should align final pose back to frame 0
    _, q_arm = _track_values(out_path, "RightUpperArm", "rotation")
    assert abs(float(np.dot(q_arm[0], q_arm[-1]))) > 0.995


def test_stylize_motion_speed_amplitude_arm_space_posture_and_root_motion(tmp_path: Path):
    store = Store(tmp_path / "store")
    walk = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]
    walk_p = store.asset_path(walk["id"])

    # 1. Speed scaling (2x faster -> half duration)
    fast_p = tmp_path / "fast.glb"
    fast_p.write_bytes(motion_edit.stylize_motion(walk_p, speed=2.0, skeleton_standard="quaternius_ual"))
    inspect_glb(fast_p)
    ts_orig, _ = _track_values(walk_p, "Hips", "translation")
    ts_fast, _ = _track_values(fast_p, "Hips", "translation")
    assert float(ts_fast[-1]) == pytest.approx(float(ts_orig[-1]) / 2.0, rel=0.05)

    # 2. Amplitude scaling (0.5 subtle vs 1.5 energetic)
    subtle_p = tmp_path / "subtle.glb"
    energetic_p = tmp_path / "energetic.glb"
    subtle_p.write_bytes(motion_edit.stylize_motion(walk_p, amplitude=0.5, skeleton_standard="quaternius_ual"))
    energetic_p.write_bytes(motion_edit.stylize_motion(walk_p, amplitude=1.5, skeleton_standard="quaternius_ual"))
    inspect_glb(subtle_p)
    inspect_glb(energetic_p)

    def _max_swing_deg(p: Path) -> float:
        _, qs = _track_values(p, "LeftUpperLeg", "rotation")
        dots = np.clip(np.abs(qs @ qs[0]), -1.0, 1.0)
        return float(np.degrees(2.0 * np.arccos(dots)).max())

    assert _max_swing_deg(subtle_p) < _max_swing_deg(walk_p) < _max_swing_deg(energetic_p)

    # 3. Arm space offset rotates upper arms outward symmetrically
    armor_p = tmp_path / "armor.glb"
    armor_p.write_bytes(motion_edit.stylize_motion(walk_p, arm_space=0.8, skeleton_standard="quaternius_ual"))
    inspect_glb(armor_p)
    orig_a = motion_edit.analyze_motion_clip(walk_p, skeleton_standard="quaternius_ual")
    armor_a = motion_edit.analyze_motion_clip(armor_p, skeleton_standard="quaternius_ual")
    orig_span_x = float(np.mean(np.array(orig_a["trajectories"]["left_hand"])[:, 0] - np.array(orig_a["trajectories"]["right_hand"])[:, 0]))
    armor_span_x = float(np.mean(np.array(armor_a["trajectories"]["left_hand"])[:, 0] - np.array(armor_a["trajectories"]["right_hand"])[:, 0]))
    assert armor_span_x > orig_span_x + 0.08, f"Expected wider hand span with arm_space, got {orig_span_x:.3f} -> {armor_span_x:.3f}"

    # 4. Posture lowers hips and leans spine forward
    stealth_p = tmp_path / "stealth.glb"
    stealth_p.write_bytes(motion_edit.stylize_motion(walk_p, posture=0.45, skeleton_standard="quaternius_ual"))
    inspect_glb(stealth_p)
    _, h_orig = _track_values(walk_p, "Hips", "translation")
    _, h_stealth = _track_values(stealth_p, "Hips", "translation")
    assert float(np.mean(h_stealth[:, 1])) < float(np.mean(h_orig[:, 1])) - 0.02

    # 5. Root Motion solver converts in-place walk cycle into genuine forward +Z displacement (> 0.2m!)
    rm_p = tmp_path / "walk_root_motion.glb"
    rm_p.write_bytes(motion_edit.stylize_motion(walk_p, root_motion_mode="root_motion", skeleton_standard="quaternius_ual"))
    inspect_glb(rm_p)
    _, h_rm = _track_values(rm_p, "Hips", "translation")
    forward_dz = float(h_rm[-1, 2] - h_rm[0, 2])
    assert forward_dz > 0.2, f"Expected root_motion forward Z displacement > 0.2m, got {forward_dz:.4f}m"

    # 6. Locking back to in_place zeros out XZ drift
    ip_p = tmp_path / "walk_in_place.glb"
    ip_p.write_bytes(motion_edit.stylize_motion(rm_p, root_motion_mode="in_place", skeleton_standard="quaternius_ual"))
    _, h_ip = _track_values(ip_p, "Hips", "translation")
    assert float(np.ptp(h_ip[:, 2])) < 1e-5

    # 7. Resample FPS to 60 FPS
    fps60_p = tmp_path / "walk_60fps.glb"
    fps60_p.write_bytes(motion_edit.resample_motion_fps(walk_p, target_fps=60.0))
    inspect_glb(fps60_p)
    ts60, _ = _track_values(fps60_p, "Hips", "translation")
    assert len(ts60) >= 70  # 1.2s * 60fps + 1 = 73


def test_motion_ai_engine_status_and_explicit_planner_contract(tmp_path: Path, monkeypatch):
    from core_daemon import motion_engine, planner

    store = Store(tmp_path / "store")

    # Keyword-based catalog splicing functions are retired.
    assert not hasattr(motion_ai, "synthesize_text_motion")
    assert not hasattr(motion_ai, "parse_prompt_segments")
    assert not hasattr(motion_ai, "parse_motion_style")
    assert not hasattr(motion_library, "match_prompt_to_ik_preset")
    assert not hasattr(motion_library, "match_segment_preset")

    # AI engine status schema reflects real backends (no compositional_ik keyword splicer).
    status = motion_ai.get_ai_engine_status(store)
    assert status["textToMotion"]["active"] == "agent_ik"
    provider_ids = [p["id"] for p in status["textToMotion"]["providers"]]
    assert provider_ids == ["agent_ik", "local_neural", "cloud_api"]
    assert status["textToMotion"]["providers"][0]["available"] is True
    assert status["videoMocap"]["active"] == "mediapipe_3d_savgol"
    assert isinstance(status["videoMocap"]["scipySmoothing"], bool)
    assert isinstance(status["videoMocap"]["gvhmrAvailable"], bool)

    # Offline text planning fails loudly instead of fabricating keyword-matched fallback poses.
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    with pytest.raises(planner.PlannerUnavailableError):
        planner.plan_motion("向前走两步，然后挥手打招呼，再原地起跳", store=store)

    # Counterexample: with a fixed structured model plan, renaming/negating/rewording the prompt
    # never overrides the returned structured keyframes; changing the structured plan changes output.
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "auto")
    plan_a = {
        "name": "explicit_a",
        "motionCategory": "combat",
        "fps": 30,
        "duration": 1.2,
        "poses": [
            {"time": 0.0, "root": [0.0, 0.0, 0.0], "rotations": {"RightUpperArm": [0, 0, -45]}},
            {"time": 1.2, "root": [0.0, 0.1, 0.2], "rotations": {"RightUpperArm": [-80, 0, -20]}},
        ],
    }
    plan_b = {
        "name": "explicit_b",
        "motionCategory": "combat",
        "fps": 30,
        "duration": 2.4,
        "poses": [
            {"time": 0.0, "root": [0.0, 0.0, 0.0], "rotations": {"Spine": [0, 0, 0]}},
            {"time": 2.4, "root": [0.0, 0.0, 0.0], "rotations": {"Spine": [25, 0, 0]}},
        ],
    }
    monkeypatch.setattr(planner, "_invoke_agy_json", lambda *args, **kwargs: plan_a)
    r1 = planner.plan_motion("蓄力重劈斩击", store=store)
    r2 = planner.plan_motion("不要斩击，缓慢原地待机，不要起跳", store=store)
    assert r1["poses"] == r2["poses"] and r1["duration"] == pytest.approx(1.2)
    glb_a = motion_engine.text_motion_glb(r1)
    monkeypatch.setattr(planner, "_invoke_agy_json", lambda *args, **kwargs: plan_b)
    r3 = planner.plan_motion("蓄力重劈斩击", store=store)
    assert r3["duration"] == pytest.approx(2.4)
    assert motion_engine.text_motion_glb(r3) != glb_a


def test_savgol_video_mocap_smoother_and_fallback():
    # 21-frame noisy trajectory -> Savitzky-Golay reduces high-frequency jitter
    t = np.linspace(0.0, 2.0 * np.pi, 21)
    rng = np.random.default_rng(42)
    clean_xyz = np.column_stack([np.sin(t), np.full_like(t, 0.94), np.cos(t)])
    noisy_xyz = clean_xyz + rng.normal(0.0, 0.04, size=clean_xyz.shape)
    smoothed_xyz = motion_engine._savgol_smooth_vec3(noisy_xyz)
    assert smoothed_xyz.shape == noisy_xyz.shape
    assert float(np.std(np.diff(smoothed_xyz, n=2, axis=0))) < float(np.std(np.diff(noisy_xyz, n=2, axis=0)))

    # Quaternions stay unit-length and hemisphere-continuous
    raw_q = np.array([motion_engine._q_from_euler_deg(float(15 * np.sin(x)), 0.0, 0.0) for x in t])
    raw_q[10] = -raw_q[10]  # deliberate sign flip
    sm_q = motion_engine._savgol_smooth_quats(raw_q)
    np.testing.assert_allclose(np.linalg.norm(sm_q, axis=1), 1.0, atol=1e-6)
    assert all(float(np.dot(sm_q[i], sm_q[i - 1])) >= 0.0 for i in range(1, len(sm_q)))

    # Short clip (< 7 frames) falls back cleanly without error
    short_q = raw_q[:5]
    sm_short = motion_engine._savgol_smooth_quats(short_q)
    assert sm_short.shape == (5, 4)


def test_export_motion_bvh_ue5_and_60fps(tmp_path: Path):
    store = Store(tmp_path / "store")
    walk = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]
    walk_p = store.asset_path(walk["id"])

    bvh_bytes = motion_export.export_motion_bvh(
        walk_p,
        skeleton_standard="ue5",
        fps=60.0,
        root_motion_mode="root_motion",
        store=store,
        asset_id=walk["id"],
    )
    text = bvh_bytes.decode("utf-8")
    assert text.startswith("HIERARCHY\n")
    assert "ROOT pelvis" in text
    assert "JOINT upperarm_l" in text
    assert "JOINT thigh_r" in text
    assert "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation" in text
    assert "MOTION\n" in text
    assert "Frame Time: 0.016667" in text

    frames_line = next(line for line in text.splitlines() if line.startswith("Frames:"))
    n_frames = int(frames_line.split(":")[1].strip())
    assert n_frames >= 70  # 1.2s at 60 FPS -> 73 frames

    motion_idx = text.splitlines().index("MOTION")
    frame_rows = [ln for ln in text.splitlines()[motion_idx + 3:] if ln.strip()]
    assert len(frame_rows) == n_frames
    # Root Z displacement should be present (> 0.2m) in root_motion mode
    first_z = float(frame_rows[0].split()[2])
    last_z = float(frame_rows[-1].split()[2])
    assert last_z - first_z > 0.2


def test_export_endpoints_bvh_glb_security_and_replace_source(tmp_path: Path):
    store = Store(tmp_path / "store")
    walk = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]
    wave = motion_library.generate_preset_motion(store, "wave_greet")["asset"]

    with TestClient(create_app(store, TOKEN), headers=_headers()) as client:
        # 1. AI engines endpoint (and retired keyword /plan endpoint is 404)
        ai_resp = client.get("/production/motion/ai-engines")
        assert ai_resp.status_code == 200, ai_resp.text
        assert ai_resp.json()["textToMotion"]["active"] == "agent_ik"
        assert client.post("/production/motion/plan", json={"prompt": "walk"}).status_code == 404

        # 2. Export BVH + download
        exp_bvh = client.post(
            "/production/motion/export",
            json={
                "motionIds": [walk["id"]],
                "format": "bvh",
                "skeletonStandard": "ue5",
                "fps": 60,
                "rootMotionMode": "root_motion",
            },
        )
        assert exp_bvh.status_code == 200, exp_bvh.text
        bvh_info = exp_bvh.json()
        assert bvh_info["format"] == "bvh"
        assert bvh_info["downloadUrl"].startswith("/production/motion/export-file/")
        dl_bvh = client.get(bvh_info["downloadUrl"])
        assert dl_bvh.status_code == 200
        assert b"ROOT pelvis" in dl_bvh.content

        # 3. Multi-clip batch GLB export + download
        exp_glb = client.post(
            "/production/motion/export",
            json={
                "motionIds": [walk["id"], wave["id"]],
                "format": "glb",
                "skeletonStandard": "unity",
                "fps": 30,
                "rootMotionMode": "in_place",
                "name": "LocomotionPack",
            },
        )
        assert exp_glb.status_code == 200, exp_glb.text
        glb_info = exp_glb.json()
        assert glb_info["clipCount"] == 2
        dl_glb = client.get(glb_info["downloadUrl"])
        assert dl_glb.status_code == 200
        assert dl_glb.content[:4] == b"glTF"
        packed_path = tmp_path / "downloaded_pack.glb"
        packed_path.write_bytes(dl_glb.content)
        inspect_glb(packed_path)
        packed_doc = motion_edit._load_glb(packed_path)
        assert len(packed_doc.gltf["animations"]) == 2

        # 4. Path-traversal rejection on export-file endpoint
        bad_tok = client.get("/production/motion/export-file/..bad../secret.bvh")
        assert bad_tok.status_code == 400
        bad_name = client.get(f"/production/motion/export-file/{bvh_info['token']}/..%2F..%2Fcatalog.sqlite3")
        assert bad_name.status_code in (400, 404)
        bad_ext = client.get(f"/production/motion/export-file/{bvh_info['token']}/evil.exe")
        assert bad_ext.status_code == 400

        # 5. Stylize & Sequence REST endpoints
        sty_asset = _wait_job(
            client,
            client.post(
                f"/production/motion/stylize/{walk['id']}",
                json={"speed": 1.2, "amplitude": 1.15, "armSpace": 0.25, "posture": 0.1, "rootMotionMode": "root_motion"},
            ),
        )
        assert sty_asset["id"] != walk["id"]

        seq_asset = _wait_job(
            client,
            client.post(
                "/production/motion/sequence",
                json={
                    "name": "Walk_Wave_Seq",
                    "clips": [
                        {"assetId": walk["id"], "clipIndex": 0, "speed": 1.0, "blendFrames": 6},
                        {"assetId": wave["id"], "clipIndex": 0, "speed": 1.0, "blendFrames": 6},
                    ],
                    "loopBlendFrames": 4,
                },
            ),
        )
        seq_analysis = motion_edit.analyze_motion_clip(
            store.asset_path(seq_asset["id"]), store=store, asset_id=seq_asset["id"]
        )
        assert seq_analysis["duration"] > 2.8

        # 6. replaceSource=True on /doc/{id}/commit replaces old asset cleanly without stacking _edited_edited
        first_doc = client.get(f"/production/motion/doc/{wave['id']}").json()
        first_doc["overrides"] = [{"bone": "LeftUpperArm", "frame": 10, "rotation": [0.0, 0.0, 0.25, 0.9682], "ease": "smooth"}]
        first_doc["replaceSource"] = True
        replaced1 = _wait_job(client, client.post(f"/production/motion/doc/{wave['id']}/commit", json=first_doc))
        assert replaced1["id"] != wave["id"]
        assert "_edited_edited" not in replaced1["name"]
        # Old asset should be cleanly removed from store
        remaining_ids = {a["id"] for a in store.list_assets()}
        assert wave["id"] not in remaining_ids
        assert replaced1["id"] in remaining_ids

        # Commit a second time with replaceSource=True to verify zero suffix stacking
        second_doc = client.get(f"/production/motion/doc/{replaced1['id']}").json()
        second_doc["overrides"] = [{"bone": "LeftUpperArm", "frame": 12, "rotation": [0.0, 0.0, 0.35, 0.9367], "ease": "smooth"}]
        second_doc["replaceSource"] = True
        replaced2 = _wait_job(client, client.post(f"/production/motion/doc/{replaced1['id']}/commit", json=second_doc))
        assert replaced2["id"] != replaced1["id"]
        assert "_edited_edited" not in replaced2["name"]
        assert replaced1["id"] not in {a["id"] for a in store.list_assets()}
        assert replaced2["id"] in {a["id"] for a in store.list_assets()}


        # 7. Explicit two-clip sequence with eight frames of overlap (no keyword splicing).
        walk_wave = _wait_job(
            client,
            client.post(
                "/production/motion/sequence",
                json={
                    "name": "Walk_Wave_Explicit",
                    "clips": [
                        {"assetId": walk["id"], "clipIndex": 0, "speed": 1.0, "blendFrames": 8},
                        {"assetId": replaced2["id"], "clipIndex": 0, "speed": 1.0, "blendFrames": 8},
                    ],
                    "loopBlendFrames": 0,
                },
            ),
        )
        seq_check = motion_edit.analyze_motion_clip(
            store.asset_path(walk_wave["id"]), store=store, asset_id=walk_wave["id"]
        )
        assert seq_check["frameCount"] > 80

        # 8. replaceSource=True on /stylize/{id} and /trim/{id}
        trimmed_rep = _wait_job(
            client,
            client.post(
                f"/production/motion/trim/{walk_wave['id']}",
                json={"startFrame": 0, "endFrame": 45, "loopBlendFrames": 4, "replaceSource": True},
            ),
        )
        assert trimmed_rep["id"] != walk_wave["id"]
        assert walk_wave["id"] not in {a["id"] for a in store.list_assets()}


def test_export_fbx_via_blender_when_available(tmp_path: Path, monkeypatch):
    blender_info = discover_editor("blender", probe_version=False)
    if not blender_info.get("available"):
        pytest.skip("Blender executable not available on this machine")

    store = Store(tmp_path / "store")
    walk = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]

    with TestClient(create_app(store, TOKEN), headers=_headers()) as client:
        # Free plan can export engine-grade FBX (no feature lock), and may use it commercially
        free = client.post("/production/motion/export", json={"motionIds": [walk["id"]], "format": "fbx"})
        assert free.status_code == 200, free.text
        assert (free.json()["licence"], free.json()["licenceUntil"]) == ("commercial", "perpetual")
        # Commercial licence exports with commercial mark
        offline_licence(store, "commercial")
        exp_fbx = client.post(
            "/production/motion/export",
            json={
                "motionIds": [walk["id"]],
                "format": "fbx",
                "skeletonStandard": "ue5",
                "fps": 30,
                "rootMotionMode": "root_motion",
                "onlyAnimation": True,
                "name": "UE5_Walk_RM",
            },
        )
        assert exp_fbx.status_code == 200, exp_fbx.text
        assert exp_fbx.json()["licence"] == "commercial"
        fbx_info = exp_fbx.json()
        assert fbx_info["format"] == "fbx"
        assert fbx_info["sizeBytes"] > 512

        dl_fbx = client.get(fbx_info["downloadUrl"])
        assert dl_fbx.status_code == 200
        assert dl_fbx.content.startswith(b"Kaydara FBX Binary"), f"Unexpected FBX header: {dl_fbx.content[:32]!r}"

        # Also verify full skinned character FBX export with UE5 bone renaming when mannequin exists
        mannequin_path = Path("bridges/mannequins/female_mannequin.glb")
        if mannequin_path.is_file():
            rig_rec = store.import_path(
                mannequin_path,
                source="local",
                name="Mannequin.glb",
                skeleton_standard="assetstudio_mannequin",
            )
            exp_char_fbx = client.post(
                "/production/motion/export",
                json={
                    "motionIds": [walk["id"]],
                    "modelId": rig_rec["id"],
                    "format": "fbx",
                    "skeletonStandard": "ue5",
                    "fps": 30,
                    "rootMotionMode": "in_place",
                    "onlyAnimation": False,
                    "name": "UE5_Mannequin_Walk",
                },
            )
            assert exp_char_fbx.status_code == 200, exp_char_fbx.text
            dl_char = client.get(exp_char_fbx.json()["downloadUrl"])
            assert dl_char.status_code == 200
            assert dl_char.content.startswith(b"Kaydara FBX Binary")
            assert len(dl_char.content) > len(dl_fbx.content)
