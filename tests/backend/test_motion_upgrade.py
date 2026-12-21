import asyncio
from pathlib import Path
import numpy as np

from core_daemon import motion_edit, motion_engine
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store


def _make_simple_plan(duration: float = 2.0):
    return {
        "name": "cast_test",
        "fps": 30,
        "duration": duration,
        "poses": [
            {"time": 0.0, "root": [0, 0, 0], "rotations": {"RightUpperArm": [0, 0, 0], "Hips": [0, 0, 0]}},
            {"time": 1.0, "root": [0, -0.12, 0], "rotations": {"RightUpperArm": [-40, 0, 30], "Hips": [12, 0, 0]}},
            {"time": 2.0, "root": [0, 0, 0], "rotations": {"RightUpperArm": [10, 0, -25], "Hips": [0, 0, 0]}},
        ],
    }


def test_text_motion_smoothstep_and_foot_grounding(tmp_path: Path):
    glb_bytes = motion_engine.text_motion_glb(_make_simple_plan())
    p = tmp_path / "m.glb"
    p.write_bytes(glb_bytes)
    doc = motion_edit._load_glb(p)
    assert "meshes" not in doc.gltf and "materials" not in doc.gltf
    assert len(doc.gltf.get("skins") or []) == 1
    anim = doc.gltf["animations"][0]
    # Root translation channel (sampler 0) should never sink hips unrealistically when foot grounding runs
    _, trans, _ = motion_edit._read_sampler_track(doc, anim["samplers"][0], "VEC3", "root")
    assert len(trans) >= 60
    assert float(np.min(trans[:, 1])) > 0.70


def test_trim_and_seamless_loop_blends_tail_to_head(tmp_path: Path):
    src = tmp_path / "src.glb"
    src.write_bytes(motion_engine.text_motion_glb(_make_simple_plan(2.0)))

    trimmed_bytes = motion_edit.trim_and_loop_motion(
        src, start_frame=0, end_frame=45, loop_blend_frames=8, skeleton_standard="assetstudio_engine"
    )
    out = tmp_path / "trimmed.glb"
    out.write_bytes(trimmed_bytes)

    doc = motion_edit._load_glb(out)
    anim = doc.gltf["animations"][0]
    for ch in anim["channels"]:
        if ch["target"]["path"] == "rotation":
            ts, qs, _ = motion_edit._read_sampler_track(doc, anim["samplers"][ch["sampler"]], "VEC4", "rot")
            assert len(ts) == 46
            assert abs(float(np.dot(qs[0], qs[-1]))) > 0.999


def test_a_pose_retarget_alignment_differs_from_unaligned(tmp_path: Path):
    # Create T-pose source motion
    src = tmp_path / "tpose_src.glb"
    src.write_bytes(motion_engine.text_motion_glb(_make_simple_plan(1.0)))

    # Build a skinned target GLB with A-pose arms (arms angled 40 deg down)
    dst_doc = motion_edit._load_glb(src)
    # Add a minimal skin referencing all 17 joints so retarget_motion accepts it
    nodes = dst_doc.gltf["nodes"]
    for nd in nodes:
        if nd.get("name") == "LeftLowerArm":
            nd["translation"] = [0.21, -0.17, 0.0]
        elif nd.get("name") == "RightLowerArm":
            nd["translation"] = [-0.21, -0.17, 0.0]
    dst_doc.gltf["skins"] = [{"joints": list(range(len(nodes)))}]
    dst_doc.gltf["animations"] = []
    dst = tmp_path / "apose_dst.glb"
    dst.write_bytes(motion_edit._dump_glb(dst_doc))

    aligned_bytes = motion_edit.retarget_motion(
        src,
        dst,
        align_rest_pose=True,
        ground_feet=True,
        loop_blend_frames=5,
        source_skeleton_standard="assetstudio_engine",
        target_skeleton_standard="assetstudio_engine",
    )
    raw_bytes = motion_edit.retarget_motion(
        src,
        dst,
        align_rest_pose=False,
        ground_feet=False,
        loop_blend_frames=0,
        source_skeleton_standard="assetstudio_engine",
        target_skeleton_standard="assetstudio_engine",
    )

    a_path, r_path = tmp_path / "aligned.glb", tmp_path / "raw.glb"
    a_path.write_bytes(aligned_bytes)
    r_path.write_bytes(raw_bytes)
    a_doc = motion_edit._load_glb(a_path)
    r_doc = motion_edit._load_glb(r_path)

    # LeftUpperArm node index is 5: aligned rest pose should lift arm into T-pose relative to unaligned
    def arm_q0(doc):
        anim = doc.gltf["animations"][0]
        for ch in anim["channels"]:
            if ch["target"]["node"] == 5 and ch["target"]["path"] == "rotation":
                _, qs, _ = motion_edit._read_sampler_track(doc, anim["samplers"][ch["sampler"]], "VEC4", "arm")
                return qs[0]
        raise AssertionError("arm channel missing")

    dot = abs(float(np.dot(arm_q0(a_doc), arm_q0(r_doc))))
    assert dot < 0.96, f"Expected A-pose alignment to rotate rest arm meaningfully, got dot={dot}"


def _tool_actions(mcp) -> dict[str, set]:
    """Domain tool name -> the literals its `action` parameter accepts, as an MCP client would read them."""
    def literals(prop):
        found = set(prop.get("enum", [])) | ({prop["const"]} if "const" in prop else set())
        for branch in prop.get("anyOf", []):
            found |= literals(branch)
        return found

    return {t.name: literals(t.inputSchema["properties"]["action"]) for t in asyncio.run(mcp.list_tools())}


def test_mcp_exposes_new_motion_tools(tmp_path: Path):
    """The motion domain tool offers retarget, trim/loop, weapon attach and the quality audit as actions."""
    store = Store(tmp_path)
    actions = _tool_actions(create_compact_mcp(store))
    assert {"retarget", "trim_loop", "attach_weapon", "audit_quality"}.issubset(actions["motion"])


def test_asset_categories_tags_and_delete_api(tmp_path):
    """Store & REST API support categorizing, tagging, filtering, renaming, and single/batch delete with disk cleanup."""
    from fastapi.testclient import TestClient
    from core_daemon.api import create_app
    from core_daemon.store import Store

    store = Store(tmp_path / "core")
    token = "test-token-0123456789abcdef012345"
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(create_app(store, token))

    # Create 3 distinct minimal valid GLBs
    ids = []
    for idx, fname in enumerate(["summoner_cast.glb", "broken_test_1.glb", "broken_test_2.glb"]):
        plan = {
            "name": f"Clip_{idx}",
            "fps": 30,
            "duration": 0.4,
            "poses": [
                {"time": 0.0, "root": [0, 0, 0], "rotations": {"RightUpperArm": [0, 0, 10 + idx * 5]}},
                {"time": 0.4, "root": [0, 0, 0], "rotations": {"RightUpperArm": [0, 0, -20 - idx * 5]}},
            ],
        }
        p = tmp_path / fname
        p.write_bytes(motion_engine.text_motion_glb(plan))
        rec = store.import_path(p, source="motion", name=fname)
        ids.append(rec["id"])

    # Update name, category & tags on first asset via POST /assets/{id}/meta
    res = client.post(
        f"/assets/{ids[0]}/meta",
        json={"name": "暗黑召唤师三段施法.glb", "category": "character_anim", "tags": ["已验收", "Mixamo", "已验收"]},
        headers=headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert body["name"] == "暗黑召唤师三段施法.glb"
    assert body["category"] == "character_anim"
    assert body["tags"] == ["已验收", "Mixamo"]

    # Filter by category & tag
    listed = client.get("/assets?category=character_anim&tag=Mixamo", headers=headers).json()["assets"]
    assert [a["id"] for a in listed] == [ids[0]]

    # Single delete second asset and confirm GLB blob reclaimed
    sha1 = store.asset(ids[1])["sha256"]
    blob1 = store.objects / f"{sha1}.glb"
    assert blob1.is_file()
    del1 = client.post(f"/assets/{ids[1]}/delete", json={}, headers=headers)
    assert del1.status_code == 200
    assert del1.json()["deleted"] == [ids[1]]
    assert del1.json()["freedBytes"] > 0
    assert not blob1.exists()

    # Batch delete third asset
    del_batch = client.post("/assets/batch-delete", json={"ids": [ids[2], "glb-nonexistent"]}, headers=headers)
    assert del_batch.status_code == 200
    assert del_batch.json()["deleted"] == [ids[2]]
    assert del_batch.json()["skipped"] == ["glb-nonexistent"]

    # Only the clean tagged asset remains
    rem = client.get("/assets", headers=headers).json()["assets"]
    assert [a["id"] for a in rem] == [ids[0]]


def test_ik_solver_presets_blending_multiclip_and_assemblies(preset_login, tmp_path):
    """Verify Pillar 1 (2-Bone IK + Thumb-Up grip), Pillar 3 (curated presets, layered blend, multi-clip),
    Pillar 4 (non-destructive character assemblies), and REST endpoints."""
    import numpy as np
    from fastapi.testclient import TestClient
    from core_daemon import assemblies, ik_solver, motion_library
    from core_daemon.api import create_app
    from core_daemon.store import Store
    from tests.backend._legacy_ik_fixtures import staff_idle_pose

    # 1) Pillar 1: Analytical 2-Bone IK bends elbow ~90 deg forward and keeps thumb vertical UP!
    rp, lq = ik_solver.solve_semantic_ik_pose(staff_idle_pose(0.0))
    wpos, wq = {}, {}
    for b in ik_solver._BONE_NAMES:
        p = ik_solver._PARENTS[b]
        if p is None:
            wpos[b], wq[b] = rp, lq[b]
        else:
            wpos[b] = wpos[p] + ik_solver._quat_rotate(wq[p], ik_solver._REST_OFFSETS[b])
            wq[b] = ik_solver._quat_norm(ik_solver._quat_mul(wq[p], lq[b]))
    u_vec = ik_solver._norm(wpos["RightLowerArm"] - wpos["RightUpperArm"])
    f_vec = ik_solver._norm(wpos["RightHand"] - wpos["RightLowerArm"])
    elbow_deg = float(np.degrees(np.arccos(np.clip(np.dot(u_vec, f_vec), -1.0, 1.0))))
    thumb_dir = ik_solver._quat_rotate(wq["RightHand"], np.array([0.0, 0.0, 1.0]))
    assert 60.0 <= elbow_deg <= 115.0, f"Expected natural bent elbow, got {elbow_deg}"
    assert thumb_dir[1] > 0.90, f"Expected thumb-up vertical grip (+Y), got {thumb_dir}"

    # 2) Pillar 3: Curated presets + layered upper-body blending + multi-clip packing
    store = Store(tmp_path / "core")
    idle_res = motion_library.generate_preset_motion(store, "staff_idle_breath")
    cast_res = motion_library.generate_preset_motion(store, "staff_summon_cast")
    assert idle_res["ok"] and cast_res["ok"]

    blended = motion_library.blend_motion_layers(
        store, idle_res["asset"]["id"], cast_res["asset"]["id"], mask="upper_body", weight=0.8
    )
    assert blended["ok"] and blended["blendedBones"] >= 4

    # 3) Pillar 4: Non-destructive Character Assembly CRUD + REST routes
    token = "test-token-0123456789abcdef012345"
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(create_app(store, token))

    presets_resp = client.get("/production/motion/presets", headers=headers)
    assert presets_resp.status_code == 200
    assert len(presets_resp.json()["presets"]) >= 5

    save_resp = client.post(
        "/production/assemblies",
        json={
            "name": "测试召唤师装配包",
            "rigAssetId": idle_res["asset"]["id"],
            "clips": [{"name": "Idle", "presetId": "staff_idle_breath"}],
            "weapons": [{"boneName": "RightHand", "gripPreset": "staff_vertical"}],
            "tags": ["IK精解"],
        },
        headers=headers,
    )
    assert save_resp.status_code == 200
    asm_id = save_resp.json()["assembly"]["id"]
    listed = client.get("/production/assemblies", headers=headers).json()["assemblies"]
    assert any(a["id"] == asm_id for a in listed)
    assert client.post(f"/production/assemblies/{asm_id}/delete", json={}, headers=headers).status_code == 200
