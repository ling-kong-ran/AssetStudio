import copy
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_daemon import motion_doc, motion_edit as edit, motion_engine, motion_library, production
from core_daemon.api import create_app
from core_daemon.store import Store, inspect_glb

# Motion presets come from the seeded cloud catalogue (tests/backend/cloud_fixture.py).
pytestmark = pytest.mark.usefixtures("preset_login")


def make_clip(path, roots=None, times=(0, 0.5, 1)):
    if roots is None:
        roots = [[0, 0.94, 0]] * len(times)
    rotations = {joint: np.tile([0, 0, 0, 1], (len(times), 1)) for joint in motion_engine.JOINT_ORDER}
    path.write_bytes(motion_engine._build_glb("Probe", np.array(times), np.array(roots), rotations))
    return path


def sampler(doc, bone, path, index=0):
    anim = doc.gltf["animations"][index]
    node = next(i for i, n in enumerate(doc.gltf["nodes"]) if n["name"] == bone)
    ch = next(c for c in anim["channels"] if c["target"] == {"node": node, "path": path})
    return anim["samplers"][ch["sampler"]]


def track(doc, bone, path, index=0):
    return edit._read_accessor(doc, sampler(doc, bone, path, index)["output"])


def write_result(path, data):
    path.write_bytes(data)
    inspect_glb(path)
    return edit._load_glb(path)


def duplicate_clip(path):
    doc = edit._load_glb(path)
    first = doc.gltf["animations"][0]
    doc.gltf["animations"].append(dict(copy.deepcopy(first), name="Second"))
    path.write_bytes(edit._dump_glb(doc))
    return first


def completed_asset(client, response):
    assert response.status_code == 200, response.text
    job_id = response.json()["jobId"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = client.get("/production/jobs/" + job_id).json()
        if job["status"] in ("failed", "succeeded"):
            assert job["status"] == "succeeded", job
            return job["asset"]
        time.sleep(.05)
    pytest.fail(f"Production job {job_id} timed out")


def test_grounding_preserves_airborne_hip_height(tmp_path):
    roots = [[0, y, 0] for y in (1, 1.30, 1)]
    source = make_clip(tmp_path / "jump.glb", roots)
    dst = edit._load_glb(source)
    dst.gltf["nodes"][0]["translation"][1] = 1.0
    # Match rest hips height on both rigs to measure the grounding change in meters.
    source.write_bytes(edit._dump_glb(dst))
    dst.gltf["skins"] = [{"joints": list(range(17))}]
    target = tmp_path / "target.glb"
    target.write_bytes(edit._dump_glb(dst))
    out = write_result(
        tmp_path / "jump_out.glb",
        edit.retarget_motion(
            source,
            target,
            ground_feet=True,
            source_skeleton_standard="assetstudio_engine",
            target_skeleton_standard="assetstudio_engine",
        ),
    )
    y = track(out, "Hips", "translation")[:, 1]
    assert y[1] - y[0] >= 0.95 * 0.30
    assert y[-1] == pytest.approx(y[0])


@pytest.mark.parametrize(("target_joint", "bone"), [("left_upper_arm", "LeftUpperArm"), ("chest", "Chest"), ("LeftUpperArm", "LeftUpperArm")])
def test_canonical_edit_targets_selected_clip_only(tmp_path, target_joint, bone):
    from core_daemon.store import Problem

    src = make_clip(tmp_path / "two.glb")
    first = duplicate_clip(src)
    params = {"joint": target_joint, "frame": 15, "rotation": [90, 0, 0], "speed": 2}
    out = write_result(
        tmp_path / "out.glb",
        edit.edit_motion(src, params, clip_index=1, skeleton_standard="assetstudio_engine"),
    )
    assert out.gltf["animations"][0] == first
    np.testing.assert_allclose(track(out, bone, "rotation")[1], [0, 0, 0, 1])
    np.testing.assert_allclose(track(out, bone, "rotation", 1)[1], [2**-0.5, 0, 0, 2**-0.5])
    # Alias names (e.g. Mixamo "LeftArm") are NOT guessed when editing an assetstudio_engine clip
    with pytest.raises(Problem) as bad_bone:
        edit.edit_motion(src, {"joint": "LeftArm", "frame": 15, "rotation": [90, 0, 0]}, clip_index=1, skeleton_standard="assetstudio_engine")
    assert bad_bone.value.code == "BONE_NOT_FOUND"
    for idx in (-1, 2):
        with pytest.raises(ValueError, match="clip_index"):
            edit.edit_motion(src, params, clip_index=idx, skeleton_standard="assetstudio_engine")


@pytest.mark.parametrize(("preserve", "distance"), [(True, 0.12), (False, 1.0)])
def test_trim_preserves_morph_weights_and_locomotion(tmp_path, preserve, distance):
    src = make_clip(tmp_path / "walk.glb", [[0, .94, 0], [0, .97, distance/2], [0, 1, distance]])
    first = duplicate_clip(src)
    doc = edit._load_glb(src)
    pos_acc = edit._append_float32_accessor(doc, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), "VEC3")
    delta = edit._append_float32_accessor(doc, np.zeros((3, 3), dtype=np.float32), "VEC3")
    doc.gltf["meshes"] = [{"name": "MorphTest", "primitives": [{"attributes": {"POSITION": pos_acc}, "targets": [{"POSITION": delta}, {"POSITION": delta}]}]}]
    doc.gltf["nodes"][0]["mesh"] = 0
    anim = doc.gltf["animations"][1]
    anim["channels"].append({"sampler": len(anim["samplers"]), "target": {"node": 0, "path": "weights"}})
    anim["samplers"].append({"input": anim["samplers"][0]["input"],
                             "output": edit._append_float32_accessor(doc, [0, 1, .5, .5, 1, 0], "SCALAR")})
    src.write_bytes(edit._dump_glb(doc))
    out = write_result(tmp_path / "trim.glb", edit.trim_and_loop_motion(
        src, start_frame=3, end_frame=27, loop_blend_frames=6, clip_index=1, preserve_root_motion=preserve,
        skeleton_standard="assetstudio_engine"))
    assert out.gltf["animations"][0] == first
    roots = track(out, "Hips", "translation", 1)
    np.testing.assert_allclose(roots[:, 2], np.linspace(.1, .9, 25)*distance, atol=1e-6)
    assert roots[-1, 1] == pytest.approx(roots[0, 1])
    weights = track(out, "Hips", "weights", 1).reshape(-1, 2)
    np.testing.assert_allclose(weights[:, 0], np.linspace(.1, .9, 25), atol=1e-6)
    np.testing.assert_allclose(weights.sum(axis=1), 1)


def test_analysis_fk_center_of_mass_and_contacts(tmp_path):
    src = make_clip(tmp_path / "hop.glb", [[0, .94, 0], [0, 1.24, 0], [0, .94, 0]])
    a = edit.analyze_motion_clip(src, skeleton_standard="assetstudio_engine")
    json.dumps(a, allow_nan=False)
    assert set(a) == {"clipIndex", "clipCount", "clipNames", "fps", "frameCount", "duration",
                      "joints", "keyframes", "trajectories", "contacts", "comGround",
                      "rigMap", "skeletonStandard", "needsRigMap"}
    assert (a["clipCount"], a["clipIndex"], a["clipNames"], a["duration"]) == (1, 0, ["Probe"], 1)
    assert a["keyframes"] == [0, 15, 30]
    assert {"name": "Hips", "canonical": "hips", "parent": None} in a["joints"]
    assert {"name": "LeftHand", "canonical": "left_hand", "parent": "LeftLowerArm"} in a["joints"]
    traj = a["trajectories"]
    assert set(traj) == {"com", "hips", "left_hand", "right_hand", "left_foot", "right_foot"}
    assert all(np.shape(v) == (a["frameCount"], 3) for v in traj.values())
    np.testing.assert_allclose(np.array(traj["com"])[:, [0, 2]], a["comGround"])
    rest_com_y = .50 * np.mean([.94, 1.08, 1.28]) + .08*1.56 + .10*1.39 + .32*np.mean([.90, .47, .05])
    assert traj["com"][0][1] == pytest.approx(rest_com_y)
    assert traj["com"][15][1] - traj["com"][0][1] == pytest.approx(.3)
    assert traj["left_foot"][0][1] == pytest.approx(.05)
    assert traj["left_hand"][0][0] == pytest.approx(.70)
    for foot in ("left_foot", "right_foot"):
        spans = [c for c in a["contacts"] if c["effector"] == foot]
        assert len(spans) == 2
        assert spans[0]["startFrame"] == 0 and spans[1]["endFrame"] == 30
        assert spans[0]["endFrame"] < 15 < spans[1]["startFrame"]
    long = make_clip(tmp_path / "long.glb", times=(0, 15))
    assert edit.analyze_motion_clip(long, skeleton_standard="assetstudio_engine")["frameCount"] == 360


def test_document_revisions_sparse_keys_and_ballistics(tmp_path):
    store = Store(tmp_path / "store")
    src = make_clip(tmp_path / "src.glb")
    original = src.read_bytes()
    payload = motion_doc.MotionDocumentModel(assetId="test", autoPhysics=True, physicsBlend=1,
        overrides=[{"bone": "LeftUpperArm", "frame": 15, "rotation": [1, 0, 0, 0]}],
        contacts=[{"effector": "left_foot", "startFrame": i, "endFrame": i} for i in (0, 30)])
    assert motion_doc.save_doc(store, payload) == 1
    assert motion_doc.save_doc(store, payload.model_copy(update={"physicsBlend": .5})) == 2
    assert motion_doc.load_doc(store, "test").physicsBlend == .5
    assert motion_doc.load_doc(store, "test", revision=1) == payload
    assert motion_doc.load_doc(store, "test", 1) is None
    assert (store.root / "production" / "motion_docs.db").is_file()
    out = write_result(
        tmp_path / "compiled.glb",
        edit.apply_motion_document(src, payload.model_dump(), skeleton_standard="assetstudio_engine"),
    )
    # Moving the arm about its own longitudinal axis leaves CoM unchanged.
    y = track(out, "Hips", "translation")[:, 1]
    t = np.arange(31) / 30
    np.testing.assert_allclose(y, .94 + 4.905*t*(1-t), atol=1e-6)
    arm = track(out, "LeftUpperArm", "rotation")
    np.testing.assert_allclose(arm[15], [1, 0, 0, 0], atol=1e-6)
    assert 0 < arm[7, 0] < arm[14, 0] < 1
    assert sampler(out, "RightUpperArm", "rotation") == sampler(edit._load_glb(src), "RightUpperArm", "rotation")
    assert src.read_bytes() == original


def test_locked_stance_damps_drift_and_penetration(tmp_path):
    src = make_clip(tmp_path / "slide.glb", [[0, .94, 0], [.1, .90, 0], [.2, .86, 0]])
    out = write_result(tmp_path / "fixed.glb", edit.apply_motion_document(src, {
        "assetId": "probe", "autoPhysics": True, "physicsBlend": 1,
        "contacts": [{"effector": "left_foot", "startFrame": 0, "endFrame": 30}],
    }, skeleton_standard="assetstudio_engine"))
    root = track(out, "Hips", "translation")
    assert 0 < root[-1, 0] < .2
    assert .86 < root[-1, 1] < .94


def test_layer_blend_changes_axes_between_rest_frames(tmp_path):
    store = Store(tmp_path / "store")
    base = make_clip(tmp_path / "base.glb")
    first = duplicate_clip(base)
    doc = edit._load_glb(base)
    arm = motion_engine.JOINT_ORDER.index("LeftUpperArm")
    base_rest = edit._euler_xyz_deg_to_quat(0, 0, 90)
    doc.gltf["nodes"][arm]["rotation"] = base_rest.tolist()
    base.write_bytes(edit._dump_glb(doc))
    overlay = make_clip(tmp_path / "overlay.glb")
    overlay.write_bytes(
        edit.edit_motion(
            overlay,
            {"joint": "LeftUpperArm", "frame": 15, "rotation": [90, 0, 0]},
            skeleton_standard="assetstudio_engine",
        )
    )
    base_id = store.import_path(base, skeleton_standard="assetstudio_engine")["id"]
    overlay_id = store.import_path(overlay, skeleton_standard="assetstudio_engine")["id"]
    result = motion_library.blend_motion_layers(store, base_id, overlay_id, mask="left_arm", clip_index=1)
    out = edit._load_glb(store.asset_path(result["asset"]["id"]))
    assert out.gltf["animations"][0] == first
    qs = track(out, "LeftUpperArm", "rotation", 1)
    np.testing.assert_allclose(qs[0], base_rest, atol=1e-6)
    expected = edit._quat_mul(edit._euler_xyz_deg_to_quat(90, 0, 0), base_rest)
    assert abs(qs[15] @ expected) == pytest.approx(1)


@pytest.mark.parametrize("category", ["motion_clip", "character_anim"])
def test_document_endpoints_and_job_archive(tmp_path, category):
    store = Store(tmp_path / "store")
    src = make_clip(tmp_path / "src.glb")
    duplicate_clip(src)
    asset = store.import_path(src, category=category, skeleton_standard="assetstudio_engine")
    ident = asset["id"]
    token = "motion-test-token-0123456789abcdef"
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as client:
        route = f"/production/motion/doc/{ident}"
        analysis = client.get(f"/production/motion/analyze/{ident}?clipIndex=1").json()
        assert analysis["clipIndex"] == 1 and analysis["clipNames"] == ["Probe", "Second"]
        assert client.get(f"{route}?clipIndex=2").status_code == 422
        doc = client.get(f"{route}?clipIndex=1").json()
        assert doc["contacts"] == analysis["contacts"] and doc["contacts"]
        doc["overrides"] = [{"bone": "LeftUpperArm", "frame": 15, "rotation": [1, 0, 0, 0], "ease": "linear"}]
        compiled = completed_asset(client, client.post(route + "/commit", json=doc))
        assert compiled["category"] == category and compiled["id"] != ident
        out = edit._load_glb(store.asset_path(compiled["id"]))
        np.testing.assert_allclose(track(out, "LeftUpperArm", "rotation", 1)[15], [1, 0, 0, 0])
        assert client.get(route + "?clipIndex=1").json()["overrides"][0]["bone"] == "LeftUpperArm"
        assert client.get(route).json()["overrides"] == []


def test_edit_trim_retarget_jobs_and_versioned_preview(tmp_path, monkeypatch):
    store = Store(tmp_path / "store")
    src = make_clip(tmp_path / "walk.glb", [[0, .94, z] for z in (0, .1, .2)])
    first = duplicate_clip(src)
    ident = store.import_path(src, skeleton_standard="assetstudio_engine")["id"]
    mannequin = tmp_path / "rig.glb"
    rig = edit._load_glb(src)
    rig.gltf["skins"] = [{"joints": list(range(17))}]
    del rig.gltf["animations"]
    mannequin.write_bytes(edit._dump_glb(rig))
    rig_id = store.import_path(mannequin, skeleton_standard="assetstudio_engine")["id"]
    monkeypatch.setattr(production, "find_mannequin_glb", lambda gender: mannequin)
    token = "motion-test-token-0123456789abcdef"
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as client:
        edited = completed_asset(client, client.post(f"/production/motion/edit/{ident}", json={
            "joint": "LeftUpperArm", "frame": 15, "rotation": [90, 0, 0], "clipIndex": 1,
        }))
        out = edit._load_glb(store.asset_path(edited["id"]))
        assert out.gltf["animations"][0] == first
        assert track(out, "LeftUpperArm", "rotation", 1)[1, 0] == pytest.approx(2**-.5)
        trimmed = completed_asset(client, client.post(f"/production/motion/trim/{ident}", json={
            "endFrame": 24, "loopBlendFrames": 4, "clipIndex": 1, "preserveRootMotion": True,
        }))
        out = edit._load_glb(store.asset_path(trimmed["id"]))
        assert out.gltf["animations"][0] == first
        assert track(out, "Hips", "translation", 1)[-1, 2] == pytest.approx(.16)
        settings = {"alignRestPose": False, "groundFeet": False, "loopBlendFrames": 2}
        result = completed_asset(client, client.post(f"/production/motion/retarget/{ident}",
                                                      json={"modelId": rig_id, **settings}))
        history = client.get(f"/assets/{result['id']}/history").json()["revisions"]
        assert settings.items() <= history[0]["operation"].items()

        # Preview requires explicit modelId or mannequin
        assert client.get(f"/production/motion/preview/{ident}").status_code == 422

        cache = store.root / "production" / "mannequin_cache"
        cache.mkdir(exist_ok=True)
        old_name = f"{production._sha256_file(src)[:16]}_female_{production._sha256_file(mannequin)[:8]}.glb"
        (cache / old_name).write_bytes(b"old cache" * 200)
        response = client.get(f"/production/motion/preview/{ident}?modelId={rig_id}")
        assert response.status_code == 200 and response.content[:4] == b"glTF"
        assert response.content == next(cache.glob("v*.glb")).read_bytes()


@pytest.mark.parametrize(("ease", "fraction"), [("smooth", .15625), ("linear", .25), ("step", 0)])
def test_sparse_translation_interpolation(tmp_path, ease, fraction):
    src = make_clip(tmp_path / "reach.glb")
    result = edit.apply_motion_document(src, {"assetId": "reach", "overrides": [
        {"bone": "LeftHand", "frame": 5, "translation": [.25, 0, 0], "ease": ease},
        {"bone": "LeftHand", "frame": 25, "translation": [.25, 1, 0]},
    ]}, skeleton_standard="assetstudio_engine")
    out = write_result(tmp_path / "edited.glb", result)
    y = track(out, "LeftHand", "translation")[:, 1]
    np.testing.assert_allclose(y[[0, 5, 10, 25, 30]], [0, 0, fraction, 1, 0])


def test_spine_overlap_responds_to_physics_blend(tmp_path):
    src = make_clip(tmp_path / "turn.glb")
    src.write_bytes(
        edit.edit_motion(
            src,
            {"joint": "Chest", "frame": 15, "rotation": [0, 90, 0]},
            skeleton_standard="assetstudio_engine",
        )
    )
    for blend in (0, 1):
        data = edit.apply_motion_document(
            src,
            {"assetId": "turn", "autoPhysics": True, "physicsBlend": blend},
            skeleton_standard="assetstudio_engine",
        )
        out = write_result(tmp_path / "out.glb", data)
        rot = track(out, "Chest", "rotation")
        if blend:
            assert 0 < rot[15, 1] < 2**-.5
            assert rot[-1, 1] == pytest.approx(0)
        else:
            np.testing.assert_allclose(rot, track(edit._load_glb(src), "Chest", "rotation"))


def test_treadmill_walk_cycle_detects_contacts_and_stays_grounded(tmp_path):
    store = Store(tmp_path / "store")
    created = motion_library.generate_preset_motion(store, "walk_cycle")
    aid = created["asset"]["id"]
    src = store.asset_path(aid)
    analysis = edit.analyze_motion_clip(src, store=store, asset_id=aid)
    # Continuous 30 FPS gait keeps the supporting foot flat on the floor (zero stance hop!)
    lf_y = np.array(analysis["trajectories"]["left_foot"])[:, 1]
    rf_y = np.array(analysis["trajectories"]["right_foot"])[:, 1]
    assert np.minimum(lf_y, rf_y).max() - np.minimum(lf_y, rf_y).min() < 0.005
    hips_y = np.array(analysis["trajectories"]["hips"])[:, 1]
    assert np.abs(np.diff(hips_y)).max() < 0.012
    left_spans = [c for c in analysis["contacts"] if c["effector"] == "left_foot"]
    right_spans = [c for c in analysis["contacts"] if c["effector"] == "right_foot"]
    assert left_spans and right_spans
    covered = set()
    for c in analysis["contacts"]:
        covered.update(range(c["startFrame"], c["endFrame"] + 1))
    assert len(covered) == analysis["frameCount"]

    before_hips = track(edit._load_glb(src), "Hips", "translation")
    out = write_result(
        tmp_path / "walk_physics.glb",
        edit.apply_motion_document(
            src,
            {
                "assetId": aid,
                "autoPhysics": True,
                "physicsBlend": 0.65,
                "contacts": analysis["contacts"],
            },
            store=store,
            asset_id=aid,
        ),
    )
    after_hips = track(out, "Hips", "translation")
    assert after_hips[:, 1].max() - before_hips[:, 1].max() < 0.03
    assert np.ptp(after_hips[:, 2]) - np.ptp(before_hips[:, 2]) < 0.03


def test_empty_contacts_never_hallucinate_ballistic_jump(tmp_path):
    src = make_clip(tmp_path / "flat.glb")
    out = write_result(
        tmp_path / "flat_physics.glb",
        edit.apply_motion_document(
            src,
            {
                "assetId": "flat",
                "autoPhysics": True,
                "physicsBlend": 1.0,
                "contacts": [],
            },
            skeleton_standard="assetstudio_engine",
        ),
    )
    y = track(out, "Hips", "translation")[:, 1]
    np.testing.assert_allclose(y, 0.94, atol=1e-6)


def test_store_preserves_explicit_category_and_never_guesses_from_filename(tmp_path):
    store = Store(tmp_path / "store")
    base = make_clip(tmp_path / "base.glb")

    def _attach_dummy_mesh(doc):
        pos_acc = edit._append_float32_accessor(doc, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), "VEC3")
        doc.gltf["meshes"] = [{"name": "Body", "primitives": [{"attributes": {"POSITION": pos_acc}}]}]
        doc.gltf["nodes"][0]["mesh"] = 0
        return doc

    # 1) Importing without explicit category stores "uncategorized" regardless of filename or mesh/rig structure.
    static_doc = _attach_dummy_mesh(edit._load_glb(base))
    static_doc.gltf.pop("animations", None)
    static_doc.gltf.pop("skins", None)
    statue = tmp_path / "cyberpunk_hero_statue.glb"
    statue.write_bytes(edit._dump_glb(static_doc))
    assert store.import_path(statue, source="tripo")["category"] == "uncategorized"

    weapon_doc = copy.deepcopy(static_doc)
    weapon_doc.gltf["nodes"][0]["name"] = "NeonSwordRoot"
    sword = tmp_path / "neon_sword.glb"
    sword.write_bytes(edit._dump_glb(weapon_doc))
    assert store.import_path(sword, source="tripo")["category"] == "uncategorized"
    # 2) Explicit category is preserved verbatim (independent of filename).
    explicit_store = Store(tmp_path / "store_explicit")
    assert explicit_store.import_path(sword, source="tripo", category="weapon_prop")["category"] == "weapon_prop"
    assert explicit_store.import_path(statue, source="tripo", category="scene_prop")["category"] == "scene_prop"

    # 3) Rigged / animated / pure-motion GLBs respect explicit category and stay uncategorized when omitted.
    rig_doc = _attach_dummy_mesh(edit._load_glb(base))
    rig_doc.gltf.pop("animations", None)
    rig_doc.gltf["skins"] = [{"joints": list(range(17))}]
    ai_girl = tmp_path / "赛博机甲少女.glb"
    ai_girl.write_bytes(edit._dump_glb(rig_doc))
    assert store.import_path(ai_girl, source="tripo")["category"] == "uncategorized"
    assert explicit_store.import_path(ai_girl, source="tripo", category="rigged_char")["category"] == "rigged_char"

    anim_doc = _attach_dummy_mesh(edit._load_glb(base))
    anim_doc.gltf["skins"] = [{"joints": list(range(17))}]
    ai_anim = tmp_path / "赛博机甲少女_待机.glb"
    ai_anim.write_bytes(edit._dump_glb(anim_doc))
    assert explicit_store.import_path(ai_anim, source="meshy", category="character_anim")["category"] == "character_anim"
    assert explicit_store.import_path(base, source="local", category="motion_clip")["category"] == "motion_clip"


def test_spatial_auto_bone_mapping_and_model_preview_endpoint(tmp_path):
    store = Store(tmp_path / "store")
    created = motion_library.generate_preset_motion(store, "walk_cycle")
    motion_id = created["asset"]["id"]

    # Build a target rigged character whose 17 joints have completely opaque custom names ("Joint_00".."Joint_16")
    raw = make_clip(tmp_path / "custom_rig.glb")
    doc = edit._load_glb(raw)
    del doc.gltf["animations"]
    doc.gltf["skins"] = [{"joints": list(range(17))}]
    for i in range(17):
        doc.gltf["nodes"][i]["name"] = f"CustomJoint_{i:02d}"
    rig_path = tmp_path / "custom_rig_renamed.glb"
    rig_path.write_bytes(edit._dump_glb(doc))
    model_id = store.import_path(rig_path, source="tripo", name="异构自建骨骼角色.glb")["id"]

    token = "motion-test-token-0123456789abcdef"
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as client:
        rig_map = client.get(f"/production/motion/rig-map/{model_id}")
        assert rig_map.status_code == 200, rig_map.text
        info = rig_map.json()
        assert info["rigType"] == "unknown"
        assert info["coverage"]["matched"] == 0
        assert len(info["spatialSlots"]) >= 15

        # Previewing before saving a rig map fails explicitly instead of silently applying spatial guesses.
        preview_before = client.get(f"/production/motion/preview/{motion_id}?modelId={model_id}")
        assert preview_before.status_code == 422

        # User confirms the spatial suggestions explicitly via POST /rig-map/{id}
        saved = client.post(
            f"/production/motion/rig-map/{model_id}",
            json={"boneMap": info["spatialProposal"]},
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["coverage"]["matched"] >= 15

        preview = client.get(f"/production/motion/preview/{motion_id}?modelId={model_id}")
        assert preview.status_code == 200, preview.text
        assert preview.content[:4] == b"glTF"
        out = write_result(tmp_path / "preview_custom.glb", preview.content)
        assert out.gltf.get("animations") and len(out.gltf["animations"][0]["channels"]) >= 15
