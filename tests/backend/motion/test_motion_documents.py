"""Changing one clip: a joint, the document of keys and foot contacts, trimming it to a loop, a layer on top, and the
same over HTTP."""
import asyncio
import copy
import json

import numpy as np
import pytest
from engine_clips import STANDARD, engine_character, engine_clip
from fastapi.testclient import TestClient
from motion_fixtures import asset_of, sampler, track

from core_daemon import motion_doc, motion_edit as edit, motion_engine, motion_library, production
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store, inspect_glb

TOKEN = "motion-test-token-0123456789abcdef"
ON_ENGINE = {"source_skeleton_standard": STANDARD, "target_skeleton_standard": STANDARD}


def make_clip(path, hips=None, times=(0, 0.5, 1)):
    path.write_bytes(engine_clip("Probe", times=times, hips=hips))
    return path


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


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "store")


@pytest.fixture
def client(store):
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as api:
        yield api


def test_grounding_preserves_airborne_hip_height(tmp_path):
    source = make_clip(tmp_path / "jump.glb", [(0, 0, 0), (0, 0.3, 0), (0, 0, 0)])
    target = tmp_path / "target.glb"
    target.write_bytes(engine_character())
    y = track(edit._load_glb(edit.retarget_motion(source, target, ground_feet=True, **ON_ENGINE)), "Hips", "translation")[:, 1]
    assert y[1] - y[0] >= 0.95 * 0.30
    assert y[-1] == pytest.approx(y[0])


@pytest.mark.parametrize(("target_joint", "bone"), [("left_upper_arm", "LeftUpperArm"), ("chest", "Chest"), ("LeftUpperArm", "LeftUpperArm")])
def test_canonical_edit_targets_selected_clip_only(tmp_path, target_joint, bone):
    src = make_clip(tmp_path / "two.glb")
    first = duplicate_clip(src)
    params = {"joint": target_joint, "frame": 15, "rotation": [90, 0, 0], "speed": 2}
    out = write_result(tmp_path / "out.glb", edit.edit_motion(src, params, clip_index=1, skeleton_standard=STANDARD))
    assert out.gltf["animations"][0] == first
    np.testing.assert_allclose(track(out, bone, "rotation")[1], [0, 0, 0, 1])
    np.testing.assert_allclose(track(out, bone, "rotation", 1)[1], [2**-0.5, 0, 0, 2**-0.5])
    # A name of another standard (Mixamo's "LeftArm") is not taken for the bone it may mean.
    with pytest.raises(Problem) as bad_bone:
        edit.edit_motion(src, {**params, "joint": "LeftArm"}, clip_index=1, skeleton_standard=STANDARD)
    assert bad_bone.value.code == "BONE_NOT_FOUND"
    for idx in (-1, 2):
        with pytest.raises(ValueError, match="clip_index"):
            edit.edit_motion(src, params, clip_index=idx, skeleton_standard=STANDARD)


@pytest.mark.parametrize(("preserve", "distance"), [(True, 0.12), (True, 1.0), (False, 0.12), (False, 1.0)])
def test_trim_preserves_morph_weights_and_locomotion(tmp_path, preserve, distance):
    src = make_clip(tmp_path / "walk.glb", [[0, 0, 0], [0, .03, distance/2], [0, .06, distance]])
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
        skeleton_standard=STANDARD))
    assert out.gltf["animations"][0] == first
    roots = track(out, "Hips", "translation", 1)
    expected = np.linspace(.1, .9, 25) * distance
    if not preserve:
        u = np.arange(1, 7) / 6
        expected[-6:] += u * u * (3 - 2*u) * (expected[0] - expected[-6:])
    np.testing.assert_allclose(roots[:, 2], expected, atol=1e-6)
    assert roots[-1, 1] == pytest.approx(roots[0, 1])
    weights = track(out, "Hips", "weights", 1).reshape(-1, 2)
    np.testing.assert_allclose(weights[:, 0], np.linspace(.1, .9, 25), atol=1e-6)
    np.testing.assert_allclose(weights.sum(axis=1), 1)


def test_a_trimmed_loop_ends_in_the_pose_it_began_with(tmp_path):
    src = tmp_path / "cast.glb"
    src.write_bytes(engine_clip(times=(0, 1, 2), turns={"RightUpperArm": [(0, 0, 0), (-40, 0, 30), (10, 0, -25)],
                                                        "Hips": [(0, 0, 0), (12, 0, 0), (0, 0, 0)]}))
    out = edit._load_glb(edit.trim_and_loop_motion(src, start_frame=0, end_frame=45, loop_blend_frames=8, skeleton_standard=STANDARD))
    for bone in ("RightUpperArm", "Hips"):
        turns = track(out, bone, "rotation")
        assert len(turns) == 46 and np.ptp(turns, axis=0).max() > 0.1
        assert abs(turns[0] @ turns[-1]) > 0.999


@pytest.mark.parametrize("frames", [0, 1, 10, 12])
@pytest.mark.parametrize("bind", [False, True])
def test_loop_duration_counts_stage_frames_on_sparse_tracks_and_preserves_travel(bind, frames):
    source = engine_clip(times=[0, .4], hips=[[0, 0, 0], [-.7, .11, 1.4]],
                         turns={"LeftUpperArm": [(0, 0, 0), (72, 0, 0)]})
    if bind:
        result = edit.retarget_motion(source, engine_character(), loop_blend_frames=frames,
                                      ground_feet=False, anti_clip=False, **ON_ENGINE)
    else:
        result = edit.trim_and_loop_motion(source, loop_blend_frames=frames, skeleton_standard=STANDARD)
    clip = edit._SampledClip(edit._load_glb(result), 0, 30, skeleton_standard=STANDARD)
    turns = clip.track(clip.rig["left_upper_arm"], "rotation")
    actual = np.degrees(2 * np.arctan2(turns[:, 0], turns[:, 3]))
    expected = np.linspace(0, 72, 13)
    if frames:
        u = np.arange(1, frames + 1) / frames
        expected[-frames:] *= 1 - u * u * (3 - 2*u)
    np.testing.assert_allclose(actual, expected, atol=1e-4)
    path = clip.world()[clip.rig["hips"]][:, :3, 3]
    np.testing.assert_allclose(path[:, [0, 2]], np.linspace([0, 0], [-.7, 1.4], 13), atol=1e-6)
    assert path[-1, 1] - path[0, 1] == pytest.approx(0 if frames else .11, abs=1e-6)
    assert motion_doc.clip_loop(clip.anim, None) is (True if frames else None if bind else False)


def test_a_cut_can_keep_two_samples_without_a_rig_and_does_not_hide_bad_ranges():
    data = engine_clip(times=[0, .4], hips=[[0, 0, 0], [0, .2, .4]])
    kept = edit.trim_and_loop_motion(data, start_frame=11, end_frame=12)
    np.testing.assert_allclose(track(edit._load_glb(kept), "Hips", "translation")[:, 2], [.4 * 11 / 12, .4])
    for start, end in ((5, 5), (1, 13), (12, None), (7, 3)):
        with pytest.raises(Problem):
            edit.trim_and_loop_motion(data, start_frame=start, end_frame=end)
    with pytest.raises(Problem, match="12"):
        edit.trim_and_loop_motion(data, loop_blend_frames=13, skeleton_standard=STANDARD)
    with pytest.raises(Problem, match="12"):
        edit.retarget_motion(data, engine_character(), loop_blend_frames=13, **ON_ENGINE)
    with pytest.raises(Problem):
        edit.trim_and_loop_motion(engine_clip(frames=1))


def test_cut_reads_the_current_memory_limit_and_can_take_a_short_span_from_a_long_source(monkeypatch):
    source = engine_clip(times=[0, 4], hips=[[0, 0, 0], [0, 0, 4]])
    original = edit.const.const
    limit = 1
    monkeypatch.setattr(edit.const, "const", lambda key: limit if key == "size.motion" else original(key))
    with pytest.raises(Problem, match="设置"):
        edit.trim_and_loop_motion(source)
    with pytest.raises(Problem, match="设置"):
        edit.retarget_motion(source, engine_character(), loop_blend_frames=4, **ON_ENGINE)
    kept = edit.trim_and_loop_motion(source, start_frame=75, end_frame=105)
    z = track(edit._load_glb(kept), "Hips", "translation")[:, 2]
    np.testing.assert_allclose(z, np.linspace(2.5, 3.5, 31), atol=1e-6)
    limit = 4
    assert len(track(edit._load_glb(edit.trim_and_loop_motion(source)), "Hips", "translation")) == 121


def test_trim_on_a_moving_parent_uses_world_displacement_and_preserves_discrete_keys():
    doc = edit._load_glb(engine_clip(times=[0, .4, 1], hips=[[0, 0, 0], [0, .4, 0], [0, 1, 0]]))
    parent = len(doc.gltf["nodes"])
    doc.gltf["scenes"][0]["nodes"] = [parent]
    doc.gltf["nodes"].append({"name": "carrier", "children": [0], "scale": [1, 2, 1]})
    anim = doc.gltf["animations"][0]
    anim["channels"].append({"sampler": len(anim["samplers"]), "target": {"node": parent, "path": "rotation"}})
    anim["samplers"].append({"input": anim["samplers"][0]["input"],
                             "output": edit._append_float32_accessor(doc, [edit._euler_xyz_deg_to_quat(f, 0, 0)
                                                                          for f in (0, 45, 90)], "VEC4"),
                             "interpolation": "STEP"})
    data = edit._dump_glb(doc)
    baseline = edit.trim_and_loop_motion(data, start_frame=4, end_frame=30)
    closed = edit.trim_and_loop_motion(data, start_frame=4, end_frame=30, loop_blend_frames=15, skeleton_standard=STANDARD)
    def path(source):
        clip = edit._SampledClip(edit._load_glb(source), 0, 30, skeleton_standard=STANDARD)
        return clip.world()[clip.rig["hips"]][:, :3, 3]
    before, after = path(baseline), path(closed)
    assert before[7, 2] == pytest.approx(0) and before[8, 2] > 1
    np.testing.assert_allclose(after[:, [0, 2]], before[:, [0, 2]], atol=1e-6)
    assert after[-1, 1] == pytest.approx(after[0, 1], abs=1e-6)
    assert sampler(edit._load_glb(closed), "carrier", "rotation")["interpolation"] == "STEP"


def test_analysis_fk_center_of_mass_and_contacts(tmp_path):
    a = edit.analyze_motion_clip(make_clip(tmp_path / "hop.glb", [[0, 0, 0], [0, .3, 0], [0, 0, 0]]), skeleton_standard=STANDARD)
    json.dumps(a, allow_nan=False)
    assert (a["clipCount"], a["clipIndex"], a["clipNames"], a["duration"], a["needsRigMap"]) == (1, 0, ["Probe"], 1, False)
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
    whole = edit.analyze_motion_clip(long, skeleton_standard=STANDARD)
    assert whole["frameCount"] == 15 * 30 + 1 and whole["keyframes"][-1] == 450
    assert len(whole["trajectories"]["hips"]) == 451
    assert {span["effector"] for span in whole["contacts"] if span["endFrame"] == 450} == {"left_foot", "right_foot"}


def test_document_revisions_sparse_keys_and_ballistics(tmp_path, store):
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

    def hips(document):
        out = write_result(tmp_path / "compiled.glb", edit.apply_motion_document(src, document, skeleton_standard=STANDARD))
        return out, track(out, "Hips", "translation")[:, 1]

    # Between two contacts the body falls as gravity has it, in the size of the body: a figure of any size keeps the timing of a
    # person, whose hips are 0.9 m over the feet. Moving the arm about its own axis leaves its weight in place.
    out, y = hips(payload.model_dump())
    t, size = np.arange(31) / 30, (.94 - .05) / .9
    np.testing.assert_allclose(y, .94 + size*4.905*t*(1-t), atol=1e-6)
    arm = track(out, "LeftUpperArm", "rotation")
    np.testing.assert_allclose(arm[15], [1, 0, 0, 0], atol=1e-6)
    assert 0 < arm[7, 0] < arm[14, 0] < 1
    assert sampler(out, "RightUpperArm", "rotation") == sampler(edit._load_glb(src), "RightUpperArm", "rotation")
    assert src.read_bytes() == original
    # Without a contact on both ends nothing says there is a jump.
    np.testing.assert_allclose(hips({"assetId": "flat", "autoPhysics": True, "physicsBlend": 1, "contacts": []})[1], .94, atol=1e-6)


def test_locked_stance_damps_drift_and_penetration(tmp_path):
    src = make_clip(tmp_path / "slide.glb", [[0, 0, 0], [.1, -.04, 0], [.2, -.08, 0]])
    out = write_result(tmp_path / "fixed.glb", edit.apply_motion_document(src, {
        "assetId": "probe", "autoPhysics": True, "physicsBlend": 1,
        "contacts": [{"effector": "left_foot", "startFrame": 0, "endFrame": 30}],
    }, skeleton_standard=STANDARD))
    root = track(out, "Hips", "translation")
    assert 0 < root[-1, 0] < .2
    assert .86 < root[-1, 1] < .94


def test_layer_blend_changes_axes_between_rest_frames(tmp_path, store):
    base = make_clip(tmp_path / "base.glb")
    first = duplicate_clip(base)
    doc = edit._load_glb(base)
    base_rest = edit._euler_xyz_deg_to_quat(0, 0, 90)
    doc.gltf["nodes"][motion_engine.JOINT_ORDER.index("LeftUpperArm")]["rotation"] = base_rest.tolist()
    base.write_bytes(edit._dump_glb(doc))
    overlay = tmp_path / "overlay.glb"
    overlay.write_bytes(engine_clip(times=(0, .5, 1), turns={"LeftUpperArm": [(0, 0, 0), (90, 0, 0), (0, 0, 0)]}))
    base_id, overlay_id = (store.import_path(path, skeleton_standard=STANDARD)["id"] for path in (base, overlay))
    result = motion_library.blend_motion_layers(store, base_id, overlay_id, mask="left_arm", clip_index=1)
    out = edit._load_glb(store.asset_path(result["asset"]["id"]))
    assert out.gltf["animations"][0] == first
    qs = track(out, "LeftUpperArm", "rotation", 1)
    np.testing.assert_allclose(qs[0], base_rest, atol=1e-6)
    expected = edit._quat_mul(edit._euler_xyz_deg_to_quat(90, 0, 0), base_rest)
    assert abs(qs[15] @ expected) == pytest.approx(1)


@pytest.mark.parametrize("category", ["motion_clip", "character_anim"])
def test_document_endpoints_and_job_archive(tmp_path, store, client, category):
    src = make_clip(tmp_path / "src.glb")
    duplicate_clip(src)
    ident = store.import_path(src, category=category, skeleton_standard=STANDARD)["id"]
    route = f"/production/motion/doc/{ident}"
    analysis = client.get(f"/production/motion/analyze/{ident}?clipIndex=1").json()
    assert analysis["clipIndex"] == 1 and analysis["clipNames"] == ["Probe", "Second"]
    assert client.get(f"{route}?clipIndex=2").status_code == 422
    doc = client.get(f"{route}?clipIndex=1").json()
    assert doc["contacts"] == analysis["contacts"] and doc["contacts"]
    doc["overrides"] = [{"bone": "LeftUpperArm", "frame": 15, "rotation": [1, 0, 0, 0], "ease": "linear"}]
    compiled = asset_of(client, client.post(route + "/commit", json=doc))
    assert compiled["category"] == category and compiled["id"] != ident
    out = edit._load_glb(store.asset_path(compiled["id"]))
    np.testing.assert_allclose(track(out, "LeftUpperArm", "rotation", 1)[15], [1, 0, 0, 0])
    # The keys belong to the new version and lie on the clip as it was, which stays without them.
    kept = client.get(f"/production/motion/doc/{compiled['id']}?clipIndex=1").json()
    assert (kept["overrides"][0]["bone"], kept["baseAssetId"]) == ("LeftUpperArm", ident)
    assert client.get(route + "?clipIndex=1").json()["overrides"] == []


def test_edit_trim_retarget_jobs_and_versioned_preview(tmp_path, store, client, monkeypatch):
    src = make_clip(tmp_path / "walk.glb", [[0, 0, z] for z in (0, .1, .2)])
    first = duplicate_clip(src)
    ident = store.import_path(src, skeleton_standard=STANDARD)["id"]
    mannequin = tmp_path / "rig.glb"
    mannequin.write_bytes(engine_character())
    rig_id = store.import_path(mannequin, skeleton_standard=STANDARD)["id"]
    monkeypatch.setattr(production, "find_mannequin_glb", lambda gender: mannequin)
    answer = asyncio.run(create_compact_mcp(store).call_tool("motion", {"action": "edit_joint", "asset_id": ident, "params": {
        "joint": "LeftUpperArm", "frame": 15, "rotation": [90, 0, 0], "clipIndex": 1}}))
    edited = (answer[1] if isinstance(answer, tuple) else json.loads(answer[0].text))["data"]["asset"]
    out = edit._load_glb(store.asset_path(edited["id"]))
    assert out.gltf["animations"][0] == first
    assert track(out, "LeftUpperArm", "rotation", 1)[1, 0] == pytest.approx(2**-.5)
    trimmed = asset_of(client, client.post(f"/production/motion/trim/{ident}", json={
        "endFrame": 24, "loopBlendFrames": 4, "clipIndex": 1, "preserveRootMotion": True}))
    out = edit._load_glb(store.asset_path(trimmed["id"]))
    assert out.gltf["animations"][0] == first
    assert track(out, "Hips", "translation", 1)[-1, 2] == pytest.approx(.16)
    settings = {"alignRestPose": False, "groundFeet": False, "loopBlendFrames": 2}
    result = asset_of(client, client.post(f"/production/motion/retarget/{ident}", json={"modelId": rig_id, **settings}))
    history = client.get(f"/assets/{result['id']}/history").json()["revisions"]
    assert settings.items() <= history[0]["operation"].items()

    # A preview needs a body the caller names, and never shows what an older version of the app has cached.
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
    ]}, skeleton_standard=STANDARD)
    y = track(write_result(tmp_path / "edited.glb", result), "LeftHand", "translation")[:, 1]
    np.testing.assert_allclose(y[[0, 5, 10, 25, 30]], [0, 0, fraction, 1, 0])


def test_spine_overlap_responds_to_physics_blend(tmp_path):
    src = tmp_path / "turn.glb"
    src.write_bytes(engine_clip(times=(0, .5, 1), turns={"Chest": [(0, 0, 0), (0, 90, 0), (0, 0, 0)]}))

    def chest(blend):
        return track(edit._load_glb(edit.apply_motion_document(
            src, {"assetId": "turn", "autoPhysics": True, "physicsBlend": blend}, skeleton_standard=STANDARD)), "Chest", "rotation")

    np.testing.assert_allclose(chest(0), track(edit._load_glb(src), "Chest", "rotation"))
    followed = chest(1)
    assert 0 < followed[15, 1] < 2**-.5 and followed[-1, 1] == pytest.approx(0)


def test_treadmill_walk_cycle_detects_contacts_and_stays_grounded(tmp_path, store):
    aid = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]["id"]
    src = store.asset_path(aid)
    analysis = edit.analyze_motion_clip(src, store=store, asset_id=aid)
    heights = {name: np.array(rows)[:, 1] for name, rows in analysis["trajectories"].items()}
    # The foot that carries the body lies flat on the ground in every frame, and the hips never hop.
    assert np.ptp(np.minimum(heights["left_foot"], heights["right_foot"])) < 0.005
    assert np.abs(np.diff(heights["hips"])).max() < 0.012
    assert {c["effector"] for c in analysis["contacts"]} == {"left_foot", "right_foot"}
    covered = {frame for c in analysis["contacts"] for frame in range(c["startFrame"], c["endFrame"] + 1)}
    assert len(covered) == analysis["frameCount"]

    before = track(edit._load_glb(src), "Hips", "translation")
    after = track(edit._load_glb(edit.apply_motion_document(
        src, {"assetId": aid, "autoPhysics": True, "physicsBlend": 0.65, "contacts": analysis["contacts"]},
        store=store, asset_id=aid)), "Hips", "translation")
    assert after[:, 1].max() - before[:, 1].max() < 0.03
    assert np.ptp(after[:, 2]) - np.ptp(before[:, 2]) < 0.03


def test_a_motion_is_worked_out_over_all_its_frames_at_once(monkeypatch):
    """What a frame costs in Python is paid once and not for each of them, or a motion of a few minutes takes half a minute to open."""
    calls: list[str] = []
    for name in ("_trs_to_mat4", "_quat_slerp"):
        plain = getattr(edit, name)
        monkeypatch.setattr(edit, name, lambda *a, name=name, plain=plain: calls.append(name) or plain(*a))

    def cost(frames):
        clip = edit._SampledClip(edit._load_glb(production.find_demo_walk_glb()), 0, 30.0, skeleton_standard="quaternius_ual")
        tracks = {key: clip.track(*key) for key in clip.channels}
        clip.times = np.arange(frames) / 30
        for key, values in tracks.items():
            clip.set_track(*key, values[np.arange(frames) % (len(values) - 1)])
        data = clip.bake()
        calls.clear()
        edit.retarget_motion(data, production.find_mannequin_glb("female"), source_skeleton_standard="quaternius_ual", target_skeleton_standard="assetstudio_mannequin")
        edit.default_motion_document(data, "long", 0, skeleton_standard="quaternius_ual")
        return len(calls)

    assert cost(300) == cost(30)


@pytest.mark.parametrize("interp", ["LINEAR", "STEP"])
def test_a_rotation_track_goes_the_short_way_and_stands_still_outside_of_its_keys(interp):
    turns = np.random.default_rng(3).normal(size=(5, 4))
    turns = np.vstack([turns, -turns[-1] + 1e-4])  # the last two are nearly the same turn, written the other way round
    turns /= np.linalg.norm(turns, axis=1, keepdims=True)
    keys = np.array([0, .1, .1, .4, 1, 1.5])  # two at one moment: the later one counts
    moments = np.concatenate([np.linspace(-.3, 1.8, 43), keys])

    def one(t):
        after = int(np.searchsorted(keys, t, side="right"))
        if after in (0, len(keys)):
            return turns[max(after - 1, 0)]
        return turns[after - 1] if interp == "STEP" else edit._quat_slerp(turns[after - 1], turns[after], (t - keys[after - 1]) / (keys[after] - keys[after - 1]))

    assert edit._sample_rotation_track(keys, turns, interp, moments) == pytest.approx(np.array([one(t) for t in moments]), abs=1e-12)


def test_a_map_read_from_the_shape_is_only_used_once_the_user_saves_it(tmp_path, store, client):
    motion_id = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]["id"]
    names = {joint: f"CustomJoint_{i:02d}" for i, joint in enumerate(motion_engine.JOINT_ORDER)}
    model_id = store.import_bytes(engine_character(names=names), "own_rig.glb", source="tripo")["id"]
    info = client.get(f"/production/motion/rig-map/{model_id}").json()
    assert info["rigType"] == "unknown" and info["coverage"]["matched"] == 0 and len(info["spatialSlots"]) >= 15
    route = f"/production/motion/preview/{motion_id}?modelId={model_id}"
    assert client.get(route).status_code == 422
    saved = client.post(f"/production/motion/rig-map/{model_id}", json={"boneMap": info["spatialProposal"]})
    assert saved.status_code == 200, saved.text
    assert saved.json()["coverage"]["matched"] >= 15
    preview = client.get(route)
    assert preview.status_code == 200, preview.text
    out = write_result(tmp_path / "preview.glb", preview.content)
    assert len(out.gltf["animations"][0]["channels"]) >= 15
