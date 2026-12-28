"""Clips put one after another, restyled, resampled and written out for an engine, as functions and over HTTP."""
from __future__ import annotations

import copy

import numpy as np
import pytest
from engine_clips import STANDARD, engine_clip
from fastapi.testclient import TestClient
from motion_fixtures import asset_of, job_of, stamps, track
from places import ROOT

from core_daemon import motion_edit, motion_export, motion_library
from core_daemon.api import create_app
from core_daemon.editors import discover_editor
from core_daemon.store import Problem, Store, inspect_glb

TOKEN = "motion-export-token-0123456789abcdef"
UAL = {"skeleton_standard": "quaternius_ual"}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "store")


@pytest.fixture
def client(store):
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as api:
        yield api


@pytest.fixture
def walk(store):
    """41 frames that ship with the app."""
    return motion_library.generate_preset_motion(store, "walk_cycle")["asset"]["id"]


@pytest.fixture
def punch(store):
    """27 frames on the same skeleton."""
    return motion_library.generate_preset_motion(store, "punch_jab")["asset"]["id"]


def test_two_clips_become_one_that_loops_and_keeps_every_bone(tmp_path, store, walk, punch):
    made = motion_edit.sequence_motions(
        [(store.asset_path(walk), 0, 1.0, 6), (store.asset_path(punch), 0, 1.0, 6)], loop_blend_frames=4, name="Walk_Then_Punch",
        rig_specs=[{"store": store, "asset_id": ident} for ident in (walk, punch)])
    assert isinstance(made, motion_edit.SequencedMotionBytes) and (made.mode, made.fingers_dropped) == ("lossless", False)
    path = tmp_path / "sequence.glb"
    path.write_bytes(made)
    inspect_glb(path)
    analysis = motion_edit.analyze_motion_clip(path, **UAL)
    assert analysis["clipNames"] == ["Walk_Then_Punch"] and analysis["frameCount"] == 41 + 27 - 6
    arm = track(motion_edit._load_glb(path), "RightUpperArm", "rotation")
    assert abs(arm[0] @ arm[-1]) > 0.995


@pytest.mark.parametrize(("overlap", "speed"), [(0, 1), (1, 1), (9, 1), (20, 1), (31, 1), (5, 2), (22, 0.5)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_a_join_blends_speed_without_counting_the_shared_distance_twice(overlap, speed, sign):
    a = engine_clip("x", times=[0, 1], hips=[[0, 0, 5], [sign, 0, 4]])
    b = engine_clip("renamed", times=[0, 1], hips=[[0, 0, -2], [sign, 0, -3]])
    made = motion_edit.sequence_motions([(a, 0, 1, 0), (b, 0, speed, overlap)], rig_specs=[{"skeleton_standard": STANDARD}] * 2)
    values = track(motion_edit._load_glb(made), "Hips", "translation")
    assert len(values) == 31 + round(30 / speed) + 1 - overlap
    velocities = np.diff(values, axis=0) * 30
    np.testing.assert_allclose(velocities[:, 0], -sign * velocities[:, 2], atol=3e-5)
    assert np.min(-velocities[:, 2]) >= min(1, speed) - 3e-5 and np.max(-velocities[:, 2]) <= max(1, speed) + 3e-5
    assert np.ptp(values[:, 1]) < 1e-6
    if speed != 1:
        assert np.all((1 - speed) * np.diff(velocities[:, 2]) >= -3e-5)


def test_speed_and_sparse_finger_tracks_do_not_change_skeleton(store, walk):
    rich = motion_edit._load_glb(store.asset_path(walk))
    # A track absent in the first clip and animated in the second.
    sparse = copy.deepcopy(rich)
    finger = next(i for i, node in enumerate(sparse.gltf["nodes"]) if node["name"] == "index_01_l")
    sparse.gltf["animations"][0]["channels"] = [channel for channel in sparse.gltf["animations"][0]["channels"]
                                                 if channel["target"]["node"] != finger]
    for sources, missing in [([sparse, rich], 0), ([rich, sparse], -1)]:
        made = motion_edit.sequence_motions([(motion_edit._dump_glb(source), 0, 2, 5) for source in sources], rig_specs=[UAL] * 2)
        assert made.mode == "lossless" and not made.fingers_dropped
        doc = motion_edit._load_glb(made)
        assert len(doc.gltf["animations"][0]["channels"]) == len(rich.gltf["animations"][0]["channels"])
        turns = track(doc, "index_01_l", "rotation")
        assert len(turns) == 21 + 21 - 5
        rest = motion_edit._node_local_trs(sparse.gltf["nodes"][finger])[1]
        assert abs(turns[missing] @ rest) == pytest.approx(1, abs=1e-6)
        present = -1 if missing == 0 else 0
        assert abs(turns[present] @ track(rich, "index_01_l", "rotation")[present]) == pytest.approx(1, abs=1e-6)


def test_a_rig_parent_rotates_the_path_but_not_the_height_axis():
    doc = motion_edit._load_glb(engine_clip(times=[0, 1], hips=[[0, 0, 0], [0, 1, 0]]))
    parent = {"name": "R", "children": [0], "rotation": [2**-0.5, 0, 0, 2**-0.5], "scale": [1, 2, 1]}
    doc.gltf["scenes"][0]["nodes"] = [len(doc.gltf["nodes"])]
    doc.gltf["nodes"].append(parent)
    data = motion_edit._dump_glb(doc)
    made = motion_edit.sequence_motions([(data, 0, 1, 12)] * 2, loop_blend_frames=19, rig_specs=[{"skeleton_standard": STANDARD}] * 2)
    places = motion_edit.analyze_motion_clip(made, skeleton_standard=STANDARD)["trajectories"]["hips"]
    np.testing.assert_allclose(np.diff(places, axis=0)[:, 2] * 30, 2, atol=2e-5)
    assert np.ptp(np.array(places)[:, 1]) < 1e-6


def test_only_the_selected_motion_is_present_and_unanimated_morphs_use_the_mesh_rest_weights():
    doc = motion_edit._load_glb(engine_clip(times=[0, 1]))
    anim = copy.deepcopy(doc.gltf["animations"][0])
    doc.gltf["animations"].append(anim)
    points = motion_edit._append_float32_accessor(doc, np.eye(3), "VEC3")
    delta = motion_edit._append_float32_accessor(doc, np.zeros((3, 3)), "VEC3")
    doc.gltf["meshes"] = [{"weights": [0.25, 0.75], "primitives": [
        {"attributes": {"POSITION": points}, "targets": [{"POSITION": delta}, {"POSITION": delta}]}]}]
    doc.gltf["nodes"][0]["mesh"] = 0
    anim["channels"].append({"sampler": len(anim["samplers"]), "target": {"node": 0, "path": "weights"}})
    anim["samplers"].append({"input": anim["samplers"][0]["input"],
                             "output": motion_edit._append_float32_accessor(doc, [0, 1, 1, 0], "SCALAR")})
    data = motion_edit._dump_glb(doc)
    for indices in [(1, 0), (0, 1)]:
        made = motion_edit.sequence_motions([(data, i, 2, 4) for i in indices], name="new", rig_specs=[{"skeleton_standard": STANDARD}] * 2)
        result = motion_edit._load_glb(made)
        assert [a["name"] for a in result.gltf["animations"]] == ["new"]
        morphs = track(result, "Hips", "weights").reshape(-1, 2)
        np.testing.assert_allclose(morphs.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(morphs[0], [0, 1] if indices[0] else [0.25, 0.75])
        np.testing.assert_allclose(morphs[-1], [1, 0] if indices[1] else [0.25, 0.75])


def test_directory_reads_all_clips_without_solving_the_rig_or_changing_bad_indices(store, client, monkeypatch):
    doc = motion_edit._load_glb(engine_clip("renamed", times=[0, 1]))
    anim = doc.gltf["animations"][0]
    other = copy.deepcopy(anim)
    for sampler in other["samplers"]:
        sampler["input"] = motion_edit._append_float32_accessor(doc, [0, 2], "SCALAR")
    doc.gltf["animations"] = [anim, {"name": "broken", "channels": []}, other]
    source = store.import_bytes(motion_edit._dump_glb(doc), "a.glb", source="local", skeleton_standard=STANDARD)
    route = "/production/motion/clips/" + source["id"]
    with monkeypatch.context() as patch:
        patch.setattr(motion_edit, "_SampledClip", lambda *args, **kwargs: pytest.fail("unnecessary sampling"))
        result = client.get(route)
    assert result.status_code == 200
    data = result.json()
    assert data["fps"] == 30 and len(data["clips"]) == 3
    a, b, c = data["clips"]
    assert a == {"name": "renamed", "duration": 1}
    assert b["name"] == "broken" and b["error"] and "duration" not in b
    assert c == {"name": "renamed", "duration": 2}
    made = asset_of(client, client.post("/production/motion/sequence", json={"clips": [
        {"assetId": source["id"], "clipIndex": 2, "speed": 0.5},
        {"assetId": source["id"], "clipIndex": 0, "speed": 2, "blendFrames": 12}]}))
    assert len(track(motion_edit._load_glb(store.asset_path(made["id"])), "Hips", "rotation")) == 121 + 16 - 12


def test_a_long_overlap_is_honoured_but_impossible_overlaps_and_allocations_are_reported(store, client, walk, punch):
    clips = [{"assetId": walk, "speed": 0.2, "blendFrames": 0}, {"assetId": punch, "speed": 0.2, "blendFrames": 97}]
    route = "/production/motion/sequence"
    made = asset_of(client, client.post(route, json={"clips": clips, "loopBlendFrames": 100}))
    assert made["mode"] == "lossless" and not made["fingersDropped"] and made["warnings"] == []
    assert len(track(motion_edit._load_glb(store.asset_path(made["id"])), "Hips", "rotation")) == 201 + 131 - 97
    clips[1]["blendFrames"] = 132
    job = job_of(client, client.post(route, json={"clips": clips}))
    assert job["status"] == "failed" and "131" in job["error"] and "132" in job["error"]
    clips[1]["speed"] = 0.000001
    job = job_of(client, client.post(route, json={"clips": clips}))
    assert job["status"] == "failed" and "设置" in job["error"]
    for bad in (0, -1, True, None):
        clips[1]["speed"] = bad
        assert client.post(route, json={"clips": clips}).status_code == 422
    assert {row["id"] for row in store.list_assets()} == {walk, punch, made["id"]}


def test_a_conversion_to_the_proxy_is_visible_over_http(store, client, walk):
    other = store.import_bytes(engine_clip(), "varied.glb", source="local", skeleton_standard=STANDARD)
    clips = [{"assetId": walk, "speed": 1.25}, {"assetId": other["id"], "speed": 1.5}]
    made = asset_of(client, client.post("/production/motion/sequence", json={"clips": clips}))
    assert made["mode"] == "proxy" and made["fingersDropped"] and "17" in made["warnings"][0]


def test_a_clip_is_restyled_and_resampled(tmp_path, store, walk):
    source = store.asset_path(walk)

    def styled(path=source, **style):
        out = tmp_path / ("_".join(style) + ".glb")
        out.write_bytes(motion_edit.stylize_motion(path, **UAL, **style))
        inspect_glb(out)
        return out

    def read(path, bone, channel):
        return track(motion_edit._load_glb(path), bone, channel)

    def seconds(path):
        return stamps(motion_edit._load_glb(path), "Hips", "translation")

    assert seconds(styled(speed=2.0))[-1] == pytest.approx(seconds(source)[-1] / 2, rel=0.05)

    def swing(path):
        thigh = read(path, "LeftUpperLeg", "rotation")
        return np.abs(thigh @ thigh[0]).min()  # the smaller, the further it swings

    small = swing(styled(amplitude=0.5))
    assert small > swing(source) > swing(styled(amplitude=1.5))

    def hand_span(path):
        hands = motion_edit.analyze_motion_clip(path, **UAL)["trajectories"]
        return np.mean(np.array(hands["left_hand"])[:, 0] - np.array(hands["right_hand"])[:, 0])

    assert hand_span(styled(arm_space=0.8)) > hand_span(source) + 0.08
    assert read(styled(posture=0.45), "Hips", "translation")[:, 1].mean() < read(source, "Hips", "translation")[:, 1].mean() - 0.02
    # A walk on the spot gets the way its feet cover, and loses it again.
    walking = styled(root_motion_mode="root_motion")
    way = read(walking, "Hips", "translation")[:, 2]
    assert way[-1] - way[0] > 0.2
    assert np.ptp(read(styled(walking, root_motion_mode="in_place"), "Hips", "translation")[:, 2]) < 1e-5

    faster = tmp_path / "60fps.glb"
    faster.write_bytes(motion_edit.resample_motion_fps(source, target_fps=60.0))
    assert np.allclose(np.diff(seconds(faster)), 1 / 60, atol=1e-4) and seconds(faster)[-1] == pytest.approx(seconds(source)[-1])


@pytest.mark.parametrize("pitch", [89.78, 90, 90.03, -89.98, -90, -90.2])
def test_bvh_round_trip_keeps_both_other_axes_near_vertical_pitch(pitch):
    def rotation(z, x, y):
        axes = np.eye(3)
        spin = np.deg2rad([x, y, z]) / 2
        turns = [np.r_[axis * np.sin(a), np.cos(a)] for axis, a in zip(axes, spin)]
        return motion_edit._quat_mul(turns[2], motion_edit._quat_mul(turns[0], turns[1]))

    source = rotation(126, pitch, -67)
    again = rotation(*motion_export._quat_to_euler_zxy_deg(source))
    np.testing.assert_allclose(motion_edit._quat_to_mat3(again), motion_edit._quat_to_mat3(source), atol=1e-9)


@pytest.mark.parametrize("body", ["female", "model"])
def test_preview_rebuilds_cached_body_with_current_grounding(store, client, walk, body):
    if body == "model":
        model = store.import_path(ROOT / "bridges" / "mannequins" / "male_mannequin.glb",
                                  skeleton_standard="assetstudio_mannequin")["id"]
        query = {"modelId": model}
    else:
        query = {"mannequin": body}
    url = f"/production/motion/preview/{walk}"
    preview = client.get(url, params=query)
    assert preview.status_code == 200 and preview.content.startswith(b"glTF")
    cache = store.root / "production" / "mannequin_cache"
    current, = cache.glob("*.glb")
    previous = current.with_name("v7_" + current.name.split("_", 1)[1])
    current.unlink()
    previous.write_bytes(b"old cache" * 200)
    assert client.get(url, params=query).content == preview.content
    assert current.read_bytes() == preview.content


def test_a_bvh_has_the_bones_of_the_engine_its_frame_rate_and_the_way_walked(tmp_path, store, walk):
    text = motion_export.export_motion_bvh(store.asset_path(walk), skeleton_standard="ue5", fps=60.0, root_motion_mode="root_motion",
                                           store=store, asset_id=walk).decode("utf-8")
    assert text.startswith("HIERARCHY\n")
    for part in ("ROOT pelvis", "JOINT upperarm_l", "JOINT thigh_r", "Frame Time: 0.016667",
                 "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"):
        assert part in text
    lines = text.splitlines()
    frames, _, *rows = lines[lines.index("MOTION") + 1:]
    rows = [row for row in rows if row.strip()]
    assert int(frames.removeprefix("Frames:")) == len(rows) == 81
    assert float(rows[-1].split()[2]) - float(rows[0].split()[2]) > 0.2

    clip = tmp_path / "clip.glb"
    clip.write_bytes(engine_clip())
    with pytest.raises(ValueError, match="skeleton_standard"):
        motion_export.export_motion_bvh(clip, skeleton_standard="bogus", source_skeleton_standard=STANDARD)


def test_exports_are_downloaded_and_nothing_else_is(tmp_path, client, walk, punch):
    def export(**given):
        made = client.post("/production/motion/export", json=given)
        assert made.status_code == 200, made.text
        return made.json(), client.get(made.json()["downloadUrl"]).content

    bvh, content = export(motionIds=[walk], format="bvh", skeletonStandard="ue5", fps=60, rootMotionMode="root_motion")
    assert bvh["format"] == "bvh" and b"ROOT pelvis" in content
    pack, content = export(motionIds=[walk, punch], format="glb", skeletonStandard="unity", fps=30, rootMotionMode="in_place", name="Pack")
    packed = tmp_path / "pack.glb"
    packed.write_bytes(content)
    inspect_glb(packed)
    assert pack["clipCount"] == len(motion_edit._load_glb(packed).gltf["animations"]) == 2

    folder = "/production/motion/export-file"
    assert client.get(f"{folder}/..bad../secret.bvh").status_code == 400
    assert client.get(f"{folder}/{bvh['token']}/..%2F..%2Fcatalog.sqlite3").status_code in (400, 404)
    assert client.get(f"{folder}/{bvh['token']}/evil.exe").status_code == 400


def test_restyling_and_joining_over_http_add_a_clip_to_the_library(store, client, walk, punch):
    styled = asset_of(client, client.post(f"/production/motion/stylize/{walk}", json={
        "speed": 1.2, "amplitude": 1.15, "armSpace": 0.25, "posture": 0.1, "rootMotionMode": "root_motion"}))
    joined = asset_of(client, client.post("/production/motion/sequence", json={
        "name": "Walk_Punch", "loopBlendFrames": 4,
        "clips": [{"assetId": ident, "clipIndex": 0, "speed": 1.0, "blendFrames": 8} for ident in (walk, punch)]}))
    analysis = motion_edit.analyze_motion_clip(store.asset_path(joined["id"]), store=store, asset_id=joined["id"])
    assert analysis["frameCount"] == 41 + 27 - 8
    assert {row["id"] for row in store.list_assets()} == {walk, punch, styled["id"], joined["id"]}


def test_a_replaced_clip_leaves_the_library_and_its_name_does_not_grow(store, client, punch):
    def replaced(old, route, given):
        new = asset_of(client, client.post(f"/production/motion/{route}", json={**given, "replaceSource": True}))
        assert [row["id"] for row in store.list_assets()] == [new["id"]] and new["id"] != old["id"]
        return new

    clip = store.asset(punch)
    for frame in (10, 12):
        doc = client.get(f"/production/motion/doc/{clip['id']}").json()
        doc["overrides"] = [{"bone": "LeftUpperArm", "frame": frame, "rotation": [0, 0, 0.25, 0.9682], "ease": "smooth"}]
        clip = replaced(clip, f"doc/{clip['id']}/commit", doc)
        assert clip["name"].count("_edited") <= 1
    replaced(clip, f"trim/{clip['id']}", {"startFrame": 0, "endFrame": 20, "loopBlendFrames": 4})


def test_an_fbx_holds_the_motion_alone_or_the_character_with_it(store, client, walk):
    if not discover_editor("blender", probe_version=False).get("available"):
        pytest.skip("Blender is not installed")
    body = store.import_path(ROOT / "bridges/mannequins/female_mannequin.glb",
                             source="local", skeleton_standard="assetstudio_mannequin")["id"]
    sizes = []
    for more in ({"onlyAnimation": True, "rootMotionMode": "root_motion"}, {"onlyAnimation": False, "modelId": body, "rootMotionMode": "in_place"}):
        made = client.post("/production/motion/export", json={"motionIds": [walk], "format": "fbx", "skeletonStandard": "ue5", "fps": 30, **more})
        assert made.status_code == 200, made.text
        # Every plan may use what it exports commercially.
        assert (made.json()["format"], made.json()["licence"], made.json()["licenceUntil"]) == ("fbx", "commercial", "perpetual")
        content = client.get(made.json()["downloadUrl"]).content
        assert content.startswith(b"Kaydara FBX Binary")
        sizes.append(len(content))
    assert sizes[1] > sizes[0] > 512
