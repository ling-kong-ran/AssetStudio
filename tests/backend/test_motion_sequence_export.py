"""Clips put one after another, restyled, resampled and written out for an engine, as functions and over HTTP."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from engine_clips import STANDARD, engine_clip
from fastapi.testclient import TestClient
from motion_fixtures import asset_of, stamps, track

from core_daemon import motion_edit, motion_export, motion_library
from core_daemon.api import create_app
from core_daemon.editors import discover_editor
from core_daemon.store import Store, inspect_glb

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
    body = store.import_path(Path(__file__).resolve().parents[2] / "bridges/mannequins/female_mannequin.glb",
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
