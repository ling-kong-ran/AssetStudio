"""Motions from outside (video capture, text to motion services, compressed files), and what a character makes of them:
its own proportions, feet on the ground, two hands on one thing, and bodies that are no person."""
from __future__ import annotations

import base64
import io
import json
import math
import sys
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from _workflow_model3d_helpers import run_context
from engine_clips import STANDARD, engine_character, engine_clip
from motion_designs import design
from motion_fixtures import skeleton, stamps, track
from PIL import Image
import short_film

from core_daemon import (
    ai, blender, designing, glb_codec, motion_ai, motion_doc, motion_edit, motion_engine, motion_library, motion_mocap, motion_quality,
    motion_t2m,
)
from core_daemon.motion_design import design as planning
from core_daemon.store import Problem, Store, inspect_glb
from core_daemon.workflow import gates
from core_daemon.workflow.graphs import motion as motion_graph
from core_daemon.workflow.motion_steps import steps as motion_steps

ON_ENGINE = {"source_skeleton_standard": STANDARD, "target_skeleton_standard": STANDARD}


def saved(folder: Path, name: str, data: bytes) -> Path:
    path = folder / name
    path.write_bytes(data)
    return path


def adapter(folder: Path, script: str) -> str:
    """A program that speaks the adapter protocol, the way a user installs one."""
    folder.mkdir()
    (folder / "run.py").write_text(script, encoding="utf-8")
    (folder / "adapter.json").write_text(json.dumps({"command": [sys.executable, "./run.py"]}), encoding="utf-8")
    return str(folder)


# ------------------------------------------------------------------------------------------------------ video capture
def test_world_capture_keeps_the_way_walked_and_in_place_only_the_height(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_GVHMR_CMD", raising=False)
    monkeypatch.setenv("ASSET_STUDIO_GVHMR_DIR", adapter(tmp_path / "gvhmr", """
import argparse, numpy as np
p = argparse.ArgumentParser()
for name in ("--video", "--output", "--max-seconds", "--max-fps"):
    p.add_argument(name)
args = p.parse_args()
assert float(args.max_seconds) >= 45, "the whole recording is captured"
times = np.arange(30) / 30
transl = np.column_stack([0 * times, 0.94 + 0.18 * np.sin(np.pi * times), 2.2 * times])
np.savez(args.output, times=times, fps=30.0, global_orient=np.zeros((30, 3)), body_pose=np.zeros((30, 21, 3)), transl=transl)
"""))
    video = tmp_path / "sprint.mp4"
    film = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 64))
    for _ in range(45 * 5):
        film.write(np.zeros((64, 64, 3), np.uint8))
    film.release()
    assert motion_ai.get_ai_engine_status()["videoMocap"]["gvhmrAvailable"] is True

    def captured(mode):
        clip = motion_engine.video_motion_glb(video, foot_lock=True, backend="gvhmr", root_motion_mode=mode)
        return motion_quality.video_quality(clip), track(motion_edit._load_glb(clip), "Hips", "translation")

    report, hips = captured("world")
    assert (report["engine"], report["correction"], report["rootMotionMode"]) == ("gvhmr", "world-metric", "world")
    assert report["kinematics"]["rootHorizontalDisplacementMeters"] > 1.8
    report, hips = captured("in_place")
    assert report["correction"] == "in-place" and np.ptp(hips[:, 2]) < 0.02 and np.ptp(hips[:, 1]) > 0.1


def test_a_chosen_capture_backend_that_is_missing_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_GVHMR_DIR", raising=False)
    monkeypatch.delenv("ASSET_STUDIO_GVHMR_CMD", raising=False)
    with pytest.raises(motion_mocap.MocapBackendError) as refused:
        motion_engine.video_motion_glb(saved(tmp_path, "demo.mp4", b"x"), backend="gvhmr")
    assert refused.value.backend == "gvhmr"


def test_a_real_path_is_captured_or_refused_before_the_capture(tmp_path, monkeypatch):
    for name in ("ASSET_STUDIO_GVHMR_DIR", "ASSET_STUDIO_GVHMR_CMD", "ASSET_STUDIO_MOCAP_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    light = motion_mocap.MediaPipePoseBackend.id
    monkeypatch.setattr(motion_mocap.MediaPipePoseBackend, "extract", lambda *a, **k: pytest.fail("captured"))
    monkeypatch.setattr(ai, "film", lambda *a, **k: pytest.fail("paid"))
    video = saved(tmp_path, "run.mp4", b"x")
    store, shown = Store(tmp_path / "store"), {"mannequin": "female"}
    monkeypatch.setattr("core_daemon.blender.executable", lambda store=None: Path("blender"))
    for backend in ("auto", light, "gvhmr"):
        with pytest.raises(motion_mocap.MocapBackendError, match="ASSET_STUDIO_GVHMR_DIR") as refused:
            motion_engine.video_motion_glb(video, backend=backend, root_motion_mode="world")
        assert refused.value.status_code == 503
        for source in ({"videoPath": str(video), **shown}, {"videoPrompt": "a run", **shown}):
            with pytest.raises(Problem, match="ASSET_STUDIO_GVHMR_CMD") as stopped:
                motion_graph.prepare(store, {**source, "mocapBackend": backend, "rootMotionMode": "world"})
            assert stopped.value.status == 503
    # The other modes do not ask for the path, and with GVHMR set up it is what an open choice means.
    for mode in ("auto", "in_place", "relative_hips"):
        assert motion_mocap.resolve_backend("auto", mode).id == light
        assert motion_graph.prepare(store, {"videoPath": str(video), "rootMotionMode": mode, **shown})["rootMotionMode"] == mode
    monkeypatch.setenv("ASSET_STUDIO_GVHMR_CMD", "gvhmr --run")
    assert motion_mocap.resolve_backend("auto", "world").id == "gvhmr" and motion_mocap.resolve_backend("auto").id == light

    # A capture without the path in it is no result either.
    result = motion_mocap.VideoMocapResult(engine="gvhmr", source_fps=30.0, times=[0.0], frames=[None], confidence=[1.0])
    monkeypatch.setattr(motion_mocap.GVHMRBackend, "extract", lambda *a, **k: result)
    with pytest.raises(motion_mocap.MocapBackendError) as empty:
        motion_engine.video_motion_glb(video, root_motion_mode="world")
    assert empty.value.status_code == 502 and "rootMotionMode" in str(empty.value)

    # Set up when the run began and gone when it reaches the step that makes the video.
    started = motion_graph.prepare(store, {"videoPrompt": "a run", "rootMotionMode": "world", **shown})
    monkeypatch.delenv("ASSET_STUDIO_GVHMR_CMD")
    with run_context(store), pytest.raises(Problem, match="ASSET_STUDIO_GVHMR_DIR") as stopped:
        motion_steps.source(started)
    assert stopped.value.status == 503 and stopped.value.code == "MOCAP_BACKEND"


@pytest.mark.parametrize("wrong", [{"rot_format": "euler_xyz"}, {"up_axis": "x"}])
def test_captured_poses_in_an_unknown_form_are_refused(wrong):
    with pytest.raises(motion_mocap.MocapBackendError):
        motion_mocap.smpl_to_canonical_frames([0.0, 0.033], np.zeros((2, 3)), np.zeros((2, 21, 3)), **wrong)


# ------------------------------------------------------------------------------------------------------ text to motion
def test_the_status_names_every_source_of_motions_and_why_one_is_missing(tmp_path, monkeypatch):
    for name in ("ASSET_STUDIO_T2M_PROVIDER", "ASSET_STUDIO_T2M_ENDPOINT", "ASSET_STUDIO_MOCAP_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    status = motion_ai.get_ai_engine_status(Store(tmp_path / "store"))
    assert status["textToMotion"]["active"] == "design" and status["videoMocap"]["active"] == "mediapipe_3d_savgol"
    rows = {row["id"]: row for row in status["textToMotion"]["providers"]}
    assert set(rows) == {"design", "local_neural", "cloud_api"} and all(row["reason"] for row in rows.values())
    assert not rows["design"]["available"] and not rows["cloud_api"]["available"]
    # Without a model there is no motion: nothing is put together from the words.
    with pytest.raises(motion_t2m.T2MProviderError) as refused:
        motion_t2m.generate_text_motion(motion_t2m.T2MRequest(prompt="walk two steps, then wave"))
    assert refused.value.provider == "design" and refused.value.status_code == 503


def test_the_workshops_model_designs_by_default_and_refuses_settings_it_cannot_keep(monkeypatch):
    for name in ("ASSET_STUDIO_T2M_PROVIDER", "ASSET_STUDIO_PLANNER_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(motion_t2m.DesignAdapter, "status", lambda self, store=None: (True, "ready"))
    answers = [{"title": "Stroll", "category": "locomotion", "design": design("walk")}, planning.KEEP]
    monkeypatch.setattr(designing, "ask_once", lambda *a, **k: answers.pop(0))
    with pytest.raises(motion_t2m.T2MProviderError, match="seed") as refused:
        motion_t2m.generate_text_motion(motion_t2m.T2MRequest(prompt="a walk", seed=7))
    assert refused.value.status_code == 422 and len(answers) == 2
    made = motion_t2m.generate_text_motion(motion_t2m.T2MRequest(prompt="a walk"))
    assert (made.provider, made.motion_category, answers) == ("design", "locomotion", [])
    assert made.metadata["operation"]["design"] == design("walk")


def test_what_was_sent_along_reaches_the_model_that_designs_and_is_refused_elsewhere(tmp_path, monkeypatch):
    """A picture and a video: the model sees them for its design and again when it looks at the result. No other provider sees pictures."""
    for name in ("ASSET_STUDIO_T2M_PROVIDER", "ASSET_STUDIO_PLANNER_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(motion_t2m.DesignAdapter, "status", lambda self, store=None: (True, "ready"))
    monkeypatch.setattr("core_daemon.blender.executable", lambda store=None: Path("blender"))
    store, answers, seen = Store(tmp_path / "store"), [{"title": "Stroll", "category": "locomotion", "design": design("walk")}, planning.KEEP], []

    def answer(*args, files, **more):
        seen.append(files)
        return answers.pop(0)

    monkeypatch.setattr(designing, "ask_once", answer)
    monkeypatch.setattr(gates, "task_id", lambda: "source")
    folder = store.root / "agent_attachments"
    short_film.write(folder / "walk.mp4")
    Image.new("RGB", (31, 20), "#304050").save(folder / "pose.png")
    given = {"prompt": "a walk like this", "mannequin": "female",
             "attachments": [{"id": name, "kind": kind, "name": name, "path": str(folder / name)} for name, kind in (("pose.png", "image"), ("walk.mp4", "video"))]}
    for provider in ("local_neural", "cloud_api"):
        with pytest.raises(Problem, match=provider) as refused:
            motion_graph.prepare(store, {**given, "provider": provider})
        assert (refused.value.status, refused.value.code) == (422, "WORKFLOW_BAD_INPUT")
        with pytest.raises(motion_t2m.T2MProviderError, match="design"):
            motion_t2m.generate_text_motion(motion_t2m.T2MRequest(prompt="a walk", pictures=[{"path": str(folder / "pose.png"), "seconds": None}]), provider=provider)
    with pytest.raises(Problem, match="参考图"):
        motion_graph.prepare(store, {"presetId": "walk_cycle", "mannequin": "female", "attachments": given["attachments"]})
    started = motion_graph.prepare(store, given)
    assert motion_graph.prepare(store, started)["pictures"] == started["pictures"]  # the same run once more
    with run_context(store):
        motion_steps.source(started)
    first, second = seen
    assert Image.open(io.BytesIO(first["picture-1.png"])).size == (31, 20) and len(first) > 1
    assert len(second) > len(first) and all(second[name] == data for name, data in first.items())


def test_a_local_model_answers_through_the_adapter_protocol(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_LOCAL_T2M_CMD", raising=False)
    monkeypatch.setenv("ASSET_STUDIO_LOCAL_T2M_DIR", adapter(tmp_path / "t2m", """
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--request")
p.add_argument("--output")
args = p.parse_args()
fps = json.loads(Path(args.request).read_text(encoding="utf-8"))["fps"]
Path(args.output).with_suffix(".json").write_text(json.dumps({
    "name": "neural_spin_kick", "times": [i / fps for i in range(24)], "roots": [[0, 0.94, 0.05 * i] for i in range(24)],
    "quats": {"RightUpperArm": [[0, 0, 0, 1]] * 24}}), encoding="utf-8")
"""))
    made = motion_t2m.generate_text_motion(motion_t2m.T2MRequest(prompt="spinning kick", root_motion_mode="world"), provider="local_neural")
    assert (made.provider, made.name, made.glb_bytes[:4]) == ("local_neural", "neural_spin_kick", b"glTF")
    assert made.metadata["kinematics"]["rootHorizontalDisplacementMeters"] > 1.0


@pytest.mark.parametrize("status", [200, 500, 503, 0])
def test_a_paid_service_is_asked_once_and_never_replaced(monkeypatch, status):
    """Whatever the words of the request name, and whether or not the service answers."""
    monkeypatch.setenv("ASSET_STUDIO_T2M_ENDPOINT", "https://t2m.example.test/v1/generate")
    monkeypatch.setenv("ASSET_STUDIO_T2M_API_KEY", "test-secret")
    clip, calls = engine_clip("combo", frames=16), []

    def post(self, url, json=None, headers=None):
        calls.append((json, headers["Authorization"]))
        if not status:
            raise httpx.ConnectError("no route")
        return httpx.Response(status, json={"name": "combo", "glbBase64": base64.b64encode(clip).decode()})

    monkeypatch.setattr(httpx.Client, "post", post)
    request = motion_t2m.T2MRequest(prompt="use local_neural or design, not cloud_api", seed=42)
    if status == 200:
        made = motion_t2m.generate_text_motion(request, provider="cloud_api")
        assert made.provider == "cloud_api" and made.glb_bytes == clip
    else:
        with pytest.raises(motion_t2m.T2MProviderError) as failed:
            motion_t2m.generate_text_motion(request, provider="cloud_api")
        assert failed.value.provider == "cloud_api" and failed.value.passes == (status != 500)
    (body, key), = calls
    assert body["seed"] == 42 and key == "Bearer test-secret"


# ------------------------------------------------------------------------------------------------------ compressed files
def test_a_compressed_glb_is_unpacked_or_refused(monkeypatch):
    plain = engine_clip(frames=4)
    assert glb_codec.inspect_glb_compression(plain) == {"compressed": False, "extensions": [], "required": []}
    same, report = glb_codec.decompress_glb_bytes(plain)
    assert same is plain and report["decompressed"] is False

    names = ["KHR_draco_mesh_compression", "EXT_meshopt_compression"]
    doc = motion_edit._load_glb(plain)
    doc.gltf.update(extensionsUsed=names, extensionsRequired=names)
    packed = motion_edit._dump_glb(doc)
    found = glb_codec.inspect_glb_compression(packed)
    assert found["compressed"] is True and set(found["extensions"]) == set(names)

    monkeypatch.setenv("ASSET_STUDIO_BLENDER", "/no/such/blender")
    with pytest.raises(glb_codec.GlbCompressionError, match="ASSET_STUDIO_BLENDER") as refused:
        glb_codec.decompress_glb_bytes(packed)
    assert "KHR_draco_mesh_compression" in refused.value.extensions
    monkeypatch.setattr(glb_codec, "decompress_glb_bytes", lambda raw, **k: (plain, {"decompressed": True}))
    assert "extensionsRequired" not in motion_edit._load_glb(packed).gltf
    with pytest.raises(ValueError, match="Unsupported compressed"):
        motion_edit._load_glb(packed, allow_decompress=False)


@pytest.mark.blender
def test_a_draco_file_from_blender_is_read_and_stored_unpacked(tmp_path):
    packed = tmp_path / "cube.glb"
    blender.run_source(f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1.0)
bpy.ops.export_scene.gltf(filepath=r"{packed}", export_format="GLB", export_draco_mesh_compression_enable=True)
""", {}, cwd=tmp_path, what="cube", writes=[packed], timeout=60)
    assert "KHR_draco_mesh_compression" in glb_codec.inspect_glb_compression(packed.read_bytes())["extensions"]
    doc = motion_edit._load_glb(packed)
    assert doc.gltf["meshes"] and "KHR_draco_mesh_compression" not in (doc.gltf.get("extensionsRequired") or [])
    store = Store(tmp_path / "store")
    result = motion_library.import_mocap_file(store, packed, name="cube.glb")
    assert result["ok"] is True and result["decompressed"] is True
    assert glb_codec.inspect_glb_compression(store.read_asset_bytes(result["asset"]["id"]))["compressed"] is False


# ------------------------------------------------------------------------------------------------------ onto a character
def test_a_character_takes_the_motion_and_keeps_its_own_skin_and_clips(tmp_path):
    source = saved(tmp_path, "look.glb", engine_clip("LookUp", times=np.arange(13) / 12, hips=[(0.2 * i / 12, 0, 0) for i in range(13)],
                                                     turns={"Head": [(45 * i / 12, 0, 0) for i in range(13)]}))
    before = motion_edit._load_glb(engine_character())
    before.gltf["animations"] = [{"name": "Own", "channels": [], "samplers": []}]
    target = saved(tmp_path, "performer.glb", motion_edit._dump_glb(before))
    result = saved(tmp_path, "result.glb", motion_edit.retarget_motion(source, target, **ON_ENGINE))
    inspect_glb(result)
    after = motion_edit._load_glb(result)
    assert (after.gltf["skins"], after.gltf["meshes"]) == (before.gltf["skins"], before.gltf["meshes"])
    clip, *others = after.gltf["animations"]
    assert clip["name"] == "LookUp" and others == before.gltf["animations"]
    assert {channel["target"]["node"] for channel in clip["channels"]} <= set(after.gltf["skins"][0]["joints"])
    np.testing.assert_allclose(stamps(after, "Head", "rotation"), np.linspace(0, 1, 13), atol=1e-6)
    head, hips = track(after, "Head", "rotation"), track(after, "Hips", "translation")
    assert np.degrees(2 * np.arccos(abs(head[0] @ head[-1]))) == pytest.approx(45, abs=0.01)
    assert np.linalg.norm(hips[-1] - hips[0]) > 0.05


def test_arms_that_hang_at_rest_are_lifted_to_the_pose_of_the_clip(tmp_path):
    source, target = saved(tmp_path, "t.glb", engine_clip()), saved(tmp_path, "a.glb", engine_character(a_pose=True))

    def upper_arm(align):
        return track(motion_edit._load_glb(motion_edit.retarget_motion(source, target, align_rest_pose=align, **ON_ENGINE)),
                     "LeftUpperArm", "rotation")[0]

    assert np.degrees(2 * np.arccos(abs(upper_arm(True) @ upper_arm(False)))) == pytest.approx(39, abs=2)


def test_feet_stay_above_the_ground_when_cleaned_and_on_a_taller_body(tmp_path):
    swing = [25 * math.sin(2 * math.pi * i / 20) for i in range(20)]
    sunk = engine_clip(frames=20, hips=[(0, -0.1, 0.03 * i) for i in range(20)], turns={
        "LeftUpperLeg": [(a, 0, 0) for a in swing], "RightUpperLeg": [(-a, 0, 0) for a in swing],
        **{side + "LowerLeg": [(-abs(a) / 2, 0, 0) for a in swing] for side in ("Left", "Right")}})
    _, report = motion_edit.clean_motion_clip(sunk, foot_contact_ik=True, root_motion_mode="world", skeleton_standard=STANDARD)
    assert report["after"]["maxGroundPenetrationMeters"] <= 0.015 < 0.05 < report["before"]["maxGroundPenetrationMeters"]

    # A clip that never moves the hips still gets them lifted.
    doc = motion_edit._load_glb(sunk)
    animation = doc.gltf["animations"][0]
    animation["channels"] = [c for c in animation["channels"] if c["target"]["path"] != "translation"]
    made = motion_edit.retarget_motion(saved(tmp_path, "still.glb", motion_edit._dump_glb(doc)),
                                       saved(tmp_path, "tall.glb", engine_character(1.25, a_pose=True)), ground_feet=True, **ON_ENGINE)
    assert len(track(motion_edit._load_glb(made), "Hips", "translation"))
    assert motion_quality.evaluate_glb_kinematics(made, skeleton_standard=STANDARD)["maxGroundPenetrationMeters"] < 0.03


def test_the_second_hand_goes_to_the_grip_only_when_a_constraint_says_so(tmp_path):
    # The name of the clip says two hands; that alone moves nothing.
    source = saved(tmp_path, "two_handed_greatsword.glb", engine_clip("two_handed_greatsword", frames=16, turns={
        "RightUpperArm": [(0, -75, -25)] * 16, "RightLowerArm": [(0, -35, 0)] * 16, "LeftUpperArm": [(0, 0, 20)] * 16}))
    target = saved(tmp_path, "fighter.glb", engine_character())
    grip = [0.05, -0.05, 0.0]

    def gap(data):
        clip = motion_edit._SampledClip(motion_edit._load_glb(data), 0, 30.0, skeleton_standard=STANDARD)
        right, left = (clip.world()[clip.rig[f"{side}_hand"]] for side in ("right", "left"))
        return np.linalg.norm(right[:, :3, 3] + right[:, :3, :3] @ grip - left[:, :3, 3], axis=1).mean()

    free = gap(motion_edit.retarget_motion(source, target, align_rest_pose=False, ground_feet=False, anti_clip=False, **ON_ENGINE))
    assert free > 0.35
    held = [{"id": "staff", "primaryBone": "right_hand", "localOffset": [0, 0, 0], "localRotationDeg": [0, 0, 0],
             "secondaryHand": {"bone": "left_hand", "gripOffset": grip, "weight": 1.0},
             "collisionCapsules": [{"start": [0, -0.45, 0], "end": [0, 0.45, 0], "radius": 0.04}]}]
    assert gap(motion_edit.retarget_motion(source, target, align_rest_pose=False, ground_feet=False, anti_clip=True,
                                           socket_constraints=held, **ON_ENGINE)) < free * 0.45
    assert gap(motion_edit.apply_motion_document(source, {"assetId": "a1", "socketConstraints": held},
                                                 skeleton_standard=STANDARD)) < free * 0.45


# ------------------------------------------------------------------------------------------------------ no person
def test_a_four_legged_body_moves_by_its_map_and_never_by_its_names(tmp_path):
    joints = [("hips", None, (0, 0.7, 0)), ("spine", 0, (0, 0.05, 0.35)), ("neck", 1, (0, 0.15, 0.25)), ("head", 2, (0, 0.1, 0.2)),
              ("tail_1", 0, (0, 0.02, -0.25)), ("tail_2", 4, (0, 0, -0.22)), ("tail_3", 5, (0, 0, -0.2))]
    for side, x in (("left", 0.16), ("right", -0.16)):
        for end, trunk in (("front", 1), ("hind", 0)):
            top = len(joints)
            joints += [(f"{side}_{end}_upper_leg", trunk, (x, -0.1, 0)), (f"{side}_{end}_lower_leg", top, (0, -0.3, 0)),
                       (f"{side}_{end}_paw", top + 1, (0, -0.28, 0))]

    def turn(name, frame):
        phase = 2 * math.pi * frame / 12
        return (0, 22 * math.sin(phase), 0) if "Tail" in name else (25 * math.cos(phase), 0, 0) if "Upper" in name else None

    def named(style):
        return {slot: style(slot) for slot, _, _ in joints}

    wolf, panther = named(lambda slot: "Wolf" + slot.title()), named(lambda slot: slot.title().replace("_", ""))
    source = saved(tmp_path, "wolf.glb", skeleton([(wolf[slot], parent, at) for slot, parent, at in joints], frames=12, turns=turn,
                                                  places=lambda name, i: (0, 0.7, 0.5 * i / 30) if name == wolf["hips"] else None))
    target = saved(tmp_path, "panther.glb", skeleton([(panther[slot], parent, np.multiply(at, 1.2)) for slot, parent, at in joints]))
    assert motion_edit.inspect_target_rig(target)["rigType"] == "unknown"
    loose = {"ground_feet": False, "anti_clip": False}
    with pytest.raises(Problem) as refused:
        motion_edit.retarget_motion(source, target, **loose)
    assert refused.value.code == "RIG_MAP_REQUIRED"

    maps = [{"version": 2, "rigType": "quadruped", "rootBone": names["hips"], "slotMap": names} for names in (wolf, panther)]
    made = motion_edit._load_glb(motion_edit.retarget_motion(source, target, source_rig_profile=maps[0], bone_map=maps[1], **loose))
    assert np.ptp(track(made, panther["hips"], "translation")[:, 2]) > 0.1
    for slot in ("tail_1", "tail_3", "left_front_upper_leg", "right_hind_upper_leg"):
        assert np.ptp(track(made, panther[slot], "rotation"), axis=0).max() > 0.1, slot


def test_a_crane_moves_by_pairs_of_bones_the_user_saved(tmp_path):
    source = saved(tmp_path, "arm.glb", skeleton(
        [("ArmBase", None, (0, 0, 0)), ("ArmBoom", 0, (0, 1, 0)), ("ArmJib", 1, (0, 1, 0))], frames=10,
        turns=lambda name, i: (0, 0, 4 * i) if name == "ArmBoom" else None,
        places=lambda name, i: (0.2 * i / 30, 0, 0) if name == "ArmBase" else None))
    target = saved(tmp_path, "crane.glb", skeleton([("Turret", None, (0, 0, 0)), ("Gantry", 0, (0, 1.5, 0)), ("Hook", 1, (0, 1.2, 0))]))
    store = Store(tmp_path / "store")
    motion_doc.save_bone_map(store, "crane", {
        "version": 2, "rigType": "custom", "rootBone": "Turret", "slotMap": {}, "chains": [["Turret", "Gantry", "Hook"]],
        "directPairs": {"ArmBase": "Turret", "ArmBoom": "Gantry", "ArmJib": "Hook"}})
    profile = motion_doc.load_rig_profile(store, "crane")
    made = motion_edit._load_glb(motion_edit.retarget_motion(source, target, bone_map=profile, ground_feet=False))
    assert np.ptp(track(made, "Turret", "translation")[:, 0]) > 0.05 and len(track(made, "Hook", "rotation"))
    first, last = track(made, "Gantry", "rotation")[[0, -1]]
    assert np.degrees(2 * np.arccos(abs(first @ last))) == pytest.approx(36, abs=0.1)
