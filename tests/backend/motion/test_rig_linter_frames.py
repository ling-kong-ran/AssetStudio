"""What the health check calls wrong with a motion, and the frames it names."""

import numpy as np
import pytest
from engine_clips import STANDARD, engine_clip
from motion_fixtures import skeleton

from core_daemon import blender, motion_doc, motion_edit, motion_library, motion_quality, rig_linter
from core_daemon.presets import store as preset_store
from core_daemon.store import Store

FRAMES = range(40)


def found(clip: bytes, **rig) -> dict[str, list[int]]:
    """Kind of fault -> its frames."""
    measured = motion_quality.evaluate_glb_kinematics(clip, **(rig or {"skeleton_standard": STANDARD}))
    return {issue["code"]: issue["frames"] for issue in rig_linter.motion_issues(measured)}


# In the two sword clips the feet do slide, and the jump starts below the ground. The walks and runs stay on the spot.
REAL_FAULTS = {"sword_slash": ["FOOT_SKATING"], "sword_3hit_combo": ["FOOT_SKATING"], "jump_start": ["GROUND_PENETRATION"]}


@pytest.mark.parametrize("slug", sorted(entry["slug"] for entry in preset_store.bundled("motion").values()))
def test_recorded_clips_have_no_fault_but_their_real_ones(slug):
    standard = preset_store.bundled("motion")[f"motion.{slug}"]["meta"]["skeletonStandard"]
    clip = motion_library.load_preset_glb_bytes(slug)
    assert list(found(clip, skeleton_standard=standard)) == REAL_FAULTS.get(slug, [])


def scaled(clip: bytes, size: float) -> bytes:
    """The same motion of a body so many times as big."""
    doc = motion_edit._load_glb(clip)
    for node in doc.gltf["nodes"]:
        node["translation"] = [value * size for value in node.get("translation", (0, 0, 0))]
    for animation in doc.gltf["animations"]:
        for channel in animation["channels"]:
            if channel["target"]["path"] == "translation":
                sampler = animation["samplers"][channel["sampler"]]
                moved = motion_edit._read_accessor(doc, sampler["output"]) * size
                sampler["output"] = motion_edit._append_float32_accessor(doc, moved.astype(np.float32), "VEC3")
    return motion_edit._dump_glb(doc)


@pytest.mark.parametrize("size", [0.05, 20])
@pytest.mark.parametrize("slug", ["walk_cycle", "sword_slash", "jump_start", "casual_idle_breath"])
def test_a_mouse_and_a_giant_are_judged_like_a_person(slug, size):
    """The feet of a small body slide as visibly over a few millimetres, and those of a giant do not over a few centimetres."""
    standard = preset_store.bundled("motion")[f"motion.{slug}"]["meta"]["skeletonStandard"]
    clip = motion_library.load_preset_glb_bytes(slug)
    assert found(scaled(clip, size), skeleton_standard=standard) == found(clip, skeleton_standard=standard)


def feet(clip: bytes, standard: str) -> dict[str, np.ndarray]:
    sampled = motion_edit._SampledClip(motion_edit._load_glb(clip), 0, 30.0, skeleton_standard=standard)
    world = sampled.world()
    return {name: world[sampled.rig[name]][:, :3, 3] for name in ("left_foot", "right_foot")}


@pytest.mark.parametrize("slug,travels", [("walk_cycle", 1.2), ("run_cycle", 5), ("crouch_sneak_walk", 1.4), ("sword_slash", 0.6),
                                          ("casual_idle_breath", 0), ("climb_up", 0)])
def test_a_clip_that_gets_its_travel_from_its_steps_does_not_slide(slug, travels):
    standard = preset_store.bundled("motion")[f"motion.{slug}"]["meta"]["skeletonStandard"]
    moved = motion_edit.stylize_motion(motion_library.load_preset_glb_bytes(slug), root_motion_mode="root_motion", skeleton_standard=standard)
    measured = motion_quality.evaluate_glb_kinematics(moved, skeleton_standard=standard)
    assert measured["maxFootSkatingMps"] == 0
    far = measured["rootHorizontalDisplacementMeters"]
    assert far > travels if travels else far < 0.05


@pytest.mark.parametrize("slug", ["walk_cycle", "run_cycle", "sword_3hit_combo"])
def test_cleaning_never_makes_the_feet_worse(slug):
    """A walk on the spot keeps its stride, and what cleaning cannot repair it leaves as it was."""
    standard = preset_store.bundled("motion")[f"motion.{slug}"]["meta"]["skeletonStandard"]
    clip = motion_library.load_preset_glb_bytes(slug)
    cleaned, report = motion_edit.clean_motion_clip(clip, skeleton_standard=standard)
    assert report["after"]["totalFootSlipMeters"] <= report["before"]["totalFootSlipMeters"] + 0.05
    before, after = feet(clip, standard), feet(cleaned, standard)
    assert max(np.linalg.norm(before[k] - after[k], axis=1).max() for k in before) < 0.1


def test_cleaning_takes_out_a_frame_that_jumps_away_and_keeps_a_fast_swing():
    swing = np.interp(range(40), [0, 18, 22, 39], [0, 0, 120, 120])  # 900 degrees a second
    glitch = np.where(np.arange(40) == 10, 60, 0)
    clip = engine_clip(frames=40, turns={"RightUpperArm": [(a, 0, 0) for a in swing], "LeftUpperArm": [(a, 0, 0) for a in glitch]})

    def reach(data: bytes, slot: str) -> np.ndarray:
        sampled = motion_edit._SampledClip(motion_edit._load_glb(data), 0, 30.0, skeleton_standard=STANDARD)
        return sampled.world()[sampled.rig[slot]][:, :3, 3]

    cleaned, report = motion_edit.clean_motion_clip(clip, smooth_window=1, skeleton_standard=STANDARD)
    assert report["spikesFixed"] == 1
    assert np.allclose(reach(cleaned, "right_hand"), reach(clip, "right_hand"), atol=1e-3)
    left = reach(cleaned, "left_hand")
    assert np.allclose(left, left[0], atol=1e-3)


def test_a_jump_forward_is_no_fault():
    """Crouch, half a second in the air, 60 cm further on, and a landing that gives in."""
    bend = np.interp(range(46), [0, 10, 15, 30, 36, 45], [0, 40, 0, 0, 40, 0])
    air = np.clip((np.arange(46) - 15) / 15, 0, 1)
    hips = [(0, 4 * 0.31 * a * (1 - a) - 0.85 * (1 - np.cos(np.radians(b))), 0.6 * a) for a, b in zip(air, bend)]
    legs = {side + part: [(share * b, 0, 0) for b in bend] for side in ("Left", "Right")
            for part, share in (("UpperLeg", -1), ("LowerLeg", 2), ("Foot", -1))}
    assert found(engine_clip(frames=46, hips=hips, turns=legs)) == {}


@pytest.mark.parametrize("motion,faults", [
    pytest.param({"hips": [(np.clip(i - 10, 0, 15) * 0.5 / 30, 0, 0) for i in FRAMES]},
                 {"FOOT_SKATING": list(range(11, 26))}, id="standing-feet-slide-for-half-a-second"),
    pytest.param({"hips": [(np.clip(i - 10, 0, 5) * 1.3 / 30, 0, 0) for i in FRAMES]}, {}, id="too-short-to-see"),
    pytest.param({"hips": [(0, -0.1 if 10 <= i <= 15 else 0, 0) for i in FRAMES]},
                 {"GROUND_PENETRATION": list(range(10, 16))}, id="feet-sink"),
    pytest.param({"turns": {"RightUpperArm": [(170 if i == 10 else 0, 0, 0) for i in FRAMES]}},
                 {"ANGULAR_VELOCITY_SPIKE": [10, 11]}, id="one-frame-flips-over"),
    pytest.param({"turns": {"RightUpperArm": [(110 if i >= 10 else 0, 0, 0) for i in FRAMES]}},
                 {"ANGULAR_VELOCITY_SPIKE": [10]}, id="a-pose-pops-to-the-next"),
    pytest.param({"turns": {"RightUpperArm": [(np.interp(i, [9, 10, 11, 12], [0, 40, 150, 190]), 0, 0) for i in FRAMES]}},
                 {}, id="a-swing-as-fast-that-speeds-up-and-slows-down"),
])
def test_a_fault_is_named_with_its_frames(motion, faults):
    assert found(engine_clip(frames=len(FRAMES), **motion)) == faults


def test_only_an_error_fails_the_check(tmp_path):
    clip = tmp_path / "clip.glb"

    def checked(data, issues):
        clip.write_bytes(data)
        report = rig_linter._augment_with_kinematics({"pass": True, "issues": issues}, clip, skeleton_standard=STANDARD)
        return report["pass"], [issue["code"] for issue in report["issues"]]

    remark = {"severity": "warning", "code": "UNSKINNED_MESHES"}
    assert checked(engine_clip(), [remark]) == (True, ["UNSKINNED_MESHES"])
    assert checked(engine_clip(hips=[(0, -0.1, 0)] * 30), [remark]) == (False, ["UNSKINNED_MESHES", "GROUND_PENETRATION"])


def test_a_four_legged_body_is_checked_on_its_paws():
    paws = [(f"{side}{end}Paw", 0, (x, -0.5, z)) for side, x in (("Left", 0.2), ("Right", -0.2))
            for end, z in (("Front", 0.4), ("Hind", -0.4))]
    slots = {f"{side}_{end}_paw": f"{side.title()}{end.title()}Paw" for side in ("left", "right") for end in ("front", "hind")}
    rig = {"rig_profile": {"version": 2, "rigType": "quadruped", "rootBone": "Pelvis", "slotMap": {"hips": "Pelvis", **slots}}}

    def body(speed):
        return skeleton([("Pelvis", None, (0, 0.55, 0)), *paws], frames=30,
                        places=lambda name, i: (0, 0.55, speed * i / 30) if name == "Pelvis" else None)

    assert found(body(0), **rig) == {}
    assert found(body(1), **rig) == {"FOOT_SKATING": list(range(1, 30))}


# A chest box and a small prop on the hand. The prop is inside the chest on one frame only.
_BUILD = r"""
import bpy, json, sys
cfg = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
contact = cfg["contact"]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start, scene.frame_end = 0, 90
bpy.ops.object.armature_add(enter_editmode=True)
arm = bpy.context.object
chest = arm.data.edit_bones[0]
chest.name, chest.head, chest.tail = "Chest", (0, 0, 1), (0, 0, 1.4)
hand = arm.data.edit_bones.new("Hand")
hand.head, hand.tail, hand.parent = (0, 0, 1), (0, 0, 1.2), chest
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 1))
body = bpy.context.object
body.scale = (0.2, 0.2, 1)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
body.parent = arm
body.vertex_groups.new(name="Chest").add(list(range(8)), 1, "REPLACE")
body.modifiers.new("Skin", "ARMATURE").object = arm
bpy.ops.mesh.primitive_cube_add(size=0.12)
prop = bpy.context.object
prop.name, prop.parent, prop.parent_type, prop.parent_bone = "Prop", arm, "BONE", "Hand"
prop.location = (0, -0.2, 0)
pose = arm.pose.bones["Hand"]
for f in (0, contact - 1, contact, contact + 1, 90):
    pose.location.x = 0 if f == contact else 1
    pose.keyframe_insert(data_path="location", frame=f)
bpy.ops.export_scene.gltf(filepath=cfg["out"], export_format="GLB", export_animations=True,
                          export_force_sampling=True, export_optimize_animation_size=False)
"""


@pytest.mark.blender
def test_a_prop_inside_the_chest_for_one_frame_is_found(tmp_path):
    contact = 31  # an odd frame: every frame is looked at, not a sample of them
    glb = tmp_path / "action.glb"
    blender.run_source(_BUILD, {"contact": contact, "out": str(glb)}, cwd=tmp_path, what="build", timeout=180)
    store = Store(tmp_path / "store")
    asset = store.import_path(glb, source="local", name="action.glb")
    motion_doc.save_bone_map(
        store,
        asset["id"],
        {"version": 2, "rigType": "custom", "slotMap": {"chest": "Chest", "right_hand": "Hand"}},
    )
    report = rig_linter.diagnose_asset(store, asset["id"])
    assert report["attachedWeapons"] == ["Prop"]
    assert report["frameRange"] == [0, 90] and report["checkedFrames"] == 91
    assert report["weaponClipFrames"] == [contact]
    assert [(i["code"], i["frames"]) for i in report["issues"] if i["severity"] == "error"] == [("WEAPON_TORSO_CLIP", [contact])]
    assert report["pass"] is False
