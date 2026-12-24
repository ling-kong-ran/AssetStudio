"""Clips of 52 bones on another body: how fingers close and open around its own palm, arms that stay out of the trunk,
and a roll that stays above the ground."""
from __future__ import annotations

import numpy as np
import pytest

from core_daemon import motion_edit as me, motion_library, production
from core_daemon.store import Store, inspect_glb

UAL = "quaternius_ual"
FINGERS = ("index", "middle", "ring", "little")


@pytest.fixture
def clip(tmp_path):
    """Writes a clip that ships with the app to a file."""
    def write(preset: str):
        path = tmp_path / f"{preset}.glb"
        path.write_bytes(motion_library.load_preset_glb_bytes(preset))
        return path
    return write


@pytest.fixture
def body(tmp_path, clip):
    """The same skeleton at rest with hanging arms and turned forearms, so that its rest pose is far from the clip's."""
    doc = me._load_glb(clip("casual_idle_breath"))
    del doc.gltf["animations"]
    for bone, degrees in (("LeftUpperArm", (0, 0, -42)), ("RightUpperArm", (0, 0, 42)), ("LeftLowerArm", (25, 0, -10)), ("RightLowerArm", (25, 0, 10))):
        number, turned = turned_from_rest(doc, bone, me._euler_xyz_deg_to_quat(*degrees))
        doc.gltf["nodes"][number]["rotation"] = turned.tolist()
    path = tmp_path / "body.glb"
    path.write_bytes(me._dump_glb(doc))
    inspect_glb(path)
    return path


def turned_from_rest(doc, bone: str, world_turn: np.ndarray) -> tuple[int, np.ndarray]:
    """The number of a bone, and its rotation once it is turned in the space of the world."""
    nodes = doc.gltf["nodes"]
    parents, _, local, world, _ = me._build_hierarchy(nodes)
    number = next(i for i, node in enumerate(nodes) if node["name"] == bone)
    above = world[parents[number]]
    turned = me._quat_mul(me._quat_mul(me._quat_mul(me._quat_conj(above), world_turn), above), local[number])
    return number, me._quat_normalize(turned)


def retarget(source, target, **how) -> bytes:
    return me.retarget_motion(source, target, source_skeleton_standard=UAL, target_skeleton_standard=UAL, **how)


def fingers(data, standard: str = UAL, frame: int = 15) -> dict[tuple[str, str], tuple[float, float, float]]:
    """(side, finger) -> metres from the fingertip to the middle of the palm, from the tip to the palm below the finger,
    and of its last joint from the knuckles towards the inside of the hand."""
    sampled = me._SampledClip(me._load_glb(data), 0, 30.0, skeleton_standard=standard)
    world = sampled.world()
    tips = {parent: sampled.local_t[child] for child, parent in sampled.parents.items()}
    out = {}
    for side, turn in (("left", 1), ("right", -1)):
        def at(slot):
            return world[sampled.rig[f"{side}_{slot}"]][frame]

        wrist, knuckle = at("hand")[:3, 3], at("middle_1")[:3, 3]
        inside = turn * np.cross(at("little_1")[:3, 3] - at("index_1")[:3, 3], knuckle - wrist)
        for finger in FINGERS:
            last = at(f"{finger}_3")
            tip = (last @ [*tips.get(sampled.rig[f"{side}_{finger}_3"], (0, 0, 0)), 1])[:3]
            out[side, finger] = (np.linalg.norm(tip - (wrist + knuckle) / 2), np.linalg.norm(tip - (wrist + at(f"{finger}_1")[:3, 3]) / 2),
                                 (last[:3, 3] - knuckle) @ inside / np.linalg.norm(inside))
    return out


def test_a_hand_pose_closes_opens_or_points_and_comes_only_when_asked_for(clip, body):
    punch = clip("punch_jab")
    fist, opened, point, untouched = (fingers(retarget(punch, body, left_hand_pose=left, right_hand_pose=right)) for left, right in (
        ("fist", "fist"), ("open_wave", "open_wave"), ("relaxed", "point"), ("source", "source")))
    for (side, finger), (palm, own_palm, inside) in fist.items():
        # Curled towards the palm, never backwards.
        assert (own_palm if finger == "little" else palm) < 0.06 and inside > 0.015, (side, finger)
        assert opened[side, finger][0] > palm + 0.05, (side, finger)
    assert point["right", "index"][0] > 0.10 and max(point["right", "middle"][0], point["right", "ring"][0]) < 0.06
    # The name of the clip says fist; without a word about the hands they stay as recorded.
    assert fingers(retarget(punch, body)) == untouched != opened


@pytest.mark.parametrize("pose", [pose for pose in me.HAND_POSE_PRESETS if pose != "source"])
def test_every_hand_pose_can_be_put_on_a_clip(tmp_path, clip, pose):
    path = tmp_path / "posed.glb"
    path.write_bytes(me.apply_hand_pose_to_glb(clip("walk_cycle"), left_pose=pose, right_pose=pose, skeleton_standard=UAL))
    inspect_glb(path)
    doc = me._load_glb(path)
    animation, = doc.gltf["animations"]
    for channel in animation["channels"]:
        values = me._read_accessor(doc, animation["samplers"][channel["sampler"]]["output"])
        assert np.isfinite(values).all()
        if channel["target"]["path"] == "rotation":
            np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1, atol=1e-3)
    assert fingers(path) != fingers(clip("walk_cycle"))


def test_an_arm_that_would_go_through_the_chest_is_kept_out(tmp_path, clip, body):
    doc = me._load_glb(me.trim_and_loop_motion(clip("casual_idle_breath"), start_frame=0, end_frame=14, skeleton_standard=UAL))
    # For nine frames the left arm goes down through the chest.
    arm, through = turned_from_rest(doc, "LeftUpperArm", me._quat_from_to(np.array([1.0, 0, 0]), np.array([-0.5, -0.7, 0.5])))
    animation, = doc.gltf["animations"]
    channel = next(c for c in animation["channels"] if c["target"] == {"node": arm, "path": "rotation"})
    keys = animation["samplers"][channel["sampler"]]
    turns = me._read_accessor(doc, keys["output"])
    turns[3:12] = through
    keys["output"] = me._append_float32_accessor(doc, turns, "VEC4")
    source = tmp_path / "through.glb"
    source.write_bytes(me._dump_glb(doc))

    def nearest(data):
        """The forearm in the space of the trunk, an ellipsoid between hips and shoulders: 1 lies on its surface."""
        sampled = me._SampledClip(me._load_glb(data), 0, 30.0, skeleton_standard=UAL)
        at, rest = me._positions(sampled, sampled.world()), {slot: sampled.rest_world[node][:3, 3] for slot, node in sampled.rig.items()}
        half = np.linalg.norm(rest["left_upper_arm"] - rest["right_upper_arm"]) / 2
        radii = np.array([0.72 * half, 0.52 * np.linalg.norm(rest["upper_chest"] - rest["hips"]) + 0.04, 0.62 * half])
        found = []
        for frame in range(len(sampled.times)):
            up = at["upper_chest"][frame] - at["hips"][frame]
            up = up / np.linalg.norm(up)
            across = at["left_upper_arm"][frame] - at["right_upper_arm"][frame]
            across = across - (across @ up) * up
            across = across / np.linalg.norm(across)
            middle = (at["hips"][frame] + at["upper_chest"][frame]) / 2
            for share in (0, 0.5, 1):
                point = (1 - share) * at["left_lower_arm"][frame] + share * at["left_hand"][frame] - middle
                found.append(np.linalg.norm(np.array([point @ across, point @ up, point @ np.cross(across, up)]) / radii))
        return min(found)

    assert nearest(retarget(source, body, anti_clip=False)) < 0.90
    assert nearest(retarget(source, body, anti_clip=True)) >= 0.98


def test_the_apps_own_body_closes_its_hands_and_rolls_above_the_ground(tmp_path):
    store, standard = Store(tmp_path / "store"), "assetstudio_mannequin"
    body = store.import_path(production.find_mannequin_glb("female"), source="local", skeleton_standard=standard)["id"]

    def made(preset, **hands):
        return store.asset_path(motion_library.generate_preset_motion(store, preset, target_model_id=body, **hands)["asset"]["id"])

    punch = made("punch_jab", left_hand_pose="fist", right_hand_pose="fist")
    inspect_glb(punch)
    animation, *_ = me._load_glb(punch).gltf["animations"]
    assert len({c["target"]["node"] for c in animation["channels"] if c["target"]["path"] == "rotation"}) >= 52
    opened = me.apply_hand_pose_to_glb(punch, left_pose="open_wave", right_pose="open_wave", skeleton_standard=standard)
    closed, spread = fingers(punch, standard), fingers(opened, standard)
    assert all(closed[finger][0] < spread[finger][0] - 0.015 for finger in closed)

    roll = me._SampledClip(me._load_glb(made("dodge_roll_forward")), 0, 30.0, skeleton_standard=standard)
    places = me._positions(roll, roll.world())
    ground = min(roll.rest_world[roll.rig[f"{side}_{part}"]][1, 3] for side in ("left", "right") for part in ("foot", "toes"))
    assert places["head"][:, 1].min() >= ground + 0.080 and places["hips"][:, 1].min() >= ground + 0.070
