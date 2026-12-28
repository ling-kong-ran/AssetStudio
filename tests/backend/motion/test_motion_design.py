"""The motion design engine: what a design may say, what the body then does, what the measurements find, and the request
to the model that designs. The model's answers are fixed."""

from __future__ import annotations

import copy
import re

import numpy as np
import pytest
from motion_designs import BEATS, bent, design, from_clip

from core_daemon import input_checks
from core_daemon.motion_design import clips, curves, limbs, look, make, measure, rig, schema
from core_daemon.motion_design import design as planning
from core_daemon.motion_design.rig import FPS, STANDARD, Y, about, angle, between_degrees, read_clip, rot, write_clip
from core_daemon.motion_design.solve import _Clock, _foot, _mirrored, _palm, _sampled, _space, _started_from, solve
from core_daemon.scene_design import schema as scene_schema
from core_daemon.sound_design import schema as sound_schema
from core_daemon.store import Problem, Store
from core_daemon.ui_design import schema as ui_schema

DESIGNS = ("slash", "walk", "jump")
CLIPS = {slug: clips.opened(None, {"presetId": slug}) for slug in ("walk_cycle", "run_cycle", "casual_idle_breath")}


def solved(name_or_design):
    given = design(name_or_design) if isinstance(name_or_design, str) else name_or_design
    return given, solve(given, clips.open_all(None, given, {}))


def grips(motion):
    """Where the middle of each closed hand is."""
    out = {}
    for side, s in (("Left", 1), ("Right", -1)):
        wrist, turn = motion.places((f"{side}Hand",))[f"{side}Hand"], motion.turn(f"{side}Hand")
        ahead, up = rot(turn, [s, 0, 0]), rot(turn, [0, 0, 1])
        out[side] = wrist + ahead * limbs.PALM[0] - np.cross(up, ahead) * (s * limbs.PALM[1])
    return out


# ------------------------------------------------------------------------------------------------------- the solver
@pytest.mark.parametrize("name", DESIGNS)
def test_feet_stand_still_where_the_design_puts_them(name):
    given, result = solved(name)
    motion = result.motion
    toes = motion.places(("LeftToeBase", "RightToeBase"))
    for side in ("left", "right"):
        for item in given[f"{side}Foot"]:
            if item["type"] != "stand" or item["to"] > given["seconds"]:
                continue
            # A foot that lands on its heel rolls onto the ball first.
            frames = slice(round((item["from"] + (0.2 if "roll" in item else 0)) * FPS) + 1, round(item["to"] * FPS))
            stood = toes[f"{side.capitalize()}ToeBase"][frames][:, [0, 2]]
            assert np.abs(stood - stood[0]).max() < 0.01, (name, side, item)


@pytest.mark.parametrize("arrival", [False, True])
@pytest.mark.parametrize("moving", [False, True])
def test_a_moving_hip_does_not_snap_a_knee_past_both_poses_next_to_a_support(arrival, moving):
    # With the same vertical displacement of ankle and hip, stopping only the ankle
    # at the support used to add 6.9 mm of extension between two equal leg lengths.
    rise = .12
    heights = [-.2, -.2 + (rise if moving else 0)]
    if arrival:
        heights.reverse()
    hips = [{"t": t, "move": [0, y, 0], "turn": [0, 0, 0], "ease": "linear"} for t, y in enumerate(heights)]
    given = {"seconds": 1, "loop": False, "beats": BEATS, "hips": hips}
    for side, sign in limbs.SIDES.items():
        air = {"type": "air", "t": .2 if arrival else .8, "at": [.1 * sign, rise * .6, 0]}
        stand = {"type": "stand", "from": .8 if arrival else 0, "to": 1 if arrival else .2, "at": [.1 * sign, 0, 0]}
        given[side + "Foot"] = [air, stand] if arrival else [stand, air]
    assert not schema.problems(given)
    pose = solve(given).motion.places()
    for side, sign in limbs.SIDES.items():
        names = limbs.names_of(side)
        frames = slice(24, 5, -1) if arrival else slice(6, 25)
        foot = pose[names["Foot"]][frames]
        reach = np.linalg.norm(foot - pose[names["UpperLeg"]][frames], axis=1)
        np.testing.assert_allclose(foot[:, 0], .1 * sign, atol=1e-8)
        np.testing.assert_allclose(foot[:, 2], 0, atol=1e-8)
        np.testing.assert_allclose(foot[[0, -1], 1] - limbs.ANKLE, [0, rise * .6], atol=1e-8)
        assert reach.max() <= max(reach[0], reach[-1]) + 1e-8 and (np.diff(foot[:, 1]) >= -1e-8).all()
        if not moving:
            np.testing.assert_allclose(foot[:, 1] - limbs.ANKLE, rise * .6 * curves.rise(np.linspace(0, 1, len(foot))), atol=1e-8)


@pytest.mark.parametrize("angle", [0, -40, 40])
@pytest.mark.parametrize("arrival", [False, True])
def test_swing_across_a_loop_seam_matches_the_same_swing_inside_two_rounds(angle, arrival):
    clock = _Clock(1, True, np.zeros(3), np.array([0., 0., .025]), angle)
    t = clock.times
    heights = np.interp(t, [0, .2, .5, .8, 1], [.04, .08, 0, 0, .04])
    root = np.column_stack([.1 + 0 * t, .72 + (heights[::-1] if arrival else heights), t * 0])
    # Keep the horizontal motion continuous as the character turns.
    root += t[:, None] * (clock.ground(root[-1], 1) - root[-1])
    air = {"type": "air", "t": .8 if arrival else .2, "at": [.1, .08, 0]}
    stand = {"type": "stand", "from": .2 if arrival else .5, "to": .5 if arrival else .8, "at": [.1, 0, 0]}
    keys = [stand, air] if arrival else [air, stand]
    one = _foot("left", keys, clock, root, 0 * t, 0)[0]
    np.testing.assert_allclose(one[-1], clock.ground(one[0], 1), atol=1e-8)

    def twice(rows):
        return np.concatenate([rows, clock.ground(rows[1:], 1)])

    next_keys = [{**{k: v + 1 if k in ("t", "from", "to") else v for k, v in key.items()},
                  "at": clock.ground(np.array(key["at"]), 1), "yaw": angle} for key in keys]
    both = _Clock(2, True, clock.begin, clock.ground(clock.end, 1), 2 * angle)
    two = _foot("left", keys + next_keys, both, twice(root), 0 * both.times, 0)[0]
    np.testing.assert_allclose(twice(one), two, atol=1e-8)


def test_a_hand_reaches_its_place_and_two_hands_keep_their_distance():
    given, result = solved("slash")
    held = grips(result.motion)
    near = np.maximum(result.short["leftHand"], result.short["rightHand"]) < 0.005  # where both arms are long enough
    apart = np.linalg.norm(held["Left"] - held["Right"], axis=1)[near]
    assert near.sum() > 20 and np.ptp(apart) < 0.02 and 0.08 < apart.mean() < 0.13
    first = given["rightHand"][0]["at"]
    assert np.linalg.norm(held["Right"][0] - first) < 0.03


@pytest.mark.parametrize("name", DESIGNS)
def test_a_loop_closes_and_nothing_jumps(name):
    given, result = solved(name)
    motion = result.motion
    ends = max(angle(turns[0], turns[-1]) for turns in motion.turns.values())
    assert ends < 5, ends  # these three all end as they began
    assert max(angle(turns[1:], turns[:-1]).max() for turns in motion.turns.values()) < 70


def test_a_jump_flies_as_gravity_has_it():
    given, result = solved("jump")
    (jump,) = given["jumps"]
    frames = np.arange(round(jump["from"] * FPS) + 1, round(jump["to"] * FPS))
    centre = measure.weight(result.motion, result.motion.places())[frames, 1]
    fall = np.diff(centre, 2) * FPS ** 2
    assert -14 < fall.mean() < -6


@pytest.mark.parametrize("source", [None, "run_cycle", "casual_idle_breath"])
def test_flights_take_the_recorded_height_into_account_and_do_not_pull_the_hips_down(source):
    given = {"seconds": 4, "loop": False, "beats": BEATS}
    if source:
        given.update(clips=[{"clip": source, "from": 0, "to": 4, "at": 0}])
    base = solve(given, CLIPS).motion
    flown = {**given, "jumps": [{"from": 2, "to": 2.5}, {"from": 3.1, "to": 3.5}]}
    assert not schema.problems(flown, clips.catalogue())
    result = solve(flown, CLIPS)
    motion = result.motion
    air = np.zeros(motion.frames, bool)
    for jump in flown["jumps"]:
        a, b = (round(jump[key] * FPS) for key in ("from", "to"))
        air[a + 1:b] = True
        acceleration = np.diff(motion.hips[a:b + 1, 1], 2) * FPS ** 2
        assert np.allclose(acceleration, -9.81, atol=1e-6)
    assert np.allclose(motion.hips[~air], base.hips[~air])
    # During free flight the legs still do what the underlying clip says relative to the hips.
    for name in ("LeftFoot", "RightFoot"):
        def relative(m):
            return (m.places((name,))[name] - m.hips)[air, 1]
        assert np.allclose(relative(motion), relative(base), atol=1e-3)
    assert not measure.findings(flown, result)


def test_flight_preserves_the_chosen_ground_heights_including_between_keys():
    def key(t, y):
        return {"t": t, "move": [0, y, 0], "turn": [0, 0, 0]}

    given = {"seconds": 4, "loop": False, "beats": BEATS, "jumps": [{"from": 2, "to": 2.5}],
             "hips": [key(0, -0.15), key(2, -0.12), key(2.25, -0.65), key(2.5, 0.06), key(4, -0.02)]}
    motion = solve(given).motion
    offset = motion.hips[:, 1] - limbs.standing().hips[0, 1]
    assert np.allclose(offset[[0, 60, 75, 120]], [-0.15, -0.12, 0.06, -0.02])
    assert np.all(np.diff(offset[:61]) >= -1e-8) and np.all(np.diff(offset[75:]) <= 1e-8)
    assert np.allclose(np.diff(offset[60:76], 2) * FPS ** 2, -9.81)
    # A height given inside a flight changes neither the trajectory nor the take-off and landing heights.
    given["hips"].pop(2)
    assert np.allclose(solve(given).motion.hips, motion.hips)


@pytest.mark.parametrize("side, x", [("left", 0.1), ("right", -0.1)])
def test_repeated_air_targets_are_held_instead_of_inserting_an_extra_step(side, x):
    place = [x, 0.23, 0.12]
    given = still(**{f"{side}Foot": [{"type": "air", "t": t, "at": place} for t in (0, 1)]})
    motion = solve(given).motion
    assert np.allclose(motion.places()[limbs.names_of(side)["Foot"]], place + limbs.ANKLE * Y, atol=1e-5)


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_the_knee_pole_stays_with_the_foot_even_when_the_body_turns_the_other_way(side, sign):
    def pivot(knee):
        given = still(
            path=[{"t": 0, "at": [0, 0], "face": 0}, {"t": 1, "at": [0, 0], "face": sign * 360}],
            hips=[{"t": 0, "move": [0, -0.18, 0], "turn": [0, 0, 0]}],
            **{f"{side}Foot": [{"type": "stand", "from": 0, "to": 1, "at": [0.1 * sign, 0, 0], "knee": knee}]})
        return solve(given).motion

    names = limbs.names_of(side)
    a, b = pivot(0), pivot(24)
    for m in (a, b):
        thigh = m.turn(names["UpperLeg"])
        assert angle(thigh[1:], thigh[:-1]).max() < 5
        assert np.ptp(m.places()[names["ToeBase"]], axis=0).max() < 1e-5
    assert np.allclose(between_degrees(limbs.knee_way(a, side), limbs.knee_way(b, side)), 24, atol=1e-3)


def test_mirroring_preserves_sparse_finger_toe_and_spine_tracks():
    hips = np.array([[1, 2, 3], [4, 5, 6]], float)
    turn = about(rig.unit([2, -1, 3]), [0, 58])
    source = rig.Motion({"index_04_leaf_l": turn, "ball_leaf_r": -turn, "Spine2": turn}, hips)
    opposite = _mirrored(source)
    assert set(opposite.turns) == {"index_04_leaf_r", "ball_leaf_l", "Spine2"}
    np.testing.assert_allclose(opposite.hips, hips * [-1, 1, 1])
    for key in opposite.turns:
        np.testing.assert_allclose(rot(opposite.turn(key), Y), rot(turn, Y) * [-1, 1, 1])
    original = _mirrored(opposite)
    for key in source.turns:
        np.testing.assert_allclose(original.turn(key), source.turn(key))
    assert measure._seam(rig.Motion({"index_02_l": turn}, hips)) == pytest.approx(58)


@pytest.mark.parametrize("side, sign", [("left", 1), ("right", -1)])
@pytest.mark.parametrize("start, stop, loop", [(80, 240, False), (-130, -230, False), (360, 0, True), (-360, 360, True)])
def test_turning_a_held_grip_past_half_a_turn_keeps_the_forearm_continuous(side, sign, start, stop, loop):
    times = np.linspace(0, 1.6, 9)
    angles = np.radians(np.linspace(start, stop, len(times)))
    place = [.24 * sign, 1.35, .39]
    keys = [{"t": float(t), "in": "world", "at": place, "curl": [.4, .8, .85, .89, .9],
             "thumb": [float(sign * np.sin(a)), float(np.cos(a)), 0], "fingers": [0, 0, 1]} for t, a in zip(times, angles)]
    given = {"seconds": 1.6, "loop": loop, "beats": BEATS, side + "Hand": keys[:-1] if loop else keys}
    assert not schema.problems(given)
    result = solve(given)
    assert np.max(np.linalg.norm(result.hands[side][0] - place, axis=1)) < .001
    assert result.off[side].max() < .01
    for motion in (result.motion, read_clip(write_clip(result.motion, "wrist"))):
        def peak(part):
            q = motion.turn(side.capitalize() + part)
            return angle(q[1:], q[:-1]).max()

        assert peak("LowerArm") < 2 * peak("Hand")
        if loop:
            assert measure._seam(motion) < .01


@pytest.mark.parametrize("ease", ["linear", "smooth", "stop", "hit"])
def test_a_half_turn_of_the_palm_keeps_the_grip_and_easing_on_both_sides(ease):
    given = {"seconds": 1, "loop": False, "beats": BEATS}
    for side, sign in limbs.SIDES.items():
        # Their lengths and the component of the fingers along the thumb do not define the pose.
        given[side + "Hand"] = [
            {"t": t, "in": "world", "at": [.26 * sign, 1.31, .49], "ease": ease,
             "thumb": [0, y, 0], "fingers": [0, .4, 2]} for t, y in [(0, 1), (1, -3)]]
    assert schema.problems(given) == []
    result = solve(given)
    u = np.arange(FPS + 1) / FPS
    expected = 180 * (u if ease == "linear" else u ** 2 if ease == "hit" else curves.rise(u))
    for side in limbs.SIDES:
        at, axes = result.hands[side]
        assert np.linalg.norm(at - given[side + "Hand"][0]["at"], axis=1).max() < 1e-5
        np.testing.assert_allclose(between_degrees(Y, axes[:, 1]), expected, atol=1e-5)
        np.testing.assert_allclose(axes[:, 2], np.tile(rig.Z, (len(u), 1)), atol=1e-6)
        q = result.motion.turn(side.capitalize() + "Hand")
        np.testing.assert_allclose(angle(q[:-1], q[1:]), np.diff(expected), atol=1e-5)
    np.testing.assert_allclose(result.hands["left"][1] * [-1, 1, 1], result.hands["right"][1], atol=1e-6)


@pytest.mark.parametrize("start, stop", [(165, 195), (-540, 540), (540, -540)])
def test_crossing_two_axes_in_moving_spaces_keeps_a_single_rotation_branch(start, stop):
    clock = _Clock(4, False, np.zeros(3), np.zeros(3), 0)
    yaw = np.linspace(start, stop, len(clock.times))
    path = _space(np.zeros((len(yaw), 3)), about(Y, yaw))
    keys = [{"t": t, "in": name, "thumb": Y, "fingers": rig.Z, "ease": "linear"}
            for t, name in [(0, "world"), (clock.seconds, "path")]]
    fixed, ways = _palm(keys, clock, {"path": path}, "left")
    assert fixed.all()
    forward = ways["fingers"]
    np.testing.assert_allclose(forward[0], rig.Z, atol=1e-7)
    np.testing.assert_allclose(forward[-1], path.way(rig.Z)[-1], atol=1e-7)
    # A sign chosen separately per frame would flip at a half turn or lose a whole turn.
    phase = np.degrees(np.unwrap(np.arctan2(forward[:, 0], forward[:, 2])))
    assert phase[-1] == pytest.approx(stop)
    assert np.abs(np.diff(phase)).max() < 2 * max(abs(stop), abs(stop - start)) / (len(phase) - 1)
    np.testing.assert_allclose(np.linalg.norm(np.cross(ways["thumb"], forward), axis=1), 1)


def test_swapping_thumb_and_fingers_does_not_lose_a_direction_and_a_free_axis_stays_free():
    clock = _Clock(1, False, np.zeros(3), np.zeros(3), 0)
    keys = [{"t": 0, "in": "world", "thumb": rig.X, "fingers": rig.Z, "ease": "linear"},
            {"t": .6, "in": "world", "thumb": rig.Z, "fingers": rig.X, "ease": "linear"},
            {"t": 1, "in": "world", "thumb": Y}]
    fixed, ways = _palm(keys, clock, {}, "left")
    np.testing.assert_array_equal(fixed, clock.times <= .6)
    up, ahead = ways["thumb"][fixed], ways["fingers"][fixed]
    np.testing.assert_allclose(np.linalg.norm(np.cross(up, ahead), axis=1), 1)
    q = rig.frame(up, ahead)
    np.testing.assert_allclose(angle(q[:-1], q[1:]), 10, atol=1e-6)
    np.testing.assert_allclose(up[-1], rig.Z, atol=1e-7)
    np.testing.assert_allclose(ahead[-1], rig.X, atol=1e-7)


def test_an_opposed_finger_target_still_obeys_and_reports_the_wrist_limit():
    fore = rig.Z[None, :]
    hand, thumb, miss = limbs._hand(fore, Y[None, :], lambda up: up, lambda _: -fore, np.zeros_like(fore))
    assert between_degrees(hand, fore)[0] <= 65
    np.testing.assert_allclose(between_degrees(hand, -fore), miss)
    np.testing.assert_allclose(np.linalg.norm(np.cross(hand, thumb), axis=1), 1)
    np.testing.assert_array_equal(limbs._steady(np.array([Y, -Y, Y]), np.ones((3, 1))), [Y, -Y, Y])


def test_repeated_clips_continue_their_own_ground_path_without_adding_height():
    at = np.array([[2, 1, 4], [3, 2, 3], [4, 1, 2]], float)
    repeated = _sampled(rig.Motion({}, at), np.array([0, 1, 2, 2.5, 4.5]), True)
    np.testing.assert_allclose(repeated.hips, [*at, [4.5, 1.5, 1.5], [6.5, 1.5, -.5]])
    still = rig.Motion({"Head": about(Y, [35])}, at[:1])
    assert clips.facts(still, True, "static")["footDown"] == {"left": [], "right": []}
    for loop in (False, True):
        held = _sampled(still, np.array([0, 1, 10]), loop)
        np.testing.assert_allclose(held.hips, np.repeat(still.hips, 3, axis=0))
        np.testing.assert_allclose(held.turn("Head"), np.repeat(still.turn("Head"), 3, axis=0))


@pytest.mark.parametrize(("cut", "blend"), [(1, 0), (1.25, 0), (1.75, .125), (1.25, 1.5)])
def test_a_change_between_frames_preserves_both_speeds_across_distant_origins(cut, blend):
    # Times here are in frames. First motion is along X, second along Z.
    time = np.arange(6)[:, None] / FPS
    first = rig.Motion({"Spine": about(Y, np.zeros(6))}, time * rig.X + [3, 1, -2])
    second = rig.Motion({"Head": about(Y, np.full(6, 70))}, time * rig.Z + [-7, 2, 80])
    rows = [{"clip": "one", "from": 0, "to": 5 / FPS, "at": 0},
            {"clip": "two", "from": 0, "to": 5 / FPS, "at": cut / FPS, "blend": blend / FPS}]
    both = {"one": {"motion": first, "loop": False}, "two": {"motion": second, "loop": False}}
    motion, _, _ = _started_from(rows, both, _Clock(5 / FPS, False, np.zeros(3), np.zeros(3), 0))
    assert motion.frames == 6
    x = (cut + blend * 0.5) / FPS
    np.testing.assert_allclose(motion.hips[-1], [3 + x, 2, -2 + 5 / FPS - x], atol=1e-7)
    if not blend:
        assert motion.hips[int(np.ceil(cut)), 1] == 2
        assert motion.hips[int(np.ceil(cut)) - 1, 1] == 1
        assert angle(motion.turn("Head")[int(np.ceil(cut))], rig.ID) == pytest.approx(70)


def test_a_clip_with_nothing_added_stays_what_was_recorded():
    recorded = clips.opened(None, {"presetId": "punch_jab"})["motion"]
    seconds = (recorded.frames - 1) / FPS
    _, result = solved(from_clip("punch_jab", round(seconds, 3)))
    assert max(angle(result.motion.turns[name], turns).max() for name, turns in recorded.turns.items() if name in result.motion.turns) < 0.5


def test_a_key_on_one_part_leaves_the_others_to_the_clip():
    recorded = clips.opened(None, {"presetId": "casual_idle_breath"})["motion"]
    seconds = round((recorded.frames - 1) / FPS, 3)
    place = [-0.3, 1.2, 0.35]
    _, result = solved(from_clip("casual_idle_breath", seconds, rightHand=[{"t": 0, "in": "world", "at": place}, {"t": seconds, "in": "world", "at": place}]))
    assert np.linalg.norm(grips(result.motion)["Right"] - place, axis=1).max() < 0.02
    for name in ("LeftLowerArm", "LeftUpperLeg", "Head"):
        assert angle(result.motion.turns[name], recorded.turns[name]).max() < 1, name


# ------------------------------------------------------------------------------------------------------- the way over the ground
def paces(result):
    """Metres per second of the body, frame by frame."""
    return np.linalg.norm(np.diff(result.path, axis=0), axis=1) * FPS


def joints(result):
    at = result.motion.places()
    return np.stack([at[name] for name in sorted(result.motion.turns)], axis=1)


def carried_by(*rows, seconds=4.0, **parts):
    """A design on clips that follow each other: (clip, at, to, blend, travel)."""
    return {"seconds": seconds, "loop": False, "beats": BEATS, **parts,
            "clips": [{"clip": clip, "at": at, "from": 0, "to": to, "blend": blend, "travel": travel} for clip, at, to, blend, travel in rows]}


@pytest.mark.parametrize("turn,since,until", [(90, 2, 3), (-120, 0, 4)])
def test_the_steps_of_a_clip_go_where_the_body_faces(turn, since, until):
    straight = solve(carried_by(("walk_cycle", 0, 4, 0, True)), CLIPS)
    path = [{"t": t, "at": [0, 0], "face": face} for t, face in {0: 0, since: 0, until: turn, 4: turn}.items()]
    given = carried_by(("walk_cycle", 0, 4, 0, True), path=path)
    result = solve(given, CLIPS)
    assert np.allclose(paces(result), paces(straight), atol=0.01)
    ways = np.degrees(np.arctan2(*np.diff(result.path, axis=0)[[0, -1]][:, [0, 2]].T))
    assert np.allclose(ways, [0, turn], atol=3)
    assert measure.findings(given, result) == []


def test_two_clips_that_change_over_carry_the_body_by_their_share():
    walk, run = (paces(solve(carried_by((clip, 0, 4, 0, True)), CLIPS)).mean() for clip in ("walk_cycle", "run_cycle"))
    pace = paces(solve(carried_by(("walk_cycle", 0, 2.4, 0, True), ("run_cycle", 2, 2, 0.4, True)), CLIPS))
    assert np.allclose(pace[:60], walk, atol=0.02) and np.allclose(pace[72:], run, atol=0.02)
    assert (np.diff(pace) > -1e-6).all()
    # The walk is asked to go on to the end, but nothing of it is left once the body stands.
    pace = paces(solve(carried_by(("walk_cycle", 0, 4, 0, True), ("casual_idle_breath", 2, 2, 0.3, False)), CLIPS))
    assert np.allclose(pace[:60], walk, atol=0.02) and pace[69:].max() < 1e-6


def test_feet_that_are_dragged_along_are_reported_after_a_clip_has_ended_too():
    path = [{"t": t, "at": [0, z], "face": 0} for t, z in ((0, 0), (2.5, 0), (4, 1.5))]
    for clips_ in ([("casual_idle_breath", 0, 4, 0, False)], [("walk_cycle", 0, 4, 0, True), ("casual_idle_breath", 2, 2, 0.3, False)]):
        given = carried_by(*clips_, path=path)
        result = solve(given, CLIPS)
        assert max(slide[75:].max() for slide in result.slide.values()) > 0.25, clips_
        given.pop("path")
        assert max(slide[75:].max() for slide in solve(given, CLIPS).slide.values()) < 0.05, clips_


def turning_loop(clip, turn, begin=0.0):
    """A clip whose steps walk along an arc."""
    length = (CLIPS[clip]["motion"].frames - 1) / FPS
    return {"seconds": length, "loop": True, "beats": BEATS, "clips": [{"clip": clip, "at": 0, "from": begin, "to": begin + length, "travel": True}],
            "path": [{"t": 0, "at": [1, 2], "face": 20}, {"t": length, "at": [1, 2], "face": 20 + turn}]}


@pytest.mark.parametrize("given,turn", [
    (bent(design("walk"), 90), 90), (bent(design("walk"), -150, start=(2, -1), face=30), -150),
    (turning_loop("walk_cycle", 90, 0.3), 90), (turning_loop("run_cycle", -45), -45),  # the first one stands on its left foot at the seam
    ({**turning_loop("walk_cycle", 90, 0.3), "rightHand": [{"t": 0.3, "in": "world", "at": [1.07, 1.1, 2.71]}, {"t": 0.9, "in": "world", "at": [1.99, 1.3, 2.7]}]}, 90),
], ids=("planned left", "planned right", "walk", "run", "a hand in the world"))
def test_a_loop_that_turns_goes_on_from_where_its_round_ended(given, turn):
    result = solve(given, CLIPS)
    at, pace = joints(result), paces(result)
    again = rot(about(Y, float(turn)), at[0] - result.path[0]) + result.path[-1]
    assert np.linalg.norm(again - at[-1], axis=1).max() < 0.001
    assert np.ptp([pace[0], pace[len(pace) // 2], pace[-1]]) < 0.03
    assert measure.findings(given, result) == [] and max([slide.max() for slide in result.slide.values()], default=0) < 0.1


def test_a_design_that_is_turned_as_a_whole_gives_the_motion_turned():
    def walk(x, z, face):
        """One foot goes through a place in the air, one hand through places of the world."""
        given = design("walk")
        given["leftFoot"].insert(0, {"type": "air", "t": 0.3, "at": [0.15, 0.12, 0.5], "yaw": 10})
        spots = rot(about(Y, float(face)), np.array([[-0.35, 1.1, 0.4], [-0.1, 1.3, 0.8], [0.1, 1.0, 1.3]])) + [x, 0, z]
        return {**bent(given, 45, start=(x, z), face=face), "rightHand": [{"t": t, "in": "world", "at": list(at)} for t, at in zip((0.1, 0.4, 0.8), spots)]}

    plain, moved = (solve(walk(*begin), {}) for begin in ((0, 0, 0), (2, -1, 70)))
    assert np.abs(rot(about(Y, 70.0), joints(plain)) + [2, 0, -1] - joints(moved)).max() < 1e-6


# ------------------------------------------------------------------------------------------------------- spaces and heights
def still(**parts):
    return {"seconds": 1.0, "loop": False, "beats": BEATS, **parts}


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
@pytest.mark.parametrize("space", ["world", "path"])
def test_a_grip_stays_on_its_line_as_the_thumb_passes_the_forearm_axis(side, sign, space):
    start, end = [sign * .22, 1.31, .37], [-sign * .05, 1.42, .15]
    part = side + "Hand"
    given = still(**{part: [{"t": t, "in": space, "at": pos, "thumb": [0, 0, 1], "ease": "linear"}
                            for t, pos in enumerate((start, end))]})
    if space == "path":
        given["path"] = [{"t": 0, "at": [.3, -.4], "face": 0, "ease": "linear"},
                         {"t": 1, "at": [.6, .2], "face": 65 * sign, "ease": "linear"}]
    assert not schema.problems(given, {})
    result = solve(given, {})
    expected = np.linspace(start, end, FPS + 1)
    if space == "path":
        expected = np.linspace([.3, 0, -.4], [.6, 0, .2], FPS + 1) + rot(about(Y, 65 * sign * result.times), expected)
    # Reconstruct the palm point independently from the final world joints.
    actual = np.linalg.norm(grips(result.motion)[side.capitalize()] - expected, axis=1)
    np.testing.assert_allclose(result.short[part], actual, atol=1e-8)
    assert actual.max() < .001
    for joint in ("UpperArm", "LowerArm", "Hand"):
        turns = result.motion.turn(side.capitalize() + joint)
        assert angle(turns[1:], turns[:-1]).max() < 10


@pytest.mark.parametrize("target", [[.18, 1.43, -.06], [1.4, 1.33, .1]])
def test_an_unreachable_grip_reports_the_final_miss_even_when_fully_folded(target):
    given = still(leftHand=[{"t": t, "in": "world", "at": target} for t in (0, 1)])
    result = solve(given, {})
    actual = np.linalg.norm(grips(result.motion)["Left"] - target, axis=1)
    assert actual.min() > measure.SHORT
    np.testing.assert_allclose(result.short["leftHand"], actual, atol=1e-8)
    assert any(f.part == "leftHand" and f.fails for f in measure.findings(given, result))


def test_a_folded_leg_at_zero_distance_retains_both_bone_lengths_and_reports_the_error():
    neutral, hips = rig.ID[None], rig.PLACE["Hips"][None]
    target = hips + rig.STEP["LeftUpperLeg"]
    turns, miss = limbs.leg("left", neutral, hips, target, neutral, neutral, rig.Z[None])
    foot = target + rot(turns["LeftUpperLeg"], rig.STEP["LeftLowerLeg"]) + rot(turns["LeftLowerLeg"], rig.STEP["LeftFoot"])
    np.testing.assert_allclose(miss, np.linalg.norm(foot - target, axis=1), atol=1e-8)
    assert miss[0] > measure.SHORT


@pytest.mark.parametrize("first", [-3.0, -.25, 0, .25])
def test_a_hit_accelerates_from_the_smooth_key_in_both_directions_and_stops(first):
    times = [0, .25, 1., 1.5]
    keys = [[v, -v] for v in [first, 0., 1., 1.]]
    ease = ["stop", "smooth", "hit", "stop"]
    into, out = curves.slopes(times, keys, ease)
    np.testing.assert_allclose(into[1], out[1])
    np.testing.assert_allclose(out[2], 0)
    np.testing.assert_allclose((out[1] + into[2]) / 2, np.array([1, -1]) / .75)
    points = curves.through(times, keys, ease, np.linspace(.25, 1, 31))
    velocity = np.diff(points, axis=0)
    assert np.min(np.diff(velocity[:, 0])) > -1e-12
    np.testing.assert_allclose(velocity[:, 0], -velocity[:, 1], atol=1e-12)
    # The local moving-space sampler must see the tangent of the key before the hit as well.
    given = still(path=[{"t": t, "at": p, "ease": e, "face": 0} for t, p, e in zip(times, keys, ease)][:3])
    result = solve(given, {})
    np.testing.assert_allclose(result.path[:, [0, 2]], curves.through(times, keys, ease, result.times), atol=1e-9)


def test_the_look_follows_a_hand_and_a_hand_the_head():
    at = [{"t": 0, "in": "path", "at": [-0.5, 1.1, 0.4]}, {"t": 1, "in": "path", "at": [0.1, 1.7, 0.5]}]
    given = still(rightHand=at, gaze=[{"t": 0, "in": "rightHand", "at": [0, 0, 0]}], leftHand=[{"t": 0, "in": "head", "at": [0.15, -0.1, 0.2]}])
    assert schema.problems(given) == []
    motion = solve(given, {}).motion
    head, turn = motion.places(("Head",))["Head"], motion.turn("Head")
    eyes = head + rot(turn, [0, 0.09, 0.03])
    assert between_degrees(rot(turn, [0, 0, 1]), grips(motion)["Right"] - eyes).max() < 8
    held = rot(turn * [-1, -1, -1, 1], grips(motion)["Left"] - head)
    assert np.ptp(held, axis=0).max() < 0.01  # the other hand stays where it is on the head


@pytest.mark.parametrize("items", [
    [{"type": "air", "t": 0.5}], [{"type": "free", "from": 0, "to": 0.2}, {"type": "air", "t": 0.5}, {"type": "free", "from": 0.8, "to": 1}], [{"type": "air", "t": 0}],
], ids=("alone", "between free", "at the start"))
def test_a_foot_with_one_place_in_the_air_is_there(items):
    items = [{**item, "at": [0.1, 0.5, 0.3]} if item["type"] == "air" else item for item in items]
    moment = next(item["t"] for item in items if item["type"] == "air")
    ankle = solve(still(leftFoot=items), {}).motion.places(("LeftFoot",))["LeftFoot"]
    assert np.linalg.norm(ankle[round(moment * FPS)] - [0.1, 0.5 + limbs.ANKLE, 0.3]) < 0.01
    assert np.linalg.norm(np.diff(ankle, axis=0), axis=1).max() < 0.15


def test_a_hand_is_measured_only_while_it_has_a_place():
    place = {"in": "world", "at": [-0.3, 1.1, 0.3]}
    given = carried_by(("walk_cycle", 0, 4, 0, True), rightHand=[{"t": 0, **place}, {"t": 0.2, **place}, {"t": 0.6, "in": "free"}])
    assert "rightHand" not in {one.part for one in measure.findings(given, solve(given, CLIPS))}
    given["rightHand"][2] = {"t": 0.6, **place}  # the body walks away from it
    assert "rightHand" in {one.part for one in measure.findings(given, solve(given, CLIPS))}


@pytest.mark.parametrize("left,right", [(0, 0), (-0.4, -0.4), (0.4, 0.4), (-0.36, -0.18)])
def test_a_body_is_measured_against_the_ground_it_stands_on(left, right):
    def found(height, across=0.0, ahead=0.0):
        """`height`: of the hips over the lower ground; `across`: how far they are moved to the side; `ahead`: where the feet stand."""
        given = still(hips=[{"t": 0, "move": [across, min(left, right) + height - 0.93, 0], "turn": [0, 0, 0]}],
                      leftFoot=[{"type": "stand", "from": 0, "to": 1, "at": [0.1, left, ahead]}], rightFoot=[{"type": "stand", "from": 0, "to": 1, "at": [-0.1, right, ahead]}])
        return {one.part for one in measure.findings(given, solve(given, {}))}

    assert found(0.88) == set()
    assert "hips" in found(0.88, across=0.3)
    # Sitting on the ground, and sunk into it with hands, knees and hips.
    assert found(0.4, ahead=0.6) == set()
    assert {"hips", "leftHand", "leftFoot"} <= found(-0.05, ahead=0.6)


@pytest.mark.parametrize("floor,move,left,wrong", [
    (0, [0, -0.06, 0.05], [("air", 0, [0.1, 0.05, -0.1]), ("stand", 0.5, [0.1, 0.18, 0.25])], set()),  # going up a step as the motion begins
    (-0.4, [-0.08, -0.45, 0], [("air", 0, [0.1, -0.25, 0.15])], set()),
    (0.4, [-0.05, 0.05, 0], [("stand", 0, [0.1, 0.4, 0]), ("air", 0.5, [0.2, 0.25, 0.1]), ("stand", 0.9, [0.1, 0.4, 0])], set()),
    (0, [-0.08, -0.35, 0], [("air", 0, [0.1, -0.1, 0.15])], {"leftFoot"}),
], ids=("up a step", "in a pit", "down beside a box and up again", "through the floor"))
def test_a_foot_in_the_air_is_measured_against_ground_that_the_design_has(floor, move, left, wrong):
    left = [{"type": "air", "t": t, "at": at} if kind == "air" else {"type": "stand", "from": t, "to": t + 0.1, "at": at} for kind, t, at in left]
    given = still(hips=[{"t": 0, "move": move, "turn": [0, 0, 0]}], leftFoot=left, rightFoot=[{"type": "stand", "from": 0, "to": 1, "at": [-0.1, floor, 0]}])
    assert {one.part for one in measure.findings(given, solve(given, {}))} == wrong


def test_the_clip_file_holds_the_motion():
    _, result = solved("slash")
    back = read_clip(write_clip(result.motion, "x"))
    assert back.frames == result.motion.frames and np.abs(back.hips - result.motion.hips).max() < 1e-4
    assert max(angle(back.turn(name), result.motion.turn(name)).max() for name in ("Head", "LeftHand", "RightFoot")) < 0.1


# ------------------------------------------------------------------------------------------------------- the format
def _all(*changes):
    return lambda given: [change(given) for change in changes]


def _set(path, value):
    def change(given):
        *way, last = path
        at = given
        for step in way:
            at = at[step]
        if value is KeyError:
            del at[last]
        else:
            at[last] = value
    return change


@pytest.mark.parametrize("name,change,where", [
    ("slash", _set(["seconds"], KeyError), "design"),
    ("slash", _set(["style"], "heavy"), "design"),
    ("slash", _set(["hips", 1, "bend"], 3), "hips[1]"),
    ("slash", _set(["hips", 1, "ease"], "bouncy"), "hips[1].ease"),
    ("slash", _set(["hips", 1, "t"], 0), "hips"),
    ("slash", _set(["hips", 1, "t"], 9.0), "hips"),
    ("slash", _set(["rightHand", 0, "at"], KeyError), "rightHand[0]"),
    ("slash", _set(["rightHand", 0, "in"], "leftHand"), "Hand"),
    ("slash", _set(["leftFoot", 1, "from"], 0.1), "leftFoot"),
    ("walk", _set(["path", 1, "t"], 0.5), "path"),
    ("jump", _set(["jumps", 0, "to"], 1.4), "Foot"),
    ("jump", _set(["clips"], [{"clip": "no-such-clip", "at": 0, "from": 0, "to": 1}]), "clips[0].clip"),
    ("jump", _set(["jumps", 0, "to"], 0.1), "jumps[0]"),
    ("jump", _set(["clips"], [{"clip": "walk_cycle", "at": 0, "from": 0, "to": 1, "speed": 0}]), "clips[0].speed"),
    ("slash", _set(["rightHand", 0], {"t": 0, "in": "chest", "at": [0, 0, 0.4], "thumb": [0, 2, 0], "fingers": [0, -1, 0]}), "rightHand[0]"),
    # The answer to "leave it out" is not null: it would be taken for a number.
    ("slash", _set(["gaze"], None), "gaze"),
    ("slash", _set(["rightHand", 1, "elbow"], None), "rightHand[1].elbow"),
    ("slash", _set(["rightHand", 0, "curl"], None), "rightHand[0].curl"),
    ("walk", _set(["leftFoot", 0, "knee"], None), "leftFoot[0].knee"),
    ("jump", _set(["clips"], [{"clip": "walk_cycle", "at": 0, "from": 0, "to": 1, "speed": None}]), "clips[0].speed"),
    # A list where a name belongs.
    ("walk", _set(["leftFoot", 0, "type"], ["stand"]), "leftFoot[0].type"),
    ("jump", _set(["clips"], [{"clip": ["walk_cycle"], "at": 0, "from": 0, "to": 1}]), "clips[0].clip"),
    # The head waits for the look, the look for the hand, and the hand for the head.
    ("slash", _all(_set(["gaze", 0, "in"], "rightHand"), _set(["rightHand", 0, "in"], "head")), "gaze[0].in"),
    ("slash", _all(_set(["gaze", 1, "in"], "leftHand"), _set(["rightHand", 2, "in"], "head")), "gaze[1].in"),
])
def test_what_a_design_may_not_say_is_named_with_its_place(name, change, where):
    given = design(name)
    known = {"walk_cycle": {"seconds": 1.33, "loop": True}}
    assert schema.problems(given, known) == []
    change(given)
    found = [str(one) for one in schema.problems(given, known)]
    assert found and any(where in one for one in found), found


@pytest.mark.parametrize("problems,table,version", [
    (sound_schema.problems, sound_schema.FORMAT, None), (scene_schema.problems, scene_schema.FORMAT, scene_schema.VERSION),
    (ui_schema.problems, ui_schema.DOCUMENT, ui_schema.VERSION), (schema.problems, schema.FORMAT, None),
], ids=("sound", "scene", "interface", "motion"))
def test_null_does_not_leave_a_field_out_where_the_format_does_not_say_so(problems, table, version):
    left_out = [name for name, spec in table.items() if spec.get("optional") and not spec.get("nullable")]
    given = {**{name: None if name in left_out else [] for name in table}, **({"version": version} if version else {})}
    found = {one.path.rsplit(".")[-1] for one in problems(given)}
    assert left_out and set(left_out) <= found


def test_the_text_for_the_model_names_every_field():
    said = schema.contract()
    for name, spec in schema.FORMAT.items():
        assert re.search(rf"\b{name}\b", said), name
        for field in spec.get("of", {}).get("fields", {}) if isinstance(spec.get("of"), dict) else ():
            assert re.search(rf"\b{field}\b", said), field


# ------------------------------------------------------------------------------------------------------- the measurements
def parts(given):
    given, result = solved(given)
    return {one.part for one in measure.findings(given, result)}


def test_recorded_walks_have_nothing_wrong():
    for slug in ("walk_cycle", "run_cycle", "casual_idle_breath"):
        motion = clips.opened(None, {"presetId": slug})["motion"]
        assert measure.body(motion) == [], slug


def test_a_hand_that_cannot_get_there_is_reported():
    given = design("walk")
    given["rightHand"][1]["at"] = [-1.6, 1.4, 1.2]
    assert "rightHand" in parts(given) and "rightHand" not in parts("walk")


def test_an_arm_through_the_body_is_reported():
    given = {"seconds": 1, "loop": False, "beats": [{"t": 0, "name": "a", "shows": "b"}],
             "leftHand": [{"t": 0, "in": "world", "at": [0.0, 1.25, 0.0]}, {"t": 1, "in": "world", "at": [0.0, 1.25, 0.0]}]}
    clear = copy.deepcopy(given)
    for key in clear["leftHand"]:
        key["at"] = [0.15, 1.25, 0.4]
    assert "leftHand" in parts(given) and "leftHand" not in parts(clear)


def test_both_feet_in_the_air_are_said_and_nobody_has_to_fall():
    given = design("jump")
    assert not any("jumps" in one.part or "jumps" in one.what for one in measure.findings(*solved("jump")))
    del given["jumps"]
    given, result = solved(given)
    assert [one.fails for one in measure.findings(given, result) if "jumps" in one.what] == [False]


def test_only_what_the_design_asks_for_and_does_not_get_fails():
    """What a body does beyond a recorded one is said; a place that is not reached is wrong."""
    twisted = {"seconds": 1, "loop": False, "beats": BEATS, "chest": [{"t": 0, "turn": [0, 100, 0]}], "head": [{"t": 0, "turn": [0, -40, 0]}]}
    found = measure.findings(*solved(twisted))
    assert {"chest", "head"} <= {one.part for one in found} and not any(one.fails for one in found)
    given = design("walk")
    given["rightHand"][1]["at"] = [-1.6, 1.4, 1.2]
    assert {one.part for one in measure.findings(*solved(given)) if one.fails} == {"rightHand"}


def test_a_motion_goes_as_far_high_and_fast_as_it_is_written(tmp_path):
    """A leap of two and a half seconds, eighty metres away, with whole turns: solved, measured, drawn and written to a file."""
    given = {"seconds": 4, "loop": False, "beats": [{"t": 1.7, "name": "above", "shows": "far up"}], "jumps": [{"from": 0.5, "to": 3.0}],
             "path": [{"t": 0, "at": [0, 0], "face": 0}, {"t": 0.5, "at": [0, 0], "face": 0, "ease": "linear"}, {"t": 3.0, "at": [0, 80], "face": 2160, "ease": "linear"},
                      {"t": 4, "at": [0, 80], "face": 2160}],
             "hips": [{"t": 0, "move": [0, 0, 0], "turn": [0, 0, 0]}, {"t": 0.6, "move": [0, 0, 0], "turn": [0, 0, 0]}, {"t": 2.8, "move": [0, 0, 0], "turn": [720, 0, 0]}],
             "leftFoot": [{"type": "stand", "from": 0, "to": 0.5, "at": [0.1, 0, 0]}, {"type": "stand", "from": 3.0, "to": 4, "at": [0.1, 0, 80]}],
             "rightFoot": [{"type": "stand", "from": 0, "to": 0.5, "at": [-0.1, 0, 0]}, {"type": "stand", "from": 3.0, "to": 4, "at": [-0.1, 0, 80]}],
             "rightHand": [{"t": 0, "in": "chest", "at": [-0.3, 0, 0.3], "thumb": [0, 30, 0], "fingers": [5, 9, 0], "elbow": 200}]}
    assert schema.problems(given) == []
    given, result = solved(given)
    high = result.motion.hips[:, 1]
    assert high.max() - high[0] == pytest.approx(9.81 * 2.5 ** 2 / 8, abs=0.02) and result.motion.hips[-1, 2] - result.motion.hips[0, 2] == pytest.approx(80, abs=0.01)
    assert abs(result.motion.frames - 121) == 0 and np.isfinite(result.motion.hips).all()
    measure.findings(given, result)
    assert any(row["seconds"] == 1.7 for row in make.pictures(given, result, tmp_path, "far")["moments"])
    again = read_clip(write_clip(result.motion, "far"))
    assert np.allclose(again.hips, result.motion.hips, atol=1e-3)


@pytest.mark.parametrize("speed", [0.001, 0.1, 9])
def test_a_clip_plays_as_fast_as_it_is_told(speed):
    given = from_clip("walk_cycle", 1.0)
    given["clips"][0].update(speed=speed, to=6.0)
    assert schema.problems(given, clips.catalogue()) == []
    _, result = solved(given)
    recorded = CLIPS["walk_cycle"]["motion"]
    at = 10 * speed % (recorded.frames - 1)
    low = int(at)
    assert min(float(angle(result.motion.turn("LeftUpperLeg")[10:11], recorded.turn("LeftUpperLeg")[i:i + 1])[0]) for i in (low, low + 1)) < 12


def test_a_motion_can_be_as_short_as_four_frames(tmp_path):
    given = {"seconds": 0.1, "loop": False, "beats": BEATS, "jumps": [{"from": 0.0, "to": 0.05}], "hips": [{"t": 0, "move": [0, 0, 0], "turn": [0, 0, 0]}, {"t": 0.1, "move": [0, -0.1, 0], "turn": [5, 0, 0]}]}
    assert schema.problems(given) == []
    given, result = solved(given)
    measure.findings(given, result)
    assert result.motion.frames == 4 and make.pictures(given, result, tmp_path, "short")["moments"]


# ------------------------------------------------------------------------------------------------------- pictures
def test_pictures_use_the_stage_camera_handedness_and_actor_left():
    for right, up, near in look.VIEWS.values():
        np.testing.assert_allclose(np.cross(right, up), near)
    still = rig.Motion({}, rig.PLACE["Hips"][None])
    pair, = look.moments(still, [0], size=(160, 160))
    red, _, blue = np.moveaxis(np.asarray(pair, int)[:, :160], -1, 0)
    # In a front view the actor's left (blue) appears on the viewer's right.
    assert (blue[:, 80:] - red[:, 80:] > 40).sum() > 100
    assert (red[:, :80] - blue[:, :80] > 40).sum() > 100


def test_the_pictures_follow_the_beats(tmp_path):
    given, result = solved("jump")
    shown = make.pictures(given, result, tmp_path, "x")
    seconds = [row["seconds"] for row in shown["moments"]]
    assert {beat["t"] for beat in given["beats"]} <= set(seconds) and seconds == sorted(seconds) and len(seconds) >= make.SHOWN
    from PIL import Image

    with Image.open(shown["filmPath"]) as film:
        assert film.n_frames > 20


@pytest.mark.parametrize("in_place", (False, True))
def test_lines_stay_with_what_they_are_drawn_beside(in_place):
    """One held in a hand, and one in the world that starts where the other hand rests at the end."""
    place = [0.3, 1.1, 1.3]
    given = carried_by(("walk_cycle", 0, 1, 0, True), seconds=1.0, inPlace=in_place, leftHand=[{"t": 0, "in": "world", "at": place}], lines=[
        {"in": "rightHand", "from": [0, -0.2, 0], "to": [0, 0.9, 0]}, {"in": "world", "from": place, "to": [0.3, 2, 1.3]}])
    result = solve(given, CLIPS)
    lines, held = look.lines(given, result), grips(result.motion)
    assert (np.ptp(result.motion.hips[:, 2]) < 0.2) == in_place
    for frame in (0, 15, 30):
        a, b = lines[frame][0]
        assert np.linalg.norm(np.cross(b - a, held["Right"][frame] - a)) / np.linalg.norm(b - a) < 0.03
    assert np.linalg.norm(lines[30][1][0] - held["Left"][30]) < 0.02


# ------------------------------------------------------------------------------------------------------- the model
@pytest.fixture
def channel(monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)


def answers(*rows):
    asked, left = [], list(rows)

    def send(question):
        asked.append(question)
        return copy.deepcopy(left.pop(0))

    return asked, send


def answer(name="slash", **more):
    return {"title": "Any title", "category": "combat", "design": design(name), **more}


def test_the_words_of_the_request_never_change_the_design(channel):
    for words in ("a heavy sword blow", "no sword, a gentle bow", "跳跃，但不要挥剑"):
        _, send = answers(answer("walk"))
        result = planning.plan(None, words, invoke=send)
        assert result["design"] == design("walk") and result["category"] == "combat"
    _, send = answers(answer("jump"))
    assert planning.plan(None, "a heavy sword blow", invoke=send)["design"] == design("jump")


def test_a_wrong_answer_goes_back_with_everything_that_is_wrong(channel):
    broken = answer()
    broken["design"]["hips"][1]["ease"] = "bouncy"
    broken["category"] = "fighting"
    asked, send = answers(broken, answer())
    result = planning.plan(None, "x", invoke=send)
    assert result["calls"] == 2 and result["notices"] and "hips[1].ease" in asked[1] and "category" in asked[1].split("# Correction")[1]
    asked, send = answers(broken, broken, broken)
    with pytest.raises(input_checks.InputError):
        planning.plan(None, "x", invoke=send)
    assert len(asked) == 3


def test_nothing_to_change_is_an_answer_only_after_a_look(channel):
    asked, send = answers(planning.KEEP)
    kept = planning.plan(None, "x", previous=design("slash"), change="look", looking=True, invoke=send)
    assert kept["kept"] and "design" not in kept and '"keep"' in asked[0]
    asked, send = answers(planning.KEEP, answer())
    assert planning.plan(None, "x", previous=design("slash"), change="slower", invoke=send)["calls"] == 2
    assert '"keep"' not in asked[0]


def test_clips_a_request_brings_are_offered_beside_those_of_the_app(channel):
    mine = {"video1": {"seconds": 3.0, "loop": False, "shows": "a person"}}
    given = answer(design=from_clip("video1", 2.0))
    asked, send = answers(given)
    assert planning.plan(None, "x", clips=mine, invoke=send)["design"]["clips"][0]["clip"] == "video1"
    assert '"video1"' in asked[0] and '"walk_cycle"' in asked[0]
    asked, send = answers(given, answer())
    assert planning.plan(None, "x", invoke=send)["calls"] == 2 and "video1" in asked[1].split("# Correction")[1]


# ------------------------------------------------------------------------------------------------------- the library
def test_a_saved_motion_carries_its_design(tmp_path):
    store = Store(tmp_path / "studio")
    given = from_clip("casual_idle_breath", 1.0, chest=[{"t": 0, "turn": [10, 0, 0]}, {"t": 1, "turn": [10, 0, 0]}])
    result, found = make.checked(given, {}, store)
    record = make.save(store, given, {}, solved=result, name="lean", category="interact", prompt="lean")
    assert record["skeletonStandard"] == STANDARD and record["motionCategory"] == "interact"
    kept = make.of_asset(store, record["id"])
    assert kept["design"] == given and kept["clips"] == {"casual_idle_breath": {"presetId": "casual_idle_breath"}}
    again = clips.opened(store, {"assetId": record["id"]})["motion"]
    assert np.abs(again.hips - result.motion.hips).max() < 1e-3
    broken = {**given, "seconds": -1}
    with pytest.raises(Problem) as err:
        make.checked(broken, {}, store)
    assert err.value.status == 422
