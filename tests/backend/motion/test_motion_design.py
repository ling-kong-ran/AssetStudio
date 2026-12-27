"""The motion design engine: what a design may say, what the body then does, what the measurements find, and the request
to the model that designs. The model's answers are fixed."""

from __future__ import annotations

import copy
import re

import numpy as np
import pytest
from motion_designs import BEATS, bent, design, from_clip

from core_daemon import input_checks
from core_daemon.motion_design import clips, limbs, look, make, measure, schema
from core_daemon.motion_design import design as planning
from core_daemon.motion_design.rig import FPS, STANDARD, Y, about, angle, between_degrees, read_clip, rot, write_clip
from core_daemon.motion_design.solve import solve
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


@pytest.mark.parametrize("speed", [0.1, 9])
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
