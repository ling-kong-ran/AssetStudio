"""Motion handoff between the design skeleton, skinned characters, and delivery rigs."""

from __future__ import annotations

import numpy as np
import pytest
from engine_clips import STANDARD as TEST_RIG, engine_character, engine_clip
from places import ROOT

from core_daemon import motion_doc, motion_edit as edit, motion_export, motion_library, production
from core_daemon.motion_design import make, rig
from core_daemon.presets import library
from core_daemon.scene_design.bounds import Model
from core_daemon.store import Store

BODY = "assetstudio_mannequin"


def read(data, standard):
    return edit._SampledClip(edit._load_glb(data), 0, rig.FPS, skeleton_standard=standard)


def markers(clip):
    world = clip.world()
    unit = edit._to_person(clip.rest_world, clip.rig)
    return {key: (unit @ world[node])[:, :3, 3] for key, node in clip.rig.items()}


@pytest.mark.parametrize(("body", "standard"), [("female", "ue5"), ("male", "unity")])
def test_the_planted_foot_keeps_its_path_on_each_body_and_after_delivery(tmp_path, body, standard):
    store = Store(tmp_path / "studio")
    motion = motion_library.generate_preset_motion(store, "arc_bound")["asset"]["id"]
    plan = make.of_asset(store, motion)["design"]
    actor = ROOT / "bridges" / "mannequins" / f"{body}_mannequin.glb"
    model = store.import_path(actor, skeleton_standard=BODY)["id"]
    data = store.read_asset_bytes(motion)
    source = markers(read(data, rig.STANDARD))
    posed = edit.retarget_motion(data, actor, source_skeleton_standard=rig.STANDARD, target_skeleton_standard=BODY)
    clip = read(posed, BODY)
    current = markers(clip)
    surface = Model(posed)
    shipped = motion_export.export_motion_package(
        store, motion_ids=[motion], fmt="glb", model_id=model, fps=rig.FPS, root_motion_mode="root_motion",
        skeleton_standard=standard)
    file = motion_export.resolve_export_file(store, shipped["token"], shipped["filename"])
    exported = markers(read(file, standard))

    for side in ("left", "right"):
        for part in ("hand", "foot", "toes"):
            slot = f"{side}_{part}"
            np.testing.assert_allclose(exported[slot], current[slot], atol=1e-5)
        # Check skinned soles relative to each character's own rest pose independently of the solver's probes.
        vertices = surface.below(clip.rig[side + "_foot"])
        ground = surface.placed(None, np.array([0]), vertices)[:, :, 1].min()
        sole = surface.placed(0, clip.times, vertices)[:, :, 1].min(axis=1) - ground
        assert sole.max() > .25
        for step in plan[side + "Foot"]:
            if step["type"] != "stand":
                continue
            span = slice(round(step["from"] * rig.FPS), round(step["to"] * rig.FPS) + 1)
            assert -.001 < sole[span].min() <= sole[span].max() < .004
            before, after = [points[side + "_toes"][span][:, [0, 2]] for points in (source, current)]
            np.testing.assert_allclose(after - after[0], before - before[0], atol=1e-5)


@pytest.mark.parametrize("body", ["female", "male"])
def test_sole_support_transfers_from_heel_to_weighted_toes_with_a_flight_in_between_strides(body):
    source = motion_library.prepared_clip("sprint_dash_loop")
    target = ROOT / "bridges" / "mannequins" / f"{body}_mannequin.glb"
    data = edit.retarget_motion(source, target, source_loop=True, source_skeleton_standard=rig.STANDARD,
                                target_skeleton_standard=BODY)
    clip = read(data, BODY)
    surface = Model(clip.doc)
    # These samples of the source start on the left heel, roll over the ball of that foot,
    # have a flight phase and come down on the other forefoot.
    times = clip.times[[0, 1, 4, 7, 12, 14]]
    whole = surface.placed(0, times)
    world, mixed = surface.pose(0, times)
    ground = surface.placed(None, np.array([0.]))[:, :, 1].min()
    for side in ("left", "right"):
        foot, toe = (clip.rig[side + slot] for slot in ("_foot", "_toes"))
        vertices = surface.below(foot)
        # Sampling just the moving sole during the solve must include mixed influences
        # and agree with skinning the whole delivered character during playback.
        placed = surface.deformed(len(times), lambda n: world[:, n], mixed, vertices)
        np.testing.assert_allclose(placed, whole[:, vertices], atol=1e-7)
        belongs = np.array([node == foot for node, _ in surface.movers])
        ankle = (belongs[surface.joints[vertices]] * surface.weights[vertices]).sum(1)
        toes = np.isin(vertices, surface.below(toe))
        assert np.any(toes & (ankle > .01))
        heights = placed[:, :, 1] - ground
        assert heights[3].min() > .1
        if side == "left":
            assert abs(heights[0, ankle > .99].min()) < .0001
            assert heights[0, toes].min() > .02
        for i in ([1, 2] if side == "left" else [4, 5]):
            assert abs(heights[i, toes].min()) < .0001
            assert heights[i, ankle > .99].min() > .005


@pytest.mark.parametrize("direction", [-1, 1])
def test_a_glide_stays_a_glide_and_two_contacts_do_not_pull_on_each_other(direction):
    travel = np.arange(10)[:, None] * np.array([direction * .1, 0, .34])
    height = np.array([0., 0., 0., 0., .2, .1, .35, .02, .01, 0.])
    altered = travel + np.sin(np.arange(10))[:, None] * [.03, 0, -.02]
    altered[7:, 0] += 4
    change = edit._contact_displacement(travel, altered, height)
    np.testing.assert_array_equal(change[4:7], 0)
    for span in (slice(4), slice(7, 10)):
        moved = altered[span][:, [0, 2]] + change[span]
        np.testing.assert_allclose(np.diff(moved, axis=0), np.diff(travel[span][:, [0, 2]], axis=0), atol=1e-8)
        np.testing.assert_allclose(change[span].mean(axis=0), 0, atol=1e-9)


def test_adjusting_the_leg_never_reverses_the_foot_or_changes_the_lengths():
    hips = np.zeros((5, 3))
    knees = np.array([[.2, -.4, .2], [-.2, -.4, .2], [0, -.5, 0], [0, 0, 0], [0, -.4, 0]])
    ankles = np.array([[0, -.8, 0], [0, -.8, 0], [0, -1, 0], [0, 0, 0], [0, 0, 0]])
    targets = np.array([[.1, -.85, -.2], [-.1, -.85, -.2], [1, 0, 0], [0, -1, 0], [0, 0, 0]])
    thigh, shin, foot = edit._leg_corrections(hips, knees, ankles, targets)
    upper = rig.rot(thigh, knees)
    lower = rig.rot(rig.mul(shin, thigh), ankles - knees)
    np.testing.assert_allclose((upper + lower)[:3], targets[:3], atol=1e-8)
    np.testing.assert_allclose(upper[0], upper[1] * [-1, 1, 1], atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(upper, axis=1), np.linalg.norm(knees, axis=1))
    np.testing.assert_allclose(np.linalg.norm(lower, axis=1), np.linalg.norm(ankles - knees, axis=1))
    np.testing.assert_allclose(rig.mul(foot, rig.mul(shin, thigh)), np.tile(rig.ID, (5, 1)), atol=1e-8)


def test_an_intermediate_leg_key_is_solved_even_when_the_hips_have_only_two_keys():
    doc = edit._load_glb(motion_library.load_preset_glb_bytes("walk_cycle"))
    clip = edit._SampledClip(doc, 0, rig.FPS, skeleton_standard=rig.STANDARD)
    root = clip.rig["hips"]
    sampler = clip.anim["samplers"][clip.channels[root, "translation"]["sampler"]]
    original = clip.track(root, "translation")
    ends = clip.times[[0, -1]]
    sampler["input"] = edit._append_float32_accessor(doc, ends, "SCALAR")
    sampler["output"] = edit._append_float32_accessor(doc, original[[0, -1]], "VEC3")
    actor = ROOT / "bridges" / "mannequins" / "female_mannequin.glb"
    for solve in (False, True):
        result = read(edit.retarget_motion(edit._dump_glb(doc), actor, ground_feet=solve,
                                           source_skeleton_standard=rig.STANDARD, target_skeleton_standard=BODY), BODY)
        track = result.channels[result.rig["hips"], "translation"]
        times = result.anim["samplers"][track["sampler"]]["input"]
        np.testing.assert_allclose(edit._read_accessor(result.doc, times).reshape(-1), clip.times if solve else ends)
        assert np.isfinite(result.world()[result.rig["left_foot"]]).all()


@pytest.mark.parametrize("duration, scale", [(.14, 0.7), (.19, 1.3), (.57, 2.0)])
def test_short_flights_are_not_erased_or_held_to_the_ground_for_an_extra_frame(duration, scale):
    # Unevenly spaced keys, including clearances well below the former 4.5 cm cutoff.
    t = duration * np.array([0., .09, .2, .5, .64, .91, 1.])
    rise = 4.905 * t * (duration - t)
    source = engine_clip(times=t, hips=np.stack([-.3 * t, rise, .04 * t], axis=1))
    target = engine_character(scale)
    output = edit.retarget_motion(source, target, source_skeleton_standard=TEST_RIG, target_skeleton_standard=TEST_RIG)
    clip = read(output, TEST_RIG)
    root = clip.rig["hips"]
    track = clip.anim["samplers"][clip.channels[root, "translation"]["sampler"]]
    keys = edit._read_accessor(clip.doc, track["output"])
    np.testing.assert_allclose(keys[:, 1] - keys[0, 1], rise * scale, atol=1e-6)
    np.testing.assert_allclose(keys[:, 0] - keys[0, 0], -.3 * scale * t, atol=1e-6)


def test_an_airborne_interval_carries_the_support_offset_without_adding_acceleration_or_burying_the_foot():
    t = np.array([0., .02, .06, .11, .26, .31])
    source = np.array([0., .01, .09, .08, .03, 0.])
    target = np.array([.002, .011, .09, .071, .025, -.003])
    lift = edit._support_lift(t, source, target)
    np.testing.assert_allclose(lift, -.002 + .005 * t / .31, atol=1e-12)
    target[2] = -.01
    assert (target + edit._support_lift(t, source, target)).min() >= 0
    # A cut taken entirely in the air has no support anchors of its own.
    np.testing.assert_array_equal(edit._support_lift(t[1:-1], source[1:-1], target[1:-1]), [0., .01, 0., 0.])


@pytest.mark.parametrize("name", ["walk_cycle", "run_cycle", "sprint_dash_loop"])
def test_supports_cross_the_explicit_loop_boundary_in_preview_and_delivery(tmp_path, name):
    store = Store(tmp_path / "studio")
    target = ROOT / "bridges" / "mannequins" / "female_mannequin.glb"
    model = store.import_path(target, skeleton_standard=BODY)["id"]
    entry = library.get(f"motion.{name}")
    assert entry["loop"] is True
    viewed = production._preset_on_mannequin(
        motion_library.load_preset_glb_bytes(name), name, target, motion_library.default_hands(entry), None, None, True,
        entry["skeletonStandard"], entry["loop"])
    asset = motion_library.generate_preset_motion(store, name, target_model_id=model)["asset"]["id"]
    baseline = markers(read(viewed, BODY))
    for data in (viewed, store.read_asset_bytes(asset)):
        clip = read(data, BODY)
        assert motion_doc.clip_loop(clip.anim, None) is True
        points = markers(clip)
        for name in ("hips", "left_foot", "right_foot", "left_toes", "right_toes"):
            np.testing.assert_allclose(points[name], baseline[name], atol=1e-5)
            np.testing.assert_allclose(points[name][0], points[name][-1], atol=1e-5)


@pytest.mark.parametrize("degrees", [-115, 115])
def test_support_at_loop_boundary_uses_its_declared_rotation_and_has_no_implicit_ownership(degrees):
    # Two contacts are unrelated in a one-shot. With a loop, the offsets meet in the start pose's coordinates.
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    turn = np.array([[c, -s], [s, c]])
    low = np.array([0., .02, .3, .02, 0.])
    source, posed = np.zeros((5, 3)), np.zeros((5, 3))
    source[:, 0] = 1.
    posed[:] = source
    posed[:2, [0, 2]] += [.1, -.1]
    posed[-2:, [0, 2]] += np.array([.2, -.3]) @ turn
    np.testing.assert_allclose(edit._contact_displacement(source, posed, low), 0., atol=1e-10)
    adjusted = posed[:, [0, 2]] - source[:, [0, 2]] + edit._contact_displacement(source, posed, low, turn)
    np.testing.assert_allclose(adjusted[-1], adjusted[0] @ turn, atol=1e-10)
    np.testing.assert_allclose(adjusted[2], 0., atol=1e-10)
    times = np.array([0., .1, .5, .8, 1.])
    height = np.array([.12, 0., .1, 0., .12])
    gap = np.array([.11, .005, .1, .02, .11])
    corrected = edit._support_lift(times, height, gap, loop=True)
    np.testing.assert_allclose(corrected[[0, -1]], -.01, atol=1e-10)
    one_shot = edit._support_lift(times, height, gap)
    assert one_shot[0] == pytest.approx(-.005) and one_shot[-1] == pytest.approx(-.02)
