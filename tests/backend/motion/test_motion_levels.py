"""The ground belongs to the motion, independently of a model's origin, proportions and edits."""

from __future__ import annotations

import numpy as np
import pytest
from engine_clips import STANDARD as ENGINE, engine_clip
from motion_designs import BEATS, from_clip
from places import ROOT

from core_daemon import motion_doc, motion_edit as edit, quality_render
from core_daemon.motion_design import limit, make, rig, skin
from core_daemon.motion_design.solve import solve
from core_daemon.store import Problem, Store

BODY = "assetstudio_mannequin"


def standing(left, right, seconds=.3):
    def support(x, y):
        return [{"type": "stand", "from": 0, "to": seconds, "at": [x, y, 0]}]

    return {"seconds": seconds, "loop": False, "beats": BEATS,
            "hips": [{"t": 0, "move": [0, min(left, right) - .05, 0], "turn": [0, 0, 0]}],
            "leftFoot": support(.1, left), "rightFoot": support(-.1, right)}


def actor(body, offset):
    doc = edit._load_glb(ROOT / "bridges" / "mannequins" / f"{body}_mannequin.glb")
    nodes, scene = doc.gltf["nodes"], doc.gltf["scenes"][0]
    nodes.append({"children": scene["nodes"], "translation": [0, offset, 0]})
    scene["nodes"] = [len(nodes) - 1]
    return edit._dump_glb(doc)


@pytest.mark.parametrize("body,offset,left,right", [
    ("female", 0., -.36, -.18), ("male", 0., .3, .18), ("male", 1.2, -.2, -.4), ("female", -2., .4, .4),
])
def test_each_sole_stands_on_its_own_height_when_saved_reviewed_and_reopened(tmp_path, body, offset, left, right):
    store = Store(tmp_path / "studio")
    ident = store.import_bytes(actor(body, offset), "stage.glb", source="local", skeleton_standard=BODY)["id"]
    design = standing(left, right)
    solved, issues = make.checked(design, {}, store)
    assert not any(row.fails for row in issues)
    candidate = make.build(store, design, {}, solved=solved, model_id=ident, name="on two levels")
    views = skin.Views(candidate.data, skeleton_standard=BODY)
    assert views.rest_floor == pytest.approx(offset, abs=1e-4)
    measured = views.contacts(design, solved)
    assert sum(row.part in ("leftFoot", "rightFoot") for row in measured) == 2
    record = make.save(store, design, {}, solved=solved, model_id=ident, name="on two levels", category="locomotion",
                       reviewed=candidate.sha256)
    data = store.read_asset_bytes(record["id"])
    assert data == candidate.data
    clip = edit._SampledClip(edit._load_glb(data), 0, rig.FPS, skeleton_standard=BODY)
    source = edit._SampledClip(edit._load_glb(rig.write_clip(solved.motion, "source")), 0, rig.FPS, skeleton_standard=rig.STANDARD)
    ratio = clip.size / source.size
    levels = motion_doc.ground_at(clip.anim, clip.times)
    for col, (side, height) in enumerate((("left", left), ("right", right))):
        np.testing.assert_allclose(levels[:, col], height * ratio, atol=1e-6)
        np.testing.assert_allclose(views.low[side], offset + height * ratio, atol=1e-4)


def test_guide_overlays_match_both_cameras_and_follow_only_the_final_wrist(tmp_path):
    from PIL import Image

    store = Store(tmp_path / "studio")
    ident = store.import_bytes(actor("female", 1.2), "body.glb", source="local", skeleton_standard=BODY)["id"]
    design = standing(.21, 0)
    design.update(inPlace=True, path=[{"t": 0, "at": [0, 0], "face": 0}, {"t": .3, "at": [.06, .12], "face": 20}],
                  lines=[{"in": "world", "from": [-.25, .21, -.1], "to": [.25, .21, .3]},
                         {"in": "leftHand", "from": [-.03, 0, -.085], "to": [-.03, .14, -.085]}])
    solved, _ = make.checked(design, {}, store)
    candidate = make.build(store, design, {}, solved=solved, model_id=ident, name="two spaces")
    views = skin.Views(candidate.data, skeleton_standard=BODY)
    # The overlay must read the actual animation, including baked hand edits, not the source hand positions.
    solved.hands.clear()
    first, last = 0, len(views.times) - 1
    guides = views.guides(design, solved, [first, last])
    a, b = guides[first][0]
    assert a[1] == pytest.approx(views.rest_floor + .21 * views.ratio)
    np.testing.assert_allclose(guides[last][0][0] - a, -solved.shift[-1] * views.ratio, atol=1e-6)
    assert np.linalg.norm(guides[last][0][0] - a) > .1
    for frame in (first, last):
        start, end = guides[frame][1]
        np.testing.assert_allclose(start, views.joints["left_hand"][frame], atol=1e-7)
        assert np.linalg.norm(end - start) == pytest.approx(.14 * views.ratio)

    originals = []

    class Review:
        def movie(self, path, frames, count, fps, *, screen):
            originals.extend(pic.copy() for pic in frames)
            return path

    _, _, shown = skin.gallery(tmp_path, Review(), views, design, solved)
    assert shown["guides"]
    untouched = views.picture(first)
    assert untouched.tobytes() == originals[first].tobytes()
    image = np.asarray(Image.open(shown["moments"][0]["path"]), dtype=int)
    size = quality_render.SIZE
    scale = (size - 2 * quality_render.PAD) / views.span
    mid = ((a + b) / 2 - views.center[first]) * scale
    for i, axis in enumerate((0, 2)):
        x, y = np.rint((size - 1) / 2 + mid[[axis, 1]] * [1, -1]).astype(int)
        x += i * size
        patch = image[y-1:y+2, x-1:x+2]
        assert (patch[:, :, 1] - patch[:, :, 0]).max() > 50
    missing = views.joints.pop("left_hand")
    assert len(views.guides(design, solved, [first])[first]) == 1
    assert any("left_hand" in warning for warning in views.warnings)
    views.joints["left_hand"] = missing


def test_existing_clip_mirror_and_mark_keep_each_ground_and_cleaning_cannot_flatten_it():
    design = standing(-.36, -.18)
    motion = solve(design).motion
    original = rig.write_clip(motion, "before")
    flipped = edit.mirror_motion(original, skeleton_standard=rig.STANDARD)
    design = from_clip("other", .3)
    design["clips"][0]["mirror"] = True
    started = solve(design, {"other": {"motion": rig.read_clip(original), "loop": False}})
    for side, expected in (("left", -.18), ("right", -.36)):
        np.testing.assert_allclose(started.ground[side], expected)
        np.testing.assert_allclose(rig.read_clip(flipped).ground[side], expected)
    changed = limit.merged(original, flipped, {"joints": ["left_foot"], "span": None}, loop=False, skeleton_standard=rig.STANDARD)
    for height in rig.read_clip(changed).ground.values():
        np.testing.assert_allclose(height, -.18)
    cleaned, report = edit.clean_motion_clip(original, skeleton_standard=rig.STANDARD)
    assert not report["before"]["sinksIntoGround"] and not report["after"]["sinksIntoGround"]
    np.testing.assert_allclose(rig.read_clip(cleaned).hips, motion.hips, atol=1e-5)


def test_support_timeline_is_trimmed_retimed_joined_and_looped_with_the_clip():
    source = edit._load_glb(engine_clip(frames=31))
    stamps = np.array([0., .5, 1.])
    values = np.array([[0., -.2], [.2, -.2], [.2, .1]])
    motion_doc.write_ground(source.gltf["animations"][0], stamps, values)
    data = edit._dump_glb(source)
    spec = {"skeleton_standard": ENGINE}

    def at(raw, times):
        return motion_doc.ground_at(edit._load_glb(raw).gltf["animations"][0], np.asarray(times))

    trimmed = edit.trim_and_loop_motion(data, start_frame=3, end_frame=21, **spec)
    np.testing.assert_allclose(at(trimmed, [0., .4, .6]), [[.04, -.2], [.2, -.2], [.2, -.08]], atol=1e-7)
    for faster in (edit.edit_motion(data, {"speed": 2}, **spec), edit.stylize_motion(data, speed=2, **spec)):
        np.testing.assert_allclose(at(faster, stamps / 2), values)
    joined = edit.sequence_motions([(data, 0, 2., 0), (data, 0, 1., 1)], rig_specs=[spec, spec], loop_blend_frames=2)
    assert joined.mode == "lossless"
    np.testing.assert_allclose(at(joined, [0., .5, 1., 1.5]), [values[0], [.1, -.05], values[1], values[0]], atol=1e-7)
    other = rig.write_clip(solve(standing(-.36, -.18)).motion, "other")
    proxy = edit.sequence_motions([(data, 0, 1., 0), (other, 0, 1., 0)],
                                  rig_specs=[spec, {"skeleton_standard": rig.STANDARD}])
    assert proxy.mode == "proxy"
    np.testing.assert_allclose(at(proxy, [1.2])[0, 0] / at(proxy, [1.2])[0, 1], 2.)


@pytest.mark.parametrize("rows", [None, [], [[0, 0]], [[0, 0, "0"]], [[True, 0, 0]], [[0, 0, float("inf")]],
                                  [[-.1, 0, 0]], [[0, 0, 0], [0, 1, 1]]])
def test_invalid_ground_track_is_not_replaced_with_a_flat_floor(rows):
    with pytest.raises(Problem, match="assetStudioGround"):
        motion_doc.ground_at({"extras": {"assetStudioGround": rows}}, np.array([0.]))
