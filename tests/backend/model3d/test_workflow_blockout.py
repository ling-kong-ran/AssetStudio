"""Camera estimate and blockout node with synthetic scenes: boxes drawn from a known camera, then compared."""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, fortress_parts, run_context
from core_daemon.motion_edit import _load_glb
from core_daemon.workflow.checkpointer import WorkflowSerializer
from core_daemon.workflow.model3d import blockout as B


def draw(placements, az, el, rho, size=400, colors=None):
    """Mask, normalised image boxes and an RGB picture of the boxes as seen by the given camera."""
    scene = B._Scene(placements)
    raw = scene.project(az, el, rho)
    lo, hi = raw.reshape(-1, 2).min(0), raw.reshape(-1, 2).max(0)
    px = (raw - (lo + hi) / 2) * (0.7 * size / max(hi - lo)) + size / 2
    mask = np.zeros((size, size), np.uint8)
    pic = np.zeros((size, size, 3), np.uint8)
    for i, c in enumerate(px):
        hull = cv2.convexHull(np.round(c * 8).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1, shift=3)
        cv2.fillConvexPoly(pic, hull, colors[i] if colors else (90 + 10 * (i % 9), 110, 150), shift=3)
    boxes = [[c[:, 0].min() / size, c[:, 1].min() / size, c[:, 0].max() / size, c[:, 1].max() / size] for c in px]
    return mask.astype(bool), boxes, pic


def random_scene(rng, n):
    return [{"id": f"p{i}", "centerYUp": [rng.uniform(-3, 3), rng.uniform(0.3, 2), rng.uniform(-3, 3)],
             "sizeYUp": [rng.uniform(.4, 2), rng.uniform(.4, 2), rng.uniform(.4, 2)],
             "rotationYDeg": rng.uniform(0, 90)} for i in range(n)]


def fortress():
    return [p for part in fortress_parts()["parts"] for p in part["placements"]]


def test_concept_projection_matches_original_fitted_box_projection():
    camera = {"target": [2., 4., 1.], "azimuthDeg": 32., "elevationDeg": 25., "distance": 36.,
              "image": {"aspect": [120, 160], "offset": [.46, .55], "scale": .051}}
    projection = B.concept_projection(camera)
    assert projection["target"] == [2., -1., 4.]
    places = [{"centerYUp": [2., 3., 0.], "sizeYUp": [1., 4., 2.], "rotationYDeg": 30.}]
    rel = B.box_corners(places) - camera["target"]
    right, up, eye = B._basis(32., 25.)
    uv = (rel @ np.column_stack([right, -up])) * projection["focal"] / (36 - rel @ eye)[..., None]
    uv += [.5 - projection["shiftX"], .5 + projection["shiftY"]]
    expected = .5 + (B.project_boxes(camera, places) - .5) * [120, 160] / (160 * 1.06)
    np.testing.assert_allclose(uv, expected)
    assert B.concept_projection({}) is None
    assert B.concept_projection({**camera, "distance": float("nan")}) is None


def test_part_camera_undoes_rotation_mirror_and_placement_in_blender_space():
    camera = {"azimuthDeg": 0, "elevationDeg": 0, "distance": 2, "target": [0, 0, 0]}
    part = {"rotationYDeg": 90, "mirrorX": True, "centerYUp": [0, 0, 0]}
    assert B.part_camera_direction(camera, part) == pytest.approx([1, 0, 0])
    part.update(mirrorX=False, centerYUp=[0, -2, 0])
    assert B.part_camera_direction(camera, part) == pytest.approx([-2 ** -.5, 0, 2 ** -.5])
    assert B.part_camera_direction({}, part) is None


def with_boxes(placements, boxes):
    out = copy.deepcopy(placements)
    for p, b in zip(out, boxes):
        p["imageBox"] = b
    return out


def gap(a, b):
    return abs((a - b + 180) % 360 - 180)


def test_camera_recovered_on_random_perspective_scenes():
    rng = np.random.default_rng(7)
    worst_az = worst_el = 0.0
    for _ in range(8):
        scene = random_scene(rng, int(rng.integers(5, 14)))
        az, el, rho = rng.uniform(0, 360), rng.uniform(25, 65), rng.uniform(3, 8)
        cam = B.estimate_camera(draw(scene, az, el, rho)[0], scene)
        worst_az, worst_el = max(worst_az, gap(cam["azimuthDeg"], az)), max(worst_el, abs(cam["elevationDeg"] - el))
        assert cam["iou"] > 0.9
    assert worst_az < 5 and worst_el < 4


SYMMETRIC = [{"id": "keep", "centerYUp": [0, 1, 0], "sizeYUp": [2, 2, 2]}] + [
    {"id": name, "centerYUp": [x, .5, z], "sizeYUp": [1, 1, 1]}
    for name, x, z in (("east", 3, 0), ("west", -3, 0), ("south", 0, 3), ("north", 0, -3))]


def test_symmetric_scene_is_ambiguous_and_part_evidence_decides():
    mask, boxes, _ = draw(SYMMETRIC, 20, 40, 5)
    cam = B.estimate_camera(mask, SYMMETRIC)
    assert cam["ambiguous"] and len(cam["candidates"]) >= 2
    assert any(gap(c["azimuthDeg"], 20) < 5 for c in cam["candidates"])
    decided = B.estimate_camera(mask, with_boxes(SYMMETRIC, boxes))
    assert not decided["ambiguous"] and gap(decided["azimuthDeg"], 20) < 5


def test_a_hint_picks_among_equal_views_and_never_overrides_the_picture():
    mask = draw(SYMMETRIC, 20, 40, 5)[0]
    cam = B.estimate_camera(mask, SYMMETRIC, hint={"azimuthDeg": 200, "elevationDeg": 40})
    assert cam["ambiguous"] and gap(cam["azimuthDeg"], 200) < 5
    scene = random_scene(np.random.default_rng(3), 8)
    mask = draw(scene, 120, 35, 5)[0]
    cam = B.estimate_camera(mask, scene, hint={"azimuthDeg": 300, "elevationDeg": 70})
    assert gap(cam["azimuthDeg"], 120) < 5


@pytest.fixture(scope="module")
def solved():
    """The fortress with the image box of every placement, and the camera found from its picture."""
    scene = fortress()
    mask, boxes, _ = draw(scene, 37, 42, 5)
    planned = with_boxes(scene, boxes)
    return planned, B.estimate_camera(mask, planned)


@pytest.mark.parametrize("shift, scale, words", [
    pytest.param(0, 1, None, id="exact"),
    pytest.param(.03, 1, None, id="3-percent-off"),
    pytest.param(.15, 1, "too far", id="15-percent-off"),
    pytest.param(0, .6, "too small", id="small"),
    pytest.param(0, 1.4, "too large", id="large"),
])
def test_a_part_is_reported_only_when_it_is_clearly_misplaced_or_the_wrong_size(solved, shift, scale, words):
    planned, cam = copy.deepcopy(solved)
    item = next(p for p in planned if p["id"] == "inner_turret_1")
    item["centerYUp"][0] += shift * item["sizeYUp"][0]
    item["sizeYUp"] = [v * scale for v in item["sizeYUp"]]
    issues = B.deviation_issues(B.part_deviations(cam, planned))
    if words is None:
        assert not issues
    else:
        assert any(i.startswith("inner_turret_1 is") and words in i for i in issues), issues


def test_visible_bounds_keep_hidden_support_and_report_a_misplaced_tip():
    camera = {"azimuthDeg": 0, "elevationDeg": 0, "distance": 100, "target": [0, 0, 0],
              "image": {"aspect": [300, 300], "offset": [.5, .5], "scale": .1}}
    behind = {"id": "post", "centerYUp": [0, 0, 0], "sizeYUp": [2, 6, 0.2], "imageBox": [.4, .2, .6, .5]}
    front = {"id": "screen", "centerYUp": [0, -1.6, 1], "sizeYUp": [3, 3.2, 0.3]}
    assert B.deviation_issues(B.part_deviations(camera, [behind, front]))
    visible = B.part_deviations(camera, [behind, front], visibility=True)
    assert visible[0]["visibleOnly"] and visible[0]["visibleFraction"] == pytest.approx(.5, abs=.01)
    assert not B.deviation_issues(visible)
    assert B.part_deviations(camera, [front, behind], visibility=True) == visible
    assert B.deviation_issues(B.part_deviations({**camera, "ambiguous": True}, [behind, front], visibility=True))
    moved = {**behind, "centerYUp": [.35, 0, 0]}
    assert "too far right" in B.deviation_issues(B.part_deviations(camera, [moved, front], visibility=True))[0]
    hidden = {**front, "centerYUp": [0, 0, 1], "sizeYUp": [4, 7, .5]}
    assert "hidden" in B.deviation_issues(B.part_deviations(camera, [hidden, behind], visibility=True))[0]


def test_measured_position_proposal_improves_projection_and_keeps_height(solved):
    planned, cam = copy.deepcopy(solved)
    item = next(p for p in planned if p["id"] == "inner_turret_1")
    item["centerYUp"][0] += item["sizeYUp"][0] * .25
    prop = B.placement_suggestions({**cam, "ambiguous": False}, [item])[item["id"]]
    assert prop[1] == item["centerYUp"][1]
    assert not B.deviation_issues(B.part_deviations(cam, [{**item, "centerYUp": prop}]))
    assert not B.placement_suggestions({**cam, "ambiguous": True}, [item])
    assert not B.placement_suggestions({**cam, "elevationDeg": 0}, [item])


# --- the node ---------------------------------------------------------------------------------------------------

def state_for(tmp_path, placements, picture, **extra):
    path = tmp_path / "concept.png"
    Image.fromarray(picture).save(path)
    return {"conceptPath": str(path), "components": {
        p["id"]: {"id": p["id"], "placements": [p]} for p in placements}, **extra}


def concept_picture(placements, az, el, rho, background=(255, 255, 255)):
    mask, boxes, pic = draw(placements, az, el, rho)
    out = np.empty_like(pic)
    out[:] = background
    out[mask] = pic[mask]
    return out, boxes


def test_blockout_passes_for_a_correct_plan_and_writes_its_files(tmp_path):
    scene = fortress()
    picture, _ = concept_picture(scene, 33, 40, 5)
    state = state_for(tmp_path, scene, picture)
    with run_context(FakeStore(tmp_path)) as ctx:
        out = B.blockout(state)
    result = out["blockout"]
    assert result["passed"] is True and result["iou"] > 0.9 and not result["issues"]
    assert gap(out["camera"]["azimuthDeg"], 33) < 5
    assert Path(result["overlayPath"]).is_file() and Image.open(result["overlayPath"]).size == (400, 400)
    names = {n.get("name") for n in _load_glb(Path(result["glbPath"])).gltf["nodes"]}
    assert names == {p["id"] for p in scene}
    assert not ctx.doubts


def test_blockout_with_image_evidence_roundtrips_through_checkpoint(tmp_path):
    scene = fortress()
    picture, boxes = concept_picture(scene, 33, 40, 5)
    planned = with_boxes(scene, boxes)
    with run_context(FakeStore(tmp_path)):
        out = B.blockout(state_for(tmp_path, planned, picture))
    serde = WorkflowSerializer()
    decoded = serde.loads_typed(serde.dumps_typed(out))
    assert decoded["camera"] == out["camera"]
    assert decoded["blockout"] == out["blockout"]
    camera = decoded["camera"]
    assert np.allclose(B.project_boxes(camera, planned[:2]), B.project_boxes(camera, planned)[:2])
    assert not B.deviation_issues(B.part_deviations(camera, planned))


def test_blockout_on_a_tinted_non_white_background(tmp_path):
    scene = random_scene(np.random.default_rng(9), 8)
    picture, boxes = concept_picture(scene, 70, 38, 5, background=(214, 224, 236))
    with run_context(FakeStore(tmp_path)):
        out = B.blockout(state_for(tmp_path, with_boxes(scene, boxes), picture))
    assert out["blockout"]["passed"] is True and not out["blockout"]["issues"]


def test_blockout_fails_wrong_proportions_and_names_the_part_or_the_whole_shape(tmp_path):
    truth = fortress()
    picture, boxes = concept_picture(truth, 33, 40, 5)
    small_tower = with_boxes(truth, boxes)
    tower = next(p for p in small_tower if p["id"] == "command_tower_1")
    tower["sizeYUp"] = [v * 0.5 for v in tower["sizeYUp"]]
    stretched = copy.deepcopy(truth)
    for p in stretched:
        p["centerYUp"] = [p["centerYUp"][0] * 0.4, p["centerYUp"][1] * 3, p["centerYUp"][2]]
        p["sizeYUp"][1] *= 3
    with run_context(FakeStore(tmp_path)):
        one_part, whole = (B.blockout(state_for(tmp_path, plan, picture))["blockout"] for plan in (small_tower, stretched))
    assert one_part["passed"] is False and any("command_tower_1" in i for i in one_part["issues"])
    assert whole["passed"] is False and whole["iou"] < B.THRESHOLDS["IOU_PASS"]


@pytest.mark.parametrize("fill", [None, "all"])
def test_unusable_mask_gives_no_verdict_and_a_doubt(tmp_path, fill):
    scene = random_scene(np.random.default_rng(2), 5)
    if fill == "all":
        picture = np.full((300, 300, 3), (120, 90, 60), np.uint8)
        for ys in (slice(0, 8), slice(-8, None)):
            for xs in (slice(0, 8), slice(-8, None)):
                picture[ys, xs] = 255
    else:
        picture = np.full((300, 300, 3), 255, np.uint8)
    with run_context(FakeStore(tmp_path)) as ctx:
        out = B.blockout(state_for(tmp_path, scene, picture))
    assert out["blockout"]["passed"] is None and "camera" not in out
    assert Path(out["blockout"]["glbPath"]).is_file()
    assert ctx.doubts and ctx.doubts[0]["nodeId"] == "blockout"
    assert B.route_blockout({"history": out["history"], **out}) is None


def test_second_failure_goes_on_with_a_doubt_and_first_goes_back_to_split(tmp_path):
    truth = fortress()
    picture, _ = concept_picture(truth, 33, 40, 5)
    bad = copy.deepcopy(truth)
    for p in bad:
        p["sizeYUp"][1] *= 3
    state = state_for(tmp_path, bad, picture, history=[])
    with run_context(FakeStore(tmp_path)) as ctx:
        first = B.blockout(state)
        assert first["blockout"]["passed"] is False and not ctx.doubts
        state.update(first, history=first["history"])
        decision = B.judge_blockout(state)
        assert decision["action"] == "replan"
        state.update(B.apply_blockout(state, decision) or {}, history=state["history"] + [
            {"node": "blockout", "decision": "replan"}])
        assert B.route_blockout(state) == "split"
        # The autopilot's replan passes the measured issues through state["blockout"], never as a person's wish.
        assert state["planRound"] == 1 and not state.get("planFeedback") and state["blockout"]["issues"]
        second = B.blockout(state)
        state.update(second, history=state["history"] + second["history"])
        assert second["blockout"]["passed"] is False and ctx.doubts
        assert B.judge_blockout(state) == {"action": "approve"}
        assert B.route_blockout(state) is None


def test_a_person_may_approve_a_failed_blockout_or_send_it_back_with_a_note():
    state = {"blockout": {"passed": False, "issues": ["x"]}, "planRound": 1,
             "history": [{"node": "blockout", "passed": False}]}
    assert B.route_blockout(state) is None
    assert B.review_blockout(state)["kind"] == "gallery_review"
    update = B.apply_blockout(state, {"action": "replan", "note": "towers are too thin", "sourceChannel": "in_app"})
    assert update["planFeedback"] == "towers are too thin" and update["planRound"] == 2
    assert "planFeedback" not in B.apply_blockout(state, {"action": "replan", "note": "x", "sourceChannel": "autopilot"})
    # The picture is only marked: what was measured says enough.
    marked = {"action": "replan", "itemDecisions": {"overlay": {"accept": False}}, "sourceChannel": "in_app"}
    assert "planFeedback" not in B.apply_blockout(state, marked)
    marked["itemDecisions"]["overlay"]["note"] = "the gate is missing"
    assert "the gate is missing" in B.apply_blockout(state, marked)["planFeedback"]


def test_a_box_around_a_visible_part_does_not_count_as_its_cover():
    """An open part such as a ring of rocks has a box that encloses what stands in its middle."""
    def place(key, centre, size):
        return {"id": key, "centerYUp": centre, "sizeYUp": size}

    camera = {"azimuthDeg": 30, "elevationDeg": 25, "distance": 100, "target": [0, 1, 0],
              "image": {"aspect": [300, 300], "offset": [.5, .5], "scale": .1}}
    hut, ring = place("hut", [0, 1, 0], [1, 2, 1]), place("ring", [0, 1.5, 0], [5, 3, 5])
    corners = B.project_boxes(camera, [hut])[0]
    hut["imageBox"] = [*corners.min(0).tolist(), *corners.max(0).tolist()]
    alone, = B.part_deviations(camera, [hut], visibility=True)
    enclosed, = B.part_deviations(camera, [hut, ring], visibility=True)
    assert enclosed == alone and not B.deviation_issues([enclosed])
    # A box in front hides it, whatever its size, and one that has to be elsewhere is still found.
    wall = place("wall", [1.5, 2, 2.6], [6, 6, .5])
    covered, = B.part_deviations(camera, [hut, ring, wall], visibility=True)
    assert covered.get("hidden") and "hidden" in B.deviation_issues([covered])[0]
    moved, = B.part_deviations(camera, [{**hut, "centerYUp": [1, 1, 0]}, ring], visibility=True)
    assert B.deviation_issues([moved])
