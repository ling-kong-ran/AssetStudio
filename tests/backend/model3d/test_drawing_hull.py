"""The box may cover a void. A registered four-view drawing must actually explain it at the same camera."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, answered, aperture_state, apertured_mesh, run_context, sheet_observations
from core_daemon.store import Problem, file_digest
from core_daemon.workflow.model3d import blockout as bo, layout_fit, outline_review, part_views, plan, sheets


def _approved(state, drawing):
    comp = state["components"]["shape"]
    sheet = {"path": str(drawing), "sha256": file_digest(drawing), "componentId": "shape",
             "binding": sheets.binding(comp, sheets._source(state))}
    updated = sheets.sheetcheck({"component": comp, "sheet": sheet})
    assert updated["sheet"]["check"]["ok"], updated
    return {"shape": {**updated["sheet"], "approved": True, "verified": True,
                      "verdict": sheet_observations(comp)}}


@pytest.mark.parametrize("mode", ["auto", "key"])
def test_a_box_which_fills_an_actual_opening_needs_geometric_evidence(tmp_path, monkeypatch, mode):
    with run_context(FakeStore(tmp_path), mode=mode) as ctx:
        state, sheet = aperture_state(tmp_path, monkeypatch, ctx)
        state.update(bo.blockout(state))
        assert bo.judge_blockout(state) == {"action": "review"} and bo.review_blockout(state) is None
        assert bo.apply_blockout(state, bo.judge_blockout(state)) is None
        assert bo.route_blockout(state) is None and sheets.route_wait_sheets(state) == "blockout"
        assert sheets.pending_sheets(state) == ["shape"] and not bo._failures(state)
        with pytest.raises(Problem, match="四视图未完成复核"):
            bo.blockout(state)
        state["sheets"] = _approved(state, sheet)
        assert not sheets.pending_sheets(state)
        result = bo.blockout(state)
        actual = result["blockout"]
        assert actual["passed"] and actual["verifyGeometry"]
        assert actual["iou"] > .96 and actual["hull"]["voidCovered"] < .03
        assert actual["projection"] == state["camera"]
        assert actual["hull"]["drawings"] == {"shape": file_digest(sheet)}
        assert Path(actual["hull"]["differencePath"]).is_file()
        review = {**state, **result, "history": state["history"] + result["history"]}
        assert bo.judge_blockout(review) == {"action": "approve"}
        assert bo.route_blockout(review) is None and sheets.route_wait_sheets(review) is None
        assert sheets.sheet_children(review) == []
        pair = bo.review_blockout(review)["data"]["outline"]["attempts"]
        assert len(pair) == 2 and pair[1]["geometry"] == "drawings" and pair[0]["iou"] < .78 < pair[1]["iou"]


def test_stale_or_contradictory_drawings_never_clear_the_original_gate(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state, sheet = aperture_state(tmp_path, monkeypatch, ctx)
        state.update(bo.blockout(state))
        state["sheets"] = _approved(state, sheet)
        other = deepcopy(state)
        other["camera"]["distance"] *= 1.02
        with pytest.raises(Problem, match="重新测量"):
            bo.blockout(other)
        bad = deepcopy(state)
        bad["sheets"]["shape"].pop("verified")
        with pytest.raises(Problem, match="未完成复核"):
            bo.blockout(bad)
        wrong = apertured_mesh(tmp_path, False)
        part_views.write_sheet(part_views._pictures(ctx, "shape", wrong), sheet)
        with pytest.raises(Problem, match="四视图缺失或已改变"):
            bo.blockout(state)
        state["sheets"] = _approved(state, sheet)
        fail = bo.blockout(state)
        assert fail["blockout"]["iou"] < bo.THRESHOLDS["IOU_PASS"]
        assert not fail["blockout"]["passed"] and fail["blockout"]["hull"]["voidCovered"] > .95
        assert len(fail["blockout"]["layout"]["blockers"]) == 2
        assert bo.judge_blockout({**state, **fail})["action"] == "replan"
        with pytest.raises(Problem, match="粗模校正无效"):
            bo.apply_blockout({**state, **fail}, {"action": "approve"})
        delta = Path(fail["blockout"]["hull"]["differencePath"])

        def place(ctx, prompt, check, *, files, **kwargs):
            assert files["drawing_difference.png"] == delta and "Blue is foreground" in prompt and '"openings"' in prompt
            return answered(check({"changes": [{"id": "placement", "centerYUp": [0., .4, 0.]}]}))

        monkeypatch.setattr(plan.ai, "ask", place)
        retry = {**state, **fail, "assetType": "rigid_assembly", "name": "Frame"}
        corrected = plan.split(retry)
        assert corrected["components"]["shape"]["placements"][0]["centerYUp"] == [0., .4, 0.]
        assert not corrected["redraw"]
        delta.write_bytes(b"unrelated")
        with pytest.raises(Problem, match="重新测量"):
            plan.split(retry)


def test_unrelated_foreground_and_ambiguous_box_camera_do_not_move_a_verified_part(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state, drawing = aperture_state(tmp_path, monkeypatch, ctx)
        comp = state["components"]["shape"]
        place = comp["placements"][0]
        place["centerYUp"][1] = .4
        actual = bo.estimate_camera(None)
        actual["target"] = place["centerYUp"]
        mirrored = {**actual, "azimuthDeg": 180. - actual["azimuthDeg"]}
        hypothesized = {**mirrored, "ambiguous": True, "candidates": [mirrored, actual]}
        monkeypatch.setattr(bo, "estimate_camera", lambda *_: dict(hypothesized))
        with Image.open(state["conceptPath"]) as source:
            image = Image.new("RGB", source.size, "white")
            image.paste("#4866a7", mask=source.getchannel("A"))
        image.paste("#903d59", (24, 252, 311, 279))
        image.save(state["conceptPath"])
        state.update(assetType="rigid_assembly", name="Frame", blockout={"issues": ["other foreground"], "passed": False},
                     sheets=_approved(state, drawing))
        expected = deepcopy(comp["placements"])

        def reply(ctx, prompt, check, *, files, **kwargs):
            assert "measurement" in prompt and "measurement" in kwargs["schema"]["properties"]
            return answered(check({"changes": [], "measurement": {"source": "concept", "region": [0., 0., 1., .84]}}))

        monkeypatch.setattr(plan.ai, "ask", reply)
        corrected = plan.split(state)
        assert corrected["redraw"] == [] and corrected["sheets"] == {}
        state.update({k: v for k, v in corrected.items() if k != "sheets"})
        assert not sheets.pending_sheets(state)
        state.update(bo.blockout(state))
        assert state["blockout"]["pendingOutline"]
        assert state["blockout"]["foreground"]["measurement"]["region"] == [0., 0., 1., .84]
        assert state["camera"]["azimuthDeg"] == mirrored["azimuthDeg"]
        final = bo.blockout(state)
        measured = final["blockout"]
        assert measured["passed"], measured["issues"]
        assert measured["cameraFit"]["beforeHull"]["iou"] < measured["iou"]
        assert measured["iou"] > .95 and measured["hull"]["voidCovered"] < .06
        assert measured["projection"] == final["camera"]
        assert final["camera"]["azimuthDeg"] < 90. and state["components"]["shape"]["placements"] == expected
        review = {**state, **final, "history": state["history"] + final["history"]}
        request = bo.review_blockout(review)
        outline = request["data"]["outline"]
        assert outline["measurement"] == {"source": "concept", "region": [0., 0., 1., .84]}
        before, after = outline["attempts"][-2:]
        assert [before["cameraFit"], after["cameraFit"]] == ["before", "after"]
        assert before["iou"] < after["iou"] and before["camera"]["azimuthDeg"] == mirrored["azimuthDeg"]
        files = {item["id"]: Path(item["imagePath"]) for item in request["items"]}
        assert file_digest(files[before["id"]]) != file_digest(files[after["id"]])
        assert len(final["history"]) == 1 and bo._failures(review) == 0
        scoped = outline_review.measured_reference({**state, **final})
        with Image.open(scoped) as masked, Image.open(state["conceptPath"]) as source:
            assert masked.size == source.size and masked.getpixel((116, 265))[3] == 0
            assert source.getpixel((116, 265)) == (144, 61, 89)
        altered = {**state, "measurement": {**state["measurement"], "region": [0., 0., 1., 1.]}}
        with pytest.raises(Problem, match="重新测量"):
            bo.blockout(altered)
        from core_daemon.workflow.model3d import drawing_hull

        def unmeasurable(*args):
            raise ValueError("insufficient reference silhouette")

        monkeypatch.setattr(drawing_hull, "_fit_camera", unmeasurable)
        rejected = bo.blockout(state)
        assert rejected["blockout"]["passed"] is False and rejected["camera"] == state["camera"]
        assert "insufficient reference silhouette" in rejected["blockout"]["issues"][0]
        assert "approve" not in {option["action"] for option in bo.review_blockout({**state, **rejected})["options"]}
        scoped.write_bytes(b"replaced")
        with pytest.raises(Problem, match="重新测量"):
            outline_review.measured_reference({**state, **final})


def test_measurement_is_explicit_source_bound_and_respects_a_supplied_or_edited_mask(tmp_path):
    picture = tmp_path / "input.png"
    Image.new("RGB", (144, 144), "white").save(picture)
    parts = [{"placements": [{"id": "seen", "imageBox": [.45, .21, .7, .88]}]}]
    state = {"conceptPath": str(picture)}
    assert not plan._measurement(state, {}, parts)
    for bad in (None, {}, {"source": "other"}, {"source": "concept", "region": [0., 0., .4, .4]},
                {"source": "concept", "region": [0., 0., 2., 1.]},
                {"source": "other", "region": [0., 0., 1., 1.]}):
        with pytest.raises(ValueError, match="measurement"):
            plan._measurement(state, {"measurement": bad}, parts)
    explicit = {"measurement": {"source": "concept", "region": [.2, .1, .9, .9]}}
    assert plan._measurement(state, explicit, parts)["measurement"]["conceptSha256"] == file_digest(picture)
    with pytest.raises(ValueError, match="mask"):
        plan._measurement({**state, "foregroundEdit": {"version": 1}}, explicit, parts)
    Image.new("RGBA", (144, 144), (120, 134, 200, 0)).save(picture)
    with pytest.raises(ValueError, match="mask"):
        plan._measurement(state, explicit, parts)


def test_disconnected_openings_are_checked_individually():
    mask = np.zeros((192, 320), np.uint8)
    for x in (24, 188):
        cv2.rectangle(mask, (x, 12), (x+104, 172), 1, -1)
        cv2.rectangle(mask, (x+24, 36), (x+76, 142), 0, -1)
    obs = layout_fit.Observation(mask.astype(bool))
    sides = np.asarray([[[.04, .01], [.44, .98]], [[.54, .01], [.94, .98]]])
    openings = layout_fit.openings(obs, polygons=sides)
    assert len(openings) == 2 and all(item["enclosed"] for item in openings)
    assert any(not item["enclosed"] for item in layout_fit.openings(obs, polygons=sides[:1]))
    occupied = obs.mask.copy()
    occupied[:, :obs.w // 2] |= obs.voids[:, :obs.w // 2]
    partial = obs.coverage(occupied)
    assert partial["voidCovered"] < .55 and partial["worstOpening"] == 1.
    assert layout_fit.gap_blocked(obs, partial)
    assert not layout_fit.gap_blocked(obs, obs.coverage(obs.mask))


def test_near_limit_display_never_rounds_a_rejection_to_equality():
    assert bo.percentage(.7771) == "77.71%"
    assert bo.percentage(.779999) == "<78.00%"
    assert bo.percentage(.78) == "78.00%"


def test_reprojection_corrects_a_shifted_frame_when_lens_only_fit_cannot(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import drawing_hull

    with run_context(FakeStore(tmp_path)) as ctx:
        state, sheet = aperture_state(tmp_path, monkeypatch, ctx)
        placement = state["components"]["shape"]["placements"][0]
        placement["centerYUp"][1] = .4
        camera = bo.estimate_camera(None)
        camera["target"] = [0., .4, 0.]
        corners = bo.project_boxes(camera, [placement])[0]
        placement["imageBox"] = [*corners.min(0), *corners.max(0)]
        placement["centerYUp"][0] = .12
        # Both camera-only estimates remain at the recorded perspective.
        # The joint solve and full-resolution hull projections run normally.
        monkeypatch.setattr(bo, "estimate_camera", lambda *_: deepcopy(camera))
        monkeypatch.setattr(drawing_hull, "_fit_camera", lambda *_: deepcopy(camera))
        state.update(bo.blockout(state))
        state["sheets"] = _approved(state, sheet)
        state["modulePlan"] = {"order": state["order"]}
        block = state["blockout"]
        obs = layout_fit.Observation(drawing_hull._original(state, camera, block))
        block["layout"] = {"selected": "plan", "after": obs.measure(camera, bo.placements_of(state))[0],
                           "focus": [placement["id"]]}
        original = deepcopy(placement)
        final = bo.blockout(state)
        checked = final["blockout"]
        old = checked["cameraFit"]["beforeHull"]
        assert old["iou"] < bo.THRESHOLDS["IOU_PASS"] < checked["iou"]
        assert checked["hull"]["boundaryPx"] < old["boundaryPx"]
        assert checked["passed"] and not sheets.pending_sheets({**state, **final})
        assert checked["layout"]["placementFit"]["scaled"] == []
        assert checked["layout"]["placementFit"]["original"]["shape"]["placements"] == [original]
        assert placement == original and final["components"]["shape"]["placements"][0]["sizeYUp"] == original["sizeYUp"]
        assert all(a["placementFit"] for a in bo.review_blockout({**state, **final})["data"]["outline"]["attempts"])
        for locked in ({**state, "cameraHint": camera}, {**state, "blockout": {
                **block, "layout": {**block["layout"], "selected": "manual"}}}):
            result = bo.blockout(locked)
            assert not result["blockout"]["passed"] and "components" not in result


def test_jointly_calibrated_drawings_preserve_the_local_issue_for_the_mesh(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import assemble

    with run_context(FakeStore(tmp_path)) as ctx:
        state, sheet = aperture_state(tmp_path, monkeypatch, ctx)
        state.update(bo.blockout(state))
        state["sheets"] = _approved(state, sheet)
        measured = bo.blockout(state)
        block = measured["blockout"]
        block["layout"].update(placementFit={"scaled": []}, focus=["placement"])
        block.update(passed=False, issues=["partially obscured"])
        state.update(measured, history=[{"node": "blockout", "passed": False}])
        assert bo.judge_blockout(state) == {"action": "fallback"}
        assert bo.review_blockout(state)["data"]["outline"]["pendingGeometry"]
        assert bo.apply_blockout(state, bo.judge_blockout(state))["history"][0]["decision"] == "verify_geometry"
        with pytest.raises(Problem, match="轮廓复测尚未完成"):
            assemble.highpoly(state)
        block["hull"]["drawings"] = {}
        with pytest.raises(Problem, match="轮廓复测尚未完成"):
            assemble.join(state)
        block["layout"]["blockers"] = ["the opening is blocked"]
        assert not bo.review_blockout(state)["data"]["outline"]["pendingGeometry"]
        assert bo.judge_blockout(state) == {"action": "replan"}
        with pytest.raises(Problem, match="粗模校正无效"):
            bo.apply_blockout(state, {"action": "fallback"})
