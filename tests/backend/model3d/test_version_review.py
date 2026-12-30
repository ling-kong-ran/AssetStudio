"""A review describes these photographs of this model, not its filename or an older grade."""
from types import SimpleNamespace

import pytest

from core_daemon.ai import Repair
from core_daemon.store import Problem, file_digest
from core_daemon.workflow.graphs import model_3d
from core_daemon.workflow.model3d import assemble, assembly_review as review, material_views, variant_review as variants


def _scores(total=5, note="The side catches the light"):
    assessment = {axis: {"view": "viewerPbr", "note": note} for axis in ("score", *review.AXES)}
    assessment["brief"] = {"view": "front", "status": "met", "note": "The request is satisfied"}
    return {"assessment": assessment, "grades": dict.fromkeys(review.AXES, 8), "score": total}


def test_meeting_the_brief_does_not_raise_an_overall_score_or_hide_a_defect():
    evidence = {**_scores(), "visualPass": True, "missing": [], "issues": []}
    views = ["front", "viewerPbr"]
    assert review.assessment(evidence, views)["brief"]["status"] == "met"
    assert review.checked_grades(evidence)["geometry"] == 8
    check = assemble.make_check(["panel"])
    verdict = check({**evidence, "parts": {"panel": {"seen": 1}}})
    assert verdict["score"] == 5 and verdict["accept"]
    assert not check({**evidence, "score": 9, "parts": {"panel": {"seen": 1}},
                      "issues": [{"from": "mat", "componentId": "panel", "what": "visible seam"}]})["accept"]
    verdict["mediaReview"] = {"decision": "accept", "note": "movie passed"}
    reasons = model_3d.unmet_reasons({"masterOnly": True, "masterReview": {"interfacesPassed": True}, "verdict": verdict})
    assert len(reasons) == 1 and "movie passed" not in reasons


@pytest.mark.parametrize(("key", "field", "value"), [
    ("score", "view", "concept"), ("brief", "status", "maybe"), ("materials", "view", "front"),
    ("geometry", "note", " "), ("lighting", "view", "unrendered"),
])
def test_no_evidence_from_wrong_frame_or_invented_answer(key, field, value):
    views = ["front", "viewerPbr"]
    report = _scores()
    report["assessment"][key][field] = value
    with pytest.raises(Repair) as err:
        review.check_assessment(report, views, False, lambda reply: review.assessment(reply, views))
    with pytest.raises(ValueError):
        err.value.check(_scores(10))
    corrected = _scores()["assessment"]
    with pytest.raises(ValueError):
        err.value.check({"assessment": corrected})
    assert err.value.check({"assessment": {key: {field: corrected[key][field]}}}) == corrected


def test_a_missing_note_cannot_rewrite_a_negative_material_vote_or_an_unmet_request():
    raw = _scores()
    data = raw["assessment"]
    data["brief"].update(status="change", note="")
    data["materialChange"] = {"status": "worse", "view": "viewerPbr"}
    data["overallChange"] = {"status": "better", "view": "viewerPbr", "note": "other surfaces match"}
    with pytest.raises(Repair) as err:
        review.check_assessment(raw, ["front", "viewerPbr"], True, lambda reply: reply)
    fill = {"materialChange": {"note": "wider highlight"}, "brief": {"note": "still missing the detail"}}
    with pytest.raises(ValueError):
        err.value.check({"assessment": {**fill, "brief": {"status": "met", "note": "fine"}}})
    repaired = err.value.check({"assessment": fill})
    assert repaired["assessment"]["brief"]["status"] == "change"
    assert repaired["assessment"]["overallChange"] == data["overallChange"]
    assert review.concerns(repaired) == ["wider highlight"]
    assert repaired["score"] == raw["score"] and repaired["grades"] == raw["grades"]


def test_a_technical_tie_does_not_trade_a_visible_regression_for_a_higher_grade():
    old = {"score": 5, "verdict": _scores()}
    current = {"score": 9, "verdict": _scores(9)}
    assessment = current["verdict"]["assessment"]
    for name in review.COMPARISONS:
        assessment[name] = {"view": "viewerPbr", "note": "1 s or 5 s, no change", "status": "equal"}
    review.assessment(current["verdict"], ["front", "viewerPbr"], True)
    assert review.prefer(current, old)
    for name in review.COMPARISONS:
        for status in ("unclear", "worse"):
            assessment[name].update(status=status, note="looks much better")
            assert not review.prefer(current, old)
            # A verified structural fix remains higher priority, but cannot grant a visual pass.
            assert review.prefer({**current, "interfaces": {"ok": True}}, old)
        assessment[name].update(status="better", note="looks worse")
        assert review.prefer(current, old)


def test_a_missing_component_or_changed_opinion_cannot_be_passed_off_as_a_measured_fix():
    before = {"verdict": {**_scores(), "issues": [{"kind": "texture"}]}, "score": 6}
    after = {"verdict": _scores(9), "score": 9}
    note = after["verdict"]["assessment"]
    note["materialChange"] = {"view": "viewerPbr", "status": "worse", "note": "Surface changed"}
    assert not review.prefer(after, before)
    note["materialChange"]["status"] = "equal"
    note["brief"]["status"] = "unclear"
    assert not review.prefer(after, before)
    note["brief"]["status"] = "met"
    after["interfaces"] = {"ok": True}
    after["verdict"]["missing"] = ["side"]
    assert not review.prefer(after, before)
    after["verdict"]["missing"] = []
    assert review.prefer(after, before)


def test_reference_and_camera_must_match_and_previous_render_is_verified(tmp_path):
    image, model = tmp_path / "evidence.png", tmp_path / "before.glb"
    image.write_bytes(b"first evidence")
    model.write_bytes(b"first model")
    bound = {"modelSha256": file_digest(model), "renderSha256": {"viewerPbr": file_digest(image)}}
    earlier = {"referenceSha256": "ref", "camera": {"fov": 7}, "renders": {"viewerPbr": str(image)},
               "assembly": {"reviewInputs": bound, "glbPath": str(model)}, "verdict": {"reviewInputs": bound}}
    current = {"masterOnly": True, "camera": earlier["camera"], "conceptSource": {"sha256": "ref"},
               "renders": {"viewerPbr": "other.png"}, "assembly": {"reviewInputs": {"modelSha256": "changed"}}}
    assert review.baseline(current, earlier) == image
    assert review.baseline({**current, "camera": {"fov": 9}}, earlier) is None
    assert review.baseline({**current, "conceptSource": {"sha256": "other"}}, earlier) is None
    assert review.baseline({**current, "assembly": earlier["assembly"]}, earlier) is None
    image.write_bytes(b"new file in same location")
    with pytest.raises(Problem):
        review.baseline(current, earlier)


def _evidence():
    names = ["conceptCamera", "studioLight", "viewerPbr", *assemble.ANGLES]
    return {"brief": "A folded screen. No revisions at 1s or 3s", "references": {"concept.png": {"src": "drawing"}},
            "versions": {"master": {"assetId": "f"}, "current": {"assetId": "g"}},
            "views": {role: {name: {"src": role + name} for name in names} for role in ("master", "current")}}


def _reply(key, winner):
    vote = {"view": "viewerPbr", "note": "the second one", "closer": winner}
    return {"status": "completed", "key": key, "output": {"A": _scores(5), "B": _scores(7),
            "materials": vote, "overall": {**vote, "closer": "equal"}}}


def test_opposite_orders_are_mapped_by_explicit_roles_and_never_publish_or_transfer_approval():
    evidence = _evidence()
    inputs = [variants._input(evidence, order) for order in variants.ORDERS.values()]
    assert inputs[0]["files"]["A_viewerPbr.png"] == inputs[1]["files"]["B_viewerPbr.png"]
    assert all(set(entry) == {"files", "brief", "views"} for entry in inputs)
    assert inputs[0]["files"]["concept.png"] == inputs[1]["files"]["concept.png"]
    report = variants._combine(evidence, [_reply("reverse", "A"), _reply("forward", "B")])
    assert report["summary"] == {"materials": "current", "overall": "equal"}
    assert [r["current"]["score"] for r in report["rounds"]] == [5, 7]
    output = model_3d.digest({"reviewRunId": "original", "visualReview": report})
    assert set(output) == {"summary", "visualReview"}
    evidence["brief"] = "Changed names do not select the winner"
    assert variants._combine(evidence, [_reply("forward", "B"), _reply("reverse", "B")])["summary"]["materials"] == "disagree"
    with pytest.raises(Problem):
        variants._combine(evidence, [_reply("forward", "A")] * 2)
    with pytest.raises(Problem):
        variants._combine(evidence, [_reply("forward", "A"), {"key": "reverse", "status": "failed"}])
    with pytest.raises(ValueError):
        variants._combine(evidence, [_reply("forward", "none"), _reply("reverse", "A")])
    del evidence["views"]["master"]["right"]
    with pytest.raises(Problem):
        variants._input(evidence, variants.ORDERS["forward"])


def test_version_review_rejects_ambiguous_input_cross_project_and_tampering(tmp_path):
    raw = {"sourceAssetId": "target", "reviewRunId": "from", "cli": "antigravity"}
    assert model_3d.prepare(None, model_3d.prepare(None, raw)) == {**raw, "inputKind": "model"}
    for extra in ({"masterOnly": True}, {"prompt": "other"}, {"sourceAssetId": None}, {"reviewRunId": ""}):
        with pytest.raises(Problem):
            model_3d.prepare(None, {**raw, **extra})
    runtime = SimpleNamespace(_need=lambda _: {"project_id": "foreign"})
    ctx = SimpleNamespace(project_id="mine", runtime=runtime, run_dir=tmp_path)
    with pytest.raises(Problem):
        variants._sources(ctx, raw)
    file = tmp_path / "view.png"
    file.write_bytes(b"view")
    files = {"A_front.png": variants._file(ctx, file)}
    assert variants._checked(ctx, files)["A_front.png"] == file.resolve()
    file.write_bytes(b"other")
    with pytest.raises(Problem):
        variants._checked(ctx, files)


def test_unavailable_light_estimate_is_visible_and_does_not_supply_an_invented_key(monkeypatch):
    from core_daemon.workflow.model3d import studio_light

    def failed(*args):
        raise ValueError("missing samples")

    warnings = []
    monkeypatch.setattr(studio_light, "estimate", failed)
    monkeypatch.setattr(assemble.outline_review, "measured_reference", lambda _: "ref")
    cam = {"azimuthDeg": 0, "elevationDeg": 0, "target": [1, 3, 4]}
    opts = assemble.light_options(SimpleNamespace(doubt=warnings.append), {"camera": cam}, None, True)
    assert "studioKey" not in opts and opts["studioPreview"]
    assert len(warnings) == 1 and "missing samples" in warnings[0]["what"]


def test_off_axis_camera_matches_blender_projection_and_rejects_unregistered_shots():
    cam = {"azimuthDeg": 0, "elevationDeg": 0, "distance": 5, "target": [1, 3, 4],
           "image": {"scale": 1.0, "offset": [.35, .55], "aspect": [12, 8]}}
    pose = material_views.fitted_camera(cam)
    assert pose["center"] == cam["target"] and pose["up"] == [0, 1, 0]
    assert pose["perspective"]["shiftX"] and pose["perspective"]["shiftY"]
    assert material_views.fitted_camera({}) is None
    assert material_views.fitted_camera({**cam, "roll": .1}) is None
