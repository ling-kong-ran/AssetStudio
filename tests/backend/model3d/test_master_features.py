"""Master handover needs positive, attributable evidence for each feature in addition to all camera rows."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, answered, apertured_mesh, mock_materials, reviewed_sheet, run_context
from joint_fixtures import box, write_glb
from core_daemon.store import Problem, file_digest
from core_daemon.workflow.model3d import assemble, master_features, part_views, surface, surface_map


@pytest.fixture
def master(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    mesh = apertured_mesh(tmp_path)
    cid = "component"
    comp = {"id": cid, "details": ["a cutout", "a second detail"], "material": "metal", "placements": [
        {"id": "piece", "sizeYUp": [1., .8, .12], "centerYUp": [0., .4, 0.]}]}
    sheet = reviewed_sheet(tmp_path, comp)
    checks = surface._checklist({"component": comp})
    checklist = [{**i, "present": "yes" if i["id"] == "d1" else "unsure", "note": "first visible"} for i in checks]
    digest = file_digest(mesh)
    part = {"glbPath": str(mesh), "sha256": digest, "checks": {"ok": True},
            "review": {"accept": True, "score": 8, "sha256": digest, "checklist": checklist}}
    state = {"masterOnly": True, "order": [cid], "components": {cid: comp}, "sheets": {cid: sheet},
             "built": {cid: part}, "assembly": {"glbPath": str(mesh)}, "interfaces": {"ok": True},
             "passed": True, "renders": {name: sheet["path"] for name in assemble.ANGLES}}
    bound = assemble._review_inputs(state)
    state["assembly"]["reviewInputs"] = bound
    state["verdict"] = {"accept": True, "score": 8, "reviewInputs": bound, "counts": {cid: 1}, "mediaReview": {"decision": "accept"}}
    given = part_views._assignment(state, cid)
    assert [i["id"] for i in given["requiredFeatures"]] == ["d2", "m1"]
    assert part_views._assignment({**state, "masterOnly": False}, cid)["requiredFeatures"] == given["requiredFeatures"]
    reply = {"views": {k: {"status": "match", "note": "verified from this camera"} for k in part_views.VIEWS},
             "features": [{"id": key, "view": "right", "status": "match", "note": "visible"} for key in ("m1", "d2")]}
    calls, supplement = [], []

    def review(_ctx, text, check, *, files, review, **kw):
        assert review and files["comparison.png"].is_file()
        calls.append(files)
        if supplement and any(k.startswith("detail_") for k in files):
            assert f"detail_{supplement[0]['id']}.png" in files and "detail_m1.png" not in files
            assert 'Return only {"features"' in text
            return answered(check({"features": supplement}))
        return answered(check(reply))
    monkeypatch.setattr(part_views.ai, "ask", review)
    with run_context(FakeStore(tmp_path)) as ctx:
        yield state, ctx, given, calls, reply, supplement


@pytest.mark.parametrize("source", ["in_app", "autopilot"])
def test_game_delivery_rechecks_the_same_evidence_and_does_not_accept_a_replaced_file(master, source):
    from core_daemon.workflow.model3d import deliver_steps

    state, ctx, given, calls, *_ = master
    state["masterOnly"] = False
    part = state["built"]["component"]
    result = part_views.inspect(ctx, given)
    part["viewReview"] = {**result, "binding": given["sheet"]["binding"]}
    state["assembly"]["partViews"] = part_views.require_complete(state, placed=True)
    decision = {"action": "approve", "sourceChannel": source}
    state["verdict"].update(visualPass=True, score=4.5)
    assert assemble.apply_highpoly(state, decision)["passed"] and len(calls) == 1
    part["review"]["visualPass"] = False
    blocked = assemble.apply_highpoly(state, decision)
    assert not blocked["passed"] and blocked["verdict"]["unverifiedParts"] == ["component"]
    part["review"]["visualPass"] = True
    Path(state["assembly"]["glbPath"]).write_bytes(b"later edit")
    with pytest.raises(Problem) as mismatch:
        deliver_steps.arc(state)
    assert mismatch.value.code == "WORKFLOW_MASTER_REVIEW_CHANGED" and len(calls) == 1


def test_fully_observed_items_do_not_pay_for_a_second_review(master):
    state, ctx, given, calls, reply, _ = master
    part = state["built"]["component"]
    result = part_views.inspect(ctx, given)
    assert set(result["featureProof"]["responses"]) == {"m1", "d2"}
    part["viewReview"] = {**result, "binding": given["sheet"]["binding"]}
    assert part_views.require_complete(state)
    assert assemble.reviewed_master(state, part["sha256"])["passed"]
    assert len(calls) == 1
    low = {**state["verdict"], "score": 5.99, "visualPass": True}
    assert assemble.reviewed_master({**state, "verdict": low}, part["sha256"])["passed"]
    rejected = {**state["verdict"], "score": 10, "visualPass": False}
    assert not assemble.reviewed_master({**state, "verdict": rejected}, part["sha256"])["passed"]
    for score in (None, True, 11, "9"):
        changed = {**state, "verdict": {**state["verdict"], "score": score}}
        assert not assemble.reviewed_master(changed, part["sha256"])["passed"]
    del part["viewReview"]["featureProof"]
    summary = assemble.reviewed_master(state, part["sha256"])
    assert not summary["passed"] and summary["parts"][0]["unverifiedFeatures"] == ["d2", "m1"]
    for row in part["review"]["checklist"]:
        row["present"] = "yes"
    assert "requiredFeatures" not in part_views._assignment(state, "component")
    assert assemble.reviewed_master(state, part["sha256"])["passed"]
    part["review"]["sha256"] = "another revision"
    assert not assemble.reviewed_master(state, part["sha256"])["passed"]
    assert len(calls) == 1


@pytest.mark.parametrize("shot", [{"view": "front", "region": [.2, .2, .7, .7]}, {"azimuth": 163, "elevation": -35}])
def test_only_unresolved_features_receive_model_selected_angles_or_closeups(master, shot):
    state, ctx, given, calls, reply, supplement = master
    reply["features"][1].update(status="unclear", note="occluded opening", shot=shot)
    supplement.append({"id": "d2", "view": "detail_d2", "status": "match", "note": "visible on the other side"})
    result = part_views.inspect(ctx, given)
    proof = result["featureProof"]
    assert len(calls) == 2 and proof["responses"]["m1"] == {k: v for k, v in reply["features"][0].items() if k != "id"}
    assert len(proof["shots"]) == 1
    camera = proof["shots"]["d2"]["camera"]
    if "region" in shot:
        original = result["studio"]["cameras"]["front"]
        assert camera["span"] == pytest.approx(.5 * original["span"]) and original["center"] != camera["center"]
        assert camera["eye"] == original["eye"]
    else:
        assert camera["eye"][1] < 0 and camera["eye"][2] < 0
    part = state["built"]["component"]
    part["viewReview"] = {**result, "binding": given["sheet"]["binding"]}
    assert assemble.reviewed_master(state, part["sha256"])["passed"]
    for key, value in (("modelSha256", "new"), ("comparisonSha256", "new"), ("featureProof", {})):
        with pytest.raises(Problem):
            part_views.checked_report("component", given, {**result, key: value})
    changed = deepcopy(result)
    changed["featureProof"]["responses"]["m1"]["note"] = "was replaced"
    with pytest.raises(Problem):
        part_views.checked_report("component", given, changed)
    Path(proof["shots"]["d2"]["path"]).write_bytes(b"changed after review")
    with pytest.raises(Problem):
        assemble.reviewed_master(state, part["sha256"])


@pytest.mark.parametrize("shot", [{"view": "front", "region": [.15, .35, .75, .7]},
                                  {"azimuth": 17, "elevation": 18}])
def test_surface_locator_binds_the_model_and_the_requested_camera(master, shot):
    state, ctx, _, _, reply, supplement = master
    part = state["built"]["component"]
    part["materials"] = {"open": {}}
    part["checks"]["concept"] = {"registration": "extent_only", "unmeasured": {"open": "transparent"}}
    given = part_views._assignment({**state, "masterOnly": False}, "component")
    item, = [row for row in given["requiredFeatures"] if "surface" in row]
    assert item["surface"] == "open"
    key = item["id"]
    assert {row["id"] for row in given["requiredFeatures"]} == {"d2", "m1", key}
    reply["features"].append({"id": key, "view": "front", "status": "unclear", "note": "occluded", "shot": shot})
    supplement.append({"id": key, "view": f"detail_{key}", "status": "match", "note": "visible join"})
    result = part_views.inspect(ctx, given)
    mapped = result["studio"]["surfaceMap"][key]
    assert mapped["node"] == 0 and mapped["material"] == 0 and mapped["pixels"]["front"] > 0
    proof = result["featureProof"]["shots"][key]
    assert proof["projectedPixels"] > 0 and Image.open(proof["path"]).width == 2 * part_views.SIDE
    assert Image.open(result["comparison"]).width == 6 * part_views.SIDE
    assert part_views.checked_report("component", given, result)["passed"]
    readings = surface_map.checked_readings(result)
    data = json.loads(readings.read_text(encoding="utf8"))
    assert data["source"]["mesh"] == part["sha256"]
    assert data["source"]["board"] == file_digest(Path(result["comparison"]))
    assert data["views"]["front"][key]["registeredPixels"] > 0
    assert data["views"]["front"][key]["viewer"]["medianRGB"] == [175, 175, 175]
    previous = {**part, "viewReview": {**result, "binding": given["sheet"]["binding"]}}
    repair = {**given, "previous": previous, "comparison": result["comparison"], "request": "revise the material"}
    files = {}
    assert "surface_readings.json" in surface._paint_evidence(repair, files)
    assert files["surface_readings.json"] == readings and files["comparison.png"] == Path(result["comparison"])
    original = readings.read_bytes()
    readings.write_text("{}", encoding="utf8")
    with pytest.raises(Problem):
        surface._paint_evidence(repair, {})
    readings.write_bytes(original)
    with pytest.raises(Problem):
        part_views.checked_report("component", given, {**result, "studio": {**result["studio"], "cameras": {}}})
    mapped["pixels"]["front"] = 0
    with pytest.raises(Problem):
        part_views.checked_report("component", given, result)


def test_surface_readings_require_frontmost_opaque_ownership_and_foreground():
    locator = surface_map.Locator([{"id": "a", "surface": "a"}, {"id": "b", "surface": "b"}])
    locator.rows["a"]["optical"] = False
    locator.rows["b"]["optical"] = True
    locator.mark("front", np.array([[1, 1, 0, 1], [1, 2, 1, 1]], dtype=np.uint32))
    locator.base_owners["front"] = np.array([[1, 1, 0, 1], [2, 2, 1, 1]])
    viewer = np.full((2, 4, 3), 99, np.uint8)
    base = np.full_like(viewer, 77)
    viewer[:1, :2] = [8, 16, 20]
    base[:1, :2] = [40, 100, 120]
    opaque = np.array([[1, 1, 1, 0], [1, 1, 0, 1]], bool)
    visible = np.array([[1, 1, 1, 1], [1, 1, 1, 0]], bool)
    fit = {"bbox": [0, 0, 4, 2], "scale": 2, "offset": [1, 0]}
    ref = np.zeros((4, 10, 3), np.uint8)
    ref[1, 4] = [21, 42, 63]
    fg = ref.any(axis=2)
    args = ("front", fit, (viewer, opaque, None), (base, visible), (ref, fg))
    result = locator.readings(*args)
    assert set(result) == {"a"}
    row = result["a"]
    assert row["registeredPixels"] == 2 and row["commonPixels"] == 1
    assert row["referenceRegion"]["medianRGB"] == [21, 42, 63]
    assert row["base"]["medianRGB"] == [40, 100, 120] and row["viewer"]["medianRGB"] == [8, 16, 20]
    fg[:] = False
    empty = locator.readings(*args)["a"]
    assert empty["commonPixels"] == 0 and "referenceRegion" not in empty
    fit["offset"] = [20, 0]
    with pytest.raises(ValueError, match="registered panel"):
        locator.readings(*args)


def test_matching_a_hidden_surface_from_the_occluded_angle_is_refused(master, tmp_path, monkeypatch):
    state, ctx, _, _, reply, _ = master
    model = write_glb(tmp_path / "block.glb", {
        "Cover": (box((-.5, -.4, 0), (.5, .4, .06)), (0, 0, 0)),
        "Cover.001": (box((-.4, -.3, -.06), (.4, .3, -.01)), (0, 0, 0))})
    part = state["built"]["component"]
    part.update(glbPath=str(model), sha256=file_digest(model), materials={"Cover": {}, "Cover.001": {}})
    part["checks"]["concept"] = {"parts": {"Cover": {}}, "unmeasured": {"Cover.001": "occluded"}}
    given = part_views._assignment({**state, "masterOnly": False}, "component")
    item, = [row for row in given["requiredFeatures"] if "surface" in row]
    assert item["surface"] == "Cover.001"
    # This is a different GLB. Even the former positive detail needs a fresh observation.
    assert {row["id"] for row in given["requiredFeatures"]} == {"d1", "d2", "m1", item["id"]}
    reply["features"] = [{"id": row["id"], "view": "front", "status": "match", "note": "I saw it"}
                         for row in given["requiredFeatures"]]
    mark = surface_map.Locator.mark
    monkeypatch.setattr(surface_map.Locator, "mark", lambda self, view, ids: mark(
        self, view, ids * 0 if view == "front" else ids))
    with pytest.raises(ValueError, match="no projected samples"):
        part_views.inspect(ctx, given)
    item["surface"] = "cover.001"
    with pytest.raises(Problem):
        part_views.inspect(ctx, given)


@pytest.mark.parametrize("old_surfaces", [False, True])
def test_legacy_proof_rechecks_only_missing_surface_evidence(master, monkeypatch, old_surfaces):
    state, ctx, _, calls, reply, _ = master
    part = state["built"]["component"]
    part["materials"] = {"open": {}}
    part["checks"]["concept"] = {"unmeasured": {"open": "transparent"}}
    given = part_views._assignment(state, "component")
    old = deepcopy(given)
    surface_item = old["requiredFeatures"].pop()
    answer = {"id": surface_item["id"], "view": "front", "status": "match", "note": "visible"}
    if old_surfaces:
        del surface_item["surface"]
        old["requiredFeatures"].append(surface_item)
        reply["features"].append(answer)
    report = part_views.inspect(ctx, old)
    if not old_surfaces:
        reply["features"].append(answer)
    wrong = deepcopy(given)
    wrong["requiredFeatures"][0]["text"] = "new design"
    with pytest.raises(Problem):
        part_views.received_report("component", wrong, report)

    def wait(specs):
        spec, = specs
        assert spec["input"]["part"] == given["part"] and spec["input"]["sheet"] == given["sheet"]
        return [{"key": spec["key"], "status": "completed", "output": part_views.inspect(ctx, spec["input"])}]

    monkeypatch.setattr(part_views.gates, "wait_children", wait)
    result, verdict = part_views.received_report("component", given, report)
    assert len(calls) == 2 and verdict["passed"] and result["studio"]["surfaceMap"]
    assert part_views.received_report("component", given, result)[0] is result
    assert len(calls) == 2


def test_one_feature_discrepancy_blocks_an_otherwise_good_camera_review(master):
    _, ctx, given, _, reply, _ = master
    reply["features"][0].update(status="change", fix="mat", note="reflections differ")
    report = part_views.inspect(ctx, given)
    faults = part_views.checked_report("component", given, report)["faults"]
    assert not report["passed"] and len(faults) == 1 and faults[0]["fix"] == "mat"
    assert "reflections differ" in faults[0]["what"] and faults[0]["view"] == "right"
    with pytest.raises(Problem):
        part_views.checked_report("component", given, {**report, "passed": True})


def test_new_full_feature_proof_cannot_hide_a_rejected_or_stale_checklist(master):
    state, ctx, given, _, reply, _ = master
    part = state["built"]["component"]
    del part["review"]["sha256"]
    all_features = part_views._assignment(state, "component")
    assert {r["id"] for r in all_features["requiredFeatures"]} == {"d1", "d2", "m1"}
    reply["features"].append({"id": "d1", "view": "front", "status": "match", "note": "opening is visible"})
    part["viewReview"] = {**part_views.inspect(ctx, all_features), "binding": given["sheet"]["binding"]}
    assert assemble.reviewed_master(state, part["sha256"])["passed"]
    prior = part["review"]
    for update in ({"accept": False}, {"sha256": "another"}, {"issues": ["still open"]},
                   {"pending": True}, {"checklist": [{**prior["checklist"][0], "present": "no"}]}):
        part["review"] = {**prior, **update}
        assert not assemble.reviewed_master(state, part["sha256"])["passed"]


def test_resumed_view_without_feature_contract_checks_only_the_same_artifact_again(master, monkeypatch):
    state, ctx, given, calls, reply, _ = master
    old = {k: v for k, v in given.items() if k != "requiredFeatures"}
    previous = part_views.inspect(ctx, old)

    def wait(specs):
        spec, = specs
        assert spec["key"] == "features.component" and spec["graph"] == "views"
        assert spec["input"] == {**given, "componentId": "component"}
        return [{"key": spec["key"], "status": "completed", "output": part_views.inspect(ctx, spec["input"])}]

    monkeypatch.setattr(part_views.gates, "wait_children", wait)
    report, findings = part_views.received_report("component", given, previous)
    assert len(calls) == 2 and findings["passed"] and "featureProof" in report and "featureProof" not in previous
    assert part_views.received_report("component", given, report)[0] is report
    assert len(calls) == 2
    reply["views"]["front"].update(status="change", fix="shape")
    failed = part_views.inspect(ctx, old)
    assert not part_views.received_report("component", given, failed)[1]["passed"] and len(calls) == 3
    with pytest.raises(Problem):
        part_views.received_report("component", given, {**previous, "modelSha256": "changed"})
    assert len(calls) == 3
    monkeypatch.setattr(part_views.gates, "wait_children", lambda _: [
        {"key": "features.component", "status": "completed", "output": previous}])
    with pytest.raises(Problem):
        part_views.received_report("component", given, previous)


@pytest.mark.parametrize("invalid", [
    {"id": "m1"}, {"id": "unknown"}, {"view": "another"}, {"status": "change"}, {"note": " "}, {"status": "unclear"},
    {"status": "unclear", "shot": {"view": "front", "region": [0, 0, 1, 1]}},
    {"status": "unclear", "shot": {"view": "right", "region": [.7, .2, .5, .9]}},
    {"status": "unclear", "shot": {"azimuth": True, "elevation": 20}},
    {"status": "unclear", "shot": {"azimuth": -4, "elevation": -91}},
    {"status": "match", "shot": {"azimuth": 12, "elevation": 0}}])
def test_unknown_duplicated_or_unobservable_features_never_pass(invalid):
    raw = {"features": [{"id": key, "view": "front", "note": "observed", "status": "match"} for key in ("d1", "m1")]}
    raw["features"][0].update(invalid)
    with pytest.raises(ValueError):
        master_features.read(raw, [{"id": "d1"}, {"id": "m1"}], part_views.VIEWS, initial=True)


def test_a_closeup_with_no_evidence_does_not_approve_or_rebuild_geometry(master):
    _, ctx, given, calls, reply, supplement = master
    reply["features"][1].update(status="unclear", note="too small", shot={"azimuth": 26, "elevation": 47})
    supplement.append({"id": "d2", "view": "detail_d2", "status": "unclear", "note": "still hidden"})
    with pytest.raises(ValueError, match="still hidden"):
        part_views.inspect(ctx, given)
    assert len(calls) == 2
