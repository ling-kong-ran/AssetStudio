"""Explicit technical revisions retain the original modelling source and audit both mesh and drawing again."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from _workflow_model3d_helpers import FakeStore, answered, mock_materials, reviewed_sheet, run_context
from core_daemon import solid_surfaces
from core_daemon.store import Problem, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import assemble, assembly_review, inspection, module_build as worker
from core_daemon.workflow.model3d import part_views, plan, seam_repair, surface


@pytest.fixture
def returned(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    size = [.75, .62, .8]
    component = {"id": "one", "assembly": "unit", "description": "path", "details": ["bend"],
                 "placements": [{"id": "one_1", "sizeYUp": size, "centerYUp": [0., 0., 0.]}]}
    sheet = reviewed_sheet(tmp_path, component)
    palette = solid_surfaces.validate_palette({"wall": ["667788", 0.3, 0.25]})
    recipe = {
        "constructionVersion": 15, "purpose": "highpoly", "density": 1024, "tileSize": 128,
        "solids": [["sweep", "wall", [[-40, 0, -45], [-40, 0, 20], [10, 15, 20], [30, 42, 40]], 4, 4,
                    {"up": [0, 1, 0], "n": 12, "bendRadius": 15}]],
        "size": size, "palette": palette,
    }
    member = {"component": component, "sheet": sheet}
    root = {"inputKind": "concept", "assetType": "rigid_assembly", "order": ["one"], "conceptPath": None,
            "components": {"one": component}, "sheets": {"one": sheet}, "platform": "pc",
            "modulePlan": {"reviewMode": assembly_review.MODE, "palette": palette, "titles": {"unit": "piece"}},
            "interfaces": {"ok": True}}
    comparisons = []

    def inspect(ctx, instruction, validate, *, files, **kwargs):
        assert kwargs.get("review") and "comparison.png" in files
        comparisons.append(files["comparison.png"])
        return answered(validate({"views": {v: {"status": "match", "note": "checked"} for v in part_views.VIEWS}}))

    monkeypatch.setattr(part_views.ai, "ask", inspect)
    with run_context(FakeStore(tmp_path)) as ctx:
        part = worker._compile_stage({"members": {"one": member}, "round": 1}, "maps", {"one": recipe})["drafts"]["one"]
        report = worker._check_member("one", part, member, "pc")
        assert report["ok"] and report["metrics"]["uv"]["flatVisibleSeamPct"] > 15
        # Before version 4 that share of seams refused the mesh. Such a record can still be repaired.
        report.update(ok=False, failedMetrics=[["uv", "seam_placement"]], issues=["uv: seam_placement"],
                      faults=[surface.fault("module", "uv: seam_placement", "shape")])
        part["checks"] = report
        part["viewReview"] = {**part_views.inspect(ctx, {**member, "part": part}), "binding": sheet["binding"]}
        root["built"] = {"one": part}
        items = surface._checklist(member)
        review = worker._reviews({"members": {"one": {"features": "Y", "visualPass": True, "score": 9, "issues": []}}}, {"one": items})
        verdict = {"accept": True, "issues": [], "missing": [], "memberReviews": review}
        root.update(built=assembly_review.apply(root, verdict), verdict=verdict)
        assert not verdict["accept"]
        yield root, ctx, comparisons


def _job(root):
    decision = assemble.judge_highpoly(root)
    assert decision == {"action": "revise", "selectedParts": ["one"]}
    update = assemble.apply_highpoly(root, {**decision, "sourceChannel": "autopilot"})
    assert update["buildFromByPart"] == {"one": "uv"}
    job, = plan.part_children({**root, **update})
    assert job["required"] and job["input"]["members"]["one"]["assemblyRevision"] == 1
    return job["input"], update


def test_uv_only_repair_replays_the_same_source_and_returns_to_real_review(returned, monkeypatch):
    root, _, comparisons = returned
    part = root["built"]["one"]
    original = deepcopy(part)
    source = inspection.read_recipe("one", part, with_model=True)
    state, update = _job(root)
    for step in (worker.module_shape, worker.module_maps, worker.module_check, worker.module_review):
        state.update(step(state))
    assert not state.get("palettePatch") and len(comparisons) == 1
    revised = worker.module_output(state)["parts"]["one"]
    evidence = revised["uvRepair"]
    assert evidence == {"sourceSha256": original["sha256"], "sourceConstructionSha256": original["constructionSha256"],
                        "fromVersion": 15, "version": 16, "candidateSha256": revised["sha256"]}
    assert part == original and revised["sha256"] != part["sha256"]
    assert revised["checks"]["ok"] and revised["review"]["pending"] and "viewReview" not in revised
    assert inspection.read_recipe("one", revised, with_model=True) == {**source, "constructionVersion": 16}
    assert inspection.read_recipe("one", part, with_model=True) == source
    assert list(assembly_review.requested({**root, "built": {"one": revised}}, {})[0]) == ["one"]
    monkeypatch.setattr(gates, "wait_children", lambda specs: [{"key": "unit", "status": "completed",
                                                              "output": worker.module_output(state)}])
    next_state = {**root, **update}
    next_state.update(plan.wait_parts(next_state))
    assert next_state["viewBatch"] == ["one"] and not next_state.get("earlyViews")
    with pytest.raises(Problem):
        part_views.require_complete(next_state)
    monkeypatch.setattr(gates, "wait_children", lambda specs: [{"key": "one", "status": "completed",
                                                              "output": part_views.compare_views(specs[0]["input"])["report"]}])
    next_state.update(part_views.wait_views(next_state))
    current = next_state["built"]["one"]
    assert current["viewReview"]["modelSha256"] == revised["sha256"]
    assert len(comparisons) == 2 and comparisons[0] != comparisons[1]
    part_views.require_complete(next_state)


def test_only_one_structured_technical_finding_can_select_uv_only(returned):
    root, _, _ = returned
    _job(root)
    decision = {"action": "revise", "selectedParts": ["one"]}
    part = root["built"]["one"]
    verdict = root["verdict"]
    for update in [
        {"inputKind": "edit"}, {"verdict": {**verdict, "missing": ["one"]}},
        {"verdict": {**verdict, "mediaReview": {"decision": "revise"}}},
        {"verdict": {**verdict, "issues": [{**verdict["issues"][0], "source": "other"}]}},
        {"verdict": {**verdict, "issues": [*verdict["issues"], {"componentId": "one", "from": "placement", "what": "fit"}]}},
        *({"built": {"one": {**part, **change}}} for change in [
            {"accepted": True}, {"checkHistory": [{"accepted": True}]}, {"viewReview": {}},
            {"checks": {**part["checks"], "failedMetrics": [["topology", "other"]]}},
            {"checks": {**part["checks"], "source": {"version": 2}}},
            {"review": {**part["review"], "pending": True}},
            {"review": {**part["review"], "checklist": [{**part["review"]["checklist"][0], "present": "unsure"}]}},
        ]),
    ]:
        assert assemble.apply_highpoly({**root, **update}, decision)["buildFromByPart"] == {"one": "shape"}
    for change in [{"note": "Please change the dimensions."}, {"viewportSnips": ["frame.png"]}]:
        assert assemble.apply_highpoly(root, {**decision, **change})["buildFromByPart"] == {"one": "shape"}
    # No text match: arbitrary display phrasing does not change a measured fact.
    verdict["issues"][0]["what"] = "localized note"
    _job(root)


def test_repair_never_guesses_when_the_archived_source_and_bytes_do_not_replay(returned, monkeypatch):
    root, ctx, _ = returned
    state, _ = _job(root)
    part = state["members"]["one"]["previous"]
    path = Path(part["constructionPath"])
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    with pytest.raises(Problem):
        seam_repair.candidates(ctx, state, ["one"])
    path.write_bytes(original)
    assert file_digest(path) == part["constructionSha256"]
    for change in [{"geometrySha256": "locked"}, {"constructionVersion": 16}, {"size": [.1, .2, .4]}]:
        path.write_text(json.dumps({**json.loads(original), **change}), encoding="utf-8")
        part["constructionSha256"] = part["checks"]["source"]["constructionSha256"] = file_digest(path)
        assert seam_repair.candidates(ctx, state, ["one"]) == ({}, {})
    path.write_bytes(original)
    part["constructionSha256"] = part["checks"]["source"]["constructionSha256"] = file_digest(path)
    state.update(worker.module_shape(state))
    state["drafts"]["one"]["uvRepair"]["candidateSha256"] = "wrong revision"
    with pytest.raises(Problem):
        worker.module_maps(state)


def test_an_older_refusal_for_seams_alone_is_measured_again_on_its_own_bytes(returned):
    root, ctx, _ = returned
    part = root["built"]["one"]
    old = part["checks"]
    old.pop("failedMetrics")
    old["source"]["version"] = 2
    renewed = worker.renew_checks(root, ctx)
    assert renewed["one"]["checks"]["ok"] and renewed["one"]["checks"]["failedMetrics"] == []
    assert renewed["one"]["checkHistory"][0]["checks"] == old and renewed["one"]["review"]["pending"]
    assert not worker.renew_checks({**root, "built": renewed}, ctx)
    old["source"]["modelSha256"] = "old revision"
    assert not worker.renew_checks(root, ctx)
