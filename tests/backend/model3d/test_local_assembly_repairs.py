"""Executable edits belong to one selected construction, camera board and round."""
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, answered, reviewed_sheet, run_context
from core_daemon import solid_surfaces
from core_daemon.store import Problem, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import assembly_review, inspection, module_build, part_tasks, part_views, plan


def _reviewed(root, ctx, *, dependent=False):
    concept = root / "concept.png"
    Image.new("RGB", (64, 64)).save(concept)
    palette = solid_surfaces.validate_palette({"tile": ["6688aa", .5, .2]})
    components = {
        cid: {"id": cid, "assembly": "unit", "material": "tile", "details": [], "label": cid,
              "placements": [{"id": cid, "centerYUp": [2 * i, 0, 0], "sizeYUp": [1, 1, 1]}]}
        for i, cid in enumerate(("left", "right"))
    }
    if dependent:
        components["right"]["dependsOn"] = ["left"]
    sheets = {k: reviewed_sheet(root, item, file_digest(concept)) for k, item in components.items()}
    recipes = {
        cid: {"purpose": "highpoly", "constructionVersion": 13, "density": 768, "tileSize": 64,
              "palette": palette, "size": [1, 1, 1], "resolutions": {"1": 0},
              "solids": [["box", "tile", -25, 0, 0, 30, 35 + i, 50], ["box", "tile", 25, 0, 0, 35, 80, 30]]}
        for i, cid in enumerate(components)
    }
    members = {cid: {"component": item} for cid, item in components.items()}
    built = module_build._compile_stage({"members": members, "round": 1}, "maps", recipes)["drafts"]
    for cid, part in built.items():
        sheet = sheets[cid]
        board = root / f"{cid}.png"
        Image.new("RGB", (64, 32)).save(board)
        views = {v: {"status": "match", "note": "visible"} for v in part_views.VIEWS}
        part["viewReview"] = {
            **part_views.verdict({"views": views}), "componentId": cid, "modelSha256": part["sha256"],
            "sheetSha256": sheet["sha256"], "binding": sheet["binding"], "studio": {"checked": True},
            "comparison": str(board), "comparisonSha256": file_digest(board),
        }
        part["checks"] = {"ok": True, "source": module_build._check_source(part)}
    state = {
        "inputKind": "concept", "assetType": "rigid_assembly", "order": list(components), "components": components,
        "modulePlan": {"palette": palette, "titles": {"unit": "Unit"}, "style": "test"},
        "conceptPath": str(concept), "sheets": sheets, "built": built, "rebuild": list(components),
        "reviewRound": 2, "reviewRevisions": True, "buildFromByPart": dict.fromkeys(components, "shape"),
        "buildFeedback": {cid: f"change {cid}" for cid in components},
    }
    sources = assembly_review.editable_shapes(state, {}, ctx)
    raw = {"shapePatches": {cid: {"edit": {"0": {"h": 61 + i}}} for i, cid in enumerate(components)}}
    verdict = {"issues": [{"componentId": cid, "from": "shape"} for cid in components], "missing": []}
    proposals = assembly_review.shape_proposals(raw, verdict, sources)
    state["history"] = [{"node": "highpoly", "decision": "revise", "rebuild": list(components),
                         "shapePatches": {k: {**p, "request": state["buildFeedback"][k]} for k, p in proposals.items()}}]
    return state


def _worker(state):
    work, queue, active = part_views.dispatch(state)
    child, = plan.part_children(work, active)
    return child["input"], queue


def test_local_edits_keep_sampling_and_require_new_camera_evidence(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        old = deepcopy(state)
        child, queue = _worker(state)
        assert not queue
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("unnecessary redesign"))
        child.update(module_build.module_shape(child))
        changed = module_build.module_maps(child)["drafts"]
        for i, (cid, part) in enumerate(changed.items()):
            prior = state["built"][cid]
            assert part["sha256"] != prior["sha256"] and "viewReview" not in part
            expected = inspection.read_recipe(cid, prior, with_model=True)
            expected["solids"][0][6] = 61 + i
            assert expected == inspection.read_recipe(cid, part, with_model=True)
            assert not part_views.trusted(cid, state["sheets"][cid], {**part, "viewReview": prior["viewReview"]})
        assert state == old
        with pytest.raises(Problem):
            part_views.require_complete({**state, "built": changed})


def test_delayed_edit_survives_queue_but_cannot_be_used_on_another_component_or_round(tmp_path):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx, dependent=True)
        first, waiting = _worker(state)
        assert list(first["members"]) == ["left"] and list(waiting) == ["right"]
        assert waiting["right"]["assemblyPatch"]["componentId"] == "right"
        second, remaining = _worker({**state, "workQueue": waiting, "rebuild": ["right"], "history": []})
        assert not remaining and list(second["members"]) == ["right"]
        assert module_build.module_shape(second)["round"] == 1
        row = second["members"]["right"]
        for change in ({"componentId": "left"}, {"assemblyRevision": 1}, {"request": "other"},
                       {"modelSha256": "another model"}, {"shapeSourceSha256": "another recipe"}):
            broken = {**row, "assemblyPatch": {**row["assemblyPatch"], **change}}
            with pytest.raises(Problem):
                module_build.module_shape({**second, "members": {"right": broken}})
        with pytest.raises(Problem):
            part_views.dispatch({**state, "buildFeedback": {"left": "replacement"}})


@pytest.mark.parametrize("file", ["glbPath", "constructionPath", "comparison", "sheet"])
def test_modified_files_stop_execution_before_design(tmp_path, monkeypatch, file):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        worker, _ = _worker(state)
        row = worker["members"]["left"]
        path = row["sheet"]["path"] if file == "sheet" else row["comparison"] if file == "comparison" else row["previous"][file]
        Path(path).write_bytes(b"changed")
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("invalid source reached design"))
        with pytest.raises(Problem):
            module_build.module_shape(worker)


def test_incomplete_group_only_sends_unresolved_operations_for_design(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        del state["history"][0]["shapePatches"]["right"]
        worker, _ = _worker(state)
        calls = []

        def ask(ctx, text, check, *, files, **kwargs):
            calls.append(text)
            assert "change right" in text and "change left" not in text
            assert "comparison_left.png" not in files and "views_left.png" not in files
            return answered(check({"patches": {"right": {"edit": {"0": {"d": 44}}}}}))

        monkeypatch.setattr(module_build.ai, "ask", ask)
        result = module_build.module_shape(worker)["drafts"]
        assert len(calls) == 1
        assert inspection.read_recipe("left", result["left"])["solids"][0][6] == 61
        assert inspection.read_recipe("right", result["right"])["solids"][0][7] == 44


def test_follow_up_camera_correction_is_not_the_previous_assembly_request(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state.update(workQueue={}, independentWorkers=True)
        for cid, prior in state["built"].items():
            report = prior["viewReview"]
            report["views"]["top"] = {"status": "change", "note": "new finish", "fix": "mat"}
            report.update(part_views.verdict(report))
            patch = {"palettePatch": {"tile": {"roughness": .28}}, "finishScope": "shared"}
            part_views._finish_proposal(patch, part_views._editable_finishes({}, prior, None), report, None)
            state["workQueue"][cid] = part_views._correction(state, cid, report, report["faults"])
        worker, remaining = _worker(state)
        assert not remaining and set(worker["members"]) == {"left", "right"}
        assert all("assemblyPatch" not in row and row["assemblyRevision"] == 2 for row in worker["members"].values())
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("repeated finish design"))
        worker.update(module_build.module_shape(worker))
        new = module_build.module_maps(worker)["drafts"]
        for cid, part in new.items():
            assert part["geometrySourceSha256"] == state["built"][cid]["sha256"]
            assert part["materials"]["palette"]["tile"][1] == .28
            assert "viewReview" not in part


@pytest.mark.parametrize("production,approved,keep", [(False, True, True), (True, True, False), (False, False, False)])
def test_layout_replan_distinguishes_mount_from_production(tmp_path, production, approved, keep):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx, dependent=production)
        state["components"]["right"]["mountOn"] = ["left"]
        state["sheets"]["right"] = sheet = reviewed_sheet(
            tmp_path, state["components"]["right"], file_digest(Path(state["conceptPath"])))
        part = state["built"]["right"]
        part["viewReview"].update(sheetSha256=sheet["sha256"], binding=sheet["binding"])
        if not approved:
            part.pop("viewReview")
        current = deepcopy(state["components"])
        current["left"]["placements"][0]["sizeYUp"][2] = 2
        drawings, invalid = plan.invalidated(state, current, state["modulePlan"])
        assert set(drawings) == {"left"} and "left" in invalid
        assert ("right" not in invalid) == keep
        assert set(plan.invalidated(state, current, state["modulePlan"], new_concept=True)[1]) == {"left", "right"}


def test_local_board_cannot_change_an_approved_peer_using_the_same_finish(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import shared_finishes

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        prior = state["built"]["left"]
        report = prior["viewReview"]
        report["views"]["top"] = {"status": "change", "note": "new finish", "fix": "mat"}
        report.update(part_views.verdict(report))
        patch = {"palettePatch": {"tile": {"roughness": .28}}}
        editable = part_views._editable_finishes({}, prior, None)
        for bad in (patch, {**patch, "finishScope": "unknown"}, {"finishScope": "local"}):
            with pytest.raises(ValueError, match="finishScope"):
                part_views._finish_proposal(bad, editable, report, None)
        part_views._finish_proposal({**patch, "finishScope": "local"}, editable, report, None)
        state.update(workQueue={"left": part_views._correction(state, "left", report, report["faults"])},
                     independentWorkers=True, rebuild=["left"])
        worker, remaining = _worker(state)
        assert not remaining
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("redundant arbitration"))
        worker.update(module_build.module_shape(worker))
        built = module_build.module_maps(worker)["drafts"]
        palette, values, bindings = shared_finishes.publish(
            ctx, state, built, {"left": worker["palettePatch"]}, worker["members"])
        local = bindings["left"]["tile"]
        assert set(values) == {local} and palette[local][1] == .28 and palette["tile"][1] == .5
        assert plan._sync_sibling_palettes({**state, "finishBindings": bindings}, built, palette, set(values)) == {"left"}
        assert built["left"]["finishIds"] == [local]
        assert built["left"]["geometrySourceSha256"] == prior["sha256"]
        assert "viewReview" not in built["left"] and "right" not in built
        assert part_views.trusted("right", state["sheets"]["right"], state["built"]["right"])


def test_synchronized_finish_invalidates_a_waiting_geometry_proposal_without_losing_the_request(tmp_path):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx, dependent=True)
        _, waiting = _worker(state)
        source = state["built"]["right"]
        recipe = inspection.read_recipe("right", source, with_model=True)
        palette, _ = solid_surfaces.apply_palette_patch(recipe["palette"], {"tile": {"roughness": .28}})
        member = {"start": "mat", "component": state["components"]["right"], "previous": source}
        changed = module_build._compile_stage({"members": {"right": member}, "round": 1},
                                              "maps", {"right": {**recipe, "palette": palette}})["drafts"]
        assert changed["right"]["geometrySourceSha256"] == source["sha256"]
        stale = deepcopy(waiting)
        stale["right"]["assemblyPatch"]["modelSha256"] = "wrong"
        with pytest.raises(Problem):
            part_views.offer_recheck(state, stale, changed, {"right"}, palette)
        part_views.offer_recheck(state, waiting, changed, {"right"}, palette)
        assert waiting == {"right": {"request": "change right", "stage": "shape"}}
        assert ctx.doubts[-1]["componentId"] == "right"


def test_a_reproduced_prerequisite_retires_only_its_implied_fit_after_inspection(tmp_path):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx, dependent=True)
        source = state["built"]["left"]
        queue = {"right": {**part_views._dependent(), "fitInputs": {"left": source["sha256"]}}}
        part_views._fulfill(state, queue, set())
        assert "right" in queue
        changed = deepcopy(queue)
        changed["right"]["request"] = "separate correction"
        part_views._fulfill(state, changed, {"left"})
        assert "right" in changed
        part_views._fulfill(state, queue, {"left"})
        assert not queue


def test_initial_assembly_wave_does_not_repeat_a_pending_leaf_review():
    initial = {"reviewRevisions": True, "buildFromByPart": {"a": "shape"},
               "order": ["a", "b"], "components": {"a": {}, "b": {}},
               "built": {"b": {"sha256": "v1", "viewReview": {"passed": True}, "checks": {"ok": True}}}}
    changed = {"b": {"sha256": "v2", "geometrySourceSha256": "v1", "checks": {"ok": True}}}
    evidence = {"b": {"modelSha256": "v2", "previousSha256": "v1", "componentId": "b"}}
    assert part_tasks.review_batch(initial, changed, ["a"], {}, {"b"}, dict(evidence)) == (["a"], evidence)
    challenged = {**initial, "assemblyFindings": {"b": ["explicit finding"]}}
    assert part_tasks.review_batch(challenged, changed, ["a"], {}, {"b"}, dict(evidence)) == (["a", "b"], {})


def test_a_queued_geometry_edit_is_checked_on_its_result_instead_of_an_intermediate_repaint():
    queue = {"b": {"stage": "shape", "request": "local operation"}}
    initial = {"order": ["a", "b", "c"], "components": {"a": {}, "b": {"dependsOn": ["a"]}, "c": {}},
               "assemblyFindings": {"b": ["local operation"]},
               "built": {"b": {"sha256": "v1", "viewReview": {"passed": True}, "checks": {"ok": True}}}}
    changed = {"b": {"sha256": "v2", "geometrySourceSha256": "v1", "checks": {"ok": True}}}
    evidence = {"b": {"modelSha256": "v2", "previousSha256": "v1", "componentId": "b"}}
    assert part_tasks.review_batch(initial, changed, ["a"], queue, {"b"}, dict(evidence)) == (["a"], evidence)
    pending = {**initial, "built": changed, "deferredViews": evidence}
    assert part_tasks.review_batch(pending, {}, ["c"], queue, set(), {}) == (["c"], evidence)
    assert part_tasks.review_batch(pending, {"b": {"sha256": "v3"}}, ["b"], {}, set(), {}) == (["b"], {})
    with_consumer = {**initial, "components": {**initial["components"], "c": {"dependsOn": ["b"]}}}
    assert part_tasks.review_batch(with_consumer, changed, ["a"], queue, {"b"}, dict(evidence)) == (["a", "b"], {})


def test_intermediate_prerequisite_rejection_keeps_the_pending_shape_request(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx, dependent=True)
        part = state["built"]["left"]
        pair = {"componentId": "left", "modelSha256": part["sha256"]}
        state.update(viewBatch=["left"], workQueue={"left": {"stage": "shape", "request": "pending geometry"}},
                     finishComparisons={"left": pair})
        report = deepcopy(part.pop("viewReview"))
        report["views"]["right"] = {"status": "change", "note": "new reflection", "fix": "mat"}
        report.update(part_views.verdict(report), finishComparison=pair,
                      lightingPair={"path": report["comparison"], "sha256": report["comparisonSha256"]})
        monkeypatch.setattr(gates, "wait_children", lambda jobs: [{"key": "left", "output": report}])
        job = part_views.wait_views(state)["workQueue"]["left"]
        assert job == {"stage": "shape", "request": "pending geometry\nright (mat): new reflection"}
