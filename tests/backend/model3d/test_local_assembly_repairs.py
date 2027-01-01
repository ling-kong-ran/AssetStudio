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


def test_review_shows_live_surfaces_and_explicit_lineage_without_rebinding(tmp_path, monkeypatch):
    import json

    palette = {k: ["112233", .7, .1] for k in ("common", "retired", "current", "unused")}
    bound = {"one": {"current"}, "two": {"common"}}
    state = {"components": {cid: {"id": cid} for cid in bound},
             "built": {cid: {"finishIds": sorted(ids)} for cid, ids in bound.items()},
             "history": [{"finishBindings": {"one": {"common": "retired"}}},
                         {"finishBindings": {"one": {"retired": "current"}}}]}
    monkeypatch.setattr(inspection, "bound_finishes", lambda _: bound)
    files = {}
    with run_context(FakeStore(tmp_path)) as ctx:
        active, note = assembly_review._surface_context(state, palette, files, ctx)
        assert set(active) == {"current", "common"}
        assert '"one":{"current":"common"}' in note and '"two":{"common":null}' in note
        assert json.loads(files["assembly_palette.json"].read_text(encoding="utf-8")) == palette
        assert "retired" not in note
        state["history"] = []
        assert '"current":null' in assembly_review._surface_context(state, palette, {}, ctx)[1]
        state["built"]["two"] = None
        assert assembly_review._surface_context(state, palette, {}, ctx) == (palette, "")


def test_fixed_transfer_waits_only_for_writers_to_faces_in_the_verified_recipe(monkeypatch):
    from core_daemon.workflow.model3d import shared_finishes

    previous = {"finishIds": ["copy", "other"]}
    leaf = {"component": {"material": "original"}, "finishAccess": "fixed", "start": "mat",
            "assemblyRevision": 1, "finishTransfer": ["copy"], "previous": previous}
    editor = {"component": {"material": "original"}}
    state = {"independentWorkers": True, "modulePlan": {"reviewMode": assembly_review.MODE}}
    jobs = {cid: {"graph": "module", "input": {"members": {cid: member}}}
            for cid, member in (("consumer", leaf), ("editor", editor))}
    def surfaces(cid, prior):
        assert cid == "consumer" and prior is previous
        return {}, set(prior["finishIds"])

    monkeypatch.setattr(inspection, "finish_recipe", surfaces)
    assert not shared_finishes.pending_reviews(state, jobs)
    editor["component"]["material"] = "other"
    assert shared_finishes.pending_reviews(state, jobs) == {"consumer"}
    editor["component"]["material"] = "original"
    leaf["start"] = "shape"
    assert shared_finishes.pending_reviews(state, jobs) == {"consumer"}


def test_geometry_context_keeps_active_operations_inline_and_verified_sources_available(tmp_path):
    import json

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        previous = state["built"]["left"]
        source, used = inspection.finish_recipe("left", previous)
        palette = {**source["palette"], "unused": ["112233", .6, .1]}
        prior = {"left": source["solids"]}
        original = {"size": source["size"], "solids": source["solids"][:1]}
        task = {"members": {"left": {"finishAccess": "fixed", "start": "shape", "previous": previous}},
                "design": {"palette": palette}}
        assigned = {"left": {"projectionReference": original}}
        files = {}
        current, notice = module_build._shape_context(task, ["left"], assigned, prior, ctx, files)
        assert current.keys() == used and assigned == {"left": {}}
        assert "shape_reference.json" in notice
        assert json.loads(files["shape_reference.json"].read_text(encoding="utf-8")) == {
            "palette": palette, "projectionReference": {"left": original}}
        assert prior["left"] == source["solids"]
        with pytest.raises(Problem):
            module_build._shape_context(task, ["left"], assigned, {"left": original["solids"]}, ctx, {})
        task["members"]["left"]["finishAccess"] = "local"
        assigned["left"]["projectionReference"] = original
        assert module_build._shape_context(task, ["left"], assigned, prior, ctx, {}) == (palette, "")
        assert assigned["left"]["projectionReference"] == original


def test_combined_repairs_bind_the_reviewed_shapes_and_transfer_shared_finishes_once(tmp_path):
    from core_daemon.workflow.model3d import assemble, shared_finishes

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        shot = tmp_path / "concept_lit.png"
        shot.write_bytes(Path(state["conceptPath"]).read_bytes())
        source = state["built"]["left"]
        patch = {"tile": ["335577", .45, .2]}
        state.update(independentWorkers=True, assembly={"glbPath": source["glbPath"]},
                     renders={"conceptCamera": str(shot)}, verdict={
                         "evidence": {"modelSha256": source["sha256"], "referenceSha256": file_digest(shot),
                                      "imageSha256": file_digest(shot)},
                         "palettePatch": patch, "issues": [
                             {"componentId": "left", "from": "shape", "what": "change silhouette"},
                             {"componentId": "left", "from": "mat", "what": "change finish"},
                             {"componentId": "right", "from": "mat", "what": "change gloss"},
                         ]})
        form = {"shapeRepairs": ["left"], "palettePatch": patch}
        action = {"action": "revise", "sourceChannel": "in_app", "formValues": form}
        assemble.validate_highpoly(action, state)
        change = assemble.apply_highpoly(state, action)
        assert change["buildFromByPart"] == {"left": "shape", "right": "mat"}
        assert change["finishTransfers"] == {"right": ["tile"]}
        assert change["assemblyFindings"] == {"left": ["change silhouette"]}
        work, _, ids = part_views.dispatch({**state, **change})
        jobs = plan.part_children(work, ids)
        assert {cid: row["finishAccess"] for job in jobs for cid, row in job["input"]["members"].items()
                } == {"left": "fixed", "right": "fixed"}
        assert not shared_finishes.pending_reviews(work, {job["key"]: job for job in jobs})
        for bad in ({"note": "different assignment"}, {"selectedParts": ["left"]}, {"sourceChannel": "autopilot"},
                    {"formValues": {**form, "shapeRepairs": ["right"]}},
                    {"formValues": {**form, "palettePatch": {"tile": ["ffffff", .4, .1]}}}):
            with pytest.raises(Problem):
                assemble.validate_highpoly({**action, **bad}, state)
        with pytest.raises(Problem):
            part_views.dispatch({**state, **change, "history": [{**change["history"][0], "shapeRepairs": ["right"]}]})
        shot.write_bytes(b"changed")
        with pytest.raises(Problem):
            assemble.apply_highpoly(state, action)


def test_autopilot_tries_explicit_bound_finishes_even_on_selected_parts_then_reviews_them(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import assemble

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state["modulePlan"]["reviewMode"] = assembly_review.MODE
        shot = tmp_path / "concept_lit.png"
        shot.write_bytes(Path(state["conceptPath"]).read_bytes())
        source = state["built"]["left"]
        state.update(independentWorkers=True, reviewRound=0, assembly={"glbPath": source["glbPath"]},
                     renders={"conceptCamera": str(shot)}, verdict={
                         "evidence": {"modelSha256": source["sha256"], "referenceSha256": file_digest(shot),
                                      "imageSha256": file_digest(shot)},
                         "palettePatch": {"tile": {"roughness": .35}},
                         "issues": [{"componentId": "left", "from": "mat", "what": "gloss differs"}]})
        decision = {"action": "revise", "sourceChannel": "autopilot", "selectedParts": ["left"]}
        change = assemble.apply_highpoly(state, decision)
        assert change["finishTransfers"] == {"left": ["tile"], "right": ["tile"]}
        assert change["buildFeedback"] == {} and not change.get("finishLocks")
        work, _, ids = part_views.dispatch({**state, **change})
        jobs = plan.part_children(work, ids)
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("duplicate material design"))
        built = {}
        for job in jobs:
            child = job["input"]
            child.update(module_build.module_shape(child))
            built.update(module_build.module_maps(child)["drafts"])
        assert set(built) == {"left", "right"}
        for cid, part in built.items():
            assert inspection.finish_recipe(cid, part)[0]["palette"]["tile"][1] == .35
            assert part["geometrySourceSha256"] == state["built"][cid]["sha256"]
            assert "viewReview" not in part and part["sha256"] != part["geometrySourceSha256"]
        pairs = part_views.finish_comparisons({**state, **change}, built)
        assert pairs["left"]["surfaceFindings"] == ["gloss differs"]
        assert "surfaceFindings" not in pairs["right"]
        for bad in ({"missing": ["left"]}, {"issues": [{"componentId": "left", "from": "shape", "what": "outline"}]},
                    {"issues": [{"componentId": "left", "from": "mat", "what": "proof", "source": "moduleCheck"}]}):
            other = {**state, "verdict": {**state["verdict"], **bad}}
            assert "left" not in assemble.apply_highpoly(other, decision)["finishTransfers"]
        picked = assemble.apply_highpoly(state, {**decision, "sourceChannel": "in_app"})
        assert not picked["finishTransfers"] and picked["buildFeedback"]["left"]
        shot.write_bytes(b"changed after review")
        with pytest.raises(Problem):
            assemble.apply_highpoly(state, decision)


def test_selected_assembly_findings_do_not_authorize_a_shared_repaint(tmp_path):
    from core_daemon.workflow.model3d import assemble, shared_finishes

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state.update(independentWorkers=True, verdict={"issues": [
            {"componentId": "left", "from": "shape", "what": "change silhouette"},
            {"componentId": "right", "from": "mat", "what": "change gloss"},
        ]})
        action = {"action": "revise", "sourceChannel": "in_app", "selectedParts": ["left", "right"]}
        change = assemble.apply_highpoly(state, action)
        assert change["history"][0]["requestedChanges"] == {}
        assert change["buildFromByPart"] == {"left": "shape", "right": "mat"}
        work, _, ids = part_views.dispatch({**state, **change})
        jobs = plan.part_children(work, ids)
        assert {cid: row["finishAccess"] for job in jobs for cid, row in job["input"]["members"].items()
                } == {"left": "fixed", "right": "local"}
        assert not shared_finishes.pending_reviews(work, {job["key"]: job for job in jobs})
        with pytest.raises(Problem):
            part_views.dispatch({**state, **change, "assemblyFindings": {}})
        written = assemble.apply_highpoly(state, {**action, "note": "replace the finish"})
        assert "repairFinishes" not in written["history"][0]
        assert written["history"][0]["requestedChanges"] == dict.fromkeys(["left", "right"], "replace the finish")


def test_resume_removes_only_selection_generated_notes_when_user_edits_are_excluded(tmp_path):
    from types import SimpleNamespace

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state.update(viewBatch=["left", "right"], viewRequests={"left": "prior finding", "right": "keep"},
                     personRound=2, reviewRound=2, workQueue={})
        decisions = []
        ctx.records = SimpleNamespace(decisions_for=lambda run, node: decisions if (run, node) == (ctx.run_id, "highpoly") else [])
        assert part_views._obsolete_requests(state) == set()
        selection = {"action": "revise", "selectedParts": ["left"], "formValues": {"applyPlacements": True}}
        decisions.append(selection)
        assert part_views._obsolete_requests(state) == {"left"}
        assert not part_views._obsolete_requests({**state, "inputKind": "edit"})
        assert not part_views._obsolete_requests({**state, "viewBatch": ["right"]})
        for detail in ({"note": "keep"}, {"viewportSnips": ["crop"]}, {"formValues": {"frameNotes": [{}]}},
                       {"formValues": {"palettePatch": {"tile": []}}}):
            decisions.append({**selection, **detail})
            assert not part_views._obsolete_requests(state)
            decisions.pop()


@pytest.mark.parametrize("explicit_shared", [False, True])
def test_returned_surface_with_prior_user_notes_keeps_approved_peers(tmp_path, explicit_shared):
    with run_context(FakeStore(tmp_path), max_rework=2) as ctx:
        state = _reviewed(tmp_path, ctx)
        cid = "left"
        report = state["built"][cid]["viewReview"]
        report["views"]["front"] = {"status": "change", "fix": "mat", "note": "visible band"}
        report.update(part_views.verdict(report))
        if explicit_shared:
            report["finishScope"] = "shared"
        state.update(personRound=2, history=[], rebuild=[cid], viewRequests={cid: "check the finish"},
                     independentWorkers=True)
        state["workQueue"] = {cid: part_views._correction(state, cid, report, report["faults"])}
        work, remaining, active = part_views.dispatch(state)
        assert not remaining and active == [cid]
        spec, = plan.part_children(work, active)
        row = spec["input"]["members"][cid]
        assert row["start"] == "mat" and "check the finish" in row["request"]
        assert row.get("finishAccess") == (None if explicit_shared else "local")


def test_isolated_score_needs_exact_features_and_cannot_overrule_the_whole(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import sheets

    def compare(ctx, cid, sheet, part, board, *, measurements, studio):
        Image.new("RGB", (64, 32)).save(board)
        studio.update(transmissionGrid=False, materials={}, coverage={}, cameras={})
        return dict.fromkeys(part_views.VIEWS, 1.0)

    def review(ctx, question, check, *, files, **kwargs):
        assert "componentScore" in question and "concept.png" in files and "comparison.png" in files
        result = {"views": {v: {"status": "match", "note": "visible"} for v in part_views.VIEWS},
                  "features": [{"id": k, "view": "front", "note": "visible", "status": "match"}
                               for k in ("d1", "m1")], "componentScore": 9.5, "visualPass": True}
        with pytest.raises(ValueError, match="componentScore"):
            check({**result, "componentScore": True})
        return answered(check(result))

    with run_context(FakeStore(tmp_path), program="worker") as ctx:
        ctx.models = {"worker": "reviewer"}
        state = _reviewed(tmp_path, ctx)
        state["order"] = ["left"]
        part, sheet = state["built"]["left"], state["sheets"]["left"]
        part.update(review={"pending": True, "mode": assembly_review.MODE})
        sheet.update(draftSource={"sha256": "source"}, drawingMethod="projection")
        monkeypatch.setattr(sheets, "_verify_file", lambda *args: None)
        monkeypatch.setattr(part_views, "checked_sheet", lambda *args: sheet)
        monkeypatch.setattr(part_views, "compare", compare)
        monkeypatch.setattr(part_views.ai, "ask", review)
        given = part_views._assignment(state, "left")
        report = part_views.inspect(ctx, given)
        part["viewReview"] = {**report, "binding": sheet["binding"]}
        files = {}
        assert assembly_review.requested(state, files)[0] == {} and not files
        passed = {"issues": [], "accept": True, "missing": []}
        state["built"] = assembly_review.apply(state, passed)
        assert state["built"]["left"]["review"]["score"] == 9.5
        assert assembly_review.requested(state, {})[0] == {}
        for changes in ({"prompt": "new brief"}, {"viewRequests": {"left": "local change"}},
                        {"finishLocks": {"tile": [1]}}):
            assert list(assembly_review.requested({**state, **changes}, {})[0]) == ["left"]
        for changes in ({"score": 3}, {"score": 9.8}, {"input": "stale"}):
            modified = deepcopy(state)
            modified["built"]["left"]["viewReview"]["prototype"].update(changes)
            assert list(assembly_review.requested(modified, {})[0]) == ["left"]
        issue = {"componentId": "left", "from": "placement", "what": "blocked when assembled"}
        failed = {"issues": [issue], "accept": True, "missing": []}
        rejected = assembly_review.apply(state, failed)
        assert not failed["accept"] and rejected["left"]["review"]["accept"]
        assert assembly_review.requested({**state, "built": rejected}, {})[0] == {}
        shape = {"issues": [{**issue, "from": "shape"}], "accept": True, "missing": []}
        changed = assembly_review.apply(state, shape)
        assert not shape["accept"] and not changed["left"]["review"]["accept"]
        assert list(assembly_review.requested({**state, "built": changed}, {})[0]) == ["left"]
        Path(state["conceptPath"]).write_bytes(b"changed")
        assert list(assembly_review.requested(state, {})[0]) == ["left"]


@pytest.mark.parametrize("board", [False, True])
def test_combined_shape_and_local_finish_keep_peer_bytes_and_require_new_views(tmp_path, monkeypatch, board):
    from core_daemon.workflow.model3d import shared_finishes

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        prior = state["built"]["left"]
        peer = deepcopy(state["built"]["right"])
        state.update(rebuild=["left"], independentWorkers=True)
        patch = {"edit": {"0": {"h": 57}}}
        paint = {"tile": {"roughness": .23}}
        if board:
            review = prior["viewReview"]
            review["views"]["top"] = {"status": "change", "note": "correct contour", "fix": "shape"}
            review["views"]["front"] = {"status": "change", "note": "change finish", "fix": "mat"}
            review.update(part_views.verdict(review))
            reply = {"shapePatch": patch, "palettePatch": paint, "finishScope": "local"}
            editable = part_views._editable_finishes({}, prior, None)
            part_views._finish_proposal(reply, editable, review, None)
            source = {"solids": inspection.read_recipe("left", prior)["solids"], "sha256": prior["constructionSha256"]}
            part_views._shape_proposal(reply, source, review)
            state["workQueue"] = {"left": part_views._correction(state, "left", review, review["faults"])}
        else:
            sources = assembly_review.editable_shapes(state, {}, ctx)
            verdict = {"issues": [{"componentId": "left", "from": k} for k in ("shape", "mat")], "missing": []}
            raw = {"shapePatches": {"left": {**patch, "palettePatch": paint}}}
            proposal = assembly_review.shape_proposals(raw, verdict, sources)["left"]
            action = state["history"][-1]
            action.update(rebuild=["left"], repairFinishes={"left": "local"},
                          shapePatches={"left": {**proposal, "request": state["buildFeedback"]["left"]}})
        child, remaining = _worker(state)
        assert not remaining and child["members"]["left"]["finishAccess"] == "local"
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("unnecessary design or arbitration"))
        child.update(module_build.module_shape(child))
        built = module_build.module_maps(child)["drafts"]
        edited = built["left"]["sha256"]
        palette, values, bindings = shared_finishes.publish(ctx, state, built, {"left": child["palettePatch"]},
                                                             child["members"])
        assert plan._sync_sibling_palettes({**state, "finishBindings": bindings}, built, palette, set(values)) == {"left"}
        draft = built["left"]
        revised, bound = inspection.finish_recipe("left", draft)
        assert draft["geometrySourceSha256"] == edited and edited != prior["sha256"]
        assert revised["solids"][0][6] == 57 and bound == {bindings["left"]["tile"]}
        assert palette[bindings["left"]["tile"]][1] == .23 and palette["tile"][1] == .5
        assert "viewReview" not in draft and "right" not in built
        assert peer == state["built"]["right"] and part_views.trusted("right", state["sheets"]["right"], peer)
        with pytest.raises(Problem):
            part_views.require_complete({**state, "built": {**state["built"], **built}})


def test_shape_repair_cannot_publish_incidental_palette_edits(tmp_path):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state["history"][-1]["repairFinishes"] = dict.fromkeys(state["order"], "fixed")
        child, _ = _worker(state)
        previous = module_build._sources(child, state["order"])
        for row in child["members"].values():
            assert row["finishAccess"] == "fixed"
        with pytest.raises(ValueError, match="fixed"):
            module_build._validate_answer({"palettePatch": {"tile": {"roughness": .65}}}, child,
                                          state["order"], previous)


def test_geometry_and_an_explicit_shared_finish_compile_together_and_stay_bound(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        sources = assembly_review.editable_shapes(state, {}, ctx)
        raw = {"shapePatches": {"left": {"edit": {"0": {"h": 62}}}}}
        verdict = {"issues": [{"componentId": "left", "from": k} for k in ("shape", "mat")], "missing": []}
        for patch in ({}, {"unbound": ["667788", .22, .4]}, state["modulePlan"]["palette"]):
            with pytest.raises(ValueError, match="bound finish"):
                assembly_review.shape_proposals(raw, {**verdict, "palettePatch": patch}, sources)
        palette, changed = solid_surfaces.apply_palette_patch(state["modulePlan"]["palette"],
                                                              {"tile": {"roughness": .32}})
        proposals = assembly_review.shape_proposals(raw, {**verdict, "palettePatch": changed}, sources)
        assert proposals["left"]["sharedFinishes"] == changed and "palettePatch" not in proposals["left"]
        state.update(rebuild=["left"], buildFeedback={"left": "revise"})
        state["history"][-1].update(rebuild=["left"], repairFinishes={"left": "local"}, palettePatched=["tile"],
                                    shapePatches={"left": {**proposals["left"], "request": "revise"}})
        with pytest.raises(Problem):
            _worker(state)
        state["modulePlan"]["palette"] = palette
        child, _ = _worker(state)
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("unnecessary design"))
        stale = deepcopy(child)
        stale["design"]["palette"]["tile"][1] = .8
        with pytest.raises(Problem):
            module_build.module_shape(stale)
        child.update(module_build.module_shape(child))
        part = module_build.module_maps(child)["drafts"]["left"]
        recipe = inspection.read_recipe("left", part, with_model=True)
        assert recipe["solids"][0][6] == 62 and recipe["palette"]["tile"][1] == .32
        assert "viewReview" not in part and not child.get("palettePatch")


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


def test_a_refused_candidate_cannot_trigger_another_review_of_the_same_rejected_mesh(tmp_path, monkeypatch):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        cid = "right"
        prior = state["built"][cid]
        report = prior["viewReview"]
        report["views"]["top"] = {"status": "change", "note": "outline mismatch", "fix": "shape"}
        report.update(part_views.verdict(report))
        state.update(workQueue={cid: part_views._correction(state, cid, report, report["faults"])},
                     viewBatch=[cid], earlyViews=[cid], rebuild=[])
        failure = "contact check rejected the candidate"
        for changed in ({"sha256": "different"}, {"viewReview": {}}, {"viewReview": {**report, "passed": True}}):
            assert not part_tasks.retain_rejection(state, cid, prior, {**prior, **changed}, failure)
        job = part_tasks.retain_rejection(state, cid, prior, prior, failure)
        assert job["rejectedAttempt"]["modelSha256"] == prior["sha256"]
        monkeypatch.setattr(gates, "wait_children", lambda *a: pytest.fail("repeated review of rejected mesh"))
        result = part_views.wait_views({**state, "workQueue": {cid: job}})
        assert result["viewRetries"][cid] == 1 and not result["built"][cid]["viewReview"]["passed"]
        assert failure in result["workQueue"][cid]["request"] and set(result["workQueue"]) == {cid}
        with pytest.raises(Problem):
            part_views.require_complete({**state, **result, "built": state["built"]})


@pytest.mark.parametrize("stage", ["mat", "shape"])
def test_replan_continues_the_exact_rejection_alongside_a_new_build(tmp_path, stage):
    with run_context(FakeStore(tmp_path), max_rework=2) as ctx:
        state = _reviewed(tmp_path, ctx)
        state.update(rebuild=[], buildFeedback={}, buildFromByPart={}, reviewRevisions=False, history=[],
                     viewRetries={"right": 1}, buildFrom="shape", reviewRound=0)
        report = state["built"]["right"]["viewReview"]
        report["views"]["top"] = {"status": "change", "note": "inspect upper face", "fix": stage}
        report.update(part_views.verdict(report))
        state["built"].pop("left")
        work, queue, active = part_views.dispatch(state)
        assert not queue and set(active) == {"left", "right"}
        assert work["viewRetries"] == {"right": 2} and state["viewRetries"] == {"right": 1}
        assert work["workQueue"]["right"] == part_views._correction(state, "right", report, report["faults"])
        jobs = plan.part_children(work, active)
        rows = {k: row for job in jobs for k, row in job["input"]["members"].items()}
        assert rows["left"]["start"] == "shape" and not rows["left"]["request"]
        assert rows["right"]["start"] == stage and "inspect upper face" in rows["right"]["request"]
        assert rows["right"]["comparison"] == report["comparison"]
        assert rows["right"]["finishAccess"] == ("local" if stage == "mat" else "fixed")
        with pytest.raises(Problem, match="2"):
            part_views.dispatch({**state, "viewRetries": {"right": 2}})
        report["binding"] = "different"
        with pytest.raises(Problem):
            part_views.dispatch(state)


def test_programmatic_repairs_in_same_round_must_name_current_geometry_and_observation(tmp_path):
    from core_daemon.workflow.model3d import assemble

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        patches = state["history"][0]["shapePatches"]
        rows = {k: [{"from": "shape", "priority": "major"}] for k in state["order"]}
        schema = assemble._highpoly_schema(state["order"], collective=True, allow_changes=True,
                                           allow_palette_patch=True, editable_parts=patches)
        output = schema["properties"]["shapePatches"]
        assert output["propertyNames"]["enum"] == state["order"]
        assert output["additionalProperties"] == module_build.patch_schema(local_finish=True)
        assert set(output["additionalProperties"]["properties"]) == {"edit", "remove", "replace", "append", "palettePatch"}
        assert "palettePatch" not in module_build.patch_schema()["properties"]
        selected = assembly_review.revision_scope(state, {}, rows)
        assert len(selected) == 1
        other, = rows.keys() - selected.keys()
        verdict = {"shapePatches": patches}
        assert assembly_review.revision_scope(state, verdict, rows) == rows
        assert assembly_review.revision_scope({**state, "finishLocks": {"tile": []}}, verdict, rows) == selected
        assert assembly_review.revision_scope(state, verdict, selected) == selected
        for field in ("modelSha256", "shapeSourceSha256"):
            stale = deepcopy(verdict)
            stale["shapePatches"][other][field] = "changed"
            assert assembly_review.revision_scope(state, stale, rows) == selected


def test_a_moved_mesh_with_approved_shape_still_needs_its_material_repair(tmp_path):
    from core_daemon.workflow.model3d import shape_approval, view_placement

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state.update(rebuild=[], buildFeedback={}, buildFromByPart={}, reviewRevisions=False, history=[])
        report = state["built"]["right"]["viewReview"]
        report["views"]["top"] = {"status": "change", "note": "gloss", "fix": "mat"}
        report.update(part_views.verdict(report), shapeInput="source")
        report["shapeReceipt"] = shape_approval.receipt(report)
        current = deepcopy(state["components"])
        current["right"]["placements"][0].update(centerYUp=[1.9, 0, 0], sizeYUp=[.94]*3)
        design = state["modulePlan"]
        assert plan.invalidated(state, current, design) == ({}, {})
        updated = {**state, "components": current, "history": [view_placement.record(state, current)]}
        work, _, active = part_views.dispatch(updated)
        assert active == ["right"] and work["buildFromByPart"] == {"right": "mat"}
        with pytest.raises(Problem):
            part_views.require_complete(updated, placed=True)
        report["views"]["top"]["fix"] = "shape"
        report.update(part_views.verdict(report))
        with pytest.raises(Problem):
            plan.invalidated(state, current, design)
        report["shapeReceipt"] = shape_approval.receipt(report)
        assert "right" in plan.invalidated(state, current, design)[1]


def test_uniform_world_scale_reuses_only_the_checked_local_prototype(tmp_path):
    from core_daemon.workflow.model3d import sheets, view_placement

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        design = state["modulePlan"]
        current = deepcopy(state["components"])
        frame = current["right"]["placements"][0]
        frame.update(sizeYUp=[1.07]*3, centerYUp=[2.07, .1, 0])
        assert plan.invalidated(state, current, design) == ({}, {})
        links = view_placement.record(state, current)
        assert set(links["drawingPlacements"]) == {"right"}
        trial = {**state, "components": current, "history": [{"node": "split", **links}]}
        assert not sheets.pending_sheets(trial)
        assert sheets.pending_sheets({**trial, "history": []}) == ["right"]
        for change in ({"sizeYUp": [1.07, 1.07, 1.071]}, {"mirrorX": True},
                       {"pivotYUp": [0, 0, 0]}, {"id": "different"}):
            changed = deepcopy(current)
            changed["right"]["placements"][0].update(change)
            assert "right" in plan.invalidated(state, changed, design)[1]
        assert "right" in plan.invalidated(state, current, {**design, "style": "changed"})[1]
        assert "right" in plan.invalidated(state, current, design, new_concept=True)[1]
        state["built"]["right"].pop("viewReview")
        assert "right" in plan.invalidated(state, current, design)[1]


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


def _pending_repaint(root, ctx):
    state = _reviewed(root, ctx)
    state.update(rebuild=[], reviewRevisions=False, buildFeedback={}, buildFromByPart={}, history=[])
    old = state["built"]["right"]
    recipe = inspection.read_recipe("right", old, with_model=True)
    palette, _ = solid_surfaces.apply_palette_patch(recipe["palette"], {"tile": {"roughness": .28}})
    member = {"component": state["components"]["right"], "previous": old, "start": "mat"}
    part = module_build._compile_stage({"members": {"right": member}, "round": 1},
                                       "maps", {"right": {**recipe, "palette": palette}})["drafts"]["right"]
    part["checks"] = {"ok": True, "source": module_build._check_source(part)}
    state.update(finishComparisons=part_views.finish_comparisons(state, {"right": part}), viewBatch=["right"])
    state["built"]["right"] = part
    return state


def test_outline_replan_keeps_exact_repaint_but_does_not_approve_it(tmp_path):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _pending_repaint(tmp_path, ctx)
        current = deepcopy(state["components"])
        current["right"]["placements"][0]["centerYUp"][1] += .125
        checks = plan._placement_rechecks(state, current, state["modulePlan"])
        assert set(checks) == {"right"}
        assert plan.invalidated(state, current, state["modulePlan"], rechecks=checks) == ({}, {})
        waiting = {**state, "viewBatch": [], "finishComparisons": {}, "deferredViews": checks}
        assert plan._placement_rechecks(waiting, current, state["modulePlan"]) == checks
        with pytest.raises(Problem):
            part_views.require_complete(waiting)
        result = plan.wait_parts(waiting)
        assert result["viewBatch"] == ["right"] and not result["earlyViews"]
        assert result["finishComparisons"] == checks and not result["deferredViews"]
        with pytest.raises(Problem):
            part_views.require_complete({**waiting, **result})
        # A second adjustment now requires an unrelated new mesh. Its job
        # must not disappear or replace the pending material comparison.
        current["left"]["placements"][0]["sizeYUp"][2] = 2
        assert plan.invalidated(state, current, state["modulePlan"], rechecks=checks) == (
            {"left": None}, {"left": None})
        waiting["built"] = {"right": waiting["built"]["right"]}
        _, queue, active = part_views.dispatch(waiting)
        assert not queue and active == ["left"]
        pairs = {}
        batch, later = part_tasks.review_batch(waiting, {"left": state["built"]["left"]}, active, {}, set(), pairs)
        assert batch == ["left", "right"] and not later and pairs == checks


def test_candidate_repaint_is_bound_to_the_same_files_and_local_inputs(tmp_path):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _pending_repaint(tmp_path, ctx)
        parts, design = state["components"], state["modulePlan"]
        assert plan._placement_rechecks(state, parts, {**design, "style": "changed"}) == {}
        assert plan._placement_rechecks({**state, "viewRequests": {"right": "changed"}}, parts, design) == {}
        dependency = {**parts, "left": {**parts["left"], "dependsOn": ["right"]}}
        assert plan._placement_rechecks(state, dependency, design) == {}
        resized = deepcopy(parts)
        resized["right"]["placements"][0]["sizeYUp"][1] = 1.25
        assert plan._placement_rechecks(state, resized, design) == {}
        Path(state["finishComparisons"]["right"]["comparison"]).write_bytes(b"replaced")
        with pytest.raises(Problem):
            plan._placement_rechecks(state, parts, design)


def test_finish_transfer_in_a_mixed_repair_does_not_hold_the_earlier_camera_check(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import shared_finishes

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state.update(independentWorkers=True, finishTransfers={"left": ["tile"]}, buildFeedback={"right": "repair"})
        state["history"][-1].update(repairFinishes={"right": "local"}, shapePatches={})
        state["buildFromByPart"]["left"] = "mat"
        work, _, active = part_views.dispatch(state)
        specs = plan.part_children(work, active)
        by_id = {cid: spec for spec in specs for cid in spec["input"]["members"]}
        assert by_id["left"]["input"]["members"]["left"]["finishAccess"] == "fixed"
        assert by_id["right"]["input"]["members"]["right"]["finishAccess"] == "local"
        assert "right" not in by_id["left"]["input"].get("siblingBuilt", {})
        assert by_id["right"]["input"]["siblingBuilt"]["left"]["sha256"] == state["built"]["left"]["sha256"]
        assert not shared_finishes.pending_reviews(work, {job["key"]: job for job in specs})
        waves = []

        def interrupt(batch):
            waves.append({job["key"] for job in batch["children"]})
            if len(waves) == 1:
                part = {k: v for k, v in state["built"]["left"].items() if k != "viewReview"}
                return [{"key": by_id["left"]["key"], "status": "completed", "output": {"parts": {"left": part}}}]
            assert waves[-1] == {"views.left", by_id["right"]["key"]}
            return [{"key": "views.left", "status": "completed", "output": {"passed": True}},
                    {"key": by_id["right"]["key"], "status": "failed", "error": "trial failed"}]

        monkeypatch.setattr(gates, "interrupt", interrupt)
        monkeypatch.setattr(gates, "task_id", lambda: "mixed")
        monkeypatch.setattr(part_views, "received_report", lambda cid, given, answer: (answer, answer))
        returned, early = part_tasks.revision(work, specs)
        assert len(waves) == 2 and len(returned) == 2 and set(early) == {"left"}


@pytest.mark.parametrize("first", ["left", "right"])
def test_each_private_transfer_is_reviewed_when_bound_and_only_once(tmp_path, monkeypatch, first):
    from core_daemon.workflow.model3d import shape_approval

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state.update(independentWorkers=True, workQueue={}, buildFeedback={})
        for i, (cid, prior) in enumerate(state["built"].items()):
            report = prior["viewReview"]
            report["views"]["top"] = {"status": "change", "note": "finish", "fix": "mat"}
            report.update(part_views.verdict(report))
            part_views._finish_proposal({"palettePatch": {"tile": {"roughness": .2 + .1 * i}},
                                         "finishScope": "local"},
                                        part_views._editable_finishes({}, prior, None), report, None)
            state["workQueue"][cid] = part_views._correction(state, cid, report, report["faults"])
        work, _, batch = part_views.dispatch(state)
        jobs = plan.part_children(work, batch)
        assert len(jobs) == 2
        results, submissions = {}, {}
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("unnecessary redesign"))
        for spec in jobs:
            worker = deepcopy(spec["input"])
            cid, = worker["members"]
            assert worker["members"][cid]["finishAccess"] == "local"
            worker.update(module_build.module_shape(worker))
            parts = module_build.module_maps(worker)["drafts"]
            parts[cid]["checks"] = {"ok": True, "source": module_build._check_source(parts[cid])}
            results[cid] = {"key": spec["key"], "status": "completed",
                            "output": {"parts": parts, "palettePatch": worker["palettePatch"]}}
        other, = set(results) - {first}
        waves = []

        def interrupt(batch):
            waves.append({job["key"] for job in batch["children"]})
            if len(waves) == 1:
                return [results[first]]
            if len(waves) == 2:
                assert waves[-1] == {f"views.{first}", results[other]["key"]}
                return [results[other]]
            assert waves[-1] == {f"views.{cid}" for cid in results}
            for job in batch["children"]:
                given = job["input"]
                cid = given["componentId"]
                assert given["part"]["sha256"] != results[cid]["output"]["parts"][cid]["sha256"]
                assert "tile" not in given["editableFinishes"] and given["finishComparison"]["returnedMaterials"]
                submissions[cid] = given["part"]
            return [{"key": job["key"], "status": "completed", "output": {"passed": True}}
                    for job in batch["children"]]

        monkeypatch.setattr(gates, "interrupt", interrupt)
        monkeypatch.setattr(gates, "task_id", lambda: "private")
        monkeypatch.setattr(part_views, "received_report", lambda cid, given, answer: (answer, answer))
        result = plan.wait_parts(state)
        assert len(waves) == 3 and set(result["earlyViews"]) == set(results)
        for cid, given in submissions.items():
            part = result["built"][cid]
            assert {k: part[k] for k in given} == given
            assert part["geometrySourceSha256"] == state["built"][cid]["sha256"]
            assert part["attempts"] == 2 and part["finishOnlyAttempts"] == 1
            old = shape_approval.geometry(Path(state["built"][cid]["glbPath"]))
            assert old and shape_approval.geometry(Path(part["glbPath"])) == old
            assert part["viewReview"]["passed"] and part["checks"]["ok"]
        assert result["modulePlan"]["palette"]["tile"][1] == .5


@pytest.mark.parametrize("scope", [{"finishScope": "local"}, {"finishScope": "shared", "keepApproved": True}])
def test_local_board_cannot_change_an_approved_peer_using_the_same_finish(tmp_path, monkeypatch, scope):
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
        with pytest.raises(ValueError, match="keepApproved"):
            part_views._finish_proposal({**patch, "finishScope": "shared", "keepApproved": "yes"}, editable, report, None)
        part_views._finish_proposal({**patch, **scope}, editable, report, None)
        state.update(workQueue={"left": part_views._correction(state, "left", report, report["faults"])},
                     independentWorkers=True, checkEarlyRepairs=True, rebuild=["left"])
        worker, remaining = _worker(state)
        assert not remaining
        assert worker["members"]["left"]["finishAccess"] == "local"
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


@pytest.mark.parametrize("shared", [False, True])
def test_first_repair_returns_its_own_bound_comparison_to_the_parent(tmp_path, monkeypatch, shared):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        drafts = state.pop("built")
        reports = {cid: part.pop("viewReview") for cid, part in drafts.items()}
        returned = reports["left"]
        returned["views"]["front"] = {"status": "change", "note": "roughness", "fix": "mat"}
        returned.update(part_views.verdict(returned))
        scope = {"finishScope": "shared", "keepApproved": True} if shared else {"finishScope": "local"}
        part_views._finish_proposal({**scope, "palettePatch": {"tile": {"roughness": .25}}},
                                    part_views._editable_finishes({}, drafts["left"], None), returned, None)
        state.update(planWorkers="reviewAll", draftWorkers=True, independentWorkers=True, checkEarlyRepairs=True,
                     rebuild=[], reviewRevisions=False, buildFromByPart={}, buildFeedback={}, reviewRound=0, history=[])
        submitted, corrected = [], []
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("unexpected coordination"))

        def interrupt(batch):
            answers = []
            for job in batch["children"]:
                key, worker = job["key"], deepcopy(job["input"])
                if job["graph"] == "views":
                    cid = worker["componentId"]
                    if worker.get("finishComparison"):
                        assert cid == "left" and "tile" not in worker["editableFinishes"]
                        submitted.append(worker["part"])
                        output = {"passed": True, "faults": []}
                    else:
                        output = reports[cid]
                else:
                    cid, = worker["members"]
                    if worker["members"][cid].get("previous"):
                        assert worker["members"][cid]["finishAccess"] == "local"
                        corrected.append(cid)
                        worker.update(module_build.module_shape(worker))
                        parts = module_build.module_maps(worker)["drafts"]
                        parts[cid]["checks"] = {"ok": True, "source": module_build._check_source(parts[cid])}
                        output = {"parts": parts, "palettePatch": worker["palettePatch"]}
                    else:
                        output = {"parts": {cid: drafts[cid]}}
                answers.append({"key": key, "status": "completed", "output": output})
            return answers

        monkeypatch.setattr(gates, "interrupt", interrupt)
        monkeypatch.setattr(gates, "task_id", lambda: "first")
        monkeypatch.setattr(part_views, "received_report", lambda cid, given, answer: (answer, answer))
        result = plan.wait_parts(state)
        assert corrected == ["left"] and len(submitted) == 1
        assert result["viewRetries"] == {"left": 1}
        assert set(result["earlyViews"]) == {"left", "right"}
        assert result["built"]["right"]["sha256"] == drafts["right"]["sha256"]
        assert submitted[0]["sha256"] == result["built"]["left"]["sha256"]
        assert result["built"]["left"]["viewReview"]["passed"]


def test_only_explicit_and_current_shared_proposals_may_be_forked_before_coordination(tmp_path):
    from core_daemon.workflow.model3d import shared_finishes

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        state.update(independentWorkers=True, checkEarlyRepairs=True, rebuild=[])
        prior = state["built"]["left"]
        report = prior["viewReview"]
        report["views"]["right"] = {"status": "change", "note": "roughness", "fix": "mat"}
        report.update(part_views.verdict(report))
        part_views._finish_proposal({"palettePatch": {"tile": {"roughness": .25}},
                                     "finishScope": "shared", "keepApproved": True},
                                    part_views._editable_finishes({}, prior, None), report, None)
        request = part_views._correction(state, "left", report, report["faults"])
        peers = state["built"]
        def permissions(jobs, owners=peers):
            return shared_finishes.protected_edits(state, owners, jobs)

        assert permissions({"left": request}) == {"left": "local"}
        for change in ({"request": "new instruction"}, {"finishModelSha256": "another"},
                       {"fromComparison": "another"}, {"stage": "shape"}):
            assert not permissions({"left": {**request, **change}})
        assert not permissions({"left": request}, {"left": prior})
        assert not permissions({"left": request, "right": {"stage": "shape"}})
        report.pop("keepApproved")
        assert not permissions({"left": request})
        assert shared_finishes.pending_initial(state, {"left": prior}, "left", prior)
        assert not shared_finishes.pending_initial(state, peers, "left", prior)
        assert not shared_finishes.pending_initial(state, {"left": prior}, "left", {"finishIds": ["independent"]})
        assert shared_finishes.pending_initial(state, {}, "left", {})


@pytest.mark.parametrize("scope,changed", [("local", None), ("shared", None), ("shared", "prompt"), ("local", "picture")])
def test_private_followup_keeps_normal_retry_publication_and_requires_the_same_question(
        tmp_path, monkeypatch, scope, changed):
    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        picture = tmp_path / "user.png"
        Image.new("RGB", (32, 16)).save(picture)
        state["pictures"] = [{"path": str(picture)}]
        state.update(independentWorkers=True, checkEarlyRepairs=True, buildFeedback={},
                     buildFromByPart=dict.fromkeys(state["order"], "mat"))
        state["history"][-1].update(repairFinishes=dict.fromkeys(state["order"], "fixed"), shapePatches={})
        reports = {cid: deepcopy(part["viewReview"]) for cid, part in state["built"].items()}
        refusal = reports["left"]
        refusal["views"]["top"] = {"status": "change", "note": "roughness", "fix": "mat"}
        refusal.update(part_views.verdict(refusal))
        part_views._finish_proposal({"finishScope": scope, **({"keepApproved": True} if scope == "shared" else {}),
                                     "palettePatch": {"tile": {"roughness": .25}}},
                                    part_views._editable_finishes({}, state["built"]["left"], None), refusal, None)
        reviewed = []

        def interrupt(batch):
            answers = []
            for job in batch["children"]:
                body = deepcopy(job["input"])
                if job["graph"] == "module":
                    cid, = body["members"]
                    if body["members"][cid]["previous"]["viewReview"]["passed"]:
                        part = {k: v for k, v in state["built"][cid].items() if k != "viewReview"}
                        output = {"parts": {cid: part}}
                    else:
                        assert cid == "left" and body["members"][cid]["finishAccess"] == "local"
                        body.update(module_build.module_shape(body))
                        parts = module_build.module_maps(body)["drafts"]
                        parts[cid]["checks"] = {"ok": True, "source": module_build._check_source(parts[cid])}
                        output = {"parts": parts, "palettePatch": body["palettePatch"]}
                else:
                    cid = body["componentId"]
                    if pair := body.get("finishComparison"):
                        assert cid == "left" and "tile" not in body["editableFinishes"]
                        reviewed.append(body["part"]["sha256"])
                        original = state["built"][cid]["viewReview"]
                        output = {**original, "modelSha256": reviewed[-1], "finishComparison": pair,
                                  "lightingPair": {"path": original["comparison"], "sha256": original["comparisonSha256"]}}
                    else:
                        output = reports[cid]
                answers.append({"key": job["key"], "status": "completed", "output": output})
            return answers

        monkeypatch.setattr(gates, "interrupt", interrupt)
        monkeypatch.setattr(gates, "task_id", lambda: "followup")
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("unexpected design"))
        first = plan.wait_parts(state)
        assert len(reviewed) == 1 and set(first["stagedViews"]) == {"left"}
        assert first["built"]["left"]["viewReview"]["passed"] is False
        assert first["built"]["left"]["sha256"] != reviewed[0]
        first_state = {**state, **first}
        retry = part_views.wait_views(first_state)
        assert retry["viewRetries"] == {"left": 1} and set(retry["workQueue"]) == {"left"}
        second = {**first_state, **retry}
        if changed == "prompt":
            second["prompt"] = "revised brief"
        if changed == "picture":
            Image.new("RGB", (32, 16), "white").save(picture)
        selected = plan.wait_parts(second)
        assert selected["stagedViews"] == {} and selected["built"]["left"]["sha256"] == reviewed[0]
        assert selected["earlyViews"] == ([] if changed else ["left"])
        assert selected["modulePlan"]["palette"]["tile"][1] == .5
        assert len(reviewed) == 1


def test_proven_surface_transfer_preserves_shape_budget_but_never_extends_the_round(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import assemble

    with run_context(FakeStore(tmp_path)) as ctx:
        state = _reviewed(tmp_path, ctx)
        monkeypatch.setattr(assemble, "_max_rework", lambda: 2)
        state["reviewRound"] = 1
        state["verdict"] = {"accept": False, "issues": [
            {"componentId": cid, "from": "shape", "what": "contour", "priority": "critical"} for cid in state["order"]]}
        for part in state["built"].values():
            part["attempts"] = 3
        assert assemble.judge_highpoly(state)["action"] == "approve"
        state["built"]["right"]["finishOnlyAttempts"] = 1
        assert assemble.judge_highpoly(state)["selectedParts"] == ["right"]
        state["verdict"]["issues"][1]["from"] = "mat"
        assert assemble.judge_highpoly(state)["action"] == "approve"
        state["verdict"]["issues"][1]["from"] = "shape"
        state["reviewRound"] = 2
        assert assemble.judge_highpoly(state)["action"] == "approve"
        state["built"]["right"]["finishOnlyAttempts"] = 3
        with pytest.raises(Problem):
            assemble.judge_highpoly(state)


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
