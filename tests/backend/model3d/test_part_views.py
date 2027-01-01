"""Four-view reviews only belong to the local GLB, its reference and the comparison board actually shown."""

from pathlib import Path

import pytest

from _workflow_model3d_helpers import (FakeStore, answered, apertured_mesh, measured_drawings, mock_materials,
                                      reviewed_sheet, run_context, sheet_observations)
from core_daemon import quality_render
from core_daemon.motion_edit import _load_glb, _save_glb
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import edit_views, part_views, sheets, surface
from joint_fixtures import chest


def observations():
    return {key: {"status": "match", "note": f"the {key} silhouette matches"} for key in part_views.VIEWS}


@pytest.mark.parametrize("recorded", [True, False])
def test_palette_resolves_only_the_matching_pending_correction_after_review(tmp_path, monkeypatch, recorded):
    mock_materials(monkeypatch)
    cid = "plate"
    comp = {"id": cid, "placements": [{"sizeYUp": [1., .8, .12]}], "details": []}
    sheet = reviewed_sheet(tmp_path, comp)
    mesh = apertured_mesh(tmp_path)
    original = {"glbPath": str(mesh), "sha256": file_digest(mesh)}
    doc = _load_glb(mesh)
    doc.gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": [.3, .5, .8, 1.]}}]
    doc.gltf["meshes"][0]["primitives"][0]["material"] = 0
    changed = _save_glb(doc, tmp_path / "surface.glb")
    candidate = {"glbPath": str(changed), "sha256": file_digest(changed), "checks": {"ok": True}}
    state = {"order": [cid], "components": {cid: comp}, "sheets": {cid: sheet}, "built": {cid: original},
             "viewRequests": {cid: "Keep the opening."}, "viewRetries": {cid: 1}}
    answers = [dict(observations(), right={"status": "change", "fix": "mat", "note": "correct the roughness"}),
               observations()]

    def review(ctx, prompt, check, **kwargs):
        return answered(check({"views": answers.pop(0)}))

    monkeypatch.setattr(part_views.ai, "ask", review)
    with run_context(FakeStore(tmp_path)) as ctx:
        prior = part_views.inspect(ctx, part_views._assignment(state, cid))
        original["viewReview"] = {**prior, "binding": sheet["binding"]}
        job = part_views._correction(state, cid, prior, prior["faults"])
        if not recorded:
            job.pop("fromComparison")
        for change in ({"repaint": {}}, {"stage": "shape"}, {"request": "A separate human revision."},
                       {"fromComparison": "an earlier rejection"}):
            untouched = {cid: {**job, **change}}
            part_views.offer_recheck(state, untouched, {cid: candidate}, {cid})
            assert untouched[cid] == {**job, **change}
        queue = {cid: job}
        part_views.offer_recheck(state, queue, {cid: candidate}, {cid})
        assert queue[cid]["synchronized"]["modelSha256"] == candidate["sha256"]
        work = {**state, "viewBatch": [cid], "built": {cid: candidate}, "workQueue": queue}
        with pytest.raises(Problem):
            part_views._assignment({**work, "built": {cid: original}}, cid)

        def receive(jobs):
            given = jobs[0]["input"]
            assert given["request"] == "Keep the opening.\nright (mat): correct the roughness"
            return [{"key": cid, "status": "completed", "output": part_views.inspect(ctx, given)}]

        monkeypatch.setattr(gates, "wait_children", receive)
        update = part_views.wait_views(work)
        assert not update["workQueue"] and not update["viewRetries"] and not answers
        assert update["built"][cid]["viewReview"]["modelSha256"] == candidate["sha256"]
        assert part_views.route_wait_views({**work, **update}) is None


def test_manual_mesh_fix_does_not_authorize_a_redesign(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    cid = "plate"
    comp = {"id": cid, "label": "Panel", "placements": [{"sizeYUp": [1., .8, .12]}], "details": []}
    sheet = reviewed_sheet(tmp_path, comp)
    mesh = apertured_mesh(tmp_path)
    part = {"glbPath": str(mesh), "sha256": file_digest(mesh)}
    history = {"node": "highpoly", "decision": "revise", "meshRepair": {cid: "prior"}, "channel": "in_app"}
    state = {"order": [cid], "components": {cid: comp}, "built": {cid: part}, "sheets": {cid: sheet},
             "viewBatch": [cid], "history": [history]}
    views = observations()
    views["right"] = {"status": "change", "fix": "mat", "note": "Check this finish"}
    monkeypatch.setattr(part_views.ai, "ask", lambda ctx, text, check, **kw: answered(check({"views": views})))
    with run_context(FakeStore(tmp_path)) as ctx:
        report = part_views.inspect(ctx, part_views._assignment(state, cid))
        monkeypatch.setattr(gates, "wait_children", lambda _: [{"key": cid, "output": report}])
        def stop(q):
            assert q["items"][0]["imagePath"] == report["comparison"]
            assert "Check this finish" in q["items"][0]["meta"]["audit"]
            raise gates.Aborted()

        monkeypatch.setattr(gates, "ask_person", stop)
        with pytest.raises(gates.Aborted):
            part_views.wait_views(state)
        assert not state.get("workQueue")
        questions = []
        monkeypatch.setattr(gates, "ask_person", lambda q: questions.append(q) or {"action": "approve"})
        for changes in ({}, {"history": [{**history, "channel": "autopilot"}]}, {"viewRetries": {cid: 1}},
                        {"history": [history, {"node": "highpoly", "decision": "revise"}]}):
            result = part_views.wait_views({**state, **changes})
            assert result["workQueue"][cid]["stage"] == "mat"
            assert not result["built"][cid]["viewReview"]["passed"]
        assert len(questions) == 1


def test_only_declared_consumers_recheck_interfaces_after_another_shape_rejection():
    needs = {"source": [], "consumer": ["source"], "independent": []}
    state = {"order": list(needs), "components": {k: {"dependsOn": v} for k, v in needs.items()},
             "viewRequests": {"consumer": "Keep the opening."}}
    queue = {key: {"stage": "mat", "synchronized": {"changedInput": False}} for key in needs}
    queue["source"] = {"stage": "shape", "request": "retained"}
    part_views._fulfill(state, queue, {"consumer", "independent"})
    assert set(queue) == {"source", "consumer"} and queue["source"]["request"] == "retained"
    assert queue["consumer"]["stage"] == "shape" and queue["consumer"]["request"].startswith("Keep the opening.")


def test_intermediate_surface_checks_follow_the_latest_leaf_and_do_not_release_consumers():
    from core_daemon.workflow.model3d import part_tasks, plan

    needs = {"base": [], "child": ["base"], "panel": [], "moving": []}
    def prior(cid):
        return {"sha256": cid, "checks": {"ok": True}, "viewReview": {"passed": True}}

    state = {"order": list(needs), "components": {cid: {"dependsOn": deps} for cid, deps in needs.items()},
             "built": {cid: prior(cid) for cid in needs}, "workQueue": {"moving": {"stage": "shape"}}}
    new = {cid: {"sha256": cid + "1", "geometrySourceSha256": cid, "checks": {"ok": True}} for cid in needs}
    pairs = {cid: {"componentId": cid, "modelSha256": part["sha256"], "previousSha256": cid}
             for cid, part in new.items() if cid != "moving"}
    active, pending = part_tasks.review_batch(state, new, ["moving"], {"child": {"stage": "mat"}},
                                               set(pairs), pairs)
    assert active == ["moving", "base", "child"] and list(pending) == ["panel"]
    assert set(pairs) == {"base", "child"}
    state.update(built=new, deferredViews=pending)
    assert part_views.route_wait_views({**state, "workQueue": {}}) == "wait_parts"
    with pytest.raises(Problem):
        part_views.require_complete(state)
    updated = {"panel": {"sha256": "panel2", "geometrySourceSha256": "panel1", "checks": {"ok": True}}}
    active, later = part_tasks.review_batch(state, updated, ["moving"], {}, {"panel"}, {})
    assert active == ["moving"] and later == {"panel": {"componentId": "panel", "modelSha256": "panel2",
                                                       "previousSha256": "panel"}}
    assert pending["panel"]["modelSha256"] == "panel1"
    pairs = {}
    assert part_tasks.review_batch(state, {}, ["moving"], {}, set(), pairs) == (["moving", "panel"], {})
    assert pairs == pending
    with pytest.raises(Problem):
        part_tasks.review_batch({**state, "deferredViews": later}, {}, [], {}, set(), {})
    with pytest.MonkeyPatch.context() as mp:
        from core_daemon.workflow.model3d import view_placement
        mp.setattr(gates, "context", lambda: object())
        mp.setattr(view_placement, "recover", lambda ctx, state: {})
        final = plan.wait_parts({**state, "workQueue": {}})
    assert final["viewBatch"] == ["panel"] and final["finishComparisons"] == pending and not final["deferredViews"]


def test_automatic_material_repair_reuses_fit_only_after_all_sources_pass(monkeypatch):
    monkeypatch.setattr(part_views, "trusted", lambda cid, sheet, part: part.get("reviewed"))
    needs = {"plate": ["base", "rim"], "pin": ["plate"], "rim": [], "base": [], "extra": []}
    source = {"order": list(needs), "components": {cid: {"dependsOn": ds} for cid, ds in needs.items()},
              "sheets": {cid: {} for cid in needs}, "reviewRevisions": True,
              "history": [{"node": "highpoly", "moved": []}], "rebuild": ["rim", "base"],
              "buildFromByPart": {"base": "mat", "rim": "mat"},
              "built": {cid: {"sha256": cid, "checks": {"ok": True}, "reviewed": True} for cid in needs}}
    _, jobs, active = part_views.dispatch(source)
    assert set(active) == {"base", "rim"} and set(jobs) == {"plate", "pin"}
    state = {**source, "built": dict(source["built"]), "finishComparisons": {}}
    for cid in active:
        state["built"][cid] = {**source["built"][cid], "sha256": cid + "2", "geometrySourceSha256": cid}
        state["finishComparisons"][cid] = {"modelSha256": cid + "2", "previousSha256": cid}
    for change in ({"history": [{"node": "highpoly", "moved": ["rim"]}]},
                   {"buildFromByPart": {"base": "shape", "rim": "mat"}}):
        _, pending, _ = part_views.dispatch({**source, **change})
        part_views._fulfill(state, pending, set(active))
        assert set(pending) == {"plate", "pin"}
    for changed in ({"geometrySourceSha256": "older"}, {"checks": {"ok": False}}, {"sha256": "other"}):
        candidate = {**state["built"], "base": {**state["built"]["base"], **changed}}
        pending = dict(jobs)
        part_views._fulfill({**state, "built": candidate}, pending, set(active))
        assert set(pending) == {"plate", "pin"}
    pending = {**jobs, "plate": {"stage": "shape", "request": "new fault"}}
    part_views._fulfill(state, pending, set(active))
    assert set(pending) == {"plate", "pin"}
    part_views._fulfill(state, jobs, {"base"})
    assert set(jobs) == {"plate", "pin"}
    part_views._fulfill(state, jobs, {"rim"})
    assert not jobs


def test_material_transfer_is_retired_only_by_its_own_verified_change(monkeypatch):
    from core_daemon.workflow.model3d import inspection

    state = {"order": ["piece"], "components": {"piece": {}}, "built": {"piece": {"sha256": "before"}},
             "sheets": {"piece": {"sha256": "sheet", "binding": "binding"}}}
    job = {"stage": "mat", "request": None, "finishTransfer": ["p"]}
    part = {"sha256": "after", "geometrySourceSha256": "before", "checks": {"ok": True}}
    monkeypatch.setattr(inspection, "finish_recipe", lambda cid, part: ({"palette": {"p": [1]}}, {"p"}))
    for changed, current, palette in (({"stage": "shape"}, part, {"p": [1]}), ({"request": "edit"}, part, {"p": [1]}),
                                       ({}, {**part, "geometrySourceSha256": "older"}, {"p": [1]}),
                                       ({}, part, {"p": [2]}), ({"finishTransfer": ["q"]}, part, {"p": [1]})):
        queue = {"piece": {**job, **changed}}
        part_views.offer_recheck(state, queue, {"piece": current}, {"piece"}, palette)
        assert "synchronized" not in queue["piece"]
    queue = {"piece": job}
    part_views.offer_recheck(state, queue, {"piece": part}, {"piece"}, {"p": [1]})
    assert queue["piece"]["synchronized"]["modelSha256"] == "after"
    part_views._fulfill(state, queue, set())
    assert "piece" in queue
    part_views._fulfill(state, queue, {"piece"})
    assert not queue


@pytest.mark.parametrize("change", ["comparison", "board", "sheet", "glb", "binding", "angle"])
def test_outer_angle_repair_keeps_rejection_and_technical_checks_without_a_nested_budget(tmp_path, monkeypatch, change):
    monkeypatch.setattr(surface, "_max_rework", lambda: 2)
    comp = {"id": "plate", "placements": [{"sizeYUp": [1, 1, 1]}], "details": []}
    sheet = reviewed_sheet(tmp_path, comp)
    glb = apertured_mesh(tmp_path)
    board = tmp_path / "comparison.png"
    board.write_bytes(Path(sheet["path"]).read_bytes())
    views = {**observations(), "top": {"status": "change", "fix": "shape", "note": "missing opening"}}
    report = {**part_views.verdict({"views": views}), "modelSha256": file_digest(glb),
              "sheetSha256": sheet["sha256"], "componentId": comp["id"], "binding": sheet["binding"],
              "comparison": str(board), "comparisonSha256": file_digest(board)}
    previous = {"glbPath": str(glb), "sha256": file_digest(glb), "viewReview": report}
    review = {"score": 4, "accept": False, "corrections": [{"from": "mat", "what": "wrong finish"}]}
    state = {"component": comp, "sheet": sheet, "previous": previous, "review": review, "comparison": str(board),
             "assemblyRevision": 0, "request": part_views.feedback(report["faults"])}
    assert surface.judge_partreview(state)["action"] == "approve"  # return to wait_views with the actual refusal
    assert not review["accept"] and not previous["viewReview"]["passed"]
    assert surface.judge_partreview({**state, "request": None})["action"] == "revise"
    assert surface.judge_partreview({**state, "comparison": None})["action"] == "revise"
    state["checks"] = {"ok": False, "faults": [surface.fault("uv", "folded", "uv")]}
    assert surface.judge_partcheck(state)["action"] == "revise"
    if change == "comparison":
        state["comparison"] = str(tmp_path / "different.png")
    elif change == "binding":
        report["binding"] = "another part"
    elif change == "angle":
        del report["views"]["right"]
    else:
        {"board": board, "glb": glb, "sheet": Path(sheet["path"])}[change].write_bytes(b"changed")
    with pytest.raises(Problem):
        surface.judge_partreview(state)


def test_a_returned_shape_gets_outlines_of_its_own_reviewed_version_only(tmp_path):
    import json
    from core_daemon.workflow.model3d import module_build

    comp = {"id": "a", "placements": [{"sizeYUp": [1., .8, .12]}], "details": []}
    sheet = reviewed_sheet(tmp_path, comp)
    glb = apertured_mesh(tmp_path)
    board = tmp_path / "comparison.png"
    views = {**observations(), "top": {"status": "change", "fix": "shape", "note": "missing opening"}}
    part = {"glbPath": str(glb), "sha256": file_digest(glb)}
    with run_context(FakeStore(tmp_path)) as ctx:
        part_views.compare(ctx, "a", sheet, part, board)
        review = {**part_views.verdict({"views": views}), "modelSha256": part["sha256"],
                  "sheetSha256": sheet["sha256"], "componentId": "a", "binding": sheet["binding"],
                  "comparison": str(board), "comparisonSha256": file_digest(board)}
        item = {"component": comp, "start": "shape", "sheet": sheet, "comparison": str(board),
                "previous": {**part, "viewReview": review}, "request": part_views.feedback(review["faults"])}
        state = {"members": {"a": item, "b": {}}}
        sources = {}
        words = module_build._returned_contours(ctx, state, ["a"], sources)
        assert len(sources) == 1 + len(part_views.VIEWS)
        measurements = []
        for name, path in sources.items():
            assert name in words
            if path.suffix == ".json":
                data = json.loads(path.read_text(encoding="utf8"))
                assert data["componentId"] == "a" and data["modelSha256"] == part["sha256"]
                assert data["sheetSha256"] == sheet["sha256"] and data["reference"] and data["model"]
                measurements.append(data["view"])
        assert set(measurements) == set(part_views.VIEWS)
        assert not module_build._returned_contours(ctx, {**state, "drafts": {"a": part}}, ["a"], {})
        assert not module_build._returned_contours(ctx, state, ["b"], {})
        board.write_bytes(b"stale")
        with pytest.raises(Problem):
            module_build._returned_contours(ctx, state, ["a"], {})


def test_existing_opposite_drawings_are_remeasured_before_the_real_mesh_is_judged(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    model = apertured_mesh(tmp_path)
    sheet = measured_drawings(tmp_path, "plate", model, other_mesh=apertured_mesh(tmp_path, False))
    sheet["oppositeViews"] = {"front/back": {"enclosedIoU": 1.0}}  # stale reading
    state = {"component": {"id": "plate"}, "sheet": sheet, "part": {"glbPath": str(model), "sha256": file_digest(model)}}

    def ask(ctx, instruction, check, **kwargs):
        assert '"plate": {"front/back"' in instruction
        assert '"enclosedIoU": 0.0' in instruction and "between the references" in instruction
        assert "Perspective" in instruction and "self-occlusion" in instruction
        return answered(check({"views": {**observations(), "back": {"status": "change", "note": "reviewed", "fix": "shape"}}}))

    monkeypatch.setattr(part_views.ai, "ask", ask)
    with run_context(FakeStore(tmp_path)) as ctx:
        report = part_views.inspect(ctx, state)
    assert not report["passed"] and report["faults"][0]["view"] == "back"
    with pytest.raises(Problem):
        part_views.opposite_guidance({"other": sheet})
    Path(sheet["extraViews"]["back"]["path"]).write_bytes(b"changed")
    with pytest.raises(Problem):
        part_views.opposite_guidance({"plate": sheet})


@pytest.mark.parametrize("angle,span", [((76, -22), None), ((0, 90), 4.), ((-161, 58), None)])
def test_supplemental_camera_keeps_the_exact_geometry_registration(tmp_path, monkeypatch, angle, span):
    mesh = apertured_mesh(tmp_path)
    camera = {}
    quality_render.orbit_frame(quality_render.load_scene(mesh)[0], *angle, size=192, world_span=span, projection=camera)
    monkeypatch.setattr(quality_render, "render", lambda *a, **kw: pytest.fail("Only the viewer renders a new photo"))
    geometry = quality_render.load_scene(mesh, geometry_only=True)[0]
    assert quality_render.orbit_projection(geometry, *angle, size=192, world_span=span) == camera


@pytest.mark.parametrize("fault", ["missing", "unknown", "unclear", "empty", "fix", "contradiction"])
def test_no_incomplete_report_can_become_a_pass(fault):
    views = observations()
    if fault == "missing":
        del views["top"]
    elif fault == "unknown":
        views["rear"] = views.pop("right")
    elif fault == "unclear":
        views["front"]["status"] = "unclear"
    elif fault == "empty":
        views["iso"]["note"] = " "
    elif fault == "fix":
        views["top"]["status"] = "change"
    else:
        views["right"]["fix"] = "mat"
    with pytest.raises(ValueError):
        part_views.verdict({"views": views})


def test_report_checks_both_mesh_and_drawing_while_the_reviewer_looks(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    model = apertured_mesh(tmp_path)
    cid = "panel"
    comp = {"id": cid}
    drawing = tmp_path / "source.png"
    with run_context(FakeStore(tmp_path)) as ctx:
        part_views.write_sheet(part_views._pictures(ctx, cid, model), drawing)
        original = {"path": str(drawing), "sha256": file_digest(drawing), "binding": sheets.binding(comp, ""),
                    "componentId": cid, "approved": True, "verified": True, "check": {"ok": True},
                    "verdict": sheet_observations(comp)}
        part = {"glbPath": str(model), "sha256": file_digest(model)}
        state = {"order": [cid], "components": {cid: comp}, "built": {cid: part}, "sheets": {cid: original}}
        assignment = part_views._assignment(state, cid)

        def review(_ctx, text, check, *, files, **kwargs):
            assert "orthographic" in text and kwargs["review"]
            if target:
                (files["comparison.png"] if target == "board" else target).write_bytes(b"changed")
            return answered(check({"views": observations()}))

        monkeypatch.setattr(part_views.ai, "ask", review)
        target = None
        report = part_views.inspect(ctx, assignment)
        assert report["passed"] and min(report["overlap"].values()) > .97
        part["viewReview"] = {**report, "binding": original["binding"]}
        assert part_views.require_complete(state, placed=True) == part_views.require_complete(state)
        incomplete = {**report, "views": {k: v for k, v in report["views"].items() if k != "front"}}
        for corrupt in [incomplete, {**report, "modelSha256": "changed"}, {**report, "sheetSha256": "changed"},
                        {**report, "componentId": "other"}, {**report, "comparisonSha256": "changed"}]:
            with pytest.raises(Problem):
                part_views.checked_report(cid, assignment, corrupt)
        for target in [model, drawing, "board"]:
            data = target.read_bytes() if isinstance(target, Path) else None
            with pytest.raises(Problem):
                part_views.inspect(ctx, assignment)
            if data:
                target.write_bytes(data)
        Path(report["comparison"]).write_bytes(b"changed")
        with pytest.raises(Problem):
            part_views.require_complete(state)


@pytest.mark.parametrize("returned", [False, True])
def test_finish_review_compares_approved_geometry_but_keeps_a_new_rejection(tmp_path, monkeypatch, returned):
    mock_materials(monkeypatch)
    cid, comp = "panel", {"id": "panel"}
    src = apertured_mesh(tmp_path)
    doc = _load_glb(src)
    doc.gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": [.15, .32, .5, 1.]}}]
    doc.gltf["meshes"][0]["primitives"][0]["material"] = 0
    updated = _save_glb(doc, tmp_path / "changed.glb")

    def part(path):
        return {"backend": "procedural", "glbPath": str(path), "sha256": file_digest(path)}

    old, new = part(src), part(updated)
    calls = []

    def review(_ctx, text, check, *, files, **kwargs):
        calls.append(set(files))
        result = observations()
        if "previous_finish.png" in files:
            assert "identical vertex positions" in text
            assert ('returned for material changes only in ["top"]' in text) is returned
            assert ("It passed." in text) is not returned
            assert ("Different gloss" in text) is returned
            assert ("Visible reflection on panel" in text) is not returned
            assert "Separate component" not in text and "Separate shape change" not in text
            assert file_digest(files["previous_finish.png"]) == old["viewReview"]["comparisonSha256"]
            result["front"] = {"status": "change", "note": "An edge is missing in both opaque views.", "fix": "shape"}
        elif returned:
            result["top"] = {"status": "change", "note": "Different gloss", "fix": "mat"}
        return answered(check({"views": result}))

    monkeypatch.setattr(part_views.ai, "ask", review)
    with run_context(FakeStore(tmp_path), program="selected") as ctx:
        ctx.models = {"selected": "x"}
        drawing = tmp_path / "sheet.png"
        part_views.write_sheet(part_views._pictures(ctx, cid, src), drawing)
        sheet = {"path": str(drawing), "sha256": file_digest(drawing), "binding": sheets.binding(comp, ""),
                 "componentId": cid, "approved": True, "verified": True, "check": {"ok": True},
                 "verdict": sheet_observations(comp)}
        state = {"order": [cid], "components": {cid: comp}, "sheets": {cid: sheet}, "built": {cid: old}}
        first = part_views.inspect(ctx, part_views._assignment(state, cid))
        old["viewReview"] = {**first, "binding": sheet["binding"]}
        assert first["passed"] is not returned
        state.update(finishTransfers={cid: ["coat"]}, verdict={"issues": [
            {"from": "mat", "componentId": cid, "what": "Visible reflection on panel"},
            {"from": "shape", "componentId": cid, "what": "Separate shape change"},
            {"from": "mat", "componentId": "other", "what": "Separate component"},
        ]})
        if not returned:
            assert "surfaceFindings" not in part_views.finish_comparisons(state, {cid: new})[cid]
        new["geometrySourceSha256"] = old["sha256"]
        baseline = part_views.finish_comparisons(state, {cid: new})
        assert set(baseline) == {cid}
        assert baseline[cid]["surfaceFindings"] == (["Different gloss"] if returned else ["Visible reflection on panel"])
        assert part_views.finish_comparisons(state, {cid: old}) == {}
        transformed = _load_glb(updated)
        transformed.gltf["nodes"][0]["translation"] = [0., .5, 0.]
        moved = _save_glb(transformed, tmp_path / "moved.glb")
        assert part_views.finish_comparisons(state, {cid: part(moved)}) == {}
        assert part_views.finish_comparisons({**state, "sheets": {cid: {**sheet, "binding": "other"}}}, {cid: new}) == {}
        given = part_views._assignment({**state, "built": {cid: new}, "finishComparisons": baseline}, cid)
        second = part_views.inspect(ctx, given)
        assert len(calls) == 2 and calls[1] - calls[0] == {"previous_finish.png", "current_lighting.png"}
        assert file_digest(Path(second["lightingPair"]["path"])) == second["lightingPair"]["sha256"]
        assert "reviewedFrom" not in second
        assert not part_views.checked_report(cid, given, second)["passed"]
        assert second["faults"][0]["fix"] == "shape"
        with pytest.raises(Problem):
            part_views.checked_report(cid, given, {**second, "finishComparison": {}})
        Path(first["comparison"]).write_bytes(b"edited")
        with pytest.raises(Problem):
            part_views.inspect(ctx, given)
        assert len(calls) == 2


@pytest.mark.parametrize("reopen", [False, True])
def test_material_revision_preserves_shape_evidence_and_requires_all_new_views(tmp_path, monkeypatch, reopen):
    from copy import deepcopy
    from core_daemon.workflow.model3d import shape_approval

    mock_materials(monkeypatch)
    cid, comp = "panel", {"id": "panel", "placements": [{"sizeYUp": [1., .8, .12]}], "details": []}
    doc = _load_glb(apertured_mesh(tmp_path))
    doc.gltf["meshes"][0]["primitives"][0]["material"] = 0
    features = [{"id": "a", "kind": "shape", "text": "opening"}, {"id": "b", "kind": "mat", "text": "tint"}]

    def candidate(name, red, binding="tile"):
        doc.gltf["materials"] = [{"extras": {"studioTile": {"finishId": binding}},
                                 "pbrMetallicRoughness": {"baseColorFactor": [red, .2, .5, 1.]}}]
        out = _save_glb(doc, tmp_path / (name + ".glb"))
        return {"backend": "procedural", "glbPath": str(out), "sha256": file_digest(out), "checks": {"ok": True}}

    old = candidate("before", .1)
    # Repainting can deduplicate two maps and renumber the geometry bufferViews.
    # Reorder them here while keeping all accessor bytes and interpretation intact.
    doc.gltf["bufferViews"].reverse()
    for field in doc.gltf["accessors"]:
        field["bufferView"] = len(doc.gltf["bufferViews"]) - 1 - field["bufferView"]
    current = {**candidate("after", .4), "geometrySourceSha256": old["sha256"]}
    assert shape_approval.geometry(Path(old["glbPath"])) == shape_approval.geometry(Path(current["glbPath"]))
    sheet = reviewed_sheet(tmp_path, comp)
    state = {"built": {cid: old}, "components": {cid: comp}, "sheets": {cid: sheet}, "order": [cid]}
    calls = []

    def review(ctx, question, check, *, files, **kwargs):
        second = "previous_finish.png" in files
        calls.append(second)
        assert ("reopenShape" in question) == second
        rows = [{"id": key, "view": "front", "status": "match", "note": "visible"}
                for key in (["b"] if second else ["a", "b"])]
        raw = {"views": observations(), "features": rows}
        if not second:
            raw["views"]["iso"] = {"status": "change", "fix": "mat", "note": "incorrect tint"}
        else:
            with pytest.raises(ValueError):
                check({**raw, "views": {k: v for k, v in observations().items() if k != "right"}})
            if reopen:
                raw["views"]["front"] = {"status": "change", "fix": "shape", "note": "gap in the edge"}
                with pytest.raises(ValueError, match="reopenShape"):
                    check(raw)
                raw["reopenShape"] = {"front": {"previous": "outline appeared continuous", "current": "visible gap"}}
        return answered(check(raw))

    def inspect_input(src):
        return {**part_views._assignment(src, cid), "editableFinishes": {"tile": ["FFFFFF", .5, 0.]},
                "requiredFeatures": features}

    monkeypatch.setattr(part_views.ai, "ask", review)
    with run_context(FakeStore(tmp_path)) as ctx:
        first = part_views.inspect(ctx, inspect_input(state))
        old["viewReview"] = {**first, "binding": sheet["binding"]}
        assert first["passed"] is False and first["shapeInput"]
        pairs = part_views.finish_comparisons(state, {cid: current})
        assert set(pairs[cid]["approvedShape"]["responses"]) == {"a"}
        given = inspect_input({**state, "built": {cid: current}, "finishComparisons": pairs})
        second = part_views.inspect(ctx, given)
        assert calls == [False, True] and set(second["shapeReuse"]["responses"]) == {"a"}
        assert part_views.checked_report(cid, given, second)["passed"] is not reopen
        for delta in ({"prompt": "another request"}, {"sheet": {**sheet, "sha256": "different"}},
                      {"part": candidate("rebound", .4, "new")}, {"priorFindings": ["new evidence"]}):
            assert shape_approval.intent({**given, **delta}, {}) != second["shapeInput"]
        broken = deepcopy(second)
        broken["shapeReuse"]["responses"]["a"]["note"] = "tampered"
        with pytest.raises(Problem):
            part_views.checked_report(cid, given, broken)


def test_repacked_finish_does_not_hide_uv_or_accessor_changes(tmp_path):
    from core_daemon import glb_file
    from core_daemon.workflow.model3d import shape_approval

    data = bytearray(24)
    doc = {"buffers": [{"byteLength": len(data)}], "materials": [{"extras": {"studioTile": {"finishId": "a"}}}],
           "bufferViews": [{"buffer": 0, "byteLength": len(data), "byteStride": 12}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "type": "VEC2", "count": 2}],
           "meshes": [{"primitives": [{"attributes": {"TEXCOORD_0": 0}, "material": 0}]}]}
    def signature():
        return shape_approval.geometry(glb_file.write(tmp_path / "tile.glb", doc, data))
    before = signature()
    assert before
    data[4] = 1
    assert signature() != before
    data[4] = 0
    doc["accessors"][0]["byteOffset"] = 4
    assert signature() != before
    del doc["accessors"][0]["byteOffset"]
    doc["bufferViews"][0]["byteStride"] = 8
    assert signature() != before
    doc["bufferViews"][0]["byteStride"] = 12
    doc["materials"][0]["extras"]["studioTile"]["finishId"] = "b"
    assert signature() != before
    tile = doc["materials"][0]["extras"]["studioTile"]
    tile["shapeSlot"] = {"original": "a", "finish": "b"}
    assert signature() == before
    tile["finishId"] = "other"
    with pytest.raises(ValueError, match="slot"):
        signature()


def test_uv_recheck_renders_all_views_and_rebinds_only_identical_inspections(tmp_path, monkeypatch):
    from copy import deepcopy

    mock_materials(monkeypatch)
    cid, comp = "panel", {"id": "panel"}
    original = apertured_mesh(tmp_path)
    doc = _load_glb(original)
    doc.gltf["asset"]["extras"] = {"revision": 2}
    updated = _save_glb(doc, tmp_path / "second.glb")
    old = {"glbPath": str(original), "sha256": file_digest(original)}
    new = {"glbPath": str(updated), "sha256": file_digest(updated)}
    assert old["sha256"] != new["sha256"]
    calls = []

    def review(_ctx, text, check, *, files, **kwargs):
        calls.append(text)
        return answered(check({"views": observations(), "features": [
            {"id": "item", "view": "front", "status": "match", "note": "visible"}]}))

    monkeypatch.setattr(part_views.ai, "ask", review)
    with run_context(FakeStore(tmp_path), program="selected") as ctx:
        ctx.models = {"selected": "x"}
        drawing = tmp_path / "source.png"
        part_views.write_sheet(part_views._pictures(ctx, cid, original), drawing)
        sheet = {"path": str(drawing), "sha256": file_digest(drawing), "binding": sheets.binding(comp, ""),
                 "componentId": cid, "approved": True, "verified": True, "check": {"ok": True},
                 "verdict": sheet_observations(comp)}
        state = {"order": [cid], "components": {cid: comp}, "sheets": {cid: sheet}, "built": {cid: old},
                 "viewRequests": {cid: "Revise the opening"}, "assemblyFindings": {cid: ["Check the edge"]}}
        def assignment(data):
            return {**part_views._assignment(data, cid), "requiredFeatures": [{"id": "item", "text": "opening"}]}

        before = assignment(state)
        first = part_views.inspect(ctx, before)
        repaired = {**state, "built": {cid: {**new, "checks": {"ok": True}}}, "assemblyFindings": {},
                    "meshComparisons": {cid: {**old, "viewReview": {**first, "binding": sheet["binding"]},
                                              "priorFindings": before["priorFindings"]}}}
        after = assignment(repaired)
        assert after["priorFindings"] == before["priorFindings"] and after["request"] == before["request"]
        for changed in ({"assemblyFindings": state["assemblyFindings"]}, {"workQueue": {cid: {"stage": "mat"}}},
                        {"built": {cid: {**new, "checks": {"ok": False}}}}):
            assert "meshComparison" not in assignment({**repaired, **changed})
        second = part_views.inspect(ctx, after)
        assert len(calls) == 1 and first["comparison"] != second["comparison"]
        assert second["comparisonSha256"] == first["comparisonSha256"]
        assert second["reviewedFrom"] == old["sha256"] and second["modelSha256"] == new["sha256"]
        assert second["featureProof"]["sha256"] != first["featureProof"]["sha256"]
        assert part_views.checked_report(cid, after, second)["passed"]
        for change in ({"request": "Another detail"}, {"priorFindings": ["check this angle again"]}):
            assert "reviewedFrom" not in part_views.inspect(ctx, {**after, **change})
        ctx.models = {"selected": "y"}
        assert "reviewedFrom" not in part_views.inspect(ctx, after)
        ctx.models = {"selected": "x"}
        corrupt = deepcopy(after)
        corrupt["meshComparison"]["viewReview"]["views"]["front"]["note"] = "edited"
        with pytest.raises(Problem):
            part_views.inspect(ctx, corrupt)
        prior = part_views.compare

        def changed(*args, **kwargs):
            measured = prior(*args, **kwargs)
            args[4].write_bytes(args[4].read_bytes() + b"different")
            return measured

        monkeypatch.setattr(part_views, "compare", changed)
        assert "reviewedFrom" not in part_views.inspect(ctx, after)
        assert len(calls) == 5


def test_edit_repeated_mesh_reordered_output_and_incomplete_recovery(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    store = Store(tmp_path / "store")
    doc = _load_glb(chest(tmp_path / "plain.glb"))
    doc.gltf["nodes"].append({"mesh": 0, "translation": [1., .1, .1], "scale": [1.2, .8, 1.]})
    doc.gltf["scenes"][0]["nodes"].append(2)
    original = store.import_path(_save_glb(doc, tmp_path / "before.glb"), source="test")["id"]
    doc.gltf["meshes"].reverse()
    for node in doc.gltf["nodes"]:
        node["mesh"] = 1 - node["mesh"]
    edited = store.import_path(_save_glb(doc, tmp_path / "after.glb"), source="test")["id"]
    assert original != edited
    prompts = []

    def reply(ctx, question, check, *, files, **kwargs):
        prompts.append(question)
        if "original.png" in files:
            assert set(files) == {"original.png", "original_0.png", "original_1.png"}
            raw = {"goals": {k: {"source": f"original_{i}", "draw": False, "description": k, "details": []}
                             for i, k in enumerate(("aa", "bb"))}, "remove": []}
        elif "candidate.png" in files:
            raw = {"pairs": {"aa": "candidate_1", "bb": "candidate_0"}, "missing": [], "extra": []}
        else:
            assert set(files) == {"comparison.png"}
            raw = {"views": observations()}
        return answered(check(raw))

    monkeypatch.setattr(edit_views.ai, "ask", reply)
    with run_context(store) as ctx:
        state = {"context": {"assetId": original}, "prompt": "exchange mesh indices"}
        state.update(edit_views.edit_plan(state))
        assert len(state["editOriginal"]["parts"]["original_0"]["instances"]) == 2
        state.update(edit_views.edit_match({**state, "made": {"ids": [edited]}}))
        assert state["viewBatch"] == ["aa", "bb"]
        state["editReports"] = {}
        for cid in state["viewBatch"]:
            given = edit_views.assignment(state, cid)
            assert given["part"]["renderSha256"] == given["sheet"]["sha256"]
            assert given["part"]["sha256"] != given["sheet"]["baseline"]
            state["editReports"][cid] = part_views.inspect(ctx, given)
        assert set(edit_views._verified_reports(state)) == {"aa", "bb"}
        assert len(prompts) == 4
        same = state["editInspection"]
        with pytest.raises(Problem):
            edit_views._verified_reports({**state, "editInspection": {**same, "pairs": {"aa": "candidate_1"}},
                                           "editReports": {"aa": state["editReports"]["aa"]}})
        with pytest.raises(Problem):
            edit_views._verified_reports({**state, "made": {"id": edited, "ids": [edited, original]}})
        same["parts"]["candidate_1"]["sha256"] = state["editOriginal"]["sha256"]
        with pytest.raises(Problem):
            edit_views._verified_reports(state)


def test_reassigning_an_edit_goal_cannot_reuse_an_unrelated_sheet_or_a_bad_worker_copy(tmp_path, monkeypatch):
    store = Store(tmp_path / "store")
    original = store.import_path(chest(tmp_path / "input.glb"), source="test")["id"]
    desired = {"draw": True, "description": "updated surface", "details": [], "sizeYUp": [2., 1., 1.], "drawingMethod": "picture"}
    raw = {"goals": {"piece": {**desired, "source": "original_0"}}, "remove": ["original_1"]}
    monkeypatch.setattr(edit_views.ai, "ask", lambda ctx, prompt, check, **kw: answered(check(raw)))
    with run_context(store):
        state = {"context": {"assetId": original}, "prompt": "edit a part"}
        state.update(edit_views.edit_plan(state))
        comp = state["components"]["piece"]
        state["sheets"] = {"piece": reviewed_sheet(tmp_path, comp, state["conceptSource"]["sha256"])}
        assert not edit_views.edit_plan(state)["sheets"]
        assert edit_views.target(state, "piece")["approved"]
        with monkeypatch.context() as broken:
            broken.setattr(edit_views.shutil, "copyfile", lambda source, dest: dest.write_bytes(b"wrong"))
            with pytest.raises(Problem):
                edit_views.for_worker(store, state, tmp_path)
        raw.update(goals={"piece": {**desired, "source": "original_1"}}, remove=["original_0"])
        update = edit_views.edit_plan(state)
        assert update["sheets"] == {"piece": None}
        assert sheets.pending_sheets({**state, "components": update["components"]}) == ["piece"]
        with pytest.raises(Problem):
            edit_views.target({**state, "editPlan": update["editPlan"]}, "piece")
        raw.update(goals={"piece": {**desired, "source": None, "draw": False}}, remove=["original_0", "original_1"])
        with pytest.raises(ValueError, match="Newly added parts"):
            edit_views.design(raw, state["editOriginal"]["parts"])


def _row(fix, priority=None):
    return {"status": "change", "fix": fix, "note": f"{fix} {priority}", **({"priority": priority} if priority else {})}


@pytest.mark.parametrize("top,right,later,left", [
    (_row("shape", "minor"), _row("mat", "minor"), False, {"minor": 2}),
    (_row("shape", "major"), _row("mat", "minor"), False, {"faults": 1, "minor": 1}),
    (_row("mat", "critical"), _row("mat", "minor"), False, {"faults": 1, "minor": 1}),
    (_row("mat", "critical"), _row("mat", "minor"), True, {"later": 1, "minor": 1}),
    (_row("mat", "major"), _row("shape", "major"), True, {"faults": 2}),  # built again anyway: both go along
    (_row("mat"), _row("shape", "minor"), True, {"later": 1, "minor": 1}),
    (_row("mat"), _row("shape"), False, {"faults": 2}),  # a record from before there were priorities
])
def test_only_what_needs_another_mesh_sends_a_part_back(top, right, later, left):
    found = part_views.verdict({"views": {**observations(), "top": top, "right": right}, "surfacesLater": later})
    assert {k: len(found[k]) for k in ("faults", "minor", "later") if found.get(k)} == left
    assert found["passed"] is ("faults" not in left)


def test_priority_belongs_to_a_change_and_is_one_of_the_known_values():
    for row in ({**_row("shape"), "priority": "tiny"}, {"status": "match", "note": "same", "priority": "minor"}):
        with pytest.raises(ValueError, match="priority"):
            part_views.verdict({"views": {**observations(), "top": row}})


def test_reworks_of_a_part_add_up_over_batches_and_a_released_part_is_not_a_passed_one():
    state = {"viewRetries": {"a": 1}, "reworks": {"a": 1, "b": 2}}
    assert part_views.counted(state, {"a": 2}) == {"a": 2, "b": 2}
    assert part_views.counted({"reworks": {"a": 1}}, {"a": 1}) == {"a": 2}  # the next batch starts its own count
    assert part_views.spent({"viewRetries": {"a": 2}}, "a") == 2  # an older run
    assert part_views.released({"passed": False, "handedOn": True})
    assert not part_views.released({"passed": False}) and not part_views.released({"passed": True, "handedOn": True})
