"""One independent review can supply a complete feature list and the exact registered board."""
from pathlib import Path

import pytest

from _workflow_model3d_helpers import FakeStore, answered, apertured_mesh, mock_materials, reviewed_sheet, run_context
from core_daemon.store import Problem, file_digest
from core_daemon.workflow.model3d import build, part_tasks, part_views, surface


@pytest.fixture
def paired(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    model = apertured_mesh(tmp_path)
    comp = {"id": "panel", "label": "Panel", "description": "Open panel", "details": ["through opening"],
            "material": "matte", "placements": [{"sizeYUp": [1., .8, .12], "id": "instance"}]}
    sheet = reviewed_sheet(tmp_path, comp)
    state = {"pairReviews": True, "planWorkers": "reviewAll", "order": ["panel"], "components": {"panel": comp},
             "prompt": "A panel with an opening", "inputKind": "concept", "sheets": {"panel": sheet},
             "assetType": "rigid_assembly"}
    part = {"glbPath": str(model), "sha256": file_digest(model), "checks": {"ok": True}, "attempts": 1}
    reply = {"views": {key: {"status": "match", "note": f"opening observed in {key}"} for key in part_views.VIEWS},
             "visualPass": True, "score": 9, "issues": [], "checklist": [{"id": k, "present": "yes", "note": "present"} for k in ("d1", "m1")]}
    calls = []

    def ask(ctx, instruction, validate, *, files, **options):
        assert options["review"] and options["agent"] and "checklist.json" in files
        calls.append(files)
        return answered(validate(reply))

    monkeypatch.setattr(surface.ai, "ask", ask)
    with run_context(FakeStore(tmp_path)):
        yield state, part, reply, calls


def test_a_suggestion_in_a_matching_view_does_not_hide_a_real_difference(paired):
    from core_daemon.workflow.model3d import assembly_review

    state, best, reply, _ = paired
    row = {"kind": "other", "priority": "minor", "optional": True, "what": "extra finish", "from": "mat"}
    reply["views"]["top"]["suggestions"] = [row]
    part = {**best, "viewReview": {**part_views.verdict(reply), "modelSha256": best["sha256"]}}
    assert part["viewReview"]["passed"] and not part["viewReview"]["faults"]
    assert assembly_review.breakdown({**state, "built": {"panel": part}})["suggestions"][0]["what"] == row["what"]
    reply["views"]["front"] = {"status": "change", "fix": "mat", "note": "different surface"}
    assert not part_views.verdict(reply)["passed"]
    row["kind"] = "penetration"
    with pytest.raises(ValueError, match="minor"):
        part_views.verdict(reply)


def test_builds_wait_for_their_own_sheet_and_explicit_dependencies(paired, monkeypatch, tmp_path):
    from core_daemon.workflow import dependencies

    state, _, _, _ = paired
    components = {cid: {**state["components"]["panel"], "id": cid}
                  for cid in ("fast", "slow", "mounted")}
    components["mounted"]["dependsOn"] = ["slow"]
    sheets = {cid: reviewed_sheet(tmp_path, comp) for cid, comp in components.items()}
    state.update(order=list(components), components=components, sheets={})
    state["drawingJobs"] = part_tasks.sheets.sheet_children(state)

    def schedule(needs, done, make, receive, **options):
        assert set(dependencies.ready(needs, done)) == {"drawing." + cid for cid in components}
        def deliver(cid, item):
            job = make("drawing." + cid)
            assert job["graph"] == "sheet" and job["input"]["componentId"] == cid
            return receive({"key": job["key"], "status": "completed", "output": {"sheet": item}})

        with pytest.raises(Problem):
            deliver("fast", sheets["slow"])
        with pytest.raises(Problem):
            deliver("fast", {**sheets["fast"], "verified": False})
        assert not done
        assert deliver("fast", sheets["fast"]) and deliver("mounted", sheets["mounted"])
        assert set(dependencies.ready(needs, done)) == {"fast", "drawing.slow"}
        assert make("fast")["input"]["sheet"] == sheets["fast"]
        assert "slow" not in state["sheets"]
        assert deliver("slow", sheets["slow"])
        assert "mounted" not in dependencies.ready(needs, done)
        done["slow"] = True
        assert "mounted" not in dependencies.ready(needs, done)
        done["views.slow"] = True
        assert "mounted" in dependencies.ready(needs, done)

    monkeypatch.setattr(part_tasks.gates, "wait_plan", schedule)
    part_tasks.construct(state)


def test_pair_follows_the_actual_work_plan_and_requires_all_bound_files(paired, monkeypatch):
    state, part, _, calls = paired
    views = {}

    def schedule(needs, done, make, receive, *, whole):
        assert whole and needs == {"panel": [], "views.panel": ["panel"]}
        child = make("panel")["input"]
        assert child["pairReviews"]
        update = surface.partreview({**child, "best": part})
        request = surface.review_partreview({**child, **update})
        assert request["items"][0]["imagePath"] == update["review"]["comparison"]
        assert "comparison.png" in calls[0] and "sheet.png" in calls[0]
        assert all(f"{key}_color.png" in calls[0] for key in part_views.VIEWS)
        output = {**update["best"], "review": update["review"]}
        assert receive({"key": "panel", "status": "completed", "output": output})
        views.update(make("views.panel")["input"])
        report = part_views.compare_views(views)["report"]
        assert report["passed"] and report["featureSha256"]
        assert receive({"key": "views.panel", "status": "completed", "output": report})

    monkeypatch.setattr(part_tasks.gates, "wait_plan", schedule)
    built, patches = part_tasks.construct(state)
    assert len(calls) == 1 and not patches
    assert part_views.require_complete({**state, "built": built})[0]["angles"] == list(part_views.VIEWS)
    with pytest.raises(Problem):
        part_views.require_complete({**state, "built": built, "prompt": "Changed after the review"}, placed=True)
    assert "pairedReview" not in built["panel"]
    pair = views["pairedReview"]
    for update in [
        {"prompt": "Change proportions"}, {"request": "Change finish"},
        {"component": {**views["component"], "details": ["new details"]}},
        {"sheet": {**views["sheet"], "binding": "another drawing"}},
        {"pairedReview": {**pair, "checks": {"ok": False}}},
        {"pairedReview": {**pair, "review": {**pair["review"], "checklist": []}}},
        {"pairedReview": {**pair, "review": {**pair["review"], "score": 8}}},
        {"pairedReview": {**pair, "report": {**pair["report"], "views": {}}}},
    ]:
        with pytest.raises(Problem):
            part_views.compare_views({**views, **update})
    for path in [part["glbPath"], views["sheet"]["path"], pair["report"]["comparison"], pair["renders"]["front_color"]]:
        file = Path(path)
        initial = file.read_bytes()
        file.write_bytes(b"altered")
        with pytest.raises(Problem):
            part_views.compare_views(views)
        file.write_bytes(initial)
    assert len(calls) == 1


def test_inner_shape_retry_only_sees_the_board_for_its_own_baseline(paired, tmp_path):
    state, part, reply, _ = paired
    state.update(component=state["components"]["panel"], sheet=state["sheets"]["panel"], best=part)
    reply["views"]["front"] = {"status": "change", "fix": "shape", "note": "different opening"}
    first = surface.partreview(state)["best"]
    report = first["declinedReview"]
    outer = {**part, "viewReview": report}
    state.update(previous=outer, comparison=report["comparison"])
    files, baseline = build._shape_inputs({**state, "best": None}, tmp_path)
    assert baseline and files["comparison.png"] == Path(report["comparison"])
    next_file = tmp_path / "revised.glb"
    next_file.write_bytes(b"new content")
    state["best"] = {"glbPath": str(next_file), "sha256": file_digest(next_file)}
    files, baseline = build._shape_inputs(state, tmp_path)
    assert baseline and files["previous.glb"] == next_file and "comparison.png" not in files
    assert "comparison.png" not in build._shape_instruction(state, baseline)
    state["best"]["declinedReview"] = report
    with pytest.raises(Problem, match="panel"):
        build._shape_inputs(state, tmp_path)
    state["best"] = first
    files, baseline = build._shape_inputs(state, tmp_path)
    assert files["comparison.png"] == Path(report["comparison"]) and "viewer PBR" in build._shape_instruction(state, baseline)
    Path(report["comparison"]).write_bytes(b"wrong comparison")
    with pytest.raises(Problem, match="panel"):
        build._shape_inputs(state, tmp_path)
    files, baseline = build._shape_inputs({**state, "shape": {"glbPath": str(next_file)}}, tmp_path)
    assert files["previous.glb"] == next_file and "comparison.png" not in files
    next_file.unlink()
    with pytest.raises(Problem, match="panel"):
        build._shape_inputs({**state, "shape": {"glbPath": str(next_file)}}, tmp_path)


@pytest.mark.parametrize("projection", ["sheet", "back"])
def test_projection_context_reaches_shape_materials_and_feature_check(paired, projection, tmp_path):
    state, part, _, _ = paired
    sheet = state["sheets"]["panel"]
    if projection == "sheet":
        sheet.update(drawingMethod="projection", draftSha256="separate temporary design")
    else:
        sheet["extraViews"] = {"back": {"path": sheet["path"], "sha256": sheet["sha256"],
                                         "draftSha256": "separate temporary design", "drawingMethod": "projection"}}
    state.update(component=state["components"]["panel"], sheet=sheet, conceptPath=sheet["path"])
    files, _ = build._shape_inputs(state, tmp_path)
    assert files["concept.png"] == surface.reference_files(state)["concept.png"] == Path(sheet["path"])


@pytest.mark.parametrize("crop, projected", [(True, False), (False, True), (True, True), (False, False)])
def test_prompts_name_only_the_concept_files_actually_supplied(paired, crop, projected):
    state, _, _, _ = paired
    sheet = state["sheets"]["panel"]
    sheet.update(drawingMethod="projection" if projected else "picture", baseline=True)
    if projected:
        sheet["draftSha256"] = "independent geometry"
    component = {**state["components"]["panel"], "cropPath": sheet["path"] if crop else None}
    state.update(component=component, sheet=sheet, conceptPath=sheet["path"])
    files = surface.reference_files(state)
    for name, assigned in (("concept_crop.png", crop), ("concept.png", projected)):
        assert (name in files) == assigned
        for text in (build._shape_instruction(state, True), surface._mat_instruction(state, ["surface"])):
            assert (name in text) == assigned
            assert "Requested changes take precedence" in text


def test_failed_technical_retry_does_not_pay_to_ask_about_the_same_rejected_mesh_twice(paired):
    state, best, reply, calls = paired
    state.update(component=state["components"]["panel"], sheet=state["sheets"]["panel"], best=best)
    reply["views"]["front"] = {"status": "change", "fix": "shape", "note": "different opening"}
    first = surface.partreview(state)
    assert first["review"]["accept"] is False
    state.update(attempt=3, checks={"ok": False},
                 best={**first["best"], "review": first["review"]})
    again = surface.partreview(state)
    assert again["review"] == first["review"] and len(calls) == 1
    output = surface.part_output({**state, **again})
    assert "pairedReview" not in output and "declinedReview" not in output
    reply["views"] = {key: {"status": "match", "note": "revised"} for key in part_views.VIEWS}
    changed = surface.partreview({**state, "prompt": "another objective"})
    assert len(calls) == 2 and changed["review"]["accept"] and "pairedReview" in changed["best"]


@pytest.mark.parametrize("problem", ["missing camera", "missing feature", "unsure", "failed review", "view mismatch",
                                      "technical", "change", "previous", "legacy"])
def test_pair_never_covers_unresolved_or_legacy_assignments(paired, problem):
    state, best, reply, calls = paired
    state.update(component=state["components"]["panel"], sheet=state["sheets"]["panel"], best=best)
    if problem == "missing camera":
        del reply["views"]["top"]
    elif problem == "missing feature":
        reply["checklist"].pop()
    elif problem == "unsure":
        reply["checklist"][0]["present"] = "unsure"
    elif problem == "failed review":
        reply.update(visualPass=False, issues=[{"what": "reference surface absent", "from": "mat"}])
    elif problem == "view mismatch":
        reply["views"]["right"] = {"status": "change", "fix": "mat", "note": "gloss differs"}
    elif problem == "technical":
        best["checks"]["ok"] = False
    elif problem == "change":
        state["request"] = "Make a new surface"
    elif problem == "previous":
        state["previous"] = best
    else:
        del state["pairReviews"]
    if problem in ("missing camera", "missing feature"):
        with pytest.raises(ValueError):
            surface.partreview(state)
        return
    result = surface.partreview(state)
    assert "pairedReview" not in result["best"] and len(calls) == 1
    if problem == "view mismatch":
        assert not result["review"]["accept"]
        decision = surface.judge_partreview({**state, **result})
        assert decision["formValues"]["goto"] == "mat" and "gloss differs" in decision["note"]
    if problem in ("technical", "change", "previous", "legacy"):
        assert "comparison.png" not in calls[0]
