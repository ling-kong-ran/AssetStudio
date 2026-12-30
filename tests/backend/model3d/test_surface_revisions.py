"""Review evidence and edits are scoped by verified bindings, never the text of a brief."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
from PIL import Image

from core_daemon import ai, solid_surfaces, surface_program
from core_daemon.store import Problem, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import (
    assemble, assembly_review, drawing_draft, inspection, mesh_repair, module_build,
    module_lods, part_tasks, part_views, shared_finishes,
)


def test_the_worker_and_reviewer_receive_the_same_tile_contract_as_the_planner():
    from core_daemon.workflow.model3d import module_plan

    text = surface_program.LAYER_FORMAT
    assert text in module_plan.lead_request(2, 4) and text in solid_surfaces.patch_format()
    assert module_plan.TILE_SCALE in module_plan.lead_request(2, 4)
    edge = surface_program.TILE_SAMPLES // 2
    assert f"[-{edge},{edge}]" in text
    for u, v in [(edge, -edge), (0, 1)]:
        surface_program.validate({"layers": [["wave", u, v, 0, 0, 0]]})
    for u, v in [(edge + 1, 0), (0, -edge - 1), (0, 0), (0.5, 1)]:
        with pytest.raises(ValueError, match="integer frequencies"):
            surface_program.validate({"layers": [["wave", u, v, 0, 0, 0]]})


def test_finish_measurements_follow_the_actual_tile_and_only_explicitly_bound_members(monkeypatch):
    from core_daemon.workflow.model3d import module_plan

    def flat():
        return ["555555", .4, .1, {}, 0, 1, 1]

    side, density = module_plan.MASTER_TILE_SIZE, module_plan.MASTER_DENSITY
    actual = solid_surfaces.tile_metrics(flat(), side, density)
    assert actual == {"tileMM": side * 1000 / density, "tilePixels": side,
                      "layerSamples": min(side, surface_program.TILE_SAMPLES), "samplesPerPeriodUV": [],
                      "normalTiltDegP50P95": [0, 0]}
    textured = flat()
    textured[3] = {"layers": [["wave", 16, 0, .01, 0, .5]]}
    assert solid_surfaces.tile_metrics(textured, side, density)["normalTiltDegP50P95"][1] > 0
    for resolution in (128, 512):
        metrics = solid_surfaces.tile_metrics(textured, resolution, density)
        assert metrics["samplesPerPeriodUV"] == [[min(resolution, surface_program.TILE_SAMPLES) / 16, None]]
    assert solid_surfaces.tile_metrics(textured, side, density * 2)["tileMM"] == actual["tileMM"] / 2
    palette = {"bound": textured, "unused": textured}
    part = {"backend": "procedural", "materials": {"palette": palette}, "finishIds": ["bound"]}
    seen = []
    def recipe(cid, source, *, with_model):
        assert with_model and source == part
        seen.append(cid)
        return {"tileSize": side, "density": density, "palette": palette}
    monkeypatch.setattr(inspection, "read_recipe", recipe)
    facts = inspection.tile_facts({"a": part, "b": part, "c": {}})
    assert seen == ["a", "b"] and "unused" not in facts
    assert facts.count('"finish":"bound"') == 1 and '"members":["a","b"]' in facts
    assert "normalTiltDegP50P95" in facts


def test_local_projection_facts_bind_to_the_assigned_sheet_and_distinguish_the_plan(tmp_path):
    picture = tmp_path / "sheet.png"
    Image.new("RGB", (32, 16)).save(picture)
    facts = {"front": {"axes": ["+X", "-Y"], "aspect": 1.75, "plannedAspect": 2.0, "expectedAspect": 1.88}}
    sheet = {"componentId": "a", "path": str(picture), "sha256": file_digest(picture), "check": {"projection": facts}}
    text = part_views.projection_guidance({"a": sheet})
    assert '"aspect": 1.75' in text and '"plannedAspect": 2.0' in text
    assert "expectedAspect" not in text
    assert not part_views.projection_guidance({"a": {**sheet, "baseline": "existing"}})
    with pytest.raises(Problem):
        part_views.projection_guidance({"b": sheet})
    picture.write_bytes(b"changed")
    with pytest.raises(Problem):
        part_views.projection_guidance({"a": sheet})


def _palette():
    return solid_surfaces.validate_palette({"a": ["224466", .5, .25], "b": ["cc7744", .15, .8]})


def test_review_receives_only_explicitly_bound_locked_finishes():
    state = {"finishLocks": _palette()}
    part = {"finishIds": ["b", "c"], "label": "a"}
    assert part_views._bound_locks(state, part) == {"b": _palette()["b"]}
    assert part_views._bound_locks(state, {**part, "finishIds": ["c", "b"], "label": "other"}) == {"b": _palette()["b"]}
    assert not part_views._bound_locks(state, {"label": "b"})
    assert not part_views._bound_locks({}, part)


def test_uv_migration_excludes_atlases_and_requires_actual_rounding_evidence(tmp_path, monkeypatch):
    recipe = {"palette": _palette(), "solids": [["box", "a", 0, 0, 0, 40, 30, 60]],
              "density": 1024, "tileSize": 512, "purpose": "highpoly", "size": [.3, .2, .1],
              "constructionVersion": 18}
    original, model = tmp_path / "input.json", tmp_path / "draft.glb"
    original.write_text(json.dumps(recipe))
    model.write_bytes(solid_surfaces.export_glb(module_lods.detail_shells(recipe), recipe["palette"], stage="maps",
                                               texels_per_metre=1024, tile_size=512))
    part = {"backend": "procedural", "constructionPath": str(original), "constructionSha256": file_digest(original),
            "glbPath": str(model), "sha256": file_digest(model)}
    metrics = {"verifiedTiledSets": 0, "textureSetCount": 1, "bakeAtlases": [], "mappedFaces": 12, "totalFaces": 12}
    checks = {"source": module_build._check_source(part), "ok": False, "metrics": {"uv": metrics},
              "failedMetrics": [["uv", "no_overlap"]]}
    part["checks"] = checks
    assert mesh_repair._upgrade(recipe, checks) == 19
    state = {"order": ["p"], "modulePlan": {"palette": recipe["palette"]}, "assetType": "rigid_assembly",
             "inputKind": "text", "built": {"p": part}}
    decision = {"action": "revise", "formValues": {"repairMesh": {"p": part["sha256"]}}}
    assert not mesh_repair.request(state, decision, [])["meshComparisons"]
    part["viewReview"] = {"passed": True, "inspectionInput": "key"}
    state["assemblyFindings"] = {"p": ["prior observation"], "other": ["unrelated observation"]}
    repair = mesh_repair.request(state, decision, [])
    assert repair["meshComparisons"]["p"]["sha256"] == part["sha256"]
    assert repair["meshComparisons"]["p"]["priorFindings"] == ["prior observation"]
    assert not repair["assemblyFindings"]
    for changed in ({"missing": ["p"]}, {"issues": [{"componentId": "p", "what": "unresolved"}]}):
        assert not mesh_repair.request({**state, "verdict": changed}, decision, [])["meshComparisons"]
    part["viewReview"]["featureProof"] = {"shots": {"feature": {}}}
    assert not mesh_repair.request(state, decision, [])["meshComparisons"]
    for invalid in ({"verifiedTiledSets": 1}, {"mappedFaces": 11}, {"bakeAtlases": [0]}, {"textureSetCount": 0}):
        assert not mesh_repair._upgrade(recipe, {**checks, "metrics": {"uv": {**metrics, **invalid}}})
    assert not mesh_repair._upgrade(recipe, {**checks, "failedMetrics": [["uv", "no_overlap"], ["uv", "distortion"]]})
    assert not mesh_repair._upgrade({**recipe, "geometrySha256": "source"}, checks)
    worker = {"design": {"palette": recipe["palette"]},
              "members": {"p": {"previous": part, "assemblyRevision": 1, "start": "mesh"}}}
    monkeypatch.setattr(ai, "ask", lambda *a, **k: pytest.fail("regenerated source"))
    with pytest.raises(Problem):
        mesh_repair.recipes(worker, ["p"])


@pytest.mark.parametrize("optional", [False, True])
def test_wait_until_shared_finishes_are_committed_before_releasing_a_review(monkeypatch, tmp_path, optional):
    from types import SimpleNamespace

    state = {"reviewRevisions": True, "independentWorkers": True, "modulePlan": {"palette": {}}}
    groups = {"sides": {"l": "stone", "r": "steel", "cap": "stone steel"},
              "base": {"b": "wood"}, "top": {"t": "steel"}, "other": {"f": "paper"}}
    jobs = []
    for key, ids in groups.items():
        members = {cid: {"component": {"id": cid, "material": finish}, "start": "mat",
                         "previous": {"finishIds": ["stone"] if cid == "b" else []}}
                   for cid, finish in ids.items()}
        if optional:
            for row in members.values():
                row["assemblyRevision"] = 1
            if key == "other":
                members["f"]["finishAccess"] = "fixed"
        jobs.append({"key": key, "graph": "module", "required": not optional, "input": {"members": members}})
    if optional:
        jobs.reverse()
    assert shared_finishes.pending_reviews(state, {job["key"]: job for job in reversed(jobs)}) == {"l", "r", "cap", "b", "t"}
    mesh = tmp_path / "result.glb"
    mesh.write_bytes(b"provisional")
    product = {"glbPath": str(mesh), "sha256": file_digest(mesh), "checks": {"ok": True}}
    batches = []

    def interrupt(batch):
        active = {job["key"] for job in batch["children"]}
        batches.append(active)
        if len(batches) == 1:
            active = {"other", "sides"}
        return [{"key": k, "status": "completed", "output": (
            {"parts": dict.fromkeys(groups[k], product)} if k in groups else {"passed": True}
        )} for k in active]

    monkeypatch.setattr(gates, "task_id", lambda: "wave")
    monkeypatch.setattr(gates, "context", lambda: SimpleNamespace(mark=lambda _: None))
    monkeypatch.setattr(gates, "interrupt", interrupt)
    monkeypatch.setattr(part_views, "_assignment", lambda work, cid: {"component": {"id": cid}, "sheet": {"binding": cid}})
    monkeypatch.setattr(part_views, "received_report", lambda cid, given, answer: (answer, answer))
    outputs, early = part_tasks.revision(state, jobs)
    assert batches == [set(groups), {"base", "top", "views.f"}]
    assert set(early) == {"f"} and len(outputs) == len(groups)
    assert not part_tasks.retain_revision(state, {"l": dict(product)}, early)


def test_queued_shape_returns_split_and_use_the_new_mount_while_its_review_runs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from core_daemon.workflow.model3d import module_plan

    faults = [{"view": "side", "fix": "shape", "what": "outline"}]
    report = {"faults": faults, "passed": False, "comparisonSha256": "board"}
    members = {cid: {"start": "shape", "component": {"id": cid, "mountOn": [peer]},
                     "previous": {"viewReview": report}, "request": part_views.feedback(faults)}
               for cid, peer in (("a", "base"), ("b", "fixed"))}
    group = [("unit", "parts", members)]
    queue = {cid: part_views._correction({}, cid, report, faults) for cid in members}
    state = {"workQueue": {**queue, "base": {"stage": "shape"}}, "reviewRevisions": True}
    assert module_plan._repair_assignments({"workQueue": queue}, group) == group
    assert module_plan._repair_assignments({**state, "context": {"fromEdit": True}}, group) == group
    jobs = module_plan._repair_assignments(state, [*group, ("new", "new", {"base": {"component": {"id": "base"}}})])
    layout = {cid: {} for cid in ("a", "b", "base", "fixed")}
    specs = [{"graph": "module", "key": key, "required": True, "input": {"members": parts, "layout": layout}}
             for key, _, parts in jobs]
    assert [list(row["input"]["members"]) for row in specs] == [["a"], ["b"], ["base"]]
    path = tmp_path / "mount.glb"
    path.write_bytes(b"assembly")
    peer = {"glbPath": str(path), "sha256": file_digest(path)}
    groups = []

    def interrupt(batch):
        active = {job["key"]: job for job in batch["children"]}
        groups.append(set(active))
        if len(groups) == 1:
            return [{"key": "new", "status": "completed", "output": {"parts": {"base": peer}}}]
        if len(groups) == 2:
            assert active["repair.a"]["input"]["siblingBuilt"] == {"base": peer}
            assert "siblingBuilt" not in active["repair.b"]["input"]
            return [{"key": "repair." + cid, "status": "completed", "output": {"parts": {cid: peer}}}
                    for cid in ("a", "b")]
        return [{"key": key, "status": "completed", "output": {"passed": key != "views.a"}} for key in active]

    def assignment(work, cid):
        assert cid not in work["workQueue"]
        return {"component": {"id": cid}, "sheet": {"binding": cid}}

    monkeypatch.setattr(gates, "task_id", lambda: "wave")
    monkeypatch.setattr(gates, "context", lambda: SimpleNamespace(mark=lambda _: None))
    monkeypatch.setattr(gates, "interrupt", interrupt)
    monkeypatch.setattr(part_views, "_assignment", assignment)
    monkeypatch.setattr(part_views, "received_report", lambda cid, given, answer: (answer, answer))
    returned, early = part_tasks.revision(state, specs)
    assert groups == [{"new", "repair.b"}, {"repair.a", "repair.b", "views.base"}, {"views.a", "views.b", "views.base"}]
    assert not early["a"][1]["passed"] and early["b"][1]["passed"]
    assert len(returned) == 3 and all("siblingBuilt" not in spec["input"] for spec in specs)


@pytest.mark.parametrize("failed", [True, False])
def test_optional_local_corrections_release_checks_on_valid_output_only(tmp_path, monkeypatch, failed):
    from types import SimpleNamespace

    specs = [{"graph": "module", "key": cid, "input": {"members": {cid: {
        "component": {"material": "shared"}, "previous": {"sha256": "old"}, "assemblyRevision": 1,
        "finishAccess": "fixed"}}}, "required": False} for cid in ("first", "second")]
    waiting = []

    def interrupt(batch):
        waiting.append({job["key"] for job in batch["children"]})
        if len(waiting) < 3:
            key = "first" if len(waiting) == 1 else "second"
            if failed and key == "second":
                return [{"status": "failed", "key": key, "error": "failed trial"}]
            path = tmp_path / key
            path.write_text(key)
            model = {"glbPath": str(path), "sha256": file_digest(path), "checks": {"ok": True}}
            return [{"key": key, "status": "completed", "output": {"parts": {key: model}}}]
        return [{"key": key, "status": "completed", "output": {"passed": True}} for key in waiting[-1]]

    monkeypatch.setattr(gates, "task_id", lambda: "current")
    monkeypatch.setattr(gates, "context", lambda: SimpleNamespace(mark=lambda _: None))
    monkeypatch.setattr(gates, "interrupt", interrupt)
    monkeypatch.setattr(part_views, "_assignment", lambda state, cid: {"component": {"id": cid}, "sheet": {"binding": cid}})
    monkeypatch.setattr(part_views, "received_report", lambda cid, given, answer: (answer, answer))
    results, early = part_tasks.revision({"reviewRevisions": True, "independentWorkers": True,
                                          "modulePlan": {"palette": {}}}, specs)
    assert waiting[1] == {"views.first", "second"}
    assert set(early) == ({"first"} if failed else {"first", "second"})
    assert results[1]["status"] == ("failed" if failed else "completed")


def test_revised_parts_release_their_own_checks_and_discard_stale_reviews(tmp_path, monkeypatch):
    from types import SimpleNamespace

    meshes = {}
    for cid in ("a", "b", "c"):
        path = tmp_path / cid
        path.write_text(cid)
        meshes[cid] = {"glbPath": str(path), "sha256": file_digest(path)}
    specs = [{"graph": "module", "key": "slow", "input": {"members": {"a": {}, "c": {}}}, "required": True},
             {"graph": "build", "key": "b", "input": {}, "required": True}]
    issued = []

    def interrupt(batch):
        assert batch["group"] == "current"
        active = {job["key"]: job for job in batch["children"]}
        issued.append(set(active))
        if len(issued) == 1:
            return [{"key": "b", "status": "completed", "output": meshes["b"]}]
        if len(issued) == 2:
            assert active["views.b"]["input"]["request"] == "local"
            return [{"key": "slow", "status": "completed", "output": {"parts": {k: meshes[k] for k in ("a", "c")}}}]
        return [{"key": k, "status": "completed", "output": {"passed": k != "views.b"}} for k in active]

    def assignment(state, cid):
        return {"component": {"id": cid}, "sheet": {"binding": cid}, "part": {"sha256": state["built"][cid]["sha256"]},
                "request": state["viewRequests"].get(cid)}

    monkeypatch.setattr(gates, "task_id", lambda: "current")
    monkeypatch.setattr(gates, "context", lambda: SimpleNamespace(mark=lambda _: None))
    monkeypatch.setattr(gates, "interrupt", interrupt)
    monkeypatch.setattr(part_views, "_assignment", assignment)
    monkeypatch.setattr(part_views, "received_report", lambda cid, given, answer: (answer, answer))
    state = {"reviewRevisions": True, "viewRequests": {"b": "local"}}
    results, early = part_tasks.revision(state, specs)
    assert issued == [{"slow", "b"}, {"slow", "views.b"}, {"views.a", "views.b", "views.c"}]
    assert [r["key"] for r in results] == ["slow", "b"]
    state["viewRequests"]["c"] = "another request"
    meshes["a"]["sha256"] = "changed after shared finish sync"
    assert part_tasks.retain_revision(state, meshes, early) == ["b"]
    assert not meshes["b"]["viewReview"]["passed"]
    assert "viewReview" not in meshes["a"] and "viewReview" not in meshes["c"]
    monkeypatch.setattr(gates, "wait_children", lambda jobs: jobs)
    assert part_tasks.revision({}, specs) == (specs, {})
    specs[0]["required"] = False
    assert part_tasks.revision(state, specs) == (specs, {})


@pytest.mark.parametrize("size", [(200, 150), (140, 280), (110, 110)])
def test_fitted_review_preserves_the_known_camera_border_and_full_render(tmp_path, size):
    from core_daemon.workflow.model3d import blockout

    left, right = tmp_path / "ref.png", tmp_path / "model.png"
    Image.new("RGB", size, "black").save(left)
    actual = Image.new("RGB", (640, 640), "gray")
    actual.putpixel((0, 0), (123, 210, 35))
    actual.save(right)
    chart = assemble.side_by_side(left, right, tmp_path / "side.png", fitted=True)
    with Image.open(chart) as opened:
        assert opened.size == (1288, 640)
        assert opened.crop((648, 0, 1288, 640)).tobytes() == actual.tobytes()
        panel = opened.crop((0, 0, 640, 640))
        w, h = [round(x * 640 / (max(size) * blockout.CONCEPT_SENSOR_MARGIN)) for x in size]
        assert panel.getpixel(((640 - w) // 2, (640 - h) // 2)) == (0, 0, 0)
        assert panel.getpixel(((640 - w) // 2 - 1, (640 - h) // 2)) == (255, 255, 255)


def test_invalid_finish_repairs_do_not_reask_for_reviews_or_clobber_valid_edits():
    raw = {"score": 8, "parts": {"x": {"seen": 2}},
           "palettePatch": {"a": {"roughness": .31}, "b": {"roughness": 2}}}
    original = deepcopy(raw)
    with pytest.raises(ai.Repair) as exc:
        assembly_review.checked_finishes(raw, _palette(), {}, lambda reply: reply)
    for bad in ({"palettePatch": {}}, {"palettePatch": {"a": {}}}, {"score": 9, "palettePatch": {"b": {}}}):
        with pytest.raises(ValueError):
            exc.value.check(bad)
    answer = exc.value.check({"palettePatch": {"b": {"roughness": .88}}})
    assert answer["score"] == 8 and answer["parts"] == raw["parts"] and raw == original
    entries = assembly_review.checked_finishes(answer, _palette(), {}, lambda r: r)
    assert entries["a"][1] == .31 and entries["b"][1] == .88
    with pytest.raises(ai.Repair):
        assembly_review.checked_finishes(answer, _palette(), {"b": _palette()["b"]}, lambda r: r)


@pytest.mark.parametrize("brief", ["Change nothing on b", "not b. a at 1.2 seconds and b at 2", "重做色调"])
def test_empty_optional_palette_can_accompany_geometry_but_cannot_substitute_for_it(brief):
    job = {"members": {"p": {"component": {}, "contract": {"bounds": {"sizeYUp": [1, 1, 1]}}}},
           "prompt": brief, "design": {"palette": _palette()}}
    ops = [["box", "a", 0, 0, 0, 10, 10, 10]]
    by_geometry = {"members": {"p": ops}, "palettePatch": {}}
    result = module_build._validate_answer(by_geometry, job, ["p"], {})
    assert result["p"]["palette"] == _palette() and result["p"]["solids"] == ops
    for bad in ({"palettePatch": {}}, {**by_geometry, "palettePatch": None},
                {**by_geometry, "palettePatch": {"a": {}}}):
        with pytest.raises(ValueError):
            module_build._validate_answer(bad, job, ["p"], {})
    with pytest.raises(ValueError):
        solid_surfaces.apply_palette_patch(_palette(), {})


def test_single_view_metric_neither_approves_nor_masks_a_resolved_blocker():
    previous = {"node": "highpoly", "measured": 76, "score": 4, "blockers": [["x", "mat"], ["y", "shape"]]}
    current = {**previous, "measured": 75.8, "blockers": [["x", "mat"]]}
    state = {"reviewRound": 1, "history": [previous, current],
             "verdict": {"score": 4, "evidence": {"score": 75.8}, "grades": {"spatial": 6},
                         "issues": [{"from": "mat"}], "mediaReview": {"decision": "revise"}}}
    assert not assembly_review.stalled(state)
    report = assembly_review.breakdown(state)
    assert "threshold" not in report and report["visualPass"] is None and report["score"] == 4
    assert report["view"]["score"] == 75.8 and report["problems"]["mat"] == 1
    assert report["orbit"] == "revise" and report["interfaces"] is None
    contact = {"nodes": ["leaf", "rail"], "ok": False, "gapM": .003625,
               "contactRequired": True, "toleranceM": .001}
    checks = [contact, {**contact, "contactRequired": False}, {**contact, "gapM": None},
              {**contact, "ok": True}, {**contact, "gapM": .0001}]
    measured = assembly_review.breakdown({**state, "interfaces": {"ok": False, "interfaceChecks": checks},
                                          "verdict": {**state["verdict"], "score": 9, "visualPass": True}})
    assert measured["contactGaps"] == [{"nodes": ["leaf", "rail"], "gapM": .003625, "toleranceM": .001}]
    assert measured["visualPass"] is True and measured["score"] == 9 and not measured["interfaces"]
    final = {"ok": True, "clearanceStatus": "ready", "corrections": {"leaf": [.003625, 0, 0]},
             "interfaceChecks": [{**contact, "nodes": ["rail", "leaf"], "ok": True, "gapM": 0}]}
    before = {"interfaceChecks": [{**contact, "toleranceM": .002}, contact]}
    final["interfaceChecks"] *= 2
    assert assembly_review.breakdown({**state, "interfaces": before})["contactGaps"] == measured["contactGaps"]
    assert assembly_review.snapped(before, final) == [
        {"nodes": ["rail", "leaf"], "previousGapM": .003625, "gapM": 0, "toleranceM": .001}]
    assert not assembly_review.snapped(before, {**final, "interfaceChecks": [
        {**contact, "ok": True, "toleranceM": .01}]})
    for key, value in [("ok", False), ("corrections", {"unrelated": [0, 0, 0]}), ("clearanceStatus", "unavailable"),
                       ("interfaceChecks", [{**contact, "ok": True, "nodes": ["leaf", "other"], "gapM": 0}])]:
        assert not assembly_review.snapped(before, {**final, key: value})
    issues = [{"componentId": part, "from": "shape", "source": "moduleCheck", "what": problem}
              for part, problem in [("a", "first"), ("a", "second"), ("b", "third")]]
    state["verdict"]["issues"].extend([*issues, {"from": "shape", "componentId": "a"}])
    report = assembly_review.breakdown(state)
    assert report["meshFailures"] == 2 and report["problems"]["shape"] == 1
    assert len(state["verdict"]["issues"]) == 5
    for each in ({"blockers": [["other", "mat"]]}, {"measured": 69}, {"blockers": previous["blockers"]}):
        assert assembly_review.stalled({**state, "history": [previous, {**current, **each}]})


def test_only_verified_material_workers_with_shared_bindings_are_combined(monkeypatch):
    queue, jobs = {}, []
    marks = {"aa": {"a"}, "bb": {"b"}, "cc": {"a"}, "dd": {"a"}}
    observed = []
    for cid in marks:
        faults = [{"view": "front", "what": "detail", "fix": "mat"}]
        row = {"component": {"id": cid}, "start": "mat", "request": part_views.feedback(faults),
               "previous": {"sha256": cid, "backend": "procedural", "checks": {"ok": True},
                            "viewReview": {"passed": False, "studio": True, "faults": faults, "comparisonSha256": "r" + cid}}}
        jobs.append((cid, cid, {cid: row}))
        queue[cid] = {"finishModelSha256": cid, "fromComparison": "r" + cid}
    queue["dd"]["fromComparison"] = "different"
    monkeypatch.setattr(part_views, "previous_report", lambda r: observed.append(r["component"]["id"]))
    monkeypatch.setattr(inspection, "finish_recipe", lambda cid, _: ({}, marks[cid]))
    state = {"workQueue": queue}
    for order in (jobs, list(reversed(jobs))):
        groups = shared_finishes.coordinate(state, order)
        assert {tuple(sorted(components)) for _, _, components in groups} == {("aa", "cc"), ("bb",), ("dd",)}
    assert "dd" not in observed
    assert shared_finishes.coordinate({**state, "finishLocks": {"a": _palette()["a"]}}, jobs) == jobs
    jobs[2][2]["cc"]["request"] = "User request"
    assert shared_finishes.coordinate(state, jobs) == jobs


def test_transfer_only_changes_explicit_bindings_and_preserves_geometry(monkeypatch):
    original = {"palette": _palette(), "solids": [["box", "a", 0, 0, 0, 10, 10, 10]]}
    changed = _palette()
    changed["a"][1] = .6
    changed["b"][1] = .42
    monkeypatch.setattr(inspection, "finish_recipe", lambda *_: (original, {"a"}))
    row = {"previous": {}, "start": "mat", "assemblyRevision": 1, "finishTransfer": ["a"]}
    state = {"members": {"p": row}, "design": {"palette": changed}}
    candidate = module_build._transfers(state, ["p"])["p"]
    assert candidate["solids"] == original["solids"]
    assert candidate["palette"]["a"] == changed["a"] and candidate["palette"]["b"] == original["palette"]["b"]
    for bad in ({"finishTransfer": ["b"]}, {"request": "manual edit"}, {"start": "shape"}, {"assemblyRevision": 0}):
        with pytest.raises(Problem):
            module_build._transfers({**state, "members": {"p": {**row, **bad}}}, ["p"])


def test_read_only_projection_remains_bound_across_compiler_upgrade(tmp_path):
    recipe = {"componentId": "p", "binding": "bind", "size": [1, 1, 1], "intent": "intent",
              "sheetSha256": "sheet", "draftSha256": "draft", "solids": [["box"]], "palette": _palette()}
    path = tmp_path / "projection.json"
    sheet = {"componentId": "p", "binding": "bind", "drawingMethod": "projection",
             "draftSha256": "draft", "sha256": "sheet", "path": str(tmp_path / "drawing.png")}
    for version in (17, module_lods.CONSTRUCTION_VERSION, 16, True, module_lods.CONSTRUCTION_VERSION + 1):
        path.write_text(json.dumps({**recipe, "constructionVersion": version}), encoding="utf-8")
        sheet["draftSource"] = {"path": str(path), "sha256": file_digest(path)}
        if version in (17, module_lods.CONSTRUCTION_VERSION):
            assert drawing_draft.read(sheet, "p")["constructionVersion"] == version
        else:
            with pytest.raises(Problem):
                drawing_draft.read(sheet, "p")


def test_mesh_repair_uses_exact_prior_bytes_and_is_never_a_geometry_redesign(tmp_path, monkeypatch):
    palette = _palette()
    recipe = {"purpose": "highpoly", "constructionVersion": 17, "density": 1024, "tileSize": 512,
              "solids": [["box", "a", 0, 0, 0, 10, 10, 10]], "size": [1, 1, 1], "palette": palette}
    original = tmp_path / "source.json"
    model = tmp_path / "part.glb"
    original.write_text(json.dumps(recipe), encoding="utf-8")
    model.write_bytes(solid_surfaces.export_glb(module_lods.detail_shells(recipe), palette, stage="maps",
                                               texels_per_metre=1024, tile_size=512))
    part = {"backend": "procedural", "constructionPath": str(original), "constructionSha256": file_digest(original),
            "glbPath": str(model), "sha256": file_digest(model)}
    part["checks"] = {"ok": False, "source": module_build._check_source(part),
                      "failedMetrics": [["topology", "degenerate_faces"]]}
    state = {"order": ["p", "ok"], "modulePlan": {"palette": palette}, "inputKind": "text", "assetType": "rigid_assembly",
             "built": {"p": part, "ok": {**part, "checks": {"ok": True}}}}
    scope = mesh_repair.available(state)
    assert scope == {"p": part["sha256"]}
    decision = {"action": "revise", "formValues": {"repairMesh": scope}}
    request = mesh_repair.request(state, decision, [])
    assert request["rebuild"] == ["p"] and "passed" not in request
    issues = [{"componentId": "p", "what": "missing bevel"}, {"componentId": "ok", "what": "different part"},
              {"componentId": "p", "source": "moduleCheck", "what": "technical issue"}]
    update = mesh_repair.request({**state, "verdict": {"issues": issues}}, decision, [])
    assert update["assemblyFindings"] == {"p": ["missing bevel"]} and not update["meshComparisons"]
    for change in ({"note": "Move a part"}, {"selectedParts": ["ok"]}, {"formValues": {"repairMesh": {"p": "wrong"}}}):
        with pytest.raises(Problem):
            mesh_repair.request(state, {**decision, **change}, [])
    worker = {"design": state["modulePlan"], "members": {"p": {"previous": part, "assemblyRevision": 1, "start": "mesh"}}}
    monkeypatch.setattr(ai, "ask", lambda *a, **k: pytest.fail("regenerated source"))
    assert mesh_repair.recipes(worker, ["p"]) == {"p": {**recipe, "constructionVersion": 18}}
    model.write_bytes(b"different")
    with pytest.raises(Problem):
        mesh_repair.recipes(worker, ["p"])
    assert Path(part["constructionPath"]).read_text(encoding="utf-8") == json.dumps(recipe)
