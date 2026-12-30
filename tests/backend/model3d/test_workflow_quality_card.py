"""Scorecards must refer to the same measured version all the way to delivery."""

import copy
import json
import threading
import zipfile
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import pytest
from stage_quality_helpers import box_part, write_glb_parts

from core_daemon import game_bundle, stage_quality, texture_plan
from core_daemon.store import Problem, file_digest
from core_daemon.workflow.graphs.model_3d import quality_target
from core_daemon.workflow.model3d import assembly_review, delivery_checks, fbx_artifact, quality_card


def test_share_audit_once_when_lighting_finishes_before_cpu(tmp_path, monkeypatch):
    from core_daemon.workflow import runtime

    model = tmp_path / "model.glb"
    model.write_bytes(b"asset")
    monkeypatch.setattr(runtime, "available_memory_gb", lambda: 10)
    monkeypatch.setattr(delivery_checks.os, "process_cpu_count", lambda: 8, raising=False)
    ctx = SimpleNamespace(check_cancelled=lambda: None)
    label = ContextVar("process_owner")
    label.set("qa")
    seen = []
    gate = threading.Barrier(2)
    inspect = delivery_checks.once(lambda: seen.append(label.get()) or "ok")

    def worker():
        gate.wait(timeout=5)
        return label.get(), inspect()

    with delivery_checks.inspection_jobs(ctx, model, analytic=True) as (digest, submit):
        assert digest == file_digest(model)
        a, b = submit(worker), submit(worker)
        assert a() == b() == ("qa", "ok")
        assert inspect() == "ok"
    assert seen == ["qa"]


def test_nothing_new_is_begun_after_a_check_failed(tmp_path, monkeypatch):
    from core_daemon.workflow import runtime

    model = tmp_path / "model.glb"
    model.write_bytes(b"asset")
    monkeypatch.setattr(runtime, "available_memory_gb", lambda: 3)  # one worker beside the checks of the step
    begun, going, failed = [], threading.Event(), threading.Event()

    def first():
        begun.append("first")
        going.set()
        failed.wait(5)

    with pytest.raises(OSError, match="disk"):
        with delivery_checks.inspection_jobs(SimpleNamespace(check_cancelled=lambda: None), model, analytic=True) as (_, submit):
            submit(first)
            submit(lambda: begun.append("second"))
            assert going.wait(5)
            threading.Timer(.2, failed.set).start()
            raise OSError("disk")
    assert begun == ["first"]


def test_serial_inspection_defers_jobs_and_shares_failures(tmp_path, monkeypatch):
    from core_daemon.workflow import runtime

    model = tmp_path / "model.glb"
    model.write_bytes(b"asset")
    monkeypatch.setattr(runtime, "available_memory_gb", lambda: 1.2)
    ctx = SimpleNamespace(check_cancelled=lambda: None)
    calls = []

    def fail():
        calls.append(1)
        raise ValueError("invalid texture")

    with pytest.raises(ValueError, match="changed during delivery"):
        with delivery_checks.inspection_jobs(ctx, model, analytic=True) as (_, submit):
            invoke = delivery_checks.once(fail)
            job = submit(invoke)
            assert not calls
            for read in (job, invoke):
                with pytest.raises(ValueError, match="invalid texture"):
                    read()
            assert calls == [1]
            model.write_bytes(b"edited")


def _state(tmp_path):
    def data(name):
        p = tmp_path / name
        p.write_bytes(name.encode())
        return str(p), file_digest(p)

    ref, ref_sha = data("concept.png")
    view, view_sha = data("concept_lit.png")
    lods, lod_shas = zip(*(data(f"lod{i}.glb") for i in range(3)))
    high, high_sha = data("master.glb")
    master = {"path": high, "sha256": high_sha}
    for key in ("exchange", "engineering", "recipe"):
        master[key + "Path"], master[key + "Sha256"] = data(key)
    checks = {k: {"status": "passed"} for k in [*quality_card.GAME, *quality_card.TECHNICAL, "light_check"]}
    checks["uv"]["report"] = {"metrics": {"mappedFacePct": 100}}
    checks["lod"]["report"] = {
        "metrics": {"visualContinuity": {"passed": True}, "assemblyContinuity": {"passed": True}}
    }
    checks["textures"]["colorChecks"] = {"passed": True}
    checks["topology"]["report"] = {"metrics": {"triangles": 5500, "triangleBudget": 6000}}
    metrics = {"score": 92, "referenceSha256": ref_sha, "imageSha256": view_sha}
    return {
        "order": ["unit"],
        "components": {"unit": {"joint": {"type": "hinge"}}},
        "conceptPath": ref,
        "renders": {"conceptCamera": view},
        "master": master,
        "modulePlan": {"reviewMode": assembly_review.MODE},
        "passed": True,
        "interfaces": {"ok": True},
        "built": {"unit": {"review": {"accept": True}, "checks": {"ok": True}}},
        "verdict": {
            "grades": dict.fromkeys(assembly_review.AXES, 9.5),
            "score": 9.5,
            "accept": True,
            "evidence": {**metrics, "modelSha256": high_sha},
        },
        "low": {"method": "analytic", "masterSha256": high_sha},
        "baked": {
            "baked": True,
            "sha256": lod_shas[0],
            "parts": [{"bakeQuality": {"projectionHitRatio": 1.0, "activeUVPixels": 55, "errorPixelRatio": 0.0}}],
        },
        "qa": {
            "passed": True,
            "checks": checks,
            "modelSha256": lod_shas[0],
            "lodSha256": list(lod_shas),
            "visual": {**metrics, "frame": view, "modelSha256": lod_shas[0]},
        },
        "package": {"sha256": lod_shas[0], "files": {"unity": {"lod0": lods[0], "lods": list(lods)}}},
    }


def test_optional_physics_needs_both_a_decision_and_a_receipt(tmp_path):
    state = _state(tmp_path)
    state["qa"]["checks"]["collision"] = {"status": "not_requested"}
    assert not quality_target(state)["qualityMet"]
    state["budget"] = {"includeColliders": False}
    assert quality_target(state)["qualityMet"]
    state["qa"]["checks"].pop("collision")
    assert not quality_target(state)["qualityMet"]


def test_visual_acceptance_is_independent_of_scores_and_advice(tmp_path):
    state = _state(tmp_path)
    state["verdict"].update(visualPass=True, score=3.8, grades=dict.fromkeys(assembly_review.AXES, 3.8),
                            suggestions=[{"componentId": "unit", "from": "mat", "what": "an alternate finish"}])
    state["qa"]["visual"]["score"] = 43
    result = quality_target(state)
    assert result["card"]["score"] < 90 and result["card"]["passed"] and result["qualityMet"]
    for issue in ({"visualPass": False}, {"assessment": {"brief": {"status": "change"}}},
                  {"mediaReview": {"decision": "revise"}}, {"unverifiedParts": ["unit"]}, {"missing": ["unit"]}):
        blocked = {**state, "verdict": {**state["verdict"], **issue, "score": 10}}
        assert not quality_target(blocked)["qualityMet"]
    state["built"]["unit"]["review"]["visualPass"] = False
    assert quality_target(state)["unresolvedParts"] == ["unit"] and not quality_target(state)["qualityMet"]


def test_complete_score_and_hard_gates(tmp_path):
    state = _state(tmp_path)
    card = quality_target(state)["card"]
    assert card["score"] == 96 and card["passed"]
    assert [r["weight"] for r in card["axes"].values()] == [20, 15, 20, 15, 10, 10, 10]
    assert quality_target(state)["qualityMet"]
    for key in quality_card.TECHNICAL + quality_card.GAME + ("light_check",):
        changed = copy.deepcopy(state)
        changed["qa"]["checks"][key]["status"] = "not_run"
        assert not quality_target(changed)["qualityMet"]
    state["qa"]["visual"]["score"] = 88
    assert quality_target(state)["qualityMet"]
    state["qa"]["visual"]["score"] = 92
    state["qa"]["checks"]["lod"]["report"]["metrics"]["visualContinuity"]["passed"] = False
    result = quality_target(state)
    assert result["card"]["score"] == 96 and not result["qualityMet"]
    state["verdict"]["grades"].pop("lighting")
    assert quality_target(state)["card"]["score"] is None


@pytest.mark.parametrize("kind", [None, "other", "opening", "penetration", "motion", "texture"])
def test_review_issue_blocks_release_without_misreporting_engineering(tmp_path, kind):
    state = _state(tmp_path)
    issue = {"what": "review finding", "componentId": "unit"}
    if kind:
        issue["kind"] = kind
    state["verdict"]["issues"] = [issue]
    result = quality_target(state)
    gates = result["card"]["hardChecks"]
    assert gates["delivery"] and not gates["review"]
    assert gates["structure"] == (kind not in {"opening", "penetration", "motion"})
    assert gates["textures"] == (kind != "texture")
    assert not result["checksPassed"] and not result["qualityMet"]
    assert result["card"]["score"] == 96 and not result["card"]["passed"]


@pytest.mark.parametrize("file", ["master", "recipe", "concept", "concept_lit", "lod0", "lod2"])
def test_a_file_changed_after_the_measurement_invalidates_the_result(tmp_path, file):
    state = _state(tmp_path)
    assert quality_target(state)["qualityMet"]
    next(p for p in tmp_path.iterdir() if p.stem == file).write_bytes(b"changed")
    assert not quality_target(state)["qualityMet"]


@pytest.mark.parametrize("change", [
    pytest.param({"package": {"sha256": "other"}}, id="another-model-delivered"),
    pytest.param({"interfaces": {}}, id="interfaces-not-checked"),
    pytest.param({"built": {}}, id="part-not-built"),
    pytest.param({"verdict": {"accept": True, "visualPass": False, "score": 10}}, id="negative-review"),
])
def test_a_model_without_modules_needs_no_card_but_the_same_proofs(tmp_path, change):
    state = _state(tmp_path)
    del state["modulePlan"]
    result = quality_target(state)
    assert result["qualityMet"] and "card" not in result
    assert not quality_target({**state, **change})["qualityMet"]


def test_fbx_pack_receipt_and_corruption(tmp_path):
    folder = tmp_path / "qa" / "_" / "1"
    path = folder / "roundtrip" / "probe_work" / "unity_fbx" / "lod0.fbx"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"Kaydara FBX Binary  \x00\x1a\x00plus_payload")
    stage = tmp_path / "bundle"
    stage.mkdir()
    ctx = SimpleNamespace(root_run_id="test", runtime=SimpleNamespace(tree_dir=lambda rid: tmp_path))
    row = {"format": "fbx", "engine": "unity", "expected": {"mounts": {"a": {}}}, "exportSha256": file_digest(path), "materials": {"body": 0}}
    report = {"format": "fbx", "engine": "unity", "passed": True}
    fbx_artifact.record(folder, row, report)
    qa = {
        "modelSha256": "asset",
        "checks": {"export_roundtrip": {"reports": [report], "status": "passed", "artifactVersion": 1}},
    }
    verified = fbx_artifact.stage(ctx, qa, "unity", "asset", stage)
    assert Path(verified["fbx"]).read_bytes() == path.read_bytes() and verified["fbxMaterials"] == {"body": 0}
    assert not fbx_artifact.stage(ctx, qa, "godot", "asset", stage)
    for level in range(3):
        write_glb_parts(stage / f"lod{level}.glb", [box_part("body", (1.0, 1.0, 1.0))])
    (stage / "colliders.json").write_bytes(b"{}")
    target = tmp_path / "unity.zip"
    assert game_bundle.bundle_engines(
        stage, target, fbx=Path(verified["fbx"]), fbx_engine="unity", fbx_sha256=verified["fbxSha256"]
    )
    with zipfile.ZipFile(target) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert manifest["fbx"]["sha256"] == file_digest(path)
        assert z.read("FBX/lod0.fbx") == path.read_bytes()
    with pytest.raises(Problem):
        fbx_artifact.stage(ctx, qa, "unity", "wrong", stage)
    with pytest.raises(Problem):
        fbx_artifact.stage(ctx, qa, "unreal", "asset", stage)
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(Problem):
        fbx_artifact.stage(ctx, qa, "unity", "asset", stage)
    report["file"]["qaDirectory"] = "../"
    with pytest.raises(Problem):
        fbx_artifact.stage(ctx, qa, "unity", "asset", stage)


def test_texture_plan_uses_largest_placement_once():
    poses = [{"sizeYUp": [2, 4, 2]}, {"sizeYUp": [0.1, 0.2, 0.1]}] * 4
    scale = texture_plan.fit_scale({"placements": poses}, [1, 2, 1])
    assert scale == 2
    plan = {"detailQuadsPerM2": 20, "demandPx": 1900, "areaM2": 2, "exposedM2": 1, "sourcePx": 4096}
    world = texture_plan.fitted(plan, scale)
    assert world["areaM2"] == 8 and world["sourcePx"] == 4096
    assert world["demandPx"] > 3000 and world["localAreaM2"] == 2
    assert texture_plan.fitted(world, scale) == world
    assert texture_plan.fitted(plan, scale, authoring=True)["sourcePx"] == 8192
    assert plan["areaM2"] == 2 and "worldScale" not in plan


def test_non_improving_revision_retains_critical_work():
    a = {"id": "a", "centerYUp": [0.0, 0.0, 0.0], "sizeYUp": [4, 2, 4]}
    b = {"id": "b", "centerYUp": [0.0, 2.0, 0.0], "sizeYUp": [1, 2, 1]}
    state = {
        "history": [
            {"node": "highpoly", "measured": 62, "score": 8},
            {"node": "highpoly", "measured": 62.1, "score": 7.9},
        ],
        "reviewRound": 1,
        "targetLength": 10,
        "components": {"a": {"placements": [a]}, "b": {"placements": [b]}},
    }
    rows = {"a": [{"from": "shape", "priority": "minor"}], "b": [{"kind": "motion", "from": "shape"}]}
    assert assembly_review.stalled(state)
    assert list(assembly_review.revision_scope(state, {}, rows)) == ["b"]
    assert not assembly_review.safe_moves(state, {"b": {"placements": [{**b, "centerYUp": [0.0, 2.45, 0.0]}]}})
    assert assembly_review.safe_moves(state, {"b": {"placements": [{**b, "centerYUp": [0.1, 2.0, 0.0]}]}})
    state["history"][-1]["measured"] = 65
    assert not assembly_review.stalled(state)


def test_missing_pivot_or_colour_layer_cannot_pass_on_counts_alone():
    expected = {"mounts": {"p": {"pivot": [0, 0, 0], "parent": "body", "uvLayers": 2, "vertexColors": True}}}
    altered = {"mounts": {"p": {"pivot": [0, 0.1, 0], "parent": None, "uvLayers": 1, "vertexColors": False}}}
    result = stage_quality.check_export_roundtrip(expected, altered, fmt="fbx", engine="unity")
    failed = {c["name"] for c in result["checks"] if not c["passed"]}
    assert failed >= {"mounts_preserved", "vertex_layers_preserved"}
