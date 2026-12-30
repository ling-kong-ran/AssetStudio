"""The two judgements are independent, with a shared decision only after both finish."""
from __future__ import annotations

import threading

import pytest

from _workflow_model3d_helpers import run_context
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import assemble, assembly_review, blockout
from core_daemon.workflow.model3d import deliver_steps as ds


def test_parallel_replay_reuses_the_successful_branch(tmp_path, monkeypatch):
    state = {"assembly": {"inspection": {"version": 1}}}
    barrier = threading.Barrier(2, timeout=10)
    calls = []

    def orbit(ctx, state, views):
        assert gates.current() is ctx
        calls.append("movie")
        if calls.count("movie") == 1:
            barrier.wait()
            raise ValueError("corrupt movie")
        return {"decision": "revise"}

    def stills():
        calls.append("stills")
        barrier.wait()
        return {"accept": True}

    monkeypatch.setattr(assemble, "_turntable", orbit)
    monkeypatch.setattr(gates, "task_id", lambda: "review-one")
    with run_context(Store(tmp_path)) as ctx:
        with pytest.raises(ValueError, match="corrupt movie"):
            assemble._independent_reviews(ctx, state, {}, stills, {})
        video, static = assemble._independent_reviews(ctx, state, {}, stills, {})
        assert video["decision"] == "revise" and static["accept"]
    assert calls.count("stills") == 1 and calls.count("movie") == 2


@pytest.mark.parametrize("cap,workers", [({"amount": 1}, 3), ({}, 1)])
def test_cap_or_one_worker_keeps_questions_in_order(cap, workers, tmp_path, monkeypatch):
    state = {"assembly": {"inspection": {"version": 1}}}
    order = []
    def orbit(*args):
        order.append("movie")
        return {"decision": "accept"}

    monkeypatch.setattr(assemble, "_turntable", orbit)
    monkeypatch.setattr(gates, "task_id", lambda: "review-one")
    monkeypatch.setattr(gates, "kept_charge", lambda ctx, key, action: action())
    with run_context(Store(tmp_path)) as ctx:
        ctx.policy = lambda: {"spendCap": cap}
        ctx.parallel_capacity = lambda: workers
        assemble._independent_reviews(ctx, state, {}, lambda: order.append("stills"), {})
    assert order == ["movie", "stills"]


def test_binding_shape_edits_to_exact_reviewed_operations():
    sources = {"q": {"solids": [["x"], ["y"]], "sha256": "a", "modelSha256": "b"}}
    verdict = {"issues": [{"componentId": "q", "from": "shape"}], "missing": []}
    raw = {"shapePatches": {"q": {"remove": [0]}}}
    assert assembly_review.shape_proposals(raw, verdict, sources) == {
        "q": {"shapePatch": {"remove": [0]}, "shapeSourceSha256": "a", "modelSha256": "b"}}
    for other in ({"issues": []}, {**verdict, "missing": ["q"]},
                  {"issues": [{"componentId": "q", "from": "mat"}]}):
        with pytest.raises(ValueError):
            assembly_review.shape_proposals(raw, other, sources)
    with pytest.raises(ValueError):
        assembly_review.shape_proposals({"shapePatches": {"other": {"remove": [0]}}}, verdict, sources)


def test_rejected_game_mesh_cannot_become_an_approved_master_proxy(tmp_path):
    state = {"low": {"rejected": True, "attempts": [{"solverFailed": True}]}}
    with run_context(Store(tmp_path)):
        prompt = ds.review_retopo(state)
        assert prompt["personOnly"] and {op["action"] for op in prompt["options"]} == {"revise", "abort"}
        with pytest.raises(Problem, match="低模"):
            ds.apply_retopo(state, {"action": "approve"})
        retry = ds.apply_retopo(state, {"action": "revise"})
        assert retry["qaRound"] == 1 and not retry["qa"]["passed"]
        assert ds.route_retopo({**state, **retry}) == "retopo"
        assert ds.route_retopo({**retry, "low": {"retopo": True}}) is None


def test_a_failed_placement_only_repair_never_approves_the_unmoved_assembly(tmp_path, monkeypatch):
    state = {"order": ["p"], "components": {"p": {"id": "p"}}, "built": {"p": {"attempts": 1}},
             "verdict": {"score": 6, "accept": False, "placementUpdates": {"p": {"placements": []}},
                         "issues": [{"componentId": "p", "from": "placement", "what": "contact"}]}}
    monkeypatch.setattr(assemble, "dry_run_rework", lambda *a, **kw: {"ok": False, "summary": ["incompatible"]})
    with run_context(Store(tmp_path)):
        review = assemble.review_highpoly(state)
        assert review["personOnly"] and "incompatible" in str(review["data"]["notes"])
        with pytest.raises(Problem, match="incompatible"):
            assemble.apply_highpoly(state, assemble.judge_highpoly(state))


def test_unreachable_remesher_target_does_not_turn_a_lod_failure_into_success(tmp_path):
    budget = 2 * ds.deliver._QUAD_RETOPO_MIN_FACES
    state = {"assetType": "rigid_assembly", "budget": {"category": "small_prop", "maxTriangles": budget - 1},
             "low": {"triangles": 24},
             "qa": {"passed": False, "faults": [{"check": "lod", "part": "", "what": "ratio", "fix": "retopo"}]}}
    with run_context(Store(tmp_path)):
        outcome = ds.apply_qa(state, ds.judge_qa(state))
        assert not outcome["passed"] and ds.route_qa({**state, **outcome}) is None
        state["budget"]["maxTriangles"] = budget
        assert ds.judge_qa(state)["action"] == "revise"


def test_level_only_failure_does_not_replace_a_valid_analytic_base(tmp_path):
    problem = {"check": "lod", "part": "", "what": "ratio", "fix": "retopo"}
    state = {"budget": {"category": "small_prop"}, "low": {"method": "analytic", "triangles": 24},
             "qa": {"passed": False, "faults": [problem]}}
    with run_context(Store(tmp_path)):
        stopped = ds.apply_qa(state, ds.judge_qa(state))
        assert not stopped["passed"] and ds.route_qa({**state, **stopped}) is None
        assert ds._retry_global_mesh(state, [{**problem, "part": "a"}])
        assert ds._retry_global_mesh(state, [problem, {**problem, "check": "topology"}])


def test_physics_runs_with_lod_and_only_reuses_unchanged_groups(tmp_path, monkeypatch):
    path = blockout.boxes_glb([{"id": "p", "centerYUp": [0, 0, 0], "sizeYUp": [1, 1, 1]}], tmp_path / "p.glb")
    state = {"low": {"method": "analytic"}, "baked": {"path": str(path), "sha256": file_digest(path)},
             "components": {"q": {"placements": [{"id": "p"}]}}}
    barrier = threading.Barrier(2, timeout=10)
    calls = []

    def collision(ctx, model, static):
        calls.append(static)
        if len(calls) == 1:
            barrier.wait()
        result = ctx.new_dir() / "colliders.json"
        result.write_text('{"colliders": []}')
        return {"colliders": {"path": str(result), "colliders": []}}

    def levels(state, ctx, src):
        barrier.wait()
        return {"lods": {"lod0Path": str(src)}}

    monkeypatch.setattr(ds, "_build_colliders", collision)
    monkeypatch.setattr(ds, "_lod_levels", levels)
    monkeypatch.setattr(ds, "_collect_declared_joints", lambda *args: {})
    with run_context(Store(tmp_path)) as ctx:
        state.update(ds.lod(state))
        ds._collision_for(state, ctx, path)
        assert calls == [{"p"}]
        state["components"]["q"]["joint"] = {"id": "a"}
        ds._collision_for(state, ctx, path)
        assert calls == [{"p"}, set()]
