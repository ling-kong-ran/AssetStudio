"""Regression cases for measured, incremental high-poly corrections."""

import numpy as np
import pytest

from core_daemon import mesh_clearance as mc
from core_daemon import solid_bake
from core_daemon import solid_model as sm
from core_daemon.workflow.model3d import agent_step, assemble
from core_daemon.workflow.model3d import assembly_review as review


def test_workflow_separator_repair_does_not_invent_tokens_or_change_strings():
    response = '{"rows":[["one][two",1.2] [3,4],] "part":{"seen":2 "features":"YN?",}}'
    assert agent_step._unwrap(response) == {
        "rows": [["one][two", 1.2], [3, 4]],
        "part": {"seen": 2, "features": "YN?"},
    }
    for invalid in (
        '{"x":[10 20]}',
        '{"x":,}',
        '{"x":2 "x":7}',
        '{"x":[] "b":NaN}',
        '{"x":1}{"y":2}',
        '{"a":"incomplete}',
        '{"x":[1,,]}',
        '{"x":1 "y":',
        '{"x":[,]}',
    ):
        with pytest.raises(ValueError):
            agent_step._unwrap(invalid)


@pytest.mark.parametrize(
    "broken",
    [
        '{"a":{"rows":[["a]}",[1,2]]},"b":{}}',
        '{"a":{"rows":[["a]}",[1,2]]]]},"b":{}}',
    ],
)
def test_nested_close_at_record_boundary_preserves_data_and_next_module(broken):
    assert agent_step._unwrap(broken) == {"a": {"rows": [["a]}", [1, 2]]]}, "b": {}}


@pytest.mark.parametrize(
    "broken",
    [
        '{"a":{"rows":[["a]",[1,2]]},"b":{}}{"a":[]}',
        '{"a":{"rows":[[1,2]]},"a":1}',
        '{"a":{"rows":[[1,NaN]]],"b":1}}',
        '{"x":[{"y":1}',
        '{"rows":[1,2}',
    ],
)
def test_untrusted_or_truncated_plan_is_not_completed(broken):
    with pytest.raises(ValueError):
        agent_step._unwrap(broken)


def test_repair_only_malformed_flags_and_preserve_negative_evidence():
    checks = {k: [{"id": "d1", "kind": "shape", "text": "trim"}] for k in ("first", "second")}
    raw = {
        "parts": {
            "first": {"seen": 1, "features": "Y", "score": 9.2},
            "second": {"seen": 1, "features": "YY", "score": 9.4},
        },
        "grades": dict.fromkeys(review.AXES, 9.2),
        "score": 9.2,
        "issues": [],
    }

    def validate(data):
        review.repair_fields(data, checks, validate)
        return review.validate(data, assemble.make_check(list(checks))(data), checks)

    with pytest.raises(agent_step.RepairAnswer) as raised:
        validate(raw)
    fix = raised.value
    assert "first" not in fix.task
    with pytest.raises(ValueError):
        fix.validate({"repair": {"second": {"features": "Y", "seen": 3}}})
    with pytest.raises(ValueError):
        fix.validate({"repair": {"second": {"features": "N"}}})
    result = fix.validate(
        {"repair": {"second": {"features": "N", "issue": {"what": "missing trim", "from": "shape"}}}}
    )
    assert not result["accept"]
    assert result["issues"] == [{"componentId": "second", "from": "shape", "what": "missing trim"}]
    assert result["memberReviews"]["first"]["accept"]
    assert not result["memberReviews"]["second"]["accept"]


def test_review_requests_missing_global_judgment_without_rewriting_observations():
    issue = {"componentId": "arm", "what": "trim missing", "from": "shape"}
    raw = {
        "parts": {"arm": {"seen": 1, "features": "N", "score": 6.5}},
        "grades": dict.fromkeys(review.AXES, 7.5),
        "issues": [issue],
    }
    checks = {"arm": [{"id": "d1", "kind": "shape", "text": "trim"}]}
    with pytest.raises(agent_step.RepairAnswer) as error:
        review.repair_fields(raw, checks, lambda x: x)
    fix = error.value
    assert "whole-model shape" in fix.task and "trim" not in fix.task
    for change in [
        {"score": 7, "issues": []},
        {"score": 6, "grades": {}},
        {"score": True},
        {"score": 11},
    ]:
        with pytest.raises(ValueError):
            fix.validate(change)
    assert fix.validate({"score": 7.2}) == {**raw, "score": 7.2}
    del raw["grades"]["lighting"]
    with pytest.raises(agent_step.RepairAnswer) as error:
        review.repair_fields(raw, checks, lambda x: x)
    with pytest.raises(ValueError):
        error.value.validate({"score": 8, "grades": {"lighting": 7, "materials": 9}})
    restored = error.value.validate({"score": 7.2, "grades": {"lighting": 6.5}})
    assert restored["grades"] == {**raw["grades"], "lighting": 6.5}
    assert restored["issues"] == [issue] and "lighting" not in raw["grades"]


def test_review_rank_protects_structure_and_rating():
    case = {
        "score": 7.8,
        "verdict": {"evidence": {"score": 81.2}},
        "interfaces": {"ok": False, "sendBacks": [{}, {}]},
    }
    rival = {
        **case,
        "interfaces": {"ok": False, "sendBacks": [{}]},
        "score": 6.2,
        "verdict": {"evidence": {"score": 64.1}},
    }
    assert review.rank(case) > review.rank(rival)
    damaged = {**rival, "score": 9.4, "verdict": {"issues": [{"kind": "opening"}], "evidence": {"score": 87.2}}}
    assert review.rank(case) > review.rank(damaged)
    assert review.rank({**case, "interfaces": {"ok": True}}) > review.rank(case)


def test_verified_pair_repairs_take_precedence_over_rating_noise():
    def entry(score, pairs):
        rows = [{"nodes": list(pair), "measured": {"penetrationPct": 16.2}} for pair in pairs]
        return {
            "interfaces": {"ok": False, "clearanceStatus": "ready", "sendBacks": rows},
            "score": score,
            "verdict": {"evidence": {"score": 75}},
        }

    original = entry(8, [("a", "b"), ("c", "b")])
    repaired = entry(7.5, [("b", "a"), ("a", "b")])
    assert review.rank(repaired) > review.rank(original)
    assert review.rank(entry(8, [("b", "a")])) > review.rank(repaired)
    assert review.rank(original) > review.rank({"score": 9, "interfaces": {"ok": False}})


def test_regression_suspends_cosmetic_edits_but_keeps_explicit_blockers():
    state = {
        "reviewRound": 1,
        "history": [
            {"node": "highpoly", "score": 7, "measured": 78},
            {"node": "highpoly", "score": 8, "measured": 74},
        ],
        "components": {"frame": {}, "trim": {}},
    }
    rows = {"frame": [{"priority": "critical"}], "trim": [{"priority": "major"}]}
    assert review.revision_scope(state, {}, rows) == {"frame": rows["frame"]}
    state["history"][-1]["measured"] = 79
    assert not review.stalled(state)


def test_rework_focus_never_ignores_structural_defects():
    state = {"components": {str(i): {"placements": [{"sizeYUp": [1, 1, i + 1]}]} for i in range(20)}}
    rows = {k: [{"priority": "major", "from": "shape"}] for k in state["components"]}
    rows["0"][0]["kind"] = "motion"
    rows["1"][0]["kind"] = "opening"
    rows["2"][0]["priority"] = "critical"
    rows["19"][0]["priority"] = "minor"
    chosen = review.revision_scope(state, {}, rows)
    assert {"0", "1", "2", "18"} <= chosen.keys()
    assert len(chosen) <= 6 and "19" not in chosen and len(rows) == 20


def test_motion_cache_scoped_by_exact_world_points_and_triangle_order():
    p = np.eye(3)
    f = np.array([[0, 1, 2]])
    with mc.inspection() as data:

        def key(points, faces=f):
            return mc._geometry_key(points, faces)

        def make(points, faces):
            return object()

        first = mc._geometry_for(key(p), "surface", make, p, f)
        assert mc._geometry_for(key(p.copy()), "surface", make, p, f) is first
        assert mc._geometry_for(key(p), "solid", make, p, f) is not first
        assert key(p) != key(p + 1.0e-11) and key(p) != key(p, f[:, ::-1])
        assert data["faces"] == 1
    assert mc._geometry_key(p, f) is None


def test_atlas_safely_scales_tiny_faces_and_rejects_degenerate_mesh():
    recipe = [["box", "coat", 0, 0, 0, 100, 100, 100]]
    shells = sm.construct(recipe, [0.00021, 0.00022, 0.00019])
    original = shells[0].points.copy()
    uv, info = solid_bake.unwrap(shells, {"coat": []}, 128)
    assert info["chartScale"] > 1 and (np.abs(solid_bake._det(uv)) > 1.0e-14).all()
    np.testing.assert_array_equal(shells[0].points, original)
    with pytest.raises(ValueError, match="degenerate"):
        solid_bake._chart_scale(np.zeros((3, 3)), np.array([[0, 1, 2]]))


@pytest.mark.parametrize("detail", [0, 2, 4])
def test_branched_rods_share_oriented_closed_boundary(detail):
    solids = [
        ["rod", material, 0, 0, 0, *end, 4, {"n": 12}]
        for material, end in (
            ("metal", [34, 24, 0]),
            ("coat", [-34, 24, 0]),
            ("metal", [-34, -24, 0]),
            ("coat", [34, -24, 0]),
        )
    ]
    (shell,) = sm.construct(solids, [1, 0.6, 0.04], simplify=detail)
    assert set(shell.finishes) == {"metal", "coat"}
    points = shell.points[shell.faces]
    edges = np.stack([shell.faces, np.roll(shell.faces, -1, axis=1)], axis=-1).reshape(-1, 2)
    keys = edges[:, 0] * len(shell.points) + edges[:, 1]
    np.testing.assert_array_equal(np.sort(keys), np.sort(edges[:, 1] * len(shell.points) + edges[:, 0]))
    assert len(np.unique(keys)) == len(keys)
    assert len(shell.points) - len(edges) // 2 + len(points) == 2
    # The legacy recipe joins only equal finishes, leaving two distinct runs.
    legacy = sm.construct(solids, [1, 0.6, 0.04], construction_version=1)
    assert [set(s.finishes) for s in legacy] == [{"metal"}, {"coat"}]
