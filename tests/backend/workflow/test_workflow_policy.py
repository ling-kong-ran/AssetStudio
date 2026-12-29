from __future__ import annotations

from types import SimpleNamespace
from typing import TypedDict

import pytest

from core_daemon.store import Problem
from core_daemon.workflow import policy
from core_daemon.workflow.graphs import model_3d, vfx  # noqa: F401  (registers them)
from core_daemon.workflow.records import Records
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition


class _DummyState(TypedDict, total=False):
    step: str


DEFINITION = WorkflowDefinition(
    id="model_3d.standard", domain="model_3d", label="3D Model",
    graphs={
        "main": GraphSpec("main", _DummyState, "intake", (
            NodeSpec("intake", "Intake", "s", next="blueprint"),
            NodeSpec("blueprint", "Blueprint", "s", by="ai", next="wait_parts"),
            NodeSpec("wait_parts", "Wait Parts", "s", hidden=True, next="pack"),
            NodeSpec("pack", "Pack", "s"),
        )),
        "part": GraphSpec("part", _DummyState, "submit_paid", (
            NodeSpec("submit_paid", "Submit", "s", by="paid", hidden=True, next="shape"),
            NodeSpec("shape", "Shape", "s", by="ai"),
        )),
    },
    stages=(StageSpec("s", "S"),),
    key_stops=frozenset({"blueprint", "wait_parts"}),
    every_stops=frozenset({"intake", "blueprint", "pack", "wait_parts", "submit_paid"}),
)


def test_clean_policy_normalizes_and_validates():
    raw = {
        "mode": "custom",
        "stops": {
            "blueprint": True,
            "shape": False,
            "wait_parts": True,  # hidden -> dropped
            "unknown_node": True,  # unknown -> dropped
        },
        "maxRework": 5,
        "spendCap": {"tripoCredits": 100, "meshyCredits": 0, "tokens": None},
    }
    cleaned = policy.clean_policy(raw, DEFINITION)
    assert cleaned == {
        "mode": "custom",
        "stops": {"blueprint": True, "shape": False},
        "maxRework": 5,
        "spendCap": {},
    }
    # Input dict is untouched.
    assert "unknown_node" in raw["stops"]

    # Without defn, node ids are kept as-is.
    without_defn = policy.clean_policy({"mode": "custom", "stops": {"any_node": True}})
    assert without_defn["stops"] == {"any_node": True}
    assert without_defn["maxRework"] is None, "the settings say it"
    assert without_defn["spendCap"] == {}

    # Empty dict uses defaults.
    assert policy.clean_policy({}) == policy.DEFAULT_POLICY
    for source in ("global", "agent"):
        assert policy.clean_policy({"imageSource": source}) == {**policy.DEFAULT_POLICY, "imageSource": source}
    assert policy.clean_policy({"maxRework": 0})["maxRework"] == 0


def test_clean_policy_rejects_invalid_inputs_with_422(subtests):
    for bad in [
        ["auto"],
        {"mode": "turbo"},
        {"stops": ["blueprint"]},
        {"stops": {"blueprint": 1}},
        {"maxRework": -1},
        {"maxRework": True},
        {"imageSource": "auto"},
        {"imageSource": False},
        {"spendCap": [10]},
        {"spendCap": {"tokens": -1}},
        {"spendCap": {"tokens": float("nan")}},
        {"spendCap": {"tokens": "100"}},
        {"spendCap": {"": 10}},
    ]:
        with subtests.test(bad=bad):
            with pytest.raises(Problem) as err:
                policy.clean_policy(bad, DEFINITION)
            assert err.value.status == 422


@pytest.mark.parametrize("mode, stops, stopping", [
    ("auto", {"blueprint": True}, set()),
    ("key", {}, {"blueprint"}),
    ("every", {}, {"intake", "blueprint", "pack"}),
    ("custom", {"shape": True, "blueprint": False, "wait_parts": True, "submit_paid": True}, {"shape"}),
])
def test_a_mode_stops_at_its_own_nodes_and_never_at_a_hidden_or_unknown_one(mode, stops, stopping):
    nodes = [n.id for graph in DEFINITION.graphs.values() for n in graph.nodes] + ["unknown"]
    assert {n for n in nodes if policy.stops_at({"mode": mode, "stops": stops}, DEFINITION, n)} == stopping


def test_over_cap(subtests):
    for cap, spent, over in [
        ({}, {"tokens": 999999.0}, []),
        ({"tokens": 50}, {"tokens": 49}, []),
        ({"tokens": 50}, {"tokens": 50}, ["tokens"]),
        ({"tokens": 0}, {}, ["tokens"]),
        # Existing runs do not pause because of the retired provider limits.
        ({"tripoCredits": 50.0, "meshyCredits": 0}, {"tripoCredits": 50, "meshyCredits": 25}, []),
    ]:
        with subtests.test(cap=cap, spent=spent):
            assert policy.over_cap({"spendCap": cap}, spent) == over


def test_node_options_are_pinned_by_workflow_program_and_node(tmp_path):
    from core_daemon.workflow import registry
    from core_daemon.workflow.runtime import RunCtx

    workflow = "model_3d.standard"
    definition = registry.get(workflow)
    rec = Records(SimpleNamespace(root=tmp_path))
    def save(value, node="split", cli="antigravity"):
        return policy.save_defaults(rec, {"nodeAgents": {workflow: {node: {cli: value}}}})

    save({"model": "test-planner", "effort": "low"})
    save({"effort": "high"}, node="blueprint")
    save({"model": "second-provider"}, cli="claude")
    base = {"cli": "antigravity", "model": "original"}
    active = policy.pin_agents(rec, definition, base)
    assert active["nodeAgents"] == {"split": {"model": "test-planner", "effort": "low"}, "blueprint": {"effort": "high"}}
    root = {"workflow_id": workflow, "input": {"_selection": active}}
    ctx = RunCtx(SimpleNamespace(records=SimpleNamespace(run=lambda _: root), store=None),
                 {**root, "run_id": "r", "root_run_id": "r", "domain": "model_3d"}, None)
    ctx.node_id = "split"
    assert ctx.models == {"antigravity": "test-planner"} and ctx.node_agent["effort"] == "low"
    save(None)
    assert ctx.models == {"antigravity": "test-planner"}
    assert policy.pin_agents(rec, definition, active)["nodeAgents"] == {"blueprint": {"effort": "high"}}
    assert policy.pin_agents(rec, definition, {"cli": "claude"})["nodeAgents"]["split"]["model"] == "second-provider"
    ctx.node_id = "blueprint"
    assert ctx.node_agent["effort"] == "high" and ctx.models == {"antigravity": "original"}
    ctx.node_id = "highpoly"
    assert not ctx.node_agent and ctx.models == {"antigravity": "original"}
    ctx.workflow_id, ctx.node_id = "another", "split"
    assert not ctx.node_agent
    for value in ({"effort": "invalid"}, {"model": "--unsafe"}, {"model": "a b"}, {"other": True}, {}):
        with pytest.raises(Problem):
            save(value)
    with pytest.raises(Problem):
        save({"effort": "low"}, "blockout")
    with pytest.raises(Problem):
        save({"model": "x"}, cli="custom")


def test_defaults_load_save_and_default_policy(tmp_path):
    store = SimpleNamespace(root=tmp_path)
    rec = Records(store)
    assert policy.load_defaults(rec) == {"mode": "auto", "spendCap": {}, "workflows": {}, "stops": {}}
    assert policy.default_policy(rec, "model_3d.standard") == policy.DEFAULT_POLICY

    rec.put_setting("policy_defaults", {"spendCap": {"tripoCredits": 0, "meshyCredits": 0, "tokens": 500}})
    assert policy.load_defaults(rec)["spendCap"] == {"tokens": 500}

    shared = {"spendCap": {"tokens": 500.0}}
    modes = {"model_3d.standard": "every", "vfx.standard": "auto"}
    saved = policy.save_defaults(rec, {"mode": "key", "spendCap": {"tripoCredits": 40, "tokens": 500},
                                       "workflows": modes})
    assert saved == {"mode": "key", "workflows": modes, "stops": {}, **shared}
    # A workflow with its own mode uses it; the others fall back to the global mode.
    for name, mode in {**modes, "scene.standard": "key"}.items():
        assert policy.default_policy(rec, name) == {"mode": mode, "stops": {}, "maxRework": None, **shared}, name

    # Setting an override to None clears only that workflow; the global mode and the others stay.
    updated = policy.save_defaults(rec, {"workflows": {"model_3d.standard": None}})
    assert updated["workflows"] == {"vfx.standard": "auto"}
    reopened = Records(store)
    assert policy.load_defaults(reopened) == updated
    assert policy.default_policy(reopened, "model_3d.standard")["mode"] == "key"
    assert policy.default_policy(reopened, "vfx.standard")["mode"] == "auto"

    for bad in ("not a dict", {"mode": "custom"}, {"workflows": {"model_3d.standard": "custom"}},
                {"workflows": ["model_3d.standard"]}, {"spendCap": {"tokens": -5}}, {"maxRework": 3},
                {"stops": ["plan"]}, {"stops": {"vfx.standard": {"plan": "yes"}}}):
        with pytest.raises(Problem) as err:
            policy.save_defaults(rec, bad)
        assert err.value.status == 422, bad
