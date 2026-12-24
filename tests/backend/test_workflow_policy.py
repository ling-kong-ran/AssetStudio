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
    assert without_defn["maxRework"] == 2
    assert without_defn["spendCap"] == {}

    # Empty dict uses defaults.
    assert policy.clean_policy({}) == policy.DEFAULT_POLICY
    assert policy.clean_policy({"maxRework": 0})["maxRework"] == 0


@pytest.mark.parametrize("bad", [
    pytest.param(["auto"], id="not-an-object"),
    pytest.param({"mode": "turbo"}, id="unknown-mode"),
    pytest.param({"stops": ["blueprint"]}, id="stops-not-an-object"),
    pytest.param({"stops": {"blueprint": 1}}, id="stop-not-a-boolean"),
    pytest.param({"maxRework": -1}, id="rework-below-0"),
    pytest.param({"maxRework": 6}, id="rework-over-5"),
    pytest.param({"maxRework": True}, id="rework-not-an-integer"),
    pytest.param({"spendCap": [10]}, id="cap-not-an-object"),
    pytest.param({"spendCap": {"tokens": -1}}, id="negative-cap"),
    pytest.param({"spendCap": {"tokens": float("nan")}}, id="cap-not-finite"),
    pytest.param({"spendCap": {"tokens": "100"}}, id="cap-not-a-number"),
    pytest.param({"spendCap": {"": 10}}, id="cap-without-a-name"),
])
def test_clean_policy_rejects_invalid_inputs_with_422(bad):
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


@pytest.mark.parametrize("cap, spent, over", [
    ({}, {"tokens": 999999.0}, []),
    ({"tokens": 50}, {"tokens": 49}, []),
    ({"tokens": 50}, {"tokens": 50}, ["tokens"]),
    ({"tokens": 0}, {}, ["tokens"]),
    # Existing runs do not pause because of the retired provider limits.
    ({"tripoCredits": 50.0, "meshyCredits": 0}, {"tripoCredits": 50, "meshyCredits": 25}, []),
])
def test_over_cap(cap, spent, over):
    assert policy.over_cap({"spendCap": cap}, spent) == over


def test_defaults_load_save_and_default_policy(tmp_path):
    store = SimpleNamespace(root=tmp_path)
    rec = Records(store)
    assert policy.load_defaults(rec) == {"mode": "auto", "spendCap": {}, "maxRework": 2, "workflows": {}, "stops": {}}
    assert policy.default_policy(rec, "model_3d.standard") == policy.DEFAULT_POLICY

    rec.put_setting("policy_defaults", {"spendCap": {"tripoCredits": 0, "meshyCredits": 0, "tokens": 500}})
    assert policy.load_defaults(rec)["spendCap"] == {"tokens": 500}

    shared = {"maxRework": 3, "spendCap": {"tokens": 500.0}}
    modes = {"model_3d.standard": "every", "vfx.standard": "auto"}
    saved = policy.save_defaults(rec, {"mode": "key", "maxRework": 3, "spendCap": {"tripoCredits": 40, "tokens": 500},
                                       "workflows": modes})
    assert saved == {"mode": "key", "workflows": modes, "stops": {}, **shared}
    # A workflow with its own mode uses it; the others fall back to the global mode.
    for name, mode in {**modes, "scene.standard": "key"}.items():
        assert policy.default_policy(rec, name) == {"mode": mode, "stops": {}, **shared}, name

    # Setting an override to None clears only that workflow; the global mode and the others stay.
    updated = policy.save_defaults(rec, {"workflows": {"model_3d.standard": None}})
    assert updated["workflows"] == {"vfx.standard": "auto"}
    reopened = Records(store)
    assert policy.load_defaults(reopened) == updated
    assert policy.default_policy(reopened, "model_3d.standard")["mode"] == "key"
    assert policy.default_policy(reopened, "vfx.standard")["mode"] == "auto"

    for bad in ("not a dict", {"mode": "custom"}, {"workflows": {"model_3d.standard": "custom"}},
                {"workflows": ["model_3d.standard"]}, {"spendCap": {"tokens": -5}}, {"maxRework": 9},
                {"stops": ["plan"]}, {"stops": {"vfx.standard": {"plan": "yes"}}}):
        with pytest.raises(Problem) as err:
            policy.save_defaults(rec, bad)
        assert err.value.status == 422, bad
