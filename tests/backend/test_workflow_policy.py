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


def _make_defn(*, include_hidden_in_stops: bool = False) -> WorkflowDefinition:
    main_graph = GraphSpec(
        name="main",
        state=_DummyState,
        entry="intake",
        nodes=(
            NodeSpec(id="intake", label="Intake", stage="plan", by="program", next="blueprint"),
            NodeSpec(id="blueprint", label="Blueprint", stage="plan", by="ai", next="wait_parts"),
            NodeSpec(id="wait_parts", label="Wait Parts", stage="build", by="program", hidden=True, next="highpoly"),
            NodeSpec(id="highpoly", label="Highpoly", stage="review", by="ai", next="pack"),
            NodeSpec(id="pack", label="Pack", stage="deliver", by="program"),
        ),
    )
    child_graph = GraphSpec(
        name="part",
        state=_DummyState,
        entry="submit_paid",
        nodes=(
            NodeSpec(id="submit_paid", label="Submit", stage="build", by="paid", hidden=True, next="shape"),
            NodeSpec(id="shape", label="Shape", stage="build", by="ai"),
        ),
    )
    key_stops = {"blueprint", "highpoly"}
    every_stops = {"intake", "blueprint", "highpoly", "pack"}
    if include_hidden_in_stops:
        key_stops.add("wait_parts")
        every_stops.update({"wait_parts", "submit_paid"})
    return WorkflowDefinition(
        id="model_3d.standard", domain="model_3d",
        label="3D Model",
        graphs={"main": main_graph, "part": child_graph},
        stages=(
            StageSpec(id="plan", label="Plan"),
            StageSpec(id="build", label="Build"),
            StageSpec(id="review", label="Review"),
            StageSpec(id="deliver", label="Deliver"),
        ),
        key_stops=frozenset(key_stops),
        every_stops=frozenset(every_stops),
    )


def test_default_policy_constant():
    assert policy.DEFAULT_POLICY == {
        "mode": "auto",
        "stops": {},
        "maxRework": 2,
        "spendCap": {},
    }


def test_clean_policy_normalizes_and_validates():
    defn = _make_defn()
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
    cleaned = policy.clean_policy(raw, defn)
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


@pytest.mark.parametrize(
    "bad_raw",
    [
        None,
        "auto",
        ["auto"],
        {"mode": "turbo"},
        {"mode": 123},
        {"stops": ["blueprint"]},
        {"stops": {"blueprint": "yes"}},
        {"stops": {"blueprint": 1}},
        {"maxRework": -1},
        {"maxRework": 6},
        {"maxRework": 1.5},
        {"maxRework": True},
        {"maxRework": "2"},
        {"spendCap": [10]},
        {"spendCap": {"tokens": -1}},
        {"spendCap": {"tokens": float("nan")}},
        {"spendCap": {"tokens": float("inf")}},
        {"spendCap": {"tokens": True}},
        {"spendCap": {"tokens": "100"}},
        {"spendCap": {"": 10}},
    ],
)
def test_clean_policy_rejects_invalid_inputs_with_422(bad_raw):
    with pytest.raises(Problem) as exc_info:
        policy.clean_policy(bad_raw, _make_defn())
    assert exc_info.value.status == 422


def test_stops_at_all_modes_and_hidden_nodes():
    defn = _make_defn(include_hidden_in_stops=True)

    auto_pol = {"mode": "auto", "stops": {"blueprint": True}, "maxRework": 2, "spendCap": {}}
    for nid in ("intake", "blueprint", "wait_parts", "highpoly", "pack", "shape", "submit_paid"):
        assert policy.stops_at(auto_pol, defn, nid) is False

    key_pol = {"mode": "key", "stops": {}, "maxRework": 2, "spendCap": {}}
    assert policy.stops_at(key_pol, defn, "intake") is False
    assert policy.stops_at(key_pol, defn, "blueprint") is True
    assert policy.stops_at(key_pol, defn, "highpoly") is True
    assert policy.stops_at(key_pol, defn, "pack") is False
    assert policy.stops_at(key_pol, defn, "wait_parts") is False  # hidden even though in key_stops

    every_pol = {"mode": "every", "stops": {}, "maxRework": 2, "spendCap": {}}
    assert policy.stops_at(every_pol, defn, "intake") is True
    assert policy.stops_at(every_pol, defn, "blueprint") is True
    assert policy.stops_at(every_pol, defn, "highpoly") is True
    assert policy.stops_at(every_pol, defn, "pack") is True
    assert policy.stops_at(every_pol, defn, "shape") is False
    assert policy.stops_at(every_pol, defn, "wait_parts") is False
    assert policy.stops_at(every_pol, defn, "submit_paid") is False

    custom_pol = {
        "mode": "custom",
        "stops": {"shape": True, "wait_parts": True, "submit_paid": True, "blueprint": False},
        "maxRework": 2,
        "spendCap": {},
    }
    assert policy.stops_at(custom_pol, defn, "shape") is True
    assert policy.stops_at(custom_pol, defn, "blueprint") is False
    assert policy.stops_at(custom_pol, defn, "intake") is False
    assert policy.stops_at(custom_pol, defn, "wait_parts") is False
    assert policy.stops_at(custom_pol, defn, "submit_paid") is False
    assert policy.stops_at(custom_pol, defn, "unknown") is False


def test_with_stop_transitions_preserve_existing_stops_and_never_mutate():
    defn = _make_defn()

    # From mode "key": turning off one key stop keeps the other key stop.
    key_pol = {"mode": "key", "stops": {}, "maxRework": 3, "spendCap": {"tokens": 1000.0}}
    after_disable = policy.with_stop(key_pol, defn, "blueprint", False)
    assert key_pol["mode"] == "key"  # pure: original untouched
    assert after_disable["mode"] == "custom"
    assert after_disable["maxRework"] == 3
    assert after_disable["spendCap"] == {"tokens": 1000.0}
    assert policy.stops_at(after_disable, defn, "blueprint") is False
    assert policy.stops_at(after_disable, defn, "highpoly") is True
    assert policy.stops_at(after_disable, defn, "intake") is False

    # From mode "key": adding a stop keeps all existing key stops.
    after_add = policy.with_stop(key_pol, defn, "intake", True)
    assert after_add["mode"] == "custom"
    assert policy.stops_at(after_add, defn, "intake") is True
    assert policy.stops_at(after_add, defn, "blueprint") is True
    assert policy.stops_at(after_add, defn, "highpoly") is True
    assert policy.stops_at(after_add, defn, "pack") is False

    # From mode "auto": only the toggled node stops.
    after_auto = policy.with_stop(policy.DEFAULT_POLICY, defn, "pack", True)
    assert after_auto["mode"] == "custom"
    assert policy.stops_at(after_auto, defn, "pack") is True
    assert policy.stops_at(after_auto, defn, "blueprint") is False

    # From mode "every": turning off one node keeps the rest.
    every_pol = {"mode": "every", "stops": {}, "maxRework": 2, "spendCap": {}}
    after_every = policy.with_stop(every_pol, defn, "intake", False)
    assert after_every["mode"] == "custom"
    assert policy.stops_at(after_every, defn, "intake") is False
    assert policy.stops_at(after_every, defn, "blueprint") is True
    assert policy.stops_at(after_every, defn, "highpoly") is True
    assert policy.stops_at(after_every, defn, "pack") is True

    # From mode "custom": toggling another node keeps prior custom stops.
    after_custom = policy.with_stop(after_add, defn, "shape", True)
    assert policy.stops_at(after_custom, defn, "shape") is True
    assert policy.stops_at(after_custom, defn, "intake") is True
    assert policy.stops_at(after_custom, defn, "blueprint") is True

    # Toggling a hidden node never causes it to stop.
    after_hidden = policy.with_stop(policy.DEFAULT_POLICY, defn, "wait_parts", True)
    assert policy.stops_at(after_hidden, defn, "wait_parts") is False


def test_over_cap():
    pol_no_cap = {"mode": "auto", "stops": {}, "maxRework": 2, "spendCap": {}}
    assert policy.over_cap(pol_no_cap, {"tokens": 999999.0, "tripoCredits": 500.0}) == []

    pol_capped = {
        "mode": "auto",
        "stops": {},
        "maxRework": 2,
        "spendCap": {"tripoCredits": 50.0, "meshyCredits": 20.0, "tokens": 0.0},
    }
    # Existing runs do not pause because of legacy provider limits.
    assert policy.over_cap(pol_capped, {"tripoCredits": 50, "meshyCredits": 25}) == ["tokens"]
    assert policy.over_cap({"spendCap": {"tripoCredits": 0, "meshyCredits": 0}}, {}) == []
    assert policy.over_cap({"spendCap": {"tokens": 50}}, {"tokens": 49}) == []
    assert policy.over_cap({"spendCap": {"tokens": 50}}, {"tokens": 50}) == ["tokens"]


def test_defaults_load_save_and_default_policy(tmp_path):
    store = SimpleNamespace(root=tmp_path)
    rec = Records(store)

    initial = policy.load_defaults(rec)
    assert set(initial.keys()) == {"mode", "spendCap", "maxRework", "workflows"}
    assert initial == {"mode": "auto", "spendCap": {}, "maxRework": 2, "workflows": {}}
    assert policy.default_policy(rec, "model_3d.standard") == policy.DEFAULT_POLICY

    rec.put_setting("policy_defaults", {"spendCap": {"tripoCredits": 0, "meshyCredits": 0, "tokens": 500}})
    assert policy.load_defaults(rec)["spendCap"] == {"tokens": 500}

    saved = policy.save_defaults(
        rec,
        {
            "mode": "key",
            "maxRework": 3,
            "spendCap": {"tripoCredits": 40, "tokens": 500},
            "workflows": {"model_3d.standard": "every", "vfx.standard": "auto"},
        },
    )
    assert saved == {
        "mode": "key",
        "maxRework": 3,
        "spendCap": {"tokens": 500.0},
        "workflows": {"model_3d.standard": "every", "vfx.standard": "auto"},
    }

    # A workflow with its own mode uses it; the others fall back to global mode.
    assert policy.default_policy(rec, "model_3d.standard") == {
        "mode": "every",
        "stops": {},
        "maxRework": 3,
        "spendCap": {"tokens": 500.0},
    }
    assert policy.default_policy(rec, "vfx.standard") == {
        "mode": "auto",
        "stops": {},
        "maxRework": 3,
        "spendCap": {"tokens": 500.0},
    }
    assert policy.default_policy(rec, "sfx.standard") == {
        "mode": "key",
        "stops": {},
        "maxRework": 3,
        "spendCap": {"tokens": 500.0},
    }

    # Setting an override to None clears only that workflow; the global mode and the others stay.
    updated = policy.save_defaults(rec, {"workflows": {"model_3d.standard": None}})
    assert updated["workflows"] == {"vfx.standard": "auto"}
    assert policy.default_policy(rec, "model_3d.standard")["mode"] == "key"
    assert policy.default_policy(rec, "vfx.standard")["mode"] == "auto"

    # Reopen Records and verify persistence.
    rec2 = Records(store)
    assert policy.load_defaults(rec2) == updated
    assert policy.default_policy(rec2, "model_3d.standard")["mode"] == "key"
    assert policy.default_policy(rec2, "vfx.standard")["mode"] == "auto"

    # Invalid defaults raise Problem 422.
    for bad in (
        "not_a_dict",
        {"mode": "custom"},
        {"mode": "bad"},
        {"workflows": {"model_3d.standard": "custom"}},
        {"workflows": {"model_3d.standard": "bogus"}},
        {"workflows": ["model_3d.standard"]},
        {"spendCap": {"tokens": -5}},
        {"maxRework": 9},
    ):
        with pytest.raises(Problem) as exc_info:
            policy.save_defaults(rec, bad)
        assert exc_info.value.status == 422
