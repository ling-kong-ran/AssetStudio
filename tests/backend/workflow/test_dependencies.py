from dataclasses import replace

import pytest
from workflow_fixture import counter, finish, rt  # noqa: F401

from core_daemon.workflow import dependencies, registry


def test_only_explicit_edges_count_even_if_reordered():
    plan = {"b": ["c"], "a": [], "c": [], "joined": ["b", "a"], "other": ["a"]}
    dependencies.validate(plan)
    assert dependencies.ready(plan, []) == ["a", "c"]
    assert dependencies.ready(plan, ["c"]) == ["b", "a"]
    assert dependencies.ready(plan, {"c", "b", "a"}) == ["joined", "other"]
    assert dependencies.affected(plan, ["c"]) == {"c", "b", "joined"}
    assert dependencies.affected(dict(reversed(plan.items())), ["c"]) == {"c", "b", "joined"}
    assert dependencies.affected(plan, ["joined", "other"]) == {"joined", "other"}


@pytest.mark.parametrize("invalid", [{"x": ["x"]}, {"x": ["y"], "y": ["x"]}, {"x": ["lost"]},
                                     {"x": ["y", "y"], "y": []}, {"x": "y"}, {"": []}, {"x": [[]]}])
def test_bad_plan_does_not_start(invalid):
    with pytest.raises(ValueError):
        dependencies.validate(invalid)


@pytest.mark.parametrize("fn", [dependencies.ready, dependencies.affected])
def test_unknown_tasks_are_errors(fn):
    with pytest.raises(ValueError, match="forgotten"):
        fn({"a": []}, ["forgotten"])


def test_long_dependency_chain_does_not_use_the_call_stack():
    plan = {str(i): [str(i - 1)] if i else [] for i in range(3000)}
    dependencies.validate(plan)
    assert dependencies.affected(plan, ["0"]) == set(plan)


def test_only_previous_saved_input_is_migrated_before_fresh_overrides(rt):
    original = registry.get("demo.standard")
    old = rt.start(original.id, {"retired": True, "keep": "saved"})["run_id"]
    finish(rt, old)
    migrated = []

    def migrate(data, version):
        migrated.append((version, dict(data)))
        del data["retired"]
        return data

    # rt owns this registration and removes it on teardown. A longer-lived monkeypatch
    # would reinstall the original demo after rt removed it, leaking into later tests.
    registry.register(replace(original, version=original.version + 1, migrate_input=migrate))
    new = rt.start_again(old, input={"keep": "fresh", "retired": "fresh"})["run_id"]
    finish(rt, new)
    again = rt.start_again(new)["run_id"]
    finish(rt, again)
    assert migrated == [(original.version, {"retired": True, "keep": "saved"})]
    assert rt.records.run(old)["input"]["retired"] is True
    assert rt.records.run(again)["input"] == {"keep": "fresh", "retired": "fresh"}
