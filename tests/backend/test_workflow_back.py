"""Going back, continuing and ending: a run and its parts. The demo workflow of `workflow_fixture`, no model or program."""

from __future__ import annotations

import dataclasses

import pytest

import workflow_fixture as fx
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from core_daemon.workflow import registry


def change(**graphs):
    """The demo workflow with other fields in some of its graphs."""
    demo = fx.definition()
    registry.register(dataclasses.replace(demo, graphs={
        name: dataclasses.replace(graph, **graphs.get(name, {})) for name, graph in demo.graphs.items()}))


@pytest.mark.parametrize("graph", ["main", "part"])
def test_a_run_whose_last_result_cannot_be_read_has_failed_and_can_go_on(rt, counter, graph, monkeypatch):  # noqa: F811
    fails = [True]

    def output(state):
        if fails:
            raise KeyError("name")
        return {"name": state.get("name")}

    change(**{graph: {"output": output}})
    monkeypatch.setattr(fx.gates, "wait_children", lambda jobs, wait=fx.gates.wait_children: wait(
        [{**job, "required": True} for job in jobs]))
    run_id = rt.start("demo.standard", {})["run_id"]
    failed = finish(rt, run_id, "failed")
    if graph == "part":
        failed = rt.records.run(f"{run_id}:part:a")
        assert failed["status"] == "failed" and "Finish" in failed["error"]
    else:
        assert "Deliver" in failed["error"]
        last = next(node for node in rt.detail(run_id)["nodes"] if node["id"] == "deliver")
        assert last["status"] == "failed"
    fails.clear()
    rt.recover(run_id)
    finish(rt, run_id)
    assert set(fx.node_counts(counter).items()) == {(name, 2 if name in fx.CHILD_NODES else 1)
                                                    for name in (*fx.MAIN_NODES, *fx.CHILD_NODES)}


@pytest.fixture
def answers(rt):  # noqa: F811
    """`plan`, `collect` and `deliver` each keep an answer under a key that never changes. The numbers say which one it is."""
    given: list[str] = []

    def keeping(name):
        def fn(state):
            ctx = fx.gates.context()
            fx.hold(name)
            got = ctx.kept(f"answer:{name}", lambda: given.append(name) or f"{name} {given.count(name)}")
            ctx.mark("lasting", lasting=True)
            ctx.mark("passing")
            fx.hold(f"{name}:kept")
            return {"trail": [got]}
        return fn

    demo = fx.definition().graphs["main"]
    change(main={"nodes": [dataclasses.replace(node, fn=keeping(node.id)) if node.id in ("plan", "collect", "deliver")
                           else node for node in demo.nodes]})
    return given


def trail(rt, run_id):
    return [step for step in rt._graph(rt.records.run(run_id)).get_state(rt._config(run_id)).values["trail"] if " " in step]


def test_a_step_done_again_asks_again_and_one_that_goes_on_does_not(rt, answers):  # noqa: F811
    def boom(_run_id):
        raise RuntimeError("the disk is full")

    fx.hooks["collect:kept"] = boom
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id, "failed")
    fx.hooks.clear()
    rt.recover(run_id)
    finish(rt, run_id)
    assert trail(rt, run_id) == ["plan 1", "collect 1", "deliver 1"], "going on uses the answer that is there"
    for time in (2, 3):  # the second time it goes back to the copy the first one made
        rt.rollback(run_id, node_id="collect")
        finish(rt, run_id)
        assert trail(rt, run_id) == ["plan 1", f"collect {time}", f"deliver {time}"], "what came before stays"
    rt.rollback(run_id, node_id="plan")
    wait_for(lambda: answers.count("plan") == 2)
    finish(rt, run_id)
    assert trail(rt, run_id) == ["plan 2", "collect 4", "deliver 4"]


def test_a_lasting_mark_survives_going_back(rt, answers):  # noqa: F811
    run_id = rt.start("demo.standard", {}, policy={"mode": "every"})["run_id"]
    wait_for(lambda: rt.records.run(run_id)["status"] == "waiting_human")
    seen = []
    fx.hooks["plan"] = lambda run_id: seen.append([fx.gates.context().marked(key) for key in ("lasting", "passing")])
    rt.rollback(run_id, node_id="plan")
    wait_for(lambda: seen and rt.records.run(run_id)["status"] == "waiting_human")
    assert seen == [[True, False]]
