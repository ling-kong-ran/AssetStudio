"""Going back, continuing and ending: a run and its parts. The demo workflow of `workflow_fixture`, no model or program."""

from __future__ import annotations

import dataclasses
import threading
import time

import pytest

import workflow_fixture as fx
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from core_daemon.store import Problem, Store
from core_daemon.workflow import registry
from core_daemon.workflow.runtime import WorkflowRuntime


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


# ---------------------------------------------------------------- what the workflow says of its steps

def test_a_workflow_names_the_step_of_touch_ups_and_the_doubts_that_come_first(rt, counter):  # noqa: F811
    def doubting(name):
        return lambda state: fx.gates.context().doubt({"title": name, "detail": "", "severity": "low"}) or {"trail": [name]}

    demo = fx.definition()
    graphs = {**demo.graphs, "main": dataclasses.replace(demo.graphs["main"], nodes=[
        dataclasses.replace(node, fn=doubting(node.id)) if node.id in ("plan", "collect", "deliver") else node for node in demo.graphs["main"].nodes])}
    found = {}
    for step, first in ((None, ()), ("collect", ("deliver", "collect"))):
        registry.register(dataclasses.replace(demo, graphs=graphs, touch_step=step, doubts_first=first))
        run_id = rt.start("demo.standard", {})["run_id"]
        finish(rt, run_id)
        found[step] = rt.detail(run_id)
    assert (found[None]["touchUp"], found["collect"]["touchUp"]) == (False, True)
    assert [doubt["nodeId"] for doubt in found[None]["doubts"]] == ["plan", "collect", "deliver"]
    assert [doubt["nodeId"] for doubt in found["collect"]["doubts"]] == ["deliver", "collect", "plan"]


# ---------------------------------------------------------------- going back with something said


@pytest.fixture
def listens(rt):  # noqa: F811
    """`plan` and `collect` read a note. The calls of `reopen` are listed."""
    asked = []

    def reopen(before, latest, step, said):
        asked.append((step, len(before.get("trail", [])), len(latest["trail"])))
        if not said["note"]:
            raise Problem(422, "say something")
        return {"job": said["note"]}

    def noted(name):
        return lambda state: fx.bump(name) or {"trail": [f"{name} {state.get('job')}"]}

    demo = fx.definition().graphs["main"]
    change(main={"reopen": reopen, "nodes": [dataclasses.replace(node, fn=noted(node.id)) if node.id in ("plan", "collect")
                                             else node for node in demo.nodes]})
    return asked


def test_a_step_reads_what_was_said_every_time_it_is_done_again(rt, counter, listens):  # noqa: F811
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    done = len(rt._graph(rt.records.run(run_id)).get_state(rt._config(run_id)).values["trail"])
    for step, before in (("collect", 4), ("plan", 0)):
        for time, note in enumerate(("darker", "brighter", None, "red"), 1):
            rt.rollback(run_id, node_id=step, said=note and {"note": note, "items": []})
            finish(rt, run_id)
            # Without a word it is done like the last time.
            assert f"{step} {note or 'brighter'}" in trail(rt, run_id), f"{step} was left out the {time}. time"
        assert listens == [(step, before, done)] * 3
        listens.clear()
    assert fx.node_counts(counter)["collect"] == 9 and fx.node_counts(counter)["plan"] == 5


def test_what_cannot_be_read_leaves_the_run_as_it_was(rt, counter, listens):  # noqa: F811
    run_id = rt.start("demo.standard", {})["run_id"]
    before = finish(rt, run_id)
    events = rt.detail(run_id)["lastSeq"]
    with pytest.raises(Problem, match="say something"):
        rt.rollback(run_id, node_id="collect", said={"note": "", "items": []})
    change(main={"reopen": None})
    with pytest.raises(Problem) as deaf:
        rt.rollback(run_id, node_id="collect", said={"note": "darker", "items": []})
    assert (deaf.value.status, deaf.value.code) == (422, "WORKFLOW_SAID_UNREAD")
    assert rt.records.run(run_id) == before and rt.detail(run_id)["lastSeq"] == events


def test_values_that_would_lead_to_another_step_are_refused_and_nothing_has_changed(rt, counter):  # noqa: F811
    """The step before chooses the next one again once the values are in the state."""
    demo = fx.definition().graphs["main"]
    change(main={"reopen": lambda before, latest, step, said: {"job": "elsewhere"}, "nodes": [
        dataclasses.replace(node, route=lambda s: "deliver" if s["job"] == "elsewhere" else None, routes=("deliver",))
        if node.id == "submit" else node for node in demo.nodes]})
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    ran = fx.node_counts(counter)
    with pytest.raises(RuntimeError, match="deliver"):
        rt.rollback(run_id, node_id="collect", said={"note": "x", "items": []})
    now = rt.records.run(run_id)
    assert now["status"] == "completed" and now["output"]["digest"] and fx.node_counts(counter) == ran
    assert [node["status"] for node in rt.detail(run_id)["nodes"]] == ["done"] * 8
    rt.rollback(run_id, node_id="collect")
    finish(rt, run_id)
    assert fx.node_counts(counter)["collect"] == 2


# ---------------------------------------------------------------- what the page offers


def offered(rt, run_id):
    """What the detail of a run says can be done with it and with its parts, by the last piece of the id."""
    shown = rt.detail(run_id)
    return {"": ([node["id"] for node in shown["nodes"] if node["canRedo"]], shown["recoverable"], shown["stopping"])} | {
        part["componentId"] or part["id"].rpartition(":")[2]:
            ([step["id"] for step in part["steps"] if step["canRedo"]], part["recoverable"], part["stopping"])
        for part in shown["children"]}


def refused(call):
    try:
        call()
    except Problem as exc:
        return exc.status in (404, 409)
    return False


def test_what_is_offered_for_a_part_follows_what_the_run_can_do(rt, counter):  # noqa: F811
    """A part at work, one that failed, one that is done; then the run at work behind them; then all of it done."""
    part, later, broken = threading.Event(), threading.Event(), [True]

    def draw(run_id):
        if run_id.endswith(":a"):
            assert part.wait(30)
        elif broken:
            raise RuntimeError("no luck")

    fx.hooks.update(draw=draw, collect=lambda run_id: later.wait(30))
    run_id = rt.start("demo.standard", {})["run_id"]

    def stands(key, status):
        part = rt.records.run(f"{run_id}:part:{key}")
        return part is not None and part["status"] == status

    wait_for(lambda: stands("b", "failed") and stands("a", "running"))
    assert offered(rt, run_id) == {"": (["plan"], False, False), "a": ([], False, False), "b": (["draw"], True, False)}
    states = {part["id"][-1]: [step["status"] for step in part["steps"]] for part in rt.detail(run_id)["children"]}
    assert states == {"a": ["running", "pending", "pending"], "b": ["failed", "pending", "pending"]}
    broken.clear()
    rt.recover(f"{run_id}:part:b")
    wait_for(lambda: stands("b", "completed"))
    assert offered(rt, run_id)["b"] == (["draw", "check", "fin"], False, False)

    part.set()
    wait_for(lambda: fx.node_counts(counter).get("collect") == 1)
    assert offered(rt, run_id) == {"": ([], False, False), "a": ([], False, False), "b": ([], False, False)}
    assert all(refused(lambda: rt.rollback(f"{run_id}:part:{key}", node_id="check")) for key in "ab")
    later.set()
    finish(rt, run_id)
    done = offered(rt, run_id)
    assert done["a"] == done["b"] == (["draw", "check", "fin"], False, False)
    assert done[""][0] == ["plan", "assemble", "collect", "grind", "deliver"]
    rt.rollback(f"{run_id}:part:a", node_id="check")
    finish(rt, run_id)
    assert fx.counts(counter)[(f"{run_id}:part:a", "check")] == 2 and fx.counts(counter)[(f"{run_id}:part:b", "check")] == 1


def test_a_stopped_run_is_stopping_until_its_step_has_ended_and_says_when(rt, counter):  # noqa: F811
    entered, ends = threading.Event(), threading.Event()

    def deaf(_run_id):
        entered.set()
        ends.wait(30)

    fx.hooks["collect"] = deaf
    run_id = rt.start("demo.standard", {})["run_id"]
    assert entered.wait(30)
    rt.cancel(run_id)
    shown = rt.detail(run_id)
    assert (shown["status"], shown["stopping"], shown["recoverable"]) == ("cancelled", True, True)
    assert offered(rt, run_id)[""][0] == [] and refused(lambda: rt.rollback(run_id, node_id="plan"))
    ends.set()
    # The page reads the run again when an event comes: the last one has to come when the run is at rest.
    wait_for(lambda: [e["payload"] for e in rt.records.events(run_id, after=shown["lastSeq"])][-1:] == [{"status": "cancelled"}])
    assert not rt._active
    after = rt.detail(run_id)
    assert not after["stopping"] and "plan" in offered(rt, run_id)[""][0]
    fx.hooks.clear()
    rt.recover(run_id)
    finish(rt, run_id)


# ---------------------------------------------------------------- the start of the app


@pytest.mark.parametrize("step", ["collect", "draw"])
def test_a_run_the_app_never_survives_is_not_taken_up_for_ever(tmp_path, monkeypatch, counter, step):  # noqa: F811
    """A step of the run itself, and one of its parts: the app ends each time it is at work. A run that is asked for by hand
    gets one more try each time, and a step that is finished starts the count anew."""
    monkeypatch.setenv("WF_COUNTER", str(counter))
    monkeypatch.setenv("WF_PROVIDER", str(tmp_path / "provider.log"))
    fx.register_demo()
    entered, ends = threading.Event(), [True]

    def never(_run_id):
        entered.set()
        if ends:
            fx.gates.context().cancel.wait(30)
            fx.gates.context().check_cancelled()

    fx.hooks[step] = never
    store = Store(tmp_path / "store")
    runtimes = [WorkflowRuntime(store)]

    def start_app():
        runtimes[-1].close()
        entered.clear()
        runtimes.append(WorkflowRuntime(store))
        runtimes[-1].startup()
        return runtimes[-1]

    try:
        run_id = runtimes[0].start("demo.standard", {}, policy={"mode": "auto"})["run_id"]
        assert entered.wait(30)
        wait_for(lambda: step == "collect" or len(runtimes[0]._active) == 2)
        for _ in range(2):
            assert start_app() and entered.wait(30), "it goes on by itself"
            time.sleep(0.3)
        for _ in range(2):
            app = start_app()
            shown = app.detail(run_id)
            assert shown["status"] == "interrupted" and shown["recoverable"] and "3" in shown["error"]
            assert not app._active and not entered.is_set()
        app.recover(run_id)
        assert entered.wait(30) and app.detail(run_id)["error"] is None
        time.sleep(0.3)
        app = start_app()
        assert app.detail(run_id)["status"] == "interrupted" and "4" in app.detail(run_id)["error"] and not entered.is_set()
        ends.clear()
        app.recover(run_id)
        finish(app, run_id)
        assert app.detail(run_id)["error"] is None and app.records.starts_in_vain(run_id) == 0
    finally:
        runtimes[-1].close()
        registry.unregister("demo.standard")
        fx.hooks.clear()


# ---------------------------------------------------------------- deleting


def test_a_workflow_is_told_before_its_run_is_deleted_and_can_prevent_it(rt):  # noqa: F811
    told, refuses = [], [True]

    def on_delete(store, run):
        assert store is rt.store and rt.records.run(run["run_id"]) and rt.detail(run["root_run_id"])["digest"]
        told.append(run["run_id"].partition(":")[2])
        if refuses and run["child_key"] == "b":
            raise Problem(503, "not reachable")

    registry.register(dataclasses.replace(fx.definition(), on_delete=on_delete))
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    folder = rt.tree_dir(run_id)
    wait_for(lambda: not rt._active)
    before = rt.detail(run_id)
    with pytest.raises(Problem, match="not reachable"):
        rt.delete(run_id)
    assert told == ["", "part:a", "part:b"] and rt.detail(run_id) == before and folder.is_dir()
    with pytest.raises(Problem) as part:
        rt.delete(f"{run_id}:part:a")
    assert part.value.status == 409 and rt.detail(run_id) == before
    refuses.clear()
    rt.delete(run_id)
    assert rt.records.run(run_id) is None and not folder.exists() and len(told) == 6


def test_a_run_is_started_again_before_it_is_deleted_or_not_at_all(rt, monkeypatch):  # noqa: F811
    """The input is checked while the old run is being deleted: what it names must still be there then."""
    checking, checked = threading.Event(), []

    def prepare(store, given):
        if given.get("old"):
            checking.set()
            time.sleep(0.5)
            checked.append(rt.records.run(given["old"]) is not None)
        return given

    registry.register(dataclasses.replace(fx.definition(), prepare=prepare))
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    wait_for(lambda: not rt._active)
    rt.records.update_run(run_id, input={"old": run_id})
    begun = []
    again = threading.Thread(target=lambda: begun.append(rt.start_again(run_id)["run_id"]))
    again.start()
    assert checking.wait(20)
    rt.delete(run_id)
    again.join(20)
    assert checked == [True] and finish(rt, begun[0]) and rt.records.run(run_id) is None
    with pytest.raises(Problem) as gone:
        rt.start_again(run_id)
    assert gone.value.status == 404
