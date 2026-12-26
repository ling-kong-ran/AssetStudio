"""The app brings one workflow for each workshop; all are found by id, run side by side, keep their own settings, and a run
whose workflow is gone or has changed is shown but never continued on the wrong steps."""
from __future__ import annotations

import dataclasses
import sqlite3
import types

import pytest
from fastapi.testclient import TestClient

import workflow_fixture as fx
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401
from core_daemon.api import create_app
from core_daemon.i18n import _catalog, use_locale
from core_daemon.store import Problem, Store
from core_daemon.workflow import api as workflow_api, gates, policy, registry
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import WorkflowRuntime

H = {"Authorization": "Bearer test-token"}
SECOND = "other.standard"


@pytest.fixture
def second():
    """The workflow of another workshop: the same steps under other names for the person."""
    defn = dataclasses.replace(fx.definition(), id=SECOND, domain="other", label="Second")
    registry.register(defn)
    yield defn
    registry.unregister(SECOND)


def reversion(workflow: str, version: int) -> None:
    registry.register(dataclasses.replace(registry.get(workflow), version=version))


def test_ids_are_checked_and_a_workshop_has_one_workflow(rt, second):
    first = registry.get(fx.WORKFLOW)
    with pytest.raises(ValueError, match="has the workflow 'demo.standard' already"):
        registry.register(dataclasses.replace(first, id="demo.edit"))
    assert (registry.of("demo").id, registry.of("other").id) == (fx.WORKFLOW, SECOND)
    with pytest.raises(ValueError, match="what is changed"):
        registry.register(dataclasses.replace(first, target_needs=("project",)))
    with pytest.raises(ValueError, match="paid workflows"):
        registry.register(dataclasses.replace(first, id="workflow.demo"))
    for bad in ("demo", "Demo.x", "demo.", "demo x.y"):
        with pytest.raises(ValueError, match="dotted"):
            registry.register(dataclasses.replace(first, id=bad))
    # The workshop's name is not the name of a workflow.
    with pytest.raises(Problem) as exc:
        rt.start("demo", {})
    assert exc.value.code == "WORKFLOW_UNKNOWN" and SECOND in exc.value.extra["allowed"]


@pytest.mark.parametrize("workflow", ["model_3d.standard", "motion.standard", "scene.standard", "sfx.standard", "ui.standard", "vfx.standard"])
def test_every_built_in_workflow_fits_together(workflow):
    """Its steps say truthfully what they read and write, lead somewhere, and stop where there is something to confirm."""
    registry.load_builtin()
    base = registry.get(workflow)
    steps = [spec for graph in base.graphs.values() for spec in graph.nodes]
    assert base.key_stops <= base.every_stops <= {s.id for s in steps if s.review and not s.hidden}
    assert len({s.id for s in steps}) == len(steps) and {s.stage for s in steps} <= {stage.id for stage in base.stages}
    assert all(s.label and s.saves and s.redo for s in steps if not s.hidden)
    for graph in base.graphs.values():
        gates.build(graph, base).compile()
        ids, keys = {s.id for s in graph.nodes}, set(graph.state.__annotations__)
        for spec in graph.nodes:
            assert set(spec.reads) | set(spec.writes) <= keys, spec.id
            assert {*spec.routes, spec.next} <= {*ids, "__end__", None}, spec.id
            assert spec.routes or not spec.route, spec.id


def test_a_built_in_workflow_says_what_it_is_in_the_language_of_the_request():
    """Its names are written once, when its module is loaded; the list shows them to whoever asks, whoever asked first."""
    registry.load_builtin()
    source = registry.get("vfx.standard")
    for locale in ("en", "ja", "en"):
        with use_locale(locale):
            shown, words = registry.get("vfx.standard"), _catalog(locale)
        assert (shown.label, shown.summary) == (words[source.label], words[source.summary])
        assert [s.label for s in shown.stages] == [words[s.label] for s in source.stages]
        for name, graph in source.graphs.items():
            for spec, other in zip(graph.nodes, shown.graphs[name].nodes, strict=True):
                assert (other.id, other.fn) == (spec.id, spec.fn)
                assert other.label == words.get(spec.label, spec.label)
    assert registry.get("vfx.standard") is source
    assert all(defn.label and defn.summary for defn in registry.all())


def test_two_workflows_run_at_the_same_time_and_stay_apart(rt, second):
    policy.save_defaults(rt.records, {"mode": "auto", "workflows": {SECOND: "every"}})
    first_id, second_id = rt.start(fx.WORKFLOW, {})["run_id"], rt.start(SECOND, {})["run_id"]
    # The second stops at its first review, as set for that workflow, while the first goes through.
    finish(rt, second_id, "waiting_human")
    finish(rt, first_id)
    rows = {r["run_id"]: rt.summary(r) for r in rt.records.runs()}
    assert {k: (v["workflow"], v["workflowLabel"], v["workflowVersion"]) for k, v in rows.items()} == {
        first_id: (fx.WORKFLOW, "Demo", 1), second_id: (SECOND, "Second", 1)}
    assert [r["run_id"] for r in rt.records.runs(workflow=SECOND)] == [second_id]
    children = rt.records.children(first_id)
    assert children and {c["workflow_id"] for c in children} == {fx.WORKFLOW}


def test_the_steps_a_workflow_stops_at_are_set_before_it_runs(rt, second):
    chosen = {"deliver": True, "plan": False, "check": False, "assemble": False}
    saved = policy.save_defaults(rt.records, {"workflows": {SECOND: "custom"}, "stops": {SECOND: {**chosen, "gone": True, "spawn": True}}})
    assert (saved["workflows"], saved["stops"]) == ({SECOND: "custom"}, {SECOND: chosen})
    # Only that workflow, and only at that step.
    finish(rt, rt.start(fx.WORKFLOW, {})["run_id"])
    waiting = rt.start(SECOND, {})["run_id"]
    finish(rt, waiting, "waiting_human")
    assert rt.detail(waiting)["interrupts"][0]["nodeId"] == "deliver"
    # The form of all settings sends the modes without the steps: they stay. Another mode forgets them.
    assert policy.save_defaults(rt.records, {"mode": "key", "workflows": {SECOND: "custom"}})["stops"] == {SECOND: chosen}
    assert policy.save_defaults(rt.records, {"workflows": {SECOND: "every"}})["stops"] == {}
    with pytest.raises(Problem) as exc:
        policy.save_defaults(rt.records, {"workflows": {SECOND: "custom"}})
    assert exc.value.code == "INVALID_POLICY"


def test_a_run_of_a_workflow_this_app_lacks_is_listed_but_not_continued(rt, second, tmp_path):
    run_id = rt.start(SECOND, {}, policy={"mode": "every"})["run_id"]
    finish(rt, run_id, "waiting_human")
    other = finish(rt, rt.start(fx.WORKFLOW, {})["run_id"])
    registry.unregister(SECOND)
    rows = {r["run_id"]: rt.summary(r) for r in rt.records.runs()}
    assert rows[other["run_id"]]["status"] == "completed"
    assert (rows[other["run_id"]]["restartable"], rows[run_id]["restartable"]) == (True, False)
    assert (rows[run_id]["workflow"], rows[run_id]["workflowLabel"], rows[run_id]["fits"]) == (SECOND, None, False)
    # It opens, and says what is wrong instead of asking what nobody can answer.
    shown = rt.detail(run_id)
    assert "重新开始" in shown["unfit"] and SECOND not in shown["unfit"] and shown["nodes"] == [] and rt.detail(other["run_id"])["unfit"] is None
    with pytest.raises(Problem) as exc:
        rt.resume(run_id, {"action": "approve"}, "in_app")
    assert (exc.value.code, exc.value.extra["value"]) == ("WORKFLOW_UNKNOWN", SECOND)
    # A restart must not fail over it, nor touch it.
    rt.startup()
    assert rt.records.run(run_id)["status"] == "waiting_human"
    rt.cancel(run_id)
    rt.delete(run_id)
    assert run_id not in [row["run_id"] for row in rt.records.runs()]


def test_a_run_of_another_version_can_be_read_and_stopped_but_not_continued(rt):
    run_id = rt.start(fx.WORKFLOW, {}, policy={"mode": "every"})["run_id"]
    finish(rt, run_id, "waiting_human")
    reversion(fx.WORKFLOW, 2)
    assert rt.detail(run_id)["fits"] is False
    for go_on in (lambda: rt.resume(run_id, {"action": "approve"}, "in_app"), lambda: rt.recover(run_id),
                  lambda: rt.rollback(run_id, node_id="plan"), lambda: rt.set_policy(run_id, {"mode": "auto"})):
        with pytest.raises(Problem) as exc:
            go_on()
        assert exc.value.code == "WORKFLOW_VERSION_CHANGED"
    rt.startup()
    assert rt.records.run(run_id)["status"] == "waiting_human"
    rt.cancel(run_id)
    assert rt.summary(rt.records.run(run_id))["recoverable"] is False
    assert rt.records.run(rt.start(fx.WORKFLOW, {})["run_id"])["workflow_version"] == 2


def _older(path) -> None:
    """Take the database back to how it was before workflows had ids."""
    db = sqlite3.connect(path)
    db.execute("ALTER TABLE workflow_runs DROP COLUMN workflow_id")
    db.execute("ALTER TABLE workflow_runs DROP COLUMN workflow_version")
    db.commit()
    db.close()


def test_an_older_database_keeps_its_runs_and_approval_settings(rt, tmp_path):
    done = finish(rt, rt.start(fx.WORKFLOW, {})["run_id"])["run_id"]
    waiting = rt.start(fx.WORKFLOW, {}, policy={"mode": "every"})["run_id"]
    finish(rt, waiting, "waiting_human")
    rt.records.put_setting("policy_defaults", {"mode": "key", "maxRework": 3, "spendCap": {}, "domains": {"demo": "every"}})
    store = rt.store
    rt.close()
    _older(rt.records.path)

    again = WorkflowRuntime(Store(store.root), bus=fx.RecordingBus())
    try:
        assert again.summary(again.records.run(done))["workflow"] == fx.WORKFLOW
        assert policy.load_defaults(again.records) == {
            "mode": "key", "maxRework": 3, "spendCap": {}, "workflows": {fx.WORKFLOW: "every"}, "stops": {}}
        # The run that was waiting goes on where it stopped.
        again.set_policy(waiting, {"mode": "auto"})
        finish(again, waiting)
    finally:
        again.close()


def test_rows_an_older_app_adds_afterwards_get_their_workflow_too(tmp_path):
    records = Records(Store(tmp_path / "s"))
    with records.write() as db:
        # Its table has the columns now, with their defaults; the older app does not know them.
        db.execute("DROP TABLE workflow_runs")
    records = Records(Store(tmp_path / "s"))
    _older(records.path)
    Records(Store(tmp_path / "s"))
    with records.write() as db:
        db.execute("INSERT INTO workflow_runs(run_id, domain, root_run_id, created_at, updated_at, input_json)"
                   " VALUES('r', 'vfx', 'r', 1, 1, '{}')")
    assert Records(Store(tmp_path / "s")).run("r")["workflow_id"] == "vfx.standard"


@pytest.fixture
def env(tmp_path, monkeypatch, second):
    for name, value in (("WF_COUNTER", tmp_path / "c.log"), ("WF_PROVIDER", tmp_path / "p.log"), ("WF_HOLD_DIR", tmp_path)):
        monkeypatch.setenv(name, str(value))
    fx.hooks.clear()
    fx.register_demo()
    store = Store(tmp_path / "store")
    app = create_app(store, "test-token")
    yield types.SimpleNamespace(client=TestClient(app), svc=workflow_api.services(store))
    workflow_api.stop(store)
    registry.unregister(fx.WORKFLOW)


def test_the_api_starts_lists_and_describes_workflows_by_id(env):
    shapes = {d["id"]: d for d in env.client.get("/workflow/definitions", headers=H).json()["definitions"]}
    assert shapes[SECOND]["domain"] == "other" and shapes[SECOND]["version"] == 1 and shapes[SECOND]["target"] is None
    started = env.client.post("/workflow/runs", headers=H, json={"workflow": SECOND, "input": {}}).json()["run"]
    wait_for(lambda: env.svc.records.run(started["id"])["status"] == "completed")
    env.client.post("/workflow/runs", headers=H, json={"workflow": fx.WORKFLOW, "input": {}})
    listed = env.client.get(f"/workflow/runs?domain=other&workflow={SECOND}", headers=H).json()["runs"]
    assert [r["id"] for r in listed] == [started["id"]]
    # The workshop does not name a workflow, and is no longer accepted in its place.
    for body, status in (({"domain": "demo", "input": {}}, 422), ({"workflow": "demo", "input": {}}, 404)):
        assert env.client.post("/workflow/runs", headers=H, json=body).status_code == status
    for body in ({"domains": {"demo": "every"}}, {"workflows": {"demo": "every"}}):
        assert env.client.put("/workflow/defaults", headers=H, json=body).status_code in (404, 422)
