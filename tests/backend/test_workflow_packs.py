"""Paid workflows (core_daemon/workflow/packs.py): the format and what it refuses, that such a workflow runs its own steps
in its own order with its own instructions, that every use checks the account, and what a restart does with its runs. The
preset store is replaced by an in-memory one here; the cloud path (entitlement, grant, decryption) is covered with the real
cloud in the private repository."""
from __future__ import annotations

import copy
import dataclasses
import json
import types

import pytest
from fastapi.testclient import TestClient

import workflow_fixture as fx
from workflow_fixture import counter, finish, node_counts, rt, wait_for  # noqa: F401
from core_daemon import i18n
from core_daemon.presets import asset_checks, library, store as preset_store
from core_daemon.api import create_app
from core_daemon.store import Problem, Store
from core_daemon.workflow import api as workflow_api, gates, packs, registry
from core_daemon.workflow.runtime import WorkflowRuntime

H = {"Authorization": "Bearer test-token"}
GLOW = "workflow.glow"
SECRET = "SECRET-INSTRUCTIONS"
BUILTIN = ("model_3d.standard", "motion.standard", "scene.standard", "sfx.make", "vfx.standard")


def text(zh: str, en: str, **more) -> dict[str, str]:
    return {"zh-CN": zh, "en": en, **more}


def steps_of_demo():
    """The demo workflow as a step set: it says what its steps read and write, and which one takes instructions."""
    base = fx.definition()
    says = {"plan": {"guided": True}, "spawn": {"writes": ("parts",)}, "assemble": {"reads": ("parts",)},
            "submit": {"writes": ("job",)}, "collect": {"reads": ("job",)}}
    main = dataclasses.replace(base.graphs["main"], nodes=tuple(
        dataclasses.replace(n, **says.get(n.id, {})) for n in base.graphs["main"].nodes))
    part = dataclasses.replace(base.graphs["part"], parent_node="spawn")
    return dataclasses.replace(base, graphs={"main": main, "part": part}, default=True)


def glow(**over) -> dict:
    """Without the paid job, grinding first, under its own names."""
    doc = {
        "format": 2, "steps": fx.WORKFLOW, "stepsVersion": 1, "version": 1,
        "stages": [{"id": "prepare", "label": text("准备", "Prepare")}, {"id": "parts"}, {"id": "ship"}],
        "graphs": {
            "main": {"entry": "grind", "nodes": [
                {"id": "grind", "stage": "prepare", "next": "plan", "label": text("先磨", "Grind first", ja="先に")},
                {"id": "plan", "stage": "prepare", "next": "spawn", "guidance": {"text": SECRET, "replace": False}},
                {"id": "spawn", "stage": "prepare", "next": "assemble"},
                {"id": "assemble", "stage": "ship", "next": "deliver"},
                {"id": "deliver", "stage": "ship", "next": None}]},
            "part": {"entry": "draw", "nodes": [
                {"id": "draw", "stage": "parts", "next": "fin"}, {"id": "fin", "stage": "parts", "next": None}]},
        },
        "keyStops": ["plan"], "everyStops": ["plan", "deliver"], "input": {"style": "glow", "size": 1},
    }
    return {**doc, **over}


def raw(doc: dict) -> bytes:
    return json.dumps(doc).encode()


def entry(doc: dict, ident: str = GLOW, **over) -> dict:
    return {"id": ident, "slug": ident.split(".")[1], "tier": "paid", "price": 30, "access": "granted", "state": "ready",
            "meta": {"domain": "demo", "starts": "prompt", "steps": doc["steps"], "stepsVersion": doc["stepsVersion"],
                     "version": doc["version"]},
            "i18n": {"zh-CN": {"name": "辉光", "description": "发光的东西"}, "en": {"name": "Glow", "description": "Glowing"}}, **over}


@pytest.fixture
def cloud(monkeypatch):
    """What the account may open, by asset id; `rows` is the catalogue."""
    held = types.SimpleNamespace(docs={GLOW: glow()}, rows=[entry(glow())], opened=[], refuse=None, signed_in=True)

    def open_(asset_id, *, purpose="viewport"):
        held.opened.append(asset_id)
        if held.refuse:
            raise held.refuse
        if asset_id not in held.docs:
            raise Problem(403, "not entitled", code="NOT_ENTITLED")
        return raw(held.docs[asset_id])

    # These are about workflows the account may open. That a paid one opens for nobody yet is in test_preset_tiers.py.
    monkeypatch.setitem(library.FAMILIES, "workflow", dataclasses.replace(library.FAMILIES["workflow"], per_use=False))
    monkeypatch.setattr(preset_store, "paid_offered", lambda: True)
    monkeypatch.setattr(preset_store, "open", open_)
    monkeypatch.setattr(preset_store, "signed_in", lambda: held.signed_in)
    monkeypatch.setattr(preset_store, "catalog", lambda family, refresh=False: held.rows)
    monkeypatch.setattr(preset_store, "public_catalog", lambda family, refresh=False: [{**r, "access": "login", "state": "login"} for r in held.rows])
    monkeypatch.setattr(preset_store, "remembered", lambda family: held.rows)
    packs.forget()
    yield held
    packs.forget()


@pytest.fixture
def paid(rt, cloud):
    registry.register(steps_of_demo())
    return cloud


# ---------------------------------------------------------------- format


@pytest.mark.parametrize("workflow", BUILTIN)
def test_every_built_in_workflow_fits_together_and_can_be_written_in_the_format(workflow):
    """Its steps say truthfully what they read and write, and its outline is something to start from."""
    registry.load_builtin()
    doc = packs.parse(raw(packs.outline(workflow)))
    base = registry.get(workflow)
    assert packs.meta_of(doc) == {"domain": base.domain, "starts": base.starts, "steps": workflow,
                                  "stepsVersion": base.version, "version": 1}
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


def test_the_order_of_the_steps_is_checked():
    registry.load_builtin()
    doc = packs.outline("model_3d.standard")
    rows = {n["id"]: n for n in doc["graphs"]["main"]["nodes"]}

    def chain(*ids):
        for one, two in zip(ids, ids[1:]):
            rows[one]["next"] = two

    def refused(match):
        with pytest.raises(Problem, match=match) as exc:
            packs.parse(raw(doc))
        assert exc.value.code == "WORKFLOW_PACK_INVALID"

    # Colliders before the levels of detail: nothing depends on the other.
    chain("paint", "collider", "lod", "qa")
    packs.parse(raw(doc))
    # Baking before the low model has its UVs.
    chain("retopo", "bake", "low_uv", "paint")
    refused("bake needs 'lowUV' from an earlier step; \\['low_uv'\\] would have to come before it")
    chain("retopo", "low_uv", "bake", "paint")
    packs.parse(raw(doc))
    # The check of the delivery sends the model back to a step that is gone.
    main = doc["graphs"]["main"]
    main["nodes"] = [n for n in main["nodes"] if n["id"] != "retopo"]
    chain("repair", "low_uv")
    refused("qa can go to \\['retopo'\\], which this workflow does not have")


def test_a_shorter_workflow_drops_steps_and_their_graphs_together():
    registry.load_builtin()
    doc = packs.outline("vfx.standard")
    main = doc["graphs"]["main"]
    # The person's decision itself says it goes on to the delivery.
    nodes = [dict(n, next=None) if n["id"] == "confirm" else n for n in main["nodes"]]
    with pytest.raises(Problem, match="goes to 'deliver' by itself"):
        packs.parse(raw({**doc, "graphs": {"main": {**main, "nodes": nodes}}}))
    doc = packs.outline("model_3d.standard")
    del doc["graphs"]["module"]
    with pytest.raises(Problem, match="graphs.module belongs to the step 'wait_parts'"):
        packs.parse(raw(doc))


def test_a_step_that_a_run_can_begin_with_has_to_be_there(rt, cloud):
    demo = steps_of_demo()
    part = dataclasses.replace(demo.graphs["part"], enters=("check",))
    registry.register(dataclasses.replace(demo, graphs={**demo.graphs, "part": part}))
    with pytest.raises(Problem, match="can start at \\['check'\\], which this workflow does not have"):
        packs.parse(raw(glow()))


def test_what_is_wrong_with_a_package_is_named(paid):
    assert packs.parse(raw(glow()))["graphs"]["main"]["entry"] == "grind"

    def change(path, value):
        doc = copy.deepcopy(glow())
        *way, last = path
        spot = doc
        for key in way:
            spot = spot[key]
        spot[last] = value
        return doc

    main = ("graphs", "main", "nodes")
    cases = [
        (change(("format",), 1), "format must be 2"), (change(("format",), None), "format must be 2"),
        (change(("extra",), 1), "unknown keys \\['extra'\\]"), (change(("steps",), "workflow.other"), "built-in workflow"),
        (change(("stepsVersion",), True), "stepsVersion"), (change(("version",), 0), "version must be"),
        (change(("stages", 0), {"id": "prepare"}), "needs a label"), (change(("stages", 1), {"id": "prepare", "label": text("a", "b")}), "no other stage"),
        (change(("stages", 0, "label"), {"zh-CN": "准备"}), "zh-CN and en"),
        (change(("stages", 0, "label"), text("a", "b", xx="c")), "zh-CN and en"),
        (glow(stages=[*glow()["stages"], {"id": "build"}]), "no step is in the stages \\['build'\\]"),
        (change(("graphs", "other"), {"entry": "x", "nodes": []}), "may hold only"), (change(("graphs",), {}), "must hold 'main'"),
        (change(("graphs", "main", "entry"), "nope"), "can start at \\['nope'\\]"), (change(("graphs", "main", "entry"), []), "entry must be"),
        (change((*main, 0, "id"), "nope"), "no step 'nope'"), (change((*main, 0, "id"), "plan"), "listed twice"),
        (change((*main, 0, "stage"), "nope"), "no stage 'nope'"), (change((*main, 0, "next"), 3), "a step or null"),
        (change((*main, 0, "next"), "submit"), "can go to \\['submit'\\]"), (change((*main, 0, "colour"), "red"), "unknown keys \\['colour'\\]"),
        (change((*main, 0, "next"), "deliver"), "nothing leads to"), (change((*main, 4, "next"), "plan"), "never comes to an end"),
        # A step that asks no model would ignore the instructions.
        (change((*main, 0, "guidance"), {"text": "x", "replace": False}), "takes no guidance; these steps do: \\['plan'\\]"),
        (change((*main, 1, "guidance"), {"text": " ", "replace": False}), "1 to 20000"), (change((*main, 1, "guidance"), {"text": "x"}), "lacks \\['replace'\\]"),
        (change(("keyStops",), ["grind"]), "nothing to confirm at \\['grind'\\]"), (change(("everyStops",), ["spawn"]), "nothing to confirm"),
        (change(("input",), []), "input must be"),
    ]
    for doc, words in cases:
        with pytest.raises(Problem, match=words) as exc:
            packs.parse(raw(doc))
        assert exc.value.code == "WORKFLOW_PACK_INVALID", words
    with pytest.raises(Problem, match="not JSON"):
        packs.parse(b"{oops")
    with pytest.raises(Problem, match="lacks \\['graphs'\\]"):
        packs.parse(raw({k: v for k, v in glow().items() if k != "graphs"}))


def test_another_version_of_the_app_or_the_steps_is_said_so(paid):
    for doc in (glow(format=3), glow(stepsVersion=2), glow(steps="demo.future")):
        with pytest.raises(Problem) as newer:
            packs.parse(raw(doc))
        assert (newer.value.status, newer.value.code) == (409, "WORKFLOW_PACK_NEEDS_UPDATE")
    registry.register(dataclasses.replace(steps_of_demo(), version=3))
    with pytest.raises(Problem) as older:
        packs.parse(raw(glow()))
    assert (older.value.status, older.value.code) == (409, "WORKFLOW_PACK_OUTDATED")


def test_the_publish_check_is_the_same_parse_and_the_entry_must_agree_with_it(paid):
    meta = entry(glow())["meta"]
    assert asset_checks.check_workflow_pack(raw(glow()), {**meta, "tags": []})["steps"] == fx.WORKFLOW
    assert asset_checks.check_workflow_pack(raw(glow()), None)
    with pytest.raises(ValueError, match="meta must hold"):
        asset_checks.check_workflow_pack(raw(glow()), {**meta, "domain": "vfx"})
    with pytest.raises(ValueError, match="format"):
        asset_checks.check_workflow_pack(raw(glow(format=1)), meta)


# ---------------------------------------------------------------- running


def test_it_runs_its_own_steps_in_its_own_order(rt, paid, counter):
    given, seen = [], []
    fx.hooks["plan"] = lambda _run: seen.append(gates.context().workflow_id)
    base = registry.get(fx.WORKFLOW)
    registry.register(dataclasses.replace(base, prepare=lambda store, data: given.append(data) or ({"worked": data} if "size" in data else data)))
    run = finish(rt, rt.start(GLOW, {"size": 5}, policy={"mode": "auto"})["run_id"])
    assert (run["workflow_id"], run["workflow_version"], run["domain"]) == (GLOW, 1, "demo") and seen == [GLOW]
    # The defaults of its input sit under what the person gave.
    assert given == [{"style": "glow", "size": 5}]
    digest = json.loads(run["output"]["digest"]["summary"])
    assert digest["trail"] == ["grind", "plan", "spawn", "assemble", "deliver"]
    assert [p[2] for p in digest["parts"]] == [["draw", "fin"], ["draw", "fin"]]
    assert not {"submit", "collect", "check"} & set(node_counts(counter))
    # They are in what the run keeps: started again, they do not come on top of it.
    finish(rt, rt.start_again(run["run_id"])["run_id"])
    assert given[1:] == [{"worked": {"style": "glow", "size": 5}}]
    # The built-in workflow beside it is what it was.
    other = finish(rt, rt.start(fx.WORKFLOW, {})["run_id"])
    assert json.loads(other["output"]["digest"]["summary"])["trail"][0] == "plan" and "submit" in node_counts(counter)


def test_it_stops_where_it_says_and_shows_its_own_names(rt, paid):
    run_id = rt.start(GLOW, {}, policy={"mode": "key"})["run_id"]
    finish(rt, run_id, "waiting_human")
    assert rt.records.pending_interrupts(run_id)[0]["node_id"] == "plan"
    shown = rt.detail(run_id)
    assert [s["label"] for s in shown["stages"]] == ["准备", "Parts", "Ship"]
    assert [n["label"] for n in shown["nodes"]][:2] == ["先磨", "Plan"]
    assert (shown["workflow"], shown["workflowLabel"], shown["fits"]) == (GLOW, "辉光", True)
    for locale, label, name in (("en", "Grind first", "Glow"), ("ja", "先に", "Glow"), ("fr", "Grind first", "Glow"), ("zh-TW", "先磨", "辉光")):
        with i18n.use_locale(locale):
            shown = rt.detail(run_id)
            assert (shown["nodes"][0]["label"], shown["workflowLabel"]) == (label, name), locale
    rt.resume(run_id, {"action": "approve"}, "in_app")
    finish(rt, run_id)


def test_the_instructions_of_a_step_are_opened_for_that_step_and_kept_nowhere(rt, paid):
    heard = {}

    def listen(name):
        fx.hooks[name] = lambda _run: heard.__setitem__(name, packs.for_current_node("BASE"))

    listen("plan"), listen("grind")
    run_id = finish(rt, rt.start(GLOW, {})["run_id"])["run_id"]
    assert heard == {"plan": "BASE\n\n" + SECRET, "grind": "BASE"}
    assert packs.for_current_node("BASE") == "BASE"  # outside a run
    paid.docs[GLOW]["graphs"]["main"]["nodes"][1]["guidance"]["replace"] = True
    finish(rt, rt.start(GLOW, {})["run_id"])
    assert heard["plan"] == SECRET
    before = len(paid.opened)
    finish(rt, rt.start(fx.WORKFLOW, {})["run_id"])
    assert heard["plan"] == "BASE" and len(paid.opened) == before
    # Neither what is kept in memory nor what is stored holds them.
    assert SECRET not in repr(packs._opened) and SECRET not in json.dumps(rt.detail(run_id), default=str)
    rt.close()
    for path in rt.store.root.rglob("*"):
        if path.is_file():
            assert SECRET.encode() not in path.read_bytes(), path


def test_a_step_with_its_own_instructions_needs_none_of_our_chapters(rt, paid):
    """Its text replaces ours completely, so a chapter that is missing on this computer does not concern it."""
    heard = {}
    ours = ("assetstudio-modeling", "assetstudio-modeling/workflow-nodes#shape")
    base = registry.get(fx.WORKFLOW)
    main = dataclasses.replace(base.graphs["main"], nodes=tuple(
        dataclasses.replace(n, skills=ours) if n.id == "plan" else n for n in base.graphs["main"].nodes))
    registry.register(dataclasses.replace(base, graphs={**base.graphs, "main": main}))
    fx.hooks["plan"] = lambda _run: heard.__setitem__("plan", gates.context().skills())
    finish(rt, rt.start(GLOW, {})["run_id"])
    assert heard["plan"] == (ours, ours), "a text that is added to ours still needs ours"
    paid.docs[GLOW] = glow(version=2)
    paid.docs[GLOW]["graphs"]["main"]["nodes"][1]["guidance"]["replace"] = True
    finish(rt, rt.start(GLOW, {})["run_id"])
    assert heard["plan"] == (ours[:1], ours[:1])


def test_an_account_that_may_not_use_it_starts_nothing(rt, paid):
    paid.refuse = Problem(403, "subscribe first", code="NOT_ENTITLED")
    with pytest.raises(Problem, match="subscribe first"):
        rt.start(GLOW, {})
    with pytest.raises(Problem) as exc:
        paid.refuse = None
        rt.start("workflow.nothing", {})
    assert exc.value.code == "NOT_ENTITLED" and rt.records.runs(domain="demo") == []


def test_a_lapsed_subscription_stops_the_next_step_and_going_on(rt, paid):
    lapsed = Problem(403, "subscription lapsed", code="NOT_ENTITLED")
    run_id = rt.start(GLOW, {}, policy={"mode": "every"})["run_id"]
    finish(rt, run_id, "waiting_human")
    paid.refuse = lapsed
    for go_on in (lambda: rt.resume(run_id, {"action": "approve"}, "in_app"), lambda: rt.rollback(run_id, node_id="plan")):
        with pytest.raises(Problem, match="lapsed"):
            go_on()
    assert rt.records.run(run_id)["status"] == "waiting_human" and rt.detail(run_id)["status"] == "waiting_human"
    paid.refuse = None
    # In the middle of a run: the step that needs its instructions fails with the reason.
    fx.hooks["plan"] = lambda _run: (setattr(paid, "refuse", lapsed), packs.for_current_node(""))
    failed = finish(rt, rt.start(GLOW, {})["run_id"], "failed")
    assert failed["error"] == "subscription lapsed"
    fx.hooks.clear()
    paid.refuse = None
    rt.recover(failed["run_id"])
    finish(rt, failed["run_id"])


def test_a_newer_version_leaves_the_runs_of_the_old_one_alone(rt, paid):
    run_id = rt.start(GLOW, {}, policy={"mode": "every"})["run_id"]
    finish(rt, run_id, "waiting_human")
    paid.docs[GLOW] = glow(version=2)
    paid.rows = [entry(glow(version=2))]
    new = finish(rt, rt.start(GLOW, {})["run_id"])
    assert new["workflow_version"] == 2
    # Both are open here, each with its own steps; the old one is shown but not continued.
    assert rt.detail(run_id)["workflowVersion"] == 1
    with pytest.raises(Problem) as exc:
        rt.resume(run_id, {"action": "approve"}, "in_app")
    assert exc.value.code == "WORKFLOW_VERSION_CHANGED"
    rt.cancel(run_id)
    rt.delete(run_id)


# ---------------------------------------------------------------- restart


@pytest.mark.parametrize("refused", [False, True])
def test_after_a_restart_an_unattended_run_goes_on_if_the_account_still_may(rt, paid, refused):
    started = []
    fx.hooks["assemble"] = lambda run_id: started.append(run_id) or rt._signal_stop({run_id}) if not started else None
    run_id = rt.start(GLOW, {}, policy={"mode": "key"})["run_id"]
    finish(rt, run_id, "waiting_human")
    rt.records.update_run(run_id, policy={**rt._policy_of(run_id), "mode": "auto"})
    rt.close()
    packs.forget()
    fx.hooks.clear()
    if refused:
        paid.refuse = Problem(403, "subscription lapsed", code="NOT_ENTITLED")
    before = len(paid.opened)
    again = WorkflowRuntime(Store(rt.store.root), bus=fx.RecordingBus())
    try:
        # Lists know its name and ask nobody.
        row = again.summary(again.records.run(run_id))
        assert (row["workflowLabel"], row["fits"], row["status"]) == ("辉光", True, "waiting_human") and len(paid.opened) == before
        again.startup()
        wait_for(lambda: len(paid.opened) > before)
        if refused:
            wait_for(lambda: any(e["payload"].get("text") == "subscription lapsed" for e in again.records.events(run_id)
                                 if e["kind"] == "log"))
            assert again.records.run(run_id)["status"] == "waiting_human"
            with pytest.raises(Problem, match="lapsed"):
                again.detail(run_id)
            again.cancel(run_id)
            again.delete(run_id)
        else:
            finish(again, run_id, "waiting_human")
            again.resume(run_id, {"action": "approve"}, "in_app")
            finish(again, run_id)
    finally:
        again.close()


# ---------------------------------------------------------------- what the app offers


@pytest.fixture
def client(tmp_path, monkeypatch, paid):
    store = Store(tmp_path / "app")
    app = create_app(store, "test-token")
    yield TestClient(app)
    workflow_api.stop(store)


def test_the_pickers_get_what_each_workflow_is_and_whether_it_can_be_used(client, paid):
    doc = glow()
    paid.rows = [entry(doc), entry(doc, "workflow.locked", access="plan", state="locked"), entry(doc, "workflow.broken", meta={"domain": "demo"}),
                 entry(doc, "workflow.typed", meta={**packs.meta_of(doc), "stepsVersion": "1"}), entry(glow(stepsVersion=2), "workflow.newer")]
    out = client.get("/production/presets?family=workflow", headers=H).json()
    assert out["skipped"] == 2
    assert [(r["id"], r["domain"], r["starts"], r["access"], r["state"], r["fits"]) for r in out["presets"]] == [
        (GLOW, "demo", "prompt", "granted", "ready", "ok"), ("workflow.locked", "demo", "prompt", "plan", "locked", "ok"),
        ("workflow.newer", "demo", "prompt", "granted", "ready", "client_outdated")]
    assert (out["presets"][0]["name"], out["presets"][0]["description"]) == ("辉光", "发光的东西") and SECRET not in json.dumps(out)
    paid.signed_in = False
    assert {r["access"] for r in client.get("/production/presets?family=workflow", headers=H).json()["presets"]} == {"login"}
    assert not paid.opened
    shape = client.get(f"/workflow/definitions/{GLOW}", headers=H).json()["definition"]
    assert shape["id"] == GLOW and [n["id"] for n in shape["nodes"]][:2] == ["grind", "plan"] and SECRET not in json.dumps(shape)
    run = client.post("/workflow/runs", headers=H, json={"workflow": GLOW, "input": {}}).json()["run"]
    assert run["workflow"] == GLOW


def test_until_subscriptions_are_open_the_app_has_none(client, paid, monkeypatch):
    monkeypatch.setattr(preset_store, "paid_offered", lambda: False)
    out = client.get("/production/presets?family=workflow", headers=H).json()
    assert (out["presets"], out["skipped"]) == ([], 0)
    refused = client.post("/workflow/runs", headers=H, json={"workflow": GLOW, "input": {}})
    assert (refused.status_code, refused.json()["code"]) == (404, "WORKFLOW_UNKNOWN")
    assert client.get(f"/workflow/definitions/{GLOW}", headers=H).status_code == 404 and not paid.opened
