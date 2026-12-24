"""The 3D workflow definition: structure, input check, and a whole run through the real runtime with fake node results
(every node function of owners B, C and D is replaced; the waiting nodes, routes, judges and plan code are real)."""

from __future__ import annotations

import dataclasses
import importlib
import sys
import time
import types
from pathlib import Path

import pytest
from PIL import Image

from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, registry
from core_daemon.workflow.model3d import plan, sheets

ALL_NODE_FUNCTIONS = {
    "deliver_steps": ["arc", "repair", "retopo", "bake", "lod", "collider", "qa", "pack", "engine"],
}


def _ensure_modules() -> list[str]:
    """Modules of the other owners that are not written yet get empty stand-ins, so this file can run meanwhile."""
    missing = []
    for name, functions in ALL_NODE_FUNCTIONS.items():
        full = f"core_daemon.workflow.model3d.{name}"
        try:
            importlib.import_module(full)
        except ImportError:
            stand_in = types.ModuleType(full)
            for fn in functions:
                setattr(stand_in, fn, lambda state: {})
            sys.modules[full] = stand_in
            missing.append(name)
    return missing


MISSING = _ensure_modules()
model_3d = importlib.import_module("core_daemon.workflow.graphs.model_3d")
DEFN = model_3d.DEFINITION


def all_specs():
    return [(g, spec) for g, graph in DEFN.graphs.items() for spec in graph.nodes]


def test_every_graph_compiles_and_every_route_target_exists():
    for name, graph in DEFN.graphs.items():
        ids = {spec.id for spec in graph.nodes}
        assert graph.entry in ids
        gates.build(graph, DEFN).compile()
        for spec in graph.nodes:
            for target in (*spec.routes, spec.next):
                assert target is None or target == "__end__" or target in ids, (name, spec.id, target)
            if spec.route:
                assert spec.routes, f"{spec.id} routes but declares no targets"


def test_visible_nodes_with_labels_and_texts_for_people():
    visible = [(g, s) for g, s in all_specs() if not s.hidden]
    assert len([s for g, s in visible if g != "module"]) == 29
    assert len([s for g, s in visible if g == "module"]) == 4
    assert len({s.id for _, s in visible}) == len(visible)
    for _, spec in visible:
        assert spec.label and spec.saves and spec.redo, spec.id
        assert any("\u4e00" <= ch <= "\u9fff" for ch in spec.label + spec.saves + spec.redo), spec.id
        assert spec.stage in {s.id for s in DEFN.stages}
        assert spec.fn is not None
    assert [s.id for s in DEFN.stages] == ["plan", "sheets", "high", "final", "delivery"]
    jargon = ("checkpoint", "state", "LangGraph", "interrupt")
    assert not [s.id for _, s in visible if any(j in s.saves + s.redo for j in jargon)]


def test_stops_hidden_nodes_and_entries():
    ids = {s.id for _, s in all_specs()}
    assert DEFN.key_stops == {"blueprint", "highpoly"} and DEFN.key_stops <= ids
    assert DEFN.every_stops == {"budget", "blueprint", "blockout", "highpoly"}
    hidden = {s.id for _, s in all_specs() if s.hidden}
    assert hidden == {"wait_sheets", "wait_parts", "choose", "ready", "picture", "website"}
    assert not hidden & (DEFN.key_stops | DEFN.every_stops)
    assert [s.id for _, s in all_specs() if s.by == "paid"] == ["website"]
    assert {s.id for _, s in all_specs() if s.by == "ai"} >= {"budget", "split", "draw", "blueprint", "shape", "picture", "highpoly"}


def test_alternative_entries_and_return_routes():
    main = {s.id: s for s in DEFN.graphs["main"].nodes}
    assert main["intake"].route({"inputKind": "edit"}) == "wait_parts"
    assert main["intake"].route({"inputKind": "model"}) == "arc"
    assert main["intake"].route({"inputKind": "sheet"}) is None and main["intake"].next == "split"
    assert main["split"].next == "blockout" and main["blockout"].next == "wait_sheets"
    assert main["blockout"].stage == "plan"
    assert main["arc"].next == "budget" and main["budget"].stage == "delivery"
    assert main["budget"].next == "repair" and main["wait_sheets"].next == "contract"
    assert main["contract"].next == "wait_parts"
    assert {"split"} <= set(main["blockout"].routes) and "wait_parts" in main["highpoly"].routes
    assert "retopo" in main["qa"].routes
    sheet_entry = DEFN.graphs["sheet"].enter
    assert sheet_entry({"sheet": {"path": "a.png"}}) == "sheetcheck" and sheet_entry({}) == "draw"
    build_entry = DEFN.graphs["build"].enter
    had = {"previous": {"materials": {"body": []}}}
    assert [build_entry({"start": st, **had}) for st in ("shape", "uv", "mat", "maps")] == ["choose", "uv", "mat", "maps"]
    part = {sp.id: sp for sp in DEFN.graphs["build"].nodes}
    assert part["choose"].route({"backend": "tripo"}) == "ready" and part["choose"].route({"backend": "blender"}) == "shape"
    # Nothing is drawn or paid for before the website can take the task.
    assert part["ready"].route({"backend": "tripo", "ready": True}) == "picture" and part["picture"].next == "website"


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "catalog")


@pytest.fixture(autouse=True)
def image_channel(monkeypatch):
    """Somebody can draw, so that a run gets to its sheets."""
    from core_daemon import ai_keys

    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda s, p=None: {
        "id": "x", "name": "fake", "protocol": "openai_image", "baseUrl": "u", "model": "m", "apiKey": "k"})


@pytest.fixture
def concept(tmp_path):
    path = tmp_path / "concept.png"
    Image.new("RGB", (200, 200), (180, 190, 200)).save(path)
    return str(path)


def test_prepare_completes_and_refuses_input(store, concept, tmp_path):
    ok = DEFN.prepare(store, {"conceptPath": concept, "assetType": "rigid_assembly", "maxTriangles": 9000,
                               "category": "architecture", "name": " fort "})
    assert ok["inputKind"] == "concept" and ok["platform"] == "pc" and ok["engines"] == ["generic"]
    assert ok["budget"] == {"maxTriangles": 9000, "category": "architecture", "source": "user", "platform": "pc"} and ok["name"] == "fort"
    assert DEFN.prepare(store, {"prompt": "an ice fort", "assetType": "rigid_assembly"})["inputKind"] == "text"
    assert DEFN.prepare(store, {"sourceAssetId": "a", "parts": ["gate"], "assetType": "rigid_assembly"})["inputKind"] == "edit"
    assert DEFN.prepare(store, {"sourceAssetId": "a", "assetType": "rigid_assembly"})["inputKind"] == "model"
    # The workshop's own input carries no structural type: it is left for the split planner, not defaulted.
    assert DEFN.prepare(store, {"prompt": "an ice fort"})["assetType"] is None
    for bad in (
        {}, {"prompt": "x", "assetType": "nope"},
        {"conceptPath": str(tmp_path / "none.png"), "assetType": "rigid_assembly"},
        {"prompt": "x", "assetType": "rigid_assembly", "platform": "console"},
        {"prompt": "x", "assetType": "rigid_assembly", "engines": ["quake"]},
        {"prompt": "x", "assetType": "rigid_assembly", "maxTriangles": 12, "category": "small_prop"},
        # The low-poly step needs the category for textures and LODs: without it the run would fail there, after paid work.
        {"prompt": "x", "assetType": "rigid_assembly", "maxTriangles": 9000},
        {"prompt": "x", "assetType": "rigid_assembly", "maxTriangles": 9000, "category": "castle"},
        {"prompt": "x", "assetType": "rigid_assembly", "category": "small_prop"},
        {"sourceAssetId": "a", "inputKind": "edit", "assetType": "rigid_assembly"},
        {"inputKind": "sheet", "prompt": "x", "assetType": "rigid_assembly"},
        {"inputKind": "nope", "assetType": "rigid_assembly"},
    ):
        with pytest.raises(Problem) as err:
            DEFN.prepare(store, bad)
        assert err.value.status == 422, bad
    import base64
    from io import BytesIO
    buf = BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format="PNG")
    stored = DEFN.prepare(store, {"imageBase64": base64.b64encode(buf.getvalue()).decode(), "assetType": "rigid_assembly"})
    assert Path(stored["conceptPath"]).is_file()


def test_paste_before_capabilities_pins_codex_model(store, concept, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text('model = "gpt-6.3-astra"\n[plugins]\nignored = true\n', encoding="utf-8")
    (store.root / "agent_cli_settings.json").write_text('{"preferredCli":"codex"}', encoding="utf-8")
    data = DEFN.prepare(store, {"conceptPath": concept, "assetType": "rigid_assembly"})
    assert data["cli"] == "codex" and data["cliModel"] == "gpt-6.3-astra"
    assert "plugins" not in data
    assert "cliModel" not in DEFN.prepare(store, {"conceptPath": concept, "assetType": "rigid_assembly", "cli": "claude"})
    with pytest.raises(Problem):
        DEFN.prepare(store, {"conceptPath": concept, "assetType": "rigid_assembly", "cli": "codex", "cliModel": "--invalid"})


def test_digest():
    done = DEFN.digest({"name": "fort", "master": {"assetId": "m1"}, "low": {"triangles": 8000}})
    assert done == {"assetId": "m1", "passed": True, "summary": "fort：8000 面", "triangles": 8000,
                    "master": {"assetId": "m1"}}
    low = DEFN.digest({"name": "fort", "passed": False, "assembly": {"triangles": 5}})
    assert low["passed"] is False and low["summary"].endswith("（未达标）") and low["assetId"] is None
    assert low["reasons"] == ["没有达到质量门槛，详情见没把握清单"]
    why = DEFN.digest({"passed": False, "verdict": {"accept": False, "score": 4, "missing": ["gate"]},
                       "qa": {"passed": False}, "blockout": {"passed": False}})
    assert why["reasons"] == ["整机复核没有通过（4 分）", "整机里缺少：gate", "交付体检没有通过", "粗模和概念图对不上"]
    assert "reasons" not in done


# ---------------------------------------------------------------- a whole run


def _approve_request(title):
    return lambda state: {"kind": "viewport_review", "title": title, "summary": title, "items": [], "assetId": None,
                          "expiresAt": None, "options": [{"action": "approve", "label": "ok", "style": "primary"}],
                          "data": {}}


def _fake_definition(concept_path: str, **real):
    """The real definition with the AI/program/paid node functions of the plan, drawing and other owners replaced.
    `real` gives a node by its id: another function for it, or None to leave the node as it is."""
    real_waits = {"wait_sheets", "wait_parts"}
    own = {s.id for s in DEFN.graphs["main"].nodes if s.fn in (plan.intake, plan.budget, plan.split, plan.contract)}

    def fake_fn(spec):
        outputs = {
            "intake": lambda s: {"inputKind": "concept", "conceptPath": concept_path, "planRound": 0},
            "budget": lambda s: {"budget": {"maxTriangles": 9000}},
            "split": lambda s: {
                "components": {c: {"id": c, "label": c.title(), "placements": []} for c in ("gate", "wall")},
                "order": ["gate", "wall"], "targetLength": 4.0, "planRound": 1},
            "contract": lambda s: {"manifestPath": None},
            "draw": lambda s: {"sheet": {"path": "sheet.png", "attempts": 1}, "round": 1},
            "sheetcheck": lambda s: {"sheet": {**s["sheet"], "check": {"ok": True, "reasons": []}}},
            "blueprint": lambda s: {"sheet": {**s["sheet"], "verdict": {"accept": True, "issues": [], "unsure": []}}},
            "choose": lambda s: {"backend": "blender"},
            "shape": lambda s: {"shape": {"glbPath": "part.glb"}, "attempt": 1},
            "partreview": lambda s: {"review": {"accept": True}, "best": {"glbPath": "part.glb"}},
            "blockout": lambda s: {"blockout": {"passed": True}},
            "join": lambda s: {"assembly": {"assetId": "asm", "triangles": 9000}},
            "highpoly": lambda s: {"verdict": {"accept": True, "score": 8}},
            "arc": lambda s: {"master": {"assetId": "m1"}},
            "pack": lambda s: {"passed": True},
        }
        return outputs.get(spec.id, lambda s: {})

    graphs = {}
    for name, graph in DEFN.graphs.items():
        nodes = []
        for spec in graph.nodes:
            if spec.id in real_waits or real.get(spec.id, spec.id) is None:
                nodes.append(spec)
            elif spec.id in real:
                nodes.append(dataclasses.replace(spec, fn=real[spec.id], review=None, judge=None, apply=None, route=None))
            elif spec.id in own or spec.id in ("draw", "sheetcheck", "blueprint"):
                nodes.append(dataclasses.replace(spec, fn=fake_fn(spec)))
            else:
                nodes.append(dataclasses.replace(
                    spec, fn=fake_fn(spec), review=_approve_request(spec.label), judge=None, apply=None, route=(
                        spec.route if spec.id == "choose" else None)))
        graphs[name] = dataclasses.replace(graph, nodes=tuple(nodes))
    return dataclasses.replace(DEFN, graphs=graphs)


def _wait(runtime, run_id, done, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        run = runtime.records.run(run_id)
        if done(run):
            return run
        time.sleep(0.05)
    raise AssertionError(f"timeout, status {runtime.records.run(run_id)['status']}")


def _run(store, concept, policy):
    from core_daemon.workflow.runtime import WorkflowRuntime

    registry.register(_fake_definition(concept))
    runtime = WorkflowRuntime.for_store(store)
    try:
        run = runtime.start("model_3d.standard", {"conceptPath": concept, "prompt": "fort", "assetType": "rigid_assembly"}, policy=policy)
        resolved = []
        deadline = time.time() + 90
        while time.time() < deadline:
            current = runtime.records.run(run["run_id"])
            if current["status"] in ("completed", "failed", "cancelled"):
                break
            for item in runtime.records.pending_interrupts(run["run_id"]):
                try:
                    runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
                except Problem as exc:  # answered between the listing and the resume
                    if exc.status != 409:
                        raise
                    continue
                resolved.append(item["node_id"])
            time.sleep(0.05)
        final = runtime.records.run(run["run_id"])
        children = runtime.records.children(run["run_id"])
        return final, children, resolved
    finally:
        runtime.close()
        registry.register(DEFN)


def test_whole_run_in_auto_mode_never_stops(store, concept):
    final, children, resolved = _run(store, concept, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert resolved == []
    assert sorted(c["child_key"] for c in children if c["graph"] == "sheet") == ["gate", "wall"]
    assert sorted(c["child_key"] for c in children if c["graph"] == "build") == ["gate", "wall"]
    assert all(c["status"] == "completed" for c in children)
    digest = final["output"]["digest"]
    assert digest["assetId"] == "m1" and digest["passed"] is True and digest["triangles"] == 9000
    assert final["final_asset_id"] == "m1"


def test_whole_run_in_key_mode_stops_at_blueprint_and_highpoly_only(store, concept):
    final, children, resolved = _run(store, concept, {"mode": "key"})
    assert final["status"] == "completed", final.get("error")
    assert sorted(resolved) == ["blueprint", "blueprint", "highpoly"]
    assert final["output"]["digest"]["assetId"] == "m1"
    assert all(c["status"] == "completed" for c in children)


@pytest.mark.parametrize("modular",[True,False])
def test_live_progress_only_counts_chosen_branch(store, concept, modular):
    from core_daemon.workflow.runtime import WorkflowRuntime

    offline = _fake_definition(concept)
    main = offline.graphs["main"]
    original = next(node for node in main.nodes if node.id=="split")
    def split(state):
        result = original.fn(state)
        if modular:
            result["modulePlan"] = {"titles":{"frame":"frame"}}
        return result
    node = dataclasses.replace(original, fn=split, review=_approve_request("Inspect route"))
    registry.register(dataclasses.replace(offline,graphs={**offline.graphs,"main":dataclasses.replace(
        main,nodes=tuple(node if n.id=="split" else n for n in main.nodes))}))
    runtime = WorkflowRuntime(store)
    try:
        rid = runtime.start("model_3d.standard",{"conceptPath":concept, "assetType": "rigid_assembly"},
                            policy={"mode":"custom","stops":{"split":True}})["run_id"]
        _wait(runtime,rid,lambda run:run["status"]=="waiting_human")
        detail = runtime.detail(rid)
        status={item["id"]:item["status"] for item in detail["nodes"]}
        assert status["module_shape"] == ("pending" if modular else "skipped")
        assert status["shape"] == ("skipped" if modular else "pending")
        assert status["draw"] == ("skipped" if modular else "pending")
        if modular:
            assert len([n for n in detail["nodes"] if n["stage"]=="high" and n["status"]!="skipped"]) == 5
    finally:
        runtime.close()


def test_split_choice_reaches_budget_and_invalid_answer_can_be_corrected(store, concept, monkeypatch):
    from core_daemon.workflow.runtime import WorkflowRuntime

    # Exercise the real split and post-archive budget around an offline
    # assembly. A form validation test must never contact a modelling service.
    offline = _fake_definition(concept)
    main = offline.graphs["main"]
    real = {n.id:n for n in DEFN.graphs["main"].nodes if n.id in ("split","budget")}
    offline = dataclasses.replace(offline,graphs={**offline.graphs,
        "main":dataclasses.replace(main,nodes=tuple(real.get(n.id,n) for n in main.nodes))})
    registry.register(offline)
    part = {"id": "wheel", "label": "wheel", "inferred": [],
            "placements": [{"id": "wheel_1", "centerYUp": [0, 0.5, 0], "sizeYUp": [1, 1, 1]}]}
    answers = iter([{"parts": [part], "targetLength": 2, "notes": ""}, {"missing": []}])
    monkeypatch.setattr(plan.agent_step, "ask_json", lambda *a, **kw: next(answers))
    runtime = WorkflowRuntime(store)
    try:
        rid = runtime.start("model_3d.standard", {"conceptPath": concept, "assetType": "rigid_assembly", "maxTriangles": 1000, "category": "small_prop"},
                            policy={"mode": "custom", "stops": {"split": True, "budget": True}})["run_id"]
        _wait(runtime, rid, lambda r: r["status"] == "waiting_human")
        detail = runtime.detail(rid)
        assert not next(n for n in detail["nodes"] if n["id"] == "intake")["canReview"]
        runtime.resume(rid, {"action": "approve", "itemDecisions": {"wheel": {"backend": "blender"}}}, "in_app")
        _wait(runtime, rid, lambda r: r["status"] == "waiting_human")
        graph = runtime._graph({"workflow_id": "model_3d.standard", "graph": "main"})
        wheel = graph.get_state(runtime._config(rid)).values["components"]["wheel"]
        assert wheel["backend"] == "blender" and wheel["backendChoice"]["by"] == "user"
        question, = runtime.detail(rid)["interrupts"]
        assert question["nodeId"] == "budget"
        decision = {"action": "approve", "interruptId": question["interruptId"]}
        with pytest.raises(Problem) as exc:
            runtime.resume(rid, {**decision, "formValues": {"maxTriangles": 123}}, "in_app")
        assert exc.value.status == 422 and runtime.detail(rid)["interrupts"] == [question]
        assert graph.get_state(runtime._config(rid)).values["master"]["assetId"] == "m1"
        monkeypatch.setattr(runtime, "_dispatch", lambda *args: None)
        runtime.resume(rid, {**decision, "formValues": {"maxTriangles": 900}}, "in_app")
        assert runtime.records.interrupt(question["interruptId"])["status"] == "resolved"
    finally:
        runtime.close()
        registry.register(DEFN)


@pytest.fixture
def flow(store, concept):
    """Starts an unattended run of the fake definition and gives the runtime back too."""
    from core_daemon.workflow.runtime import WorkflowRuntime

    runtime = WorkflowRuntime(store, workers=2)

    def start(**real):
        registry.register(_fake_definition(concept, **real))
        run = runtime.start("model_3d.standard", {"conceptPath": concept, "assetType": "rigid_assembly"},
                            policy={"mode": "auto"})
        return runtime, run["run_id"]

    try:
        yield start
    finally:
        runtime.close()
        registry.register(DEFN)


def _settled(run):
    return run["status"] in ("completed", "failed", "cancelled")


def _parts(runtime, rid, graph):
    return {c["child_key"]: c for c in runtime.records.children(rid) if c["graph"] == graph}


def test_a_drawing_that_fails_stops_the_run_and_the_retry_pays_for_that_one_only(flow, monkeypatch):
    from _workflow_model3d_helpers import fake_sheet_png
    from core_daemon import ai_keys

    drawn, refuse = [], ["Wall"]

    def generate(store, prompt, refs, **kwargs):
        part = "Wall" if "Wall - " in prompt else "Gate"
        drawn.append(part)
        if part in refuse:
            raise Problem(402, "quota used up")
        return {"imageBytes": fake_sheet_png([1.0, 1.0, 1.0]), "channelName": "fake", "model": "fake"}

    monkeypatch.setattr(ai_keys, "generate_conditioned_image", generate)
    runtime, rid = flow(draw=None)
    stopped = _wait(runtime, rid, _settled)
    sheets_ = _parts(runtime, rid, "sheet")
    assert stopped["status"] == "failed" and "Wall" in stopped["error"]
    assert sheets_["wall"]["status"] == "failed" and "quota used up" in sheets_["wall"]["error"]
    assert sheets_["gate"]["status"] == "completed" and not _parts(runtime, rid, "build")
    assert sorted(drawn) == ["Gate", "Wall"]
    refuse.clear()
    runtime.recover(rid)
    assert _wait(runtime, rid, _settled)["status"] == "completed", runtime.records.run(rid)["error"]
    assert sorted(drawn) == ["Gate", "Wall", "Wall"]


def test_the_first_step_run_again_draws_another_concept_and_the_retry_does_not(flow, tmp_path, monkeypatch):
    import image_channel as fake

    shots = []
    for shade in (40, 80):
        shots.append(tmp_path / f"{shade}.png")
        Image.new("RGB", (300, 200), (shade, 0, 0)).save(shots[-1])
    asked, given, broken = fake.channel(monkeypatch, shots), [], [True]

    def intake(state):
        update = plan.intake({"prompt": "an ice fortress", "assetType": "rigid_assembly"})
        given.append(Image.open(update["conceptPath"]).getpixel((0, 0))[0])
        if broken:
            broken.clear()
            raise Problem(500, "ended before the step was recorded")
        return {"inputKind": "concept", "conceptPath": update["conceptPath"], "planRound": 0}

    runtime, rid = flow(intake=intake)
    assert _wait(runtime, rid, _settled)["status"] == "failed"
    runtime.recover(rid)
    assert _wait(runtime, rid, _settled)["status"] == "completed", runtime.records.run(rid)["error"]
    assert given == [40, 40] and len(asked) == 1
    runtime.rollback(rid, node_id="intake")
    assert _wait(runtime, rid, _settled)["status"] == "completed", runtime.records.run(rid)["error"]
    assert given == [40, 40, 80] and len(asked) == 2


def test_nobody_to_draw_stops_the_run_before_the_first_sheet(flow, monkeypatch):
    from core_daemon import agent_cli, ai_keys

    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda s, p=None: None)
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda store, cli=None: ("claude", "mock"))
    runtime, rid = flow(draw=None)
    stopped = _wait(runtime, rid, _settled)
    assert stopped["status"] == "failed" and "2 个零件" in stopped["error"] and "AI 渠道" in stopped["error"]
    assert runtime.records.children(rid) == [] and runtime.records.doubts(rid) == []


def test_a_part_that_is_not_built_stops_the_run_and_the_retry_builds_only_that_one(flow):
    built, broken = [], ["wall"]

    def shape(state):
        cid = state["component"]["id"]
        built.append(cid)
        if cid in broken:
            raise Problem(500, "the build ended without a model")
        return {"shape": {"glbPath": "part.glb"}, "attempt": 1}

    runtime, rid = flow(shape=shape)
    stopped = _wait(runtime, rid, _settled)
    parts = _parts(runtime, rid, "build")
    assert stopped["status"] == "failed" and "Wall" in stopped["error"]
    assert parts["gate"]["status"] == "completed" and "without a model" in parts["wall"]["error"]
    broken.clear()
    runtime.recover(rid)
    assert _wait(runtime, rid, _settled)["status"] == "completed", runtime.records.run(rid)["error"]
    assert sorted(built) == ["gate", "wall", "wall"]


def test_a_part_that_waits_for_the_person_does_not_hold_up_the_others(flow):
    def ready(state):
        if state["component"]["id"] == "wall":
            gates.ask_person({"kind": "manual_action", "title": "offline", "summary": "", "items": [], "personOnly": True,
                              "options": [{"action": "approve", "label": "ok"}]})
        return {"shape": {"glbPath": "part.glb"}, "attempt": 1}

    runtime, rid = flow(shape=ready)
    _wait(runtime, rid, lambda run: runtime.records.pending_interrupts(rid)
          and _parts(runtime, rid, "build")["gate"]["status"] == "completed")
    (item,) = runtime.records.pending_interrupts(rid)
    assert item["run_id"] == _parts(runtime, rid, "build")["wall"]["run_id"]
    runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
    assert _wait(runtime, rid, _settled)["status"] == "completed", runtime.records.run(rid)["error"]


def _question(runtime, rid):
    _wait(runtime, rid, lambda run: runtime.records.pending_interrupts(rid))
    (item,) = runtime.records.pending_interrupts(rid)
    return item


def _answer(runtime, item, action):
    runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": action}, "in_app")


def test_a_question_that_was_answered_with_stop_is_asked_again_by_the_retry(flow):
    built = []

    def shape(state):
        cid = state["component"]["id"]
        built.append(cid)
        if cid == "wall":
            gates.ask_person({"kind": "manual_action", "title": "offline", "summary": "", "items": [], "personOnly": True,
                              "options": [{"action": "approve", "label": "ok"}, {"action": "abort", "label": "stop"}]})
        return {"shape": {"glbPath": "part.glb"}, "attempt": 1}

    runtime, rid = flow(shape=shape)
    _wait(runtime, rid, lambda run: _parts(runtime, rid, "build").get("gate", {}).get("status") == "completed")
    for _ in (1, 2):  # as often as the person stops
        _answer(runtime, _question(runtime, rid), "abort")
        assert _wait(runtime, rid, _settled)["status"] != "completed"
        assert runtime.records.pending_interrupts(rid) == []
        runtime.recover(rid)
    item = _question(runtime, rid)
    assert item["payload"]["title"] == "offline"
    _answer(runtime, item, "approve")
    assert _wait(runtime, rid, _settled)["status"] == "completed", runtime.records.run(rid)["error"]
    assert built.count("gate") == 1 and _parts(runtime, rid, "build")["gate"]["status"] == "completed"


def test_a_drawing_that_was_cut_off_is_asked_about_again_after_a_stop(flow, monkeypatch):
    from _workflow_model3d_helpers import fake_sheet_png
    from core_daemon import ai_keys

    drawn, silent = [], ["Wall"]

    def generate(store, prompt, refs, **kwargs):
        part = "Wall" if "Wall - " in prompt else "Gate"
        drawn.append(part)
        if part in silent:
            silent.remove(part)
            raise TimeoutError("no answer")
        return {"imageBytes": fake_sheet_png([1.0, 1.0, 1.0]), "channelName": "fake", "model": "fake"}

    monkeypatch.setattr(ai_keys, "generate_conditioned_image", generate)
    runtime, rid = flow(draw=None)
    assert _wait(runtime, rid, _settled)["status"] == "failed"
    for action in ("abort", "approve"):
        runtime.recover(rid)
        item = _question(runtime, rid)
        assert item["payload"]["title"] == "上次出图中断" and sorted(drawn) == ["Gate", "Wall"]
        _answer(runtime, item, action)
        _wait(runtime, rid, _settled)
    assert runtime.records.run(rid)["status"] == "completed", runtime.records.run(rid)["error"]
    assert sorted(drawn) == ["Gate", "Wall", "Wall"]


def test_rerun_draw_uses_parent_sheet_checkpoint(store, concept):
    from core_daemon.workflow.runtime import WorkflowRuntime

    registry.register(_fake_definition(concept))
    runtime = WorkflowRuntime(store)
    try:
        rid = runtime.start("model_3d.standard", {"conceptPath": concept, "assetType": "rigid_assembly"}, policy={"mode": "auto"})["run_id"]
        _wait(runtime, rid, lambda r: r["status"] == "completed")
        stages = {s["id"]: s["rerunNodeId"] for s in runtime.detail(rid)["stages"]}
        assert stages["sheets"] == "wait_sheets"
        runtime.rollback(rid, node_id="draw")
        _wait(runtime, rid, lambda r: r["status"] == "completed")
        assert len([c for c in runtime.records.children(rid) if c["graph"] == "sheet"]) == 4
    finally:
        runtime.close()
        registry.register(DEFN)


def test_graph_edges_follow_hidden_fanout_and_join():
    from core_daemon.workflow.api import _definition_shape

    nodes = {n["id"]: n for n in _definition_shape(DEFN)["nodes"]}
    assert nodes["budget"]["nextNodes"] == ["repair"]
    assert nodes["arc"]["nextNodes"] == ["budget"]
    assert nodes["blueprint"]["nextNodes"] == ["contract"]
    assert nodes["blueprint"]["returnsTo"] == ["draw"]
    assert nodes["split"]["nextNodes"] == ["blockout"]
    assert nodes["blockout"]["nextNodes"] == ["draw"]
    assert nodes["blockout"]["returnsTo"] == ["split"]
    assert set(nodes["contract"]["nextNodes"]) == {"shape", "uv", "module_shape"}
    assert nodes["module_review"]["nextNodes"] == ["join"]
    assert nodes["module_review"]["returnsTo"] == ["module_shape"]
    assert "module_shape" in nodes["highpoly"]["returnsTo"]
    assert nodes["partreview"]["nextNodes"] == ["join"]
    assert "arc" in nodes["intake"]["nextNodes"]
    assert "wait_parts" not in nodes["highpoly"]["returnsTo"]
