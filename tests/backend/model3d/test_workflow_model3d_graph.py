"""The 3D workflow definition: its order, its input check, and a whole run through the real runtime with fake node results
(only the waiting nodes, routes, judges and plan code are real)."""

from __future__ import annotations

import base64
import dataclasses
import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

import image_channel
from _workflow_model3d_helpers import answered, fake_sheet_png
from core_daemon.ai import agent, channels, programs
from core_daemon.ai.work import Helper
from core_daemon.store import Problem, Store
from core_daemon.website_task import Outcome
from core_daemon.workflow import gates, registry, website_steps
from core_daemon.workflow.api import _definition_shape
from core_daemon.workflow.model3d import plan
from core_daemon.workflow.runtime import WorkflowRuntime
from joint_fixtures import chest
from places import TESTS
from scripted_websites import Websites, websites  # noqa: F401  (fixture)
from workflow_fixture import wait_for

registry.load_builtin()
ID = "model_3d.standard"
DEFN = registry.get(ID)
RIGID = {"assetType": "rigid_assembly"}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "catalog")


@pytest.fixture(autouse=True)
def somebody_draws(monkeypatch):
    """Somebody can draw, so that a run gets to its sheets."""
    monkeypatch.setattr(channels, "get_active_image_config", lambda s, p=None: {
        "id": "x", "name": "fake", "protocol": "openai_image", "baseUrl": "u", "model": "m", "apiKey": "k"})


@pytest.fixture
def concept(tmp_path):
    path = tmp_path / "concept.png"
    Image.new("RGB", (200, 200), (180, 190, 200)).save(path)
    return str(path)


def test_the_steps_shown_to_a_person_follow_hidden_fanout_and_join():
    nodes = {n["id"]: n for n in _definition_shape(DEFN)["nodes"]}
    assert {name: nodes[name]["nextNodes"] for name in ("split", "blockout", "blueprint", "arc", "budget", "partreview", "module_review")} == {
        "split": ["blockout"], "blockout": ["draw"], "blueprint": ["contract"], "arc": ["budget"], "budget": ["repair"],
        "partreview": ["join"], "module_review": ["join"]}
    assert set(nodes["contract"]["nextNodes"]) == {"shape", "uv", "module_shape"} and "arc" in nodes["intake"]["nextNodes"]
    assert {name: nodes[name]["returnsTo"] for name in ("blueprint", "blockout", "module_review")} == {
        "blueprint": ["draw"], "blockout": ["split"], "module_review": ["module_shape"]}
    assert "module_shape" in nodes["highpoly"]["returnsTo"] and "wait_parts" not in nodes["highpoly"]["returnsTo"]
    assert "retopo" in nodes["qa"]["returnsTo"]
    assert [s.id for graph in DEFN.graphs.values() for s in graph.nodes if s.by == "paid"] == ["website"]


def test_a_run_enters_where_its_input_begins():
    main, build = ({s.id: s for s in DEFN.graphs[name].nodes} for name in ("main", "build"))
    assert [main["intake"].route({"inputKind": kind}) for kind in ("edit", "model", "sheet")] == ["wait_parts", "arc", None]
    sheet_entry, build_entry = DEFN.graphs["sheet"].enter, DEFN.graphs["build"].enter
    assert sheet_entry({"sheet": {"path": "a.png"}}) == "sheetcheck" and sheet_entry({}) == "draw"
    had = {"previous": {"materials": {"body": []}}}
    assert [build_entry({"start": start, **had}) for start in ("shape", "uv", "mat", "maps")] == ["choose", "uv", "mat", "maps"]
    assert build_entry({}) == "choose"
    assert build_entry({"start": "maps", "previous": {}}) == "mat", "there is no recipe to bake yet"
    assert [build["choose"].route({"backend": name}) for name in ("tripo", "blender")] == ["ready", "shape"]
    # Nothing is drawn before the website can take the task.
    assert build["ready"].route({"backend": "tripo", "ready": True}) == "picture" and build["picture"].next == "website"


def test_prepare_completes_and_refuses_input(store, concept, tmp_path):
    ok = DEFN.prepare(store, {"conceptPath": concept, **RIGID, "maxTriangles": 9000, "category": "architecture", "name": " fort "})
    assert ok["inputKind"] == "concept" and ok["platform"] == "pc" and ok["engines"] == ["generic"] and ok["name"] == "fort"
    assert ok["budget"] == {"maxTriangles": 9000, "category": "architecture", "source": "user", "platform": "pc"}
    model = store.import_path(chest(tmp_path / "chest.glb"), source="test")["id"]
    for given, kind in (({"prompt": "an ice fort"}, "text"), ({"sourceAssetId": model, "parts": ["Lid"]}, "edit")):
        assert DEFN.prepare(store, {**given, **RIGID})["inputKind"] == kind
    # A finished model is delivered with a budget that a person gives, in either way of writing it. What is prepared can be prepared again.
    limits = {"maxTriangles": 9000, "category": "medium_prop"}
    for given in (limits, {"budget": limits}):
        ready = DEFN.prepare(store, {"sourceAssetId": model, **RIGID, **given})
        assert ready["inputKind"] == "model" and ready["budget"].items() >= limits.items() and DEFN.prepare(store, ready)["budget"] == ready["budget"]
    for given, missing in (({}, "maxTriangles, category"), ({"budget": {"maxTriangles": 9000}}, "缺少 category")):
        with pytest.raises(Problem, match=missing):
            DEFN.prepare(store, {"sourceAssetId": model, **RIGID, **given})
    # The workshop's own input carries no structural type: it is left for the split planner, not defaulted.
    assert DEFN.prepare(store, {"prompt": "an ice fort"})["assetType"] is None
    picture = BytesIO()
    Image.new("RGB", (32, 32)).save(picture, format="PNG")
    stored = DEFN.prepare(store, {"imageBase64": base64.b64encode(picture.getvalue()).decode(), **RIGID})
    assert Path(stored["conceptPath"]).is_file()
    for bad in (
        {}, {"prompt": "x", "assetType": "nope"},
        {"prompt": "x", "forceFourViews": "false"},
        {"sourceAssetId": model, "forceFourViews": True},
        {"sheetPath": concept, "forceFourViews": True},
        {"conceptPath": str(tmp_path / "none.png"), **RIGID},
        {"prompt": "x", **RIGID, "platform": "console"},
        {"prompt": "x", **RIGID, "engines": ["quake"]},
        {"prompt": "x", **RIGID, "maxTriangles": 12, "category": "small_prop"},
        # The low-poly step needs the category for textures and LODs: without it the run would fail there, after most of the work.
        {"prompt": "x", **RIGID, "maxTriangles": 9000},
        {"prompt": "x", **RIGID, "maxTriangles": 9000, "category": "castle"},
        {"prompt": "x", **RIGID, "category": "small_prop"},
        {"sourceAssetId": model, "inputKind": "edit", **RIGID},
        {"inputKind": "sheet", "prompt": "x", **RIGID},
        {"inputKind": "nope", **RIGID},
    ):
        with pytest.raises(Problem) as err:
            DEFN.prepare(store, bad)
        assert err.value.status == 422, bad


CLIP = TESTS / "fixtures/clip.webm"


def dropped(store, *files):
    """Files dropped onto the input box, as the app and the MCP entry hand them in. A number is the shade of a picture."""
    rows = []
    for number, file in enumerate(files):
        target = store.exports / "agent_attachments" / f"{number}_{file if isinstance(file, int) else file.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(file, int):
            target = target.with_suffix(".png")
            Image.new("RGB", (120, 80), (file, 0, 0)).save(target)
        else:
            target.write_bytes(file.read_bytes())
        rows.append({"path": str(target), "name": target.name})
    return rows


def shade(path):
    with Image.open(path) as image:
        return image.convert("RGB").getpixel((5, 5))[0]


def test_every_picture_and_video_dropped_onto_the_box_is_taken_over(store, concept):
    two = DEFN.prepare(store, {"prompt": "a gate", "imageBase64": None, "attachments": dropped(store, 40, 90, CLIP)})
    assert two["inputKind"] == "concept" and shade(two["conceptPath"]) == 40, "the first picture is the concept when the slot is empty"
    assert "attachments" not in two and two["pictures"][0]["seconds"] is None and shade(two["pictures"][0]["path"]) == 90
    moments = [row["seconds"] for row in two["pictures"][1:]]
    assert len(moments) > 1 and moments == sorted(moments) and all(Path(row["path"]).is_file() for row in two["pictures"])
    assert Path(two["referencesPath"]).is_file()
    assert DEFN.prepare(store, two) == two, "the same run started again has the same pictures"

    slot = DEFN.prepare(store, {"conceptPath": concept, "attachments": dropped(store, 40, 90)})
    assert slot["conceptPath"] == str(Path(concept).resolve()) and [shade(row["path"]) for row in slot["pictures"]] == [40, 90]
    film = DEFN.prepare(store, {"prompt": "", "attachments": dropped(store, CLIP)})
    assert film["inputKind"] == "text" and film["pictures"] and not film.get("conceptPath"), "its concept is drawn after the video"
    plain = DEFN.prepare(store, {"conceptPath": concept, "attachments": []})
    assert plain["pictures"] == [] and plain["referencesPath"] is None


def test_what_a_new_model_cannot_use_is_refused_before_anything_starts(store, concept, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("no picture")
    with pytest.raises(Problem, match="notes.txt"):
        DEFN.prepare(store, {"conceptPath": concept, "attachments": dropped(store, 40, notes)})
    with pytest.raises(Problem, match="有效的 PNG"):
        DEFN.prepare(store, {"conceptPath": str(notes), "attachments": dropped(store, 40)})
    model = store.import_path(chest(tmp_path / "chest.glb"), source="test")["id"]
    with pytest.raises(Problem, match="不看参考图"):
        DEFN.prepare(store, {"sourceAssetId": model, **RIGID, "attachments": dropped(store, 40)})


def test_paste_before_capabilities_pins_codex_model(store, concept, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text('model = "gpt-6.3-astra"\n[plugins]\nignored = true\n', encoding="utf-8")
    (store.root / "agent_cli_settings.json").write_text('{"preferredCli":"codex"}', encoding="utf-8")
    given = {"conceptPath": concept, **RIGID}
    data = DEFN.prepare(store, given)
    assert data["cli"] == "codex" and data["cliModel"] == "gpt-6.3-astra" and "plugins" not in data
    assert "cliModel" not in DEFN.prepare(store, {**given, "cli": "claude"})
    with pytest.raises(Problem):
        DEFN.prepare(store, {**given, "cli": "codex", "cliModel": "--invalid"})


def test_digest():
    done = DEFN.digest({"name": "fort", "master": {"assetId": "m1"}, "low": {"triangles": 8000}})
    assert done == {"assetId": "m1", "passed": True, "summary": "fort：8000 面", "triangles": 8000, "notices": [],
                    "resultId": "m1", "master": {"assetId": "m1"}}
    low = DEFN.digest({"name": "fort", "passed": False, "assembly": {"triangles": 5}})
    assert low["passed"] is False and low["summary"].endswith("（未达标）") and low["assetId"] is None
    assert low["reasons"] == ["没有达到质量门槛，详情见没把握清单"]
    why = DEFN.digest({"passed": False, "verdict": {"accept": False, "score": 4, "missing": ["gate"]},
                       "qa": {"passed": False}, "blockout": {"passed": False}})
    assert why["reasons"] == ["整机复核没有通过（4 分）", "整机里缺少：gate", "交付体检没有通过", "粗模和概念图对不上"]
    assert DEFN.digest({"master": {"assetId": "m1"}, "low": {"triangles": 8000}})["summary"] == "模型：8000 面"


# ---------------------------------------------------------------- a whole run


def _with_main(defn, **changed):
    """The definition with other nodes in place of those of the main graph with the same id."""
    main = defn.graphs["main"]
    nodes = tuple(changed.get(n.id, n) for n in main.nodes)
    return dataclasses.replace(defn, graphs={**defn.graphs, "main": dataclasses.replace(main, nodes=nodes)})


def _approve_request(title):
    return lambda state: {"kind": "viewport_review", "title": title, "summary": title, "items": [], "assetId": None,
                          "expiresAt": None, "options": [{"action": "approve", "label": "ok", "style": "primary"}],
                          "data": {}}


def _fake_definition(concept_path: str, **real):
    """The real definition without the work: every step but the two that wait only returns what the next ones read.
    `real` gives a node by its id: another function for it, or None to leave the node as it is."""
    outputs = {
        "intake": lambda s: {"inputKind": "concept", "conceptPath": concept_path, "planRound": 0},
        "budget": lambda s: {"budget": {"maxTriangles": 9000}},
        "split": lambda s: {
            "components": {c: {"id": c, "label": c.title(), "placements": []} for c in ("gate", "wall")},
            "order": ["gate", "wall"], "targetLength": 4.0, "planRound": 1},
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
    own_gates = {"intake", "budget", "split", "contract", "draw", "sheetcheck", "blueprint"}

    def fake(spec):
        if spec.id in ("wait_sheets", "wait_parts") or real.get(spec.id, spec.id) is None:
            return spec
        if spec.id in real:
            return dataclasses.replace(spec, fn=real[spec.id], review=None, judge=None, apply=None, route=None)
        spec = dataclasses.replace(spec, fn=outputs.get(spec.id, lambda s: {}))
        return spec if spec.id in own_gates else dataclasses.replace(
            spec, review=_approve_request(spec.label), judge=None, apply=None, route=spec.route if spec.id == "choose" else None)

    return dataclasses.replace(DEFN, graphs={
        name: dataclasses.replace(graph, nodes=tuple(map(fake, graph.nodes))) for name, graph in DEFN.graphs.items()})


@pytest.fixture
def offline(concept):
    """The definition of `_fake_definition` in place of the real one."""
    registry.register(defn := _fake_definition(concept))
    yield defn
    registry.register(DEFN)


@pytest.fixture
def runtime(store, offline):
    runtime = WorkflowRuntime(store)
    yield runtime
    runtime.close()


def _until(runtime, run_id, status):
    wait_for(lambda: runtime.records.run(run_id)["status"] == status, 60)


@pytest.mark.parametrize("mode, stops", [("auto", []), ("key", ["blueprint", "blueprint", "highpoly"])])
def test_a_whole_run_stops_only_where_its_mode_says(runtime, concept, mode, stops):
    run_id = runtime.start(ID, {"conceptPath": concept, "prompt": "fort", **RIGID}, policy={"mode": mode})["run_id"]
    answered = []

    def ended():
        for item in runtime.records.pending_interrupts(run_id):
            try:
                runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
            except Problem as exc:  # answered between the listing and the resume
                if exc.status != 409:
                    raise
            else:
                answered.append(item["node_id"])
        return runtime.records.run(run_id)["status"] in ("completed", "failed", "cancelled")

    wait_for(ended, 90)
    final, children = runtime.records.run(run_id), runtime.records.children(run_id)
    assert final["status"] == "completed", final.get("error")
    assert sorted(answered) == stops
    assert sorted((c["graph"], c["child_key"], c["status"]) for c in children) == [
        (graph, key, "completed") for graph in ("build", "sheet") for key in ("gate", "wall")]
    digest = final["output"]["digest"]
    assert (digest["assetId"], digest["passed"], digest["triangles"]) == ("m1", True, 9000) and final["final_asset_id"] == "m1"


@pytest.mark.parametrize("modular,force", [(True, False), (False, False), (True, True)])
def test_live_progress_only_counts_chosen_branch(runtime, offline, concept, modular, force):
    split = next(n for n in offline.graphs["main"].nodes if n.id == "split")
    chosen = {"modulePlan": {"titles": {"frame": "frame"}}} if modular else {}
    registry.register(_with_main(offline, split=dataclasses.replace(
        split, fn=lambda state: {**split.fn(state), **chosen}, review=_approve_request("Inspect route"))))
    run_id = runtime.start(ID, {"conceptPath": concept, **RIGID, "forceFourViews": force},
                           policy={"mode": "custom", "stops": {"split": True}})["run_id"]
    _until(runtime, run_id, "waiting_human")
    nodes = runtime.detail(run_id)["nodes"]
    status = {n["id"]: n["status"] for n in nodes}
    assert status["module_shape"] == ("pending" if modular else "skipped")
    assert status["shape"] == ("skipped" if modular else "pending")
    assert status["draw"] == ("skipped" if modular and not force else "pending")
    if modular:
        assert len([n for n in nodes if n["stage"] == "high" and n["status"] != "skipped"]) == 5


def test_split_choice_reaches_budget_and_invalid_answer_can_be_corrected(runtime, offline, concept, monkeypatch):
    # The real split and the real budget, which comes after the archive, around an offline assembly.
    registry.register(_with_main(offline, **{n.id: n for n in DEFN.graphs["main"].nodes if n.id in ("split", "budget")}))
    part = {"id": "wheel", "label": "wheel", "details": ["a tyre"], "inferred": [],
            "placements": [{"id": "wheel_1", "centerYUp": [0, 0.5, 0], "sizeYUp": [1, 1, 1]}]}
    answers = iter([{"title": "Wheel", "parts": [part], "targetLength": 2, "notes": ""}, [part]])  # after the checks
    monkeypatch.setattr(plan.ai, "ask", lambda *a, **kw: answered(next(answers)))
    run_id = runtime.start(ID, {"conceptPath": concept, **RIGID, "maxTriangles": 1000, "category": "small_prop"},
                           policy={"mode": "custom", "stops": {"split": True, "budget": True}})["run_id"]

    def state():
        return runtime._graph(runtime.records.run(run_id)).get_state(runtime._config(run_id)).values

    _until(runtime, run_id, "waiting_human")
    assert not next(n for n in runtime.detail(run_id)["nodes"] if n["id"] == "intake")["canReview"]
    runtime.resume(run_id, {"action": "approve", "itemDecisions": {"wheel": {"backend": "blender"}}}, "in_app")
    _until(runtime, run_id, "waiting_human")
    wheel = state()["components"]["wheel"]
    assert wheel["backend"] == "blender" and wheel["backendChoice"]["by"] == "user"
    question, = runtime.detail(run_id)["interrupts"]
    assert question["nodeId"] == "budget"
    decision = {"action": "approve", "interruptId": question["interruptId"]}
    with pytest.raises(Problem) as exc:
        runtime.resume(run_id, {**decision, "formValues": {"maxTriangles": 123}}, "in_app")
    assert exc.value.status == 422 and runtime.detail(run_id)["interrupts"] == [question]
    assert state()["master"]["assetId"] == "m1"
    monkeypatch.setattr(runtime, "_dispatch", lambda *args: None)
    runtime.resume(run_id, {**decision, "formValues": {"maxTriangles": 900}}, "in_app")
    assert runtime.records.interrupt(question["interruptId"])["status"] == "resolved"


@pytest.fixture
def flow(runtime, concept):
    """Starts an unattended run of the fake definition, with some of its steps real or replaced."""
    def start(**real):
        registry.register(_fake_definition(concept, **real))
        return runtime, runtime.start(ID, {"conceptPath": concept, **RIGID}, policy={"mode": "auto"})["run_id"]

    return start


def test_a_person_sees_what_was_taken_over_and_every_part_gets_it(runtime, store, concept):
    registry.register(_fake_definition(concept, intake=None))
    run_id = runtime.start(ID, {"prompt": "fort", **RIGID, "attachments": dropped(store, 40, 90, CLIP)}, policy={"mode": "auto"})["run_id"]
    assert _settled(runtime, run_id) == "completed", runtime.records.run(run_id)["error"]
    taken = runtime.records.run(run_id)["input"]
    shown = runtime.tree_dir(run_id) / runtime.detail(run_id)["inputPicture"]
    assert shown.read_bytes() == Path(taken["referencesPath"]).read_bytes(), "the run page shows all of them, not the concept alone"
    (step,) = runtime.node_outputs(run_id, ["intake"])["intake"]["items"]
    assert {"concept.png", "references.png"} <= {file["name"] for file in step["files"]}
    moments = len(taken["pictures"]) - 1
    assert any(f"1 张参考图、{moments} 个视频画面" in str(row) for row in runtime.records.events(run_id))
    children = runtime.records.children(run_id)
    assert {child["graph"] for child in children} == {"sheet", "build"}
    assert all(child["input"]["pictures"] == taken["pictures"] for child in children)


def _settled(runtime, run_id):
    """The status in which the run ends, once it does."""
    wait_for(lambda: runtime.records.run(run_id)["status"] in ("completed", "failed", "cancelled"), 60)
    return runtime.records.run(run_id)["status"]


def _parts(runtime, run_id, graph):
    return {c["child_key"]: c for c in runtime.records.children(run_id) if c["graph"] == graph}


def test_a_drawing_that_fails_stops_the_run_and_the_retry_draws_that_one_only(flow, monkeypatch):
    drawn, refuse = [], ["Wall"]

    def draw(prompt, refs):
        part = "Wall" if "Wall - " in prompt else "Gate"
        drawn.append(part)
        if part in refuse:
            raise Problem(402, "quota used up")
        return fake_sheet_png([1.0, 1.0, 1.0])

    image_channel.painter(monkeypatch, draw)
    runtime, rid = flow(draw=None)
    _until(runtime, rid, "failed")
    stopped = runtime.records.run(rid)
    sheets_ = _parts(runtime, rid, "sheet")
    assert "Wall" in stopped["error"]
    assert sheets_["wall"]["status"] == "failed" and "quota used up" in sheets_["wall"]["error"]
    assert sheets_["gate"]["status"] == "completed" and not _parts(runtime, rid, "build")
    assert sorted(drawn) == ["Gate", "Wall"]
    refuse.clear()
    runtime.recover(rid)
    _until(runtime, rid, "completed")
    assert sorted(drawn) == ["Gate", "Wall", "Wall"]


def test_the_first_step_run_again_draws_another_concept_and_the_retry_does_not(flow, tmp_path, monkeypatch):
    shots = []
    for shade in (40, 80):
        shots.append(tmp_path / f"{shade}.png")
        Image.new("RGB", (300, 200), (shade, 0, 0)).save(shots[-1])
    asked, given, broken = image_channel.channel(monkeypatch, shots), [], [True]

    def intake(state):
        update = plan.intake({"prompt": "an ice fortress", "assetType": "rigid_assembly"})
        given.append(Image.open(update["conceptPath"]).getpixel((0, 0))[0])
        if broken:
            broken.clear()
            raise Problem(500, "ended before the step was recorded")
        return {"inputKind": "concept", "conceptPath": update["conceptPath"], "planRound": 0}

    runtime, rid = flow(intake=intake)
    _until(runtime, rid, "failed")
    runtime.recover(rid)
    _until(runtime, rid, "completed")
    assert given == [40, 40] and len(asked) == 1
    runtime.rollback(rid, node_id="intake")
    _until(runtime, rid, "completed")
    assert given == [40, 40, 80] and len(asked) == 2


def test_nobody_to_draw_stops_the_run_before_the_first_sheet(flow, monkeypatch):
    monkeypatch.setattr(channels, "get_active_image_config", lambda s, p=None: None)
    monkeypatch.setattr(programs, "resolve_cli", lambda store, cli=None: ("claude", "mock"))
    runtime, rid = flow(draw=None)
    _until(runtime, rid, "failed")
    stopped = runtime.records.run(rid)
    assert "2 个零件" in stopped["error"] and "AI 渠道" in stopped["error"]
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
    _until(runtime, rid, "failed")
    stopped = runtime.records.run(rid)
    parts = _parts(runtime, rid, "build")
    assert "Wall" in stopped["error"]
    assert parts["gate"]["status"] == "completed" and "without a model" in parts["wall"]["error"]
    broken.clear()
    runtime.recover(rid)
    _until(runtime, rid, "completed")
    assert sorted(built) == ["gate", "wall", "wall"]


def test_a_part_that_waits_for_the_person_does_not_hold_up_the_others(flow):
    def ready(state):
        if state["component"]["id"] == "wall":
            gates.ask_person({"kind": "manual_action", "title": "offline", "summary": "", "items": [], "personOnly": True,
                              "options": [{"action": "approve", "label": "ok"}]})
        return {"shape": {"glbPath": "part.glb"}, "attempt": 1}

    runtime, rid = flow(shape=ready)
    wait_for(lambda: runtime.records.pending_interrupts(rid)
             and _parts(runtime, rid, "build")["gate"]["status"] == "completed", 60)
    (item,) = runtime.records.pending_interrupts(rid)
    assert item["run_id"] == _parts(runtime, rid, "build")["wall"]["run_id"]
    runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
    _until(runtime, rid, "completed")


def _question(runtime, rid):
    wait_for(lambda: runtime.records.pending_interrupts(rid), 60)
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
    wait_for(lambda: _parts(runtime, rid, "build").get("gate", {}).get("status") == "completed", 60)
    for _ in (1, 2):  # as often as the person stops
        _answer(runtime, _question(runtime, rid), "abort")
        assert _settled(runtime, rid) != "completed"
        assert runtime.records.pending_interrupts(rid) == []
        runtime.recover(rid)
    item = _question(runtime, rid)
    assert item["payload"]["title"] == "offline"
    _answer(runtime, item, "approve")
    _until(runtime, rid, "completed")
    assert built.count("gate") == 1 and _parts(runtime, rid, "build")["gate"]["status"] == "completed"


# ---------------------------------------------------------------- who builds a part, from the planner's answer to the website


def planned(pid: str, form: str, **more) -> dict:
    return {"id": pid, "label": pid.title(), "description": f"the {pid}", "details": ["one visible feature"], "formType": form,
            "placements": [{"id": f"{pid}_1", "centerYUp": [0, 0.5, 0], "sizeYUp": [1, 1, 1]}], **more}


class Crew:
    """The planner, the painter and the websites of a run, all stand-ins; what is between them is real."""

    def __init__(self, runtime, concept, sites: Websites, glb: Path, monkeypatch) -> None:
        self.runtime, self.concept, self.sites, self.glb = runtime, concept, sites, glb
        self.parts: list[dict] = []
        self.pick = "meshy"  # what the model says when it is asked to choose
        self.asked: list[str] = []
        sites.others = self._agent
        monkeypatch.setattr(website_steps, "PROVIDER_SEEN_WINDOW_S", 0.1)
        image_channel.painter(monkeypatch, self._draw)

    def _draw(self, _prompt, _references) -> bytes:
        picture = BytesIO()
        Image.new("RGB", (2048, 2048), (90, 40, 10)).save(picture, format="PNG")  # as large as asked for: a smaller one is a doubt
        return picture.getvalue()

    def _agent(self, _ctx, instruction, _work_dir, **_options) -> agent.Said:
        return agent.Said(self._says(instruction), Helper("program", "claude", "Claude Code"))

    def _says(self, instruction: str) -> str:
        if "Decide how the 3D part" in instruction:
            self.asked.append(instruction)
            return json.dumps({"backend": self.pick, "reason": "picked"})
        if instruction.startswith("You are the lead 3D modeller"):
            return json.dumps({"freeform": True})
        if "Look again for visible geometry" in instruction:
            return json.dumps({"missing": []})
        return json.dumps({"title": "Kit", "visibleKinds": len(self.parts), "targetLength": 1.0, "notes": "", "parts": self.parts})

    def start(self, mode: str, parts: list[dict], *stops: str) -> str:
        self.parts = parts
        real = dict.fromkeys(("split", "choose", "ready", "picture", "website"))
        registry.register(_fake_definition(self.concept, **real, partreview=lambda s: {
            "review": {"accept": True}, "best": {"glbPath": "part.glb", "backend": s["backend"]}}))
        self.sites.script = [lambda visit: visit.make(self.glb)]
        return self.runtime.start(ID, {"conceptPath": self.concept, **RIGID},
                                  policy={"mode": mode, "stops": dict.fromkeys(stops, True)})["run_id"]

    def question(self, run_id: str) -> dict:
        """The next question about a website; what a mode asks besides is approved."""
        def look():
            for item in self.runtime.records.pending_interrupts(run_id):
                if item["node_id"] in ("ready", "website"):
                    return item
                self.runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
            assert self.runtime.records.run(run_id)["status"] != "failed", self.runtime.records.run(run_id)["error"]
            return None

        return wait_for(look, 60)

    def builders(self, run_id: str) -> dict[str, str]:
        def ended():
            for item in self.runtime.records.pending_interrupts(run_id):
                assert item["node_id"] not in ("ready", "website"), item
                self.runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
            return self.runtime.records.run(run_id)["status"] in ("completed", "failed", "cancelled")

        wait_for(ended, 90)
        assert self.runtime.records.run(run_id)["status"] == "completed", self.runtime.records.run(run_id)["error"]
        return {name: row["output"]["output"]["backend"] for name, row in _parts(self.runtime, run_id, "build").items()}


@pytest.fixture
def crew(runtime, concept, websites, tmp_path, monkeypatch) -> Crew:  # noqa: F811
    return Crew(runtime, concept, websites, chest(tmp_path / "site.glb"), monkeypatch)


# The names say the opposite of the form on purpose: only the form counts.
MIXED = [planned("crate", "organic"), planned("dragon", "hard_surface")]


@pytest.mark.parametrize("mode", ["auto", "key"])
@pytest.mark.parametrize("parts, signed, expected, said", [
    pytest.param(MIXED, {"tripo": True, "meshy": False}, {"crate": "tripo", "dragon": "blender"}, None, id="one-site"),
    pytest.param(MIXED, {"tripo": True, "meshy": True}, {"crate": "meshy", "dragon": "blender"}, None, id="two-sites"),
    pytest.param(MIXED, {"tripo": False, "meshy": False}, {"crate": "blender", "dragon": "blender"}, "没有登录 Tripo；没有登录 Meshy", id="signed-out"),
    pytest.param(MIXED, None, {"crate": "blender", "dragon": "blender"}, "桌面版没有在线", id="app-closed"),
    pytest.param([planned("statue", "organic")], {"tripo": False, "meshy": True}, {"statue": "meshy"}, None, id="one-organic-object"),
    pytest.param([planned("statue", "organic", backend="blender"), planned("tank", "hard_surface", backend="tripo")],
                 {"tripo": True, "meshy": True}, {"statue": "blender", "tank": "tripo"}, None, id="named-in-the-request"),
])
def test_every_part_goes_to_the_builder_of_its_form(crew, mode, parts, signed, expected, said):
    if signed is not None:
        crew.sites.signed.update(signed)
        crew.sites.online(crew.runtime.store)
    run_id = crew.start(mode, parts)
    assert crew.builders(run_id) == expected
    assert [visit.task.site for visit in crew.sites.visits] == [b for b in expected.values() if b != "blender"]
    # The model is asked between several websites only, and never offered Blender beside them.
    assert len(crew.asked) == (1 if signed == {"tripo": True, "meshy": True} and said is None and parts is MIXED else 0)
    assert all("Candidates: ['tripo', 'meshy']" in text for text in crew.asked)
    doubts = crew.runtime.detail(run_id)["doubts"]
    assert [d["componentId"] for d in doubts] == (["crate"] if said else [])
    assert said is None or said in doubts[0]["what"]


@pytest.mark.parametrize("mode", ["auto", "key"])
@pytest.mark.parametrize("answer, builder", [("approve", "tripo"), ("fallback", "blender")])
def test_a_site_that_asks_for_a_sign_in_waits_for_the_person_and_holds_up_no_other_part(crew, mode, answer, builder):
    crew.sites.signed.update(meshy=False)
    crew.sites.online(crew.runtime.store)
    run_id = crew.start(mode, MIXED)
    crew.sites.script.insert(0, lambda visit: visit.finish(Outcome("needs_person", what="sign_in", reason="页面要求重新登录")))
    item = crew.question(run_id)
    asked = next(i for i in crew.runtime.detail(run_id)["interrupts"] if i["interruptId"] == item["interrupt_id"])
    assert asked["personOnly"] and "Tripo" in asked["title"] and "Crate：页面要求重新登录" in asked["summary"]
    wait_for(lambda: _parts(crew.runtime, run_id, "build")["dragon"]["status"] == "completed", 60)
    _answer(crew.runtime, item, answer)
    assert crew.builders(run_id) == {"crate": builder, "dragon": "blender"}
    doubts = [d["what"] for d in crew.runtime.detail(run_id)["doubts"]]
    assert ["页面要求重新登录" in what for what in doubts] == ([True] if answer == "fallback" else [])


def test_a_builder_picked_at_the_review_goes_before_the_form_and_the_request(crew):
    crew.sites.online(crew.runtime.store)
    run_id = crew.start("custom", [planned("crate", "organic"), planned("dragon", "hard_surface", backend="tripo"),
                                   planned("tank", "hard_surface")], "split")
    item = _question(crew.runtime, run_id)
    (asked,) = crew.runtime.detail(run_id)["interrupts"]
    assert {i["id"]: (i["meta"]["formType"], i["editableFields"]["backend"]) for i in asked["items"]} == {
        "crate": ("organic", None), "dragon": ("hard_surface", "tripo"), "tank": ("hard_surface", "blender")}

    def pick(**builders):
        crew.runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "approve",
                                     "itemDecisions": {part: {"accept": True, "backend": name} for part, name in builders.items()}}, "in_app")

    with pytest.raises(Problem) as refused:
        pick(crate="zbrush")
    assert refused.value.status == 422
    pick(crate="blender", dragon="meshy")
    assert crew.builders(run_id) == {"crate": "blender", "dragon": "meshy", "tank": "blender"}
    assert not crew.asked and crew.runtime.detail(run_id)["doubts"] == []


def test_a_drawing_that_was_cut_off_is_drawn_when_the_run_goes_on(flow, monkeypatch):
    drawn, silent = [], ["Wall"]

    def draw(prompt, refs):
        part = "Wall" if "Wall - " in prompt else "Gate"
        drawn.append(part)
        if part in silent:
            silent.remove(part)
            raise Problem(503, "no answer", code="CHANNEL_UNUSABLE")
        return fake_sheet_png([1.0, 1.0, 1.0])

    image_channel.painter(monkeypatch, draw)
    runtime, rid = flow(draw=None)
    _until(runtime, rid, "failed")
    assert sorted(drawn) == ["Gate", "Wall"]
    assert "no answer" in _parts(runtime, rid, "sheet")["wall"]["error"]
    runtime.recover(rid)
    _until(runtime, rid, "completed")
    assert sorted(drawn) == ["Gate", "Wall", "Wall"]


def test_rerun_draw_uses_parent_sheet_checkpoint(runtime, concept):
    run_id = runtime.start(ID, {"conceptPath": concept, **RIGID}, policy={"mode": "auto"})["run_id"]
    _until(runtime, run_id, "completed")
    assert {s["id"]: s["rerunNodeId"] for s in runtime.detail(run_id)["stages"]}["sheets"] == "wait_sheets"
    runtime.rollback(run_id, node_id="draw")
    _until(runtime, run_id, "completed")
    assert len([c for c in runtime.records.children(run_id) if c["graph"] == "sheet"]) == 4
