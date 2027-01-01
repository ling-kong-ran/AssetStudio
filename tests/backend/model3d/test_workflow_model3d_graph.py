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
from _workflow_model3d_helpers import answered, aperture_state, fake_sheet_png, mock_materials, run_context, sheet_observations
from core_daemon.ai import agent, channels, programs
from core_daemon.ai.work import Helper
from core_daemon.store import Problem, Store
from core_daemon.website_task import Outcome
from core_daemon.workflow import gates, registry, website_steps
from core_daemon.workflow.api import _definition_shape
from core_daemon.workflow.model3d import assemble, deliver_steps, engineering, part_views, plan, sheets, surface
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
    assert DEFN.graphs["views"].progress_by_component
    nodes = {n["id"]: n for n in _definition_shape(DEFN)["nodes"]}
    assert {name: nodes[name]["nextNodes"] for name in ("split", "blockout", "blueprint", "arc", "budget", "partreview", "module_review")} == {
        "split": ["blockout", "match_surfaces"], "blockout": ["compare_views", "bind_materials"], "blueprint": ["contract", "make", "module_shape", "shape", "uv"],
        "arc": ["budget"], "budget": ["repair"],
        "partreview": ["compare_views"], "module_review": ["compare_views"]}
    assert set(nodes["contract"]["nextNodes"]) == {"shape", "uv", "module_shape"} and "arc" in nodes["intake"]["nextNodes"]
    assert {name: nodes[name]["returnsTo"] for name in ("blueprint", "blockout", "module_review")} == {
        "blueprint": ["blockout", "sample_materials", "draw"], "blockout": ["split"], "module_review": ["blockout", "module_shape"]}
    assert "module_shape" in nodes["highpoly"]["returnsTo"] and "wait_parts" not in nodes["highpoly"]["returnsTo"]
    assert "retopo" in nodes["qa"]["returnsTo"]
    # The surfaces are made beside the plan and meet it where they are assigned.
    assert "study_surfaces" in nodes["intake"]["nextNodes"] and "split" in nodes["intake"]["nextNodes"]
    assert nodes["study_review"]["nextNodes"] == ["bind_materials"] and nodes["study_review"]["returnsTo"] == ["study_samples"]
    assert nodes["match_surfaces"]["nextNodes"] == ["bind_materials"]
    assert nodes["bind_materials"]["nextNodes"] == ["sample_materials", "draw"]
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
    ok = DEFN.prepare(store, {"conceptPath": concept, **RIGID, "budget": {"category": "architecture"}, "name": " fort "})
    assert ok["inputKind"] == "concept" and ok["platform"] == "pc" and ok["engines"] == ["generic"] and ok["name"] == "fort"
    assert ok["budget"] == {"category": "architecture"}
    model = store.import_path(chest(tmp_path / "chest.glb"), source="test")["id"]
    for given, kind in (({"prompt": "an ice fort"}, "text"), ({"sourceAssetId": model, "parts": ["Lid"]}, "edit")):
        assert DEFN.prepare(store, {**given, **RIGID})["inputKind"] == kind
    options = {"category": "medium_prop", "includeColliders": False}
    ready = DEFN.prepare(store, {"sourceAssetId": model, **RIGID, "budget": options})
    assert ready["inputKind"] == "model" and ready["budget"] == options and DEFN.prepare(store, ready)["budget"] == options
    for given in ({}, {"budget": {"maxTriangles": 9000}}, {"budget": {**options, "maxTriangles": 9000}},
                  {"budget": {"includeColliders": 0}}, {"budget": {"category": "other"}},
                  {"budget": {**options, "source": "user"}}, {"maxTriangles": 1000, "category": "medium_prop"}):
        with pytest.raises(Problem):
            DEFN.prepare(store, {"sourceAssetId": model, **RIGID, **given})
    for old in ({"budget": {**options, "maxTriangles": 4, "source": "user"}},
                {"category": "medium_prop", "maxTriangles": 4, "budget": {"includeColliders": False}}):
        assert DEFN.migrate_input(old, 4) == {"budget": options}
    assert "budget" not in DEFN.every_stops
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
        {"prompt": "x", **RIGID, "maxTriangles": 0, "category": "small_prop"},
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


@pytest.mark.parametrize("bad", [
    {"masterOnly": 1}, {"masterOnly": True, "engines": ["unity"]}, {"masterOnly": True, "projectPath": "local"},
    {"masterOnly": True, "budget": {"category": "medium_prop"}}, {"masterOnly": True, "inputKind": "model"},
])
def test_master_only_rejects_a_conflicting_delivery(store, bad):
    with pytest.raises(Problem, match="只交付高模母版"):
        DEFN.prepare(store, {"prompt": "study", **bad})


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
    state = {"masterOnly": True, "master": {"assetId": "a", "sha256": "abc"}, "passed": True}
    assert not DEFN.digest(state)["masterReview"]["passed"]
    assert not DEFN.digest({**state, "masterReview": {"passed": True, "modelSha256": "xyz"}})["passed"]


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
    mesh = chest(Path(concept_path).with_name("prototype.glb"))
    mesh_sha = plan._file_sha(mesh)
    card = Path(concept_path).with_name("four.png")
    card.write_bytes(fake_sheet_png([1., 1., 1.]))
    card_sha = plan._file_sha(card)

    def draw(s):
        source = plan._file_sha(Path(s["conceptPath"]))
        return {"sheet": {"path": str(card), "sha256": card_sha, "componentId": s["component"]["id"],
                          "binding": sheets.binding(s["component"], source), "attempts": 1}, "round": 1}

    def verify(s):
        views = {key: {"status": "match", "note": "verified"} for key in part_views.VIEWS}
        return {"report": {**part_views.verdict({"views": views}), "componentId": s["component"]["id"],
                **({"drawingSourceSha256": s["sheet"]["draftSource"]["sha256"]} if "draftSource" in s["sheet"] else {}),
                "sheetSha256": s["sheet"]["sha256"], "modelSha256": s["part"]["sha256"],
                "comparison": str(card), "comparisonSha256": card_sha}}

    outputs = {
        "intake": lambda s: {"inputKind": "concept", "conceptPath": concept_path, "planRound": 0},
        "budget": lambda s: {"budget": {"maxTriangles": 9000}},
        "split": lambda s: {
            "assetType": s.get("assetType") or RIGID["assetType"],
            "components": {c: planned(c, "hard_surface") for c in ("gate", "wall")},
            "order": ["gate", "wall"], "targetLength": 4.0, "planRound": 1},
        "study_surfaces": lambda s: {"palette": {}, "sources": {}, "round": 0, "revise": []},
        "study_samples": lambda s: {"versions": {}},
        "draw": draw,
        "compare_views": verify,
        "sheetcheck": lambda s: {"sheet": {**s["sheet"], "check": {"ok": True, "reasons": []}}},
        "blueprint": lambda s: {"sheet": {**s["sheet"], "verdict": sheet_observations(s["component"])}},
        "choose": lambda s: {"backend": "blender"},
        "shape": lambda s: {"shape": {"glbPath": "part.glb"}, "attempt": 1},
        "partreview": lambda s: {"review": {"accept": True}, "best": {"glbPath": str(mesh), "sha256": mesh_sha}},
        "blockout": lambda s: {"blockout": {"passed": True}},
        "join": lambda s: {"assembly": {"assetId": "asm", "triangles": 9000}},
        "highpoly": lambda s: {"verdict": {"accept": True, "score": 8}},
        "arc": lambda s: {"master": {"assetId": "m1"}},
        "pack": lambda s: {"passed": True},
    }
    own_gates = {"study_surfaces", "study_samples", "study_review", "intake", "budget", "split", "contract", "draw", "sheetcheck", "blueprint", "compare_views"}

    def fake(spec):
        if spec.id in ("wait_sheets", "wait_parts", "wait_views") or real.get(spec.id, spec.id) is None:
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
        (graph, key, "completed") for graph in ("build", "sheet", "views") for key in ("gate", "wall")]
    digest = final["output"]["digest"]
    assert (digest["assetId"], digest["passed"], digest["triangles"]) == ("m1", True, 9000) and final["final_asset_id"] == "m1"


@pytest.mark.parametrize("mode, automatic", [("auto", 1), ("key", 1), ("auto", 0)])
@pytest.mark.parametrize("stream", [False, True, "reviewAll"])
def test_four_real_views_before_a_dependent_part_may_start(runtime, concept, mode, automatic, stream, tmp_path, monkeypatch):
    """One bad angle, one local repair. No other branch sees the rejected model or its critique."""
    mock_materials(monkeypatch)
    model = chest(tmp_path / "ok.glb")
    rejected = chest(tmp_path / "wrong.glb", extra=True)
    names = ("frame", "cap", "link")
    calls, asked, boards = [], [], {}

    def split(_state):
        components = {cid: planned(cid, "hard_surface", dependsOn=["frame"] if cid == "link" else []) for cid in names}
        return {"components": components, "order": list(names), "targetLength": 4., "planRound": 1}

    def built(s):
        cid = s["component"]["id"]
        if cid == "link":
            assert asked.count("frame") == (2 if automatic else 1)
            assert s["dependencyViews"] == {"frame": boards["frame"]}
        else:
            assert not s.get("dependencyViews")
        retry = cid in calls
        if retry:
            assert cid == "frame" and s["comparison"] == boards["frame"]
            assert "right (shape): move outward" in s["request"]
        else:
            assert not s.get("comparison") and not s.get("request")
        calls.append(cid)
        mesh = rejected if cid == "frame" and not retry else model
        return {"best": {"glbPath": str(mesh), "sha256": plan._file_sha(mesh), "accepted": True}}

    def review(_ctx, question, check, *, files, review, agent):
        assert set(files) == {"comparison.png"} and review and agent
        cid, = [cid for cid in names if f'"id": "{cid}"' in question]
        with Image.open(files["comparison.png"]) as board:
            assert board.width == part_views.SIDE * 5 and board.height >= part_views.SIDE * 4
        good = {key: {"status": "match", "note": "visible"} for key in part_views.VIEWS}
        if cid == "frame" and cid not in asked:
            good["right"] = {"status": "change", "fix": "shape", "note": "move outward"}
        if cid == "frame" and cid in boards:
            assert Path(boards[cid]).read_bytes() != files["comparison.png"].read_bytes()
        boards[cid] = str(files["comparison.png"])
        asked.append(cid)
        return answered(check({"views": good}))

    monkeypatch.setattr(part_views.ai, "ask", review)
    contract = {"contract": lambda s: {"planWorkers": stream}} if stream else {}
    registry.register(_fake_definition(concept, split=split, partreview=built, compare_views=None, **contract))
    run_id = runtime.start(ID, {"conceptPath": concept, "prompt": "study", **RIGID},
                           policy={"mode": mode, "maxRework": automatic})["run_id"]

    def ended():
        for item in runtime.records.pending_interrupts(run_id):
            runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
        return runtime.records.run(run_id)["status"] in ("completed", "failed", "cancelled")

    wait_for(ended, 60)
    final = runtime.records.run(run_id)
    assert final["status"] == "completed", (final.get("error"), calls, asked)
    assert sorted(calls) == sorted(asked) == ["cap", "frame", *(["frame"] if automatic else []), "link"]
    record = runtime._graph(final).get_state(runtime._config(run_id)).values["built"]["frame"]["viewReview"]
    assert (record["passed"], record.get("handedOn")) == ((True, None) if automatic else (False, True))
    assert calls[-1] == asked[-1] == "link"
    assert sorted(c["child_key"] for c in runtime.records.children(run_id) if c["graph"] == "sheet") == sorted(names)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("contract", [True, "reviewAll"])
def test_available_models_can_be_reviewed_and_consumed_while_an_unrelated_build_waits(runtime, concept, tmp_path, grouped, contract):
    mesh = chest(tmp_path / "body.glb")
    needs = {"waiting": [], "cap": ["frame"], "frame": [], "link": ["cap", "frame"]}
    built = []

    def split(_state):
        components = {cid: planned(cid, "hard_surface", dependsOn=sources) for cid, sources in needs.items()}
        result = {"components": components, "order": list(needs), "targetLength": 4., "planRound": 1}
        if grouped:
            for cid, comp in components.items():
                comp.update(assembly="pending" if cid == "waiting" else "links", material="surface")
            result["modulePlan"] = {"titles": {"pending": "Pending", "links": "Links"},
                                    "palette": {"surface": ["d2dffa", .4, .1]}}
        return result

    def build(s):
        cid = s["component"]["id"]
        assert set(s.get("dependencyViews", {})) == set(needs[cid])
        if cid == "waiting":
            gates.ask_person({**_approve_request("waiting")(s), "personOnly": True})
        built.append(cid)
        return {"best": {"glbPath": str(mesh), "sha256": plan._file_sha(mesh), "accepted": True}}

    def group_build(state):
        assert set(state.get("siblingBuilt", {})) == {k for cid in state["members"] for k in needs[cid]}
        return {"best": {cid: build(row)["best"] for cid, row in state["members"].items()}}

    registry.register(_fake_definition(concept, split=split, contract=lambda s: {"planWorkers": contract},
                                       partreview=build, module_review=group_build))
    rid = runtime.start(ID, {"conceptPath": concept, **RIGID}, policy={"mode": "auto"})["run_id"]
    item = _question(runtime, rid)
    wait_for(lambda: "link" in built or runtime.records.run(rid)["status"] == "failed", 60)
    assert built == ["frame", "cap", "link"], runtime.records.run(rid)["error"]
    if contract == "reviewAll":
        wait_for(lambda: any(r["graph"] == "views" and r["input"]["component"]["id"] == "link"
                             and r["status"] == "completed" for r in runtime.records.children(rid)), 60)
    paused = _parts(runtime, rid, "module")["pending"] if grouped else _parts(runtime, rid, "build")["waiting"]
    assert paused["status"] == "waiting_human"
    _answer(runtime, item, "approve")
    _until(runtime, rid, "completed")
    reviewed = [r["input"]["component"]["id"] for r in runtime.records.children(rid) if r["graph"] == "views"]
    assert sorted(built) == sorted(reviewed) == sorted(needs)


@pytest.mark.parametrize("technically_valid", [True, False])
def test_early_shape_repair_is_checked_before_any_consumer(runtime, concept, tmp_path, technically_valid):
    initial = chest(tmp_path / "initial.glb")
    updated = chest(tmp_path / "updated.glb", extra=True)
    built, reviewed = [], []
    needs = {"waiting": [], "frame": [], "link": ["frame"]}

    def split(_state):
        parts = {k: planned(k, "hard_surface", dependsOn=deps, assembly=k, material="surface")
                 for k, deps in needs.items()}
        return {"components": parts, "order": list(needs), "targetLength": 4., "planRound": 1,
                "modulePlan": {"titles": {k: k for k in needs}, "palette": {"surface": ["d2dffa", .4, .1]}}}

    def build(state):
        (cid, row), = state["members"].items()
        if cid == "waiting":
            gates.ask_person({**_approve_request("waiting")(state), "personOnly": True})
        repair = cid == "frame" and cid in built
        if repair:
            assert not state.get("siblingBuilt")
            assert row["previous"]["sha256"] == plan._file_sha(initial)
            assert row["start"] == "shape" and "top (shape): missing detail" in row["request"]
        if cid == "link":
            assert reviewed.count("frame") == (2 if technically_valid else 1)
            assert set(row["dependencyViews"]) == {"frame"}
        built.append(cid)
        mesh = updated if repair else initial
        ok = not repair or technically_valid
        return {"best": {cid: {"glbPath": str(mesh), "sha256": plan._file_sha(mesh), "backend": "procedural",
                               "checks": {"ok": ok, "issues": [] if ok else ["technical defect"]}}}}

    def check(state):
        cid = state["component"]["id"]
        views = {key: {"status": "match", "note": "visible"} for key in part_views.VIEWS}
        if cid == "frame" and cid not in reviewed:
            views["top"] = {"status": "change", "fix": "shape", "note": "missing detail"}
        elif cid == "frame":
            assert technically_valid and state["part"]["sha256"] == plan._file_sha(updated)
        reviewed.append(cid)
        source = state["sheet"]
        return {"report": {**part_views.verdict({"views": views}), "componentId": cid,
                "sheetSha256": source["sha256"], "modelSha256": state["part"]["sha256"],
                "comparison": source["path"], "comparisonSha256": source["sha256"]}}

    registry.register(_fake_definition(concept, split=split, module_review=build, compare_views=check,
                                       contract=lambda s: {"planWorkers": "reviewAll", "draftWorkers": True}))
    rid = runtime.start(ID, {"conceptPath": concept, **RIGID}, policy={"mode": "auto", "maxRework": 1})["run_id"]
    item = _question(runtime, rid)
    wait_for(lambda: built.count("frame") == 2 or runtime.records.run(rid)["status"] == "failed", 30)
    assert built == ["frame", "frame"] and reviewed == ["frame"], runtime.records.run(rid)["error"]
    _answer(runtime, item, "approve")
    wait_for(lambda: runtime.records.run(rid)["status"] in ("completed", "failed"), 60)
    final = runtime.records.run(rid)
    assert final["status"] == "completed", final.get("error")
    assert sorted(built) == ["frame", "frame", "link", "waiting"]
    record = runtime._graph(final).get_state(runtime._config(rid)).values["built"]["frame"]
    if technically_valid:
        assert sorted(reviewed) == ["frame", "frame", "link", "waiting"] and record["viewReview"]["passed"]
    else:  # the repair was no usable mesh: the version before it goes on with its open fault
        assert record["sha256"] == plan._file_sha(initial) and record["viewReview"]["handedOn"]
        assert "missing detail" in record["viewReview"]["faults"][0]["what"]


@pytest.mark.parametrize("linked", [False, True])
def test_independent_views_finish_while_a_sibling_waits_and_a_rejected_branch_stays_closed(runtime, concept, tmp_path, linked):
    mesh = chest(tmp_path / "object.glb")
    needs = {"waiting": [], "declined": [], "ready": []}
    if linked:
        needs.update(closed=["declined"], released=["ready"])
    built, reviewed = [], []

    def split(_state):
        parts = {k: planned(k, "hard_surface", dependsOn=sources) for k, sources in needs.items()}
        return {"components": parts, "order": list(parts), "targetLength": 4., "planRound": 1}

    def build(state):
        cid = state["component"]["id"]
        if cid == "waiting":
            gates.ask_person({**_approve_request("waiting")(state), "personOnly": True})
        if cid == "closed":
            assert reviewed.count("declined") == 2
        assert set(state.get("dependencyViews", {})) == set(needs[cid])
        built.append(cid)
        return {"best": {"glbPath": str(mesh), "sha256": plan._file_sha(mesh), "accepted": True}}

    def check(state):
        cid = state["component"]["id"]
        angles = {key: {"status": "match", "note": "visible"} for key in part_views.VIEWS}
        if cid == "declined" and cid not in reviewed:
            angles["front"] = {"status": "change", "fix": "shape", "note": "protrusion is missing"}
        reviewed.append(cid)
        source = state["sheet"]
        return {"report": {**part_views.verdict({"views": angles}), "componentId": cid,
                "sheetSha256": source["sha256"], "modelSha256": state["part"]["sha256"],
                "comparison": source["path"], "comparisonSha256": source["sha256"]}}

    registry.register(_fake_definition(concept, split=split, contract=lambda s: {"planWorkers": "reviewAll"},
                                       partreview=build, compare_views=check))
    rid = runtime.start(ID, {"conceptPath": concept, **RIGID}, policy={"mode": "auto", "maxRework": 1})["run_id"]
    item = _question(runtime, rid)
    expected = set(needs) - {"waiting", "closed"}
    wait_for(lambda: expected <= set(reviewed) or runtime.records.run(rid)["status"] == "failed", 60)
    assert set(built) == set(reviewed) == expected, runtime.records.run(rid)["error"]
    assert reviewed.count("declined") == 1
    _answer(runtime, item, "approve")
    _until(runtime, rid, "completed")
    assert sorted(built) == sorted(reviewed) == sorted([*needs, "declined"])


def test_task_graph_keeps_module_responsibilities_and_invalidates_only_consumers():
    from core_daemon.workflow.model3d import part_tasks

    needs = {"b": ["a"], "c": [], "d": ["a", "c"], "a": [], "e": ["d"], "f": ["a"]}
    state = {"inputKind": "concept", "modulePlan": {"titles": {"kit": "kit"}}, **RIGID,
             "order": list(needs), "components": {cid: planned(cid, "hard_surface", assembly="kit", dependsOn=parents)
                                                  for cid, parents in needs.items()}}
    assert not part_tasks.applicable(state)
    assert part_tasks.applicable({**state, "planWorkers": True})
    assert not part_tasks.applicable({**state, "planWorkers": True, "rebuild": ["a"]})
    singles = {**state, "order": ["a", "c"]}
    assert not part_tasks.applicable({**singles, "planWorkers": True})
    assert part_tasks.applicable({**singles, "planWorkers": "reviewAll"})
    assert not part_tasks.applicable({**singles, "planWorkers": "reviewAll", "inputKind": "edit"})
    workers, checks, schedule = part_tasks._tasks(state, needs)
    assert sorted(sorted(m) for m in workers.values()) == [["a", "c"], ["b", "f"], ["d"], ["e"]]
    mixed = {**state, "planWorkers": "reviewAll", "sheets": {"b": {"draftSource": {"sha256": "source"}}}}
    assert part_tasks._tasks(mixed, needs)[0] == workers
    fast, _, timing = part_tasks._tasks({**mixed, "draftWorkers": True}, needs)
    parallel = {**mixed, "draftWorkers": True, "independentWorkers": True}
    singles, _, _ = part_tasks._tasks(parallel, needs)
    assert len(singles) == len(needs) and all(len(items) == 1 for items in singles.values())
    joint = {**parallel, "components": {cid: {**part, "jointDesign": cid in {"b", "f"}}
                                        for cid, part in state["components"].items()}}
    joined, _, _ = part_tasks._tasks(joint, needs)
    assert [group for group in joined.values() if len(group) > 1] == [["b", "f"]]
    projected = {**parallel, "sheets": dict.fromkeys(needs, mixed["sheets"]["b"]),
                 "components": {cid: {**part, "material": "paint" if cid != "a" else "glass"}
                                for cid, part in state["components"].items()}}
    waves = part_tasks._finish_waves(projected, needs, list(reversed(needs)))
    assert waves["b"] == waves["f"] == ("b", "f")
    assert waves["a"] == ("a",) and waves["c"] == ("c",)
    for picture in ({"drawingMethod": "picture"}, {"drawingMethod": "picture", "given": True}):
        mixed_boards = {**projected, "sheets": {**projected["sheets"], "f": picture}}
        release = part_tasks._finish_waves(mixed_boards, needs, list(needs))
        assert release["b"] == ("b",) and release["f"] == ("f",)
    edited = {**projected, "sheets": {**projected["sheets"], "f": {"baseline": True}}}
    assert "f" not in part_tasks._finish_waves(edited, needs, list(needs))
    drafts, = [key for key, ids in fast.items() if ids == ["b"]]
    job, = [key for key, ids in fast.items() if ids == ["f"]]
    assert timing[drafts] == timing[job] == ["views.a"]
    assert timing["views.b"] == [drafts] and timing["views.f"] == [job]
    assert len(fast) == len(workers) + 1
    for key, members in workers.items():
        for cid in members:
            assert {checks[job] for job in schedule[key]} == set(needs[cid])
    built = {cid: {"sha256": cid, "viewReview": {"passed": True}} for cid in needs}
    before = {cid: cid for cid in needs}
    built["a"] = {"sha256": "corrected"}
    queue, early = part_tasks.remaining(state, built, before)
    assert set(queue) == {"b", "d", "e", "f"} and early == ["c"] and set(built) == {"a", "c"}


def test_first_pass_repaint_preserves_consumers_only_on_verified_unchanged_inputs():
    from core_daemon.workflow.model3d import part_tasks, part_views

    needs = {"a": [], "b": ["a"], "c": ["b"], "d": [], "e": ["d", "a"]}
    state = {"order": list(needs), "components": {cid: {"dependsOn": refs} for cid, refs in needs.items()}}
    initial = {cid: cid for cid in needs}
    built = {cid: {"sha256": cid, "viewReview": {"passed": True}} for cid in needs}
    built["a"] = {"sha256": "new", "geometrySourceSha256": "a", "checks": {"ok": True}}
    pair = {"componentId": "a", "modelSha256": "new", "previousSha256": "a"}
    for proof in ({}, {"a": {**pair, "previousSha256": "wrong"}}, {"a": {**pair, "componentId": "d"}}):
        candidates = dict(built)
        queue, early = part_tasks.remaining(state, candidates, initial, proof)
        assert set(queue) == {"b", "c", "e"} and early == ["d"] and set(candidates) == {"a", "d"}
    pairs = {"a": pair}
    queue, early = part_tasks.remaining(state, built, initial, pairs)
    assert set(early) == {"b", "c", "d", "e"} and set(built) == set(needs)
    assert set(queue) == {"b", "c", "e"} and all(j["fitInputs"] == {"a": "a"} for j in queue.values())
    review = {**state, "built": built, "finishComparisons": pairs}
    part_views._fulfill(review, queue, set(early))
    assert set(queue) == {"b", "c", "e"}
    part_views._fulfill(review, queue, set(needs))
    assert not queue
    built["d"] = {"sha256": "new-shape"}
    queue, early = part_tasks.remaining(state, built, initial, pairs)
    assert "e" not in built and "fitInputs" not in queue["e"]
    assert set(early) == {"b", "c"}


@pytest.mark.parametrize("plan_workers", [False, "reviewAll"])
def test_resumed_camera_result_without_feature_evidence_checks_only_that_component(runtime, concept, tmp_path, plan_workers):
    from core_daemon.workflow.model3d import master_features

    mesh = chest(tmp_path / "same-master.glb")
    digest = plan._file_sha(mesh)
    built, seen = [], []

    def make(state):
        cid = state["component"]["id"]
        built.append(cid)
        observed = [{**i, "present": "yes", "note": "seen"} for i in surface._checklist(state)]
        review = {"accept": True, "checklist": observed}
        if cid == "wall":
            review["sha256"] = digest
        return {"best": {"glbPath": str(mesh), "sha256": digest, "review": review, "checks": {"ok": True}}}

    def check(state):
        cid, sheet = state["component"]["id"], state["sheet"]
        assert state["part"]["sha256"] == digest
        views = {k: {"status": "match", "note": "visible"} for k in part_views.VIEWS}
        report = {**part_views.verdict({"views": views}), "componentId": cid, "modelSha256": digest,
                  "comparison": sheet["path"], "comparisonSha256": sheet["sha256"], "sheetSha256": sheet["sha256"]}
        if cid in seen:
            assert cid == "gate" and seen.count(cid) == 1
            items = state["requiredFeatures"]
            answers = {item["id"]: {"view": "iso", "status": "match", "note": "seen"} for item in items}
            report["studio"] = {"cameras": views}
            report = master_features.finish(gates.context(), state, report, {}, "", items, answers, tmp_path)
        seen.append(cid)
        return {"report": report}

    registry.register(_fake_definition(concept, partreview=make, compare_views=check,
                                      contract=lambda _: {"planWorkers": plan_workers}))
    rid = runtime.start(ID, {"conceptPath": concept, "masterOnly": True, **RIGID},
                        policy={"mode": "auto"})["run_id"]
    _until(runtime, rid, "completed")
    assert sorted(built) == ["gate", "wall"] and sorted(seen) == ["gate", "gate", "wall"]


def _reviewed_definition(concept, tmp_path, monkeypatch, decision, *, suggestion=False, delivery_budget=None):
    """Exercise real GLB rendering, review validation and archival. No agent, encoder or Blender process."""
    model = chest(tmp_path / "visible.glb")
    sha = plan._file_sha(model)
    seen = []

    def built(state):
        observed = [{**i, "present": "yes", "note": "verified on the model"} for i in surface._checklist(state)]
        review = {"accept": True, "sha256": sha, "checklist": observed}
        return {"best": {"glbPath": str(model), "sha256": sha, "review": review, "checks": {"ok": True}}}

    def join(state):
        return {"assembly": {"glbPath": str(model), "triangles": 24, "owners": {"Body": "wall", "Lid": "gate"},
                             "partViews": part_views.require_complete(state, placed=True)}}

    def judge(ctx, instruction, check, *, files, **options):
        assert all(f"{k}.png" in files and files[f"{k}.png"].is_file() for k in assemble.ANGLES)
        seen.append("whole")
        issues = [{"componentId": "wall", "what": "alternate edge treatment", "from": "shape",
                   "optional": True, "priority": "minor", "kind": "other"}] if suggestion else []
        return answered(check({"visualPass": True, "parts": {"wall": {"seen": 1}, "gate": {"seen": 1}},
                               "score": 4.2 if suggestion else 9, "issues": issues, "missing": []}))

    monkeypatch.setattr(assemble.ai, "ask", judge)
    monkeypatch.setattr(assemble, "_turntable", lambda *a: {"decision": decision, "note": decision})
    monkeypatch.setattr(engineering, "imported", lambda *_: {})
    registry.register(_fake_definition(concept, join=join, partreview=built, iface=lambda _: {"interfaces": {"ok": True}},
                                       render=None, highpoly=None, arc=None,
                                       budget=delivery_budget or (lambda _: pytest.fail("No low-poly work was requested"))))
    return model, sha, seen


@pytest.mark.parametrize("decision", ["accept", "skipped"])
def test_master_only_stops_after_archiving_the_actual_reviewed_glb(runtime, store, concept, tmp_path, monkeypatch, decision):
    model, sha, seen = _reviewed_definition(concept, tmp_path, monkeypatch, decision)
    run_id = runtime.start(ID, {"conceptPath": concept, "prompt": "study", "masterOnly": True, **RIGID},
                           policy={"mode": "auto"})["run_id"]
    wait_for(lambda: runtime.records.run(run_id)["status"] in ("completed", "failed", "waiting_human"), 60)
    final = runtime.records.run(run_id)
    assert final["status"] == "completed", final.get("error")
    result = final["output"]["digest"]
    assert seen == ["whole"] and result["assetId"] == final["final_asset_id"] == "glb-" + sha
    review = result["masterReview"]
    assert review["modelSha256"] == sha
    assert review["passed"] is result["passed"] is (decision == "accept")
    assert review["interfacesPassed"] and review["assemblyPassed"] is (decision == "accept")
    assert [row["id"] for row in review["parts"]] == ["gate", "wall"]
    assert all(row["passed"] and row["angles"] == list(part_views.VIEWS) for row in review["parts"])
    assert "qualityTarget" not in result and "deliverySpec" not in result
    assert bool(store.list_assets()) is (decision == "accept")
    with store.open_asset_path(result["assetId"]) as path:
        assert Path(path).read_bytes() == model.read_bytes()


@pytest.mark.parametrize("mode", ["auto", "custom"])
def test_optional_improvement_preserves_the_verified_render_and_never_rebuilds(
        runtime, store, concept, tmp_path, monkeypatch, mode):
    model, sha, seen = _reviewed_definition(concept, tmp_path, monkeypatch, "accept", suggestion=True)
    policy = {"mode": mode} if mode == "auto" else {"mode": mode, "stops": {"highpoly": True}}
    run_id = runtime.start(ID, {"conceptPath": concept, "prompt": "study", "masterOnly": True, **RIGID},
                           policy=policy)["run_id"]
    if mode == "custom":
        item = _question(runtime, run_id)
        assert item["node_id"] == "highpoly"
        _answer(runtime, item, "approve")
    wait_for(lambda: runtime.records.run(run_id)["status"] in ("completed", "failed"), 60)
    final = runtime.records.run(run_id)
    assert final["status"] == "completed", final.get("error")
    result = final["output"]["digest"]
    assert seen == ["whole"] and result["passed"] and result["assetId"] == "glb-" + sha
    assert result["masterReview"]["passed"] and all(row["passed"] for row in result["masterReview"]["parts"])
    details = result["reviewDetails"]
    assert details["score"] == 4.2 and details["visualPass"] and details["problems"]["shape"] == 0
    assert [idea["what"] for idea in details["suggestions"]] == ["alternate edge treatment"]
    with store.open_asset_path(result["assetId"]) as path:
        assert Path(path).read_bytes() == model.read_bytes()


def test_person_can_keep_reviewed_master_without_turning_rejection_into_a_pass(
        runtime, store, concept, tmp_path, monkeypatch):
    model, sha, seen = _reviewed_definition(concept, tmp_path, monkeypatch, "revise")
    run_id = runtime.start(ID, {"conceptPath": concept, "prompt": "study", "masterOnly": True, **RIGID},
                           policy={"mode": "custom", "stops": {"highpoly": True}})["run_id"]
    item = _question(runtime, run_id)
    assert item["node_id"] == "highpoly"
    assert not store.list_assets()
    _answer(runtime, item, "approve")
    _until(runtime, run_id, "completed")
    result = runtime.records.run(run_id)["output"]["digest"]
    assert seen == ["whole"]
    assert result["passed"] is result["masterReview"]["passed"] is False
    assert result["masterReview"]["assemblyPassed"] is False
    approval = result["masterReview"]["userApproval"]
    assert approval == {"channel": "in_app", "modelSha256": sha, "interruptId": item["interrupt_id"]}
    completed = runtime.records.run(run_id)
    assert runtime.summary(completed)["userApproved"] is True
    assert not runtime.summary({**completed, "final_asset_id": "glb-" + "a" * 64}).get("userApproved")
    assert [row["id"] for row in store.list_assets()] == ["glb-" + sha]
    assert store.asset_path(result["assetId"]).read_bytes() == model.read_bytes()
    assert store.history(result["assetId"])[0]["operation"]["userApproval"] == approval


@pytest.mark.parametrize("decision", ["accept", "skipped"])
def test_a_model_requested_by_an_effect_stays_private_and_requires_the_same_reviewed_file(
        runtime, store, concept, tmp_path, monkeypatch, decision):
    """Exercise the actual VFX fan-out, model prepare, review, archive and handover inside a small test workflow."""
    from core_daemon.references import clean_image
    from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition
    from core_daemon.workflow.vfx_steps.state import VfxState
    from core_daemon.workflow.vfx_steps.steps import wait_components

    model, sha, seen = _reviewed_definition(concept, tmp_path, monkeypatch, decision)
    other = tmp_path / "reference.png"
    Image.new("RGB", (100, 100), (80, 10, 100)).save(other)
    pictures = [{"path": str(clean_image(store, p)), "seconds": None, "at": t}
                for t, p in enumerate([Path(concept), other])]
    component = {"id": "prop", "goal": "study", "workflow": ID, "after": [], "concept": "image1",
                 "references": ["image1", "image2"]}
    data = {"prompt": "scene", "pictures": pictures, "components": {},
            "assembly": {"category": "effect", "design": {"color": "#FFFFFF"}, "components": [component]}}
    own = "model.test_owner"
    registry.register(WorkflowDefinition(
        id=own, domain="model_test_owner", label="VFX", stages=(StageSpec("s", "Make"),),
        graphs={"main": GraphSpec("main", VfxState, "make", [NodeSpec("make", "Make", "s", fn=wait_components)])},
        digest=lambda state: state["components"]["prop"]))
    try:
        rid = runtime.start(own, data, policy={"mode": "auto"})["run_id"]
        wait_for(lambda: runtime.records.run(rid)["status"] in ("completed", "failed", "waiting_human"), 60)
        final = runtime.records.run(rid)
        children = runtime.records.children(rid)
        assert len(children) == 1, final.get("error")
        child = children[0]
        assert child["status"] == "completed", child.get("error")
        assert child["workflow_id"] == ID and child["input"]["masterOnly"] is True
        assert child["input"]["conceptPath"] == pictures[0]["path"]
        assert [row["path"] for row in child["input"]["pictures"]] == [pictures[1]["path"]]
        assert seen == ["whole"] and not store.list_assets()
        if decision != "accept":
            assert final["status"] == "failed" and "未通过四视图和整机复核" in str(final["error"])
            return
        assert final["status"] == "completed", final.get("error")
        received = final["output"]["digest"]
        assert received["reviewedSha256"] == sha and received["model"]["triangles"] == 24
        assert received["model"]["assetId"] == child["final_asset_id"] == "glb-" + sha
        with store.open_asset_path(received["model"]["assetId"]) as path:
            assert Path(path).read_bytes() == model.read_bytes()
    finally:
        registry.unregister(own)


def test_changed_master_or_review_files_are_not_published(store, tmp_path):
    model = chest(tmp_path / "accepted.glb")
    image = tmp_path / "front.png"
    image.write_bytes(fake_sheet_png([1., 1., 1.]))
    state = {"order": ["sole"], "masterOnly": True, "assetType": "rigid_assembly", "passed": True,
             "built": {"sole": {"sha256": plan._file_sha(model)}}, "interfaces": {"ok": True},
             "assembly": {"glbPath": str(model)}, "renders": {name: str(image) for name in assemble.ANGLES}}
    bound = assemble._review_inputs(state)
    state["assembly"]["reviewInputs"] = bound
    state["verdict"] = {"accept": True, "reviewInputs": bound}
    with run_context(store):
        for change in ({"renders": {}}, {"interfaces": {"ok": False}}, {"verdict": {"accept": True}}):
            with pytest.raises(Problem, match="复核图已改变或不完整"):
                deliver_steps.arc({**state, **change})
        image.write_bytes(b"replaced")
        with pytest.raises(Problem, match="复核图已改变或不完整"):
            deliver_steps.arc(state)
        image.write_bytes(fake_sheet_png([1., 1., 1.]))
        chest(model, extra=True)
        with pytest.raises(Problem, match="复核图已改变或不完整"):
            deliver_steps.arc(state)
    assert not store.list_assets()


def test_retry_of_failed_blueprint_redraws_once_with_its_findings_and_rechecks_old_sibling(runtime, concept):
    definition = _fake_definition(concept)
    graph = definition.graphs["sheet"]
    draws, checks = [], []
    draw = next(n.fn for n in graph.nodes if n.id == "draw")

    def record(state):
        cid = state["component"]["id"]
        before = state.get("sheet") or {}
        draws.append((cid, before.get("feedback"), gates.retrying()))
        return {**draw(state), "round": 1 + state.get("round", 0)}

    def inspect(state):
        cid = state["component"]["id"]
        checks.append((cid, gates.retrying()))
        reject = cid == "gate" and state["round"] <= 2
        return {"sheet": {**state["sheet"], "verdict": {
            **sheet_observations(state["component"]), "accept": not reject, "issues": ["missing geometry"] if reject else []}}}

    def output(state):
        result = sheets.sheet_output(state)
        if state["component"]["id"] == "wall" and sum(k == "wall" for k, _ in checks) == 1:
            result["sheet"] = {**result["sheet"], "verdict": {"accept": True}}
        return result

    jobs = {"draw": record, "blueprint": inspect}
    revised = dataclasses.replace(graph, nodes=tuple(dataclasses.replace(n, fn=jobs[n.id]) if n.id in jobs else n
                                                    for n in graph.nodes), output=output)
    registry.register(dataclasses.replace(definition, graphs={**definition.graphs, "sheet": revised}))
    rid = runtime.start(ID, {"conceptPath": concept, **RIGID}, policy={"mode": "auto", "maxRework": 0})["run_id"]
    _until(runtime, rid, "failed")
    gate = next(c for c in runtime.records.children(rid) if c["child_key"] == "gate")
    assert "missing geometry" in gate["error"]
    assert sorted(draws) == [("gate", None, False), ("wall", None, False)]
    runtime.recover(rid)
    _until(runtime, rid, "failed")
    assert draws[-1] == ("gate", "missing geometry", False) and len(draws) == 3
    runtime.recover(gate["run_id"])
    wait_for(lambda: runtime.records.run(rid)["status"] in ("completed", "failed"), 60)
    final = runtime.records.run(rid)
    assert final["status"] == "completed", final.get("error")
    assert draws[-1] == ("gate", "missing geometry", False) and len(draws) == 4
    assert sorted(checks) == [("gate", False)] * 3 + [("wall", False)] * 2


def test_drawings_resolve_a_box_projection_without_waiting_for_it_to_pass(runtime, store, tmp_path, monkeypatch):
    with run_context(store) as ctx:
        layout, drawing = aperture_state(tmp_path, monkeypatch, ctx)
    seen = []

    def draw(given):
        seen.append("drawing")
        sheet = {"componentId": "shape", "path": str(drawing), "sha256": plan._file_sha(drawing),
                 "binding": sheets.binding(given["component"], sheets._source(given)), "attempts": 1}
        return {"sheet": sheet, "round": 1}

    def contract(state):
        seen.append("contract")
        assert state["blockout"]["passed"] and state["blockout"]["hull"]["iou"] > .96
        return {}

    registry.register(_fake_definition(layout["conceptPath"], split=lambda s: layout, blockout=None, draw=draw,
                                       contract=contract, sheetcheck=None))
    run_id = runtime.start(ID, {"conceptPath": layout["conceptPath"], **RIGID}, policy={"mode": "auto"})["run_id"]
    wait_for(lambda: runtime.records.run(run_id)["status"] in ("completed", "failed", "waiting_user"), 60)
    final = runtime.records.run(run_id)
    assert final["status"] == "completed", (final.get("error"), seen)
    assert seen == ["drawing", "contract"]
    assert [item["graph"] for item in runtime.records.children(run_id)].count("sheet") == 1


@pytest.mark.parametrize("modular", [False, True])
def test_live_progress_only_counts_chosen_branch(runtime, offline, concept, modular):
    split = next(n for n in offline.graphs["main"].nodes if n.id == "split")
    chosen = {"modulePlan": {"titles": {"frame": "frame"}}} if modular else {}
    registry.register(_with_main(offline, split=dataclasses.replace(
        split, fn=lambda state: {**split.fn(state), **chosen}, review=_approve_request("Inspect route"))))
    run_id = runtime.start(ID, {"conceptPath": concept, **RIGID},
                           policy={"mode": "custom", "stops": {"split": True}})["run_id"]
    _until(runtime, run_id, "waiting_human")
    nodes = runtime.detail(run_id)["nodes"]
    status = {n["id"]: n["status"] for n in nodes}
    assert status["module_shape"] == ("pending" if modular else "skipped")
    assert status["shape"] == ("skipped" if modular else "pending")
    assert status["draw"] == status["compare_views"] == "pending"
    if modular:
        assert len([n for n in nodes if n["stage"] == "high" and n["status"] != "skipped"]) == 6


def test_split_choice_reaches_automatic_budget_without_a_form(runtime, offline, concept, monkeypatch):
    # A real mesh is measured automatically after the planner and the user's builder choice.
    mesh = chest(Path(concept).with_suffix(".glb"))
    original = next(n for n in offline.graphs["main"].nodes if n.id == "arc")
    offline = _with_main(offline, arc=dataclasses.replace(original, fn=lambda s: {
        "master": {"assetId": "m1", "path": str(mesh), "sha256": plan._file_sha(mesh)}}))
    registry.register(_with_main(offline, **{n.id: n for n in DEFN.graphs["main"].nodes if n.id in ("split", "budget")}))
    part = {"id": "wheel", "label": "wheel", "details": ["a tyre"], "inferred": [],
            "placements": [{"id": "wheel_1", "centerYUp": [0, 0.5, 0], "sizeYUp": [1, 1, 1]}]}
    answers = iter([{"title": "Wheel", "parts": [part], "targetLength": 2, "notes": ""}, [part]])  # after the checks
    monkeypatch.setattr(plan.ai, "ask", lambda *a, **kw: answered(next(answers)))
    run_id = runtime.start(ID, {"conceptPath": concept, **RIGID, "budget": {"category": "small_prop"}},
                           policy={"mode": "custom", "stops": {"split": True}})["run_id"]

    def state():
        return runtime._graph(runtime.records.run(run_id)).get_state(runtime._config(run_id)).values

    _until(runtime, run_id, "waiting_human")
    assert not next(n for n in runtime.detail(run_id)["nodes"] if n["id"] == "intake")["canReview"]
    runtime.resume(run_id, {"action": "approve", "itemDecisions": {"wheel": {"backend": "blender"}}}, "in_app")
    _until(runtime, run_id, "completed")
    wheel = state()["components"]["wheel"]
    assert wheel["backend"] == "blender" and wheel["backendChoice"]["by"] == "user"
    assert state()["master"]["assetId"] == "m1"
    assert state()["budget"]["maxTriangles"] == 24 and state()["budget"]["source"] == "geometry"
    assert not runtime.detail(run_id)["interrupts"]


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
    assert {child["graph"] for child in children} == {"study", "sheet", "build", "views"}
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
    retries = []

    def choose(_ctx, prompt, check, **kwargs):
        assert "no previous sheet" in prompt and "previousFailure" in prompt and "quota used up" in prompt
        assert "Wall" in prompt and "Gate" not in prompt
        retries.append(prompt)
        return answered(check({"drawingMethod": "picture"}))

    monkeypatch.setattr(sheets.ai, "ask", choose)
    runtime.recover(rid)
    _until(runtime, rid, "completed")
    assert len(retries) == 1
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
    choices = []

    def project(_ctx, prompt, check, **kwargs):
        if "Choose the drawing method" in prompt:
            assert "No image generator is available" in prompt
            choices.append(prompt)
            return answered(check({"drawingMethod": "projection"}))
        return answered(check({"solids": [["box", "body", 0, 0, 0, 100, 100, 100, {"bevel": 5}]],
                               "palette": {"body": ["a57b40", .5, .8]}}))

    monkeypatch.setattr(sheets.ai, "ask", project)
    monkeypatch.setattr(sheets.ai, "draw", lambda *a, **k: pytest.fail("no generator is available"))
    runtime.recover(rid)
    _until(runtime, rid, "completed")
    assert len(choices) == 2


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
    return {"id": pid, "label": pid.title(), "description": f"the {pid}", "details": ["one visible feature"],
            "formType": form, "drawingMethod": "picture",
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
        if "the inventory does not have" in instruction:
            return json.dumps({"missing": []})
        return json.dumps({"title": "Kit", "category": "medium_prop", "includeColliders": False,
                           "visibleKinds": len(self.parts), "targetLength": 1.0, "notes": "", "parts": self.parts})

    def start(self, mode: str, parts: list[dict], *stops: str) -> str:
        self.parts = parts
        real = dict.fromkeys(("split", "choose", "ready", "picture", "website"))
        registry.register(_fake_definition(self.concept, **real, partreview=lambda s: {
            "review": {"accept": True}, "best": {"glbPath": str(self.glb), "sha256": plan._file_sha(self.glb), "backend": s["backend"]}}))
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


@pytest.mark.parametrize("mode, parts, signed, expected, said", [
    pytest.param("key", MIXED, {"tripo": True, "meshy": False}, {"crate": "tripo", "dragon": "blender"}, None, id="one-site"),
    pytest.param("auto", MIXED, {"tripo": True, "meshy": True}, {"crate": "meshy", "dragon": "blender"}, None, id="two-sites"),
    pytest.param("key", MIXED, {"tripo": False, "meshy": False}, {"crate": "blender", "dragon": "blender"}, "没有登录 Tripo；没有登录 Meshy", id="signed-out"),
    pytest.param("auto", MIXED, None, {"crate": "blender", "dragon": "blender"}, "桌面版没有在线", id="app-closed"),
    pytest.param("auto", [planned("statue", "organic")], {"tripo": False, "meshy": True}, {"statue": "meshy"}, None, id="one-organic-object"),
    pytest.param("auto", [planned("statue", "organic", backend="blender"), planned("tank", "hard_surface", backend="tripo")],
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


@pytest.mark.parametrize("mode, answer, builder", [("auto", "approve", "tripo"), ("key", "fallback", "blender")])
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
    monkeypatch.setattr(sheets.ai, "ask", lambda _ctx, prompt, check, **kwargs: answered(check({"drawingMethod": "picture"})))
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


def test_manual_library_choice_is_visible_before_low_poly_and_bound_to_exact_qa(
        runtime, store, concept, tmp_path, monkeypatch):
    from types import SimpleNamespace
    archived = []

    def budget(state):
        archived.append((state, store.list_assets()))
        return {"budget": {"maxTriangles": 999}}

    model, sha, seen = _reviewed_definition(concept, tmp_path, monkeypatch, "revise", delivery_budget=budget)
    run_id = runtime.start(ID, {"conceptPath": concept, "prompt": "study", **RIGID},
                           policy={"mode": "custom", "stops": {"highpoly": True}})["run_id"]
    item = _question(runtime, run_id)
    assert item["node_id"] == "highpoly" and not store.list_assets()
    _answer(runtime, item, "approve")
    wait_for(lambda: archived)
    state, assets = archived[0]
    assert [asset["id"] for asset in assets] == ["glb-" + sha]
    assert not state["passed"]
    consent = state["master"]["userApproval"]
    assert consent["interruptId"] == item["interrupt_id"]
    assert store.operation(assets[0]["id"])["userApproval"] == consent
    ctx = SimpleNamespace(run_id=run_id, root_run_id=run_id)
    state = {**state, "low": {"masterSha256": sha}}
    hashes = ["1" * 64, "2" * 64, "3" * 64]
    qa = {"passed": True, "modelSha256": hashes[0], "lodSha256": hashes,
          "checks": {"lod": {"status": "passed"}}}
    assert deliver_steps._approved_delivery(ctx, state, qa, hashes) == consent
    for change in ({"passed": False}, {"modelSha256": sha}, {"checks": {}}, {"faults": ["broken"]}):
        assert not deliver_steps._approved_delivery(ctx, state, {**qa, **change}, hashes)
    assert not deliver_steps._approved_delivery(ctx, state, qa, hashes[::-1])
    assert not deliver_steps._approved_delivery(ctx, {**state, "low": {}}, qa, hashes)
    assert not deliver_steps._personal_approval(SimpleNamespace(run_id="child", root_run_id=run_id), state, sha)
    assert not deliver_steps._personal_approval(ctx, {**state, "history": []}, sha)
    with pytest.raises(Problem, match=".+"):
        deliver_steps._personal_approval(ctx, state, "4" * 64)
