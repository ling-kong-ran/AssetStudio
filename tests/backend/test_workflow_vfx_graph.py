"""Workflow routing contract: real checkpoints and gates, all media and model providers stubbed.

Live generation goes through the running studio's composer. Never generate an asset in this suite.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, registry
from core_daemon.workflow.graphs import vfx
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.vfx_steps import sheet, steps

PROMPT = "a test brief"
FIXTURE = Path(__file__).parent.parent / "fixtures" / "vfx-designs.json"


def existing_graph():
    return json.loads(FIXTURE.read_text(encoding="utf8"))["designs"]["campfire"]


class Viewport:
    def __init__(self):
        self.sheets = []
        self.blocked = False

    def capture(self, ctx, graph, color):
        self.sheets.append(graph)
        paths = {}
        # Distinct non-image sentinels, never rendered. Hash-based cache must bind to one round only.
        folder = ctx.new_dir()
        for name in ("sheetPath", "anglesPath", "heroPath", "motionPath"):
            path = folder / (name + ".png")
            path.write_text(name+str(len(self.sheets)), encoding="ascii")
            paths[name] = str(path)
        return dict(paths, render="studio-webgl", frames=[0,5,10,17,24],
            technical={"axes":dict.fromkeys(["coverage","framing","motion","contrast","lifecycle","budget"],5),
                       "points":30,"issues":[],"calls":4,"blocked":self.blocked})

@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "catalog")


@pytest.fixture
def runtime(store):
    registry.register(vfx.DEFINITION)
    runtime = WorkflowRuntime.for_store(store)
    yield runtime
    runtime.close()


@pytest.fixture
def viewport(monkeypatch):
    fake=Viewport()
    monkeypatch.setattr(steps, "_plan", lambda *args: dict(graph=existing_graph(),planner="fixture",
        notices=[],name="test", kind="flame",color="#f47842",category="环境特效"))
    monkeypatch.setattr(sheet, "capture", fake.capture)
    monkeypatch.setattr(steps, "_bake_once", lambda *args: dict(assetId="approved-asset",glbPath="mock.glb"))
    monkeypatch.setattr(steps, "_package", lambda *args:"test.zip")
    return fake


def drive(runtime, run_id, decide=None, timeout=120):
    """Answer every stop with `decide(request) -> decision` (approve by default) until the run ends."""
    asked: list[dict] = []
    end = time.time() + timeout
    while time.time() < end:
        run = runtime.records.run(run_id)
        if run["status"] in ("completed", "failed", "cancelled"):
            return run, asked
        for item in runtime.records.pending_interrupts(run_id):
            request = item["payload"]
            asked.append(request)
            decision = (decide or (lambda r: {"action": "approve"}))(request)
            try:
                runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], **decision}, "in_app")
            except Problem as exc:
                if exc.status != 409:
                    raise
        time.sleep(0.05)
    raise AssertionError(f"run did not end, status {runtime.records.run(run_id)['status']}")


def final_state(runtime, run_id):
    run = runtime.records.run(run_id)
    return runtime._graph(run["domain"], run["graph"]).get_state(runtime._config(run_id)).values


def count(runtime, run_id, node):
    return sum(1 for e in runtime.records.timing_events(run_id)[1] if e["kind"] == "node_start" and e["node_id"] == node)


def start(runtime, policy, **extra):
    return runtime.start("vfx", {"prompt": PROMPT, "mode": "local", **extra}, policy=policy)["run_id"]


def test_baked_shelf_requires_current_project_and_completed_asset(store, runtime):
    from contextlib import closing

    from core_daemon.workflow.vfx_steps.library import baked_library

    records = runtime.records
    assert baked_library(store, records, "first") == []

    def receipt(key, project="first", **overrides):
        data = dict(assetId=key, passed=True, technical=30)
        data.update(overrides)
        records.create_run(
            run_id="proof-" + key, domain="vfx", project_id=project,
            status="completed", title="Brief", output={"digest": data},
        )
        with closing(store.connect()) as db:
            db.execute(
                "INSERT INTO assets(id,name,sha256,size,source,createdAt) VALUES(?,?,?,0,'vfx',0)",
                (key, key + ".glb", "sha-" + key),
            )

    receipt("a")
    receipt("b", "second", previewIndex="1")
    receipt("d", passed=False)
    for key in ["a", "b"]:
        for i in range(1, 4):
            path = store.root / "workflow_runs" / ("proof-" + key) / "preview" / "_" / str(i)
            path.mkdir(parents=True)
            (path / "stage.png").touch()
            if i < 3:
                frames = [Image.new("RGBA", (360, 360), (40 * n, 90, 200, 255)) for n in range(4)]
                frames[0].save(path / "sequence.webp", format="WEBP", save_all=True, append_images=frames[1:], duration=40)
    rows = baked_library(store, records, "first")
    assert not ({"visual","score"} & rows[0].keys())
    assert [(row["name"], row["preview"]) for row in rows] == [("a", "preview/_/2")]
    assert [row["preview"] for row in baked_library(store, records, "second")] == ["preview/_/1"]
    with closing(store.connect()) as db:
        db.execute("DELETE FROM assets WHERE id='a'")
    assert baked_library(store, records, "first") == []


# ---------------------------------------------------------------- structure


def test_definition_loads_through_the_registry_and_compiles():
    registry.unregister("vfx")
    sys.modules.pop("core_daemon.workflow.graphs.vfx")
    registry.load_builtin()
    defn = registry.get("vfx")
    graph = defn.graphs["main"]
    ids = [spec.id for spec in graph.nodes if not spec.hidden]
    assert ids == ["intake", "design", "budget", "blockout", "textures", "materials", "combine", "preview", "inspect",
                   "confirm", "freeze", "bake", "export"]
    assert defn.key_stops == {"blockout", "confirm"} and defn.key_stops <= defn.every_stops <= set(ids)
    gates.build(graph, defn).compile()
    for spec in graph.nodes:
        if spec.hidden:
            continue
        assert spec.label and spec.saves and spec.redo and spec.fn
        assert any("\u4e00" <= ch <= "\u9fff" for ch in spec.label + spec.saves + spec.redo)
        assert spec.stage in {s.id for s in defn.stages}
        for target in (*spec.routes, spec.next):
            assert target is None or target in ids or target == "__end__", (spec.id, target)
        if spec.route:
            assert spec.routes
    assert {spec.id for spec in graph.nodes if spec.by == "ai"} == {"design", "textures"}


def test_prepare_completes_and_refuses_input(store):
    ok = vfx.prepare(store, {"prompt": "  rune  ", "engines": ["unity", "unity"]})
    assert ok["prompt"] == "rune" and ok["kind"] == "auto" and ok["mode"] == "auto"
    assert ok["engines"] == ["unity"] and ok["name"] == "rune"
    for bad in (
        {}, {"prompt": "x", "kind": "nope"}, {"prompt": "x", "mode": "fast"}, {"prompt": "x", "engines": ["quake"]},
        {"prompt": "x", "textureLayers": ["layer9"]}, {"prompt": "x", "color": "blue"},
        {"prompt": "x", "graph": {"version": 1, "layers": []}}, {"prompt": "x", "graph": "no"},
        {"prompt": "x", "graph": existing_graph()},
    ):
        with pytest.raises(Problem) as err:
            vfx.prepare(store, bad)
        assert err.value.status == 422 and err.value.code == "WORKFLOW_BAD_INPUT", bad


def test_digest_does_not_trust_missing_measurements_or_stale_asset():
    for state in [{"name":"rune","passed":True,"baked":{"assetId":"a1"}},{"passed":False}]:
        digest=vfx.digest(state)
        assert digest["assetId"] is None and not digest["passed"] and digest["native"]==[]
        assert digest["unmetNode"]=="inspect"
    assert steps.route_confirm({"history":[{"node":"confirm","decision":"revise","redesign":True}]})=="design"
    assert steps.route_confirm({"history":[{"node":"confirm","decision":"revise","redesign":False}]})=="combine"
    assert steps.judge_design({})=={"action":"approve"}
    assert steps.judge_confirm({})["action"]=="retain"
    assert steps.route_confirm({"history":[{"node":"confirm","decision":"approve"}]})=="__end__"
    assert steps.route_bake({"engines":[]})=="__end__"
    assert steps.route_bake({"engines":["godot"]}) is None


def test_tuning_is_checked_before_it_is_applied():
    graph = existing_graph()
    tuned = steps._tune(graph, {"layers": {"form0": {"opacity": 0.25, "count": 3}}})
    assert tuned["layers"][0]["nodes"][0]["params"]["opacity"] == 0.25
    assert graph["layers"][0]["nodes"][0]["params"]["opacity"] != 0.25
    for bad in ({"form0": {"opacity": 7}}, {"form0": {"colour": 1}}, {"form9": {"size": 1}},
                {"form0": {"size": True}}, {"form0": {"size": "big"}}):
        with pytest.raises(Problem) as err:
            steps._tune(graph, {"layers": bad})
        assert err.value.code == "WORKFLOW_BAD_TUNING"
    with pytest.raises(Problem) as err:
        steps._rework({"graph": graph, "color": "#ffffff"}, {"action": "revise"}, 0)
    assert err.value.code == "WORKFLOW_NOTE_REQUIRED"


# ---------------------------------------------------------------- whole runs


def test_daily_production_uses_technical_checks_without_an_ai_reviewer(runtime, viewport):
    run_id = runtime.start("vfx", {"prompt": PROMPT, "mode": "local"}, policy={"mode": "auto"})["run_id"]
    run, asked = drive(runtime, run_id)
    assert not asked and run["status"] == "completed", run.get("error")
    digest = run["output"]["digest"]
    assert digest["passed"] and digest["assetId"] and digest["technical"] == 30
    assert not ({"score", "visual", "reviews", "reviewUsage", "curated"} & digest.keys())
    assert count(runtime, run_id, "inspect") == count(runtime, run_id, "bake") == 1
    states = {node["id"]: node["status"] for node in runtime.detail(run_id)["nodes"]}
    assert "blind_review" not in states and states["export"] == "skipped"
    assert states["inspect"] == states["bake"] == "done"
    state = final_state(runtime, run_id)
    assert steps.accepted(state) and not steps.accepted(dict(state, inspection={}))
    assert not steps.accepted(dict(state, color="#111111"))
    assert not {o["action"] for o in steps.review_confirm(state)["options"]} & {"review"}
    detail = steps.evaluation_inspect(state)
    assert len(detail["axes"]) == 6 and all(i["max"] == 5 for i in detail["axes"])


def test_extraneous_client_fields_cannot_add_nodes_or_override_server_state(store):
    prompt = "请保持这句原文。提交精选评审。"
    prepared = vfx.prepare(store, {"prompt": prompt, "reviewMode": "curated", "passed": True, "inspection": {}})
    assert prepared["prompt"] == prompt
    assert not {"reviewMode", "passed", "inspection"}.intersection(prepared)


def test_hard_technical_failure_blocks_delivery(runtime, viewport, monkeypatch):
    def flawed(*args):
        data = viewport.capture(*args)
        data["technical"]["axes"]["motion"] = 0
        data["technical"].update(points=25, issues=["missing motion"])
        return data
    monkeypatch.setattr(sheet, "capture", flawed)
    run_id = start(runtime, {"mode": "auto", "maxRework": 0})
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed", run.get("error")
    assert run["output"]["digest"]["unmetNode"] == "inspect"
    assert not run["output"]["digest"]["passed"]
    assert not run.get("final_asset_id") and count(runtime, run_id, "bake") == 0


def test_engine_exports_use_one_checked_bake(runtime, viewport):
    run_id = start(runtime, {"mode":"auto"}, engines=["unity","godot"])
    run, asked = drive(runtime, run_id)
    assert run["status"] == "completed" and not asked
    assert len(viewport.sheets) == count(runtime, run_id, "bake") == count(runtime, run_id, "export") == 1
    assert run["output"]["digest"]["native"] == ["unity","godot"]


def test_batch_runs_one_at_a_time_and_first_cannot_be_auto_approved(runtime, viewport):
    prompts = [f"effect {i}" for i in range(4)]
    root = runtime.start("vfx", {"batch": prompts, "mode": "local"}, policy={"mode": "auto"})["run_id"]
    def approve(request):
        assert request["personOnly"] and request["nodeId"] == "confirm"
        assert len(runtime.records.children(root)) == len(viewport.sheets) == 1
        assert "3" in request["summary"]
        assert runtime.detail(root)["status"] == "waiting_children"
        return {"action": "approve"}
    run, asked = drive(runtime, root, approve)
    assert run["status"] == "completed" and len(asked) == 1, run.get("error")
    result = run["output"]["digest"]
    assert result["passed"] and result["remaining"] == 0
    assert [row["name"] for row in result["batchResults"]] == prompts
    assert len(runtime.records.children(root)) == len(viewport.sheets) == 4


@pytest.mark.parametrize("stop_at", [1, 2])
def test_retaining_draft_at_any_batch_item_never_starts_the_next(runtime, viewport, monkeypatch, stop_at):
    def capture(*args):
        media = viewport.capture(*args)
        if len(viewport.sheets) == stop_at:
            media["technical"]["blocked"] = True
        return media
    monkeypatch.setattr(sheet, "capture", capture)
    root = runtime.start("vfx", {"batch": ["one", "two", "three"], "mode": "local"},
                         policy={"mode": "auto"})["run_id"]
    run, _ = drive(runtime, root, lambda req: {"action": "retain" if len(viewport.sheets) == stop_at else "approve"})
    assert run["status"] == "completed", run.get("error")
    assert not run["output"]["digest"]["passed"] and run["output"]["digest"]["remaining"] == 3-stop_at
    assert len(runtime.records.children(root)) == len(viewport.sheets) == stop_at


def motion_fixture():
    # A stored design with deterministic time gates. No planner, renderer or media generation.
    graph = existing_graph()
    graph["design"].update(event=12, loop=False)
    graph["layers"] = graph["layers"][:2]
    for layer, mode, start in zip(graph["layers"], ["fault","spall"], [12,15]):
        m = {"mode":mode, "start":start, "end":55, "heading":0, "width":.32, "height":.24, "x":.4,
             "z":0, "spread":10, "reach":1, "stagger":.14, "bend":.1}
        if mode == "fault":
            m["rig"] = "split"
        layer["medium"] = m
        node = layer["nodes"][0]
        node["keys"] = {"opacity": [{"frame":f,"value":v} for f,v in (
            (start-1,0), (start,node["params"]["opacity"]), (54,node["params"]["opacity"]), (55,0))]}
    return graph


def test_locked_impact_bounds_end_without_limiting_other_layers():
    from core_daemon.workflow.vfx_steps import tuning

    graph = motion_fixture()
    design = graph["design"]
    design["locks"] = ["event"]
    fixed, movable = (tuning.describe(layer, design) for layer in graph["layers"])
    assert "start" not in fixed["editableFields"]
    assert fixed["meta"]["ranges"]["end"] == [14, design["frames"]]
    assert movable["editableFields"]["start"] == 15
    assert movable["meta"]["ranges"]["end"][0] == 2
    with pytest.raises(Problem) as error:
        steps._tune(graph, {"layers": {"form0": {"end": 13}}})
    assert error.value.code == "WORKFLOW_BAD_TUNING"
    saved = steps._tune(graph, {"layers": {"form0": {"end": 14}, "form1": {"start": 0, "end": 2}}})
    assert [layer["medium"]["end"] for layer in saved["layers"]] == [14, 2]


def test_layer_controls_follow_generated_gates_and_protect_hand_drawn_curves():
    from core_daemon.workflow.vfx_steps import tuning

    graph = motion_fixture()
    hero, chips = graph["layers"]
    hero["medium"]["front"] = {"travel":.45, "heat":.18, "uplift":.7}
    panel = tuning.describe(hero, graph["design"])
    fields = panel["editableFields"]
    assert {"opacity", "heading", "reach", "height", "width", "start", "end", "travel", "heat", "uplift"} <= fields.keys()
    assert not {"speed", "spin", "count"} & fields.keys()
    assert panel["meta"]["ranges"]["heat"] == [.09, .48]
    changes = {"opacity":.56, "end":52, "width":.41, "travel":.32, "heading":25, "heat":.23}
    updated = steps._tune(graph, {"layers": {"form0": changes}})
    layer = updated["layers"][0]
    assert layer["medium"]["front"] == {"travel":.32, "heat":.23, "uplift":.7}
    assert layer["medium"]["width"] == .41 and layer["medium"]["heading"] == 25
    assert [(k["frame"],k["value"]) for k in layer["nodes"][0]["keys"]["opacity"]] == [
        (11,0), (12,.56), (51,.56), (52,0)]
    assert updated["layers"][1] == chips and hero["medium"]["end"] == 55
    for bad in ({"start":54}, {"end":21.5}, {"speed":.8}, {"travel":.95},
                {"heat":float("nan")}, {"width":False}, {"uplift":-1}, {}):
        with pytest.raises(Problem, match="."):
            steps._tune(graph, {"layers":{"form0":bad}})
    chips["nodes"][0]["keys"]["opacity"][1]["value"] = .293
    assert not {"opacity","start","end"} & tuning.controls(chips, graph["design"]).keys()
    with pytest.raises(Problem):
        steps._tune(graph, {"layers":{"form1":{"opacity":.4}}})
    chips["locked"] = True
    assert not tuning.controls(chips, graph["design"])
    with pytest.raises(Problem):
        steps._tune(graph, {"layers":{"form1":{"height":.5}}})


def test_review_reuses_motion_views_from_both_checkpoints():
    state = {"graph": motion_fixture(), "color": "#fa3402", "preview": {
        "motionPath": "one.webp", "sheetPath": "one.png", "heroPath": "stage.png", "anglesPath": "angles.png"}}
    patch = steps._rework(state, {"formValues":{"layers":{"form0":{"height":.44}}}}, 0)
    assert patch["previousMotionPath"] == "one.webp"
    panel = steps.review_confirm({**state, **patch, "preview": {**state["preview"], "motionPath": "two.webp"}})
    assert [(item["id"],item["imagePath"]) for item in panel["items"] if "imagePath" in item] == [
        ("motion","two.webp"), ("before","one.webp"), ("stage","stage.png"),
        ("angles","angles.png"), ("contact-sheet","one.png")]


def test_blockout_retime_preserves_origin_and_round_trip():
    from core_daemon.workflow.vfx_steps import blocking
    original = motion_fixture()
    changed = blocking.apply({"graph":original}, {"action":"approve",
                             "formValues":{"event":27, "radius":4, "heading":90}})
    graph = changed["graph"]
    assert original == motion_fixture()
    assert graph["design"]["event"] == 27 and graph["design"]["radius"] == 4
    assert graph["layers"][0]["nodes"][0]["keys"]["opacity"][1]["frame"] == 27
    for layer in graph["layers"]:
        m = layer["medium"]
        assert m["heading"] == 90 and m["x"] == 0 and m["z"] == .4
        assert 27 <= m["start"] < m["end"] <= 60
    again = blocking.apply(changed, {"formValues":{"event":12, "radius":2, "heading":0}})
    assert again["graph"] == original
    approved = blocking.apply(changed, {"action":"approve"})
    assert set(approved["graph"]["design"]["locks"]) == {"event","radius"}
    assert {25,26,27,28,29} <= set(blocking._sample_indices(150,27))
    for bad in ({"event":1.1},{"event":0},{"event":60},{"heading":361},{"unknown":1},{"radius":True},
                {"event":float("nan")},{"radius":float("inf")}):
        with pytest.raises(Problem):
            blocking.retime(original, bad)
    original["layers"][0]["locked"] = True
    assert not blocking.editable(original)
    with pytest.raises(Problem):
        blocking.retime(original, {"heading":10})


def test_reopen_before_and_after_art_preserves_gate_and_never_resubmits(store, viewport, monkeypatch):
    import base64
    import hashlib
    from core_daemon import media
    from core_daemon.workflow.vfx_steps import atlas, blocking

    called = []
    def plan(*args):
        called.append("plan")
        return dict(graph=motion_fixture(), planner="codex",name="layout",kind="fissure",color="#f47542")

    def capture(folder, graph, *_a, **_kw):
        called.append("blockout")
        for name in ("layout","layoutTop"):
            (folder / (name+".webp")).write_text(name, encoding="ascii")
        return {**{name:str(folder/(name+".webp")) for name in ("layout","layoutTop")}, "frames":[0,12,59]}

    def texture(ctx,state):
        called.append("art")
        assert state["graph"]["design"]["event"] == 20
        path = Path(__file__).resolve().parents[2]/"build"/"icon.png"
        raw = path.read_bytes()
        handle = hashlib.sha256(raw).hexdigest()
        return ({"layout":"material-grid-v1", "id":handle, "url":"data:image/png;base64," +
                 base64.b64encode(raw).decode("ascii")},
                {"textureId":handle[:16],"source":"mock","label":"fixture","path":str(path)})

    def waiting(rt):
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            run = rt.records.run(run_id)
            assert run["status"] not in ("failed","cancelled","completed"), run.get("error")
            pending = rt.records.pending_interrupts(run_id)
            if run["status"] == "waiting_human" and pending:
                return pending[0]["payload"]
            time.sleep(.04)
        raise AssertionError(rt.records.run(run_id)["status"])

    monkeypatch.setattr(media,"image_route",lambda *a,**kw:"google_flow")
    monkeypatch.setattr(steps,"_plan",plan)
    monkeypatch.setattr(blocking,"_save",capture)
    monkeypatch.setattr(atlas,"prepare",texture)
    monkeypatch.setattr(atlas,"fit_roots",lambda *args:None)
    registry.register(vfx.DEFINITION)
    rt = WorkflowRuntime.for_store(store)
    try:
        run_id = rt.start("vfx", {"prompt":PROMPT},policy={"mode":"key", "maxRework":0})["run_id"]
        first = waiting(rt)
        assert first["nodeId"] == "blockout" and called == ["plan","blockout"]
        assert first["data"]["referenceUrl"].endswith("layout.webp")
        assert first["data"]["alternateUrl"].endswith("layoutTop.webp")
        assert not Path(first["data"]["alternateUrl"]).is_absolute()
        rt.close()
        rt = WorkflowRuntime.for_store(store)
        rt.recover(run_id)
        assert waiting(rt)["interruptId"] == first["interruptId"]
        rt.resume(run_id, {"action":"approve", "formValues":{"event":20,"heading":45}}, "in_app")
        second = waiting(rt)
        assert second["nodeId"] == "blockout" and second["interruptId"] != first["interruptId"]
        assert called == ["plan","blockout","blockout"]
        rt.resume(run_id, {"action":"approve"}, "in_app")
        final = waiting(rt)
        assert final["nodeId"] == "confirm" and called.count("art") == 1
        rt.close()
        rt = WorkflowRuntime.for_store(store)
        rt.recover(run_id)
        assert waiting(rt)["interruptId"] == final["interruptId"]
        rt.resume(run_id, {"action":"revise", "formValues":{"layers":{"form1":{"speed":.7, "opacity":.4}}}}, "in_app")
        adjusted = waiting(rt)
        assert adjusted["nodeId"] == "confirm"
        fields = next(item["editableFields"] for item in adjusted["items"] if item["id"] == "form1")
        assert fields["opacity"] == .4 and fields["speed"] == .7
        rt.resume(run_id, {"action":"revise", "formValues":{"layers":{"form0":{"height":.31}}}}, "in_app")
        assert waiting(rt)["nodeId"] == "confirm"
        rt.resume(run_id, {"action":"approve"}, "in_app")
        run, _ = drive(rt, run_id)
        assert run["status"] == "completed" and run["output"]["digest"]["passed"]
        assert called == ["plan","blockout","blockout","art"]
        assert count(rt,run_id,"combine") == count(rt,run_id,"preview") == 3
        state = final_state(rt,run_id)
        assert state["composition"]["modifiedLayers"] == ["form0"]
        assert state["composition"]["layers"][1]["params"]["opacity"] == .4
        assert state["composition"]["event"] == 20 and state["graph"]["layers"][0]["medium"]["heading"] == 45
    finally:
        rt.close()


def test_whole_batch_validated_before_first_item(store):
    for items in (["one"], ["one", ""], ["Ｏne", "o ne"], ["x", "y", " x "], ["x"] * 101):
        with pytest.raises(Problem):
            vfx.prepare(store, {"batch": items, "mode": "local"})


def test_every_mode_stops_at_visible_gates_without_dummy_texture_stop(runtime,viewport):
    run_id=start(runtime, {"mode":"every"})
    run,asked=drive(runtime,run_id)
    assert run["status"]=="completed",run.get("error")
    assert [r["nodeId"] for r in asked]==["design","confirm"]
    assert steps.review_textures({"textures":{"atlas":{"label":"test","path":"image.png"}}})["kind"]=="gallery_review"


def test_a_note_redesigns_and_parameter_changes_only_repreview(runtime, viewport):
    run_id = start(runtime, {"mode": "key", "maxRework": 3})
    seen = []

    def decide(request):
        seen.append(request)
        if len(seen) == 1:
            return {"action": "revise", "note": "不要花瓣"}
        if len(seen) == 2:
            return {"action": "revise", "formValues": {"layers": {"form0": {"opacity": 0.25}}, "color": "#ff8800"}}
        return {"action": "approve"}

    run, _ = drive(runtime, run_id, decide)
    assert run["status"] == "completed", run.get("error")
    assert len(seen) == len(viewport.sheets) == 3
    assert "approve" in {o["action"] for o in seen[2]["options"]}
    assert count(runtime, run_id, "design") == 2          # the note re-planned the design
    assert count(runtime, run_id, "preview") == 3         # the tuning only re-rendered the preview
    assert count(runtime, run_id, "bake") == 1
    assert count(runtime, run_id, "export") == 0
    state = final_state(runtime, run_id)
    assert state["graph"]["layers"][0]["nodes"][0]["params"]["opacity"] == 0.25
    assert state["color"] == "#ff8800" and state["reviewRound"] == 2 and state["passed"] is True
    assert seen[2]["data"]["reviewRound"] == 2
    assert next(i for i in seen[2]["items"] if i["id"] == "form0")["editableFields"]["opacity"] == 0.25


def test_revising_is_capped_and_delivery_is_blocked_with_doubts(runtime, viewport):
    run_id = start(runtime, {"mode": "key", "maxRework": 1})
    run, asked = drive(runtime, run_id, lambda r: {"action": "revise", "note": "更亮一点"})
    assert run["status"] == "completed", run.get("error")
    assert [r["nodeId"] for r in asked] == ["confirm", "confirm"]
    assert count(runtime, run_id, "design") == 2 and count(runtime, run_id, "bake") == 0
    digest = run["output"]["digest"]
    assert digest["passed"] is False and digest["assetId"] is None and digest["draft"]
    doubts = runtime.records.doubts(run_id)
    assert doubts and all(d["nodeId"] == "confirm" for d in doubts)


def test_unattended_blocked_inspection_remains_interrupted_when_policy_is_reapplied(runtime, viewport):
    viewport.blocked = True
    run_id = start(runtime, {"mode": "auto", "maxRework": 3})
    def retain(request):
        assert request["personOnly"] and request["nodeId"] == "confirm"
        runtime.set_policy(run_id, {"mode": "auto"})
        assert runtime.records.pending_interrupts(run_id)
        return {"action": "retain"}
    run, asked = drive(runtime, run_id, retain)
    assert run["status"] == "completed" and len(asked) == 1
    assert len(viewport.sheets) == count(runtime, run_id, "design") == 1
    assert run["output"]["digest"]["draft"] and not run["output"]["digest"]["passed"]
    assert runtime.records.doubts(run_id) and count(runtime, run_id, "bake") == 0
    assert final_state(runtime, run_id)["history"][-1]["decision"] == "retain"


def test_local_opacity_edit_reuses_art_and_rechecks_updated_version(runtime, viewport):
    viewport.blocked = True
    run_id = start(runtime, {"mode": "auto", "maxRework": 3})
    def decide(request):
        assert request["personOnly"]
        if request["data"]["reviewRound"] == 0:
            viewport.blocked = False
            return {"action": "revise", "formValues": {"layers": {"form0": {"opacity": .35}}}}
        assert not any(o["action"] == "review" for o in request["options"])
        return {"action": "approve"}
    run, asked = drive(runtime, run_id, decide)
    assert run["status"] == "completed", run.get("error")
    assert len(viewport.sheets) == 2 and final_state(runtime, run_id)["reviewRound"] == 1
    assert count(runtime, run_id, "design") == count(runtime, run_id, "textures") == 1
    assert len(asked) == 2 and run["output"]["digest"]["passed"]


def test_a_supplied_design_is_used_as_it_is(runtime, viewport):
    graph = existing_graph()
    # Missing colour is rejected rather than defaulting to #ffffff.
    bad_id = start(runtime, {"mode": "auto"}, graph=graph, kind="rune", textureLayers=[])
    bad_run, _ = drive(runtime, bad_id)
    assert bad_run["status"] == "failed"

    run_id = start(runtime, {"mode": "auto"}, graph=graph, kind="rune", color="#38bdf8", textureLayers=[])
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed", run.get("error")
    state = final_state(runtime, run_id)
    assert state["graph"] == graph and state["plan"]["planner"] == "given" and not state.get("textures")
    assert all("texture" not in layer for layer in state["graph"]["layers"])
