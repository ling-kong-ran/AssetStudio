"""End-to-end tests for the `sfx` workflow graph through the real `WorkflowRuntime` and real SFX DSP modules."""

from __future__ import annotations

import importlib
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest

from core_daemon import planner, sfx_engine, sfx_judge, sfx_master
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, registry
from core_daemon.workflow.graphs import sfx as sfx_graph
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.sfx_steps import steps
from tests.backend.workflow_fixture import RecordingBus, finish, wait_for

DEFN = sfx_graph.DEFINITION


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "store")


@pytest.fixture
def runtime(store: Store, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(sfx_engine.SOURCES_ENV, "recipe")
    monkeypatch.delenv("ASSET_STUDIO_SFX_JUDGE", raising=False)
    registry.register(DEFN)
    rt = WorkflowRuntime(store, bus=RecordingBus())
    try:
        yield rt
    finally:
        rt.close()


def _node_done_count(rt: WorkflowRuntime, run_id: str, node_id: str) -> int:
    return sum(
        1
        for ev in rt.events(run_id, limit=500)
        if ev["kind"] == "node_done" and ev.get("nodeId") == node_id
    )


def _wait_next_interrupt(rt: WorkflowRuntime, run_id: str, seen: set[str], timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pending = [
            item
            for item in rt.records.pending_interrupts(run_id)
            if item["interrupt_id"] not in seen
        ]
        if pending:
            return pending[0]
        run = rt.records.run(run_id)
        if run["status"] in ("completed", "failed", "cancelled"):
            raise AssertionError(f"run ended early with status={run['status']} error={run.get('error')}")
        time.sleep(0.05)
    raise AssertionError("timed out waiting for workflow interrupt")


# ---------------------------------------------------------------------------
# Registration, topology, prepare & digest
# ---------------------------------------------------------------------------


def test_definition_loads_through_registry_and_compiles():
    registry.unregister("sfx.standard")
    sys.modules.pop("core_daemon.workflow.graphs.sfx", None)
    try:
        registry.load_builtin()
        loaded = registry.get("sfx.standard")
        assert loaded.domain == "sfx"
        assert loaded.key_stops == frozenset({"audition"})
        assert loaded.every_stops == frozenset({"design", "audition", "master"})

        for name, graph in loaded.graphs.items():
            ids = {spec.id for spec in graph.nodes}
            assert graph.entry in ids
            gates.build(graph, loaded).compile()
            for spec in graph.nodes:
                for target in (*spec.routes, spec.next):
                    assert target is None or target == "__end__" or target in ids, (name, spec.id, target)
                if spec.route:
                    assert spec.routes, f"{spec.id} routes without declaring targets"

        visible = [spec for spec in loaded.graphs["main"].nodes if not spec.hidden]
        assert [spec.id for spec in visible] == ["design", "synthesize", "audition", "master", "export"]
        stage_ids = {stage.id for stage in loaded.stages}
        jargon = ("checkpoint", "state", "LangGraph", "interrupt")
        for spec in visible:
            assert spec.label and spec.saves and spec.redo, spec.id
            assert any("\u4e00" <= ch <= "\u9fff" for ch in spec.label + spec.saves + spec.redo), spec.id
            assert spec.stage in stage_ids
            assert spec.fn is not None
            assert not any(word in spec.saves + spec.redo for word in jargon), spec.id
        audition_spec = loaded.node("audition")
        assert audition_spec is not None and audition_spec.routes == ("synthesize",)
    finally:
        # Ensure module reference and registry stay consistent for subsequent tests.
        importlib.import_module("core_daemon.workflow.graphs.sfx")
        registry.register(DEFN)


def test_prepare_validates_and_normalizes_inputs(store: Store, monkeypatch: pytest.MonkeyPatch):
    by_class = DEFN.prepare(store, {"soundClass": "impact", "material": "metal", "weight": "heavy", "seed": 42})
    assert by_class["soundClass"] == "impact"
    assert by_class["material"] == "metal"
    assert by_class["weight"] == "heavy"
    assert by_class["variations"] == 3
    assert by_class["format"] == "wav"
    assert by_class["category"] == "sfx"
    assert by_class["seed"] == 42

    # Free text without soundClass calls planner.plan_sound; unavailable planner raises PlannerUnavailableError.
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    with pytest.raises(planner.PlannerUnavailableError):
        DEFN.prepare(store, {"prompt": "heavy stone steps"})

    monkeypatch.setattr(
        planner,
        "plan_sound",
        lambda prompt, **kw: {"soundClass": "footstep", "material": "stone", "weight": "heavy"},
    )
    by_text = DEFN.prepare(store, {"prompt": "anything at all", "format": "ogg", "variations": 2})
    assert by_text["soundClass"] == "footstep"
    assert by_text["material"] == "stone"
    assert by_text["weight"] == "heavy"
    assert by_text["format"] == "ogg"
    assert by_text["variations"] == 2

    loop_in = DEFN.prepare(store, {"soundClass": "ambience", "material": "wind", "weight": "medium", "durationSec": 4.0})
    assert loop_in["category"] == "ambient"
    assert loop_in["durationSec"] == 4.0

    for bad in (
        {},
        {"prompt": "   "},
        {"soundClass": "nonexistent_preset", "material": "stone", "weight": "medium"},
        {"soundClass": "impact", "weight": "medium"},
        {"soundClass": "impact", "material": "metal"},
        {"soundClass": "impact", "material": "lava", "weight": "medium"},
        {"soundClass": "impact", "material": "metal", "weight": "giant"},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "variations": 0},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "variations": 5},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "variations": True},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "durationSec": 0.05},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "durationSec": 99.0},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "durationSec": True},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "seed": True},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "category": "music"},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "format": "mp3"},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "params": "bright"},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "layers": ["body"]},
        {"soundClass": "impact", "material": "metal", "weight": "medium", "source": "magic"},
    ):
        with pytest.raises(Problem) as err:
            DEFN.prepare(store, bad)
        assert err.value.status == 422 and err.value.code == "WORKFLOW_BAD_INPUT", bad

    # Design form exposes material and weight as select fields fed from the class's enum.
    req = steps.review_design({"soundClass": "impact", "material": "metal", "weight": "heavy"})
    fields = {f["id"]: f for f in req["data"]["fields"]}
    assert fields["material"]["type"] == "select"
    assert [o["id"] for o in fields["material"]["options"]] == ["flesh", "metal", "wood", "stone", "soft"]
    assert fields["weight"]["type"] == "select"
    assert [o["id"] for o in fields["weight"]["options"]] == ["light", "medium", "heavy"]


def test_digest_reports_passed_and_unmet_reasons():
    ok = DEFN.digest({
        "name": "重剑挥砍",
        "soundClass": "swing",
        "passed": True,
        "mastered": {"audioId": "aud1234567890abc"},
        "exported": {"assetId": "aud1234567890abc", "format": "wav", "zipPath": "a.zip", "filePath": "a.wav"},
    })
    assert ok["assetId"] == "aud1234567890abc"
    assert ok["passed"] is True
    assert "重剑挥砍" in ok["summary"] and "WAV" in ok["summary"]
    assert "reasons" not in ok

    failed = DEFN.digest({
        "name": "测试音效",
        "soundClass": "impact",
        "passed": False,
        "pickedVariant": {"scores": {"gatePass": False, "failures": ["truePeak"], "usable": 3}},
        "mastered": {"audioId": "m1", "gate": {"pass": False}},
        "history": [{"node": "audition", "decision": "cap_reached"}],
    })
    assert failed["passed"] is False
    assert failed["summary"].endswith("（未达标）")
    assert len(failed["reasons"]) >= 3


# ---------------------------------------------------------------------------
# Pure judges (no context bound)
# ---------------------------------------------------------------------------


def test_pure_judges_run_without_workflow_context():
    with pytest.raises(RuntimeError):
        gates.context()

    assert steps.judge_design({}) == {"action": "approve"}
    assert steps.judge_synthesize({}) == {"action": "approve"}
    assert steps.judge_master({}) == {"action": "approve"}
    assert steps.judge_export({}) == {"action": "approve"}

    # No variants -> revise.
    assert steps.judge_audition({"variants": []})["action"] == "revise"

    # Technical gate passing, no listening judge -> approve & pick gate-passing variant.
    d_gate = steps.judge_audition({
        "variants": [
            {"id": "v1", "scores": {"gatePass": False, "failureCount": 2, "failures": ["tail", "loudness"], "meetsBar": False}},
            {"id": "v2", "scores": {"gatePass": True, "failureCount": 0, "failures": [], "meetsBar": True}},
            {"id": "v3", "scores": {"gatePass": False, "failureCount": 1, "failures": ["tail"], "meetsBar": False}},
        ]
    })
    assert d_gate == {"action": "approve", "itemDecisions": {"v2": {"pick": True, "accept": True}}}

    # Listening judge scores present -> pick highest usable among gate-passing variants.
    d_judge = steps.judge_audition({
        "variants": [
            {
                "id": "v1",
                "scores": {
                    "gatePass": False, "failureCount": 1, "failures": ["clipped"], "usable": 10.0, "meetsBar": False,
                    "judge": {"realism": 10, "fit": 10, "production": 10, "usable": 10, "defects": [], "heard": "clip"},
                },
            },
            {
                "id": "v2",
                "scores": {
                    "gatePass": True, "failureCount": 0, "failures": [], "usable": 6.0, "meetsBar": True,
                    "judge": {"realism": 6, "fit": 6, "production": 6, "usable": 6, "defects": [], "heard": "ok"},
                },
            },
            {
                "id": "v3",
                "scores": {
                    "gatePass": True, "failureCount": 0, "failures": [], "usable": 9.0, "meetsBar": True,
                    "judge": {"realism": 9, "fit": 8, "production": 9, "usable": 9, "defects": [], "heard": "great"},
                },
            },
        ]
    })
    assert d_judge == {"action": "approve", "itemDecisions": {"v3": {"pick": True, "accept": True}}}

    # All variants pass technical gate but listening usable is below sfx_judge's passable bar (5) -> revise.
    below = steps.JUDGE_PASS_USABLE - 1
    d_low = steps.judge_audition({
        "variants": [
            {
                "id": "v1",
                "scores": {
                    "gatePass": True, "failureCount": 0, "failures": [], "usable": float(below), "meetsBar": False,
                    "judge": {"realism": below, "fit": below, "production": below, "usable": below, "defects": ["synthetic"], "heard": "buzz"},
                },
            },
            {
                "id": "v2",
                "scores": {
                    "gatePass": True, "failureCount": 0, "failures": [], "usable": 2.0, "meetsBar": False,
                    "judge": {"realism": 2, "fit": 2, "production": 2, "usable": 2, "defects": ["flat"], "heard": "beep"},
                },
            },
        ]
    })
    assert d_low["action"] == "revise" and "usable" in d_low.get("note", "")

    # All variants fail technical gate -> revise.
    d_fail = steps.judge_audition({
        "variants": [
            {"id": "v1", "scores": {"gatePass": False, "failureCount": 1, "failures": ["truePeak"], "meetsBar": False}},
        ]
    })
    assert d_fail["action"] == "revise" and "truePeak" in d_fail.get("note", "")


# ---------------------------------------------------------------------------
# Full runs via WorkflowRuntime
# ---------------------------------------------------------------------------


def test_auto_mode_runs_to_completed_with_real_wav_and_ogg_outputs(
    runtime: WorkflowRuntime,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        planner,
        "plan_sound",
        lambda prompt, **kw: {"soundClass": "swing", "material": "blade", "weight": "heavy"},
    )
    run = runtime.start(
        "sfx.standard",
        {"prompt": "重剑破风挥砍", "name": "Greatsword Cleave", "seed": 11},
        policy={"mode": "auto"},
    )
    done = finish(runtime, run["run_id"])
    assert done["status"] == "completed", done.get("error")
    assert runtime.records.pending_interrupts(run["run_id"]) == []
    assert runtime.records.doubts(run["run_id"]) == []
    assert _node_done_count(runtime, run["run_id"], "synthesize") == 1

    digest = done["output"]["digest"]
    assert digest["passed"] is True
    assert digest["assetId"] and done["final_asset_id"] == digest["assetId"]
    assert digest["soundClass"] == "swing"

    audio_rec = sfx_engine.get_audio(store, digest["assetId"])
    assert audio_rec["engine"] == "mastered" and audio_rec["sampleRate"] == 48000

    wav_path = Path(digest["filePath"])
    zip_path = Path(digest["zipPath"])
    assert wav_path.is_file() and zip_path.is_file()
    samples, sr = sfx_master.read_wav(wav_path)
    assert sr == 48000 and len(samples) > 1000
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert any(name.endswith(".wav") for name in names)
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["target"] == "sfx"

    # Also verify OGG export through the full auto pipeline.
    ogg_run = runtime.start(
        "sfx.standard",
        {"soundClass": "pickup", "material": "coin", "weight": "medium", "variations": 2, "format": "ogg", "seed": 5},
        policy={"mode": "auto"},
    )
    ogg_done = finish(runtime, ogg_run["run_id"])
    assert ogg_done["status"] == "completed", ogg_done.get("error")
    ogg_digest = ogg_done["output"]["digest"]
    assert ogg_digest["passed"] is True and ogg_digest["format"] == "ogg"
    ogg_file = Path(ogg_digest["filePath"])
    assert ogg_file.is_file() and ogg_file.read_bytes()[:4] == b"OggS"
    decoded, ogg_sr = sfx_master.read_ogg(ogg_file)
    assert ogg_sr == 48000 and len(decoded) > 500
    with zipfile.ZipFile(ogg_digest["zipPath"]) as zf:
        assert any(name.endswith(".ogg") for name in zf.namelist())


def test_key_mode_stops_only_at_audition_and_honors_picked_variant(runtime: WorkflowRuntime):
    run = runtime.start(
        "sfx.standard",
        {"soundClass": "impact", "material": "flesh", "weight": "heavy", "variations": 3, "seed": 17},
        policy={"mode": "key"},
    )
    run_id = run["run_id"]
    intr = _wait_next_interrupt(runtime, run_id, set())
    assert intr["node_id"] == "audition"

    req = intr["payload"]
    assert req["kind"] == "audio_review"
    items = req["items"]
    assert len(items) == 3
    for item in items:
        meta = item["meta"]
        assert Path(meta["audioPath"]).is_file()
        assert str(meta["audioUrl"]).startswith("/production/sfx/file/")
        assert "gatePass" in meta["scores"] and "measures" in meta["scores"] and "meetsBar" in meta["scores"]

    # Explicitly pick the 2nd variant via `itemDecisions[id].pick = True`.
    chosen_id = items[1]["id"]
    runtime.resume(
        run_id,
        {
            "interruptId": intr["interrupt_id"],
            "action": "approve",
            "itemDecisions": {chosen_id: {"pick": True}},
        },
        "in_app",
    )

    done = finish(runtime, run_id)
    assert done["status"] == "completed", done.get("error")
    assert runtime.records.pending_interrupts(run_id) == []
    assert [ev["nodeId"] for ev in runtime.events(run_id) if ev["kind"] == "interrupt"] == ["audition"]
    digest = done["output"]["digest"]
    assert digest["passed"] is True
    assert digest["mastered"]["sourceAudioId"] == chosen_id
    assert Path(digest["zipPath"]).is_file() and Path(digest["filePath"]).is_file()


def test_key_mode_revise_reruns_synthesize_and_caps_at_max_rework(runtime: WorkflowRuntime):
    run = runtime.start(
        "sfx.standard",
        {"soundClass": "footstep", "material": "stone", "weight": "medium", "variations": 3, "seed": 23},
        policy={"mode": "key", "maxRework": 2},
    )
    run_id = run["run_id"]
    seen: set[str] = set()
    variant_sets: list[tuple[str, ...]] = []

    for attempt in range(3):
        intr = _wait_next_interrupt(runtime, run_id, seen)
        seen.add(intr["interrupt_id"])
        assert intr["node_id"] == "audition"
        assert intr["payload"]["kind"] == "audio_review"
        variant_sets.append(tuple(it["id"] for it in intr["payload"]["items"]))
        runtime.resume(
            run_id,
            {
                "interruptId": intr["interrupt_id"],
                "action": "revise",
                "note": f"第 {attempt + 1} 次修改：再清脆一点",
            },
            "in_app",
        )

    done = finish(runtime, run_id)
    assert done["status"] == "completed", done.get("error")
    # Initial synthesis + 2 reworks = 3 total synthesis runs; 3rd revise hit maxRework=2 cap.
    assert len(seen) == 3
    assert _node_done_count(runtime, run_id, "synthesize") == 3
    assert len(set(variant_sets)) == 3

    digest = done["output"]["digest"]
    assert digest["passed"] is False
    assert digest["reasons"]
    assert Path(digest["zipPath"]).is_file() and Path(digest["filePath"]).is_file()

    doubts = runtime.records.doubts(run_id)
    assert len(doubts) >= 1
    assert any(d["nodeId"] == "audition" and d["tried"] == 2 for d in doubts)


def test_auto_mode_with_listening_judge_picks_best_and_reworks_when_below_bar(
    runtime: WorkflowRuntime,
    monkeypatch: pytest.MonkeyPatch,
):
    # Case 1: stub listening judge rates the 3 variations 6, 9, 5 -> picks variation #2 without rework.
    # It hears them side by side, in one call.
    scores_by_call = iter([[
        {"realism": 6, "fit": 6, "production": 6, "usable": 6, "defects": [], "heard": "v1"},
        {"realism": 9, "fit": 9, "production": 9, "usable": 9, "defects": [], "heard": "v2"},
        {"realism": 5, "fit": 5, "production": 5, "usable": 5, "defects": [], "heard": "v3"},
    ]])
    monkeypatch.setattr(sfx_judge, "available", lambda _store=None: (lambda cands, want: next(scores_by_call)))

    run_ok = runtime.start(
        "sfx.standard",
        {"soundClass": "impact", "material": "wood", "weight": "medium", "variations": 3, "seed": 31},
        policy={"mode": "auto", "maxRework": 2},
    )
    done_ok = finish(runtime, run_ok["run_id"])
    assert done_ok["status"] == "completed", done_ok.get("error")
    assert _node_done_count(runtime, run_ok["run_id"], "synthesize") == 1
    assert done_ok["output"]["digest"]["passed"] is True

    graph = runtime._graph({"workflow_id": "sfx.standard", "graph": "main"})
    state_ok = graph.get_state(runtime._config(run_ok["run_id"])).values
    assert state_ok["variants"][1]["scores"]["usable"] == 9.0
    assert state_ok["pickedId"] == state_ok["variants"][1]["id"]
    assert state_ok["mastered"]["sourceAudioId"] == state_ok["variants"][1]["id"]

    # Case 2: listening judge scores every variant below the passable bar (usable=3 < 5) -> reworks up to maxRework=1.
    low_score = {"realism": 3, "fit": 3, "production": 3, "usable": 3, "defects": ["thin"], "heard": "weak"}
    monkeypatch.setattr(
        sfx_judge,
        "available",
        lambda _store=None: (lambda cands, want: [dict(low_score) for _ in cands]),
    )
    run_low = runtime.start(
        "sfx.standard",
        {"soundClass": "impact", "material": "wood", "weight": "medium", "variations": 3, "seed": 41},
        policy={"mode": "auto", "maxRework": 1},
    )
    done_low = finish(runtime, run_low["run_id"])
    assert done_low["status"] == "completed", done_low.get("error")
    assert _node_done_count(runtime, run_low["run_id"], "synthesize") == 2
    assert done_low["output"]["digest"]["passed"] is False
    doubts_low = runtime.records.doubts(run_low["run_id"])
    assert any(d["nodeId"] == "audition" and d["tried"] == 1 for d in doubts_low)


def test_without_an_answer_of_the_judge_the_run_waits_with_its_sounds(runtime: WorkflowRuntime, monkeypatch: pytest.MonkeyPatch):
    good = {"realism": 8, "fit": 8, "production": 8, "usable": 8, "defects": [], "heard": "a knock"}
    answers = iter([TimeoutError("cut off"), None, [good], [good, None], [good, good]])
    heard: list[int] = []

    def listen(cands, _want):
        heard.append(len(cands))
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(sfx_judge, "available", lambda _store=None: listen)
    spec = {"soundClass": "impact", "material": "wood", "weight": "medium", "variations": 2, "seed": 31}
    run_id = runtime.start("sfx.standard", spec, policy={"mode": "auto"})["run_id"]
    values = lambda: runtime._graph({"workflow_id": "sfx.standard", "graph": "main"}).get_state(runtime._config(run_id)).values  # noqa: E731
    made = None
    for _ in range(4):
        stopped = finish(runtime, run_id, "failed")
        assert sfx_judge.MODE_ENV in str(stopped["error"])
        kept = [v["id"] for v in values()["variants"]]
        made = made or kept
        assert kept == made and len(kept) == 2
        runtime.recover(run_id)
    done = finish(runtime, run_id)
    assert done["status"] == "completed", done.get("error")
    assert heard == [2] * 5 and _node_done_count(runtime, run_id, "synthesize") == 1
    assert [v["scores"]["usable"] for v in values()["variants"]] == [8, 8]

    # Switched off, the same step goes on with the technical check alone.
    monkeypatch.setattr(sfx_judge, "available", lambda _store=None: lambda cands, want: None)
    run_id = runtime.start("sfx.standard", spec, policy={"mode": "auto"})["run_id"]
    finish(runtime, run_id, "failed")
    monkeypatch.setattr(sfx_judge, "available", lambda _store=None: None)
    runtime.recover(run_id)
    assert finish(runtime, run_id)["status"] == "completed"


def test_a_judge_that_cannot_listen_stops_the_run_before_a_sound_is_made(runtime: WorkflowRuntime, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sfx_judge.vfx_model, "active", lambda _store: {"protocol": "openai"})
    monkeypatch.setattr(sfx_engine, "synthesize", lambda *a, **k: pytest.fail("made"))
    spec = {"soundClass": "impact", "material": "wood", "weight": "medium"}
    run_id = runtime.start("sfx.standard", spec, policy={"mode": "every"})["run_id"]
    question = _wait_next_interrupt(runtime, run_id, set())
    monkeypatch.setenv(sfx_judge.MODE_ENV, "model")
    with pytest.raises(Problem, match="Gemini"):
        runtime.start("sfx.standard", spec, policy={"mode": "auto"})
    # Switched on while a run waits: the step after the question stops.
    runtime.resume(run_id, {"interruptId": question["interrupt_id"], "action": "approve"}, "in_app")
    assert "Gemini" in str(finish(runtime, run_id, "failed")["error"])


def test_a_named_source_that_cannot_make_the_sound_is_refused_at_the_start(runtime: WorkflowRuntime, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(planner, "plan_sound", lambda *a, **k: pytest.fail("planned"))
    steps_on_snow = {"soundClass": "footstep", "material": "snow", "weight": "medium", "source": "recipe"}
    for raw in ({"prompt": "a step", "source": "library"}, steps_on_snow):
        with pytest.raises(Problem) as err:
            runtime.start("sfx.standard", raw, policy={"mode": "auto"})
        assert err.value.status == 503 and err.value.code == "SFX_NO_SOURCE"


def test_a_sound_that_no_source_can_make_does_not_start_a_run_that_cannot_end(runtime: WorkflowRuntime, monkeypatch: pytest.MonkeyPatch):
    on_snow = {"soundClass": "footstep", "material": "snow", "weight": "medium"}
    with pytest.raises(Problem) as err:
        runtime.start("sfx.standard", {**on_snow, "variations": 1}, policy={"mode": "key"})
    assert err.value.code == "SFX_NO_SOURCE"
    # Planned by a model it can still be changed: approving the plan as it is does not close the question.
    monkeypatch.setattr(planner, "plan_sound", lambda *a, **k: on_snow)
    run_id = runtime.start("sfx.standard", {"prompt": "a step", "variations": 1, "seed": 3}, policy={"mode": "every"})["run_id"]
    question = _wait_next_interrupt(runtime, run_id, set())
    for values in ({}, {"formValues": {"variations": 1}}, {"formValues": {"variations": 2}}):
        with pytest.raises(Problem) as err:
            runtime.resume(run_id, {"interruptId": question["interrupt_id"], "action": "approve", **values}, "in_app")
        assert err.value.code == "SFX_NO_SOURCE"
        assert [item["interrupt_id"] for item in runtime.records.pending_interrupts(run_id)] == [question["interrupt_id"]]
    runtime.resume(run_id, {"interruptId": question["interrupt_id"], "action": "approve", "formValues": {"material": "stone"}}, "in_app")
    assert _wait_next_interrupt(runtime, run_id, {question["interrupt_id"]})["node_id"] == "audition"


def test_a_run_switched_to_auto_ends_with_the_reason_when_no_source_can_make_its_sound(runtime: WorkflowRuntime, monkeypatch: pytest.MonkeyPatch):
    """Nobody is asked any more, so the question must not stay open without a word."""
    monkeypatch.setattr(planner, "plan_sound", lambda *a, **k: {"soundClass": "footstep", "material": "snow", "weight": "medium"})
    run_id = runtime.start("sfx.standard", {"prompt": "a step", "variations": 1, "seed": 3}, policy={"mode": "every"})["run_id"]
    _wait_next_interrupt(runtime, run_id, set())
    runtime.set_policy(run_id, {"mode": "auto"})
    wait_for(lambda: runtime.records.run(run_id)["status"] == "failed")
    assert "脚步" in str(runtime.records.run(run_id)["error"])


def test_a_change_that_no_source_can_follow_is_refused_and_the_question_stays_open(runtime: WorkflowRuntime):
    run_id = runtime.start("sfx.standard", {"soundClass": "footstep", "material": "stone", "weight": "medium", "variations": 1, "seed": 3},
                           policy={"mode": "every", "maxRework": 1})["run_id"]
    seen: set[str] = set()

    def answer(node: str, action: str, material: str) -> None:
        """`snow` is a material that the recipes cannot make."""
        question = _wait_next_interrupt(runtime, run_id, seen)
        assert question["node_id"] == node
        for change, code in ({"material": "snow"}, "SFX_NO_SOURCE"), ({"variations": 99}, "WORKFLOW_BAD_INPUT"):
            with pytest.raises(Problem) as err:
                runtime.resume(run_id, {"interruptId": question["interrupt_id"], "action": action, "formValues": change}, "in_app")
            assert err.value.code == code
            assert [item["interrupt_id"] for item in runtime.records.pending_interrupts(run_id)] == [question["interrupt_id"]]
        runtime.resume(run_id, {"interruptId": question["interrupt_id"], "action": action, "formValues": {"material": material}}, "in_app")
        seen.add(question["interrupt_id"])

    answer("design", "approve", "grass")
    answer("audition", "revise", "metal")
    question = _wait_next_interrupt(runtime, run_id, seen)
    assert question["node_id"] == "audition" and question["payload"]["data"]["material"] == "metal"


def test_auto_mode_reworks_when_technical_gate_fails_and_caps(
    runtime: WorkflowRuntime,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        sfx_master,
        "loop_check",
        lambda y, sr: {"pass": False, "seamLevelDb": 8.5, "innerLevelP95Db": 1.0},
    )
    run = runtime.start(
        "sfx.standard",
        {"soundClass": "ambience", "material": "dungeon", "weight": "medium", "durationSec": 4.0, "variations": 2, "seed": 7},
        policy={"mode": "auto", "maxRework": 1},
    )
    done = finish(runtime, run["run_id"])
    assert done["status"] == "completed", done.get("error")
    assert _node_done_count(runtime, run["run_id"], "synthesize") == 2
    assert done["output"]["digest"]["passed"] is False
    doubts = runtime.records.doubts(run["run_id"])
    assert any(d["nodeId"] == "audition" and d["tried"] == 1 for d in doubts)


def test_every_mode_stops_at_design_audition_master_and_applies_design_edits(runtime: WorkflowRuntime):
    run = runtime.start(
        "sfx.standard",
        {"soundClass": "swing", "material": "blade", "weight": "medium", "variations": 3, "format": "wav", "seed": 9},
        policy={"mode": "every"},
    )
    run_id = run["run_id"]
    seen: set[str] = set()
    stopped_nodes: list[str] = []

    # 1. design stop: tweak variations to 2, brightness to 35, and export format to ogg.
    intr_design = _wait_next_interrupt(runtime, run_id, seen)
    seen.add(intr_design["interrupt_id"])
    stopped_nodes.append(intr_design["node_id"])
    assert intr_design["node_id"] == "design" and intr_design["payload"]["kind"] == "form_confirm"
    runtime.resume(
        run_id,
        {
            "interruptId": intr_design["interrupt_id"],
            "action": "approve",
            "formValues": {"variations": 2, "brightness": 35, "format": "ogg"},
        },
        "in_app",
    )

    # 2. audition stop: verify 2 variants were produced per the design edit.
    intr_aud = _wait_next_interrupt(runtime, run_id, seen)
    seen.add(intr_aud["interrupt_id"])
    stopped_nodes.append(intr_aud["node_id"])
    assert intr_aud["node_id"] == "audition" and intr_aud["payload"]["kind"] == "audio_review"
    assert len(intr_aud["payload"]["items"]) == 2
    runtime.resume(
        run_id,
        {"interruptId": intr_aud["interrupt_id"], "action": "approve"},
        "in_app",
    )

    # 3. master stop.
    intr_master = _wait_next_interrupt(runtime, run_id, seen)
    seen.add(intr_master["interrupt_id"])
    stopped_nodes.append(intr_master["node_id"])
    assert intr_master["node_id"] == "master" and intr_master["payload"]["kind"] == "audio_review"
    runtime.resume(
        run_id,
        {"interruptId": intr_master["interrupt_id"], "action": "approve"},
        "in_app",
    )

    done = finish(runtime, run_id)
    assert done["status"] == "completed", done.get("error")
    assert stopped_nodes == ["design", "audition", "master"]
    assert done["output"]["digest"]["passed"] is True
    assert done["output"]["digest"]["format"] == "ogg"
    assert Path(done["output"]["digest"]["filePath"]).read_bytes()[:4] == b"OggS"


def test_the_pass_bar_matches_the_listening_judges_scale():
    from core_daemon import sfx_judge
    from core_daemon.workflow.sfx_steps import steps

    assert f"{steps.JUDGE_PASS_USABLE} is a passable stock sound" in sfx_judge.PROMPT


def test_sfx_workflow_rejects_bad_params_and_unknown_review_action(runtime: WorkflowRuntime):
    from core_daemon.workflow.graphs import sfx as sfx_graph
    from core_daemon.workflow.sfx_steps import steps as sfx_steps

    with pytest.raises(Problem) as exc_params:
        sfx_graph.prepare(
            runtime.store,
            {"soundClass": "impact", "material": "wood", "weight": "medium", "params": {"weight": "heavy"}},
        )
    assert exc_params.value.code == "WORKFLOW_BAD_INPUT"

    class _FakeCtx:
        def policy(self):
            return {}

    tok = gates.set_context(_FakeCtx())  # type: ignore[arg-type]
    try:
        with pytest.raises(Problem) as exc_act:
            sfx_steps.apply_audition({"variants": [], "round": 1, "reworkCount": 0}, {"action": "skip"})
    finally:
        gates.reset_context(tok)
    assert exc_act.value.code == "WORKFLOW_BAD_INPUT"
