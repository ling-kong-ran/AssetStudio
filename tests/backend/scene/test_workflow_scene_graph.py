"""Tests for the Scene Director (`scene`) workflow graph against the real `WorkflowRuntime` and `Store`."""

from __future__ import annotations

import base64
import dataclasses
import importlib
import io
import json
import sys
import time
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from ai_stand_ins import png
from glb_fixture import sample_glb
from scene_fixtures import actor, bare_engine, scene as whole_scene
from vfx_designs import synthetic

from core_daemon import scene_director, scenes
from core_daemon.scene_design import schema
from core_daemon.sound_design import deal, library as sounds
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, registry
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.scene_steps import steps

registry.load_builtin()
DEFN = registry.get("scene.standard")


@pytest.fixture
def drawn():
    """For a test that looks at the real pictures of the scene."""


@pytest.fixture(autouse=True)
def _pictures(request, monkeypatch):
    """What becomes of the pictures does not depend on what they show, and without a graphics card drawing them takes a minute."""
    if "drawn" not in request.fixturenames:
        def plain(store, scene, track, files, frames, *, width=640, **_):
            data = io.BytesIO()
            Image.new("RGB", (width, round(width * track["height"] / track["width"]))).save(data, "PNG")
            return dict.fromkeys(frames, data.getvalue())

        monkeypatch.setattr(steps.look, "stills", plain)


@pytest.fixture
def library(tmp_path: Path):
    store = Store(tmp_path / "studio")
    glb_path = tmp_path / "prop.glb"
    glb_path.write_bytes(sample_glb())
    model = store.import_path(glb_path)

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(44100)
        handle.writeframes(b"\x00\x02\x00\xfe" * 11025)
    audio = sounds.add_file(store, data=wav_buf.getvalue(), name="Chime", category="sfx")
    return store, model, audio


def _sample_input(model: dict[str, Any], audio: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "星环祭坛",
        "target": "godot",
        "sampleFrames": [0, 20, 60],
        "frame": {"width": 1280, "height": 720},
        "actors": [{"id": "marker", "name": "石碑", "assetId": model["id"], "x": 1.0, "startFrame": 0, "speed": 1.0}],
        "items": [{
            "id": "light",
            "assetId": "rune",
            "name": "星环",
            "category": "战斗特效",
            "color": "#2ee6c5",
            "vfx": synthetic("shield")["graph"],
            "startFrame": 20,
            "scale": 1.0,
            "intensity": 0.8,
            "socketBinding": {"actorId": "marker", "boneName": "Root", "mode": "follow"},
        }],
        "audioClips": [{"id": "cue_a", "audioId": audio["id"], "name": "钟声", "startFrame": 15, "volume": 1.0}],
    }
    base.update(overrides)
    return base


def _drive(
    store: Store,
    payload: dict[str, Any],
    policy: dict[str, Any],
    on_interrupt: Any = None,
    timeout: float = 900.0,  # only for a run that hangs: without a graphics card a review draws for minutes
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Run the real `scene` graph to completion, handling each pending interrupt through `on_interrupt`."""
    registry.register(DEFN)
    runtime = WorkflowRuntime(store)
    seen_interrupts: list[dict[str, Any]] = []
    try:
        run = runtime.start("scene.standard", {"deliver": payload}, policy=policy)
        run_id = run["run_id"]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            current = runtime.records.run(run_id)
            if current["status"] in ("completed", "failed", "cancelled"):
                break
            if current["status"] == "waiting_human":
                pending = runtime.records.pending_interrupts(run_id)
                for item in pending:
                    seen_interrupts.append(item)
                    decision = on_interrupt(item, len(seen_interrupts)) if on_interrupt else {"action": "approve"}
                    try:
                        runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], **decision}, "in_app")
                    except Problem as exc:
                        if exc.status != 409:
                            raise
            time.sleep(0.04)
        final = runtime.records.run(run_id)
        detail = runtime.detail(run_id)
        return final, detail, seen_interrupts
    finally:
        runtime.close()


# ------------------------------------------------------------------ definition & registration


def test_registry_load_builtin_registers_scene():
    registry.unregister("scene.standard")
    sys.modules.pop("core_daemon.workflow.graphs.scene", None)
    try:
        registry.load_builtin()
        loaded = registry.get("scene.standard")
        assert loaded.domain == "scene"
        assert loaded.key_stops == frozenset({"check", "review"})
    finally:
        importlib.import_module("core_daemon.workflow.graphs.scene")
        registry.register(DEFN)


def test_graph_compiles_labels_stops_and_routes():
    for name, graph in DEFN.graphs.items():
        ids = {spec.id for spec in graph.nodes}
        assert graph.entry in ids
        gates.build(graph, DEFN).compile()
        for spec in graph.nodes:
            for target in (*spec.routes, spec.next):
                assert target is None or target == "__end__" or target in ids, (name, spec.id, target)
            if spec.route:
                assert spec.routes, f"{spec.id} routes but declares no targets"

    visible = [spec for spec in DEFN.graphs["main"].nodes if not spec.hidden]
    # A request goes to the agent, a scene that is handed over to the steps that check and export it.
    assert {way: [spec.id for spec in visible if way in spec.when] for way in ("new", "deliver", "change")} == {
        "new": ["look", "make", "check"], "deliver": ["compose", "sample", "review", "export"], "change": []}
    stage_ids = {s.id for s in DEFN.stages}
    jargon = ("checkpoint", "state", "LangGraph", "interrupt")
    for spec in visible:
        assert spec.label and spec.saves and spec.redo
        assert any("\u4e00" <= ch <= "\u9fff" for ch in spec.label + spec.saves + spec.redo)
        assert spec.stage in stage_ids
        assert not any(word in spec.saves + spec.redo for word in jargon)

    hidden = {spec.id for spec in DEFN.graphs["main"].nodes if spec.hidden}
    assert hidden == {"edit_frames"}
    assert not hidden & (DEFN.key_stops | DEFN.every_stops)

    assert steps.route_review({"history": [{"node": "review", "decision": "revise"}]}) == "edit_frames"
    assert steps.route_review({"history": [{"node": "review", "decision": "approve"}]}) is None
    assert steps.route_review({"history": [{"node": "review", "decision": "capped"}]}) is None


# ------------------------------------------------------------------ prepare, digest & pure judges


def test_prepare_validates_and_normalizes_inputs(library):
    store, model, audio = library

    def prepared(given):
        return DEFN.prepare(store, {"deliver": given})["deliver"]

    ok = prepared(_sample_input(model, audio))
    assert ok["sourceMode"] == "compose"
    assert ok["target"] == "godot"
    assert ok["sampleFrames"] == [0, 20, 60]

    saved = scenes.save_scene(
        store,
        name="已存场景",
        scene=whole_scene([actor("a1", model["id"])], frames=80),
    )
    existing = prepared({"sceneId": saved["id"], "target": "godot", "sampleFrames": [0, 40, 79]})
    assert existing["sourceMode"] == "existing" and existing["sceneId"] == saved["id"]

    raw_ok = prepared({
        "name": "直接场景",
        "scene": whole_scene([actor("a1", model["id"])]),
        "target": "godot",
    })
    assert raw_ok["sourceMode"] == "raw" and raw_ok["target"] == "godot" and raw_ok["scene"]["name"] == "直接场景"

    bad_cases = (
        {},
        {"sceneId": "scene-missing"},
        {"sceneId": "   "},
        {"scene": {}},
        {"scene": "not-a-dict"},
        # The app could not open this scene again: refused now, not by the save after the first step.
        {"scene": {**whole_scene(), "actors": [actor("a1", model["id"], role="hero")]}},
        {"scene": schema.blank(name="Nothing")},
        {"scene": whole_scene([actor("a1", model["id"])]), "sceneId": saved["id"]},
        {"scene": whole_scene([actor("a1", model["id"])]), "assetIds": [model["id"]]},
        {"sceneId": saved["id"], "fps": 60},
        {"assetIds": "not-a-list"},
        {"assetIds": [model["id"]], "fps": 0},
        {"assetIds": [model["id"]], "frames": -5},
        {"assetIds": [model["id"]], "sampleFrames": []},
        {"assetIds": [model["id"]], "sampleFrames": [999]},
        {"sceneId": saved["id"], "sampleFrames": [90]},
    )
    for bad in bad_cases:
        with pytest.raises(Problem) as exc:
            prepared({"target": "godot", **bad})
        assert exc.value.status == 422, bad
        assert exc.value.code == "WORKFLOW_BAD_INPUT", bad
    # No engine is chosen for the person, and one that a scene cannot go to is said before anything is made.
    for target, status, says in ((None, 422, "godot"), ("quake", 400, "quake")):
        with pytest.raises(Problem, match=says) as exc:
            prepared(_sample_input(model, audio, target=target))
        assert exc.value.status == status


def test_digest_passed_and_unpassed():
    passed = DEFN.digest({
        "deliver": {"sourceMode": "compose", "target": "godot"},
        "sceneId": "scene-1",
        "name": "祭坛",
        "target": "godot",
        "passed": True,
        "bundle": {"target": "godot", "path": "/tmp/b", "manifestPath": "/tmp/b/scene.json",
                   "counts": {"models": 1, "vfx": 1, "audio": 1}},
    })
    assert passed["assetId"] == "scene-1"
    assert passed["passed"] is True
    assert "reasons" not in passed
    assert "祭坛" in passed["summary"] and "godot" in passed["summary"]

    failed = DEFN.digest({
        "deliver": {"sourceMode": "compose", "target": "unity"},
        "sceneId": "scene-2",
        "name": "祭坛",
        "target": "unity",
        "passed": False,
        "frameChecks": {"passed": False, "issues": [{"what": "图层无像素"}]},
        "history": [{"node": "review", "decision": "capped", "maxRework": 2}],
    })
    assert failed["assetId"] == "scene-2"
    assert failed["passed"] is False
    assert failed["summary"].endswith("（未达标）")
    assert len(failed["reasons"]) == 2


def test_pure_judges_run_without_workflow_context():
    with pytest.raises(RuntimeError):
        gates.context()

    assert steps.judge_compose({}) == {"action": "approve"}
    assert steps.judge_sample({}) == {"action": "approve"}
    assert steps.judge_export({}) == {"action": "approve"}
    assert steps.judge_review({"frameChecks": {"passed": True, "issues": []}}) == {"action": "approve"}

    bad_state = {
        "frameChecks": {
            "passed": False,
            "issues": [{"code": "VFX_MISSING_LAYERS", "targetId": "light", "frame": 20, "frameId": "frame_020", "kind": "vfx", "what": "特效「light」存在未绘制像素的图层：ring"}],
        },
    }
    decision = steps.judge_review(bad_state)
    assert decision["action"] == "revise"
    assert "note" not in decision and "itemDecisions" not in decision
    assert decision["issues"] == [{
        "code": "VFX_MISSING_LAYERS",
        "targetId": "light",
        "frame": 20,
        "frameId": "frame_020",
        "kind": "vfx",
        "message": "特效「light」存在未绘制像素的图层：ring",
    }]

    # A note without a frame is a whole-scene note (frame=None), not silently the first sampled frame.
    whole_scene = steps._collect_pending_edits(
        {"frames": [{"id": "frame_010", "frame": 10}, {"id": "frame_030", "frame": 30}]},
        {"action": "revise", "note": "increase brightness across scene"},
    )
    assert whole_scene == [{"frameId": "", "frame": None, "instruction": "increase brightness across scene"}]


# ------------------------------------------------------------------ end-to-end runtime tests


def test_auto_mode_runs_to_completed_with_real_scene_and_bundle(library, drawn, monkeypatch):
    store, model, audio = library
    stills, taken = steps.look.stills, []
    monkeypatch.setattr(steps.look, "stills", lambda *a, **k: (taken.append(stills(*a, **k)), taken[-1])[1])
    final, detail, interrupts = _drive(store, _sample_input(model, audio), {"mode": "auto"})

    assert final["status"] == "completed", final.get("error")
    assert interrupts == []
    digest = final["output"]["digest"]
    assert digest["passed"] is True
    assert digest["assetId"] == final["final_asset_id"]
    assert digest["counts"] == {"models": 1, "vfx": 1, "audio": 1, "interfaces": 0, "shots": 1}

    saved = scenes.get_scene(store, digest["sceneId"])
    assert saved["name"] == "星环祭坛"
    assert saved["actorCount"] == 1 and saved["vfxCount"] == 1 and saved["audioCount"] == 1

    bundle_dir = Path(digest["path"])
    manifest_path = Path(digest["manifestPath"])
    assert bundle_dir.is_dir() and manifest_path.is_file()
    assert (bundle_dir / "project.godot").is_file() and (bundle_dir / "main.tscn").is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert (manifest["schema"], manifest["id"], manifest["name"]) == ("assetstudio.scene.v2", digest["sceneId"], "星环祭坛")
    assert detail["doubts"] == []
    pictures = [Image.open(io.BytesIO(data)).convert("L") for data in taken[0].values()]
    assert len(taken) == 1 and [picture.size for picture in pictures] == [(640, 360)] * 3
    assert all(high - low > 40 for low, high in (picture.getextrema() for picture in pictures)), "something is on them"


def test_key_mode_stops_only_at_review_gallery_and_approves(library):
    store, model, audio = library
    final, detail, interrupts = _drive(store, _sample_input(model, audio), {"mode": "key"})

    assert final["status"] == "completed", final.get("error")
    assert [item["node_id"] for item in interrupts] == ["review"]

    req = interrupts[0]["payload"]
    assert req["kind"] == "gallery_review"
    assert [it["meta"]["frame"] for it in req["items"]] == [0, 20, 60]
    for it in req["items"]:
        img_path = Path(it["imagePath"])
        assert img_path.is_file()
        with Image.open(img_path) as png:
            assert png.size == (640, 360)

    digest = final["output"]["digest"]
    assert digest["passed"] is True
    assert Path(digest["manifestPath"]).is_file()
    assert detail["doubts"] == []


def test_revise_applies_ai_frame_edit_rerenders_and_persists(library, monkeypatch):
    store, model, audio = library
    captured_paths: list[list[str]] = []
    seen_selections: list[dict[str, Any]] = []

    def fake_plan(store, instruction, scene_summary, frame, selection_ids, **kw):
        seen_selections.append(selection_ids)
        return [
            {"targetId": "light", "field": "scale", "op": "set", "value": 1.4},
            {"targetId": "light", "field": "color", "op": "set", "value": "#ffab31"},
        ]

    monkeypatch.setattr(scene_director, "plan_scene_edit", fake_plan)

    def decide(item: dict[str, Any], count: int) -> dict[str, Any]:
        req = item["payload"]
        captured_paths.append([it["imagePath"] for it in req["items"]])
        if count == 1:
            return {
                "action": "revise",
                "itemDecisions": {
                    "frame_020": {"note": "scale light to 1.4 and tint orange"},
                },
            }
        return {"action": "approve"}

    final, detail, interrupts = _drive(store, _sample_input(model, audio), {"mode": "key", "maxRework": 2}, decide)

    assert final["status"] == "completed", final.get("error")
    assert [it["node_id"] for it in interrupts] == ["review", "review"]
    # edit_frames must NOT inject scene.selectedId when the note had no explicit selection.
    assert seen_selections == [{}]
    assert len(captured_paths) == 2
    assert captured_paths[0] != captured_paths[1]
    assert all(Path(p).is_file() for group in captured_paths for p in group)

    digest = final["output"]["digest"]
    assert digest["passed"] is True
    saved = scenes.get_scene(store, digest["sceneId"])["scene"]
    assert saved["items"][0]["scale"] == pytest.approx(1.4)
    assert saved["items"][0]["color"] == "#ffab31"

    manifest = json.loads(Path(digest["manifestPath"]).read_text(encoding="utf-8"))
    assert manifest["effects"][0]["scale"] == pytest.approx(1.4)
    (design,) = Path(digest["manifestPath"]).parent.glob("effects/*/source.json")
    assert json.loads(design.read_text(encoding="utf-8"))["color"] == "#ffab31"

    by_id = {n["id"]: n for n in detail["nodes"]}
    assert by_id["sample"]["times"] == 2
    assert by_id["review"]["times"] == 2
    assert detail["doubts"] == []


def test_revise_capped_at_max_rework_finishes_unpassed_with_doubt(library, monkeypatch):
    store, model, audio = library
    patches_by_round = iter([
        [{"targetId": "marker", "field": "speed", "op": "set", "value": 1.25}],
        [{"targetId": "cue_a", "field": "volume", "op": "scale", "value": 0.8}],
        [{"targetId": "light", "field": "scale", "op": "set", "value": 1.5}],
    ])
    monkeypatch.setattr(scene_director, "plan_scene_edit", lambda *a, **kw: next(patches_by_round))

    notes_by_round = [
        {"frame_000": {"note": "speed up marker"}},
        {"frame_020": {"note": "lower bell volume"}},
        {"frame_060": {"note": "scale up light"}},
    ]

    def always_revise(item: dict[str, Any], count: int) -> dict[str, Any]:
        return {"action": "revise", "itemDecisions": notes_by_round[min(count - 1, len(notes_by_round) - 1)]}

    final, detail, interrupts = _drive(
        store, _sample_input(model, audio), {"mode": "key", "maxRework": 2}, always_revise
    )

    assert final["status"] == "completed", final.get("error")
    assert [it["node_id"] for it in interrupts] == ["review", "review", "review"]

    by_id = {n["id"]: n for n in detail["nodes"]}
    assert by_id["sample"]["times"] == 3
    assert by_id["review"]["times"] == 3

    digest = final["output"]["digest"]
    assert digest["passed"] is False
    assert digest["summary"].endswith("（未达标）")
    assert Path(digest["manifestPath"]).is_file()
    assert len(detail["doubts"]) >= 1
    assert any(d.get("nodeId") == "review" for d in detail["doubts"])

    # First two reworks were genuinely applied; the third was blocked by maxRework=2.
    saved = scenes.get_scene(store, digest["sceneId"])["scene"]
    manifest = json.loads(Path(digest["manifestPath"]).read_text(encoding="utf-8"))
    assert saved["actors"][0]["speed"] == pytest.approx(1.25)
    assert manifest["sounds"][0]["volume"] == saved["audioClips"][0]["volume"] == pytest.approx(0.8)
    assert manifest["effects"][0]["scale"] == saved["items"][0]["scale"] == pytest.approx(1.0)


def test_auto_mode_a_finding_that_stays_caps_with_doubt(library, monkeypatch):
    store, model, audio = library
    seen_issues: list[Any] = []

    def plan_from_issues(store, instruction, scene_summary, frame, selection_ids, *, issues, **kw):
        seen_issues.append((instruction, issues))
        return [{"targetId": "light", "field": "intensity", "op": "set", "value": 1.2}]

    monkeypatch.setattr(scene_director, "plan_scene_edit", plan_from_issues)

    # A finding that no edit removes.
    checks = steps._run_existing_checks

    def with_finding(store, scene, items, frames, **options):
        issues, *rest = checks(store, scene, items, frames, **options)
        found = {"code": "VFX_CHECK_FAILED", "what": "x", "frame": frames[0], "frameId": f"frame_{frames[0]:03d}", "targetId": "light", "kind": "vfx"}
        return ([*issues, found], *rest)

    monkeypatch.setattr(steps, "_run_existing_checks", with_finding)
    payload = _sample_input(model, audio)
    final, detail, interrupts = _drive(store, payload, {"mode": "auto", "maxRework": 1})

    assert final["status"] == "completed", final.get("error")
    assert interrupts == []
    # Automatic rework passed structured issues (not translated instruction text) to plan_scene_edit.
    assert len(seen_issues) == 1 and seen_issues[0][0] == ""
    assert seen_issues[0][1][0]["code"] == "VFX_CHECK_FAILED" and seen_issues[0][1][0]["targetId"] == "light"
    by_id = {n["id"]: n for n in detail["nodes"]}
    assert by_id["sample"]["times"] == 2
    assert by_id["review"]["times"] == 2
    assert final["output"]["digest"]["passed"] is False
    assert len(detail["doubts"]) >= 1
    assert any(d.get("nodeId") == "review" for d in detail["doubts"])


def test_abort_at_key_stop_cancels_run(library):
    store, model, audio = library
    final, _, interrupts = _drive(
        store,
        _sample_input(model, audio),
        {"mode": "key"},
        lambda _item, _count: {"action": "abort"},
    )
    assert final["status"] == "cancelled"
    assert [it["node_id"] for it in interrupts] == ["review"]


def test_existing_saved_scene_and_raw_scene_inputs(library):
    store, model, audio = library
    raw_scene = whole_scene([actor("a1", model["id"])], frames=90, audioClips=[{
        "id": "c1", "name": "Chime", "audioId": audio["id"], "url": audio["url"], "category": "sfx", "startFrame": 5, "durationSec": audio["durationSec"],
        "volume": 1, "muted": False}])
    raw_final, _, raw_interrupts = _drive(
        store,
        {"name": "原始场景", "scene": raw_scene, "target": "godot"},
        {"mode": "auto"},
    )
    assert raw_final["status"] == "completed", raw_final.get("error")
    assert raw_interrupts == []
    raw_sid = raw_final["output"]["digest"]["sceneId"]
    assert raw_final["output"]["digest"]["passed"] is True
    assert Path(raw_final["output"]["digest"]["manifestPath"]).is_file()

    # Now re-run starting from that saved `sceneId`.
    existing_final, _, existing_interrupts = _drive(store, {"sceneId": raw_sid, "target": "godot"}, {"mode": "auto"})
    assert existing_final["status"] == "completed", existing_final.get("error")
    assert existing_interrupts == []
    assert existing_final["output"]["digest"]["sceneId"] == raw_sid
    assert Path(existing_final["output"]["digest"]["manifestPath"]).is_file()


def test_a_place_with_nothing_in_it_is_a_scene_and_nothing_at_all_is_none(library):
    store = library[0]
    place = {**schema.blank()["set"], "lights": [{**schema.blank()["set"]["lights"][0], "strength": 777}]}
    final, _, _ = _drive(store, {"set": place, "target": "godot"}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    digest = final["output"]["digest"]
    assert json.loads(Path(digest["manifestPath"]).read_text(encoding="utf-8"))["set"]["lights"][0]["strength"] == 777
    assert scenes.get_scene(store, digest["sceneId"])["scene"]["set"] == place
    with pytest.raises(Problem) as refused:
        DEFN.prepare(store, {"deliver": {"scene": schema.blank(name="Empty"), "target": "godot"}})
    assert refused.value.status == 422


def test_every_mode_stops_at_compose_review_and_export(library):
    store, model, audio = library
    final, _, interrupts = _drive(store, _sample_input(model, audio), {"mode": "every"})
    assert final["status"] == "completed", final.get("error")
    assert [item["node_id"] for item in interrupts] == ["compose", "review", "export"]
    assert final["output"]["digest"]["passed"] is True


def test_a_note_on_a_frame_the_review_did_not_show_is_asked_for_again_with_the_reason(library):
    store, model, audio = library
    said: list[Any] = []

    def decide(item: dict[str, Any], count: int) -> dict[str, Any]:
        said.append(item["payload"].get("problem"))
        return {"action": "revise", "itemDecisions": {"frame_999": {"note": "放大"}}} if count == 1 else {"action": "approve"}

    final, detail, _ = _drive(store, _sample_input(model, audio), {"mode": "key", "maxRework": 2}, decide)
    assert final["status"] == "completed", final["error"]
    assert said[0] is None and "frame_999" in said[1] and len(said) == 2
    assert {n["id"]: n["times"] for n in detail["nodes"]}["sample"] == 1, "nothing was drawn again for it"


def test_the_ai_frame_edit_is_asked_once_per_note(library, monkeypatch):
    store, model, audio = library
    calls: list[int] = []
    monkeypatch.setattr(
        scene_director,
        "plan_scene_edit",
        lambda *a, **kw: [{"targetId": "light", "field": "scale", "op": "set", "value": 1.4}],
    )
    real = scene_director.ai_edit_scene_frame

    def counted(store_, payload):
        (shown,) = payload["pictures"]
        calls.append((payload["at"], shown["frame"], base64.b64decode(shown["image"].split(",")[1])))
        return real(store_, payload)

    monkeypatch.setattr(scene_director, "ai_edit_scene_frame", counted)

    judged = {}

    def decide(item: dict[str, Any], count: int) -> dict[str, Any]:
        if count == 1:
            judged.update({row["meta"]["frame"]: Path(row["imagePath"]).read_bytes() for row in item["payload"]["items"]})
            return {"action": "revise", "itemDecisions": {"frame_020": {"note": "scale light to 1.4"}}}
        return {"action": "approve"}

    final, _, _ = _drive(store, _sample_input(model, audio), {"mode": "key", "maxRework": 2}, decide)
    assert final["status"] == "completed" and calls == [(20, 20, judged[20])], "with the picture the note is about"


def test_words_for_the_whole_scene_count_beside_notes_on_frames_and_say_when_they_were_refused(library, monkeypatch):
    store, model, audio = library
    asked, seen, real = [], [], scene_director.ai_edit_scene_frame
    monkeypatch.setattr(scene_director, "plan_scene_edit", lambda *a, **kw: [{"targetId": "light", "field": "scale", "op": "set", "value": 1.4}])

    def edit(store_, payload):
        asked.append((payload["at"], payload["instruction"]))
        if payload["at"] is None:
            raise Problem(422, "nothing in it can be darker")
        return real(store_, payload)

    monkeypatch.setattr(scene_director, "ai_edit_scene_frame", edit)

    def decide(item: dict[str, Any], count: int) -> dict[str, Any]:
        seen.append([card["meta"]["warnings"] for card in item["payload"]["items"]])
        note = {"note": "darker", "itemDecisions": {"frame_020": {"accept": False, "note": "a larger light"}}}
        return {"action": "revise", **note} if count == 1 else {"action": "approve"}

    final, _, _ = _drive(store, _sample_input(model, audio), {"mode": "key", "maxRework": 2}, decide)
    assert final["status"] == "completed" and asked == [(20, "a larger light"), (None, "darker")], final["error"]
    assert not any("darker" in text for card in seen[0] for text in card)
    assert all("nothing in it can be darker" in card for card in seen[1])


def test_scene_workflow_rejects_unknown_action_and_render_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drawn,
):
    from core_daemon.vfx import stage
    from core_daemon.workflow.scene_steps import steps as scene_steps

    store = Store(tmp_path / "studio")
    glb_path = tmp_path / "actor.glb"
    glb_path.write_bytes(sample_glb())
    model = store.import_path(glb_path)

    # Unknown review decision action is rejected instead of silently approving.
    class _FakeCtx:
        def policy(self):
            return {}

    tok = gates.set_context(_FakeCtx())  # type: ignore[arg-type]
    try:
        with pytest.raises(Problem) as exc_act:
            scene_steps.apply_review({"frameChecks": {}}, {"action": "skip"})
    finally:
        gates.reset_context(tok)
    assert exc_act.value.code == "WORKFLOW_BAD_INPUT"

    # A page that cannot draw stops the step with its reason; no picture takes the place of the missing one.
    def broken_stage(*_a, **_kw):
        raise Problem(500, "the page could not draw", code="VFX_STAGE")

    monkeypatch.setattr(stage, "scene", broken_stage)
    final, _, _ = _drive(store, {"name": "RenderFail", "target": "godot", "actors": [{"id": "a1", "assetId": model["id"]}]}, {"mode": "auto"})
    assert final["status"] == "failed" and "the page could not draw" in str(final["error"])


def test_a_scene_that_stopped_for_a_picture_goes_on_with_the_designs_it_has(library, monkeypatch):
    from image_channel import MINE, artist
    from test_scene_compose import _drawn_design
    from vfx_designs import ramp

    from core_daemon.vfx import api as effects

    store, _, _ = library
    planned, drawn = [], []
    monkeypatch.setattr(effects, "planned", lambda store, *, prompt, **_: (planned.append(prompt), _drawn_design("ring"))[1])
    images = artist(monkeypatch, lambda prompt, task: (drawn.append(task), base64.b64decode(ramp().split(",")[1]))[1], chosen=None)
    registry.register(DEFN)
    runtime = WorkflowRuntime(store)

    def finished(run_id):
        deadline = time.monotonic() + 200
        while time.monotonic() < deadline and runtime.records.run(run_id)["status"] not in ("completed", "failed"):
            time.sleep(.04)
        return runtime.records.run(run_id)

    try:
        run_id = runtime.start("scene.standard", {"deliver": {"name": "Words", "target": "godot", "items": [{"prompt": "one"}, {"prompt": "two"}]}}, policy={"mode": "auto"})["run_id"]
        run = finished(run_id)
        assert run["status"] == "failed" and "AI 渠道" in run["error"] and planned == ["one", "two"] and not drawn
        images.chosen = MINE
        runtime.recover(run_id)
        run = finished(run_id)
        assert planned == ["one", "two"] and len(drawn) == 2, run["error"]
        assert len(scenes.list_scenes(store)) == 1
        # Going back to this step is a wish for other effects, whether the request is the same or a new one.
        runtime.rollback(run_id, node_id="compose")
        assert finished(run_id)["status"] == "completed" and planned == ["one", "two"] * 2
        assert len(set(drawn)) == len(drawn) == 4, "their pictures are new ones too"
        given, main = runtime.records.run(run_id)["input"]["deliver"], DEFN.graphs["main"]
        registry.register(dataclasses.replace(DEFN, graphs={**DEFN.graphs, "main": dataclasses.replace(
            main, reopen=lambda before, latest, step, said: {"deliver": {
                **given, "composeParams": {**given["composeParams"], "items": [{"prompt": said["note"]}]}}})}))
        runtime.rollback(run_id, node_id="compose", said={"note": "three", "items": []})
        run = finished(run_id)
        assert run["status"] == "completed" and planned[4:] == ["three"], run["error"]
    finally:
        runtime.close()


def test_an_effect_that_cannot_be_opened_stops_before_the_review_and_the_retry_opens_it(library, monkeypatch):
    from core_daemon import vfx_library
    from core_daemon.presets import store as presets

    store, model, _ = library
    signed_in = []

    def design(slug):
        if not signed_in:
            raise presets._auth_required()
        look = synthetic("shield")
        return {"graph": look["graph"], "preset": {"assetId": "vfx." + slug, "tier": "free", **{key: look[key] for key in ("name", "category", "color")}}}

    monkeypatch.setattr(vfx_library, "design", design)
    registry.register(DEFN)
    runtime = WorkflowRuntime(store)

    def settled(run_id):
        deadline = time.monotonic() + 200
        while time.monotonic() < deadline and runtime.records.run(run_id)["status"] not in ("completed", "failed", "waiting_human"):
            time.sleep(.04)
        return runtime.records.run(run_id)

    try:
        run_id = runtime.start("scene.standard", {"deliver": {"name": "Glade", "assetIds": [model["id"]], "vfxIds": ["forest_fireflies"], "sampleFrames": [0], "target": "godot"}},
                               policy={"mode": "auto"})["run_id"]
        run = settled(run_id)
        assert run["status"] == "failed" and "forest_fireflies" in run["error"], run
        # The scene is kept with the reference, and nothing was exported.
        (saved,) = scenes.list_scenes(store)
        assert saved["vfxCount"] == 1 and not [p for p in (store.root / "exports/scenes").iterdir() if p.is_dir()]
        signed_in.append(True)
        runtime.recover(run_id)
        run = settled(run_id)
        assert run["status"] == "completed", run["error"]
        (design,) = Path(run["output"]["digest"]["manifestPath"]).parent.glob("effects/*/source.json")
        assert json.loads(design.read_text(encoding="utf-8"))["color"] == synthetic("shield")["color"] and len(scenes.list_scenes(store)) == 1
    finally:
        runtime.close()


def test_what_a_package_cannot_hold_is_asked_at_the_start_and_again_when_an_edit_adds_to_it(library, monkeypatch):
    store, model, audio = library
    bare_engine(monkeypatch)
    registry.register(DEFN)
    runtime = WorkflowRuntime(store)
    try:
        with pytest.raises(Problem) as refused:
            runtime.start("scene.standard", {"deliver": _sample_input(model, audio, target="blender")}, policy={"mode": "auto"})
        assert refused.value.code == "SCENE_INCOMPLETE" and refused.value.extra["leaveOut"] == ["effects"] and "星环" in str(refused.value)
    finally:
        runtime.close()

    # The library has no sound for what an edit asks for, so it stays a place where one is missing.
    monkeypatch.setattr(scene_director, "plan_scene_edit", lambda *a, **k: [{"addSound": {"name": "Whoosh", "frame": 30, "request": "a blade"}}])

    def run(answer: str):
        def decide(item: dict[str, Any], count: int) -> dict[str, Any]:
            if item["node_id"] == "export":
                return {"action": answer}
            return {"action": "revise", "itemDecisions": {"frame_020": {"note": "a blade passes"}}} if count == 1 else {"action": "approve"}

        return _drive(store, _sample_input(model, audio, target="blender", leaveOut=["effects"]), {"mode": "key", "maxRework": 2}, decide)

    final, _, asked = run("approve")
    assert final["status"] == "completed", final["error"]
    assert [item["node_id"] for item in asked] == ["review", "review", "export"]
    assert "F030 Whoosh" in asked[-1]["payload"]["summary"] and asked[-1]["payload"]["personOnly"]
    manifest = json.loads(Path(final["output"]["digest"]["manifestPath"]).read_text(encoding="utf-8"))
    assert list(manifest["leftOut"]) == ["effects", "sounds"]
    final, _, _ = run("abort")
    assert final["status"] == "cancelled" and "manifestPath" not in ((final.get("output") or {}).get("digest") or {})


def test_a_model_the_cloud_could_not_give_is_no_fault_of_the_scene(library, monkeypatch):
    """The review would say it of the scene, and nobody can put it right there."""
    store, model, audio = library
    read, away, asked = Store.read_asset_bytes, [Problem(503, "the cloud is away", code="ONLINE_REQUIRED")], []

    def reading(self, ident, **options):
        if options.get("purpose") == "internal" and away and asked:
            raise away[0]
        return read(self, ident, **options)

    monkeypatch.setattr(Store, "read_asset_bytes", reading)
    checks = steps._run_existing_checks

    def once(*args, **options):
        asked.append(options)
        try:
            return checks(*args, **options)
        finally:
            away.clear()

    monkeypatch.setattr(steps, "_run_existing_checks", once)
    registry.register(DEFN)
    runtime = WorkflowRuntime(store)
    try:
        run_id = runtime.start("scene.standard", {"deliver": _sample_input(model, audio, items=[], sampleFrames=[0])}, policy={"mode": "auto"})["run_id"]
        for status in ("failed", "completed"):
            while (run := runtime.records.run(run_id))["status"] not in ("completed", "failed"):
                time.sleep(0.05)
            assert run["status"] == status, run["error"]
            if status == "failed":
                assert "the cloud is away" in run["error"]
                runtime.recover(run_id)
    finally:
        runtime.close()
    assert run["output"]["digest"]["passed"] and len(asked) == 2


@pytest.fixture
def stopping(library, monkeypatch):
    """A run without its pictures, driven one stop at a time: `until(run_id, *states)` waits, `answer(run_id, ...)` answers the open question."""
    from types import SimpleNamespace

    monkeypatch.setattr(steps.look, "stills", lambda store, scene, track, files, frames, **_: dict.fromkeys(frames, png()))
    registry.register(DEFN)
    runtime = WorkflowRuntime(library[0])

    def until(run_id, *states):
        deadline = time.monotonic() + 120
        while (run := runtime.records.run(run_id))["status"] not in states:
            assert time.monotonic() < deadline and run["status"] in ("queued", "running"), run
            time.sleep(.04)
        return run

    def answer(run_id, node_id, **decision):
        until(run_id, "waiting_human")
        (question,) = runtime.records.pending_interrupts(run_id)
        assert question["node_id"] == node_id
        runtime.resume(run_id, {"interruptId": question["interrupt_id"], **decision}, "in_app")
        return question["payload"]

    try:
        yield SimpleNamespace(runtime=runtime, until=until, answer=answer)
    finally:
        runtime.close()


def test_a_plan_whose_answer_was_lost_is_asked_for_again_without_a_question(library, stopping, monkeypatch):
    store, model, audio = library
    asked, dies = [], {1, 2, 4}

    def plan(store, instruction, *_, **__):
        asked.append(instruction)
        if len(asked) in dies:
            raise RuntimeError("the end")
        return [{"targetId": "marker", "field": "speed" if instruction == "faster" else "startFrame", "op": "set", "value": 2}]

    monkeypatch.setattr(scene_director, "plan_scene_edit", plan)
    runtime, until, answer = stopping.runtime, stopping.until, stopping.answer
    notes = {"frame_000": {"note": "faster"}, "frame_020": {"note": "later"}}
    run_id = runtime.start("scene.standard", {"deliver": _sample_input(model, audio)}, policy={"mode": "key"})["run_id"]
    answer(run_id, "review", action="revise", itemDecisions=notes)
    for before in (["faster"], ["faster"] * 2, ["faster"] * 3 + ["later"]):
        assert "the end" in until(run_id, "failed")["error"] and asked == before
        runtime.recover(run_id)
    until(run_id, "waiting_human")
    # The plan of the first note was kept while the second was asked for again.
    assert asked == ["faster"] * 3 + ["later"] * 2 and runtime.records.pending_interrupts(run_id)[0]["node_id"] == "review"
    (scene,) = scenes.list_scenes(store)
    (actor,) = scenes.get_scene(store, scene["id"])["scene"]["actors"]
    assert (actor["speed"], actor["startFrame"]) == (2, 2)


@pytest.mark.parametrize("answers, status, left", [
    (["abort", "filled"], "completed", []),  # stopped to add the sound, and taken up again
    (["filled", "abort"], "cancelled", None),  # the stop counts, whatever is there by now
    (["filled", "approve"], "completed", []),
])
def test_the_export_looks_anew_at_what_is_missing(library, stopping, monkeypatch, answers, status, left):
    store, model, audio = library
    monkeypatch.setattr(scene_director, "plan_scene_edit", lambda *a, **k: [{"addSound": {"name": "Whoosh", "frame": 30, "request": "a blade"}}])
    runtime, until, answer = stopping.runtime, stopping.until, stopping.answer
    run_id = runtime.start("scene.standard", {"deliver": _sample_input(model, audio)}, policy={"mode": "key"})["run_id"]
    answer(run_id, "review", action="revise", note="a blade passes")
    answer(run_id, "review", action="approve")
    until(run_id, "waiting_human")
    for said in answers:
        if said == "filled":  # in the director
            (row,) = scenes.list_scenes(store)
            scene = scenes.get_scene(store, row["id"], reveal=True)["scene"]
            clip = {**deal.clip(audio, "whoosh", 30, 1), "name": "Whoosh"}
            scenes.save_scene(store, name=row["name"], scene_id=row["id"],
                              scene={**{key: scene[key] for key in scene if key != "audioCues"}, "audioClips": [*scene["audioClips"], clip]})
        else:
            assert "F030 Whoosh" in answer(run_id, "export", action=said)["summary"]
            if said == answers[0]:
                until(run_id, "cancelled")
    if answers[0] == "abort":
        runtime.recover(run_id)
    run = until(run_id, "completed", "failed", "cancelled")
    assert run["status"] == status, run["error"]
    if left is None:
        assert not [path for path in (store.root / "exports/scenes").iterdir() if path.is_dir()]
    else:
        manifest = json.loads(Path(run["output"]["digest"]["manifestPath"]).read_text(encoding="utf-8"))
        assert list(manifest["leftOut"]) == left and len(manifest["sounds"]) == 2
