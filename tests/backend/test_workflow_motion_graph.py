"""The motion workflow: structure, input check and whole runs through the real runtime. The workshop's own code runs
for real (retarget, edit, pack, audit sheet splitting, the linter's report handling); only the things that need
Blender, the cloud preset catalogue or the video pose model are replaced at their boundary."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pytest
from PIL import Image

from core_daemon import motion_edit, motion_engine, motion_tools, planner, rig_linter

from core_daemon.presets import store as preset_store
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, registry
from core_daemon.workflow.graphs import motion as motion_graph
from core_daemon.workflow.motion_steps import steps
from core_daemon.workflow.runtime import WorkflowRuntime

DEFN = motion_graph.DEFINITION


# ---------------------------------------------------------------- assets and the stand-in for Blender


def _plan(duration: float = 2.0) -> dict[str, Any]:
    return {
        "name": "cast_test", "fps": 30, "duration": duration,
        "poses": [
            {"time": 0.0, "root": [0, 0, 0], "rotations": {"RightUpperArm": [0, 0, 0], "Hips": [0, 0, 0]}},
            {"time": 1.0, "root": [0, -0.12, 0], "rotations": {"RightUpperArm": [-40, 0, 30], "Hips": [12, 0, 0]}},
            {"time": 2.0, "root": [0, 0, 0], "rotations": {"RightUpperArm": [10, 0, -25], "Hips": [0, 0, 0]}},
        ],
    }


def _motion_bytes() -> bytes:
    return motion_engine.text_motion_glb(_plan())


def _model_bytes(tmp_path: Path) -> bytes:
    """A skinned character with A-pose arms: the motion's own skeleton with a skin over all joints, no animation."""
    src = tmp_path / "skeleton_src.glb"
    src.write_bytes(_motion_bytes())
    doc = motion_edit._load_glb(src)
    nodes = doc.gltf["nodes"]
    for node in nodes:
        if node.get("name") == "LeftLowerArm":
            node["translation"] = [0.21, -0.17, 0.0]
        elif node.get("name") == "RightLowerArm":
            node["translation"] = [-0.21, -0.17, 0.0]
    import numpy as np
    doc.gltf["skins"] = [{"joints": list(range(len(nodes)))}]
    pos_acc = motion_edit._append_float32_accessor(
        doc,
        np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 1.6, 0.0]], dtype=np.float32),
        "VEC3",
    )
    doc.gltf["meshes"] = [{"name": "Body", "primitives": [{"attributes": {"POSITION": pos_acc}}]}]
    nodes[0]["mesh"] = 0
    doc.gltf["animations"] = []
    return motion_edit._dump_glb(doc)


class FakeBlender:
    """Stands in for `blender.run_source`: renders coloured frames for the audit, answers the linter from a
    queue of reports (the last one stays), and 'repairs' a rig by copying it."""

    def __init__(self) -> None:
        self.reports: list[dict[str, Any]] = [self.healthy()]
        self.calls: list[str] = []

    @staticmethod
    def healthy() -> dict[str, Any]:
        return {"ok": True, "healthScore": 96, "pass": True, "issues": [], "footDriftFrames": [], "weaponClipFrames": []}

    @staticmethod
    def failing(code: str, message: str, frames: list[int] | None = None) -> dict[str, Any]:
        issue = {"severity": "warning", "code": code, "message": message, "autoFixable": True}
        return {"ok": True, "healthScore": 70, "pass": False, "issues": [issue],
                "footDriftFrames": frames if code == "FOOT_FLOAT_OR_SINK" else [],
                "weaponClipFrames": frames if code == "WEAPON_TORSO_CLIP" else []}

    def __call__(self, source: str, cfg: dict[str, Any], **kwargs: Any) -> str:
        names = {motion_tools._BLENDER_AUDIT_SCRIPT: "audit", rig_linter._BLENDER_DIAGNOSE_SCRIPT: "diagnose",
                 rig_linter._BLENDER_REPAIR_SCRIPT: "repair"}
        self.calls.append(names[source])
        if names[source] == "audit":
            out = Path(cfg["outDir"])
            out.mkdir(parents=True, exist_ok=True)
            frames = [int(round(59 * i / (cfg["numFrames"] - 1))) for i in range(cfg["numFrames"])]
            for i, frame in enumerate(frames):
                for view, shade in (("front", 40), ("side", 160)):
                    Image.new("RGB", (60, 60), (shade + i * 5, 90, 120)).save(out / f"{view}_{i:02d}_f{frame:03d}.png")
            meta = {"ok": True, "startFrame": 0, "endFrame": 59, "sheetFrames": frames, "videoFrames": [],
                    "handFrames": [], "charHeight": 1.7}
            (out / "audit_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            return ""
        if names[source] == "diagnose":
            report = self.reports.pop(0) if len(self.reports) > 1 else self.reports[0]
            return "ASTUDIO_RESULT " + json.dumps(report)
        doc = motion_edit._load_glb(Path(cfg["glbPath"]))
        doc.gltf["asset"]["generator"] = "fake repair"
        Path(cfg["outPath"]).write_bytes(motion_edit._dump_glb(doc))
        return "ASTUDIO_RESULT " + json.dumps({"ok": True, "cleanedVertices": 3})

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("core_daemon.blender.executable", lambda store=None: Path("blender"))
        monkeypatch.setattr("core_daemon.blender.run_source", self)


@pytest.fixture
def blender(monkeypatch: pytest.MonkeyPatch) -> FakeBlender:
    fake = FakeBlender()
    fake.install(monkeypatch)
    return fake


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "catalog")


@pytest.fixture
def assets(store: Store, tmp_path: Path) -> dict[str, str]:
    motion = store.import_bytes(
        _motion_bytes(),
        "wave.glb",
        source="motion",
        skeleton_standard="assetstudio_engine",
    )
    model = store.import_bytes(
        _model_bytes(tmp_path),
        "hero.glb",
        source="local",
        skeleton_standard="assetstudio_engine",
    )
    return {"motion": motion["id"], "model": model["id"]}


@pytest.fixture
def retargets(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every call of the real retarget, with its options (the function still runs)."""
    calls: list[dict[str, Any]] = []
    real = motion_edit.retarget_motion

    def spy(source: Any, model: Any, **kwargs: Any) -> bytes:
        calls.append(kwargs)
        return real(source, model, **kwargs)

    monkeypatch.setattr(motion_edit, "retarget_motion", spy)
    return calls


def node_retargets(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The retargets of the workflow's own retarget node: only that route passes a bone map (the audit's mannequin
    and the clip packer call the same function with other options)."""
    return [c for c in calls if "bone_map" in c]


# ---------------------------------------------------------------- driving a run


def _wait(runtime: WorkflowRuntime, run_id: str, done: Callable[[dict], bool], timeout: float = 90) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        run = runtime.records.run(run_id)
        if done(run):
            return run
        time.sleep(0.05)
    raise AssertionError(f"timeout, status {runtime.records.run(run_id)['status']}: {runtime.records.run(run_id).get('error')}")


def drive(store: Store, data: dict[str, Any], policy: dict[str, Any],
          answer: Callable[[dict, int], dict] | None = None) -> tuple[dict, list[dict], WorkflowRuntime]:
    """Run to the end, answering every stop with `answer(interrupt, nth_at_that_node)` (approve by default)."""
    runtime = WorkflowRuntime.for_store(store)
    run = runtime.start("motion.standard", data, policy=policy)
    seen: list[dict] = []
    counts: dict[str, int] = {}
    deadline = time.time() + 90
    while time.time() < deadline:
        current = runtime.records.run(run["run_id"])
        if current["status"] in ("completed", "failed", "cancelled"):
            break
        for item in runtime.records.pending_interrupts(run["run_id"]):
            node = item["node_id"]
            counts[node] = counts.get(node, 0) + 1
            seen.append(item)
            decision = (answer or (lambda i, n: {"action": "approve"}))(item, counts[node])
            try:
                runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], **decision}, "in_app")
            except Problem as exc:
                if exc.status != 409:
                    raise
        time.sleep(0.05)
    return runtime.records.run(run["run_id"]), seen, runtime


@pytest.fixture(autouse=True)
def _close_runtimes(store: Store):
    yield
    runtime = WorkflowRuntime.for_store(store)
    runtime.close()
    registry.register(DEFN)


def packed_asset(store: Store, final: dict) -> dict:
    return store.asset(final["output"]["digest"]["assetId"])


def operations(store: Store) -> list[dict]:
    """The recorded operation of every revision in the library, oldest first."""
    with store.connect() as db:
        return [json.loads(r["operation"]) for r in db.execute("SELECT operation FROM revisions ORDER BY created")]


def clip_count(store: Store, asset_id: str) -> int:
    with store.open_asset_path(asset_id) as path:
        return len(motion_edit._load_glb(path).gltf.get("animations") or [])


# ---------------------------------------------------------------- structure and input


def test_definition_registers_through_the_builtin_loader():
    registry.unregister("motion.standard")
    sys.modules.pop("core_daemon.workflow.graphs.motion")
    registry.load_builtin()
    loaded = registry.get("motion.standard")
    assert loaded.label == DEFN.label and loaded.main == "main" and set(loaded.graphs) == {"main"}


def test_graph_compiles_and_every_route_target_exists():
    graph = DEFN.graphs["main"]
    ids = {spec.id for spec in graph.nodes}
    gates.build(graph, DEFN).compile()
    for spec in graph.nodes:
        for target in (*spec.routes, spec.next):
            assert target is None or target in ids, (spec.id, target)
        assert bool(spec.route) == bool(spec.routes)
        assert spec.label and spec.saves and spec.redo and spec.stage in {s.id for s in DEFN.stages}
        assert any("\u4e00" <= ch <= "\u9fff" for ch in spec.label)
    assert DEFN.key_stops == {"audit"} and DEFN.key_stops <= DEFN.every_stops <= ids
    audit = {s.id: s for s in graph.nodes}["audit"]
    assert set(audit.routes) == {"fix", "retarget"} and audit.next == "pack"


def test_prepare_completes_and_refuses_input(store, assets, tmp_path):
    ok = DEFN.prepare(store, {"motionId": assets["motion"], "modelId": assets["model"], "name": " hi "})
    assert ok["source"] == "motion" and ok["modelId"] == assets["model"] and ok["name"] == "hi"
    assert ok["retarget"] == {} and ok["clips"] == [] and ok["export"] is None
    assert DEFN.prepare(store, {"prompt": " wave and then bow "})["source"] == "text"
    assert DEFN.prepare(store, {"presetId": "walk"})["modelId"] is None
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"x")
    assert DEFN.prepare(store, {"videoPath": str(video)})["source"] == "video"
    for bad in (
        {}, {"motionId": assets["motion"], "prompt": "wave"}, {"motionId": "nope"},
        {"motionId": assets["motion"], "modelId": "nope"}, {"videoPath": str(tmp_path / "missing.mp4")},
        {"motionId": assets["motion"], "retarget": {"speedy": True}},
        {"motionId": assets["motion"], "clips": [{"name": "x"}]},
        {"motionId": assets["motion"], "clips": [{"assetId": assets["motion"]}]},
        {"motionId": assets["motion"], "clips": [{"assetId": assets["motion"], "role": "sprint"}]},
        {"motionId": assets["motion"], "export": {"format": "mp3"}},
    ):
        with pytest.raises(Problem) as err:
            DEFN.prepare(store, bad)
        assert err.value.status == 422 and err.value.code == "WORKFLOW_BAD_INPUT", bad


def test_digest():
    done = DEFN.digest({"packed": {"assetId": "p1", "name": "hero_multiclip.glb"}, "audit": {"healthScore": 90}})
    assert done == {"assetId": "p1", "passed": True, "summary": "hero_multiclip.glb 已入库", "healthScore": 90}
    low = DEFN.digest({"rigged": {"assetId": "r1", "name": "r"}, "passed": False})
    assert low["assetId"] == "r1" and low["passed"] is False and low["summary"].endswith("（审片未达标）")


# ---------------------------------------------------------------- pure judges


def _failed(code: str = "FOOT_FLOAT_OR_SINK", **extra: Any) -> dict[str, Any]:
    return {"audit": {"pass": False, "issues": [{"code": code, "message": "m"}], "frames": []}, "modelId": "m1", **extra}


def test_judges_need_no_context_and_follow_the_linter():
    with pytest.raises(RuntimeError):
        gates.context()
    assert steps.judge_audit({"audit": {"pass": True}}) == {"action": "approve"}
    assert steps.judge_audit({"audit": {}}) == {"action": "approve"}
    foot = steps.judge_audit(_failed())
    assert foot["action"] == "revise" and foot["formValues"]["fix"]["retarget"]["groundFeet"] is True
    # The two ways of matching rest poses alternate from attempt to attempt.
    first = steps.judge_audit(_failed(attempt=1))["formValues"]["fix"]["retarget"]["alignRestPose"]
    second = steps.judge_audit(_failed(attempt=2))["formValues"]["fix"]["retarget"]["alignRestPose"]
    assert first is False and second is True
    assert steps.judge_audit(_failed("SKIRT_ARM_WEIGHT_BLEED"))["formValues"]["fix"] == {"repair": True}
    # Nothing in the workshop answers these, and the cap stops the rest: the result is delivered as it is.
    assert steps.judge_audit(_failed("NO_ARMATURE")) == {"action": "approve"}
    assert steps.judge_audit(_failed(round=2)) == {"action": "approve"}
    assert steps.judge_audit(_failed("SKIRT_ARM_WEIGHT_BLEED", repaired=True)) == {"action": "approve"}


def test_routes_read_the_decision_from_the_history():
    assert steps.route_audit({}) is None
    assert steps.route_audit({"history": [{"node": "audit", "decision": "approve"}]}) is None
    assert steps.route_audit({"history": [{"node": "audit", "decision": "revise", "route": "fix"}]}) == "fix"
    assert steps.route_audit({"history": [{"node": "audit", "decision": "revise", "route": "retarget"},
                                          {"node": "audit", "decision": "approve"}]}) is None


# ---------------------------------------------------------------- whole runs


def test_auto_mode_runs_to_a_packed_asset_without_stopping(store, assets, blender, retargets):
    final, seen, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert seen == []
    digest = final["output"]["digest"]
    assert digest["passed"] is True and digest["healthScore"] == 96
    packed = packed_asset(store, final)
    assert packed["name"].endswith("_multiclip.glb") and clip_count(store, packed["id"]) == 1
    assert blender.calls == ["audit", "diagnose"]
    mine = node_retargets(retargets)
    assert len(mine) == 1 and mine[0]["align_rest_pose"] is True and mine[0]["ground_feet"] is True
    assert mine[0]["anti_clip"] is True and mine[0]["loop_blend_frames"] == 0


def test_key_mode_stops_only_at_the_audit_with_twelve_frames_and_approving_finishes(store, assets, blender):
    final, seen, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "key"})
    assert final["status"] == "completed", final.get("error")
    assert [i["node_id"] for i in seen] == ["audit"]
    request = seen[0]["payload"]
    assert request["kind"] == "gallery_review" and request["assetId"] and len(request["items"]) == 12
    first = request["items"][0]
    assert Path(first["imagePath"]).is_file() and first["id"] == "f00" and first["meta"]["views"] == ["front34", "side"]
    with Image.open(first["imagePath"]) as image:
        assert image.width == 2 * image.height  # front and side side by side
    assert [o["action"] for o in request["options"]] == ["approve", "revise", "abort"]
    assert final["output"]["digest"]["assetId"]


def test_every_mode_also_stops_to_look_at_the_retarget_and_the_pack(store, assets, blender):
    final, seen, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "every"})
    assert final["status"] == "completed", final.get("error")
    assert [i["node_id"] for i in seen] == ["retarget", "audit", "pack"]
    assert [i["payload"]["kind"] for i in seen] == ["viewport_review", "gallery_review", "viewport_review"]


def test_frames_the_linter_names_are_marked_in_the_review(store, assets, blender):
    blender.reports = [FakeBlender.failing("FOOT_FLOAT_OR_SINK", "feet float", frames=[27])]
    final, seen, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "key"},
                           lambda item, n: {"action": "approve"})
    items = seen[0]["payload"]["items"]
    flagged = [i["id"] for i in items if i["status"] == "warning"]
    assert flagged == ["f05"] and items[5]["meta"]["issues"] == ["FOOT_FLOAT_OR_SINK"]  # frame 27 of 0..59 is the 6th tile
    assert "feet float" in seen[0]["payload"]["summary"]
    assert final["status"] == "completed" and final["output"]["digest"]["passed"] is False


def test_a_revise_with_frame_notes_retargets_again_and_is_capped_at_max_rework(store, assets, blender, retargets):
    blender.reports = [FakeBlender.failing("FOOT_FLOAT_OR_SINK", "feet float", frames=[27])]

    def revise(item: dict, nth: int) -> dict:
        return {"action": "revise", "itemDecisions": {"f05": {"note": f"left foot slides {nth}"}}}

    final, seen, runtime = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]},
                                 {"mode": "key", "maxRework": 2}, revise)
    assert final["status"] == "completed", final.get("error")
    # Two reworks, then the third ask is out of rounds: the result is delivered as it is.
    assert [i["node_id"] for i in seen] == ["audit"] * 3
    assert blender.calls.count("audit") == 3
    assert [c["align_rest_pose"] for c in node_retargets(retargets)] == [True, False, True]
    assert seen[1]["payload"]["items"][5]["meta"]["note"] == "left foot slides 1"
    digest = final["output"]["digest"]
    assert digest["passed"] is False and digest["assetId"]
    doubts = runtime.records.doubts(final["root_run_id"] or final["run_id"])
    whats = [d["what"] for d in doubts]
    assert any("feet float" in w for w in whats) and any("left foot slides 2" in w for w in whats)


def test_unattended_judge_retargets_after_a_foot_fault_and_finishes_clean(store, assets, blender, retargets):
    blender.reports = [FakeBlender.failing("FOOT_FLOAT_OR_SINK", "feet float", frames=[10]), FakeBlender.healthy()]
    final, seen, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert seen == [] and blender.calls.count("audit") == 2
    assert final["output"]["digest"]["passed"] is True
    assert [c["align_rest_pose"] for c in node_retargets(retargets)] == [True, False]


def test_unattended_judge_repairs_the_rig_and_retargets_onto_the_repaired_character(store, assets, blender):
    blender.reports = [FakeBlender.failing("SKIRT_ARM_WEIGHT_BLEED", "weights bleed"), FakeBlender.healthy()]
    final, seen, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert "repair" in blender.calls and final["output"]["digest"]["passed"] is True
    packed = next(a for a in store.list_assets() if a["id"] == final["output"]["digest"]["assetId"])
    repaired = store.asset(packed["parentAssetId"])
    assert repaired["name"].endswith("_repaired.glb") and repaired["id"] != assets["model"]
    assert "rig_repair" in [op.get("kind") for op in operations(store)]
    # The second retarget (the one that was audited again) went onto the repaired character.
    onto = [op["modelId"] for op in operations(store) if op.get("kind") == "motion_retarget"]
    assert onto == [assets["model"], repaired["id"]]


def test_a_person_can_send_a_frame_back_to_a_motion_edit(store, assets, blender):
    edit = {"joint": "RightUpperArm", "frame": 12, "rotation": [10.0, 0.0, 0.0]}

    def answer(item: dict, nth: int) -> dict:
        if nth == 1:
            return {"action": "revise", "note": "arm goes through the body",
                    "formValues": {"fix": {"edit": edit}}}
        return {"action": "approve"}

    final, seen, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "key"}, answer)
    assert final["status"] == "completed", final.get("error")
    assert [i["node_id"] for i in seen] == ["audit", "audit"]
    ops = operations(store)
    edited = [op for op in ops if op.get("kind") == "motion_edit"]
    assert len(edited) == 1 and edited[0]["params"]["joint"] == "RightUpperArm" and edited[0]["params"]["frame"] == 12
    # The retarget after the edit used the edited clip, not the original one.
    sources = [op["motionId"] for op in ops if op.get("kind") == "motion_retarget"]
    assert len(sources) == 2 and sources[0] == assets["motion"] and sources[1] != assets["motion"]
    assert clip_count(store, packed_asset(store, final)["id"]) == 1


def test_a_bad_fix_from_a_person_fails_the_run_with_a_clear_error(store, assets, blender):
    def answer(item: dict, nth: int) -> dict:
        return {"action": "revise", "formValues": {"fix": {"edit": {"joint": "RightUpperArm"}}}}

    final, _, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "key"}, answer)
    assert final["status"] == "failed"
    assert "rotation" in (final.get("error") or "")


def test_without_a_character_the_clip_is_audited_on_the_mannequin_and_delivered_as_it_is(store, assets, blender,
                                                                                         retargets):
    # Without an explicit mannequin, auditing a meshless clip fails clearly instead of substituting a default gender.
    missing, _, _ = drive(store, {"motionId": assets["motion"]}, {"mode": "auto"})
    assert missing["status"] == "failed"
    assert "mannequin" in (missing.get("error") or "")

    # With an explicit mannequin ("female" or "male"), the clip is audited on that mannequin and delivered unchanged.
    final, seen, _ = drive(store, {"motionId": assets["motion"], "mannequin": "female"}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert node_retargets(retargets) == []  # nothing to retarget onto; only the audit's mannequin retarget ran
    assert final["output"]["digest"]["assetId"] == assets["motion"]


def test_extra_clips_are_packed_with_the_first_one(store, assets, blender):
    other = store.import_bytes(
        motion_engine.text_motion_glb({**_plan(1.0), "name": "other"}),
        "other.glb",
        source="motion",
        skeleton_standard="assetstudio_engine",
    )
    final, _, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"], "packName": "set.glb",
                                "clips": [{"name": "second", "assetId": other["id"]}]}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    packed = packed_asset(store, final)
    assert packed["name"] == "set.glb" and clip_count(store, packed["id"]) == 2


def test_a_clip_with_the_name_of_the_new_motion_does_not_stop_the_run(store, assets, blender):
    name = store.asset(assets["motion"])["name"]
    clips = [{"name": n, "assetId": assets["motion"]} for n in (name, Path(name).stem)]
    final, _, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"], "clips": clips}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert clip_count(store, packed_asset(store, final)["id"]) == 3


# ---------------------------------------------------------------- the other ways to get a clip


def test_text_source_uses_model_planner_without_keyword_splicing(store, assets, blender, monkeypatch):
    calls: dict[str, Any] = {}

    def fake_plan(prompt: str, *, joints=None, timeout=None, store=None) -> dict:
        calls.update(prompt=prompt, has_joints=bool(joints))
        return {**_plan(1.0), "name": "planned_wave", "motionCategory": "interact"}

    monkeypatch.setattr(planner, "plan_motion", fake_plan)
    final, _, _ = drive(store, {"prompt": "wave then bow", "modelId": assets["model"]}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert calls == {"prompt": "wave then bow", "has_joints": True}
    assert clip_count(store, packed_asset(store, final)["id"]) == 1


def test_preset_source_checks_the_catalogue_then_generates(store, assets, blender, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(preset_store, "check", lambda asset: seen.append(asset))
    from core_daemon import motion_library

    def generate(st: Store, preset: str, target_model_id: str | None = None) -> dict:
        seen.append(f"{preset}:{target_model_id}")
        return {
            "asset": st.import_bytes(
                _motion_bytes(),
                "preset.glb",
                source="motion",
                skeleton_standard="assetstudio_engine",
            )
        }

    monkeypatch.setattr(motion_library, "generate_preset_motion", generate)
    final, _, _ = drive(store, {"presetId": "walk", "modelId": assets["model"]}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert seen == ["motion.walk", "walk:None"]


def test_video_source_extracts_a_clip_and_imports_it(store, assets, blender, monkeypatch, tmp_path):
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"not really a video")
    monkeypatch.setattr(motion_engine, "video_motion_glb", lambda path, foot_lock=True: _motion_bytes())
    final, _, _ = drive(store, {"videoPath": str(video), "modelId": assets["model"], "name": "ref_walk"},
                        {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    video_ops = [op for op in operations(store) if op.get("kind") == "motion_video"]
    assert len(video_ops) == 1 and video_ops[0]["originalFilename"] == "ref.mp4" and video_ops[0]["inputSha256"]


def test_export_runs_only_when_asked_for(store, assets, blender, monkeypatch):
    from core_daemon import motion_export

    asked: list[dict[str, Any]] = []

    def export(st: Store, **kwargs: Any) -> dict:
        asked.append(kwargs)
        return {"ok": True, "files": ["pkg.glb"]}

    monkeypatch.setattr(motion_export, "export_motion_package", export)
    plain, _, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"]}, {"mode": "auto"})
    assert plain["status"] == "completed" and asked == []
    final, _, _ = drive(store, {"motionId": assets["motion"], "modelId": assets["model"],
                                "export": {"format": "glb", "skeletonStandard": "unity", "fps": 60}}, {"mode": "auto"})
    assert final["status"] == "completed", final.get("error")
    assert len(asked) == 1 and asked[0]["fmt"] == "glb" and asked[0]["skeleton_standard"] == "unity"
    assert asked[0]["fps"] == 60 and len(asked[0]["motion_ids"]) == 1
