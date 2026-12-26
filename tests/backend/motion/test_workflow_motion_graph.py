"""The motion workflow that checks and delivers a clip: its input, what it decides about a fault, and whole runs through
the real runtime. The workshop's own code runs for real (retarget, clean, edit, pack, the measurements of the motion);
only what needs Blender, a model, a paid video or the pose model is replaced at its boundary."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import pytest
from engine_clips import STANDARD, engine_character, engine_clip
from motion_fixtures import track
from PIL import Image

from core_daemon import blender as blender_module
from core_daemon import ai, motion_edit, motion_engine, motion_export, motion_t2m, motion_tools, rig_linter
from core_daemon.ai.pictures import Film
from core_daemon.ai.work import Helper
from core_daemon.presets import store as preset_store
from core_daemon.store import Problem, ProductionError, Store
from core_daemon.workflow.graphs import motion as motion_graph
from core_daemon.workflow.motion_steps import steps
from core_daemon.workflow.runtime import WorkflowRuntime
from workflow_fixture import wait_for

DEFN = motion_graph.DEFINITION
FRAMES = 60


# ---------------------------------------------------------------- assets and the stand-in for Blender


def cast_clip(*, spike: bool = False) -> bytes:
    """Two seconds in which the right arm swings. With `spike` it flips for a single frame."""
    arm = [(-40 * i / FRAMES, 0, 30 * i / FRAMES) for i in range(FRAMES)]
    if spike:
        arm[20] = (150, 0, 0)
    return engine_clip("cast", frames=FRAMES, turns={"RightUpperArm": arm})


def fault(code: str, frames: list[int] | None = None) -> dict[str, Any]:
    return {"severity": "error", "code": code, "message": f"seen: {code}", "autoFixable": True, "frames": frames or []}


class FakeBlender:
    """Stands in for `blender.run_source`: renders coloured frames for the audit, names the faults it was given
    (one list per audit, the last one stays), and 'repairs' a rig by copying it."""

    def __init__(self) -> None:
        self.faults: list[list[dict[str, Any]]] = [[]]
        self.calls: list[str] = []

    def __call__(self, source: str, cfg: dict[str, Any], **kwargs: Any) -> str:
        script = {motion_tools._BLENDER_AUDIT_SCRIPT: "audit", rig_linter._BLENDER_DIAGNOSE_SCRIPT: "diagnose",
                  rig_linter._BLENDER_REPAIR_SCRIPT: "repair"}[source]
        self.calls.append(script)
        if script == "audit":
            out = Path(cfg["outDir"])
            out.mkdir(parents=True, exist_ok=True)
            frames = [int(round((FRAMES - 1) * i / (cfg["numFrames"] - 1))) for i in range(cfg["numFrames"])]
            for i, frame in enumerate(frames):
                for view, shade in (("front", 40), ("side", 160)):
                    Image.new("RGB", (60, 60), (shade + i * 5, 90, 120)).save(out / f"{view}_{i:02d}_f{frame:03d}.png")
            meta = {"ok": True, "startFrame": 0, "endFrame": FRAMES - 1, "sheetFrames": frames, "videoFrames": [],
                    "handFrames": [], "charHeight": 1.7}
            (out / "audit_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            return ""
        if script == "diagnose":
            issues = self.faults.pop(0) if len(self.faults) > 1 else self.faults[0]
            said = {"ok": True, "pass": not issues, "issues": issues}
        else:
            doc = motion_edit._load_glb(Path(cfg["glbPath"]))
            doc.gltf["asset"]["generator"] = "fake repair"
            Path(cfg["outPath"]).write_bytes(motion_edit._dump_glb(doc))
            said = {"ok": True, "cleanedVertices": 3}
        return "ASTUDIO_RESULT " + json.dumps(said)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("core_daemon.blender.executable", lambda store=None: Path("blender"))
        monkeypatch.setattr("core_daemon.blender.run_source", self)


@pytest.fixture
def blender(monkeypatch: pytest.MonkeyPatch) -> FakeBlender:
    fake = FakeBlender()
    fake.install(monkeypatch)
    return fake


@pytest.fixture
def store(tmp_path: Path):
    made = Store(tmp_path / "catalog")
    yield made
    WorkflowRuntime.for_store(made).close()


@pytest.fixture
def assets(store: Store) -> dict[str, str]:
    """The input of a run: a clip and the character it goes onto."""
    motion = store.import_bytes(cast_clip(), "wave.glb", source="motion", skeleton_standard=STANDARD)
    model = store.import_bytes(engine_character(a_pose=True), "hero.glb", source="local", skeleton_standard=STANDARD)
    return {"motionId": motion["id"], "modelId": model["id"]}


# ---------------------------------------------------------------- driving a run


def drive(store: Store, data: dict[str, Any], policy: dict[str, Any] | None = None,
          answer: Callable[[int], dict] = lambda nth: {"action": "approve"}) -> tuple[dict, list[dict]]:
    """Run to the end; the nth stop is answered with `answer(nth)`. Returns the run and its stops."""
    runtime = WorkflowRuntime.for_store(store)
    run_id = runtime.start("motion.standard", data, policy=policy or {"mode": "auto"})["run_id"]
    seen: list[dict] = []
    deadline = time.time() + 90
    while time.time() < deadline:
        run = runtime.records.run(run_id)
        if run["status"] in ("completed", "failed", "cancelled"):
            return run, seen
        # The question is recorded a moment before the run says that it waits.
        for item in runtime.records.pending_interrupts(run_id) if run["status"] == "waiting_human" else ():
            if item["interrupt_id"] not in {one["interrupt_id"] for one in seen}:
                seen.append(item)
                runtime.resume(run_id, {"interruptId": item["interrupt_id"], **answer(len(seen))}, "in_app")
        time.sleep(0.05)
    raise AssertionError(f"timeout in {run['status']}: {run.get('error')}")


def done(outcome: tuple[dict, list[dict]]) -> dict[str, Any]:
    """The digest of a run that reached its end."""
    assert outcome[0]["status"] == "completed", outcome[0].get("error")
    return outcome[0]["output"]["digest"]


def operations(store: Store, kind: str) -> list[dict]:
    """The recorded operations of one kind in the library, oldest first."""
    with store.connect() as db:
        rows = [json.loads(r["operation"]) for r in db.execute("SELECT operation FROM revisions ORDER BY created")]
    return [row for row in rows if row.get("kind") == kind]


def animations(store: Store, asset_id: str):
    doc = motion_edit._load_glb(store.asset_path(asset_id))
    return doc, [animation["name"] for animation in doc.gltf.get("animations") or []]


# ---------------------------------------------------------------- input


def test_the_input_is_completed(store, assets, tmp_path, blender):
    ready = DEFN.prepare(store, {**assets, "name": " hi "})
    assert (ready["source"], ready["modelId"], ready["name"]) == ("motion", assets["modelId"], "hi")
    assert (ready["retarget"], ready["clips"], ready["export"]) == ({}, [], None)
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"x")
    for given, source in (({"prompt": " wave and then bow "}, "text"), ({"presetId": "walk"}, "preset"),
                          ({"videoPath": str(video)}, "video"), ({"videoPrompt": "a bow"}, "generated_video")):
        ready = DEFN.prepare(store, {**given, "mannequin": "male"})
        assert ready["source"] == source and ready["modelId"] is None


@pytest.mark.parametrize("bad", [
    {"motionId": None},
    {"prompt": "wave"},
    {"motionId": "nope"},
    {"modelId": "nope"},
    {"motionId": None, "videoPath": "missing.mp4"},
    {"motionId": None, "videoPrompt": "a bow", "seconds": 5},
    {"mannequin": "robot"},
    {"provider": "magic"},
    {"retarget": {"speedy": True}},
    {"clips": [{"name": "x"}]},
    {"clips": [{"presetId": "walk_cycle"}]},
    {"clips": [{"presetId": "walk_cycle", "role": "sprint"}]},
    {"export": {"format": "mp3"}},
    {"export": {"format": "glb", "rootMotionMode": "sideways"}},
    {"export": {"format": "glb", "fps": "fast"}},
    {"export": {"format": "glb", "modelId": "nope"}},
], ids=str)
def test_input_that_cannot_be_used_is_refused_before_the_run(store, assets, bad, blender):
    with pytest.raises(Problem) as err:
        DEFN.prepare(store, {**assets, **bad})
    assert (err.value.status, err.value.code) == (422, "WORKFLOW_BAD_INPUT")


def test_what_the_audit_needs_is_asked_for_before_a_clip_is_made(store, assets, tmp_path, blender, monkeypatch):
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"x")
    alone = [{"motionId": assets["motionId"]}, {"prompt": "wave"}, {"presetId": "walk_cycle"}, {"videoPath": str(video)}, {"videoPrompt": "a bow"}]
    for given in alone:
        with pytest.raises(Problem) as err:
            DEFN.prepare(store, given)
        assert (err.value.status, err.value.code) == (422, "MANNEQUIN_REQUIRED")
        assert DEFN.prepare(store, {**given, "mannequin": "female"})
    # A clip that brings its own body is shown on that one.
    assert DEFN.prepare(store, {"motionId": assets["modelId"]})["mannequin"] is None

    def missing(store=None):
        raise blender_module.NotInstalled("no Blender here")

    monkeypatch.setattr("core_daemon.blender.executable", missing)
    with pytest.raises(Problem, match="no Blender here"):
        DEFN.prepare(store, assets)


# ---------------------------------------------------------------- what is done about a fault


@pytest.mark.parametrize("codes, more, plan", [
    (["GROUND_PENETRATION"], {}, {"clean": True}),
    (["GROUND_PENETRATION"], {"cleanedAgain": True}, None),  # what one cleaning left, a second one leaves too
    (["SKIRT_ARM_WEIGHT_BLEED", "FOOT_SKATING"], {}, {"repair": True, "clean": True}),
    # An option of the retarget is an answer only while it is off.
    (["WEAPON_TORSO_CLIP"], {"retarget": {"antiClip": False}}, {"retarget": {"antiClip": True}}),
    (["WEAPON_TORSO_CLIP"], {}, None),
    (["SKIRT_ARM_WEIGHT_BLEED"], {"repaired": True}, None),
    (["SKIRT_ARM_WEIGHT_BLEED"], {"modelId": None}, None),
    (["NO_ARMATURE"], {}, None),
])
def test_a_fault_is_sent_back_only_to_a_step_that_answers_it(codes, more, plan):
    state = {"audit": {"pass": False, "issues": [fault(code) for code in codes], "frames": []}, "modelId": "m1", **more}
    alone = steps.judge_audit(state)
    offered = "revise" in [option["action"] for option in steps.review_audit(state)["options"]]
    if plan:
        assert alone["action"] == "revise" and alone["formValues"] == {"fix": plan} and offered
        assert steps.judge_audit({**state, "round": 2}) == {"action": "approve"}  # out of rounds
    else:
        assert alone == {"action": "approve"} and not offered


def test_rework_without_anything_to_do_is_refused_and_the_run_keeps_waiting(store, assets, blender):
    with pytest.raises(Problem) as err:
        drive(store, assets, {"mode": "key"}, lambda nth: {"action": "revise", "note": "nicer"})
    assert (err.value.status, err.value.code) == (422, "WORKFLOW_BAD_DECISION")
    runtime = WorkflowRuntime.for_store(store)
    run, = runtime.records.runs()
    wait_for(lambda: runtime.records.run(run["run_id"])["status"] == "waiting_human", 10)  # the question is there a moment before
    assert len(runtime.records.pending_interrupts(run["run_id"])) == 1


# ---------------------------------------------------------------- whole runs


def test_an_unattended_run_ends_in_a_packed_asset_without_stopping(store, assets, blender, monkeypatch):
    monkeypatch.setattr(motion_export, "export_motion_package", lambda *a, **k: pytest.fail("nobody asked for a package"))
    run, seen = drive(store, assets)
    digest = done((run, seen))
    assert seen == [] and blender.calls == ["audit", "diagnose"]
    assert digest["passed"] is True and digest["issues"] == []
    name = store.asset(digest["assetId"])["name"]
    assert name.endswith("_multiclip.glb") and digest["summary"] == f"{name} 已入库"
    assert len(animations(store, digest["assetId"])[1]) == 1
    onto, = operations(store, "motion_retarget")
    assert (onto["alignRestPose"], onto["groundFeet"], onto["loopBlendFrames"]) == (True, True, 0)


@pytest.mark.parametrize("mode, stops", [
    ("key", {"audit": "gallery_review"}),
    ("every", {"retarget": "viewport_review", "audit": "gallery_review", "pack": "viewport_review"}),
])
def test_an_attended_run_stops_to_be_looked_at(store, assets, blender, mode, stops):
    run, seen = drive(store, assets, {"mode": mode})
    assert done((run, seen))["assetId"]
    assert {item["node_id"]: item["payload"]["kind"] for item in seen} == stops and len(seen) == len(stops)
    review = next(item["payload"] for item in seen if item["node_id"] == "audit")
    first = review["items"][0]
    assert len(review["items"]) == 12 and first["id"] == "f00" and first["meta"]["views"] == ["front34", "side"]
    with Image.open(first["imagePath"]) as image:
        assert image.width == 2 * image.height  # front and side side by side


def test_notes_and_marked_frames_come_back_and_the_rounds_are_capped(store, assets, blender):
    blender.faults = [[fault("GROUND_PENETRATION", [27])]]
    run, seen = drive(store, assets, {"mode": "key", "maxRework": 2},
                      lambda nth: {"action": "revise", "itemDecisions": {"f05": {"note": f"left foot sinks {nth}"}},
                                   "formValues": {"fix": {"clean": True}}})
    # Two reworks, then the third ask is out of rounds: the result is delivered as it is.
    assert [item["node_id"] for item in seen] == ["audit"] * 3 and blender.calls.count("audit") == 3
    assert len(operations(store, "motion_clean")) == 2
    # Cleaning is offered once; after that only who asks for it by name gets it.
    assert ["revise" in [option["action"] for option in item["payload"]["options"]] for item in seen] == [True, False, False]
    items = seen[0]["payload"]["items"]
    assert [item["id"] for item in items if item["status"] == "warning"] == ["f05"]  # frame 27 of 0..59 is the 6th tile
    assert items[5]["meta"]["issues"] == ["GROUND_PENETRATION"] and "seen: GROUND_PENETRATION" in seen[0]["payload"]["summary"]
    assert seen[1]["payload"]["items"][5]["meta"]["note"] == "left foot sinks 1"
    digest = done((run, seen))
    assert digest["passed"] is False and digest["assetId"] and digest["summary"].endswith("（审片未达标）")
    doubts = [doubt["what"] for doubt in WorkflowRuntime.for_store(store).records.doubts(run["run_id"])]
    assert any("seen: GROUND_PENETRATION" in what for what in doubts) and any("left foot sinks 2" in what for what in doubts)


def test_an_unattended_run_repairs_the_character_and_cleans_the_clip(store, assets, blender):
    blender.faults = [[fault("SKIRT_ARM_WEIGHT_BLEED")], []]
    jerky = store.import_bytes(cast_clip(spike=True), "jerky.glb", source="motion", skeleton_standard=STANDARD)["id"]
    run, seen = drive(store, {**assets, "motionId": jerky})
    digest = done((run, seen))
    assert seen == [] and digest["passed"] is True and digest["issues"] == []
    assert blender.calls == ["audit", "diagnose", "repair", "audit", "diagnose"]
    repaired, = [row["id"] for row in store.list_assets() if row["name"] == "hero_repaired.glb"]
    assert len(operations(store, "rig_repair")) == 1
    cleaned, = operations(store, "motion_clean")
    assert cleaned["parentId"] == jerky and cleaned["spikesFixed"] >= 1
    # What was audited again is the clean clip on the repaired character.
    first, second = operations(store, "motion_retarget")
    assert (first["motionId"], first["modelId"]) == (jerky, assets["modelId"])
    assert second["motionId"] != jerky and second["modelId"] == repaired


def test_a_person_can_send_a_frame_back_to_an_edit(store, assets, blender):
    edit = {"joint": "RightUpperArm", "frame": 12, "rotation": [10.0, 0.0, 0.0]}
    run, seen = drive(store, assets, {"mode": "key"}, lambda nth: {
        "action": "revise", "note": "arm goes through the body", "formValues": {"fix": {"edit": edit}}} if nth == 1 else {"action": "approve"})
    digest = done((run, seen))
    assert [item["node_id"] for item in seen] == ["audit", "audit"]
    edited, = operations(store, "motion_edit")
    assert (edited["params"]["joint"], edited["params"]["frame"]) == ("RightUpperArm", 12)
    # The retarget after the edit used the edited clip, not the original one.
    before, after = [op["motionId"] for op in operations(store, "motion_retarget")]
    assert before == assets["motionId"] != after
    assert len(animations(store, digest["assetId"])[1]) == 1


def test_an_edit_that_lacks_something_is_asked_for_again_and_says_what(store, assets, blender):
    lacking = {"action": "revise", "formValues": {"fix": {"edit": {"joint": "RightUpperArm"}}}}
    run, seen = drive(store, assets, {"mode": "key"}, lambda nth: lacking if nth == 1 else {"action": "approve"})
    done((run, seen))
    assert [item["node_id"] for item in seen] == ["audit", "audit"]
    assert "problem" not in seen[0]["payload"] and "rotation" in seen[1]["payload"]["problem"]
    assert operations(store, "motion_edit") == []


def test_without_a_character_the_clip_is_shown_on_the_body_that_was_named_and_delivered_as_it_is(store, assets, blender):
    alone = {"motionId": assets["motionId"], "mannequin": "female"}
    assert done(drive(store, alone))["assetId"] == assets["motionId"]
    assert operations(store, "motion_retarget") == []


def test_a_health_check_that_broke_down_is_no_verdict_and_the_pictures_are_kept(store, assets, blender, monkeypatch):
    check, broken = rig_linter.diagnose_asset, [ProductionError("Blender broke down")]

    def diagnose(*args, **options):
        if broken:
            raise broken.pop()
        return check(*args, **options)

    monkeypatch.setattr(rig_linter, "diagnose_asset", diagnose)
    run, _ = drive(store, assets)
    assert run["status"] == "failed" and "Blender broke down" in run["error"] and blender.calls == ["audit"]
    runtime = WorkflowRuntime.for_store(store)
    runtime.recover(run["run_id"])
    while (run := runtime.records.run(run["run_id"]))["status"] not in ("completed", "failed"):
        time.sleep(0.05)
    assert done((run, []))["passed"] is True and blender.calls == ["audit", "diagnose"]


def test_more_clips_are_packed_with_the_first_one(store, assets, blender):
    name = store.asset(assets["motionId"])["name"]
    clips = [{"name": name, "assetId": assets["motionId"]}, {"name": Path(name).stem, "assetId": assets["motionId"]},
             {"name": "Fall", "presetId": "death_collapse"}, {"name": "Walk", "presetId": "walk_cycle"}]
    digest = done(drive(store, {**assets, "packName": "set.glb", "clips": clips}))
    assert store.asset(digest["assetId"])["name"] == "set.glb"
    doc, names = animations(store, digest["assetId"])
    assert names == [f"{name} 2", name, Path(name).stem, "Fall", "Walk"]  # the new motion gives way to a name that is taken

    def ends(clip):
        hips = track(doc, "Hips", "rotation", names.index(clip))
        return abs(hips[0] @ hips[-1])

    # Only a clip that repeats is led back to its start: whoever falls stays down.
    assert ends("Walk") > 0.9999 and ends("Fall") < 0.9


def test_a_package_is_exported_when_asked_for(store, assets, blender, monkeypatch):
    asked: list[dict[str, Any]] = []
    monkeypatch.setattr(motion_export, "export_motion_package", lambda st, **kwargs: asked.append(kwargs) or {"ok": True, "files": ["pkg.glb"]})
    done(drive(store, {**assets, "export": {"format": "glb", "skeletonStandard": "unity", "fps": 60}}))
    given, = asked
    assert (given["fmt"], given["skeleton_standard"], given["fps"]) == ("glb", "unity", 60)
    motion, = given["motion_ids"]
    assert store.history(motion)[0]["operation"]["kind"] == "motion_retarget"


# ---------------------------------------------------------------- the other ways to get a clip


def test_a_sentence_goes_once_and_unchanged_to_the_chosen_source(store, assets, blender, monkeypatch):
    asked: list[tuple[str, str]] = []

    def generate(request, *, provider, store):
        asked.append((request.prompt, provider))
        return motion_t2m.T2MResult(glb_bytes=cast_clip(), name="made", provider=provider, skeleton_standard=STANDARD, motion_category="interact")

    monkeypatch.setattr(motion_t2m, "generate_text_motion", generate)
    done(drive(store, {"prompt": "wave then bow", "provider": "local_neural", "modelId": assets["modelId"]}))
    assert asked == [("wave then bow", "local_neural")]
    made, = operations(store, "motion_text")
    assert (made["prompt"], made["provider"]) == ("wave then bow", "local_neural")
    onto, = operations(store, "motion_retarget")
    assert store.asset(onto["motionId"])["motionCategory"] == "interact"


def test_a_preset_is_used_only_if_the_account_may(store, assets, blender, monkeypatch):
    done(drive(store, {"presetId": "walk_cycle", "modelId": assets["modelId"]}))
    assert [op["presetId"] for op in operations(store, "cc0_preset")] == ["walk_cycle"]

    def not_yours(asset: str):
        raise Problem(403, f"not yours: {asset}")

    monkeypatch.setattr(preset_store, "check", not_yours)
    refused, _ = drive(store, {"presetId": "punch_jab", "modelId": assets["modelId"]})
    assert refused["status"] == "failed" and "not yours: motion.punch_jab" in refused["error"]
    assert len(operations(store, "cc0_preset")) == 1


@pytest.mark.parametrize("generated", [False, True], ids=["own-video", "generated-video"])
def test_the_motion_of_a_video_is_cleaned_before_it_is_used(store, assets, blender, monkeypatch, tmp_path, generated):
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"not really a video")
    asked: list[tuple[str, int, str]] = []

    def generate(ctx, prompt, *, seconds, task, references):
        assert references == []
        asked.append((prompt, seconds, task))
        return Film(video, Helper("channel", "google_flow", "Google Flow", "m"), {"provider": "google_flow", "seconds": seconds})

    # The person sinks into the ground, and the arm flips for one frame.
    arm = [(115 if i == 10 else 0, 0, 0) for i in range(24)]
    recorded = engine_clip(frames=24, hips=[(0, -0.08, 0)] * 24, turns={"RightUpperArm": arm})
    monkeypatch.setattr(ai, "film", generate)
    monkeypatch.setattr(motion_engine, "video_motion_glb", lambda path, foot_lock=True: recorded)
    given = {"videoPrompt": "a knight thrusts forward", "seconds": 6} if generated else {"videoPath": str(video), "name": "thrust"}
    done(drive(store, {**given, "modelId": assets["modelId"]}))
    if generated:
        (prompt, seconds, task), = asked  # paid for once
        assert prompt.endswith("a knight thrusts forward") and (seconds, task) == (6, "motion-reference")
    else:
        assert asked == []
    read, = operations(store, "motion_video")
    assert read["originalFilename"] == "ref.mp4" and read["inputSha256"]
    cleaned, = operations(store, "motion_clean")
    assert cleaned["spikesFixed"] >= 1
    for measure in ("maxGroundPenetrationMeters", "maxAngularVelocityDegPerSec"):
        assert cleaned["after"][measure] < cleaned["before"][measure]
