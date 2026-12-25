"""The motion workshop's input box on the real runtime and checkpoints: solver, measurements, pictures and library are
real; the model that designs and the reading of videos are fakes."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pytest
from motion_designs import design, from_clip

from core_daemon import const, designing, motion_doc, motion_engine, motion_layer, motion_library, motion_mocap, production
from core_daemon.motion_design import make
from core_daemon.motion_design import design as planning
from core_daemon.motion_design.rig import FPS, STANDARD, Motion, read_clip, write_clip
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, registry
from core_daemon.workflow.graphs import motion_design as graph
from core_daemon.workflow.motion_steps import design_steps as steps
from core_daemon.workflow.runtime import WorkflowRuntime

MANNEQUIN = Path(__file__).resolve().parents[2] / "bridges/mannequins/female_mannequin.glb"
REACHING = {"seconds": 1.0, "loop": False, "beats": [{"t": 0, "name": "reach", "shows": "an arm stretched out"}],
            "leftHand": [{"t": 0, "in": "world", "at": [2.0, 1.2, 0.5]}, {"t": 1, "in": "world", "at": [2.0, 1.2, 0.5]}]}


def leaning(degrees=8.0):
    return from_clip("casual_idle_breath", 0.8, chest=[{"t": 0, "turn": [degrees, 0, 0]}, {"t": 0.8, "turn": [degrees, 0, 0]}])


class Model:
    def __init__(self):
        self.answers, self.questions, self.sheets = [], [], []

    def __call__(self, ctx, instruction, **options):
        self.questions.append(instruction)
        self.sheets.append(options["files"].get("study.png"))
        given = self.answers.pop(0) if self.answers else planning.KEEP
        return copy.deepcopy(given if given == planning.KEEP or "design" in given else {"title": "A title", "category": "combat", "design": given})

    def task(self, i):
        return json.loads(self.questions[i].splitlines()[-1])


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studio")


@pytest.fixture
def model(monkeypatch):
    fake = Model()
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(designing, "ask_once", fake)
    return fake


@pytest.fixture
def runtime(store, model):
    registry.load_builtin()
    runtime = WorkflowRuntime.for_store(store)
    yield runtime
    runtime.close()


def drive(runtime, workflow, given, decide=None, mode="auto", timeout=240):
    """Runs to the end; `decide` answers every question (approve without it)."""
    run_id = runtime.start(workflow, given, policy={"mode": mode})["run_id"]
    asked, end = [], time.monotonic() + timeout
    while time.monotonic() < end:
        run = runtime.records.run(run_id)
        if run["status"] in ("completed", "failed", "cancelled"):
            return run, asked
        for item in runtime.records.pending_interrupts(run_id):
            asked.append(item["payload"])
            answer = decide(item["payload"]) if decide else {"action": "approve"}
            runtime.resume(run_id, {"interruptId": item["interrupt_id"], **answer}, "in_app")
        time.sleep(0.03)
    raise AssertionError(f"still {runtime.records.run(run_id)['status']}")


def state_of(runtime, run):
    return runtime._graph(run).get_state(runtime._config(run["run_id"])).values


def delivered(store, run):
    assert run["status"] == "completed", run["error"]
    return store.asset(run["output"]["digest"]["assetId"])


def staged(store, name, data):
    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    return str(folder / name)


# ------------------------------------------------------------------------------------------------------- structure
def test_the_input_box_designs_and_the_tools_are_a_choice():
    registry.load_builtin()
    assert [(d.id, d.default) for d in registry.of("motion", "prompt")] == [("motion.make", True), ("motion.tools", False)]
    assert [(d.id, d.default) for d in registry.of("motion", "edit")] == [("motion.edit", True), ("motion.tools_edit", False)]
    for ident in ("motion.make", "motion.edit"):
        defn = registry.get(ident)
        main = defn.graphs["main"]
        gates.build(main, defn).compile()
        ids = [spec.id for spec in main.nodes]
        assert all(t is None or t in ids for spec in main.nodes for t in (*spec.routes, spec.next))
        assert [spec.id for spec in main.nodes if spec.by == "ai"] == ["design"] and defn.key_stops == {"confirm"}


def test_bad_input_is_refused_before_anything_starts(store, model):
    good = {"prompt": "x"}
    for edit, bad in ((False, {}), (False, {"prompt": " "}), (False, {**good, "style": "heavy"}), (False, {**good, "context": {"assetId": "a"}}),
                      (False, {**good, "design": design("walk")}), (False, {**good, "name": "n", "design": {"seconds": 1}}),
                      (True, good), (True, {**good, "context": {"assetId": "", "currentTime": 1}})):
        with pytest.raises(Problem) as err:
            graph.prepare(edit, store, bad)
        assert err.value.status == 422 and err.value.code == "WORKFLOW_BAD_INPUT", bad
    with pytest.raises(Problem) as err:
        graph.prepare(True, store, {**good, "context": {"assetId": "nobody"}})
    assert err.value.status == 404 and not model.questions


# ------------------------------------------------------------------------------------------------------- something new
def test_a_new_motion_is_designed_looked_at_once_and_delivered(runtime, store, model):
    model.answers = [leaning(), leaning(12)]
    run, asked = drive(runtime, "motion.make", {"prompt": "stand and lean"})
    record = delivered(store, run)
    assert not asked and len(model.questions) == 2
    first, second = model.task(0), model.task(1)
    assert "currentDesign" not in first and not model.sheets[0] and second["currentDesign"] == leaning() and second["change"] == steps.LOOK
    assert model.sheets[1] and all(label.startswith("CURRENT at") for label in second["pictures"])
    kept = make.of_asset(store, record["id"])
    assert kept["design"] == leaning(12) and kept["prompt"] == "stand and lean" and record["skeletonStandard"] == STANDARD
    assert record["motionCategory"] == "combat" and record["name"] == "A title.glb"
    assert read_clip(store.read_asset_bytes(record["id"])).frames == 25


def test_a_person_sees_it_move_and_can_send_it_back(runtime, store, model):
    model.answers = [leaning(), planning.KEEP, leaning(20)]
    answers = iter([{"action": "revise", "note": "lean further"}, {"action": "approve"}])
    run, asked = drive(runtime, "motion.make", {"prompt": "stand and lean"}, lambda request: next(answers), mode="key")
    assert make.of_asset(store, delivered(store, run)["id"])["design"] == leaning(20)
    assert [item["id"] for item in asked[0]["items"]] == ["motion", "moments"]
    assert [item["id"] for item in asked[1]["items"]] == ["motion", "before", "moments"]
    assert all((store.root / "workflow_runs" / run["run_id"] / item["imageUrl"]).is_file() for request in asked for item in request["items"])
    # What a person asked for is not looked at again when nothing is measured as wrong.
    assert len(model.questions) == 3 and model.task(2)["change"] == "lean further" and model.task(2)["currentDesign"] == leaning()


def test_without_a_person_what_stays_wrong_is_kept_as_a_doubt(runtime, store, model):
    model.answers = [REACHING] * 5
    run, _ = drive(runtime, "motion.make", {"prompt": "reach"})
    delivered(store, run)
    assert len(model.questions) == 3  # designed, looked at, and once more because the arm is still too short
    assert any("leftHand" in what for what in model.task(1)["measuredProblems"])
    doubts = runtime.detail(run["run_id"])["doubts"]
    assert doubts and doubts[0]["componentId"] == "leftHand" and run["output"]["digest"]["issues"]


def test_an_answer_with_a_wrong_kind_of_value_goes_back_to_the_model(runtime, store, model):
    null = {**leaning(), "rightHand": [{"t": 0, "in": "chest", "at": [-0.2, -0.2, 0.3], "elbow": None}]}
    lists = {**leaning(), "clips": [{**leaning()["clips"][0], "clip": ["casual_idle_breath"]}], "leftFoot": [{"type": ["stand"], "from": 0, "to": 0.8, "at": [0.1, 0, 0]}]}
    model.answers = [null, lists, leaning()]
    run, _ = drive(runtime, "motion.make", {"prompt": "x"})
    assert make.of_asset(store, delivered(store, run)["id"])["design"] == leaning()
    assert "rightHand[0].elbow" in model.questions[1] and all(place in model.questions[2] for place in ("clips[0].clip", "leftFoot[0].type"))


def test_a_design_that_never_fits_the_format_fails_the_run(runtime, store, model):
    model.answers = [{"seconds": 1}] * 9
    run, _ = drive(runtime, "motion.make", {"prompt": "x"})
    assert run["status"] == "failed" and "不符合格式" in run["error"] and len(model.questions) == 3
    assert not [row for row in store.list_assets() if row.get("source") == "motion"]


def test_a_given_design_needs_no_model(runtime, store, model):
    run, _ = drive(runtime, "motion.make", {"prompt": "x", "name": "Mine", "design": leaning()})
    assert make.of_asset(store, delivered(store, run)["id"])["design"] == leaning() and not model.questions


def test_a_character_gets_the_motion_itself(runtime, store, model):
    body = store.import_bytes(MANNEQUIN.read_bytes(), "hero.glb", source="local", skeleton_standard="assetstudio_mannequin")
    model.answers = [leaning()]
    run, _ = drive(runtime, "motion.make", {"prompt": "x", "context": {"targetModelId": body["id"]}})
    record = delivered(store, run)
    assert record["category"] == "character_anim" and record["skeletonStandard"] == "assetstudio_mannequin"
    assert make.of_asset(store, record["id"])["modelId"] == body["id"] and record["name"].startswith("hero_")
    # A change stays on the character and goes on from the design.
    model.answers = [leaning(3)]
    run, _ = drive(runtime, "motion.edit", {"prompt": "less", "context": {"assetId": record["id"]}})
    again = delivered(store, run)
    assert again["category"] == "character_anim" and make.of_asset(store, again["id"])["design"] == leaning(3)


# ------------------------------------------------------------------------------------------------------- a change
def test_a_designed_motion_is_changed_in_its_design(runtime, store, model):
    model.answers = [leaning()]
    first = delivered(store, drive(runtime, "motion.make", {"prompt": "stand and lean"})[0])
    model.answers, model.questions = [leaning(30)], []
    run, _ = drive(runtime, "motion.edit", {"prompt": "lean much further", "context": {
        "assetId": first["id"], "assetName": "x", "currentFrame": 6, "currentTime": 0.2, "totalFrames": 24, "selectedBone": "Spine2"}})
    record, task = delivered(store, run), model.task(0)
    assert task["currentDesign"] == leaning() and task["request"] == "stand and lean"
    assert task["change"] == "lean much further" and all(seen in task["about"] for seen in ("0.2", "Spine2"))
    kept = make.of_asset(store, record["id"])
    assert kept["design"] == leaning(30) and kept["title"] == "A title" and kept["prompt"] == "stand and lean"


def test_a_recorded_motion_is_the_clip_its_change_starts_from(runtime, store, model):
    data = motion_library.load_preset_glb_bytes("punch_jab")
    given = store.import_bytes(data, "jab.glb", source="motion", skeleton_standard=STANDARD, motion_category="combat")
    changed = from_clip("current", 0.6, chest=[{"t": 0, "turn": [5, 0, 0]}, {"t": 0.6, "turn": [5, 0, 0]}])
    model.answers = [changed]
    words = "bend over. " * 181  # just short enough to be accepted
    run, _ = drive(runtime, "motion.edit", {"prompt": words, "context": {"assetId": given["id"], "currentTime": 0.4, "selectedBone": "Spine1"}})
    record = delivered(store, run)
    kept = make.of_asset(store, record["id"])
    assert kept["clips"] == {"current": {"assetId": given["id"]}} and record["name"] == "jab.glb" and not run["output"]["digest"]["notices"]
    assert "current" in model.task(0)["clips"] and model.sheets[0] and len(model.questions) == 2
    # The words are the person's alone; what they refer to is said beside them, also when the model looks at its design.
    assert kept["prompt"] == words.strip()
    for task in (model.task(0), model.task(1)):
        assert task["request"] == words.strip() and all(seen in task["about"] for seen in ("`current`", "0.4", "Spine1"))
    # The next change still finds the recorded motion under its design.
    model.answers = [{**changed, "seconds": 0.5, "chest": [{"t": 0, "turn": [9, 0, 0]}], "clips": [{**changed["clips"][0], "to": 0.5}]}]
    run, _ = drive(runtime, "motion.edit", {"prompt": "more", "context": {"assetId": record["id"]}})
    assert make.of_asset(store, delivered(store, run)["id"])["clips"] == {"current": {"assetId": given["id"]}}
    assert model.task(2)["change"] == "more" and "about" not in model.task(2)


@pytest.mark.parametrize("made", [True, False], ids=["designed", "recorded"])
def test_poses_set_by_hand_lie_on_the_new_design(runtime, store, model, made):
    if made:
        model.answers = [leaning()]
        start = delivered(store, drive(runtime, "motion.make", {"prompt": "stand and lean"})[0])["id"]
    else:
        start = store.import_bytes(motion_library.load_preset_glb_bytes("punch_jab"), "jab.glb", source="motion", skeleton_standard=STANDARD)["id"]
    keyed = motion_layer.commit(store, motion_doc.MotionDocumentModel(assetId=start, overrides=[
        {"frame": 4, "bone": "left_upper_arm", "rotation": [0.6, 0, 0, 0.8]}, {"frame": 20, "bone": "head", "rotation": [0, 0.6, 0, 0.8]}]))["id"]
    changed = from_clip("casual_idle_breath", 0.5, chest=[{"t": 0, "turn": [25, 0, 0]}])
    model.answers, model.questions = [changed], []
    run, asked = drive(runtime, "motion.edit", {"prompt": "bend over, and shorter", "context": {"assetId": keyed}}, mode="key")
    # The model is told what it sees that is not in its design, and starts from the motion without it.
    task = model.task(0)
    assert "left_upper_arm at 0.13 s" in task["about"] and "head at 0.67 s" in task["about"]
    assert task["currentDesign"] == leaning() if made else state_of(runtime, run)["sources"] == {"current": {"assetId": start}}
    # The person hears before agreeing which key has no place any more, and it is said in the result.
    left = [note for note in asked[-1]["data"]["notes"] if "20" in note]
    assert len(left) == 1 and "4" not in left[0].replace("第 20 帧", "") and left[0] in run["output"]["digest"]["notices"]
    record = delivered(store, run)
    doc = motion_layer.document(store, record["id"], 0)
    assert [(key.bone, key.frame) for key in doc.overrides] == [("left_upper_arm", 4)] and make.of_asset(store, record["id"])["design"] == changed
    assert np.allclose(doc.overrides[0].rotation, [0.6, 0, 0, 0.8], atol=1e-4) and len(motion_layer.document(store, keyed, 0).overrides) == 2


@pytest.mark.parametrize("filmed", (False, True))
def test_a_recording_longer_than_a_design_can_be_is_said_before_anyone_agrees(runtime, store, model, tmp_path, monkeypatch, filmed):
    monkeypatch.setitem(const.ENTRIES["size.motion"], "value", 20 / 60)
    clip = read_clip(motion_library.load_preset_glb_bytes("casual_idle_breath"))
    frames = np.minimum(np.arange(25 * FPS + 1), clip.frames - 1)
    data = write_clip(Motion({name: turn[frames] for name, turn in clip.turns.items()}, clip.hips[frames]), "long")

    def record(name):
        return store.import_bytes(data, name, source="motion", skeleton_standard=STANDARD, motion_category="interact")

    if filmed:
        monkeypatch.setattr(production, "import_video_motion", lambda store, video, *, name, foot_lock: record(f"{name}.glb"))
        attached = {"path": staged(store, "clip.mp4", film(tmp_path)), "name": "long.mp4", "kind": "video"}
        given = "motion.make", {"prompt": "like this", "attachments": [attached]}
    else:
        given = "motion.edit", {"prompt": "calmer", "context": {"assetId": record("long.glb")["id"]}}
    model.answers = [from_clip("video1" if filmed else "current", 2.0)]
    run, asked = drive(runtime, *given, mode="key")
    delivered(store, run)
    said = asked[0]["data"]["notes"]
    assert len(said) == 1 and all(part in said[0] for part in ("long", "25", "20")) and run["output"]["digest"]["notices"] == said


# ------------------------------------------------------------------------------------------------------- videos
def film(tmp_path):
    import cv2
    import numpy as np

    video = cv2.VideoWriter(str(tmp_path / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(20):
        video.write(np.full((48, 64, 3), i * 6, np.uint8))
    video.release()
    return (tmp_path / "clip.mp4").read_bytes()


def test_the_movement_in_a_video_becomes_a_clip(runtime, store, model, tmp_path, monkeypatch):
    path = staged(store, "clip.mp4", film(tmp_path))

    def read(store, video, *, name, foot_lock):
        return store.import_bytes(motion_library.load_preset_glb_bytes("punch_jab"), f"{name}.glb", source="motion", skeleton_standard=STANDARD)

    monkeypatch.setattr(production, "import_video_motion", read)
    model.answers = [from_clip("video1", 0.6)]
    run, _ = drive(runtime, "motion.make", {"prompt": "", "attachments": [{"path": path, "name": "clip.mp4", "kind": "video"}]})
    kept = make.of_asset(store, delivered(store, run)["id"])
    assert "video1" in model.task(0)["clips"] and "REFERENCE at 0 s" in model.task(0)["pictures"]
    assert list(kept["clips"]) == ["video1"] and "assetId" in kept["clips"]["video1"]


LOOK_AT_THE_VIDEO = "请检查视频清晰度与人物可见性"


@pytest.mark.parametrize("why, advice", [(motion_engine.InsufficientPoseError("no person in it", {}), True), (motion_mocap.Unreadable("no person in it"), True),
                                         (motion_mocap.NotSetUp("no person in it", backend="gvhmr"), False)],
                         ids=["no person", "no video", "nothing to read it with"])
def test_a_video_without_a_readable_person_is_still_a_reference_and_said_so(runtime, store, model, tmp_path, monkeypatch, why, advice):
    path = staged(store, "clip.mp4", film(tmp_path))
    monkeypatch.setattr(motion_engine, "video_motion_glb", lambda *args, **options: (_ for _ in ()).throw(why))
    model.answers = [leaning()]
    run, _ = drive(runtime, "motion.make", {"prompt": "like this", "attachments": [{"path": path, "name": "clip.mp4", "kind": "video"}]})
    delivered(store, run)
    assert "video1" not in model.task(0)["clips"] and "REFERENCE at 0 s" in model.task(0)["pictures"]
    assert [LOOK_AT_THE_VIDEO in note for note in run["output"]["digest"]["notices"] if "no person in it" in note] == [advice]
    assert set(state_of(runtime, run)) <= set(steps.DesignState.__annotations__)


@pytest.mark.parametrize("why", [motion_mocap.MocapBackendError("it broke down", backend="gvhmr", status_code=502), MemoryError("it broke down"),
                                 ValueError("it broke down"), OSError("it broke down")], ids=["the program", "no memory", "a fault of the code", "a file"])
def test_a_capture_that_broke_down_says_nothing_about_the_video(runtime, store, model, tmp_path, monkeypatch, why):
    """The step fails, and going on reads the video once more."""
    path, tries = staged(store, "clip.mp4", film(tmp_path)), []

    def read(*args, **options):
        tries.append(1)
        if len(tries) == 1:
            raise why
        return motion_library.load_preset_glb_bytes("punch_jab")

    monkeypatch.setattr(motion_engine, "video_motion_glb", read)
    monkeypatch.setattr(motion_engine.motion_quality, "quality_summary", lambda data: {})
    model.answers = [from_clip("video1", 0.6)]
    run, _ = drive(runtime, "motion.make", {"prompt": "like this", "attachments": [{"path": path, "name": "clip.mp4", "kind": "video"}]})
    assert run["status"] == "failed" and not model.questions
    assert ("内存不够" if isinstance(why, MemoryError) else "it broke down") in run["error"] and LOOK_AT_THE_VIDEO not in run["error"]
    runtime.recover(run["run_id"])
    end = time.monotonic() + 60
    while (run := runtime.records.run(run["run_id"]))["status"] != "completed" and time.monotonic() < end:
        time.sleep(0.05)
    assert "assetId" in make.of_asset(store, delivered(store, run)["id"])["clips"]["video1"] and len(tries) == 2
