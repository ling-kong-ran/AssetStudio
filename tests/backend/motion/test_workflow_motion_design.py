"""The motion workshop's input box on the real runtime and checkpoints: solver, measurements and library are real; the
model that designs, the reading of videos and the drawing of the body are fakes."""

from __future__ import annotations

import copy
import hashlib
import json
import time

import numpy as np
import pytest
from asked_pictures import marks
from limits_fixture import changed as changed_limits
from motion_designs import design, from_clip, plain_pictures
from places import ROOT

from core_daemon import ai, const, designing, motion_doc, motion_engine, motion_layer, motion_library, motion_mocap, production
from core_daemon.motion_design import limit, make
from core_daemon.motion_design import design as planning
from core_daemon.motion_design.rig import FPS, PARENT, STANDARD, Motion, inv, mul, read_clip, write_clip
from core_daemon.store import Problem, ProductionError, Store
from core_daemon.workflow import registry
from core_daemon.workflow.motion_steps import design_steps as steps
from core_daemon.workflow.motion_steps.state import MotionState
from core_daemon.workflow.runtime import WorkflowRuntime

registry.load_builtin()
MANNEQUIN = ROOT / "bridges/mannequins/female_mannequin.glb"
REACHING = {"seconds": 1.0, "loop": False, "beats": [{"t": 0, "name": "reach", "shows": "an arm stretched out"}],
            "leftHand": [{"t": 0, "in": "world", "at": [2.0, 1.2, 0.5]}, {"t": 1, "in": "world", "at": [2.0, 1.2, 0.5]}]}


def leaning(degrees=8.0):
    return from_clip("casual_idle_breath", 0.8, chest=[{"t": 0, "turn": [degrees, 0, 0]}, {"t": 0.8, "turn": [degrees, 0, 0]}])


class Model:
    def __init__(self):
        self.answers, self.questions, self.files = [], [], []

    def __call__(self, ctx, instruction, **options):
        self.questions.append(instruction)
        self.files.append(options["files"])
        given = self.answers.pop(0) if self.answers else planning.KEEP
        return copy.deepcopy(given if given == planning.KEEP or {"design", "tools"} & set(given) else {"title": "A title", "category": "combat", "design": given})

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
    monkeypatch.setattr(ai, "media_types", lambda ctx, **_: frozenset())  # who looks at the finished film: tests/backend/workflow/test_media_review.py
    plain_pictures(monkeypatch)
    return fake


@pytest.fixture
def runtime(store, model):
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
def test_each_kind_of_run_shows_its_own_steps_of_the_one_graph():
    main = registry.get("motion.standard").graphs["main"]
    shown = {kind: [spec.id for spec in main.nodes if kind in spec.when] for kind in ("new", "change", "deliver")}
    assert shown == {"new": ["design", "preview", "confirm", "deliver"], "change": ["open_sources", "design", "preview", "confirm", "deliver"],
                     "deliver": ["retarget", "audit", "pack", "export"]}
    # What only an answer leads to is announced to nobody.
    assert {spec.id for spec in main.nodes if not spec.when} == {"make", "check", "fix", "wait_sections"}


def test_bad_input_is_refused_before_anything_starts(store, model):
    good, prepare = {"prompt": "x"}, registry.get("motion.standard").prepare
    for bad in ({}, {"prompt": " "}, {**good, "style": "heavy"}, {**good, "design": design("walk")}, {**good, "context": {"assetName": "x"}},
                {**good, "context": {"assetId": "", "currentTime": 1}}, {**good, "context": {"selectedBone": "Hips"}}):
        with pytest.raises(Problem) as err:
            prepare(store, bad)
        assert err.value.status == 422 and err.value.code == "WORKFLOW_BAD_INPUT", bad
    with pytest.raises(Problem) as err:
        prepare(store, {**good, "context": {"assetId": "nobody"}})
    assert err.value.status == 404 and not model.questions


# ------------------------------------------------------------------------------------------------------- something new
def test_a_new_motion_is_designed_looked_at_once_and_delivered(runtime, store, model):
    model.answers, words = [leaning(), leaning(12)], "给角色绑骨, then export it"  # words of other work, which only the model may take for that
    run, asked = drive(runtime, "motion.standard", {"prompt": words})
    record = delivered(store, run)
    assert not asked and len(model.questions) == 2
    first, second = model.task(0), model.task(1)
    assert "currentDesign" not in first and not model.files[0] and second["currentDesign"] == leaning() and second["change"] == steps.LOOK
    assert model.files[1] and all(label.startswith("CURRENT at") for label in marks(second))
    kept = make.of_asset(store, record["id"])
    assert kept["design"] == leaning(12) and kept["prompt"] == words and record["skeletonStandard"] == STANDARD
    assert record["motionCategory"] == "combat" and record["name"] == "A title.glb"
    assert read_clip(store.read_asset_bytes(record["id"])).frames == 25


def test_a_person_sees_it_move_and_can_send_it_back(runtime, store, model):
    """With words in the box, and with words beside one of the pictures."""
    model.answers = [leaning(), planning.KEEP, leaning(20), leaning(12)]
    answers = iter([{"action": "revise", "note": "lean further"}, {"action": "revise", "itemDecisions": {"moments": {"note": "less"}}}, {"action": "approve"}])
    run, asked = drive(runtime, "motion.standard", {"prompt": "stand and lean"}, lambda request: next(answers), mode="key")
    assert make.of_asset(store, delivered(store, run)["id"])["design"] == leaning(12)
    assert [item["id"] for item in asked[0]["items"]] == ["motion", "moments"]
    assert [item["id"] for item in asked[1]["items"]] == ["motion", "before", "moments"]
    assert all((store.root / "workflow_runs" / run["run_id"] / item["imageUrl"]).is_file() for request in asked for item in request["items"])
    # What a person asked for is not looked at again when nothing is measured as wrong.
    assert len(model.questions) == 4 and model.task(2)["change"] == "lean further" and model.task(2)["currentDesign"] == leaning()
    assert model.task(3)["change"] == "- moments: less" and model.task(3)["currentDesign"] == leaning(20)
    assert "lean further" in model.task(3)["request"] and "moments: less" not in model.task(3)["request"]
    assert "moments: less" in make.of_asset(store, delivered(store, run)["id"])["goal"]


@pytest.mark.parametrize("rounds", [1, 3])
def test_without_a_person_what_stays_wrong_is_kept_as_a_doubt(runtime, store, model, tmp_path, rounds):
    model.answers = [REACHING] * 9
    with changed_limits(tmp_path, again__rework=rounds):
        run, _ = drive(runtime, "motion.standard", {"prompt": "reach"})
    delivered(store, run)
    assert len(model.questions) == 2 + rounds  # designed, looked at, and again because the arm is still too short
    assert any("leftHand" in what for what in model.task(1)["measuredProblems"])
    doubts = runtime.detail(run["run_id"])["doubts"]
    assert doubts and doubts[0]["componentId"] == "leftHand" and run["output"]["digest"]["issues"]


def test_a_pose_no_recording_has_is_said_and_stays_when_the_model_means_it(runtime, store, model):
    twisted = {**leaning(), "chest": [{"t": 0, "turn": [0, 100, 0]}]}
    model.answers = [twisted, planning.KEEP]
    run, asked = drive(runtime, "motion.standard", {"prompt": "a puppet whose chest is turned around"})
    assert make.of_asset(store, delivered(store, run)["id"])["design"] == twisted
    assert len(model.questions) == 2 and any("chest" in what for what in model.task(1)["measuredProblems"]) and not runtime.detail(run["run_id"])["doubts"]


def test_a_design_that_never_fits_the_format_fails_the_run(runtime, store, model):
    model.answers = [{"seconds": 1}] * 9
    run, _ = drive(runtime, "motion.standard", {"prompt": "x"})
    assert run["status"] == "failed" and "不符合格式" in run["error"] and len(model.questions) == 3
    assert not [row for row in store.list_assets() if row.get("source") == "motion"]


def test_a_character_gets_the_motion_itself(runtime, store, model):
    body = store.import_bytes(MANNEQUIN.read_bytes(), "hero.glb", source="local", skeleton_standard="assetstudio_mannequin")
    model.answers = [leaning()]
    run, _ = drive(runtime, "motion.standard", {"prompt": "x", "context": {"targetModelId": body["id"]}})
    record = delivered(store, run)
    assert record["category"] == "character_anim" and record["skeletonStandard"] == "assetstudio_mannequin"
    assert make.of_asset(store, record["id"])["modelId"] == body["id"] and record["name"].startswith("hero_")
    shown = state_of(runtime, run)["preview"]
    assert shown["surface"] and all("CURRENT TARGET" in label for label in marks(model.task(1)))
    assert shown["reviewed"] == hashlib.sha256(store.read_asset_bytes(record["id"])).hexdigest()
    assert shown["clip"]["count"] == 25 and shown["clip"]["fps"] == FPS
    assert (store.root / "workflow_runs" / run["run_id"] / shown["clip"]["src"]).read_bytes().startswith(bytes.fromhex("1a45dfa3"))
    # A change stays on the character and goes on from the design.
    model.answers = [leaning(3)]
    run, _ = drive(runtime, "motion.standard", {"prompt": "less", "context": {"assetId": record["id"]}})
    again = delivered(store, run)
    assert again["category"] == "character_anim" and make.of_asset(store, again["id"])["design"] == leaning(3)
    state = state_of(runtime, run)
    assert state["preview"]["reviewed"] == hashlib.sha256(store.read_asset_bytes(again["id"])).hexdigest()
    assert state["given"]["surface"] and state["given"]["clip"] == state["previousClip"]
    assert state["preview"]["clip"]["version"] == state["previousClip"]["version"] + 1


def test_a_frame_note_alone_sends_the_exact_frame_back_and_keeps_the_previous_clock(runtime, store, model):
    model.answers = [leaning(), planning.KEEP, leaning(12)]
    notes = [{"frame": 17, "note": "look back here"}]
    decisions = iter([{"action": "revise", "formValues": {"frameNotes": notes}}, {"action": "approve"}])
    run, asked = drive(runtime, "motion.standard", {"prompt": "lean"}, lambda _: next(decisions), mode="key")
    assert make.of_asset(store, delivered(store, run)["id"])["design"] == leaning(12)
    first, second = [question["data"] for question in asked]
    assert first["clip"]["count"] == second["clip"]["count"] == 25
    assert second["clip"]["version"] == 2 and second["previousClip"] == first["clip"] and second["frameNotes"] == notes
    assert model.task(2)["change"] == "Frame 17 at 0.567 s: look back here"
    assert any("video frame 17 at 0.567 s" in label for label in marks(model.task(2)))
    assert not list((store.root / "workflow_runs" / run["run_id"]).rglob("*.glb"))


@pytest.mark.parametrize("case", ["full", "unmet", "caution", "crossing", "video_only", "revise"])
def test_a_single_target_review_needs_the_movie_stills_and_constraints(store, monkeypatch, case):
    from types import SimpleNamespace
    from _workflow_model3d_helpers import run_context

    model = store.import_bytes(MANNEQUIN.read_bytes(), "body.glb", source="local", skeleton_standard="assetstudio_mannequin")
    types = {"video/mp4"} if case == "video_only" else {"video/mp4", "image/png"}
    monkeypatch.setattr(ai, "media_types", lambda *_args, **_kwargs: types)
    monkeypatch.setattr(ai, "media_identity", lambda *_args, **_kwargs: "channel")
    requests = []

    def ask(_ctx, instruction, check, **options):
        requests.append((instruction, options["files"]))
        answer = {"decision": "accept", "observation": "moved", "start": 0., "end": 0.4, "correction": ""}
        if case == "revise":
            answer.update(decision="revise", correction="adjust contact")
        return SimpleNamespace(value=check(answer), by=ai.Helper("channel", "id", "label", "model"))

    monkeypatch.setattr(ai, "ask", ask)
    if case == "caution":
        solve = make.checked

        def measured(*args):
            solved, issues = solve(*args)
            return solved, [*issues, steps.measure.Finding("rightHand", 0.2, 0.4, "review the arc", False)]

        monkeypatch.setattr(make, "checked", measured)
    clear = {"seconds": 0.6, "loop": False, "beats": [{"t": 0, "name": "hold", "shows": "raised hands"}],
             "leftHand": [{"t": 0, "in": "world", "at": [0.47, 1.1, 0.35]}],
             "rightHand": [{"t": 0, "in": "world", "at": [-0.47, 1.1, 0.35]}]}
    state = {"prompt": "move", "modelId": model["id"], "motion": {"name": "A"}, "plan": {"goal": "move and stop"},
             "design": {"unmet": REACHING, "crossing": leaning()}.get(case, clear), "looked": False}
    with run_context(store) as ctx:
        state.update(steps.preview(state))
        (question, files), = requests
        assert "move and stop" in question and '"currentDesign"' in question and '"solverProblems"' in question
        assert "preview.mp4" in files and state["preview"]["surface"]
        if case == "video_only":
            assert len(files) == 1
        else:
            stills = designing.shown(steps._moments(state["preview"]))
            assert "CURRENT TARGET" in question and stills.files and files.items() >= stills.files.items()
        if case == "full":
            assert not state["goto"]
            retry = steps.apply_confirm(state, {"action": "review"})
            assert retry["goto"] == "design" and retry["automaticReview"]
        else:
            assert state["goto"] == "design" and state["automaticReview"]
            if case == "unmet":
                assert '"unmet":true' in question
                state["rounds"] = ctx.policy()["maxRework"]
                assert steps.review_confirm(state)["personOnly"]
            if case == "caution":
                assert "review the arc" in question and '"unmet":false' in question
                assert any("video frame 9 " in picture.label for picture in steps._pictures(state))
            if case == "crossing":
                assert state["preview"]["crossings"]
            if case == "revise":
                assert any("adjust contact" in issue["what"] for issue in state["preview"]["issues"])


def test_unreviewed_motion_or_replaced_movie_is_not_accepted(store, tmp_path):
    from types import SimpleNamespace
    from core_daemon.workflow.motion_steps import screen

    design = leaning()
    solved, _ = make.checked(design, {}, store)
    shown = make.build(store, design, {}, solved=solved, name="move")
    with pytest.raises(Problem, match="审片"):
        make.save(store, design, {}, solved=solved, name="renamed", category="combat", reviewed=shown.sha256)
    assert not store.list_assets()
    screen_file = tmp_path / "movement.webm"
    screen_file.write_bytes(b"changed")
    preview = {"clip": {"src": screen_file.name, "count": 25, "fps": FPS}, "screenSha256": hashlib.sha256(b"approved").hexdigest()}
    with pytest.raises(Problem, match="审片"):
        screen.verify(SimpleNamespace(run_dir=tmp_path), preview)
    with pytest.raises(Problem, match="frame"):
        screen.notes({"action": "revise", "formValues": {"frameNotes": [{"frame": 25, "note": "late"}]}}, {"preview": preview})


# ------------------------------------------------------------------------------------------------------- a change
def test_a_designed_motion_is_changed_in_its_design(runtime, store, model):
    model.answers = [leaning()]
    first = delivered(store, drive(runtime, "motion.standard", {"prompt": "stand and lean"})[0])
    model.answers, model.questions = [leaning(30)], []
    run, _ = drive(runtime, "motion.standard", {"prompt": "lean much further", "context": {
        "assetId": first["id"], "assetName": "x", "currentTime": 0.2}})
    record, task = delivered(store, run), model.task(0)
    assert task["currentDesign"] == leaning() and task["request"] == "stand and lean"
    assert task["change"] == "lean much further" and "0.2" in task["about"]
    kept = make.of_asset(store, record["id"])
    assert kept["design"] == leaning(30) and kept["title"] == "A title" and kept["prompt"] == "stand and lean"
    assert "lean much further" in model.task(1)["request"] == kept["goal"]
    model.answers, model.questions = [leaning(20)], []
    drive(runtime, "motion.standard", {"prompt": "back a little", "context": {"assetId": record["id"]}})
    assert model.task(0)["request"] == kept["goal"] and model.task(0)["change"] == "back a little"


def test_a_recorded_motion_is_the_clip_its_change_starts_from(runtime, store, model):
    data = motion_library.load_preset_glb_bytes("punch_jab")
    given = store.import_bytes(data, "jab.glb", source="motion", skeleton_standard=STANDARD, motion_category="combat")
    changed = from_clip("current", 0.6, chest=[{"t": 0, "turn": [5, 0, 0]}, {"t": 0.6, "turn": [5, 0, 0]}])
    model.answers = [changed]
    words = "bend over. " * 181  # just short enough to be accepted
    run, _ = drive(runtime, "motion.standard", {"prompt": words, "context": {"assetId": given["id"], "currentTime": 0.4}})
    record = delivered(store, run)
    kept = make.of_asset(store, record["id"])
    assert kept["clips"] == {"current": {"assetId": given["id"]}} and record["name"] == "jab.glb" and not run["output"]["digest"]["notices"]
    assert "current" in model.task(0)["clips"] and model.files[0] and len(model.questions) == 2
    # The words are the person's alone; what they refer to is said beside them, also when the model looks at its design.
    assert kept["prompt"] == words.strip()
    for task in (model.task(0), model.task(1)):
        assert task["request"] == words.strip() and all(seen in task["about"] for seen in ("`current`", "0.4"))
    # The next change still finds the recorded motion under its design.
    model.answers = [{**changed, "seconds": 0.5, "chest": [{"t": 0, "turn": [9, 0, 0]}], "clips": [{**changed["clips"][0], "to": 0.5}]}]
    run, _ = drive(runtime, "motion.standard", {"prompt": "more", "context": {"assetId": record["id"]}})
    assert make.of_asset(store, delivered(store, run)["id"])["clips"] == {"current": {"assetId": given["id"]}}
    assert model.task(2)["change"] == "more" and "about" not in model.task(2)


# ------------------------------------------------------------------------------------------------------- a part of it
def recording(store, preset="punch_jab"):
    return store.import_bytes(motion_library.load_preset_glb_bytes(preset), f"{preset}.glb", source="motion", skeleton_standard=STANDARD,
                              motion_category="combat")["id"]


def moved(store, before, after):
    """The bones that turn differently on the one above them, and the seconds at which they do."""
    one, two = ({name: mul(inv(clip.turn(PARENT[name])), turn) for name, turn in clip.turns.items()}
                for clip in (read_clip(store.read_asset_bytes(ident)) for ident in (before, after)))
    apart = {name: np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(one[name] * two[name], axis=1)), 0, 1))) > 1 for name in one}
    frames = np.flatnonzero(np.any(list(apart.values()), axis=0)) / FPS
    return {name for name, turned in apart.items() if turned.any()}, (frames.min(), frames.max()) if len(frames) else None


BENT = {"chest": [{"t": 0, "turn": [25, 0, 0]}, {"t": 0.6, "turn": [25, 0, 0]}], "head": [{"t": 0, "turn": [0, 40, 0]}, {"t": 0.6, "turn": [0, 40, 0]}]}


@pytest.mark.parametrize("mark, bones, span", [
    pytest.param({"joints": ["head"]}, {"Neck", "Head"}, (0, 9), id="a-joint"),
    pytest.param({"span": {"from": 0.2, "to": 0.4}}, None, (0.2, 0.4), id="a-stretch-of-time"),
    pytest.param({"joints": ["chest"], "span": {"from": 0.1, "to": 0.3}}, {"Spine", "Spine1", "Spine2"}, (0.1, 0.3), id="both"),
])
def test_only_what_is_marked_changes_whatever_the_model_designs(runtime, store, model, mark, bones, span):
    before = recording(store)
    seconds = limit.marked(store, before, mark.get("joints"), mark.get("span"))["seconds"]
    model.answers = [from_clip("current", seconds, **BENT)]
    run, _ = drive(runtime, "motion.standard", {"prompt": "look aside", "context": {"assetId": before, **mark}})
    turned, when = moved(store, before, delivered(store, run)["id"])
    assert turned and (bones is None or turned <= bones) and span[0] - 1e-6 <= when[0] and when[1] <= span[1] + 1e-6
    assert not run["output"]["digest"]["notices"] and "marked" in model.questions[0]


def test_a_change_of_a_marked_part_leaves_the_poses_set_by_hand(runtime, store, model):
    """Also one that lies in the marked part, and what each does to the motion around it."""
    start = recording(store)
    keyed = motion_layer.commit(store, motion_doc.MotionDocumentModel(assetId=start, overrides=[
        {"frame": 6, "bone": "head", "rotation": [0, 0.3, 0, 0.954]}, {"frame": 14, "bone": "head", "rotation": [0.3, 0, 0, 0.954]},
        {"frame": 6, "bone": "left_upper_arm", "rotation": [0.6, 0, 0, 0.8]}]))["id"]
    mark = {"joints": ["chest", "head"], "span": {"from": 0.1, "to": 0.3}}
    model.answers = [from_clip("current", limit.marked(store, keyed, mark["joints"], mark["span"])["seconds"], **BENT)]
    run, asked = drive(runtime, "motion.standard", {"prompt": "look aside", "context": {"assetId": keyed, **mark}}, mode="key")
    result = delivered(store, run)["id"]
    turned, when = moved(store, keyed, result)
    assert {"Head", "Spine2"} <= turned <= {"Spine", "Spine1", "Spine2", "Neck", "Head"} and 0.1 <= when[0] and when[1] <= 0.3 + 1e-6
    before, after = ({(key.frame, key.bone): key.rotation for key in motion_layer.document(store, ident, 0).overrides} for ident in (keyed, result))
    assert before.keys() == after.keys() and all(np.allclose(after[key], before[key], atol=1e-4) for key in before)
    told = run["output"]["digest"]["notices"]
    assert len(told) == 1 and "6" in told[0] and "14" not in told[0] and told[0] in asked[-1]["data"]["notes"]


def test_a_model_that_has_to_go_further_than_the_mark_says_why_and_the_person_reads_it(runtime, store, model):
    before = recording(store)
    context = {"assetId": before, "joints": ["head"]}
    seconds = limit.marked(store, before, ["head"], None)["seconds"]
    model.answers = [{"title": "T", "category": "combat", "design": from_clip("current", seconds, **BENT), "outside": "the shoulders have to turn too"}]
    run, _ = drive(runtime, "motion.standard", {"prompt": "look behind you", "context": context})
    turned, _ = moved(store, before, delivered(store, run)["id"])
    assert {"Head", "Spine2"} <= turned and any("the shoulders have to turn too" in said for said in run["output"]["digest"]["notices"])


def test_what_went_further_than_the_mark_is_looked_at_as_a_whole_and_ends_with_the_next_words(runtime, store, model):
    before = recording(store)
    given = {"prompt": "look behind you", "context": {"assetId": before, "joints": ["head"]}}
    seconds = limit.marked(store, before, ["head"], None)["seconds"]
    further = {"title": "T", "category": "combat", "design": from_clip("current", seconds, **BENT), "outside": "the shoulders have to turn too"}
    less = from_clip("current", seconds, **{key: [{**row, "turn": [0.8 * value for value in row["turn"]]} for row in rows] for key, rows in BENT.items()})
    said = lambda run: [text for text in run["output"]["digest"]["notices"] if "the shoulders have to turn too" in text]
    # The look at it puts something right and does not have to say again why the rest changes.
    model.answers = [further, less]
    run, _ = drive(runtime, "motion.standard", given)
    turned, _ = moved(store, before, delivered(store, run)["id"])
    assert {"Head", "Spine2"} <= turned and len(said(run)) == 1 and "The person marked" not in model.questions[1]
    # What a person asks for next is held to the mark again, and then nothing beside it has changed.
    # A person's note can be the same text as the internal review instruction. The action still re-applies the mark.
    model.answers, answers = [further, planning.KEEP, less], iter([{"action": "revise", "note": steps.LOOK}, {"action": "approve"}])
    run, asked = drive(runtime, "motion.standard", given, lambda _: next(answers), mode="key")
    turned, _ = moved(store, before, delivered(store, run)["id"])
    assert turned and turned <= {"Neck", "Head"} and not said(run)
    assert [any("the shoulders" in note for note in request["data"]["notes"]) for request in asked] == [True, False]


@pytest.mark.parametrize("mark, wrong", [
    ({"joints": ["Head"]}, "Head|head"), ({"joints": []}, "head"), ({"joints": "head"}, "head"), ({"span": {"from": 0.4, "to": 0.2}}, "from"),
    ({"span": {"from": 0, "to": 99}}, "from"), ({"span": [0, 1]}, "from"),
])
def test_a_mark_that_is_not_in_the_motion_is_refused(store, model, mark, wrong):
    with pytest.raises(Problem, match=wrong) as err:
        registry.get("motion.standard").prepare(store, {"prompt": "x", "context": {"assetId": recording(store), **mark}})
    assert err.value.status == 422


def test_a_stretch_of_three_frames_can_be_marked_wherever_it_starts(store):
    ident = recording(store)

    def mark(first, last):  # in seconds as the app sends them
        return limit.marked(store, ident, None, {"from": round(first / FPS, 3), "to": round(last / FPS, 3)})["span"]
    assert [round((span["to"] - span["from"]) * FPS) for span in (mark(first, first + 3) for first in range(12))] == [3] * 12
    with pytest.raises(Problem, match="0.1"):
        mark(6, 8)


# ------------------------------------------------------------------------------------------------------- other recordings
@pytest.mark.parametrize("made", [True, False], ids=["designed", "recorded"])
def test_poses_set_by_hand_lie_on_the_new_design(runtime, store, model, made):
    if made:
        model.answers = [leaning()]
        start = delivered(store, drive(runtime, "motion.standard", {"prompt": "stand and lean"})[0])["id"]
    else:
        start = store.import_bytes(motion_library.load_preset_glb_bytes("punch_jab"), "jab.glb", source="motion", skeleton_standard=STANDARD)["id"]
    keyed = motion_layer.commit(store, motion_doc.MotionDocumentModel(assetId=start, overrides=[
        {"frame": 4, "bone": "left_upper_arm", "rotation": [0.6, 0, 0, 0.8]}, {"frame": 20, "bone": "head", "rotation": [0, 0.6, 0, 0.8]}]))["id"]
    changed = from_clip("casual_idle_breath", 0.5, chest=[{"t": 0, "turn": [25, 0, 0]}])
    model.answers, model.questions = [changed], []
    run, asked = drive(runtime, "motion.standard", {"prompt": "bend over, and shorter", "context": {"assetId": keyed}}, mode="key")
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
    monkeypatch.setitem(const.ENTRIES["size.motion"], "value", 2.5 / 60)
    clip = read_clip(motion_library.load_preset_glb_bytes("casual_idle_breath"))
    frames = np.minimum(np.arange(round(3.5 * FPS) + 1), clip.frames - 1)
    data = write_clip(Motion({name: turn[frames] for name, turn in clip.turns.items()}, clip.hips[frames]), "long")

    def record(name):
        return store.import_bytes(data, name, source="motion", skeleton_standard=STANDARD, motion_category="interact")

    if filmed:
        monkeypatch.setattr(production, "import_video_motion", lambda store, video, *, name, foot_lock: record(f"{name}.glb"))
        attached = {"path": staged(store, "clip.mp4", film(tmp_path)), "name": "long.mp4", "kind": "video"}
        given = "motion.standard", {"prompt": "like this", "attachments": [attached]}
    else:
        given = "motion.standard", {"prompt": "calmer", "context": {"assetId": record("long.glb")["id"]}}
    model.answers = [from_clip("video1" if filmed else "current", 2.0)]
    run, asked = drive(runtime, *given, mode="key")
    delivered(store, run)
    said = asked[0]["data"]["notes"]
    assert len(said) == 1 and all(part in said[0] for part in ("long", "3.5", "2.5")) and run["output"]["digest"]["notices"] == said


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
    run, _ = drive(runtime, "motion.standard", {"prompt": "", "attachments": [{"path": path, "name": "clip.mp4", "kind": "video"}]})
    kept = make.of_asset(store, delivered(store, run)["id"])
    assert "video1" in model.task(0)["clips"] and "REFERENCE at 0 s" in marks(model.task(0))
    assert list(kept["clips"]) == ["video1"] and "assetId" in kept["clips"]["video1"]


LOOK_AT_THE_VIDEO = "请检查视频清晰度与人物可见性"


@pytest.mark.parametrize("why, kind, advice", [
    pytest.param(motion_engine.InsufficientPoseError("it went wrong", {}), production.NoMovement, True, id="no person"),
    pytest.param(motion_mocap.Unreadable("it went wrong"), production.NoMovement, True, id="no video"),
    pytest.param(motion_mocap.NotSetUp("it went wrong", backend="gvhmr"), production.NoMovement, False, id="nothing to read it with"),
    # These say nothing about the video.
    pytest.param(motion_mocap.MocapBackendError("it went wrong", backend="gvhmr", status_code=502), ProductionError, False, id="the program"),
    pytest.param(ValueError("it went wrong"), ProductionError, False, id="a fault of the code"),
    pytest.param(OSError("it went wrong"), ProductionError, False, id="a file"),
])
def test_only_a_video_that_gives_no_movement_is_told_to_give_none(store, tmp_path, monkeypatch, why, kind, advice):
    (tmp_path / "clip.mp4").write_bytes(b"video")
    monkeypatch.setattr(motion_engine, "video_motion_glb", lambda *args, **options: (_ for _ in ()).throw(why))
    with pytest.raises(ProductionError) as told:
        production.import_video_motion(store, tmp_path / "clip.mp4", name="x", foot_lock=True)
    assert type(told.value) is kind and "it went wrong" in told.value.user_message
    assert (LOOK_AT_THE_VIDEO in told.value.user_message) == advice


def test_a_video_without_a_readable_person_is_still_a_reference_and_said_so(runtime, store, model, tmp_path, monkeypatch):
    path, why = staged(store, "clip.mp4", film(tmp_path)), motion_mocap.Unreadable("no person in it")
    monkeypatch.setattr(motion_engine, "video_motion_glb", lambda *args, **options: (_ for _ in ()).throw(why))
    model.answers = [leaning()]
    run, _ = drive(runtime, "motion.standard", {"prompt": "like this", "attachments": [{"path": path, "name": "clip.mp4", "kind": "video"}]})
    delivered(store, run)
    assert "video1" not in model.task(0)["clips"] and "REFERENCE at 0 s" in marks(model.task(0))
    assert [LOOK_AT_THE_VIDEO in note for note in run["output"]["digest"]["notices"] if "no person in it" in note] == [True]
    assert set(state_of(runtime, run)) <= set(MotionState.__annotations__)


def test_a_capture_that_broke_down_says_nothing_about_the_video(runtime, store, model, tmp_path, monkeypatch):
    """The step fails, and going on reads the video once more."""
    path, tries = staged(store, "clip.mp4", film(tmp_path)), []

    def read(*args, **options):
        tries.append(1)
        if len(tries) == 1:
            raise MemoryError("it broke down")
        return motion_library.load_preset_glb_bytes("punch_jab")

    monkeypatch.setattr(motion_engine, "video_motion_glb", read)
    monkeypatch.setattr(motion_engine.motion_quality, "quality_summary", lambda data: {})
    model.answers = [from_clip("video1", 0.6)]
    run, _ = drive(runtime, "motion.standard", {"prompt": "like this", "attachments": [{"path": path, "name": "clip.mp4", "kind": "video"}]})
    assert run["status"] == "failed" and not model.questions
    # What a person can do about it goes before the words of the program.
    assert "内存不够" in run["error"] and LOOK_AT_THE_VIDEO not in run["error"]
    runtime.recover(run["run_id"])
    end = time.monotonic() + 60
    while (run := runtime.records.run(run["run_id"]))["status"] != "completed" and time.monotonic() < end:
        time.sleep(0.05)
    assert "assetId" in make.of_asset(store, delivered(store, run)["id"])["clips"]["video1"] and len(tries) == 2
