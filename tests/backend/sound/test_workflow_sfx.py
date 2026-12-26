"""The sound workshop's input box on the real runtime and checkpoints: renderer, measurements, pictures and library are
real; only the model that designs is a fake."""
from __future__ import annotations

import copy
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
from asked_pictures import marks
from sound_designs import PIPE, PLATE, STREAM, changed, one

from core_daemon import ai, designing
from core_daemon.sound_design import clips, files, library, make
from core_daemon.sound_design import design as planning
from core_daemon.sound_design.files import RATE, encode_wav, read_wav
from core_daemon.store import Problem, Store
from core_daemon.workflow import registry
from core_daemon.workflow.graphs import sfx as graph
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.sfx_steps import steps

# Its second layer is far below the first in the same frequencies: a finding that fails.
BURIED = {**PIPE, "layers": [*PIPE["layers"], {"name": "nobody hears it", "gain": -50, "source": {"type": "noise", "slope": -3}}]}


class Model:
    def __init__(self):
        self.answers, self.questions, self.files = [], [], []

    def __call__(self, ctx, instruction, **options):
        self.questions.append(instruction)
        self.files.append(options["files"])
        given = self.answers.pop(0) if self.answers else planning.KEEP
        return copy.deepcopy(given if given == planning.KEEP or "design" in given else {"title": "A title", "category": "voice", "design": given})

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
    monkeypatch.setattr(ai, "media_types", lambda *a, **kw: {"audio/wav"})
    monkeypatch.setattr(ai, "media_identity", lambda *a, **kw: "test")

    def listen(ctx, instruction, check, **options):
        assert options["media"]
        names = list(options["files"])
        assert names[0] == "preview.wav" and options["files"][names[0]][:4] == b"RIFF"
        if "anonymous recording" in instruction:
            assert names == ["preview.wav"]
        for index, name in enumerate(names[1:], 1):
            assert name == f"reference_{index}.png" and name in instruction
            assert options["files"][name].startswith(b"\x89PNG")
        return SimpleNamespace(value=check({"decision": "accept", "observation": "audible", "start": 0,
                                            "end": .05, "correction": ""}), by=SimpleNamespace(label="Listener", model="test"))

    monkeypatch.setattr(ai, "ask", listen)
    return fake


@pytest.fixture
def runtime(store, model):
    registry.load_builtin()
    runtime = WorkflowRuntime.for_store(store)
    yield runtime
    runtime.close()


def drive(runtime, workflow, given, decide=None, mode="auto", timeout=90):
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


def delivered(store, run):
    assert run["status"] == "completed", run["error"]
    return [library.get(store, ident) for ident in run["output"]["digest"]["audioIds"]]


def state_of(runtime, run):
    return runtime._graph(run).get_state(runtime._config(run["run_id"])).values


def staged(store, name, data, kind):
    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    return {"path": str(folder / name), "name": name, "kind": kind}


def recording(seconds=0.6, freq=700):
    t = np.arange(int(seconds * 44100)) / 44100
    return encode_wav((0.3 * np.sin(2 * np.pi * freq * t) * np.exp(-6 * t))[:, None], 44100)


def imported(store):
    return library.add_file(store, data=recording(), name="old", category="sfx")


# ------------------------------------------------------------------------------------------------------- the input
def test_bad_input_is_refused_before_anything_starts(store, model):
    good = {"prompt": "x"}
    old = imported(store)["id"]
    for bad in ({}, {"prompt": " "}, {**good, "soundClass": "impact"}, {**good, "takes": 0}, {**good, "seed": -1}, {**good, "category": "sfx"},
                {**good, "design": PLATE}, {**good, "design": PLATE, "name": "n", "category": "music"},
                {**good, "design": changed(PLATE, "loudness", 9), "name": "n", "category": "sfx"},
                {**good, "attachments": [{"path": "gone.wav", "name": "gone.wav", "kind": "audio"}]},
                {**good, "context": {"assetName": "x"}}, {**good, "context": {"layer": "bell"}}, {**good, "context": {"assetId": old, "material": "wood"}},
                {**good, "context": {"assetId": old, "layer": "nobody has it"}},
                {**good, "context": {"assetId": old}, "design": PLATE, "name": "n", "category": "sfx"}):
        with pytest.raises(Problem) as err:
            graph.prepare(store, bad)
        assert err.value.status == 422 and err.value.code == ("ATTACHMENTS" if "attachments" in bad else "WORKFLOW_BAD_INPUT"), bad
    with pytest.raises(Problem) as err:
        graph.prepare(store, {**good, "context": {"assetId": "feedfeedfeedfeed"}})
    assert err.value.status == 404 and not model.questions


# ------------------------------------------------------------------------------------------------------- something new
def test_a_new_sound_is_designed_looked_at_once_and_its_takes_kept(runtime, store, model):
    quieter = changed(PLATE, "loudness", -25)
    model.answers = [PLATE, quieter]
    run, asked = drive(runtime, "sfx.standard", {"prompt": "a tray is put down", "takes": 3, "seed": 4})
    rows = delivered(store, run)
    assert not asked and len(model.questions) == 2 and len(rows) == 3 and len({row["group"] for row in rows}) == 1
    first, second = model.task(0), model.task(1)
    assert "currentDesign" not in first and not model.files[0] and set(first["clips"]) == set(clips.shipped())
    assert second["currentDesign"] == PLATE and second["change"] == steps.LOOK and marks(second) == ["CURRENT", "CURRENT #2", "CURRENT #3"] and model.files[1]
    assert second["measurements"]["CURRENT"]["onsets"] and second["request"] == "a tray is put down"
    kept = make.of_asset(store, rows[2]["id"])
    assert (kept["design"], kept["seed"], kept["take"], kept["prompt"]) == (quieter, 4, 2, "a tray is put down")
    assert {row["category"] for row in rows} == {"voice"} and rows[0]["name"].startswith("A title") and rows[0]["designed"]
    assert run["output"]["digest"]["passed"] and run["output"]["digest"]["assetId"] == rows[0]["id"]


def test_a_delivery_that_breaks_half_way_is_finished_and_not_done_twice(runtime, store, model, monkeypatch):
    model.answers = [PLATE, planning.KEEP]
    add, calls = library.add_designed, []

    def breaks_once(*given, **named):
        calls.append(named["name"])
        if len(calls) == 2:
            raise OSError("the disk is full")
        return add(*given, **named)

    monkeypatch.setattr(library, "add_designed", breaks_once)
    run, _ = drive(runtime, "sfx.standard", {"prompt": "a tray is put down", "takes": 3, "seed": 4})
    assert run["status"] == "failed" and library.count(store) == 1
    runtime.recover(run["run_id"])
    until = time.monotonic() + 60
    while (run := runtime.records.run(run["run_id"]))["status"] != "completed" and time.monotonic() < until:
        time.sleep(0.03)
    rows = delivered(store, run)
    assert len(rows) == library.count(store) == 3 and len({row["group"] for row in rows}) == 1


def test_a_person_keeps_some_asks_for_a_change_or_for_another_chance(runtime, store, model):
    model.answers = [PLATE, planning.KEEP, PIPE]
    answers = iter([{"action": "replan"}, {"action": "revise", "note": "blown, not struck"},
                    {"action": "approve", "itemDecisions": {"2": {"accept": True}, "3": {"accept": True}, "1": {"accept": False}}}])
    model.answers[2] = changed(PIPE, "vary", {"pitch": 2})
    run, asked = drive(runtime, "sfx.standard", {"prompt": "a tray"}, lambda request: next(answers), mode="key")
    rows = delivered(store, run)
    assert [make.of_asset(store, row["id"])["take"] for row in rows] == [1, 2]
    assert run["output"]["digest"]["results"] == [{"id": row["id"], "name": row["name"]} for row in rows]
    first, chance, after = asked
    assert [item["id"] for item in first["items"]] == ["1", "2", "3", "4"] and first["data"]["before"] is None
    folder = store.root / "workflow_runs" / run["run_id"]
    heard = [read_wav((folder / request["items"][0]["meta"]["audioPath"]).read_bytes())[0] for request in asked]
    # Another seed keeps the design: the first take is the same blow with other dust.
    assert not np.array_equal(heard[0], heard[1]) and chance["data"]["before"]["audioPath"] == first["items"][0]["meta"]["audioPath"]
    assert after["data"]["before"]["audioPath"] == chance["items"][0]["meta"]["audioPath"]
    # What a person asked for is not looked at again when nothing is measured as wrong.
    assert len(model.questions) == 3 and model.task(2)["change"] == "blown, not struck" and model.task(2)["currentDesign"] == PLATE
    assert run["output"]["digest"]["issues"] == []


@pytest.mark.parametrize("said, change", [
    ({"note": "drier", "itemDecisions": {"1": {"accept": False}, "2": {"accept": True}}}, "drier"),
    ({"itemDecisions": {"1": {"accept": False, "note": "drier"}, "2": {"accept": True}}}, "- take 1: drier"),
])
def test_words_about_one_take_reach_the_design_and_leaving_a_take_out_says_nothing(said, change):
    assert steps.apply_confirm({"preview": [{"number": 0}, {"number": 1}]}, {"action": "revise", **said})["change"] == change


def test_a_decision_that_keeps_nothing_or_names_another_take_is_refused(runtime, store, model):
    seen = []

    def decide(request):
        pending, = runtime.records.pending_interrupts(request["runId"])
        for items in ({"1": {"accept": False}, "2": {"accept": False}}, {"9": {"accept": True}}):
            with pytest.raises(Problem) as err:
                runtime.resume(request["runId"], {"interruptId": pending["interrupt_id"], "action": "approve", "itemDecisions": items}, "in_app")
            seen.append(err.value.code)
        # Another chance keeps the design. Words with it would be lost, so the box keeps them and the step refuses them.
        assert [option["action"] for option in request["options"] if option.get("refusesNote")] == ["replan"]
        for words in ({"note": "lower"}, {"itemDecisions": {"1": {"note": "lower"}}}):
            with pytest.raises(Problem, match="用不上文字意见"):
                runtime.resume(request["runId"], {"interruptId": pending["interrupt_id"], "action": "replan", **words}, "in_app")
        return {"action": "abort"}

    run, _ = drive(runtime, "sfx.standard", {"prompt": "x", "design": PLATE, "name": "n", "category": "sfx", "takes": 2}, decide, mode="key")
    assert seen == ["WORKFLOW_BAD_DECISION"] * 2 and run["status"] == "cancelled" and not library.read(store)[0]


def test_without_a_passing_take_the_draft_waits_for_a_person(runtime, store, model):
    model.answers = [BURIED] * 5
    run, asked = drive(runtime, "sfx.standard", {"prompt": "a pipe", "takes": 2}, lambda _: {"action": "abort"})
    assert run["status"] == "cancelled" and not library.read(store)[0]
    assert len(asked) == 1 and all(item["status"] == "warning" for item in asked[0]["items"])
    assert len(model.questions) == 4  # designed, looked at, and two attempts under the current policy
    assert any("nobody hears it" in what for what in model.task(1)["measuredProblems"])
    assert any("nobody hears it" in problem["what"] for problem in asked[0]["data"]["issues"])


def test_a_design_that_never_fits_the_format_fails_the_run(runtime, store, model):
    model.answers = [{"seconds": n} for n in range(1, 10)]
    run, _ = drive(runtime, "sfx.standard", {"prompt": "x"})
    assert run["status"] == "failed" and "不符合格式" in run["error"] and len(model.questions) == 3
    assert not library.read(store)[0]


def test_a_given_design_needs_no_model_and_equal_takes_become_one(runtime, store, model):
    still = one({"type": "tone", "pitch": 500, "partials": [{"ratio": 1, "gain": 0, "fade": 0.4}]})
    run, _ = drive(runtime, "sfx.standard", {"prompt": "", "name": "Mine", "category": "sfx", "design": still} | {"prompt": "x"})
    row, = delivered(store, run)
    assert row["name"] == "Mine" and not model.questions and run["output"]["digest"]["notices"]


def test_what_a_round_says_again_is_shown_once(runtime, store, model):
    still = one({"type": "tone", "pitch": 500, "partials": [{"ratio": 1, "gain": 0, "fade": 0.4}]})
    model.answers = [still, planning.KEEP, changed(still, "loudness", -20)]
    answers = iter([{"action": "revise", "note": "quieter"}])
    run, asked = drive(runtime, "sfx.standard", {"prompt": "x"}, lambda request: next(answers, {"action": "approve"}), mode="key")
    first, second = (request["data"]["notes"] for request in asked)
    assert first and second == first and run["output"]["digest"]["notices"] == first


# ------------------------------------------------------------------------------------------------------- a change
def test_a_designed_sound_is_changed_in_its_design(runtime, store, model):
    first = make.save(store, STREAM, {}, name="Grains", category="ambient", prompt="grains fall", seed=9)[0]
    denser = changed(STREAM, "layers.0.source.rate", 90)
    model.answers = [{"title": "Other", "category": "ambient", "design": denser}]
    run, _ = drive(runtime, "sfx.standard", {"prompt": "more of them", "takes": 1, "context": {"assetId": first["id"], "assetName": "Grains"}})
    row, = delivered(store, run)
    task, kept = model.task(0), make.of_asset(store, row["id"])
    assert task["currentDesign"] == STREAM and task["request"] == "grains fall" and task["change"] == "more of them" and marks(task) == ["CURRENT"]
    assert kept["design"] == denser and kept["seed"] == 9 and kept["prompt"] == "grains fall"
    assert row["name"] == "Grains" and row["loop"] and library.get(store, first["id"])  # the old one stays


def test_only_the_marked_layer_changes_unless_the_model_says_why(runtime, store, model):
    first = make.save(store, PIPE, {}, name="Pipe", category="sfx", prompt="a pipe is struck", seed=3)[0]
    marked, other = (layer["name"] for layer in PIPE["layers"][:2])
    context = {"assetId": first["id"], "layer": marked}
    one_, both = changed(PIPE, "layers.0.gain", -7), changed(changed(PIPE, "layers.0.gain", -7), "layers.1.gain", -9)

    def answer(design, **more):
        return {"title": "T", "category": "sfx", "design": design, **more}

    model.answers = [answer(both), answer(one_)]
    run, _ = drive(runtime, "sfx.standard", {"prompt": "softer", "takes": 1, "context": context})
    assert make.of_asset(store, delivered(store, run)[0]["id"])["design"] == one_ and f"layers.{other}" in model.questions[1]
    # With the reason it is taken, and the person reads the reason.
    model.answers = [answer(both, outside="the two ring together")]
    run, _ = drive(runtime, "sfx.standard", {"prompt": "softer", "takes": 1, "context": context})
    assert make.of_asset(store, delivered(store, run)[0]["id"])["design"] == both
    assert any("the two ring together" in said for said in run["output"]["digest"]["notices"])


def test_a_marked_layer_is_designed_anew_and_the_rest_stays(runtime, store, model):
    """The feedback of a person on one take reaches the change of the marked layer, and the mark holds in it too."""
    first = make.save(store, PIPE, {}, name="Pipe", category="sfx", prompt="a pipe is struck", seed=3)[0]
    marked, other = (layer["name"] for layer in PIPE["layers"][:2])
    softer, other_too, anew = (changed(PIPE, "layers.0.gain", -7), changed(changed(PIPE, "layers.0.gain", -15), "layers.1.gain", -9),
                               changed(PIPE, "layers.0.gain", -15))
    model.answers, seen = [softer, planning.KEEP, other_too, anew], []

    def decide(request):
        seen.append(request["items"][0]["meta"]["sha256"])
        if len(seen) > 1:
            return {"action": "approve"}
        return {"action": "revise", "formValues": {"redesign": True, "listening": {
            "1": {"start": 0, "end": .05, "reject": True, "note": "too bright", "sha256": seen[0]}}}}

    run, asked = drive(runtime, "sfx.standard", {"prompt": "softer", "takes": 1, "context": {"assetId": first["id"], "layer": marked}}, decide, mode="key")
    assert make.of_asset(store, delivered(store, run)[0]["id"])["design"] == anew and len(asked) == 2
    task = model.task(2)
    assert task["currentDesign"] == softer and task["listening"]["human"]["listening"]["1"]["note"] == "too bright"
    assert "keep the rest" in task["change"] and f"layers.{other}" in model.questions[3]


def test_a_recording_is_changed_as_a_layer(runtime, store, model):
    old = imported(store)
    fuller = one({"type": "clip", "clip": "current", "from": 0, "to": 0.6}, seconds=0.6)
    fuller["layers"].append({"name": "air", "gain": -12, "source": {"type": "noise", "slope": 0}})
    model.answers = [fuller]
    run, _ = drive(runtime, "sfx.standard", {"prompt": "with some air", "takes": 1, "context": {"assetId": old["id"]}})
    row, = delivered(store, run)
    task = model.task(0)
    assert "current" in task["clips"] and task["measurements"]["current"]["tones"] and "RECORDING current" in marks(task)
    library.delete(store, old["id"])
    again = make.to_change(store, row["id"])
    assert again["design"] == fuller and make.checked(again["design"], again["clips"], store)["current"].shape[0] == round(0.6 * RATE)


# ------------------------------------------------------------------------------------------------------- what came along
def test_a_recording_alone_says_what_is_wanted_and_can_be_used(runtime, store, model):
    used = one({"type": "clip", "clip": "recording1", "from": 0, "to": 0.5}, seconds=0.5)
    model.answers = [used]
    run, _ = drive(runtime, "sfx.standard", {"prompt": "", "takes": 1, "attachments": [staged(store, "knock.wav", recording(), "audio")]})
    row, = delivered(store, run)
    task = model.task(0)
    assert task["clips"]["recording1"]["seconds"] == 0.6 and abs(task["measurements"]["recording1"]["tones"][0]["Hz"] - 700) < 8
    assert list(make.of_asset(store, row["id"])["clips"]["recording1"]) == ["recording"]
    assert set(state_of(runtime, run)) <= set(steps.SoundState.__annotations__)


def film(tmp_path):
    import cv2

    video = cv2.VideoWriter(str(tmp_path / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(20):
        video.write(np.full((48, 64, 3), i * 6, np.uint8))
    video.release()
    return (tmp_path / "clip.mp4").read_bytes()


def test_a_file_that_is_no_recording_fails_and_a_silent_video_is_said(runtime, store, model, tmp_path):
    run, _ = drive(runtime, "sfx.standard", {"prompt": "x", "attachments": [staged(store, "x.wav", b"no sound at all", "audio")]})
    assert run["status"] == "failed" and "x.wav" in run["error"] and not model.questions
    model.answers = [PIPE]
    run, _ = drive(runtime, "sfx.standard", {"prompt": "like this", "takes": 1, "attachments": [staged(store, "clip.mp4", film(tmp_path), "video")]})
    delivered(store, run)
    assert "REFERENCE at 0 s" in marks(model.task(0)) and "recording1" not in model.task(0)["clips"]
    assert any("clip.mp4" in note for note in run["output"]["digest"]["notices"])


def test_a_decoder_that_broke_down_says_nothing_about_the_video(runtime, store, model, tmp_path, monkeypatch):
    monkeypatch.setattr(files, "ffmpeg_path", lambda: "ffmpeg")
    ends = [(0xC0000005 if os.name == "nt" else -11, b"", b"", False), (0, b"", b"", True), (1, b"", b"Output file does not contain any stream", False)]
    monkeypatch.setattr(files.run_program, "run", lambda *a, **k: ends.pop(0))
    model.answers = [PIPE]
    given = {"prompt": "like this", "takes": 1, "attachments": [staged(store, "clip.mp4", film(tmp_path), "video")]}
    run, _ = drive(runtime, "sfx.standard", given)
    for left in (1, 0):
        assert run["status"] == "failed" and "ffmpeg" in run["error"] and not model.questions and len(ends) == left + 1
        runtime.recover(run["run_id"])
        while (run := runtime.records.run(run["run_id"]))["status"] not in ("completed", "failed"):
            time.sleep(0.05)
    delivered(store, run)
    assert any("does not contain any stream" in note for note in run["output"]["digest"]["notices"])


def test_manual_feedback_is_versioned_and_can_request_a_fresh_design(runtime, store, model, monkeypatch):
    monkeypatch.setattr(ai, "media_types", lambda *a, **kw: {"image/png"})
    model.answers = [PLATE, planning.KEEP, PIPE]
    calls = []

    def decide(request):
        calls.append(request)
        if len(calls) > 1:
            return {"action": "approve"}
        first, second = request["items"]
        version = second["meta"]["sha256"]
        assert "未做声音听审" in second["meta"]["review"]
        return {"action": "revise", "formValues": {"redesign": True,
                "listening": {"2": {"start": .01, "end": .04, "reject": True, "note": "rough", "sha256": version}},
                "comparison": {"a": version, "b": first["meta"]["sha256"], "choice": "neither", "note": "different attacks"}}}

    run, asked = drive(runtime, "sfx.standard", {"prompt": "unrelated words", "takes": 2}, decide)
    assert len(asked) == 2 and len(asked[1]["data"]["previous"]) == 2
    task = model.task(2)
    assert "currentDesign" not in task and task["listening"]["human"]["listening"]["2"]["note"] == "rough"
    assert task["listening"]["human"]["comparison"]["choice"] == "neither"
    assert make.of_asset(store, delivered(store, run)[0]["id"])["design"] == PIPE
    assert run["output"]["digest"]["requestedTakes"] == 2
