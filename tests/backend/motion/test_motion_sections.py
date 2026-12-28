"""Model-selected whole-body work through the real workflow and the real design solver."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from core_daemon import ai, blender, designing
from core_daemon.motion_design import design as planning, make, sections
from core_daemon.workflow import gates, registry
from test_motion_levels import BODY, actor, standing
from test_workflow_motion_design import delivered, drive, model, runtime, state_of, store  # noqa: F401


def part(key, start, end, *dependencies):
    return {"id": key, "from": start, "to": end, "goal": key, "needs": list(dependencies)}


def key(t, value):
    return {"t": t, "turn": [value, 0, 0]}


SHARED = {"seconds": 0.9, "loop": False, "beats": [{"t": 0, "name": "first", "shows": "start"}],
          "chest": [key(0, 0), key(0.3, 4), key(0.6, -3), key(0.9, 0)]}
JOBS = [part("a", 0, 0.3), part("b", 0.3, 0.6), part("c", 0.6, 0.9, "a")]


@pytest.mark.parametrize("bad", [[part("x", 0, 0.6), part("x", 0.6, 0.9)], [part("x", 0, 1)],
                                 [part("x", 0.5, 0.5)], [part("x", 0, .6), part("y", .55, .7)],
                                 [part("x", 0, .4, "y"), part("y", .4, .8, "x")], [part("x", 0, .7, "y")],
                                 [part("x", 0, .7, ["y"])], [True], []])
def test_bad_intervals_fail_before_any_child(bad):
    assert sections.problems(bad, .9)


def test_new_score_requires_explicit_reference_to_the_same_interval_and_never_inherits_keys():
    done = {row["id"]: {"chest": [key(row["from"] + .1, i)]} for i, row in enumerate(JOBS)}
    prior = {"shared": SHARED, "jobs": JOBS, "done": done}
    requested = {**JOBS[0], "referencePrevious": True}
    assert sections.problems([requested], .9)  # no previous plan
    for change in ({"id": "d"}, {"from": .05}, {"to": .26}, {"referencePrevious": "true"}):
        assert sections.problems([{**requested, **change}], .9, current=JOBS)
    jobs = [JOBS[1], requested, {**JOBS[2], "referencePrevious": False}]
    answer = {"title": "take", "category": "combat", "design": SHARED, "sections": jobs}
    result, errors = planning._answer(answer, {}, False, None, False, previous=SHARED, split=True, prior=prior)
    assert not errors
    plan = sections.fresh(SHARED, result["sections"], prior)
    assert plan["previous"] == {"a": done["a"]}
    assert plan["done"] == {}
    assert plan["jobs"] == [JOBS[1], JOBS[0], JOBS[2]]
    assert "referencePrevious" not in sections.explain(False)
    assert "referencePrevious" in sections.explain(True)


def test_a_worker_cannot_overwrite_the_clock_anchors_contacts_or_a_sibling():
    assert not sections.problems(JOBS, .9)
    for keys in [{"path": []}, {"leftFoot": [{"type": "stand", "at": [0, 0, 0], "from": .02, "to": .11}]},
                 {"chest": [key(.3, 10)]}, {"chest": [key(.45, 10)]}, {"chest": [key(.14, 1), key(.1, 2)]}]:
        assert sections.checked({"keys": keys}, JOBS[0], SHARED, {}, {})[1]
    common = {**SHARED, "head": [key(.1, 1)]}
    assert sections.checked({"keys": {"head": [key(.1, -2)]}}, JOBS[0], common, {}, {})[1]
    assert sections.revise({"shared": SHARED, "jobs": JOBS, "done": {"a": {}, "b": {}, "c": {}}},
                           [{"id": "a", "goal": "edit"}])["done"] == {"b": {}}


def test_shared_track_changes_validate_retained_keys_before_rework():
    done = {row["id"]: {"head": [key(row["from"] + .1, i)]} for i, row in enumerate(JOBS)}
    prior = {"shared": SHARED, "jobs": JOBS, "done": done}
    original = sections.merge(SHARED, done.values())

    def check(answer, mark=None):
        return planning._answer(answer, {}, False, mark, False, previous=original, split=True, prior=prior)

    for change in ({}, {"seconds": .8}, {"seconds": None}, {"beats": None}, {"chest": []}, {"missing": None},
                   {"head": [key(.1, 31)]}):
        assert check({"changes": change})[1]
    assert check({"changes": {"chest": None}, "retouch": []})[1]
    assert check({"changes": {"chest": None}, "retouch": [{"id": "missing", "goal": "x"}]})[1]
    mark = {"seconds": .9, "span": {"from": .3, "to": .6}}
    longer = {"changes": {"seconds": 1.3}}
    assert not check(longer)[1] and check(longer, mark)[1]
    assert check({**longer, "outside": " "}, mark)[1]
    explained = {**longer, "outside": "the requested extension changes the clock"}
    changed, wrong = check(explained, mark)
    assert not wrong and changed["outside"] == explained["outside"] and changed["shared"]["seconds"] == 1.3
    assert check(explained)[1] and check({"outside": "without an edit"}, mark)[1]
    fresh = {"head": [key(.1, 31)], "chest": None}
    result, problems = check({"changes": fresh, "retouch": [{"id": "a", "goal": "reverse"}]})
    assert not problems and result["shared"]["head"] == fresh["head"] and "chest" not in result["shared"]
    group = sections.revise(prior, result["retouch"], shared=result["shared"])
    assert group["done"] == {"b": done["b"]} and group["previous"] == {"a": done["a"], "c": done["c"]}
    assert original == sections.merge(SHARED, done.values()) and "head" not in SHARED


def test_shared_only_revision_solves_again_without_another_child_and_reopens_with_all_section_keys(runtime, store, model, monkeypatch):
    changed = [key(0, 1), key(.3, 5), key(.6, -1), key(.9, 2)]
    children, parents = [], []

    def answer(ctx, question, **kwargs):
        job = json.loads(question.splitlines()[-1])
        if "section" in job:
            part = job["section"]
            children.append(part["id"])
            return {"keys": {"chest": [key((part["from"] + part["to"]) / 2, 10)]}}
        parents.append(job)
        if not job.get("currentDesign"):
            return {"title": "before", "category": "combat", "design": SHARED, "sections": JOBS}
        return {"changes": {"chest": changed}}

    monkeypatch.setattr(designing, "ask_once", answer)
    run, _ = drive(runtime, "motion.standard", {"prompt": "one take"})
    record = delivered(store, run)
    saved = make.of_asset(store, record["id"])
    assert len(parents) == 2 and sorted(children) == ["a", "b", "c"]
    assert [row["turn"][0] for row in saved["design"]["chest"]] == [1, 10, 5, 10, -1, 10, 2]
    assert saved["sections"]["shared"]["chest"] == changed and len(saved["sections"]["done"]) == 3
    assert set(saved["sections"]) == {"shared", "jobs", "done"}
    assert state_of(runtime, run)["preview"]["clip"]["version"] == 2


def test_a_subframe_join_gets_the_pose_and_velocity_at_its_time_while_the_playhead_rounds_up():
    from core_daemon.motion_design import rig

    t = np.arange(10) / rig.FPS
    shift = np.column_stack([2 * t, np.zeros((len(t), 2))])
    for sign in (-1, 1):
        turns = rig.about(rig.Y, sign * t * 180)
        turns[5:] *= -1  # a sign change in the quaternion is not a reversal
        motion = rig.Motion({"Hips": turns}, np.tile([0., .9, 0.], (len(t), 1)))
        solved = SimpleNamespace(times=t, motion=motion, shift=shift)
        joins = sections.anchors([part("a", 0., .15), part("b", .15, .3)], solved)
        join = joins["a"]["to"]
        assert join == joins["b"]["from"] and join["frame"] == 5
        hips = join["joints"]["Hips"]
        np.testing.assert_allclose(hips["meters"], [.3, .9, 0])
        np.testing.assert_allclose(hips["metersPerSecond"], [2, 0, 0])
        np.testing.assert_allclose(hips["rotation"], rig.about(rig.Y, sign * 27), atol=1e-5)
        np.testing.assert_allclose(hips["degreesPerSecond"], [0, sign * 180, 0])


def test_designer_controls_parallel_intervals_and_retouches_only_the_dependency_closure(runtime, store, model, monkeypatch):
    calls, main = [], []

    def answer(ctx, question, **kwargs):
        task = json.loads(question.splitlines()[-1])
        if "section" not in task:
            main.append(task)
            if not task.get("currentDesign"):
                return {"title": "one take", "category": "combat", "design": SHARED, "sections": JOBS}
            if task.get("change") == planning.LOOK:
                return planning.KEEP
            return {"retouch": [{"id": "a", "goal": "edit"}]}
        job = task["section"]
        calls.append(task)
        changed = "previousKeys" in task
        return {"keys": {"chest": [key((job["from"] + job["to"]) / 2, -8 if changed else 8)]}}

    monkeypatch.setattr(designing, "ask_once", answer)
    # A note can ask the first section to set up a later event. Its explicit target wins over the time.
    notes = [{"frame": 16, "note": "edit the first", "target": "a"}]
    answers = iter([{"action": "revise", "formValues": {"frameNotes": notes}}, {"action": "approve"}])
    run, asked = drive(runtime, "motion.standard", {"prompt": "one take"}, lambda _: next(answers), mode="key")
    record = delivered(store, run)
    assert [row["id"] for row in asked[0]["data"]["frameTargets"]] == ["a", "b", "c"]
    assert asked[0]["data"]["frameTargetOptional"] and asked[1]["data"]["frameNotes"] == notes
    assert len(main) == 2  # a person chose the part, no replanning call
    assert "edit the first" in calls[3]["section"]["goal"] and "video frame 16" in str(calls[3]["pictures"])
    assert "video frame 16" not in str(calls[4].get("pictures"))
    assert [row["section"]["id"] for row in calls].count("a") == 2
    assert [row["section"]["id"] for row in calls].count("b") == 1
    assert [row["section"]["id"] for row in calls].count("c") == 2
    first = {row["section"]["id"]: row for row in calls[:3]}
    assert not first["a"].get("dependencies") and not first["b"].get("dependencies")
    assert first["a"]["boundaries"]["to"] == first["b"]["boundaries"]["from"]
    assert first["b"]["boundaries"]["from"]["joints"]["Hips"]["metersPerSecond"] == [0, 0, 0]
    assert first["c"]["dependencies"] == {"a": {"chest": [key(.15, 8)]}}
    assert calls[-1]["dependencies"] == {"a": {"chest": [key(.15, -8)]}}
    assert main[1]["currentSections"] == JOBS
    assert [row["turn"][0] for row in main[1]["currentDesign"]["chest"]] == [0, 8, 4, 8, -3, 8, 0]
    assert main[1]["sectionTimes"] == {name: {"chest": [pytest.approx(t)]} for name, t in zip("abc", (.15, .45, .75))}
    saved = make.of_asset(store, record["id"])
    assert [row["turn"][0] for row in saved["design"]["chest"]] == [0, -8, 4, 8, -3, -8, 0]
    assert set(saved["sections"]) == {"shared", "jobs", "done"}
    assert state_of(runtime, run)["design"] == saved["design"]
    # Opening this saved design retains both the shared timeline and editable ownership.
    calls.clear()
    changed, _ = drive(runtime, "motion.standard", {"prompt": "adjust again", "context": {"assetId": record["id"]}})
    delivered(store, changed)
    assert main[2]["currentDesign"] == saved["design"]
    joins = [row["what"] for row in state_of(runtime, run)["preview"]["measurements"] if row.get("joins")]
    assert joins and set(joins) <= set(main[2]["measuredProblems"])
    assert [row["section"]["id"] for row in calls] == ["a", "c"]


def test_a_targeted_auto_run_rechecks_the_full_body_after_revising_dependent_sections(runtime, store, model, monkeypatch):
    from core_daemon.motion_design.skin import Views

    actor_id = store.import_bytes(actor("female", 1.2), "raised-origin.glb", source="local", skeleton_standard=BODY)["id"]
    design = standing(-.36, -.18)
    jobs = [part("a", 0, .1), part("b", .1, .2), part("c", .2, .3, "a")]
    started, parents, children, films = [], [], [], []
    launch = runtime._create_child

    def dispatched(parent, link, spec):
        started.append(spec["key"])
        return launch(parent, link, spec)

    def answer(ctx, question, **kwargs):
        task = json.loads(question.splitlines()[-1])
        if "section" in task:
            job = task["section"]
            children.append((gates.context().run_id, task))
            angle = -9 if "previousKeys" in task else 8
            return {"keys": {"head": [key((job["from"] + job["to"]) / 2, angle)]}}
        parents.append(task)
        if not task.get("currentDesign"):
            return {"title": "two levels", "category": "locomotion", "design": design, "sections": jobs}
        if task.get("change") == "revise the shared pose":
            return {"changes": {"chest": [key(.1, 3)]}}
        if task.get("change") == planning.LOOK and "chest" in task["currentDesign"]:
            # Reassess the surface folds of the edited character without requesting another section.
            return planning.KEEP
        return {"retouch": [{"id": "a", "goal": "reverse the inclination"}]}

    def assess(ctx, instruction, check, **kwargs):
        files = kwargs["files"]
        assert "preview.mp4" in files and any(name.endswith(".png") for name in files)
        assert '"currentSections"' in instruction and '"currentDesign"' in instruction
        assert '"measurements"' in instruction and '"leftFoot"' in instruction and '"rightFoot"' in instruction
        films.append(files["preview.mp4"])
        first = len(films) == 1
        assert ('"previousJoinMeasurements"' in instruction) is (not first)
        assert "impact or a reversal" in instruction
        result = {"decision": "revise" if first else "accept", "observation": "head moved", "start": 0., "end": .1,
                  "correction": "change the inclination" if first else ""}
        return SimpleNamespace(value=check(result), by=ai.Helper("channel", "id", "label", "model"))

    monkeypatch.setattr(runtime, "_create_child", dispatched)
    monkeypatch.setattr(designing, "ask_once", answer)
    monkeypatch.setattr(ai, "media_types", lambda *_args, **_kwargs: {"video/mp4", "image/png"})
    monkeypatch.setattr(ai, "media_identity", lambda *_args, **_kwargs: "channel")
    monkeypatch.setattr(ai, "ask", assess)
    run, asks = drive(runtime, "motion.standard", {"prompt": "turn the head", "context": {"targetModelId": actor_id}})
    record = delivered(store, run)
    assert not asks and len(films) == 2 and films[0] != films[1]
    assert started == ["a", "b", "c", "a", "c"]
    assert len({run_id for run_id, _ in children} - {run["run_id"]}) == 5
    assert len(parents) == 2 and "change the inclination" in str(parents[-1]["measuredProblems"])
    assert all("head" not in task["shared"] for _, task in children)
    assert all(set(task.get("dependencies", {})) == set(task["section"]["needs"]) for _, task in children)
    assert children[-1][1]["dependencies"]["a"]["head"] == [key(.05, -9)]
    result = make.of_asset(store, record["id"])
    assert [k["turn"][0] for k in result["design"]["head"]] == [-9, 8, -9]
    assert result["design"]["leftFoot"] == design["leftFoot"]
    views = Views(store.read_asset_bytes(record["id"]), skeleton_standard=BODY)
    offsets = views.clip.floor_offsets()
    for side in ("left", "right"):
        np.testing.assert_allclose(views.low[side], 1.2 + offsets[side + "_foot"], atol=1e-4)
    assert np.all(views.low["right"] - views.low["left"] > .15)
    # On reopening the delivered character, join readings come from its saved surface.
    # Editing only the shared pose runs the full review again without discarding any section.
    before = state_of(runtime, run)["preview"]
    changed, _ = drive(runtime, "motion.standard", {"prompt": "revise the shared pose", "context": {"assetId": record["id"]}})
    edited = make.of_asset(store, delivered(store, changed)["id"])
    old = state_of(runtime, changed)["given"]
    assert old["surface"] and old["measurements"] == before["measurements"]
    assert edited["sections"]["done"] == result["sections"]["done"] and len(children) == 5
    assert edited["design"]["chest"] == [key(.1, 3)] and len(films) == 3


def test_new_target_is_reviewed_without_the_previous_characters_velocity_baseline():
    from core_daemon.workflow.motion_steps import design_steps

    scopes = []

    def assess(_path, **options):
        scopes.append(options["scope"])
        return {"decision": "accept"}

    reading = {"what": "earlier event", "joins": [.4]}
    state = {"design": SHARED, "assetId": "old", "modelId": "new", "prompt": "move", "plan": {},
             "given": {"surface": True, "measurements": [reading]}}
    shown = {"surface": True, "reviewPath": "clip", "clip": {"count": 28}, "issues": [], "measurements": []}
    review = SimpleNamespace(skipped=True, assess=assess)
    design_steps._assess(None, state, shown, review, None)
    assert "earlier event" not in scopes[-1]
    design_steps._assess(None, {**state, "modelId": "old"}, shown, review, None)
    assert "earlier event" in scopes[-1] and "impact or a reversal" in scopes[-1]


def test_simple_change_can_leave_every_other_track_byte_for_byte_and_v2_inputs_still_reopen():
    def check(raw):
        return planning._answer(raw, {}, False, None, False, previous=SHARED, split=True)

    reply = {"title": "new", "category": "combat", "changes": {"head": [key(.4, 3)]}}
    merged, errors = check(reply)
    assert not errors and merged["design"] == {**SHARED, "head": [key(.4, 3)]} and "head" not in SHARED
    for bad in [{"seconds": None}, {"absent": None}, {"head": [key(1.1, 1)]}, {"invented": False}]:
        assert check({**reply, "changes": bad})[1]
    definition = registry.get("motion.standard")
    given = {"prompt": "keep", "context": {"targetModelId": "body"}, "cli": "agy", "cliModel": "chosen"}
    assert definition.takes_input_of(2) and definition.migrate_input(given, 2) == given
    assert not definition.accepts_checkpoint(2, given)


def test_computed_keys_respect_section_ownership_and_the_finished_design_reopens_as_data(runtime, store, model, monkeypatch):
    calls, questions = [], []
    added = {"chest": [key(0.16, 6)]}
    outside = {"chest": [key(0.8, 16)]}

    def run(_source, job, *, writes, **kwargs):
        calls.append(job["variable"])
        assert job["before"] is None
        result = SHARED if job["variable"] == "design" else outside if len(calls) == 2 else added
        writes[0].write_text(json.dumps(result), encoding="utf-8")

    def answer(ctx, question, **kwargs):
        questions.append(question)
        if len(questions) == 1:
            return {"title": "start", "category": "combat", "script": f"design = {SHARED!r}", "sections": [JOBS[0]]}
        if len(questions) == 2:
            return {"script": "import os"}
        if len(questions) == 3:
            assert "not allowed" in question
            return {"script": f"keys = {outside!r}"}
        if len(questions) == 4:
            assert "# Correction" in question
            return {"script": f"keys = {added!r}"}
        return planning.KEEP

    monkeypatch.setattr(blender, "run_source", run)
    monkeypatch.setattr(designing, "ask_once", answer)
    run, _ = drive(runtime, "motion.standard", {"prompt": "lift both arms"})
    saved = make.of_asset(store, delivered(store, run)["id"])
    assert calls == ["design", "keys", "keys"] and len(questions) == 5
    assert saved["sections"]["done"] == {"a": added}
    assert saved["design"] == sections.merge(SHARED, [added]) and "script" not in saved
