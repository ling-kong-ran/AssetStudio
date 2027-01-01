"""The surfaces of a new model are designed, sampled and accepted from the concept alone, and put on the plan afterwards."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from core_daemon import ai, material_center as center
from core_daemon.workflow.model3d import material_line as line, module_plan
from _workflow_model3d_helpers import run_context
from test_material_tiles import PARAMS, SOURCE, lab, new_sample  # noqa: F401

BLUE = ["445566", .6, .1, {}]
OTHER = {"designation": {"substance": "clay", "finish": "fired", "tone": "blue"}}


@pytest.fixture
def work(lab, monkeypatch, tmp_path):  # noqa: F811
    ctx, batches = lab
    concept = tmp_path / "concept.png"
    Image.new("RGB", (64, 64), "gray").save(concept)
    state = {"inputKind": "concept", "conceptPath": str(concept), "prompt": "a thing"}
    asked, answers = [], []

    def ask(ctx, question, check, *, files, **options):
        asked.append((question, set(files), options))
        return SimpleNamespace(value=check(answers.pop(0)))

    monkeypatch.setattr(ai, "ask", ask)
    with run_context(ctx.store, max_rework=1) as ctx2:
        yield SimpleNamespace(ctx2=ctx2, store=ctx.store, state=state, asked=asked, answers=answers, ctx=ctx, batches=batches)


def study(work, designed, *reviews):
    work.answers[:] = [designed, *reviews]
    state = {**work.state, **line.study_surfaces(work.state)}
    while True:
        state.update(line.study_samples(state))
        state.update(line.study_review(state))
        if line.route_study_review(state) is None:
            assert not work.answers
            return state


def accepts(*marks):
    return {"surfaces": {mark: {"decision": "accept", "observation": "same"} for mark in marks}}


def test_only_what_an_independent_look_accepts_enters_the_library(work):
    no = {"decision": "revise", "observation": "too rough"}
    state = study(work, {"palette": {"a": PARAMS, "b": BLUE}, "materialSources": {"a": SOURCE, "b": OTHER}},
                  {"surfaces": {"a": {"decision": "accept", "observation": "same"}, "b": no}, "palettePatch": {"b": {"roughness": .2}}},
                  {"surfaces": {"b": no}, "palettePatch": {"b": {"roughness": .1}}})
    assert state["palette"]["b"][1] == .2  # the limit ended it: the values that were sampled stay
    assert [row["id"] for row in center.library(work.store)["items"]] == [state["versions"]["a"]["version"]]
    assert state["versions"]["a"]["accepted"] and not state["versions"]["b"]["accepted"]
    assert center.version(work.store, state["versions"]["b"]["version"])["parent"]
    reviews = [row for row in work.asked if "samples.png" in row[1]]
    assert len(reviews) == 2 and all(options["review"] for _, _, options in reviews)
    line.checked(work.store, state["sources"], state["palette"], state["versions"])


def test_an_accepted_material_is_reused_without_a_sample_or_a_second_look(work):
    key = new_sample(work.ctx)["version"]
    center.accept(work.store, key)
    made = list(work.batches)
    state = study(work, {"palette": {}, "materialSources": {"a": {"version": key}}})
    assert work.batches == made and state["versions"]["a"]["version"] == key
    assert "library.png" in work.asked[0][1]


@pytest.mark.parametrize("raw", [
    {"surfaces": {}}, {"surfaces": {"a": {"decision": "accept", "observation": ""}}},
    {"surfaces": {"a": {"decision": "revise", "observation": "x"}}},
    {"surfaces": {"a": {"decision": "revise", "observation": "x"}}, "palettePatch": {"a": {}}},
    {"surfaces": {"a": {"decision": "fine", "observation": "x"}}}])
def test_a_look_without_a_usable_answer_accepts_nothing(work, raw):
    with pytest.raises(ValueError):
        study(work, {"palette": {"a": PARAMS}, "materialSources": {"a": SOURCE}}, raw)
    assert not center.library(work.store)["items"]


def test_time_that_is_left_goes_into_what_was_not_accepted(work, monkeypatch):
    no = {"surfaces": {"b": {"decision": "revise", "observation": "too rough"}}}
    designed = {"palette": {"b": BLUE}, "materialSources": {"b": OTHER}}

    def patched(*values):
        return [{**no, "palettePatch": {"b": {"roughness": value}}} for value in values]
    work.ctx2.waited_for = lambda: False
    state = study(work, designed, *patched(.2, .3, .4, .5), accepts("b"))
    assert state["palette"]["b"][1] == .5 and state["versions"]["b"]["accepted"] and not state["settled"]
    most = line.const("model3d.study_rounds")
    state = study(work, designed, *patched(*(.2 + .02 * n for n in range(most + 1))))
    assert not state["versions"]["b"]["accepted"]
    work.ctx2.max_rework = 0  # nobody asked for any rework
    study(work, designed, *patched(.2))


@pytest.mark.parametrize("step", ["samples", "review"])
def test_it_ends_at_once_when_the_run_needs_the_materials(work, step, monkeypatch):
    no = {"surfaces": {"b": {"decision": "revise", "observation": "too rough"}}}
    work.ctx2.waited_for = lambda: False
    work.answers[:] = [{"palette": {"b": BLUE}, "materialSources": {"b": OTHER}},
                       *({**no, "palettePatch": {"b": {"roughness": value}}} for value in (.2, .3))]
    state = {**work.state, **line.study_surfaces(work.state)}
    for _ in range(2):
        state.update(line.study_samples(state))
        state.update(line.study_review(state))
    assert state["settled"] and state["palette"]["b"][1] == .3
    if step == "review":
        state.update(line.study_samples(state))
    asked = len(work.asked)
    work.ctx2.waited_for = lambda: True
    monkeypatch.setattr(ai, "ask", lambda ctx, *_, **__: ctx.check_cancelled())
    state.update(line.study_samples(state) if step == "samples" else line.study_review(state))
    assert line.study_review(state) == {"revise": []} and line.route_study_review(state) is None and len(work.asked) == asked
    assert state["palette"]["b"][1] == .2  # what was looked at last, with its own sample
    line.checked(work.store, state["sources"], state["palette"], state["versions"])


def planned(**surfaces):
    design = {"titles": {"m": "M"}, "surfaces": surfaces}
    return {"modulePlan": design, "order": ["p", "q"], "components": {
        "p": {"label": "p", "description": "first", "material": " ".join(surfaces)},
        "q": {"label": "q", "description": "second", "material": next(iter(surfaces))}}}


def test_marks_of_both_sides_meet_only_through_the_answer(work):
    state = study(work, {"palette": {"a": PARAMS, "b": BLUE}, "materialSources": {"a": SOURCE, "b": OTHER}}, accepts("a", "b"))
    studied = line.study_output(state)
    words = SOURCE["designation"]
    # the plan's "a" is not the study's "a"
    given = {**work.state, **planned(a=OTHER["designation"], shell=words, rim=words), "surfaceStudy": studied}
    match = line._match_child(given, line._sampled(studied["versions"]))["input"]
    work.answers[:] = [{"surfaces": {"a": {"sample": "b"}, "shell": {"sample": "a"}, "rim": {"palette": ["112233", .4, 0, {}]}}}]
    given["surfaceMatches"] = line.match_output(line.match_surfaces(match))
    design = line.bind_materials(given)["modulePlan"]
    assert "surfaces" not in design and design["palette"]["a"][0] == "445566" and design["palette"]["shell"][0] == PARAMS[0]
    assert set(design["materialVersions"]) == {"a", "shell"}
    job, = line.children({**given, "modulePlan": design}).values()
    assert set(job["input"]["sources"]) == {"rim"}  # only what no sample shows is made now
    for wrong in ({"a": {"sample": "b"}}, {"a": {"sample": "nobody"}, "shell": {"sample": "a"}, "rim": {"sample": "a"}},
                  {"a": {}, "shell": {"sample": "a"}, "rim": {"sample": "a"}}):
        work.answers[:] = [{"surfaces": wrong}]
        with pytest.raises(ValueError):
            line.match_surfaces(match)
    assert line.bind_materials({"modulePlan": design}) == {} == line.wait_materials({"modulePlan": design, "surfaceStudy": studied})


def test_surfaces_are_matched_beside_a_correction_of_the_placements(work, monkeypatch):
    given = {**work.state, **planned(shell=SOURCE["designation"])}
    assert line.match_ahead(given) == {} and not work.ctx2.started  # there is no sample yet
    early, late = ({"b": {"version": name, "accepted": False}} for name in ("one", "two"))
    work.ctx2.peeked["study", line.STUDY] = {"versions": early}
    begun = line.match_ahead(given)
    child, = work.ctx2.started
    assert child["input"]["versions"] == {"b": "one"} == begun["surfaceMatching"]["versions"]
    studied = {"sources": {}, "palette": {}, "versions": late}
    monkeypatch.setattr(line, "checked", lambda *_: None)
    waits = []

    def wait(needs, done, make, receive, *, whole):
        assert whole  # with a single chain the second link is only started then
        waits.append(needs)
        for key in needs:
            waits.append(make(key))
            receive({"key": key, "output": studied if key == line.STUDY else {"chosen": {"shell": "b"}, "own": {}}})
    monkeypatch.setattr(line.gates, "wait_plan", wait)
    moved = {**given, **begun, "components": {k: {**c, "placements": ["moved"]} for k, c in given["components"].items()}}
    assert line.wait_materials(moved) == {"surfaceStudy": studied, "surfaceMatches": {"chosen": {"shell": "b"}, "own": {}}}
    assert waits[0] == {line.STUDY: [], child["key"]: []} and waits[2] == child
    # Another plan has another question, asked once the study is done.
    other = {**moved, **planned(shell=OTHER["designation"])}
    waits.clear()
    line.wait_materials(other)
    key, = set(waits[0]) - {line.STUDY}
    assert key != child["key"] and waits[0][key] == [line.STUDY] and waits[2]["input"]["versions"] == {"b": "two"}


def test_who_has_a_use_for_a_study(work, monkeypatch):
    base = work.state
    child = line.study_child(base)
    assert child and not set(child["input"]) & {"components", "camera", "sheetPath", "modulePlan"}
    for other in ({"inputKind": "sheet"}, {"sheetPath": "x.png"}, {"context": {"kind": "edit"}}, {"assetType": "organic_character"}):
        assert line.study_child({**base, **other}) is None and not line.studying({**base, **other})
    assert line.studying(base) and line.studying({**base, **planned(a={})})
    assert not line.studying({**base, "modulePlan": {"palette": {}}}) and not line.studying({**base, "surfaceStudy": {"palette": {}}})
    stopped = []
    monkeypatch.setattr(line.gates, "stop_started", lambda *names: stopped.append(names))
    assert line.wait_materials({**base, "modulePlan": None}) == {} and stopped == [("study", line.STUDY)]


def test_the_plan_names_surfaces_without_giving_values():
    short, full = (module_plan.lead_request(2, 4, surfaces=value) for value in (True, False))
    assert '"surfaces":' in short and module_plan.PALETTE_GUIDE not in short and "rrggbb" not in short
    assert module_plan.PALETTE_GUIDE in full and module_plan.SURFACES_ONLY[0] not in full and len(short) < len(full)
