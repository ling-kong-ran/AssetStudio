"""What asks an AI at the same time today still does: nothing waits for something it has nothing to do with.

No clock decides here. A stand-in answers none of the calls before all that belong to a test have arrived (`place.together`), so a
test passes only when they really are under way together, on a busy computer as on an idle one.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import ai_engines as engines
import image_channel
from ai_engines import runs, store  # noqa: F401
from ai_stand_ins import PROGRAMS, WAIT_S, Work, draws, good, needs_programs, only_this_computer, place, png, programs  # noqa: F401
from core_daemon import component_sheets, concept_drafts, live_turns, local_reconstruction, production, reference_jobs
from core_daemon.ai.flow import editor
from core_daemon.vfx import review, schema
from core_daemon.workflow import registry
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import WorkflowRuntime
from test_local_reconstruction import _asymmetric_sheet
from workflow_fixture import wait_for

pytestmark = needs_programs
FIXTURES = Path(__file__).parents[1] / "fixtures/vfx"


@pytest.fixture
def ready(store, place, programs):
    """Every program, a dialogue channel and an image channel. A program answers with what any of the callers here can use."""
    found = programs(*PROGRAMS)
    engines.programs_allowed(store, "claude", custom=found["custom"])
    engines.channel(store, "own", place.at("own"), protocol="anthropic")
    engines.channel(store, "painter", place.at("painter", "/v1"), protocol="openai_image", capability="image")

    def answer(call):
        if call.kind != "program":
            return '{"parts": []}' if call.kind == "chat" else None
        return draws(call) or [["leave", ["output.glb", ""]], ["leave", ["build.py", ""]], ["say", '{"parts": []}']]

    place.answer = answer
    return found


# What a step of a run may ask for. Each is asked with a number, so that no two are the same request.
OF_A_RUN = {
    "3D questions": lambda i: engines.model_question(f"question {i}", cli="claude"),
    "3D questions of three programs": lambda i: engines.model_question(f"question {i}", cli=("claude", "codex", "antigravity")[i % 3]),
    "sessions that build a model": lambda i: engines.model_session(f"part {i}", cli="codex"),
    "pictures of the channel": lambda i: engines.picture_of_a_run(f"picture {i}", f"picture-{i}"),
    "pictures of three programs": lambda i: engines.picture_of_a_program(f"picture {i}", f"picture-{i}", cli=("codex", "antigravity", "claude")[i % 3]),
    "a mixture": lambda i: [OF_A_RUN["3D questions"], OF_A_RUN["sessions that build a model"], OF_A_RUN["pictures of the channel"],
                            OF_A_RUN["pictures of three programs"]][i % 4](i),
}


@pytest.mark.parametrize("what", OF_A_RUN)
def test_the_parts_of_one_run(runs, ready, place, what):
    met = place.together(4)
    run = runs.start(lambda part: OF_A_RUN[what](part), parts=4)
    wait_for(lambda: runs.status(run) in ("completed", "failed"), WAIT_S * 2)
    assert runs.status(run) == "completed", runs.error(run)
    assert met.met and met.together == 4


@pytest.mark.parametrize("what", OF_A_RUN)
def test_different_runs(runs, ready, place, what):
    met = place.together(5)
    started = [runs.start(lambda _part, i=i: OF_A_RUN[what](i)) for i in range(5)]
    for run in started:
        wait_for(lambda: runs.status(run) in ("completed", "failed"), WAIT_S * 2)
        assert runs.status(run) == "completed", runs.error(run)
    assert met.met and met.together == 5


def test_no_more_steps_at_once_than_the_runtime_has_workers(store, ready, place):
    """The one limit all runs share. It is the same for a session, a question and a picture."""
    few = engines.Runs(WorkflowRuntime(store, workers=2))
    try:
        held = place.hold()
        started = [few.start(lambda _part, i=i: OF_A_RUN["a mixture"](i)) for i in range(3)]
        held.wait(2)
        held.no_more_than(2)
        held.release()
        for run in started:
            wait_for(lambda: few.status(run) == "completed", WAIT_S)
        assert held.together <= 2 and len(place.of("program", "picture")) == 3
    finally:
        few.close()


@pytest.mark.parametrize("programs_used", [["claude"] * 3, ["codex", "antigravity", "gemini"]])
def test_different_workshops(runs, ready, place, programs_used):
    """The real workflows of the workshops: in three an agent works, two ask the channel for a design, one has a concept drawn."""
    registry.load_builtin()
    designs = ("sfx.make", "vfx.standard")
    works = {**{f"agent {i}": ("motion.tools", cli) for i, cli in enumerate(programs_used)},
             **{shop: (shop, None) for shop in (*designs, "model_3d.standard")}}
    met = place.together(len(works))
    started = [runs.runtime.start(shop, {"prompt": f"for {name}", **({"cli": cli} if cli else {})})["run_id"] for name, (shop, cli) in works.items()]
    met.wait(len(works))
    assert met.met and met.together == len(works)
    assert {name: call.name for call in met.calls for name in works if f"for {name}" in call} == {
        **{f"agent {i}": cli for i, cli in enumerate(programs_used)}, **dict.fromkeys(designs, "own"), "model_3d.standard": "painter"}
    for run in started:
        runs.runtime.cancel(run)


def turn(store, cli="claude", scope="vfx"):
    return live_turns.create("a turn", store=store, scope=scope, cli=cli)[0]["id"]


@pytest.fixture
def outside(store, ready, place, tmp_path):
    """Everything that is asked outside of a run, as (name, function of a number)."""
    (tmp_path / "given.png").write_bytes(png())
    Records(store)  # the app has opened its records before anybody asks for anything
    engines.channel(store, "reader", place.at("reader", "/v1"), protocol="openai", model="model-b")
    engines.channel(store, "own", place.at("own"), protocol="anthropic")

    def part(i):
        folder = tmp_path / f"part-{i}"
        folder.mkdir()
        failure, _ = engines.part_of_old_job(store, f"part {i}", folder, ready["claude"], cli="claude", cancel=engines.stop_event())
        assert failure is None

    return {
        "a session in a workshop": lambda i: engines.workshop_session(store, f"session {i}", cli="claude", folder=tmp_path / f"work-{i}", turn=turn(store)),
        "the assistant with a program": lambda i: engines.assistant_session(store, f"talk {i}", cli="codex", talk=f"talk-{i}"),
        "a question to a program": lambda i: engines.program_question(store, f"question {i}", cli="antigravity", model="gemini-4-neon-low"),
        "a question to the channel": lambda i: engines.question(store, f"question {i}"),
        "the assistant with the channel": lambda i: engines.conversation(store, f"talk {i}"),
        "a picture": lambda i: engines.picture(store, f"picture {i}"),
        "a picture after a reference": lambda i: engines.picture(store, f"picture {i}", references=[tmp_path / "given.png"]),
        "a picture a session orders": lambda i: engines.ordered_picture(store, turn(store), f"picture {i}"),
        "a part of an older 3D task": part,
    }


def test_everything_else_at_once(outside, place):
    met = place.together(len(outside))
    good(Work(*(lambda ask=ask, i=i: ask(i) for i, ask in enumerate(outside.values()))).results(WAIT_S * 2))
    assert met.met and met.together == len(outside)


@pytest.mark.parametrize("what", ["a session in a workshop", "the assistant with a program", "a question to a program", "a question to the channel",
                                  "the assistant with the channel", "a picture", "a picture after a reference", "a part of an older 3D task"])
def test_several_of_a_kind(outside, place, what):
    met = place.together(8)
    good(Work(*(lambda i=i: outside[what](i) for i in range(8))).results(WAIT_S * 2))
    assert met.met and met.together == 8


@pytest.mark.parametrize("protocol", ["openai_image", "gemini_image", "mcp_image"])
def test_pictures_of_every_protocol(store, ready, place, protocol):
    """An MCP server is asked in a session of its own for each picture."""
    address = {"openai_image": "/v1", "gemini_image": "", "mcp_image": "/mcp"}[protocol]
    engines.channel(store, "painter", place.at("painter", address), protocol=protocol, capability="image", model="draw")
    met = place.together(6)
    good(Work(*(lambda i=i: engines.picture(store, f"picture {i}") for i in range(6))).results(WAIT_S * 2))
    assert met.met


def test_the_drawings_of_different_concept_drafts(store, outside, place):
    met = place.together(4)
    drafts = good(Work(*(lambda i=i: concept_drafts.propose(store, description=f"a crate {i}", count=1) for i in range(4))).results(WAIT_S * 2))
    assert met.met and all(len(draft["candidates"]) == 1 for draft in drafts)


# ------------------------------------------------------------------------------------------------ limits there are today


@pytest.fixture
def effect(monkeypatch):
    """The input of a run for an effect with six textures. `drawn` is set when it has them all and would film the effect."""
    def film(*_, **__):
        drawn.set()
        raise engines.Problem(500, "This test ends here")

    drawn = threading.Event()
    monkeypatch.setattr(review, "capture", film)
    graph = json.loads((FIXTURES / "shield.json").read_text(encoding="utf-8"))["graph"]
    layer = next(x for x in graph["layers"] if (x.get("look") or {}).get("mask"))
    layers = []
    for i in range(6):
        copy = json.loads(json.dumps(layer))
        copy["id"], copy["look"]["mask"] = f"{layer['id']}_{i}", {"type": "image", "texture": f"sign_{i}", "grid": [1, 1], "cycles": 1}
        layers.append(copy)
    graph["layers"] = layers
    graph["textures"] = {f"sign_{i}": {"prompt": f"sign {i}"} for i in range(6)}
    return SimpleNamespace(drawn=drawn, input={"prompt": "signs", "graph": graph, "name": "Signs", "category": schema.CATEGORIES[0]})


@pytest.mark.parametrize("painter", ["the channel", "a program"])
def test_four_textures_of_an_effect_at_once(runs, store, ready, place, effect, painter):
    if painter == "a program":
        engines.no_channel(store, "painter")
        engines.programs_allowed(store, "codex")
    registry.load_builtin()
    held = place.hold()
    runs.runtime.start("vfx.standard", effect.input)
    held.wait(4)
    held.no_more_than(4)
    held.release()
    assert effect.drawn.wait(WAIT_S)
    assert held.together == 4 and len(place.of("program", "picture")) == 6


def test_the_textures_of_two_effects_do_not_share_the_four_places(runs, store, ready, place, effect):
    registry.load_builtin()
    met = place.together(8)
    for _ in range(2):
        runs.runtime.start("vfx.standard", effect.input)
    met.wait(8)
    assert met.met and met.together == 8


def test_two_motions_from_words_at_once(store, ready, place):
    """These wait in the queue for the work on motions, which has two workers."""
    held = place.hold()
    queue = production.ProductionJobManager(store)
    jobs = [queue.submit("motion_text", lambda i=i: engines.question(store, f"jump {i}")) for i in range(3)]
    held.wait(2)
    held.no_more_than(2)
    held.release()
    held.wait(3)
    for job in jobs:
        wait_for(lambda: queue.get_status(job)["status"] in ("succeeded", "failed"), WAIT_S)
    assert held.together <= 2


@pytest.fixture
def flow(store, monkeypatch, tmp_path):
    """Google Flow with a browser that stays in the picture it draws until it is told to go on."""
    Image.new("RGB", (2048, 2048), "#507090").save(tmp_path / "drawn.png")
    seen = image_channel.flow(monkeypatch, store, tmp_path / "drawn.png")
    seen.inside, seen.most, seen.go_on, lock, collect = 0, 0, threading.Event(), threading.Lock(), editor.collect

    def waits(*args, **options):
        with lock:
            seen.inside += 1
            seen.most = max(seen.most, seen.inside)
        try:
            assert seen.go_on.wait(WAIT_S)
            return collect(*args, **options)
        finally:
            with lock:
                seen.inside -= 1

    monkeypatch.setattr(editor, "collect", waits)
    return seen


def test_google_flow_draws_one_picture_at_a_time_and_holds_up_nothing_else(store, outside, place, flow):
    """It has one browser. Whatever does not need it goes on."""
    drawing = Work(*(lambda i=i: engines.picture(store, f"picture {i}") for i in range(3)))
    wait_for(lambda: flow.inside)
    others = ["a session in a workshop", "the assistant with a program", "a question to a program", "a question to the channel",
              "the assistant with the channel", "a part of an older 3D task"]
    met = place.together(len(others))
    good(Work(*(lambda what=what: outside[what](1) for what in others)).results(WAIT_S))
    assert met.met and flow.inside == 1 and not any(drawing.over(i) for i in range(3))
    flow.go_on.set()
    assert all(isinstance(made, bytes) for made in good(drawing.results()))
    assert flow.most == 1 and flow.submitted == 3


def test_the_same_order_twice_at_once_is_one_picture(store, outside, place):
    """An agent repeats a call whose answer it has lost: the second gets the picture of the first."""
    whose, held = turn(store), place.hold()
    both = Work(*(lambda: engines.ordered_picture(store, whose, "the same") for _ in range(2)))
    held.wait(1)
    held.no_more_than(1)
    held.release()
    first, second = good(both.results())
    assert first == second and len(place.of("picture")) == 1


# ------------------------------------------------------------------------------------------------ unrelated work never waits


def at_once(met):
    """All the calls came, and all were under way together."""
    assert len(met.calls) == met.count and not met.missed


BRIEFLY = 5.0  # how long the first call waits for the others


def test_pictures_ordered_by_different_sessions(store, outside, place):
    met = place.together(33)
    whose = [turn(store) for _ in range(33)]
    good(Work(*(lambda i=i: engines.ordered_picture(store, whose[i], f"picture {i}") for i in range(33))).results(WAIT_S * 2))
    at_once(met)


def test_the_part_drawings_of_two_older_3d_tasks(store, outside, place, tmp_path):
    """The image channel makes them in the background."""
    met = place.together(2, seconds=BRIEFLY)
    for i in range(2):
        Image.new("RGB", (300, 300), (40 * i, 90, 90)).save(tmp_path / f"whole-{i}.png")
        spec = {"id": f"part{i}", "description": f"part {i} alone", "details": ["two rivets", "a slot"], "seed": 7}
        assert component_sheets.component_views(store, ref_image_path=str(tmp_path / f"whole-{i}.png"), target_length=2.0,
                                                components=[spec])["stage"] == "generating"
    met.wait(2)
    at_once(met)


def test_two_older_3d_tasks(store, outside, place, tmp_path):
    met = place.together(2, seconds=BRIEFLY)
    good(Work(*(lambda i=i: engines.old_job(store, f"crate {i}", tmp_path / "given.png", cli="claude") for i in range(2))).results())
    at_once(met)


def test_the_views_of_two_concept_pictures(store, outside, place, tmp_path, monkeypatch):
    drawn = _asymmetric_sheet(tmp_path / "drawn.png").read_bytes()
    place.answer = lambda call: drawn
    met = place.together(2, seconds=BRIEFLY)

    def views(i):
        Image.new("RGB", (300, 300), (40 * i, 90, 90)).save(tmp_path / f"concept-{i}.png")
        return reference_jobs.start_concept(store, source_path=tmp_path / f"concept-{i}.png", name=f"concept {i}",
                                           material_plan={"metallic": 0.1, "roughness": 0.6})

    jobs = good(Work(*(lambda i=i: views(i) for i in range(2))).results())
    at_once(met)
    assert [job["stage"] for job in jobs] == ["review"] * 2, jobs

    # So is the arithmetic that makes the models of them.
    both = threading.Barrier(2, timeout=BRIEFLY)

    def reconstruct(store, *, name, **_):
        both.wait()
        return {"asset": {"id": name}, "path": "", "stats": {}}

    monkeypatch.setattr(local_reconstruction, "reconstruct", reconstruct)
    made = good(Work(*(lambda job=job: reference_jobs.approve_concept(store, job["id"]) for job in jobs)).results())
    assert [job["stage"] for job in made] == ["completed"] * 2, made
