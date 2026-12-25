"""At every step of every workflow a run can be stopped, killed, refused or broken, goes on from there, and can be done again.

The workflows and steps come from the registry: a step that none of the ways in every_step_flows.py reaches fails here, and so does
a question to the outside that nobody there answers. What a step does not keep to yet is in `NOT_YET` with the reason, and has to go
from there as soon as it does.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import time
from pathlib import Path

import pytest

from core_daemon.workflow import registry
from every_step import BEGIN, Place, Reference, Run, Walk, World, differences, killed_everywhere
from every_step_flows import FLOWS

WORKFLOWS = {defn.id: defn for defn in registry.all()}

REQUEST = "a request that was sent is waited for: no stop ends it"
AGAIN = "whether a failure may pass is not known here, so a session on a website is started again after every one"
OPEN_WORK = "what the person has open was changed by the first try, and nothing puts that back before it is done again"
TOOLS = "what a tool of the agent has started does not belong to the run"
SHOPS = ("sfx.make", "sfx.edit", "motion.make", "motion.edit")
AGENTS = ("motion.tools", "motion.tools_edit", "model_3d.edit", "vfx.edit", "scene.make")
WEBSITE = (("model_3d.website", "main", "generate"), ("model_3d.standard", "build", "website"))
NOT_YET = {
    **{(*step, "model", "stop"): REQUEST for step in (
        *((shop, "main", "design") for shop in (*SHOPS, "vfx.standard")), ("scene.standard", "main", "edit_frames"),
        ("ui.make", "main", "layout"), ("ui.make", "screen", "draw"), ("ui.edit", "screen", "draw"))},
    **{(*step, "picture", "stop"): REQUEST for step in (
        ("vfx.standard", "main", "textures"), ("model_3d.standard", "main", "intake"), ("model_3d.standard", "sheet", "draw"),
        ("model_3d.standard", "build", "picture"))},
    **{(*step, "agent:website", "refuse"): AGAIN for step in WEBSITE},
    **{(agent, "main", "make", f"agent:{agent.split('.')[0]}", "tools"): TOOLS for agent in AGENTS},
    **{(agent, "main", node, BEGIN, "redo"): OPEN_WORK for agent, node in (("scene.make", "look"), ("scene.make", "make"), ("vfx.edit", "make"))},
    ("ui.edit", "main", "deliver", BEGIN, "result"): OPEN_WORK,
}

SIGNED_IN = "whether the person is signed in is only looked up to save a session, and remembered: the agent sees it on the website"
ARCHIVED = "the archive of this very model is there already"
ON_PURPOSE = {
    **{(*step, "agent:question", check): SIGNED_IN for step in (WEBSITE[0], ("model_3d.standard", "build", "ready"))
       for check in ("fail", "refuse", "redo")},
    ("model_3d.standard", "main", "arc", "blender:assetstudio_master", "redo"): ARCHIVED,
}


def _steps(workflow: str) -> dict[tuple[str, str], object]:
    return {(graph, node.id): node.fn for graph, spec in WORKFLOWS[workflow].graphs.items() for node in spec.nodes}


def _of(workflow: str) -> list[str]:
    """The ways through this workflow, and through others that are made of the same steps."""
    own = set(_steps(workflow).values())
    return [flow.name for flow in FLOWS.values() if own & set(_steps(flow.workflow).values())]


def _params(names):
    """What needs Blender is skipped without it."""
    def needs(name: str) -> bool:
        return any(FLOWS[flow].needs_blender for flow in ([name] if name in FLOWS else _of(name)))

    return [pytest.param(name, marks=pytest.mark.blender if needs(name) else (), id=name.replace(" ", "-")) for name in names]


@pytest.fixture(scope="session")
def shared(tmp_path_factory) -> Path:
    """A folder of all the processes of this test run."""
    base = tmp_path_factory.getbasetemp()
    folder = (base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base) / "every-step"
    folder.mkdir(exist_ok=True)
    return folder


def _reference(name: str, shared: Path, tmp_path: Path) -> Reference:
    """The undisturbed run. Whoever comes first makes it, the others wait for it."""
    key = hashlib.sha256(name.encode()).hexdigest()[:12]
    made, claimed = shared / f"{key}.pickle", shared / f"{key}.claimed"
    try:
        claimed.touch(exist_ok=False)
    except FileExistsError:
        end = time.monotonic() + 900
        while not made.is_file():
            assert time.monotonic() < end, f"nobody finished {name}"
            time.sleep(0.2)
        found = pickle.loads(made.read_bytes())
    else:
        try:
            found = Reference.of(FLOWS[name], tmp_path / "reference", shared / "blender")
        except Exception as exc:
            found = f"{type(exc).__name__}: {exc}"
        half = made.with_suffix(".half")
        half.write_bytes(pickle.dumps(found))
        half.replace(made)
    assert isinstance(found, Reference), f"{name}: the undisturbed run does not get through: {found}"
    return found


def _new_places(name: str, shared: Path, tmp_path: Path) -> list[Place]:
    """Where this way asks the outside, without the places an earlier one through the same workflow has been to."""
    been: set[Place] = set()
    for other in (flow.name for flow in FLOWS.values() if flow.workflow == FLOWS[name].workflow):
        places = _reference(other, shared, tmp_path / other.replace(" ", "-")).places
        if other == name:
            return [place for place in places if place not in been]
        been |= set(places)
    raise AssertionError(name)


@pytest.mark.parametrize("workflow", _params(WORKFLOWS))
def test_every_step_has_a_stand_in_for_what_it_asks(workflow, shared, tmp_path):
    been, met = set(), set()
    for name in _of(workflow):
        reference = _reference(name, shared, tmp_path / name.replace(" ", "-"))
        been |= reference.steps
        met |= reference.met
    assert not set(_steps(workflow)) - been
    assert not set(WORKFLOWS[workflow].graphs) - {"main"} - met, "two parts of the same kind were never at work at the same time"


@pytest.mark.parametrize("name", _params(FLOWS))
def test_a_step_that_is_stopped_breaks_or_is_done_again_goes_on_from_there(name, shared, tmp_path):
    flow, reference = FLOWS[name], _reference(name, shared, tmp_path)
    places = _new_places(name, shared, tmp_path)
    asks = {(place.graph, place.node, what) for place in places for what in (place.what, BEGIN)}
    expected = {row[1:]: why for row, why in {**NOT_YET, **ON_PURPOSE}.items() if row[0] == flow.workflow and row[1:4] in asks}
    with pytest.MonkeyPatch.context() as patch:
        world = World(tmp_path / "library", patch, shared / "blender")
        flow.answers(world)
        run = Run.start(world, flow)
        try:
            walk = Walk(run, places, lambda place: (place.graph, place.node, place.what, "stop") in expected)
            walk.go()
        finally:
            run.close()
    walk.compare(reference)
    assert walk.redone == walk.steps
    assert {step: wrong for step, wrong in walk.broken.items() if step not in expected} == {}
    assert not expected.keys() - walk.broken.keys(), "these keep their promise now: take them out of the lists above"


@pytest.mark.parametrize("name", _params(FLOWS))
def test_a_run_goes_on_after_the_app_was_killed_at_any_step(name, shared, tmp_path):
    flow, reference = FLOWS[name], _reference(name, shared, tmp_path)
    results, done, library, broken = killed_everywhere(flow, _new_places(name, shared, tmp_path), tmp_path / "library", shared / "blender")
    assert broken == {}
    assert done == reference.done, "a step that was done is not done again"
    assert library == reference.library, "what a run makes is there once"
    assert not differences(reference.results, results)
