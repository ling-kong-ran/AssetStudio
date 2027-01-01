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
from collections import defaultdict
from pathlib import Path

import pytest

from core_daemon.workflow import registry
from core_daemon.workflow.runtime import RunCtx
from every_step import BEGIN, Place, Reference, Run, Walk, World, differences, killed_everywhere
from every_step_flows import FLOWS

WORKFLOWS = {defn.id: defn for defn in registry.all()}

# (workflow, kind of run, graph, step, what it asked for, check): why
NOT_YET: dict[tuple[str, ...], str] = {}

SIGNED_IN = "whether the person is signed in is only looked up to save a session, and remembered: the agent sees it on the website"
ARCHIVED = "the archive of this very model is there already"
LIT = "the light in the middle of a set is kept with the set"
ON_PURPOSE = {
    **{("model_3d.standard", "new", "build", "ready", "model", check): SIGNED_IN for check in ("fail", "refuse", "redo")},
    ("model_3d.standard", "new", "main", "arc", "blender:assetstudio_master", "redo"): ARCHIVED,
    ("scene.standard", "deliver", "main", "export", "page:scene", "redo"): LIT,
}


def _steps(workflow: str, kind: str | None = None) -> set[tuple[str, str]]:
    """All steps of a workflow, or those it says a run of one kind goes through."""
    return {(graph, node.id) for graph, spec in WORKFLOWS[workflow].graphs.items() for node in spec.nodes if kind is None or kind in node.when}


def _of(workflow: str) -> list[str]:
    return [flow.name for flow in FLOWS.values() if flow.workflow == workflow]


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
            found = Reference.of(FLOWS[name], tmp_path / "r", shared / "blender")  # short: Windows ends a path at 259 characters
        except Exception as exc:
            found = f"{type(exc).__name__}: {exc}"
        half = made.with_suffix(".half")
        half.write_bytes(pickle.dumps(found))
        half.replace(made)
    assert isinstance(found, Reference), f"{name}: the undisturbed run does not get through: {found}"
    return found


def _new_places(name: str, shared: Path, tmp_path: Path) -> list[Place]:
    """Where this way asks the outside, without the places an earlier one of the same kind has been to. With Blender, which takes
    minutes, one of any kind counts: from there on the steps are the same."""
    flow, been = FLOWS[name], set()
    for index, other in enumerate(FLOWS[one] for one in _of(flow.workflow)):
        if other.name != name and other.kind != flow.kind and not flow.needs_blender:
            continue
        places = _reference(other.name, shared, tmp_path / str(index)).places
        if other.name == name:
            return [place for place in places if place not in been]
        been |= set(places)
    raise AssertionError(name)


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_there_is_a_way_for_everything_a_workflow_does(workflow):
    """For something new, for a change of what is marked and for handing over what is there."""
    assert {FLOWS[name].kind for name in _of(workflow)} == {kind for spec in WORKFLOWS[workflow].graphs.values() for node in spec.nodes for kind in node.when}


@pytest.mark.parametrize("workflow", _params(WORKFLOWS))
def test_every_step_has_a_stand_in_for_what_it_asks(workflow, shared, tmp_path):
    been, met = defaultdict(set), set()
    for index, name in enumerate(_of(workflow)):
        reference = _reference(name, shared, tmp_path / str(index))
        been[FLOWS[name].kind] |= reference.steps
        met |= reference.met
    missing = _steps(workflow) - set().union(*been.values())
    assert not missing, f"no flow gets to {sorted(missing)}"
    for kind, steps in been.items():
        assert not _steps(workflow, kind) - steps, f"the page shows these for a run that is to {kind}, and none got there"
    alone = {"main", *(name for name, graph in WORKFLOWS[workflow].graphs.items() if graph.started_by)}  # one for the whole run
    assert not set(WORKFLOWS[workflow].graphs) - alone - met, "two parts of the same kind were never at work at the same time"


@pytest.mark.parametrize("name", _params(name for name, flow in FLOWS.items() if flow.kind != "deliver" and WORKFLOWS[flow.workflow].target))
def test_what_a_run_made_can_be_changed_by_a_later_request(name, shared, tmp_path):
    """An agent outside the app knows a result only by what the run says of it."""
    assert _reference(name, shared, tmp_path).named, "the finished run names nothing that a request for a change could take"


@pytest.mark.parametrize("name", _params(FLOWS))
def test_a_step_that_is_stopped_breaks_or_is_done_again_goes_on_from_there(name, shared, tmp_path):
    flow, reference = FLOWS[name], _reference(name, shared, tmp_path)
    places = _new_places(name, shared, tmp_path)
    asks = {(place.graph, place.node, what) for place in places for what in (place.what, BEGIN)}
    known = {row[2:]: why for row, why in {**NOT_YET, **ON_PURPOSE}.items() if row[:2] == (flow.workflow, flow.kind)}
    expected = {step: why for step, why in known.items() if step[:3] in asks}  # the others have to show in the way that gets there first
    with pytest.MonkeyPatch.context() as patch:
        # Inject one failure at a time into the two independent high-poly
        # reviews. Otherwise a sibling can finish and cache its answer while
        # the first is held, leaving no call on which to inject its own failure.
        # The reference, kill/restart and parallel replay tests run both at once.
        # Keep the real resource budget for all other steps, including physics.
        capacity = RunCtx.parallel_capacity
        patch.setattr(RunCtx, "parallel_capacity",
                      lambda ctx: 1 if ctx.node_id == "highpoly" else capacity(ctx))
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
    assert {step: wrong for step, wrong in walk.broken.items() if step not in known} == {}
    assert not expected.keys() - walk.broken.keys(), "these keep their promise now: take them out of the lists above"


@pytest.mark.parametrize("name", _params(FLOWS))
def test_a_run_goes_on_after_the_app_was_killed_at_any_step(name, shared, tmp_path):
    flow, reference = FLOWS[name], _reference(name, shared, tmp_path)
    results, done, library, broken = killed_everywhere(flow, _new_places(name, shared, tmp_path), tmp_path / "library", shared / "blender")
    assert broken == {}
    assert done == reference.done, "a step that was done is not done again"
    assert library == reference.library, "what a run makes is there once"
    assert not differences(reference.results, results)
