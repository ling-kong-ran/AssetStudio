"""A clean rollback should reproduce the undisturbed requests for this exact child."""
from collections import Counter
from types import SimpleNamespace

import pytest

from every_step import BEGIN, Asked, Place, Trap, Visit, Walk, _requests


def test_restoring_one_revision_does_not_hide_an_extra_window_request():
    import json

    def window(target, command, restore):
        payload = dict(type=command, target=target, expectedRevision="new", revisionId="old")
        return Asked("task", Place("main", "step", "window"), json.dumps(payload), (), restore=restore)

    read = window("scene", "workspace.read", "scene")
    move = window("scene", "history.checkout", "scene")
    work = window("vfx", "workspace.read", None)
    assert _requests([read, move, work, work]) == Counter(window=2)
    for illegal in ([move], [read, move, move], [window("vfx", "workspace.read", "scene")],
                    [read, window("scene", "item.update", "scene")]):
        with pytest.raises(AssertionError):
            _requests(illegal)


@pytest.mark.parametrize("link", [None, "still-waiting"])
def test_only_a_detached_child_can_be_replaced_while_coming_back(link):
    place = Place("component", "check", BEGIN)
    original = Visit(place, "first")
    other = Visit(place, "second")
    back = Visit(place, "first")
    previous = dict(run_id="first", parent_run_id="parent", status="cancelled", parent_interrupt_id=link)
    run = SimpleNamespace(trap=Trap(), tree=lambda: [previous], over=lambda: False)
    walk = Walk(run, [place])
    run.trap.holds = lambda _: True
    run.trap.waiting = [other, back]
    assert walk.back(original) is (other if link is None else back)


@pytest.mark.parametrize(("diagnostic", "again", "problem"), [
    (True, ["image"], None),
    (False, ["image"], "agent"),
    (True, ["agent", "image"], "agent"),
    (True, [], "image"),
    (True, ["image", "image"], "image"),
    (True, ["image", "unexpected"], "unexpected"),
])
def test_rollback_distinguishes_diagnostics_from_ordinary_work(diagnostic, again, problem):
    trap = Trap()
    current = SimpleNamespace(trap=trap, row=lambda _: {"graph": "sheet", "child_key": "part"}, unused=lambda _: False)
    walk = Walk(current, [Place("sheet", "draw", "image")])

    def ask(what, *, retry=False):
        return Asked("task", Place("sheet", "draw", what), "prompt", (), retry=retry)

    trap.known = [ask(BEGIN), ask("image"), ask(BEGIN), ask("agent", retry=diagnostic), ask("image", retry=True)]
    start = len(trap.known)
    trap.known.extend([ask(BEGIN), *(ask(what) for what in again)])
    walk.asked_again("task", "draw", start, visit_index=0)
    walk.compare(SimpleNamespace(results={}, calls={
        ("sheet", "part", "draw"): [Counter(image=1)],
        ("sheet", "other", "draw"): [Counter(agent=1, image=1)],
    }))
    assert set(walk.broken) == (set() if problem is None else {("sheet", "draw", problem, "redo")})


@pytest.mark.parametrize("occurrences,expected", [(1, 0), (2, 1), (3, 2)])
@pytest.mark.parametrize("extra", [0, 1])
def test_redo_checks_the_current_visit_even_when_a_later_round_requests_more_work(occurrences, expected, extra):
    trap = Trap()
    row = dict(run_id="job", graph="main", child_key="", status="completed")
    current = SimpleNamespace(trap=trap, row=lambda _: row, tree=lambda: [row], unused=lambda _: False,
                              finished=lambda: [("job", "refine")] * occurrences)
    walk = Walk(current, [Place("main", "refine", BEGIN)])

    def request(what):
        return Asked("job", Place("main", "refine", what), "prompt", ())

    # The first attempt was abandoned. It should not shift the saved visit by one.
    trap.known = [request(BEGIN), Asked("job", Place("main", "measure", BEGIN), "prompt", ()),
                  request(BEGIN), *[request("tool")] * expected]

    def replay(run_id, node):
        start = len(trap.known)
        trap.known.extend([request(BEGIN), *[request("tool")] * (expected + extra)])
        return start

    walk.again = replay
    walk.next = lambda: None
    walk.redo(None)
    walk.compare(SimpleNamespace(results={}, calls={("main", "", "refine"): [Counter(tool=i) for i in range(3)]}))
    assert set(walk.broken) == ({("main", "refine", "tool", "redo")} if extra else set())
