"""A change to a design as the parts of it that change."""

from __future__ import annotations

import copy
import json

import pytest
from places import TESTS

from core_daemon.formats import SpecError
from core_daemon.vfx import parts

FIXTURES = TESTS / "fixtures/vfx"


@pytest.fixture
def before():
    return json.loads((FIXTURES / "projectile_impact.json").read_text(encoding="utf-8"))["graph"]


def test_parts_are_changed_added_removed_and_put_in_order(before):
    ids = [layer["id"] for layer in before["layers"]]
    changed, new = {**before["layers"][0], "name": "changed"}, {**before["layers"][1], "id": "fresh"}
    graph, wrong = parts.put({"layers": [new, changed], "remove": {"layers": [ids[2]]}, "markers": {"late": {"phase": "x", "frame": 1}}}, before)
    assert not wrong and [layer["id"] for layer in graph["layers"]] == [ids[0], ids[1], *ids[3:], "fresh"] and graph["layers"][0] == changed
    assert graph["design"]["markers"] == {**before["design"]["markers"], "late": {"phase": "x", "frame": 1}} and graph["design"]["phases"] == before["design"]["phases"]
    order = ["fresh", *ids[::-1]]
    graph, wrong = parts.put({"layers": [new], "order": {"layers": order}}, before)
    assert not wrong and [layer["id"] for layer in graph["layers"]] == order


def test_no_change_leaves_the_design_as_it_is_and_the_given_one_is_never_touched(before):
    kept = copy.deepcopy(before)
    assert parts.put({}, before) == (kept, [])
    graph, _ = parts.put({"design": {"radius": 9}, "remove": {"layers": [before["layers"][0]["id"]]}}, before)
    graph["layers"][0]["name"] = "x"
    assert before == kept


def test_a_change_that_cannot_be_put_in_is_told_with_its_place(before, subtests):
    for change, place in [
        ("all of it", "graph"), ({"version": 2}, "graph.version"), ({"design": {"phases": []}}, "graph.design.phases"), ({"layers": {}}, "graph.layers"),
        ({"layers": [{"name": "nameless"}]}, "graph.layers"), ({"layers": [{"id": "a"}, {"id": "a"}]}, "graph.layers"), ({"textures": []}, "graph.textures"),
        ({"remove": {"layers": "orb"}}, "graph.remove.layers"), ({"remove": {"layers": ["nobody"]}}, "graph.remove.layers"),
        ({"remove": {"layers": ["orb"]}, "layers": [{"id": "orb"}]}, "graph.remove.layers"), ({"remove": {"radius": ["x"]}}, "graph.remove.radius"),
        ({"order": {"layers": ["orb"]}}, "graph.order.layers"), ({"order": {"markers": []}}, "graph.order.markers")]:
        with subtests.test(change=change):
            _, wrong = parts.put(change, before)
            assert [one.path for one in wrong] == [place]


def test_what_a_design_can_do_without_is_gone_when_the_last_one_goes(before):
    before["textures"] = {"spot": {"prompt": "a spot"}}
    graph, wrong = parts.put({"remove": {"textures": ["spot"]}}, before)
    assert not wrong and "textures" not in graph
    graph, wrong = parts.put({"textures": {"spot": {"prompt": "a line"}}}, {**before, "textures": None})
    assert not wrong and graph["textures"] == {"spot": {"prompt": "a line"}}


def test_a_problem_names_the_part_and_not_its_number(before):
    second = before["layers"][1]["id"]
    assert parts.named(SpecError("layers[1].look.glow", "x"), before).path == f"layers.{second}.look.glow"
    assert parts.named(SpecError("design.phases[0].frames", "x"), before).path == f"phases.{before['design']['phases'][0]['id']}.frames"
    assert parts.named(SpecError("design.radius", "x"), before).path == "design.radius"


def test_the_change_between_two_designs_leads_from_one_to_the_other(before):
    before["design"]["markers"] = {"hit": {"phase": "impact", "frame": 1}}
    after = copy.deepcopy(before)
    after["layers"][0]["name"], after["design"]["radius"] = "other", 9
    after["layers"] = [*after["layers"][:0:-1], after["layers"][0], {**before["layers"][0], "id": "fresh"}]
    del after["design"]["markers"]["hit"]
    for a, b in ((before, after), (after, before), (before, before)):
        assert parts.put(parts.between(a, b), a) == (b, [])
    assert parts.between(before, before) == {}
