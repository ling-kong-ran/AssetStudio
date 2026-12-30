"""Planning nodes of the 3D graph with the real node code; only the CLI (and the image channel) are fakes."""

from __future__ import annotations

import copy
import json
import types
from pathlib import Path

import pytest
from PIL import Image

import image_channel
from _workflow_model3d_helpers import (FakeStore, allow_kinds, answer, assert_shown, fortress_parts, given_pictures, install_cli,
                                      reviewed_sheet, run_context, sheet_observations)
from core_daemon import ai, const
from core_daemon.ai import agent_pictures, channels, programs
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.graphs import model_3d
from core_daemon.workflow.model3d import assemble, blockout, build, plan, sheets, surface
from core_daemon.workflow.model3d.state import merge
from core_daemon.workflow.records import Records

RIGID = {"assetType": "rigid_assembly"}
FORTRESS = 14  # kinds of parts
KINDS = const.ENTRIES["model3d.part_kinds"]["value"]  # as long as nobody has changed it


@pytest.fixture(autouse=True)
def room_for_the_fortress(monkeypatch):
    allow_kinds(monkeypatch, FORTRESS)


@pytest.fixture
def store(tmp_path):
    return FakeStore(tmp_path)


@pytest.fixture
def concept(tmp_path):
    path = tmp_path / "in.png"
    Image.new("RGB", (300, 200), (200, 210, 220)).save(path)
    return str(path)


def ask(check):
    return ai.ask(gates.context(), "do it", check, agent=True).value


def test_a_separator_missing_in_a_long_answer_is_asked_for_alone_and_the_whole_is_checked_then(store, monkeypatch, concept):
    note = 'ignored ["] , \\ 🟧' * 180
    broken = '{"notes":' + json.dumps(note) + ',"part":{"bars":[11,15 19],"angle":3}}'
    cli = install_cli(monkeypatch, [broken, answer({"gaps": {"6": ","}}), answer({"part": {"angle": 4}})])
    calls = []

    def validate(raw):
        calls.append(raw)
        if raw["part"]["angle"] != 4:
            raise ValueError("the angle is too small")
        return raw["part"]

    with run_context(store):
        result = ai.ask(gates.context(), "make a plan", validate, files={"concept.png": Path(concept)}, agent=True).value
    assert result == {"angle": 4}
    assert calls == [{"notes": note, "part": {"bars": [11, 15, 19], "angle": 3}}, {"part": result}]
    first, fix, again = cli.calls
    assert first["files"] == ["concept.png"] and not fix["files"]
    assert "gap 6" in fix["instruction"] and "make a plan" not in fix["instruction"]
    assert fix["dir"] != first["dir"] and len(fix["instruction"]) < len(broken)
    assert "the angle is too small" in again["instruction"] and '"bars":[11,15,19]' in again["instruction"]


@pytest.mark.parametrize("change", [{"6": ",0,"}, {"98": ","}, {"6": ""}, {"4": ":[[", "6": ","}])
def test_invalid_correction_cannot_change_values_or_consume_extra_attempts(store, monkeypatch, change):
    broken = '{"notes":"' + "z" * 1200 + '","part":{"bars":[11,15 19],"angle":3}}'
    cli = install_cli(monkeypatch, [broken, answer({"gaps": change}), answer({"full": True})])
    with run_context(store):
        assert ask(lambda data: data) == {"full": True}
    first, correction, retry = cli.calls
    assert "gap 6" in correction["instruction"] and broken in retry["instruction"]
    assert first["dir"] == retry["dir"]


def test_fortress_plan_with_14_part_types_and_40_placements_is_accepted(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    with run_context(store) as ctx:
        update = plan.split({"conceptPath": concept, "planRound": 0, **RIGID})
    parts = update["components"]
    assert len(update["order"]) == 14 and sum(len(c["placements"]) for c in parts.values()) == 40 and update["planRound"] == 1
    assert parts["corner_tower"]["placements"][1]["mirrorX"] is True
    assert parts["ice_skirt"]["embedIn"] == ["wall"] and parts["antenna"]["thin"] is True
    assert "concept.png" in cli.calls[0]["files"]
    # A side the picture does not show is a guess the person has to look at.
    doubt, = ctx.doubts
    assert (doubt["componentId"], doubt["nodeId"]) == ("wall", "split") and "back side" in doubt["what"]


def test_a_plan_has_as_many_kinds_as_the_person_allows_and_as_many_copies_as_the_model(store, concept, monkeypatch):
    allow_kinds(monkeypatch, 34)
    raw = fortress_parts()
    wall = raw["parts"][0]
    posts = [{**wall, "id": f"post_{k}", "placements": [
        {**wall["placements"][0], "id": f"post_{k}_{i}", "centerYUp": [i * .1, .5, k * .1], "sizeYUp": [.05, 1, .05]}
        for i in range(30)]} for k in range(20)]
    install_cli(monkeypatch, [answer({**raw, "parts": raw["parts"] + posts, "visibleKinds": 34}), answer({"missing": []})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, **RIGID})
    assert len(update["order"]) == 34 and sum(len(c["placements"]) for c in update["components"].values()) == 640


def _joined(kinds):
    """The fortress in fewer kinds, as a planner answers that has joined the rest."""
    whole = fortress_parts()
    return {**whole, "parts": [{**part, "embedIn": []} for part in whole["parts"][:kinds]]}


def test_more_kinds_than_the_limit_are_joined_and_the_person_is_told(store, concept, monkeypatch):
    assert KINDS == 6
    allow_kinds(monkeypatch, KINDS)
    extra = {**fortress_parts()["parts"][10], "embedIn": []}
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer(_joined(5)), answer(_joined(6)), answer({"missing": [extra]}),
                                    answer({"missing": [], "details": {"wall": [f"a {extra['id']} on its outer face"]}})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, **RIGID})
        review = plan.review_split(update)
        done = model_3d.digest(update)
    first, too_many, too_few, look, no_room = (call["instruction"] for call in cli.calls)
    assert "at most 6 part types" in first and "14 part types; at most 6 are allowed" in too_many
    assert "you counted 14 visible kinds but listed only 5 part types of 6" in too_few
    assert "There is no room for more part types" in look and "there is room for 0" in no_room
    assert len(update["order"]) == 6 and update["partLimit"] == 6
    assert update["components"]["wall"]["details"] == ["wall detail", f"a {extra['id']} on its outer face"]
    (said,) = done["notices"]
    assert "6" in said and "设置 → 运行限制" in said and said in review["summary"]


def test_a_part_that_gets_more_details_gets_the_boxes_for_them_and_is_drawn_again(store, concept, monkeypatch):
    allow_kinds(monkeypatch, 2)
    raw = {**_joined(2), "visibleKinds": 2}
    for part in raw["parts"]:
        part.update(primitive="box")
    tower = raw["parts"][1]["placements"]
    tower[1]["rotationYDeg"] = 90
    raw["parts"][1]["joint"] = {"parent": "wall", "type": "spin", "axis": "Y"}  # no origin: it turns around the middle of its box
    box = {"centerYUp": [7, 3, 0], "sizeYUp": [2, 6, 2], "imageBox": [0.5, 0.2, 0.6, 0.5]}
    more = {"missing": [], "details": {"corner_tower": ["a lamp post on the roof"]}}
    boxes = {place["id"]: {"centerYUp": [place["centerYUp"][0], 3, place["centerYUp"][2]], "sizeYUp": [2, 6, 2]} for place in tower}
    boxes[tower[0]["id"]] = box
    cli = install_cli(monkeypatch, [answer(raw), answer({**more, "boxes": {tower[0]["id"]: box}}), answer({**more, "boxes": {"wall_1": box}}),
                                    answer({**more, "boxes": boxes})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, **RIGID})
    look, one_copy, no_details = (call["instruction"] for call in cli.calls[1:])
    assert '"corner_tower_1":{"centerYUp":[7.0,2.5,0.0],"sizeYUp":[2.0,5.0,2.0]}' in look
    assert '"corner_tower_2":{"centerYUp":[0.0,2.5,7.0],"sizeYUp":[2.0,5.0,2.0],"rotationYDeg":90.0,"mirrorX":true}' in look
    assert "- corner_tower: corner tower (4x): corner_tower detail" in look
    assert "every copy of 'corner_tower' needs its new box" in one_copy and "wall_1" in no_details.split("refused")[1]
    grown, wall = update["components"]["corner_tower"], update["components"]["wall"]
    assert grown["details"] == ["corner_tower detail", "a lamp post on the roof"]
    assert [place["sizeYUp"] for place in grown["placements"]] == [[2, 6, 2]] * 4
    assert [place["mirrorX"] for place in grown["placements"]] == [place["mirrorX"] for place in tower]
    assert grown["joint"]["origin"] == [7, 2.5, 0] and grown["placements"][1]["rotationYDeg"] == 90
    assert grown["cropBox"] == box["imageBox"] and not grown.get("primitive")
    assert wall["primitive"] == "box" and wall["cropBox"] == [0.1, 0.1, 0.4, 0.4]


def test_a_copy_that_can_be_seen_keeps_a_box_in_the_image():
    part = {**fortress_parts()["parts"][0], "id": "crate"}
    part["placements"] = [{**part["placements"][0], "imageBox": [0.1, 0.1, 0.5, 0.5]}]
    (crate,), box = plan.normalise_parts([part]), {"centerYUp": [0, 2, 0], "sizeYUp": [14, 4, 14]}
    with pytest.raises(ValueError, match="imageBox"):
        plan._with_details([crate], {"crate": ["a lamp"]}, {"wall_1": box})


def test_a_raised_limit_looks_again_even_when_the_parts_stay_the_same(store, concept, monkeypatch):
    allow_kinds(monkeypatch, 6)
    lamp = {"missing": [], "details": {"wall": ["a lamp on its outer face"]}}
    cli = install_cli(monkeypatch, [answer(_joined(6)), answer(lamp), answer({**_joined(6), "visibleKinds": 6}), answer(lamp)])
    with run_context(store):
        first = plan.split({"conceptPath": concept, **RIGID})
        allow_kinds(monkeypatch, 8)
        again = plan.split({"conceptPath": concept, **RIGID, **first, "blockout": {"issues": ["wall too tall"], "passed": False}})
    assert len(cli.calls) == 4 and "There is room for 2 more" in cli.calls[3]["instruction"]
    assert again["components"]["wall"]["details"] == first["components"]["wall"]["details"] == ["wall detail", "a lamp on its outer face"]


def test_a_raised_limit_asks_for_a_finer_plan_and_not_for_better_places(store, concept, monkeypatch):
    allow_kinds(monkeypatch, 4)
    state = {**_split_state(conceptPath=concept), "partLimit": 4, "blockout": {"issues": ["wall too tall"], "passed": False}}
    state["order"] = state["order"][:4]
    allow_kinds(monkeypatch, FORTRESS)
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    with run_context(store):
        update = plan.split(state)
    assert "at most 14 part types" in cli.calls[0]["instruction"] and "wall too tall" in cli.calls[0]["instruction"]
    assert len(update["order"]) == 14 and update["partLimit"] == 14


def test_the_second_look_adds_what_there_is_room_for(store, concept, monkeypatch):
    allow_kinds(monkeypatch, 8)
    rest = [{**part, "embedIn": []} for part in fortress_parts()["parts"][6:9]]
    raw = {**_joined(6), "visibleKinds": 6}
    cli = install_cli(monkeypatch, [answer(raw), answer({"missing": rest}), answer({"missing": rest[:1]})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, **RIGID})
        assert "There is room for 2 more part types" in cli.calls[1]["instruction"] and "there is room for 2" in cli.calls[2]["instruction"]
        assert len(update["order"]) == 7 and update["partLimit"] is None
        assert model_3d.digest(update)["notices"] == [] and "\n" not in plan.review_split(update)["summary"]


def test_a_limit_that_was_lowered_leaves_the_parts_that_are_there(store, concept, monkeypatch):
    state = _split_state(conceptPath=concept, partLimit=14, blockout={"issues": ["wall too tall"], "passed": False})
    allow_kinds(monkeypatch, 3)
    install_cli(monkeypatch, [answer({"changes": []})])
    with run_context(store):
        update = plan.split(state)
    assert update["order"] == state["order"] and update["partLimit"] == 14


def test_measured_replan_returns_placement_changes_only(store, concept, monkeypatch):
    state = _split_state(conceptPath=concept, blockout={"issues": ["wall too tall"], "passed": False})
    wall = state["components"]["wall"]
    first = wall["placements"][0]
    size = list(first["sizeYUp"])
    size[1] *= .95
    cli = install_cli(monkeypatch, [answer({"changes": [{"id": "retired", "sizeYUp": size}]}),
                                    answer({"changes": [{"id": first["id"], "sizeYUp": size,
                                                         "rotationXDeg": -6, "rotationZDeg": 9}]})])
    with run_context(store):
        update = plan.split(state)
    assert len(cli.calls) == 2 and "wall too tall" in cli.calls[0]["instruction"]
    assert update["components"]["wall"]["placements"][0]["sizeYUp"] == size
    assert update["components"]["wall"]["placements"][0]["rotationXDeg"] == -6
    assert update["components"]["wall"]["placements"][0]["rotationZDeg"] == 9
    assert first["sizeYUp"] != size and update["order"] == state["order"]
    assert update["redraw"] == ["wall"] and update["components"]["wall"]["details"] == wall["details"]


def test_every_question_of_the_plan_shows_what_the_person_gave_besides(store, concept, monkeypatch, tmp_path):
    given = given_pictures(tmp_path)
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []}), answer({"changes": []}),
                                    answer(fortress_parts()), answer({"missing": []})])
    first = {"conceptPath": concept, **RIGID, "pictures": given}
    measured = _split_state(conceptPath=concept, blockout={"issues": ["wall too tall"], "passed": False}, pictures=given, planRound=1)
    with run_context(store):
        plan.split(first)
        plan.split(measured)
        plan.split({**measured, "planFeedback": "the gate is wider", "planRound": 2})
        assert len(cli.calls) == 5, "the plan, its second look, the measured correction, the plan the person sent back, its second look"
        for call in cli.calls:
            assert_shown(call, given)
        state = _split_state(conceptPath=concept, pictures=given)
        cli.replies.append(answer(_estimate(state)))
        plan.budget(state)
        assert_shown(cli.calls[-1], given)
        # A run without them is asked as before.
        cli.replies += [answer(fortress_parts()), answer({"missing": []})]
        plan.split({"conceptPath": concept, **RIGID, "planRound": 7})
    assert "The person gave" not in cli.calls[-2]["instruction"] and "reference_1.png" not in cli.calls[-2]["files"]


def test_the_sheet_a_person_gave_of_the_whole_is_shown_to_the_planner_and_the_estimate(store, concept, monkeypatch, tmp_path):
    sheet = tmp_path / "views.png"
    four_view_sheet(sheet)
    state = {"conceptPath": concept, "sheetPath": str(sheet), "inputKind": "sheet", **RIGID}
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    with run_context(store):
        planned = plan.split(state)
        cli.replies.append(answer(_estimate(planned)))
        plan.budget({**state, **planned})
    assert len(cli.calls) == 3
    for call in cli.calls:
        assert (call["dir"] / "sheet.png").read_bytes() == sheet.read_bytes()
        assert "sheet.png is the person's own four-view sheet" in call["instruction"]


@pytest.mark.parametrize("asked", ["the person", "the measurement"])
def test_a_plan_that_is_sent_back_is_seen_over_the_concept(store, concept, monkeypatch, tmp_path, asked):
    overlay = tmp_path / "overlay_1.png"
    Image.new("RGB", (30, 20), (0, 200, 0)).save(overlay)
    state = _split_state(conceptPath=concept, planRound=1, blockout={"overlayPath": str(overlay), "issues": ["wall too tall"], "passed": False})
    if asked == "the person":
        state.update(blockout.apply_blockout(state, {"action": "replan", "note": "the gate is too far left", "sourceChannel": "in_app"}))
        cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    else:
        cli = install_cli(monkeypatch, [answer({"changes": []})])
    with run_context(store):
        update = plan.split(state)
    assert (cli.calls[0]["dir"] / "overlay.png").read_bytes() == overlay.read_bytes()
    assert "overlay.png shows the rough model of your previous plan" in cli.calls[0]["instruction"]
    assert ("the gate is too far left" in cli.calls[0]["instruction"]) == (asked == "the person")
    # The second look is about the new plan, and that has no rough model yet.
    assert all("overlay.png" not in call["files"] and "overlay.png" not in call["instruction"] for call in cli.calls[1:])
    assert not (update["blockout"] or {}).get("overlayPath")


def test_however_many_pictures_there_are_each_is_a_file_of_its_own_and_only_a_video_shares_one(catalog, concept, monkeypatch, tmp_path):
    given = given_pictures(tmp_path, 15)
    for number, row in enumerate(given[12:]):
        row.update(seconds=number / 2, video=1)
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    with run_context(catalog):
        plan.split({"conceptPath": concept, **RIGID, "pictures": given})
    call = cli.calls[0]
    assert_shown(call, given[:12])
    assert len([name for name in call["files"] if name.startswith("reference_")]) == 13
    assert "reference_13.png is 3 moments of a video the person gave, one after another, each with its second above it, which was added and is not part of the picture." in call["instruction"]
    with Image.open(call["dir"] / "reference_13.png") as sheet:
        colours = {pixel for _, pixel in sheet.convert("RGB").getcolors(1 << 24)}
    assert {(250, 10 * number, 5) for number in (12, 13, 14)} <= colours and (250, 110, 5) not in colours


def test_proportional_correction_does_not_repeat_coverage_review(store, concept, monkeypatch):
    revised = fortress_parts()
    revised["parts"][0]["placements"][0]["sizeYUp"][1] *= .95
    cli = install_cli(monkeypatch, [answer(revised)])
    state = _split_state(conceptPath=concept, blockout={"issues": ["wall too tall"]})
    with run_context(store):
        update = plan.split(state)
    assert len(cli.calls) == 1 and "wall too tall" in cli.calls[0]["instruction"]
    assert update["blockout"] == {} and update["camera"] == {}


def test_a_new_plan_keeps_who_a_person_chose_and_forgets_who_the_request_named(store, concept, monkeypatch):
    named = fortress_parts()
    named["parts"][1]["backend"] = named["parts"][2]["backend"] = "tripo"
    install_cli(monkeypatch, [answer(named), answer({"missing": []}), answer(fortress_parts()), answer({"missing": []})])
    with run_context(store):
        first = plan.split({"conceptPath": concept, **RIGID})
        state = {"conceptPath": concept, **RIGID, **first}
        chosen = plan.apply_split(state, {"action": "approve", "itemDecisions": {"corner_tower": {"backend": "meshy"}}})
        state["components"] = merge(state["components"], chosen["components"])
        second = merge(state["components"], plan.split(state)["components"])
    assert [(c["backend"], c["backendChoice"]["by"]) for c in (first["components"][k] for k in ("corner_tower", "twin_gun"))] == [("tripo", "request")] * 2
    assert (second["corner_tower"]["backend"], second["corner_tower"]["backendChoice"]["by"]) == ("meshy", "user")
    assert not second["twin_gun"]["backend"] and not second["twin_gun"]["backendChoice"]


def test_replan_removes_obsolete_components_and_their_artifacts(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    state = {"conceptPath": concept, **RIGID, "components": {"old": {"id": "old"}},
             "sheets": {"old": {"approved": True}}, "built": {"old": {"glbPath": "old.glb"}}}
    with run_context(store):
        update = plan.split(state)
    for key in ("components", "sheets", "built"):
        assert "old" not in merge(state[key], update[key])
    assert "old" not in update["redraw"] and len(cli.calls) == 2


def test_placement_evidence_drives_crop_size_contract_and_calibration():
    raw = {"id": "rod", "description": "straight rod", "details": ["flat ends"], "primitive": "cylinder", "formType": "hard_surface",
           "drawingMethod": "projection",
           "placements": [{"centerYUp": [1, 0, 0], "sizeYUp": [3, 1, 2], "imageBox": [0.1, 0.1, 0.2, 0.2]},
                          {"centerYUp": [0, 0, 0], "sizeYUp": [1, 2, 1], "imageBox": [0.35, 0.2, 0.6, 0.7]}]}
    comp = plan.normalise_part(raw)
    state = {"components": {"rod": comp}, "order": ["rod"], "targetLength": 2.0, "assetType": "rigid_assembly",
             "camera": {"azimuthDeg": 0, "elevationDeg": 0}}
    assert comp["cropBox"] == raw["placements"][1]["imageBox"]
    assert [p["imageBox"] for p in blockout.placements_of(state)] == [p["imageBox"] for p in raw["placements"]]
    assert sheets.size_of(comp) == plan.component_set(state)["components"][0]["sizeYUp"] == [1, 2, 1]
    assert plan.part_children(state)[0]["input"]["contract"]["conceptCameraDir"] == pytest.approx([0, -1, 0])
    raw["cropBox"] = raw["placements"][0]["imageBox"]
    assert sheets.size_of(plan.normalise_part(raw)) == [3, 1, 2]
    raw["placements"][0]["imageBox"] = [0.4, 0.2, 0.2, 0.4]
    with pytest.raises(ValueError, match="imageBox"):
        plan.normalise_part(raw)


@pytest.mark.parametrize("mutate, message", [
    pytest.param(lambda d: d["parts"].append(copy.deepcopy(d["parts"][0])), "unique", id="part-twice"),
    pytest.param(lambda d: d["parts"][1]["placements"].append(copy.deepcopy(d["parts"][1]["placements"][0])), "placement ids",
                 id="placement-twice"),
    pytest.param(lambda d: d["parts"][1]["placements"][0].update(sizeYUp=[2, 0, 2]), "zero or negative size", id="no-height"),
    pytest.param(lambda d: d["parts"][1]["placements"][0].update(centerYUp=[40, 1, 0]), "outside", id="far-away"),
    pytest.param(lambda d: d["parts"][12].update(embedIn=["no_such_part"]), "unknown parts", id="embedded-in-nothing"),
    pytest.param(lambda d: d["parts"][0].update(cropBox=[0.5, 0.1, 0.2, 0.9]), "cropBox", id="crop-inside-out"),
    pytest.param(lambda d: d["parts"].pop(), "counted 14", id="miscounted"),
    pytest.param(lambda d: d["parts"][2].pop("formType"), "formType of 'twin_gun' must be one of organic, hard_surface", id="no-form"),
    pytest.param(lambda d: d["parts"][2].pop("drawingMethod"), "drawingMethod must be one of", id="missing-drawing-method"),
    pytest.param(lambda d: d["parts"][2].update(drawingMethod="Projection"), "drawingMethod must be one of", id="invalid-drawing-method"),
    pytest.param(lambda d: d["parts"][2].update(formType="Organic"), "formType of 'twin_gun'", id="another-spelling"),
    pytest.param(lambda d: d["parts"][2].update(backend="zbrush"), "backend of 'twin_gun' must be null or one of blender, tripo, meshy", id="no-such-builder"),
])
def test_bad_plans_are_refused_with_the_reason(mutate, message):
    data = fortress_parts()
    mutate(data)
    with pytest.raises(ValueError, match=message):
        plan.check_split(data, FORTRESS + 1)


def test_a_part_missed_in_the_first_pass_is_added_by_the_second_look(store, concept, monkeypatch):
    first = fortress_parts()
    missed = first["parts"].pop(5)  # the antenna
    first["visibleKinds"] = 13
    cli = install_cli(monkeypatch, [answer(first), answer({"missing": [first["parts"][0]]}), answer({"missing": [missed]})])
    with run_context(store) as ctx:
        update = plan.split({"conceptPath": concept, **RIGID})
    assert len(update["order"]) == 14 and update["order"][-1] == "antenna" and "antenna" in update["components"]
    second, third = (call["instruction"] for call in cli.calls[1:])
    assert "- wall:" in second and "- antenna:" not in second
    assert "unique" in third, "a part that is listed already is refused"
    assert any("added 1 missed" in line for line in ctx.logs)


def test_split_review_and_replan_route(tmp_path):
    state = {"order": ["a"], "components": {"a": {"label": "A", "placements": [{"id": "a1", "sizeYUp": [1, 2, 3]}], "inferred": ["top"]}}}
    with run_context(FakeStore(tmp_path)):
        request = plan.review_split(state)
    assert request["kind"] == "gallery_review" and request["items"][0]["status"] == "warning"
    assert plan.route_split(state) is None
    update = plan.apply_split(state, {"action": "replan", "note": "add a gate"})
    assert update == {"planFeedback": "add a gate", "order": []}
    assert plan.route_split({**state, **update}) == "split"
    # A note on a part reaches the planner as well, and a mark alone tells it nothing.
    assert "with a flag" in plan.apply_split(state, {"action": "replan", "itemDecisions": {"a": {"accept": False, "note": "with a flag"}}})["planFeedback"]
    for said in ({}, {"itemDecisions": {"a": {"accept": False}}}):
        with pytest.raises(Problem) as err:
            plan.validate_split({"action": "replan", **said}, state)
        assert err.value.code == "WORKFLOW_NOTE_REQUIRED"
    plan.validate_split({"action": "approve"}, state)
    plan.validate_split({"action": "replan", "note": "add a gate"}, state)


def test_replanning_replaces_only_changed_drawings(store, concept, monkeypatch):
    install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})] * 2)
    with run_context(store):
        old = plan.split({"conceptPath": concept, **RIGID})
        old["conceptPath"] = concept
        old["assetType"] = "rigid_assembly"
        sha = plan._file_sha(Path(concept))
        old["sheets"] = {cid: {"path": concept, "sha256": sha, "approved": True, "verified": True, "componentId": cid,
                               "binding": sheets.binding(old["components"][cid], sha), "verdict": sheet_observations(old["components"][cid]),
                               "check": {"ok": True}} for cid in old["order"]}
        old["components"]["wall"]["placements"][0]["sizeYUp"][0] *= 2
        old["components"]["wall"]["cropPath"] = "expired.png"
        old["components"]["antenna"]["placements"][0]["centerYUp"][0] += 1
        old["components"]["antenna"]["dependsOn"] = ["wall"]
        update = plan.split(old)
    assert update["components"]["antenna"]["dependsOn"] == []
    assert "antenna" in update["built"] and "antenna" not in update["sheets"]
    kept = merge(old["sheets"], update["sheets"])
    assert sheets.pending_sheets({**old, "sheets": kept}) == ["wall"]
    assert "wall" not in kept and update["components"]["wall"]["cropPath"] is None


def _split_state(**extra):
    parts = plan.check_split(fortress_parts(), FORTRESS)["parts"]
    return {"components": {p["id"]: p for p in parts}, "order": [p["id"] for p in parts], "targetLength": 20.0,
            "platform": "pc", **RIGID, "sheets": {}, **extra}


def _estimate(state, triangles=1000, **extra):
    return {"category": "architecture", "reason": "big", "includeColliders": True,
            "parts": {cid: triangles for cid in state["order"]}, **extra}


def test_budget_given_by_the_user_makes_no_ai_call(store, monkeypatch):
    cli = install_cli(monkeypatch, [])
    with run_context(store):
        update = plan.budget(_split_state(budget={"maxTriangles": 12000}))
    assert update["budget"]["maxTriangles"] == 12000 and update["budget"]["source"] == "user"
    assert cli.calls == []


@pytest.mark.parametrize("selected", [True, False])
def test_physics_decision_shares_the_existing_budget_session(store, concept, monkeypatch, selected):
    state = _split_state(conceptPath=concept, prompt="the same request")
    reply = _estimate(state, includeColliders=selected)
    cli = install_cli(monkeypatch, [answer(reply)])
    with run_context(store):
        state.update(plan.budget(state))
    assert state["budget"]["includeColliders"] is selected and len(cli.calls) == 1
    assert plan.apply_budget(state, {"formValues": {"maxTriangles": 24000}})["budget"]["includeColliders"] is selected
    check = plan._check_budget({cid: len(state["components"][cid]["placements"]) for cid in state["order"]})
    for invalid in ("false", 0, None):
        with pytest.raises(ValueError, match="includeColliders"):
            check({**reply, "includeColliders": invalid})
    reply.pop("includeColliders")
    with pytest.raises(ValueError, match="includeColliders"):
        check(reply)


def test_typed_cap_uses_inventory_for_physics_without_reestimating(store, concept, monkeypatch):
    state = {"conceptPath": concept, "budget": {"source": "user", "maxTriangles": 20000, "category": "architecture"}, **RIGID}
    cli = install_cli(monkeypatch, [answer({**fortress_parts(), "includeColliders": False}), answer({"missing": []})])
    with run_context(store):
        state.update(plan.split(state))
        state.update(plan.budget(state))
    assert len(cli.calls) == 2 and "includeColliders" in cli.calls[0]["instruction"]
    assert state["budget"]["includeColliders"] is False and state["budget"]["maxTriangles"] == 20000


def test_budget_is_estimated_per_part_and_counts_every_copy(store, concept, monkeypatch):
    state = _split_state(conceptPath=concept, prompt="fort")
    copies = sum(len(c["placements"]) for c in state["components"].values())
    short = _estimate(state)
    short["parts"].pop("wall")
    cli = install_cli(monkeypatch, [answer(short), answer(_estimate(state))])
    with run_context(store):
        first = plan.budget(state)
        second = plan.budget(state)  # the same parts are not asked about again
        state["budget"] = first["budget"]
        manifest = plan.game_contract(state)
    assert first == second and len(cli.calls) == 2
    assert first["budget"]["maxTriangles"] == 1000 * copies and first["budget"]["source"] == "agent"
    assert "ice_spikes" in cli.calls[0]["instruction"] and "12 copies" in cli.calls[0]["instruction"]
    assert "'wall'" in cli.calls[1]["instruction"]
    assert {c["budget"]["triangleBudget"] for c in manifest["components"]} == {1000}


def test_every_run_estimates_for_itself_and_leaves_nothing_for_the_others(store, concept, monkeypatch):
    state = _split_state(conceptPath=concept)
    cli = install_cli(monkeypatch, [answer(_estimate(state, 700)), answer(_estimate(state, 900))])
    found = []
    for run_id in ("first", "second", "first"):
        with run_context(store) as ctx:
            ctx.run_id = ctx.root_run_id = run_id
            found.append(set(plan.budget(state)["budget"]["parts"].values()))
    assert found == [{700}, {900}, {700}] and len(cli.calls) == 2
    assert not (store.root / "workflow_cache").exists()


def test_a_new_part_list_gets_a_new_estimate_but_keeps_a_typed_number(store, concept, monkeypatch):
    state = _split_state(conceptPath=concept)
    cli = install_cli(monkeypatch, [answer(_estimate(state, 700))])
    with run_context(store):
        again = plan.budget({**state, "budget": {"maxTriangles": 36000, "source": "agent", "parts": {"old": 9}}})
        typed = plan.budget({**state, "budget": {"maxTriangles": 9000, "source": "user", "parts": {"old": 9}}})
    assert set(again["budget"]["parts"]) == set(state["order"]) and len(cli.calls) == 1
    assert typed["budget"]["maxTriangles"] == 9000 and "parts" not in typed["budget"]


def test_a_typed_total_scales_the_estimated_parts(store):
    state = _split_state()
    state["budget"] = {"maxTriangles": 100, "category": "architecture", "parts": {cid: 1000 for cid in state["order"]}}
    state["budget"]["parts"]["wall"] = 4000
    state.update(plan.apply_budget(state, {"action": "approve", "formValues": {"maxTriangles": 50000}}))
    with run_context(store):
        manifest = plan.game_contract(state)
    share = {c["id"]: c["budget"]["triangleBudget"] for c in manifest["components"]}
    assert 3.9 < share["wall"] / share["antenna"] < 4.1
    assert 50000 - 40 <= sum(c["budget"]["totalInstanceTriangles"] for c in manifest["components"]) <= 50000


def test_an_estimate_may_be_as_large_as_the_model_needs():
    check = plan._check_budget({"spike": 80})
    assert check({"category": "architecture", "parts": {"spike": 40_000}, "includeColliders": False})["maxTriangles"] == 3_200_000
    with pytest.raises(ValueError, match="spike"):
        check({"category": "architecture", "parts": {"spike": 0}, "includeColliders": True})
    assert check({"category": "small_prop", "parts": {"spike": 2}, "includeColliders": True})["maxTriangles"] == 160


def test_a_run_saved_before_the_split_existed_is_split_first():
    assert plan.route_budget({}) == "split"
    assert plan.route_budget({"order": ["a"]}) == "wait_sheets"
    assert plan.route_budget({"master": {"assetId": "archived"}}) is None
    assert plan.review_budget({}) is None


def test_budget_confirmation_applies_the_typed_value_and_refuses_nonsense():
    state = {"order": ["a"], "budget": {"maxTriangles": 12000, "source": "agent", "reason": "big"}}
    field, = plan.review_budget(state)["data"]["fields"]
    assert (field["id"], field["type"], field["value"]) == ("maxTriangles", "number", 12000)
    assert plan.judge_budget(state) == {"action": "approve"} and plan.apply_budget(state, {"action": "approve"}) is None
    update = plan.apply_budget(state, {"action": "approve", "formValues": {"maxTriangles": "9000"}})
    assert update["budget"] == {"maxTriangles": 9000, "source": "user", "reason": "big"}
    with pytest.raises(Problem):
        plan.apply_budget(state, {"action": "approve", "formValues": {"maxTriangles": 0}})


def test_triangle_budget_split_sums_to_the_total_and_passes_embed_and_thin(store):
    state = _split_state(budget={"maxTriangles": 60000, "category": "architecture"})
    with run_context(store):
        update = plan.contract(state)
        manifest = plan.game_contract(state)
    high = json.loads(Path(update["manifestPath"]).read_text(encoding="utf-8"))
    assert "overallTriangleBudget" not in high
    assert all("triangleBudget" not in c["budget"] for c in high["components"])
    assert all(c.get("triangleBudget") is None for c in update["components"].values())
    total = sum(c["budget"]["totalInstanceTriangles"] for c in manifest["components"])
    assert 60000 - 40 <= total <= 60000
    assert sum(c["budget"]["triangleBudget"] * len(state["components"][c["id"]]["placements"])
               for c in manifest["components"]) == total
    by_id = {c["id"]: c for c in manifest["components"]}
    assert by_id["ice_skirt"]["embedIn"] == ["wall"] and by_id["antenna"]["thin"] is True
    assert "embedIn" not in by_id["wall"] and "thin" not in by_id["wall"]
    assert len(by_id["ice_spikes"]["placements"]) == 12
    for cid, row in by_id.items():  # the size of one copy, not of the space all copies take up together
        assert row["bounds"]["sizeYUp"] in [p["sizeYUp"] for p in state["components"][cid]["placements"]], cid
    assert (Path(update["manifestPath"]).parent / "wall.json").is_file()


def test_queue_prioritizes_complex_prototypes_without_changing_assembly_order():
    order = ["one", "two", "three", "four"]
    state = {"order": order, **RIGID, "components": {cid: {"id": cid, "details": ["d"] * count}
             for cid, count in zip(order, [1, 2, 2, 3])}, "sheets": {"four": {"direct": True}}}
    assert [job["key"] for job in plan.part_children(state)] == ["four", "two", "three", "one"]
    assert state["order"] == ["one", "two", "three", "four"]
    assert [job["key"] for job in plan.part_children({**state, "rebuild": ["one", "two"], "buildFrom": "shape"})] == ["one", "two"]


def test_part_children_carry_contract_and_only_the_wanted_parts(store):
    reference = {"path": "w.png", "sha256": "a" * 64}
    state = _split_state(budget={"maxTriangles": 60000}, sheets={"wall": reference}, conceptPath="c.png",
                         built={"wall": {"assetId": "old"}})
    with run_context(store):
        state["manifestPath"] = plan.contract(state)["manifestPath"]
    assert len(plan.part_children(state)) == 14
    # Rebuilding without explicit buildFrom raises Problem rather than defaulting to "shape".
    with pytest.raises(Problem):
        plan.part_children({**state, "rebuild": ["wall"]})
    state.update(rebuild=["wall"], buildFeedback={"wall": "door too small"}, buildFrom="mat")
    (spec,) = plan.part_children(state)
    assert spec["graph"] == "build" and spec["key"] == "wall"
    assert spec["input"]["request"] == "door too small" and spec["input"]["start"] == "mat"
    assert spec["input"]["contract"]["id"] == "wall" and spec["input"]["previous"] == {"assetId": "old"}
    assert spec["input"]["contract"]["sheetSha256"] == reference["sha256"]
    assert "sourceSheetPath" not in spec["input"]["contract"]


def test_a_part_the_review_of_the_whole_sends_back_gets_its_comparison(store):
    state = _split_state(renders={"compare": "compare.png"}, buildFrom="shape", reviewRound=1, buildFeedback={"wall": "too low"})
    (again,) = plan.part_children({**state, "rebuild": ["wall"]})
    assert again["input"]["assemblyComparison"] == "compare.png" and again["input"]["request"] == "too low"
    assert not any("assemblyComparison" in spec["input"] for spec in plan.part_children(state))


def test_part_brief_is_separate_from_the_local_fix_and_never_replaces_it():
    prompt, fix = "Only the inside has lines.", "Extend the bevel."
    state = _split_state(inputKind="text", prompt=prompt, rebuild=["wall"], buildFrom="shape",
                         reviewRound=1, buildFeedback={"wall": fix})
    (job,) = plan.part_children(state)
    assert job["graph"] == "build"
    data = job["input"]
    assert surface.wishes(data) == fix
    for text in (build._shape_instruction(data, False), surface._mat_instruction(data, ["domain"])):
        assert prompt in text and fix in text
    # An edit belongs to the parts selected by the user only. Its text travels via buildFeedback.
    (edit,) = plan.part_children({**state, "inputKind": "edit"})
    assert "prompt" not in edit["input"] and edit["input"]["request"] == fix


def test_intake_saves_the_concept_and_routes_by_kind(store, tmp_path, concept):
    with run_context(store):
        update = plan.intake({"conceptPath": concept, "prompt": "fort", **RIGID})
    assert update["inputKind"] == "concept" and Path(update["conceptPath"]).name == "concept.png"
    assert update["conceptSource"] == {"origin": "supplied", "sha256": file_digest(Path(update["conceptPath"]))}
    assert Path(update["conceptPath"]).parent != Path(concept).parent
    assert plan.route_intake({"inputKind": "concept"}) is None
    assert plan.route_intake({"inputKind": "sheet"}) is None
    assert plan.route_intake({"inputKind": "edit"}) == "wait_parts"
    assert plan.route_intake({"inputKind": "model"}) == "arc"


TEXT = {"prompt": "an ice fortress", **RIGID}


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "task_id", lambda: "t")  # only known inside a running graph
    return Store(tmp_path / "catalog")


def nobody_draws(monkeypatch):
    monkeypatch.setattr(channels, "get_active_image_config", lambda store: None)
    monkeypatch.setattr(programs, "resolve_cli", lambda store, cli=None: (cli or "claude", "mock"))


def test_text_without_image_makes_a_concept_with_the_image_channel(catalog, concept, monkeypatch):
    seen = image_channel.channel(monkeypatch, [concept], warning="smaller than asked")
    for _ in (1, 2):  # the process ended before the step was recorded: the picture that is there is used
        with run_context(catalog, receipts=True) as ctx:
            update = plan.intake(TEXT)
        assert update["inputKind"] == "text" and Image.open(update["conceptPath"]).size == (300, 200)
        assert len(seen) == 1 and "ice fortress" in seen[0][1]
        assert [d["what"] for d in ctx.doubts] == (["smaller than asked"] if _ == 1 else [])


@pytest.mark.parametrize("prompt", ["an ice fortress", ""])
def test_a_concept_for_a_video_is_drawn_from_its_moments(catalog, concept, monkeypatch, tmp_path, prompt):
    given, sent = given_pictures(tmp_path), []
    monkeypatch.setattr(channels, "get_active_image_config", lambda store, *_: image_channel.MINE)
    image_channel.painter(monkeypatch, lambda prompt, refs: (sent.append((prompt, refs)), Path(concept).read_bytes())[1])
    with run_context(catalog, receipts=True):
        update = plan.intake({**TEXT, "prompt": prompt, "pictures": given})
    (asked, refs), = sent
    assert refs == [Path(row["path"]).read_bytes() for row in given]
    assert "Reference 3 is the moment at 1.5 s of a video the person gave." in asked and prompt in asked
    assert Image.open(update["conceptPath"]).size == (300, 200)


@pytest.mark.parametrize("ending", [TimeoutError("late"), KeyboardInterrupt()], ids=repr)
def test_a_concept_request_without_an_answer_is_repeated_without_a_question(catalog, concept, monkeypatch, ending):
    seen = image_channel.channel(monkeypatch, [ending, concept])
    monkeypatch.setattr(gates, "ask_person", lambda request: pytest.fail("nobody is asked"))
    with run_context(catalog, receipts=True):
        with pytest.raises(type(ending)):
            plan.intake(TEXT)
        assert Path(plan.intake(TEXT)["conceptPath"]).is_file()
    assert len(seen) == 2


def test_text_without_image_channel_fails_readably_when_unattended(catalog, monkeypatch):
    nobody_draws(monkeypatch)
    with run_context(catalog, mode="auto", receipts=True):
        with pytest.raises(Problem) as err:
            plan.intake(TEXT)
    assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and "生图渠道" in str(err.value)


def test_a_person_is_asked_for_a_concept_file_until_there_is_one(catalog, concept, tmp_path, monkeypatch):
    nobody_draws(monkeypatch)
    text = tmp_path / "notes.txt"
    text.write_text("no picture")
    asked, given = [], [None, str(tmp_path / "gone.png"), str(text), concept]

    def ask(request):
        asked.append(request)
        path = given.pop(0)
        return {"action": "approve", **({"formValues": {"conceptPath": path}} if path else {})}

    monkeypatch.setattr(gates, "ask_person", ask)
    with run_context(catalog, mode="every", receipts=True):
        update = plan.intake(TEXT)
        assert Image.open(update["conceptPath"]).size == (300, 200)
        assert update["inputKind"] == "text" and update["conceptSource"]["origin"] == "supplied"
    assert asked[0]["data"]["fields"] == [{"id": "conceptPath", "label": "概念图文件", "type": "text", "value": ""}]
    assert len(asked) == 4 and "gone.png" in asked[2]["summary"] and "PNG" in asked[3]["summary"]


@pytest.mark.parametrize("changed", ["missing", "replaced", "origin"])
def test_a_checkpoint_cannot_substitute_a_different_concept(store, concept, monkeypatch, changed):
    cli = install_cli(monkeypatch, [])
    with run_context(store):
        state = plan.intake({"conceptPath": concept, **RIGID})
        path = Path(state["conceptPath"])
        if changed == "missing":
            path.unlink()
        elif changed == "replaced":
            Image.new("RGB", (20, 30)).save(path)
        else:
            state["conceptSource"]["origin"] = "unknown"
        for node in (plan.split, blockout.blockout, sheets.wait_sheets):
            with pytest.raises(Problem, match="概念图或来源记录") as refused:
                node(state)
            assert refused.value.status == 422
    assert not cli.calls


@pytest.mark.parametrize("mode", ["every", "auto"])
def test_an_agent_that_cannot_draw_is_quoted_where_a_picture_is_asked_for(catalog, concept, monkeypatch, agent_draws, mode):
    nobody_draws(monkeypatch)

    def cannot(*_, **__):
        raise Problem(502, "I have no picture tool", code=agent_pictures.NOT_DRAWN)

    monkeypatch.setattr(agent_pictures, "picture", cannot)
    asked = []
    monkeypatch.setattr(gates, "ask_person", lambda request: asked.append(request) or {
        "action": "approve", "formValues": {"conceptPath": concept}})
    with run_context(catalog, mode=mode, receipts=True):
        if mode == "auto":
            with pytest.raises(Problem, match="I have no picture tool"):
                plan.intake(TEXT)
        else:
            assert Image.open(plan.intake(TEXT)["conceptPath"]).size == (300, 200)
    assert ["I have no picture tool" in request["summary"] for request in asked] == [True] * (mode == "every")


# ---------------------------------------------------------------- sheet input


def four_view_sheet(path):
    image = Image.new("RGB", (400, 400), (255, 255, 255))
    for box, colour in (((20, 20, 180, 180), (200, 30, 30)), ((220, 20, 380, 180), (30, 200, 30)),
                        ((20, 220, 180, 380), (30, 30, 200)), ((220, 220, 380, 380), (200, 200, 30))):
        image.paste(colour, box)
    image.save(path)
    return str(path)


def test_a_sheet_without_a_concept_takes_its_3_4_view_as_the_concept(store, tmp_path):
    sheet = four_view_sheet(tmp_path / "sheet.png")
    with run_context(store):
        update = plan.intake({"sheetPath": sheet, "inputKind": "sheet", **RIGID})
    concept = Image.open(update["conceptPath"]).convert("RGB")
    assert concept.size[0] < 400 and concept.getpixel((concept.width // 2, concept.height // 2)) == (200, 30, 30)
    assert Path(update["sheetPath"]).name == "sheet_input.png" and update["inputKind"] == "sheet"
    assert update["conceptSource"]["origin"] == "sheet"


# ---------------------------------------------------------------- the person's note and the AI's notes


def test_the_ai_s_own_notes_are_never_shown_as_the_person_s_words(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})] * 2)
    state = {"conceptPath": concept, **RIGID, "planRound": 1, "planNotes": "AI: walls look tall", "order": ["wall"],
             "components": {"wall": {"placements": []}}, "blockout": {"issues": ["wall too low"]}}
    with run_context(store):
        update = plan.split(state)
    assert "The person asked" not in cli.calls[0]["instruction"] and "walls look tall" not in cli.calls[0]["instruction"]
    assert update["planNotes"] == "ice fortress" and update["planFeedback"] is None
    asked = {**state, "planFeedback": "add a gate"}
    with run_context(store):
        plan.split(asked)
    assert "The person asked: add a gate" in cli.calls[2]["instruction"]


# ---------------------------------------------------------------- failed rebuilds


def children_returning(monkeypatch, results):
    monkeypatch.setattr(gates, "wait_children", lambda specs: results)


GOOD = {"glbPath": "good.glb", "sha256": "a", "checks": {"ok": True}}
WALL = {"id": "wall", "placements": [{"id": "wall1", "sizeYUp": [2., 1., 1.]}]}


def wall_drawing(store):
    return {"wall": reviewed_sheet(store.root, WALL)}


def test_a_failed_rebuild_keeps_the_good_part_and_says_so(store, monkeypatch):
    children_returning(monkeypatch, [{"key": "wall", "status": "failed", "error": "boom"}])
    state = {**RIGID, "built": {"wall": GOOD}, "components": {"wall": WALL},
             "order": ["wall"], "rebuild": ["wall"], "buildFrom": "shape", "sheets": wall_drawing(store)}
    with run_context(store) as ctx:
        update = plan.wait_parts(state)
    assert update["built"] == {} and ctx.doubts[0]["what"] == "这个零件重做失败，保留了上一版：boom"
    assert update["rebuild"] == []


def test_only_a_part_that_already_has_a_version_may_fail(store, monkeypatch):
    state = {**RIGID, "components": {"wall": {"id": "wall"}, "gate": {"id": "gate"}},
             "order": ["wall", "gate"], "built": {"wall": GOOD}, "rebuild": ["wall"], "buildFrom": "shape"}
    first, again = plan.part_children({**state, "built": {}, "rebuild": []}), plan.part_children(state)
    assert [(s["key"], s["required"]) for s in first] == [("wall", True), ("gate", True)]
    assert {s["key"]: s["required"] for s in again} == {"wall": False}
    # The change the person asked for is not a rework by the review.
    edit = {**state, "inputKind": "edit"}
    assert [s["required"] for s in plan.part_children(edit)] == [True]
    assert [s["required"] for s in plan.part_children({**edit, "reviewRound": 1})] == [False]


def test_a_worse_rework_is_no_improvement_and_its_faults_stay_visible(store, monkeypatch):
    children_returning(monkeypatch, [{"key": "wall", "status": "completed", "output": {
        "glbPath": "worse.glb", "attempts": 3, "checks": {"ok": False, "issues": ["the UVs overlap"]}}}])
    with run_context(store) as ctx:
        update = plan.wait_parts({**RIGID, "built": {"wall": GOOD}, "sheets": wall_drawing(store),
                                  "components": {"wall": WALL}, "order": ["wall"]})
    assert update["built"] == {} and "the UVs overlap" in ctx.doubts[0]["what"]


def test_the_change_a_person_asked_for_is_never_replaced_by_the_old_part(store, monkeypatch):
    """It is delivered with its faults in sight, like a first build that ran out of reworks."""
    made = {"glbPath": "changed.glb", "attempts": 3, "checks": {"ok": False, "issues": ["the UVs overlap"]}}
    children_returning(monkeypatch, [{"key": "wall", "status": "completed", "output": made}])
    monkeypatch.setattr(assemble, "dry_run_rework", lambda *a, **k: pytest.fail("a first build is not measured against an old one"))
    edit = {**RIGID, "inputKind": "edit", "built": {"wall": GOOD}, "rebuild": ["wall"], "sheets": wall_drawing(store),
            "components": {"wall": WALL}, "order": ["wall"], "buildFrom": "shape"}
    with run_context(store) as ctx:
        assert plan.wait_parts(edit)["built"] == {"wall": made} and not ctx.doubts
        monkeypatch.undo()
        children_returning(monkeypatch, [{"key": "wall", "status": "completed", "output": made}])
        monkeypatch.setattr(assemble, "dry_run_rework", lambda *a, **k: {"ok": True, "conflicts": []})
        assert plan.wait_parts({**edit, "reviewRound": 1})["built"] == {} and ctx.doubts, "a rework by the review has to be better"


@pytest.mark.parametrize("kind, asked_by", [("concept", "in_app"), ("edit", "autopilot")])
def test_a_change_asked_for_at_the_review_of_the_model_is_never_replaced_either(store, monkeypatch, kind, asked_by):
    made = {"glbPath": "thick.glb", "attempts": 3, "checks": {"ok": False, "issues": ["the UVs overlap"]}}
    monkeypatch.setattr(assemble, "dry_run_rework", lambda *a, **k: {"ok": True, "conflicts": []})
    state = {**RIGID, "inputKind": kind, "built": {"wall": GOOD}, "order": ["wall"], "reviewRound": 1, "sheets": wall_drawing(store),
             "components": {"wall": WALL}, "verdict": {"score": 8, "accept": True, "issues": [], "missing": []}}
    state.update(assemble.apply_highpoly(state, {
        "action": "revise", "selectedParts": ["wall"], "note": "make it twice as thick", "sourceChannel": asked_by}))
    by_person = asked_by == "in_app"
    assert [(s["required"], s["input"]["request"]) for s in plan.part_children(state)] == [(by_person, "make it twice as thick")]
    children_returning(monkeypatch, [{"key": "wall", "status": "completed", "output": made}])
    with run_context(store) as ctx:
        assert plan.wait_parts(state)["built"] == ({"wall": made} if by_person else {}) and bool(ctx.doubts) is not by_person
    # The rework that the review itself asks for afterwards gives way again.
    state["rebuild"] = []
    state.update(assemble.apply_highpoly(state, {"action": "revise", "selectedParts": ["wall"], "note": "", "sourceChannel": "autopilot"}))
    assert [s["required"] for s in plan.part_children(state)] == [False]


@pytest.mark.parametrize("conflict", [False, True])
def test_a_version_a_person_accepted_is_used_whatever_the_checks_say(store, monkeypatch, conflict):
    found = [] if not conflict else [{"member": "wall"}]
    monkeypatch.setattr(assemble, "dry_run_rework", lambda state, candidate_built=None, changed_ids=(): {
        "ok": not (candidate_built and found and changed_ids), "conflicts": found if candidate_built else []})
    made = {"glbPath": "taken.glb", "attempts": 2, "accepted": True, "checks": {"ok": conflict, "issues": ["thin"]}}
    children_returning(monkeypatch, [{"key": "wall", "status": "completed", "output": made}])
    with run_context(store):
        update = plan.wait_parts({**RIGID, "built": {"wall": GOOD}, "rebuild": ["wall"], "reviewRound": 1, "sheets": wall_drawing(store),
                                  "components": {"wall": WALL}, "order": ["wall"], "buildFrom": "shape"})
    assert update["built"] == {"wall": made}


# ---------------------------------------------------------------- joints


def with_joint(joint):
    data = fortress_parts()
    data["parts"][3]["joint"] = joint  # command_tower
    return data


def test_a_moving_part_declares_a_joint_that_reaches_the_contract(store):
    joint = {"parent": "wall", "type": "hinge", "axis": "Y", "range": [-90, 90], "origin": [0, 3, 0]}
    parts = plan.check_split(with_joint(joint), FORTRESS)["parts"]
    assert parts[3]["joint"] == joint and "joint" not in parts[0]
    state = _split_state(components={p["id"]: p for p in parts}, budget={"maxTriangles": 60000})
    with run_context(store):
        manifest = json.loads(Path(plan.contract(state)["manifestPath"]).read_text(encoding="utf-8"))
    tower = next(c for c in manifest["components"] if c["id"] == "command_tower")
    assert [i["joint"]["type"] for i in tower["interfaces"] if i.get("joint")] == ["hinge"]
    assert next(i for i in tower["interfaces"] if i.get("joint"))["neighbourId"] == "wall"


@pytest.mark.parametrize("joint, message", [
    ({"parent": "wall", "type": "hinge", "axis": "Y"}, "range"),
    ({"parent": "wall", "type": "hinge", "axis": "Q", "range": [-1, 1]}, "axis"),
    ({"parent": "command_tower", "type": "spin", "axis": "Y"}, "parent"),
    ({"parent": "nowhere", "type": "spin", "axis": "Y"}, "parent"),
    ({"parent": "wall", "type": "spin", "axis": "Y", "range": [0, 10]}, "range"),
    ({"type": "spin", "axis": "Y"}, "parent"),
    ({"parent": "wall", "type": "fixed"}, "joint"),
    ("turns", "joint"),
])
def test_bad_joints_are_refused_with_the_reason(joint, message):
    with pytest.raises(ValueError, match=message):
        plan.check_split(with_joint(joint), FORTRESS)


# ---------------------------------------------------------------- edit: the rest of the model stays


class EditStore(FakeStore):
    def __init__(self, root, glb):
        super().__init__(root)
        self.glb = glb

    def asset(self, ident):
        if ident != "a1":
            raise Problem(404, "x")
        return {"id": ident, "name": "chest.glb"}

    def asset_path(self, ident):
        return self.glb


@pytest.fixture
def model_glb(tmp_path):
    from test_engine_lods import _box

    out = tmp_path / "model.glb"
    _box(out, steps=4)
    return out


def edit(store, records=None, **given):
    with run_context(store) as ctx:
        if records:
            ctx.records = records
        return plan.intake({"inputKind": "edit", **RIGID, "sourceAssetId": "a1", **given})


def edit_decision(cid, start="mat", *, draw=False):
    return answer({"buildFrom": start, "targets": [{"id": cid, "draw": draw, "description": "revised exterior",
                                                  **({"drawingMethod": "picture"} if draw else {})}]})


def test_edit_splits_a_plain_model_by_its_named_nodes_and_keeps_the_rest(tmp_path, model_glb, monkeypatch):
    store = EditStore(tmp_path, model_glb)
    names = sorted(plan.split_model_nodes(model_glb, tmp_path / "parts")["components"])
    assert len(names) >= 2
    chosen = names[0]
    cli = install_cli(monkeypatch, [edit_decision(chosen)])
    update = edit(store, parts=[chosen], prompt="make it red")
    assert sorted(update["components"]) == names and update["order"] == names
    assert update["rebuild"] == [chosen] and update["buildFeedback"] == {chosen: "make it red"} and update["name"] == "chest"
    assert update["buildFrom"] == "mat" and "make it red" in cli.calls[0]["instruction"]
    for cid in names:
        part, (place,) = update["built"][cid], update["components"][cid]["placements"]
        assert Path(part["glbPath"]).is_file() and min(place["sizeYUp"]) > 0
    assert update["targetLength"] > 0
    spec, = plan.part_children({**update, **RIGID})
    assert spec["key"] == chosen and spec["input"]["previous"]["glbPath"] == update["built"][chosen]["glbPath"]
    with pytest.raises(Problem, match="nonesuch.*ghost") as err:
        edit(store, parts=["nonesuch", "ghost"], buildFrom="mat", prompt="repaint")
    assert err.value.status == 422


def test_an_edit_shows_what_the_person_gave_and_keeps_the_concept_the_boxes_belong_to(tmp_path, model_glb, monkeypatch, concept):
    store, given = EditStore(tmp_path, model_glb), given_pictures(tmp_path)
    chosen = sorted(plan.split_model_nodes(model_glb, tmp_path / "p")["components"])[0]
    cli = install_cli(monkeypatch, [edit_decision(chosen)])
    update = edit(store, parts=[chosen], prompt="make it like this", pictures=given)
    assert_shown(cli.calls[0], given)
    for side in ("front", "behind"):
        with Image.open(cli.calls[0]["dir"] / f"{chosen}_{side}.png") as now:
            assert len(now.convert("RGB").getcolors(1 << 24)) > 1, "the part as it is, before it is decided what of it stays"
    assert "show each as it is now" in cli.calls[0]["instruction"] and "concept.png" not in cli.calls[0]["files"]
    spec, = plan.part_children({**update, **RIGID, "pictures": given})
    assert spec["input"]["pictures"] == given
    # The model has a concept of its own, in which its parts were found: the new picture goes along instead of taking its place.
    own = tmp_path / "own.png"
    Image.new("RGB", (50, 50)).save(own)
    loaded = {**plan.split_model_nodes(model_glb, tmp_path / "q"), "conceptPath": str(own)}
    monkeypatch.setattr(plan, "_run_state", lambda ctx, asset_id: dict(loaded))
    cli.replies.append(edit_decision(chosen))
    update = edit(store, parts=[chosen], prompt="like this", conceptPath=concept, pictures=given)
    assert update["conceptPath"] == str(own) and update["pictures"][1:] == given
    assert update["conceptSource"] == {"origin": "archived", "sha256": file_digest(own)}
    assert "belongs to the earlier model" in cli.calls[1]["instruction"]
    assert (cli.calls[1]["dir"] / "concept.png").read_bytes() == own.read_bytes()
    assert_shown(cli.calls[1], update["pictures"])
    assert Image.open(update["pictures"][0]["path"]).size == (300, 200)


def test_edit_with_a_given_build_start_keeps_it_and_draws_the_required_target(tmp_path, model_glb, monkeypatch):
    store = EditStore(tmp_path, model_glb)
    chosen = sorted(plan.split_model_nodes(model_glb, tmp_path / "p")["components"])[0]
    cli = install_cli(monkeypatch, [edit_decision(chosen, "mat"), edit_decision(chosen, "shape", draw=True)])
    update = edit(store, parts=[chosen], buildFrom="shape", prompt="widen rim")
    assert update["buildFrom"] == "shape" and update["buildFeedback"][chosen] == "widen rim"
    assert "person fixed buildFrom=shape" in cli.calls[1]["instruction"]
    assert plan.route_intake(update) == "wait_sheets"
    job, = sheets.sheet_children(update)
    assert job["key"] == chosen and job["input"]["before"]["baseline"] == update["built"][chosen]["sha256"]
    assert sheets.enter_sheet(job["input"]) == "draw" and sheets.route_wait_sheets(update) == "wait_parts"
    assert update["conceptSource"]["origin"] == "before"
    # Missing prompt is refused rather than substituting placeholder prose.
    with pytest.raises(Problem):
        edit(store, parts=[chosen], buildFrom="shape")


def test_edit_takes_the_final_state_of_the_run_that_made_the_asset(tmp_path, model_glb, monkeypatch):
    glb, manifest = tmp_path / "part.glb", tmp_path / "manifest.json"
    glb.write_bytes(model_glb.read_bytes())
    manifest.write_text("{}", encoding="utf-8")
    saved = {"components": {"gate": {"id": "gate", "label": "Gate", "placements": []}}, "order": ["gate"],
             "built": {"gate": {"glbPath": str(glb)}}, "sheets": {"gate": {"path": "s.png"}},
             "manifestPath": str(manifest), "targetLength": 4.0, "budget": {"maxTriangles": 9000}}

    def saved_state(config):
        assert config["configurable"]["thread_id"] == "r1"
        return types.SimpleNamespace(checkpoint={"channel_values": saved})

    records = Records(Store(tmp_path / "studio"))
    for n in range(260):  # hundreds of models were made after it
        records.create_run(run_id=f"r{n}", root_run_id=f"r{n}", workflow_id="w", workflow_version=1, domain="model_3d", status="completed",
                           created_at=float(n))
        records.update_run(f"r{n}", final_asset_id="a1" if n == 1 else f"other{n}")
    monkeypatch.setattr(plan.checkpointer, "open_saver", lambda store: types.SimpleNamespace(get_tuple=saved_state))
    store, repaint = EditStore(tmp_path, model_glb), {"buildFrom": "mat", "prompt": "dark bronze"}
    install_cli(monkeypatch, [edit_decision("gate")])
    # Matching by display label instead of exact component ID is rejected.
    with pytest.raises(Problem):
        edit(store, records, parts=["Gate"], **repaint)
    update = edit(store, records, parts=["gate"], **repaint)
    assert update["order"] == ["gate"] and update["rebuild"] == ["gate"] and update["manifestPath"] == str(manifest)
    assert update["sheets"]["gate"]["baseline"] == plan._file_sha(glb)
    assert update["sheets"]["gate"]["path"] != saved["sheets"]["gate"]["path"]
    assert update["budget"] == {"maxTriangles": 9000}
    glb.unlink()
    with pytest.raises(Problem, match="没有这些零件"):
        edit(store, records, parts=["gate"], **repaint)


# ---------------------------------------------------------------- the review cards as the UI reads them


def test_split_card_carries_size_qty_warnings_and_the_concept(store, tmp_path):
    inside = tmp_path / "workflow_runs" / "run1" / "concept.png"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"x")
    state = _split_state(conceptPath=str(inside))
    with run_context(store):
        request = plan.review_split(state)
        outside = plan.review_split({**state, "conceptPath": str(tmp_path / "other.png")})
    wall = request["items"][0]
    assert wall["id"] == "wall" and wall["meta"]["size"] == "14.0 × 3.0 × 14.0 m" and wall["meta"]["qty"] == 1
    assert wall["meta"]["warnings"] == ["概念图里看不到back side，是推断的"] and wall["status"] == "warning"
    assert request["items"][1]["meta"]["qty"] == 4
    assert request["data"]["referenceUrl"] == "concept.png"
    assert outside["data"]["referenceUrl"] == str((tmp_path / "other.png").resolve())


def _bad_extra(pid):
    return {"id": pid, "label": pid, "description": "a small fin", "details": ["fin"], "inferred": "back", "formType": "organic",
            "drawingMethod": "picture",
            "placements": [{"centerYUp": [0, 1, 0], "sizeYUp": [0.2, 0.2, 0.2]}]}


def test_a_retry_after_a_failed_second_look_reuses_the_accepted_inventory(store, concept, monkeypatch, tmp_path):
    first = fortress_parts()
    first["parts"].pop(5)
    first["visibleKinds"] = 13
    bad = answer({"missing": [_bad_extra("fin")]})
    cli = install_cli(monkeypatch, [answer(first), bad, bad, bad])
    with run_context(store, receipts=True):
        with pytest.raises(Problem):
            plan.split({"conceptPath": concept, **RIGID})
    assert len(cli.calls) == 4
    # The recovered node asks only the second look again.
    cli = install_cli(monkeypatch, [answer({"missing": []})])
    with run_context(store, receipts=True):
        update = plan.split({"conceptPath": concept, **RIGID})
    assert len(update["order"]) == 13 and len(cli.calls) == 1
    assert "the inventory does not have" in cli.calls[0]["instruction"]
    # Another plan round or another concept image is a new request.
    other = tmp_path / "other.png"
    Image.new("RGB", (300, 200), (90, 60, 30)).save(other)
    for state in ({"conceptPath": concept, "planRound": 1, **RIGID},
                  {"conceptPath": str(other), **RIGID}):
        cli = install_cli(monkeypatch, [answer(first), answer({"missing": []})])
        with run_context(store, receipts=True):
            plan.split(state)
        assert len(cli.calls) == 2 and "the inventory does not have" not in cli.calls[0]["instruction"]


def test_every_refused_part_is_reported_with_the_answer_written_to_result_json(store, concept, monkeypatch):
    allow_kinds(monkeypatch, FORTRESS + 1)
    first = fortress_parts()
    first["parts"].pop(5)
    first["visibleKinds"] = 13
    rejected = {"missing": [_bad_extra("fin"), {**_bad_extra("vane"), "inferred": [],
                                                  "joint": {"parent": "wall", "type": "ball", "axis": "Y"}}]}

    def to_file(instruction, work_dir):
        (work_dir / "result.json").write_text(json.dumps(rejected), encoding="utf-8")
        return "Done, the answer is in result.json."

    cli = install_cli(monkeypatch, [answer(first), to_file, answer({"fields": {"fin": {"inferred": ["back"]}}}), answer({"fields": {
        "fin": {"inferred": ["back"]}, "vane": {"joint": {"parent": "wall", "type": "spin", "axis": "Y", "origin": [0, 1, 0]}}}})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, **RIGID})
    retry, again = cli.calls[2]["instruction"], cli.calls[3]["instruction"]
    assert "inferred of 'fin'" in retry and "joint of 'vane'" in retry
    assert '"type":"ball"' in retry and "Done, the answer" not in retry and "the inventory does not have" not in retry
    assert '"targetLength":20' in retry and '"wall":[{"id"' in retry, "a joint is placed beside the other parts"
    assert "with exactly these" in again and '"vane": ["joint"]' in again
    assert update["components"]["fin"]["inferred"] == ["back"] and update["components"]["vane"]["joint"]["type"] == "spin"


def test_a_field_written_wrong_in_every_part_is_asked_for_alone_and_the_plan_is_kept(store, concept, monkeypatch):
    good = fortress_parts()
    bad = copy.deepcopy(good)
    for part in bad["parts"]:
        part["inferred"] = "the back"
    fixed = {part["id"]: {"inferred": ["the back"]} for part in bad["parts"]}
    cli = install_cli(monkeypatch, [json.dumps(bad, indent=2), answer({"fields": fixed}), answer({"missing": []})])
    with run_context(store) as ctx:
        update = plan.split({"conceptPath": concept, **RIGID})
    first, retry = cli.calls[0]["instruction"], cli.calls[1]["instruction"]
    assert "inferred (a list of texts" in first and "You plan how a 3D model is built" not in retry and "centerYUp" not in retry
    assert update["order"] == [part["id"] for part in good["parts"]]
    assert all(part["inferred"] == ["the back"] for part in update["components"].values())
    assert update["components"]["wall"]["placements"] == plan.check_split(good, FORTRESS)["parts"][0]["placements"]
    # The plan put together that way is kept like one that was right at once.
    cli = install_cli(monkeypatch, [answer({"missing": []})])
    with run_context(store):
        plan.split({"conceptPath": concept, **RIGID})
    assert len(cli.calls) == 1


def test_hosts_that_do_not_match_the_copies_are_asked_for_with_the_copies():
    part = {**_bad_extra("fin"), "inferred": [], "joint": {"parent": "wall", "type": "spin", "axis": "Y", "parents": ["wall", "wall"]}}
    with pytest.raises(plan.BadFields) as refused:
        plan.normalise_part(part)
    assert refused.value.fields["fin"].keys() == {"joint", "placements"}


def test_a_plan_that_is_wrong_beyond_its_fields_goes_back_whole(store, concept, monkeypatch):
    allow_kinds(monkeypatch, 17)
    bad, twice = fortress_parts(), fortress_parts()
    bad["visibleKinds"] = 17
    bad["parts"][0]["inferred"] = True
    twice["parts"][1]["id"] = twice["parts"][0]["id"]
    twice["parts"][0]["inferred"] = True
    cli = install_cli(monkeypatch, [answer(bad), answer({"fields": {bad["parts"][0]["id"]: {"inferred": []}}}), answer(fortress_parts()),
                                    answer({"missing": []})])
    with run_context(store):
        plan.split({"conceptPath": concept, **RIGID})
    whole = cli.calls[2]["instruction"]
    assert "You plan how a 3D model is built" in whole and "you counted 17" in whole and '"inferred":[]' in whole
    with pytest.raises(ValueError) as same:
        plan.normalise_parts(twice["parts"])
    assert not isinstance(same.value, plan.BadFields), "two parts of one name cannot be told apart"


def test_false_for_a_list_field_means_none():
    part = plan.normalise_part({**_bad_extra("fin"), "inferred": False, "embedIn": False})
    assert part["inferred"] == [] and part["embedIn"] == []
    with pytest.raises(ValueError, match="inferred of 'fin'"):
        plan.normalise_part({**_bad_extra("fin"), "inferred": True})


def test_the_part_schema_names_the_motions_the_joint_check_accepts():
    joint = plan.PART_SCHEMA["properties"]["joint"]["anyOf"][1]
    assert joint["properties"]["type"]["enum"] == ["hinge", "slide", "spin"]
    assert plan.SECOND_LOOK_SCHEMA["properties"]["missing"]["items"] is plan.PART_SCHEMA
    assert plan.SPLIT_SCHEMA["properties"]["parts"]["items"] is plan.PART_SCHEMA
    for motion in joint["properties"]["type"]["enum"]:
        plan.normalise_part({**_bad_extra("fin"), "inferred": [], "joint": {"parent": "wall", "type": motion}})
    with pytest.raises(ValueError):
        plan.normalise_part({**_bad_extra("fin"), "inferred": [], "joint": {"parent": "wall", "type": "fixed"}})


# ---------------------------------------------------------------- structural type: given, recorded or planned


def test_the_planner_chooses_the_structural_type_when_the_caller_gave_none(store, concept, monkeypatch):
    without_type = fortress_parts()
    with_type = {**fortress_parts(), "assetType": "cutout_foliage"}
    cli = install_cli(monkeypatch, [answer(without_type), answer(with_type), answer({"missing": []})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, "planRound": 0, "assetType": None})
    assert update["assetType"] == "cutout_foliage"
    assert plan.ASSET_TYPE_CHOICE in cli.calls[0]["instruction"]
    assert '"assetType" is required' in cli.calls[1]["instruction"]


def test_a_given_structural_type_is_kept_whatever_the_planner_or_the_wording_says(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [answer({**fortress_parts(), "assetType": "cutout_foliage"}), answer({"missing": []})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, "planRound": 0, "prompt": "a leafy fern, NOT a rigid steel gate", **RIGID})
    assert update["assetType"] == "rigid_assembly"
    assert plan.ASSET_TYPE_CHOICE not in cli.calls[0]["instruction"]


class _LineageStore(FakeStore):
    def __init__(self, root, rows):
        super().__init__(root)
        self.rows = rows

    def asset(self, ident):
        return {"id": ident, "name": "Old tower.glb"}

    def history(self, ident):
        return self.rows


@pytest.mark.parametrize("rows,expected", [
    ([{"operation": {"kind": "deliver_package", "deliverySpec": {"assetType": "organic_character"}}}], "organic_character"),
    ([{"operation": {"kind": "import"}},
      {"operation": {"kind": "highpoly_master", "assetType": "cutout_foliage"}}], "cutout_foliage"),
    # Nearest revision first: the asset's own delivery wins over an older master.
    ([{"operation": {"kind": "deliver_package", "deliverySpec": RIGID}},
      {"operation": {"kind": "highpoly_master", "assetType": "organic_character"}}], "rigid_assembly"),
])
def test_an_existing_model_keeps_the_type_its_own_run_recorded(tmp_path, rows, expected):
    with run_context(_LineageStore(tmp_path, rows)):
        out = plan.intake({"inputKind": "model", "sourceAssetId": "glb-a", "name": "Knight"})
    assert out["assetType"] == expected


def test_an_existing_model_without_a_recorded_type_needs_one_from_the_caller(tmp_path):
    lineage = _LineageStore(tmp_path, [{"operation": {"kind": "import", "assetType": "organic_character"}}])
    with run_context(lineage), pytest.raises(Problem) as err:
        plan.intake({"inputKind": "model", "sourceAssetId": "glb-a", "name": "organic character"})
    assert err.value.status == 422 and err.value.code == "WORKFLOW_BAD_INPUT"
    with run_context(lineage):
        out = plan.intake({"inputKind": "model", "sourceAssetId": "glb-a", **RIGID})
    assert (out["assetType"], out["name"]) == ("rigid_assembly", "Old tower")


@pytest.mark.parametrize("typed, names", [("", ["Ice fortress", "Frost keep"]), ("Fort Nine", ["Fort Nine", "Fort Nine"])])
def test_the_planner_names_the_model_unless_a_person_did(store, concept, monkeypatch, typed, names):
    first, unnamed = fortress_parts(), {**fortress_parts(), "title": " / "}
    cli = install_cli(monkeypatch, [answer(unnamed), answer(first), answer({"missing": []}), answer({**first, "title": "Frost keep"}), answer({"missing": []})])
    state, called = {"conceptPath": concept, "name": typed, "prompt": "a fort", **RIGID}, []
    with run_context(store):
        for wish in (None, "a keep instead"):
            state = {**state, "planFeedback": wish}
            state.update(plan.split(state))
            called.append(state["name"])
    assert called == names and '"title" must be' in cli.calls[1]["instruction"] and len(cli.calls) == 5
    assert model_3d.digest({**state, "low": {"triangles": 24}})["summary"].startswith(f"{names[-1]}：24")
